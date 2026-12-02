//! Governed local MCP JSON-RPC 2.0 stdio gateway backed by [`MemoryService`].
//!
//! Strictly explicit and tool-driven: exposes memory CRUD/search/stats tools
//! plus read-only runtime introspection tools (`fylgia_status`,
//! `fylgia_spend_report`, `fylgia_list_models`, `fylgia_policy_info`, with legacy
//! `mycel_*` aliases) over newline-delimited JSON-RPC (`initialize`,
//! `notifications/initialized`, `tools/list`, `tools/call`) without mutating
//! or injecting into prompts.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};

use crate::agent_bus::acp::{AcpDelegateParams, AcpRouter};
use crate::agent_bus::{AgentBus, AgentMessage, AgentRegistration};
use crate::ai::providers::ProviderRegistry;
use crate::audit::{AuditEvent, AuditLogger};
use crate::config::MycelConfig;
use crate::executor::resolve_backend;
use crate::ipc::{IpcRequest, IpcResponse};
use crate::mcp::client::McpServer;
use crate::mcp::protocol::{
    error_codes, CallToolParams, CallToolResult, InitializeParams, InitializeResult, JsonRpcError,
    JsonRpcResponse, ListToolsResult, McpTool, RequestId, ServerCapabilities, ServerInfo,
    ToolContent, ToolsCapability,
};
use crate::memory::{MemoryScope, MemoryService, SyncPolicy};
use crate::policy::dlp::{DlpAction, DlpScanner};
use crate::policy::firewall::{
    ExtractedToolCall, ToolFirewall, ToolFirewallAction, ToolFirewallConfig,
};
use crate::proxy::{discovery_path_for_socket, DiscoveryManifest};

const DEFAULT_PROTOCOL_VERSION: &str = "2024-11-05";
const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-03-26", "2024-11-05"];
const DEFAULT_SEARCH_LIMIT: usize = 10;
const DEFAULT_LIST_LIMIT: usize = 50;
const MAX_LIMIT: usize = 500;
const IPC_PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Optional overrides for where [`McpGateway`] looks up runtime state when
/// serving read-only `fylgia_*` introspection tools.
#[derive(Clone, Debug, Default)]
pub struct McpIntrospectionConfig {
    pub socket_path: Option<String>,
    pub discovery_path: Option<PathBuf>,
    pub config_path: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct IncomingJsonRpc {
    jsonrpc: Option<String>,
    id: Option<Value>,
    method: Option<String>,
    #[serde(default)]
    params: Option<Value>,
}

/// Federated upstream MCP server managed behind Fylgia's governance pipeline.
#[derive(Clone)]
pub struct UpstreamMcpServer {
    pub server_name: String,
    pub prefix_tools: bool,
    pub server: Arc<McpServer>,
}

/// Local MCP JSON-RPC 2.0 gateway exposing explicit `MemoryService`, live
/// Cross-Harness `AgentBus` + Blackboard + ACP delegation + advisory `WorkspaceLock`
/// coordination, read-only Fylgia introspection tools, AND governed multiplexing/proxying
/// for external upstream MCP servers.
#[derive(Clone)]
pub struct McpGateway {
    memory: MemoryService,
    agent_bus: AgentBus,
    acp_router: AcpRouter,
    initialized: Arc<AtomicBool>,
    introspection: McpIntrospectionConfig,
    delegate_to_daemon: bool,
    upstream_servers: Vec<UpstreamMcpServer>,
    proxy_only: bool,
    dlp_scanner: DlpScanner,
    tool_firewall: Arc<ToolFirewall>,
    audit_logger: Option<Arc<AuditLogger>>,
    caller_agent_id: String,
    sandbox_executor: Option<Arc<crate::executor::CodeExecutor>>,
}

impl McpGateway {
    /// Create a new [`McpGateway`] backed by `memory`.
    pub fn new(memory: MemoryService) -> Self {
        let agent_bus = AgentBus::new();
        let acp_router = AcpRouter::new(agent_bus.clone());
        Self {
            memory,
            agent_bus,
            acp_router,
            initialized: Arc::new(AtomicBool::new(false)),
            introspection: McpIntrospectionConfig::default(),
            delegate_to_daemon: false,
            upstream_servers: Vec::new(),
            proxy_only: false,
            dlp_scanner: DlpScanner::default(),
            tool_firewall: Arc::new(ToolFirewall::new(ToolFirewallConfig::default(), Vec::new())),
            audit_logger: None,
            caller_agent_id: "mcp".to_string(),
            sandbox_executor: None,
        }
    }

    /// Opt-in: expose the governed sandboxed `fylgia_exec` MCP tool (gated by ToolFirewall,
    /// OS sandbox isolation, outbound DLP redaction, and hash-chained `audit.jsonl`).
    pub fn with_sandbox_executor(mut self, executor: Arc<crate::executor::CodeExecutor>) -> Self {
        self.sandbox_executor = Some(executor);
        self
    }

    /// Create a new [`McpGateway`] with explicit introspection path overrides.
    #[allow(dead_code)]
    pub fn with_introspection(
        memory: MemoryService,
        introspection: McpIntrospectionConfig,
    ) -> Self {
        let delegate = introspection.socket_path.is_some();
        let mut gw = Self::new(memory);
        gw.introspection = introspection;
        gw.delegate_to_daemon = delegate;
        gw
    }

    /// Attach a persistent `flock`-safe [`AgentBus`] (used when daemon is offline or in proxy mode).
    pub fn with_agent_bus(mut self, agent_bus: AgentBus) -> Self {
        self.acp_router = AcpRouter::new(agent_bus.clone());
        self.agent_bus = agent_bus;
        self
    }

    /// Configure DLP scanner, ToolFirewall, AuditLogger, and calling agent ID for governed upstream MCP calls.
    pub fn with_governance(
        mut self,
        dlp_scanner: DlpScanner,
        tool_firewall: Arc<ToolFirewall>,
        audit_logger: Option<Arc<AuditLogger>>,
        caller_agent_id: impl Into<String>,
    ) -> Self {
        self.dlp_scanner = dlp_scanner;
        self.tool_firewall = tool_firewall;
        self.audit_logger = audit_logger;
        let id = caller_agent_id.into();
        if !id.trim().is_empty() {
            self.caller_agent_id = id.trim().to_string();
        }
        self
    }

    /// Register an upstream external MCP server to federate/govern through this gateway.
    /// When `prefix_tools` is true, tools are exposed as `<server_name>__<tool_name>`.
    pub fn with_upstream_server(
        mut self,
        server_name: impl Into<String>,
        server: Arc<McpServer>,
        prefix_tools: bool,
    ) -> Self {
        self.upstream_servers.push(UpstreamMcpServer {
            server_name: server_name.into(),
            prefix_tools,
            server,
        });
        self
    }

    /// When true (`fylgia mcp-proxy`), expose only federated upstream MCP server tools without built-in memory/bus tools.
    pub fn with_proxy_only(mut self, proxy_only: bool) -> Self {
        self.proxy_only = proxy_only;
        self
    }

    /// Enable delegating memory & AgentBus calls to the running `fylgia serve` daemon
    /// over Unix IPC (with automatic local fallback when the daemon is stopped).
    pub fn with_daemon_delegation(mut self, enabled: bool) -> Self {
        self.delegate_to_daemon = enabled;
        self
    }

    /// Override the IPC socket path used by introspection, memory, and AgentBus tools.
    pub fn with_socket_path(mut self, socket_path: impl Into<String>) -> Self {
        self.introspection.socket_path = Some(socket_path.into());
        self.delegate_to_daemon = true;
        self
    }

    /// Override the `discovery.json` path read by `mycel_status`.
    #[allow(dead_code)]
    pub fn with_discovery_path(mut self, discovery_path: impl Into<PathBuf>) -> Self {
        self.introspection.discovery_path = Some(discovery_path.into());
        self
    }

    /// Override the `config.toml` path read by `mycel_list_models` / `mycel_policy_info`.
    #[allow(dead_code)]
    pub fn with_config_path(mut self, config_path: impl Into<PathBuf>) -> Self {
        self.introspection.config_path = Some(config_path.into());
        self
    }

    /// Whether `notifications/initialized` has been received.
    #[allow(dead_code)]
    pub fn is_initialized(&self) -> bool {
        self.initialized.load(Ordering::SeqCst)
    }

    /// Run the newline-delimited JSON-RPC 2.0 server on process stdin/stdout.
    pub async fn run_stdio(&self) -> Result<()> {
        let stdin = BufReader::new(tokio::io::stdin());
        let stdout = tokio::io::stdout();
        self.run_with_io(stdin, stdout).await
    }

    /// Run the newline-delimited JSON-RPC 2.0 loop over arbitrary async I/O streams.
    pub async fn run_with_io<R, W>(&self, reader: R, mut writer: W) -> Result<()>
    where
        R: AsyncBufRead + Unpin,
        W: AsyncWrite + Unpin,
    {
        let mut lines = reader.lines();
        while let Some(line) = lines.next_line().await? {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(response_json) = self.handle_line(trimmed).await {
                writer.write_all(response_json.as_bytes()).await?;
                writer.write_all(b"\n").await?;
                writer.flush().await?;
            }
        }
        Ok(())
    }

    /// Process a single raw JSON-RPC line and return an optional serialized response line.
    pub async fn handle_line(&self, line: &str) -> Option<String> {
        let incoming: IncomingJsonRpc = match serde_json::from_str(line) {
            Ok(msg) => msg,
            Err(err) => {
                let err_payload = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": {
                        "code": error_codes::PARSE_ERROR,
                        "message": format!("Parse error: {err}"),
                    }
                });
                return serde_json::to_string(&err_payload).ok();
            }
        };

        if incoming.jsonrpc.as_deref() != Some("2.0") {
            return serialize_null_id_error(
                incoming.id.as_ref(),
                error_codes::INVALID_REQUEST,
                "Invalid Request: jsonrpc must be \"2.0\"",
            );
        }

        let Some(method) = incoming.method.filter(|m| !m.trim().is_empty()) else {
            return serialize_null_id_error(
                incoming.id.as_ref(),
                error_codes::INVALID_REQUEST,
                "Invalid Request: missing method",
            );
        };

        // Notifications never produce a JSON-RPC response.
        if method == "notifications/initialized" || method == "initialized" {
            self.initialized.store(true, Ordering::SeqCst);
            return None;
        }
        if method.starts_with("notifications/") {
            return None;
        }

        let Some(raw_id) = incoming.id else {
            // Notification without response required.
            return None;
        };

        let req_id = match parse_request_id(&raw_id) {
            Some(id) => id,
            None => {
                return serialize_null_id_error(
                    Some(&raw_id),
                    error_codes::INVALID_REQUEST,
                    "Invalid Request: id must be a string or non-negative integer",
                );
            }
        };

        let response = self
            .dispatch_request(req_id, &method, incoming.params)
            .await;
        serde_json::to_string(&response).ok()
    }

    async fn dispatch_request(
        &self,
        id: RequestId,
        method: &str,
        params: Option<Value>,
    ) -> JsonRpcResponse {
        match method {
            "initialize" => self.handle_initialize(id, params),
            "ping" => ok_response(id, json!({})),
            "tools/list" => self.handle_tools_list(id).await,
            "tools/call" => self.handle_tools_call(id, params).await,
            _ => err_response(
                id,
                error_codes::METHOD_NOT_FOUND,
                format!("Method not found: {method}"),
            ),
        }
    }

    fn handle_initialize(&self, id: RequestId, params: Option<Value>) -> JsonRpcResponse {
        let requested_version = params
            .and_then(|v| serde_json::from_value::<InitializeParams>(v).ok())
            .map(|p| p.protocol_version);

        let protocol_version = match requested_version.as_deref() {
            Some(v) if SUPPORTED_PROTOCOL_VERSIONS.contains(&v) => v.to_string(),
            _ => DEFAULT_PROTOCOL_VERSION.to_string(),
        };

        let result = InitializeResult {
            protocol_version,
            capabilities: ServerCapabilities {
                tools: Some(ToolsCapability {
                    list_changed: false,
                }),
                resources: None,
                prompts: None,
            },
            server_info: ServerInfo {
                name: "fylgia-mcp".to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
            },
        };

        match serde_json::to_value(result) {
            Ok(val) => ok_response(id, val),
            Err(err) => err_response(id, error_codes::INTERNAL_ERROR, err.to_string()),
        }
    }

    async fn handle_tools_list(&self, id: RequestId) -> JsonRpcResponse {
        let mut tools = if self.proxy_only {
            Vec::new()
        } else {
            let mut base = all_tool_definitions();
            if self.sandbox_executor.is_some() {
                base.push(McpTool {
                    name: "fylgia_exec".to_string(),
                    description: "Opt-in governed sandboxed code execution (bwrap/Seatbelt/Podman + ToolFirewall + outbound DLP redaction + audit ledger).".to_string(),
                    input_schema: json!({
                        "type": "object",
                        "properties": {
                            "code": { "type": "string", "description": "Code or shell script to execute inside Fylgia's sandbox." },
                            "language": { "type": "string", "enum": ["shell", "bash", "python", "javascript"], "description": "Optional explicit language override." }
                        },
                        "required": ["code"]
                    }),
                });
            }
            base
        };
        for upstream in &self.upstream_servers {
            let upstream_tools = upstream.server.get_tools().await;
            for mut tool in upstream_tools {
                if upstream.prefix_tools {
                    tool.name = format!("{}__{}", upstream.server_name, tool.name);
                }
                if !tool.description.contains("[fylgia-governed]") {
                    tool.description = format!(
                        "{} [fylgia-governed: {}]",
                        tool.description, upstream.server_name
                    );
                }
                tools.push(tool);
            }
        }
        let result = ListToolsResult { tools };
        match serde_json::to_value(result) {
            Ok(val) => ok_response(id, val),
            Err(err) => err_response(id, error_codes::INTERNAL_ERROR, err.to_string()),
        }
    }

    async fn handle_tools_call(&self, id: RequestId, params: Option<Value>) -> JsonRpcResponse {
        let Some(raw_params) = params else {
            return err_response(id, error_codes::INVALID_PARAMS, "Missing params");
        };

        let call: CallToolParams = match serde_json::from_value(raw_params) {
            Ok(c) => c,
            Err(err) => {
                return err_response(
                    id,
                    error_codes::INVALID_PARAMS,
                    format!("Invalid tools/call params: {err}"),
                );
            }
        };

        let tool_result = if !self.proxy_only {
            match call.name.as_str() {
                "memory_search" => Some(self.tool_memory_search(&call.arguments).await),
                "memory_add" => Some(self.tool_memory_add(&call.arguments).await),
                "memory_get" => Some(self.tool_memory_get(&call.arguments).await),
                "memory_list" => Some(self.tool_memory_list(&call.arguments).await),
                "memory_update" => Some(self.tool_memory_update(&call.arguments).await),
                "memory_set_sync_policy" => {
                    Some(self.tool_memory_set_sync_policy(&call.arguments).await)
                }
                "memory_forget" => Some(self.tool_memory_forget(&call.arguments).await),
                "memory_stats" => Some(self.tool_memory_stats().await),
                "agent_register" => Some(self.tool_agent_register(&call.arguments).await),
                "agent_list" => Some(self.tool_agent_list().await),
                "agent_send" => Some(self.tool_agent_send(&call.arguments).await),
                "agent_read" => Some(self.tool_agent_read(&call.arguments).await),
                "workspace_lock" => Some(self.tool_workspace_lock(&call.arguments).await),
                "workspace_unlock" => Some(self.tool_workspace_unlock(&call.arguments).await),
                "workspace_locks" => Some(self.tool_workspace_locks().await),
                "blackboard_set" => Some(self.tool_blackboard_set(&call.arguments).await),
                "blackboard_get" => Some(self.tool_blackboard_get(&call.arguments).await),
                "blackboard_list" => Some(self.tool_blackboard_list(&call.arguments).await),
                "blackboard_delete" => Some(self.tool_blackboard_delete(&call.arguments).await),
                "agent_delegate" => Some(self.tool_agent_delegate(&call.arguments).await),
                "agent_delegations" => Some(self.tool_agent_delegations().await),
                "fylgia_status" | "mycel_status" => Some(self.tool_fylgia_status().await),
                "fylgia_spend_report" | "mycel_spend_report" => {
                    Some(self.tool_fylgia_spend_report().await)
                }
                "fylgia_list_models" | "mycel_list_models" => {
                    Some(self.tool_fylgia_list_models().await)
                }
                "fylgia_policy_info" | "mycel_policy_info" => {
                    Some(self.tool_fylgia_policy_info().await)
                }
                "fylgia_exec" if self.sandbox_executor.is_some() => {
                    Some(self.tool_fylgia_exec(&call.arguments).await)
                }
                _ => None,
            }
        } else {
            None
        };

        let tool_result = match tool_result {
            Some(res) => res,
            None => match self
                .dispatch_governed_upstream_tool(&call.name, &call.arguments)
                .await
            {
                Some(res) => res,
                None => {
                    return err_response(
                        id,
                        error_codes::INVALID_PARAMS,
                        format!("Unknown tool: {}", call.name),
                    );
                }
            },
        };

        match tool_result {
            Ok(res) => match serde_json::to_value(res) {
                Ok(val) => ok_response(id, val),
                Err(err) => err_response(id, error_codes::INTERNAL_ERROR, err.to_string()),
            },
            Err(ToolArgError::InvalidParams(msg)) => {
                err_response(id, error_codes::INVALID_PARAMS, msg)
            }
            Err(ToolArgError::Execution(msg)) => {
                let res = CallToolResult {
                    content: vec![ToolContent::Text { text: msg }],
                    is_error: true,
                };
                match serde_json::to_value(res) {
                    Ok(val) => ok_response(id, val),
                    Err(err) => err_response(id, error_codes::INTERNAL_ERROR, err.to_string()),
                }
            }
        }
    }

    async fn try_daemon_ipc(
        &self,
        req: &IpcRequest,
    ) -> Option<std::result::Result<IpcResponse, String>> {
        if !self.delegate_to_daemon {
            return None;
        }
        let socket_path = self.resolve_socket_path();
        if !std::path::Path::new(&socket_path).exists() {
            return None;
        }
        match tokio::time::timeout(
            IPC_PROBE_TIMEOUT,
            crate::cli::send_request(&socket_path, req, None),
        )
        .await
        {
            Ok(Ok(IpcResponse::Error { message })) => Some(Err(message)),
            Ok(Ok(resp)) => Some(Ok(resp)),
            Ok(Err(_)) | Err(_) => None, // Daemon unreachable -> fall back to local flock store
        }
    }

    async fn tool_memory_search(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let query = required_non_empty_str(args, "query")?;
        let scope = optional_scope(args, "scope")?;
        let limit = optional_limit(args, "limit", DEFAULT_SEARCH_LIMIT)?;

        let hits = if let Some(res) = self
            .try_daemon_ipc(&IpcRequest::MemorySearch {
                query: query.clone(),
                scope: scope.clone(),
                limit,
            })
            .await
        {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::MemorySearchResults { results } => results,
                _ => self.memory.search(&query, scope.as_ref(), limit).await,
            }
        } else {
            self.memory.search(&query, scope.as_ref(), limit).await
        };
        let payload = json!({
            "query": query,
            "scope": scope.as_ref().map(MemoryScope::as_label),
            "count": hits.len(),
            "results": hits,
        });
        json_text_result(&payload)
    }

    async fn tool_memory_add(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let content = required_non_empty_str(args, "content")?;
        let scope = optional_scope(args, "scope")?.unwrap_or(MemoryScope::Global);
        let tags = optional_string_vec(args, "tags")?;
        let source_client =
            optional_str(args, "source_client")?.unwrap_or_else(|| "mcp".to_string());
        let sync_policy =
            optional_sync_policy(args, "sync_policy")?.unwrap_or(SyncPolicy::DeviceLocal);

        let record = if let Some(res) = self
            .try_daemon_ipc(&IpcRequest::MemoryAdd {
                content: content.clone(),
                scope: scope.clone(),
                tags: tags.clone(),
                source_client: source_client.clone(),
                sync_policy,
            })
            .await
        {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::MemoryRecord { record: Some(rec) } => rec,
                _ => self
                    .memory
                    .add_with_policy(&content, scope, tags, &source_client, sync_policy)
                    .await
                    .map_err(|e| ToolArgError::Execution(e.to_string()))?,
            }
        } else {
            self.memory
                .add_with_policy(&content, scope, tags, &source_client, sync_policy)
                .await
                .map_err(|e| ToolArgError::Execution(e.to_string()))?
        };

        json_text_result(&record)
    }

    async fn tool_memory_get(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let id = required_non_empty_str(args, "id")?;
        let found = if let Some(res) = self
            .try_daemon_ipc(&IpcRequest::MemoryGet { id: id.clone() })
            .await
        {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::MemoryRecord { record } => record,
                _ => self.memory.get(&id).await,
            }
        } else {
            self.memory.get(&id).await
        };
        match found {
            Some(record) => json_text_result(&json!({ "found": true, "memory": record })),
            None => json_text_result(&json!({ "found": false, "id": id })),
        }
    }

    async fn tool_memory_list(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let scope = optional_scope(args, "scope")?;
        let limit = optional_limit(args, "limit", DEFAULT_LIST_LIMIT)?;

        let memories = if let Some(res) = self
            .try_daemon_ipc(&IpcRequest::MemoryList {
                scope: scope.clone(),
                limit,
            })
            .await
        {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::MemoryRecords { records } => records,
                _ => self.memory.list(scope.as_ref(), limit).await,
            }
        } else {
            self.memory.list(scope.as_ref(), limit).await
        };
        let payload = json!({
            "scope": scope.as_ref().map(MemoryScope::as_label),
            "count": memories.len(),
            "memories": memories,
        });
        json_text_result(&payload)
    }

    async fn tool_memory_update(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let id = required_non_empty_str(args, "id")?;
        let content = optional_str(args, "content")?;
        let scope = optional_scope(args, "scope")?;
        let tags = if args.contains_key("tags") {
            Some(optional_string_vec(args, "tags")?)
        } else {
            None
        };
        let source_client = optional_str(args, "source_client")?;

        let updated = if let Some(res) = self
            .try_daemon_ipc(&IpcRequest::MemoryUpdate {
                id: id.clone(),
                content: content.clone(),
                scope: scope.clone(),
                tags: tags.clone(),
                source_client: source_client.clone(),
            })
            .await
        {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::MemoryRecord { record } => record,
                _ => self
                    .memory
                    .update(
                        &id,
                        content.as_deref(),
                        scope,
                        tags,
                        source_client.as_deref(),
                    )
                    .await
                    .map_err(|e| ToolArgError::Execution(e.to_string()))?,
            }
        } else {
            self.memory
                .update(
                    &id,
                    content.as_deref(),
                    scope,
                    tags,
                    source_client.as_deref(),
                )
                .await
                .map_err(|e| ToolArgError::Execution(e.to_string()))?
        };

        match updated {
            Some(record) => json_text_result(&json!({ "updated": true, "memory": record })),
            None => json_text_result(&json!({ "updated": false, "id": id })),
        }
    }

    async fn tool_memory_set_sync_policy(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let id = required_non_empty_str(args, "id")?;
        let sync_policy = optional_sync_policy(args, "sync_policy")?
            .ok_or_else(|| ToolArgError::InvalidParams("Missing required 'sync_policy'".into()))?;

        let updated = if let Some(res) = self
            .try_daemon_ipc(&IpcRequest::MemorySetSyncPolicy {
                id: id.clone(),
                sync_policy,
            })
            .await
        {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::MemoryRecord { record } => record,
                _ => self
                    .memory
                    .set_sync_policy(&id, sync_policy)
                    .await
                    .map_err(|e| ToolArgError::Execution(e.to_string()))?,
            }
        } else {
            self.memory
                .set_sync_policy(&id, sync_policy)
                .await
                .map_err(|e| ToolArgError::Execution(e.to_string()))?
        };

        match updated {
            Some(record) => json_text_result(&json!({ "updated": true, "memory": record })),
            None => json_text_result(&json!({ "updated": false, "id": id })),
        }
    }

    async fn tool_memory_forget(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let id = required_non_empty_str(args, "id")?;
        let deleted = if let Some(res) = self
            .try_daemon_ipc(&IpcRequest::MemoryForget { id: id.clone() })
            .await
        {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::MemoryForgotten { removed } => removed,
                _ => self
                    .memory
                    .forget(&id)
                    .await
                    .map_err(|e| ToolArgError::Execution(e.to_string()))?,
            }
        } else {
            self.memory
                .forget(&id)
                .await
                .map_err(|e| ToolArgError::Execution(e.to_string()))?
        };
        json_text_result(&json!({ "deleted": deleted, "id": id }))
    }

    async fn tool_memory_stats(&self) -> std::result::Result<CallToolResult, ToolArgError> {
        let stats = if let Some(res) = self.try_daemon_ipc(&IpcRequest::MemoryStats).await {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::MemoryStats { stats } => stats,
                _ => self.memory.stats().await,
            }
        } else {
            self.memory.stats().await
        };
        json_text_result(&stats)
    }

    async fn tool_agent_register(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let agent_id = required_non_empty_str(args, "agent_id")?;
        let harness = optional_str(args, "harness")?.unwrap_or_else(|| "mcp".to_string());
        let mut reg = AgentRegistration::new(agent_id, harness);
        if let Some(name) = optional_str(args, "name")? {
            reg.name = name;
        }
        reg.workspace = optional_str(args, "workspace")?;
        reg.capabilities = optional_string_vec(args, "capabilities")?;

        let saved = if let Some(res) = self
            .try_daemon_ipc(&IpcRequest::AgentRegister {
                registration: reg.clone(),
            })
            .await
        {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::AgentRegistered { registration } => registration,
                _ => self
                    .agent_bus
                    .register(reg)
                    .map_err(|e| ToolArgError::Execution(e.to_string()))?,
            }
        } else {
            self.agent_bus
                .register(reg)
                .map_err(|e| ToolArgError::Execution(e.to_string()))?
        };
        json_text_result(&saved)
    }

    async fn tool_agent_list(&self) -> std::result::Result<CallToolResult, ToolArgError> {
        let agents = if let Some(res) = self.try_daemon_ipc(&IpcRequest::AgentList).await {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::AgentList { agents } => agents,
                _ => self.agent_bus.list_agents(),
            }
        } else {
            self.agent_bus.list_agents()
        };
        json_text_result(&json!({ "count": agents.len(), "agents": agents }))
    }

    async fn tool_agent_send(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let from_agent_id = required_non_empty_str(args, "from_agent_id")?;
        let content = required_non_empty_str(args, "content")?;
        let to_agent_id = optional_str(args, "to_agent_id")?;
        let topic = optional_str(args, "topic")?;
        let metadata = args.get("metadata").cloned().unwrap_or(Value::Null);

        let message = AgentMessage {
            message_id: String::new(),
            from_agent_id,
            to_agent_id,
            topic,
            content,
            metadata,
            created_at_utc: String::new(),
            dlp_redacted: false,
        };

        let receipt = if let Some(res) = self
            .try_daemon_ipc(&IpcRequest::AgentSend {
                message: message.clone(),
            })
            .await
        {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::AgentMessageSent { receipt } => receipt,
                _ => self
                    .agent_bus
                    .send(message)
                    .map_err(|e| ToolArgError::Execution(e.to_string()))?,
            }
        } else {
            self.agent_bus
                .send(message)
                .map_err(|e| ToolArgError::Execution(e.to_string()))?
        };
        json_text_result(&receipt)
    }

    async fn tool_agent_read(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let agent_id = required_non_empty_str(args, "agent_id")?;
        let limit = optional_limit(args, "limit", 20)?;
        let peek = args.get("peek").and_then(|v| v.as_bool()).unwrap_or(false);

        let messages = if let Some(res) = self
            .try_daemon_ipc(&IpcRequest::AgentReadInbox {
                agent_id: agent_id.clone(),
                limit,
                peek,
            })
            .await
        {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::AgentInbox { messages } => messages,
                _ => {
                    if peek {
                        self.agent_bus.peek_inbox(&agent_id, limit)
                    } else {
                        self.agent_bus
                            .read_inbox(&agent_id, limit)
                            .map_err(|e| ToolArgError::Execution(e.to_string()))?
                    }
                }
            }
        } else if peek {
            self.agent_bus.peek_inbox(&agent_id, limit)
        } else {
            self.agent_bus
                .read_inbox(&agent_id, limit)
                .map_err(|e| ToolArgError::Execution(e.to_string()))?
        };
        json_text_result(&json!({ "count": messages.len(), "messages": messages }))
    }

    async fn tool_workspace_lock(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let resource = required_non_empty_str(args, "resource")?;
        let owner_agent_id = required_non_empty_str(args, "owner_agent_id")?;
        let ttl_secs = args
            .get("ttl_secs")
            .and_then(|v| v.as_u64())
            .unwrap_or(120)
            .clamp(5, 3600);

        let lock = if let Some(res) = self
            .try_daemon_ipc(&IpcRequest::WorkspaceLockAcquire {
                resource: resource.clone(),
                owner_agent_id: owner_agent_id.clone(),
                ttl_secs,
            })
            .await
        {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::WorkspaceLock { lock } => lock,
                _ => self
                    .agent_bus
                    .acquire_lock(&resource, &owner_agent_id, ttl_secs)
                    .map_err(|e| ToolArgError::Execution(e.to_string()))?,
            }
        } else {
            self.agent_bus
                .acquire_lock(&resource, &owner_agent_id, ttl_secs)
                .map_err(|e| ToolArgError::Execution(e.to_string()))?
        };
        json_text_result(&lock)
    }

    async fn tool_workspace_unlock(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let resource = required_non_empty_str(args, "resource")?;
        let owner_agent_id = required_non_empty_str(args, "owner_agent_id")?;

        let released = if let Some(res) = self
            .try_daemon_ipc(&IpcRequest::WorkspaceLockRelease {
                resource: resource.clone(),
                owner_agent_id: owner_agent_id.clone(),
            })
            .await
        {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::WorkspaceLockReleased { released } => released,
                _ => self
                    .agent_bus
                    .release_lock(&resource, &owner_agent_id)
                    .map_err(|e| ToolArgError::Execution(e.to_string()))?,
            }
        } else {
            self.agent_bus
                .release_lock(&resource, &owner_agent_id)
                .map_err(|e| ToolArgError::Execution(e.to_string()))?
        };
        json_text_result(&json!({ "released": released, "resource": resource }))
    }

    async fn tool_workspace_locks(&self) -> std::result::Result<CallToolResult, ToolArgError> {
        let locks = if let Some(res) = self.try_daemon_ipc(&IpcRequest::WorkspaceLockList).await {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::WorkspaceLocks { locks } => locks,
                _ => self.agent_bus.list_locks(),
            }
        } else {
            self.agent_bus.list_locks()
        };
        json_text_result(&json!({ "count": locks.len(), "locks": locks }))
    }

    async fn tool_blackboard_set(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let key = required_non_empty_str(args, "key")?;
        let value = args
            .get("value")
            .cloned()
            .ok_or_else(|| ToolArgError::InvalidParams("Missing required field: value".into()))?;
        let author =
            optional_str(args, "author_agent_id")?.unwrap_or_else(|| self.caller_agent_id.clone());

        let entry = if let Some(res) = self
            .try_daemon_ipc(&IpcRequest::BlackboardSet {
                key: key.clone(),
                value: value.clone(),
                author_agent_id: author.clone(),
            })
            .await
        {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::BlackboardEntry { entry: Some(e) } => e,
                _ => self
                    .agent_bus
                    .blackboard_set(&key, value, &author)
                    .map_err(|e| ToolArgError::Execution(e.to_string()))?,
            }
        } else {
            let _ = self.agent_bus.reload_from_disk();
            self.agent_bus
                .blackboard_set(&key, value, &author)
                .map_err(|e| ToolArgError::Execution(e.to_string()))?
        };
        json_text_result(&entry)
    }

    async fn tool_blackboard_get(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let key = required_non_empty_str(args, "key")?;
        let entry = if let Some(res) = self
            .try_daemon_ipc(&IpcRequest::BlackboardGet { key: key.clone() })
            .await
        {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::BlackboardEntry { entry } => entry,
                _ => self.agent_bus.blackboard_get(&key),
            }
        } else {
            let _ = self.agent_bus.reload_from_disk();
            self.agent_bus.blackboard_get(&key)
        };
        json_text_result(&json!({ "found": entry.is_some(), "entry": entry }))
    }

    async fn tool_blackboard_list(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let prefix = optional_str(args, "prefix")?;
        let entries = if let Some(res) = self
            .try_daemon_ipc(&IpcRequest::BlackboardList {
                prefix: prefix.clone(),
            })
            .await
        {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::BlackboardEntries { entries } => entries,
                _ => self.agent_bus.blackboard_list(prefix.as_deref()),
            }
        } else {
            let _ = self.agent_bus.reload_from_disk();
            self.agent_bus.blackboard_list(prefix.as_deref())
        };
        json_text_result(&json!({ "count": entries.len(), "entries": entries }))
    }

    async fn tool_blackboard_delete(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let key = required_non_empty_str(args, "key")?;
        let removed = if let Some(res) = self
            .try_daemon_ipc(&IpcRequest::BlackboardDelete { key: key.clone() })
            .await
        {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::BlackboardDeleted { removed } => removed,
                _ => self
                    .agent_bus
                    .blackboard_delete(&key)
                    .map_err(|e| ToolArgError::Execution(e.to_string()))?,
            }
        } else {
            let _ = self.agent_bus.reload_from_disk();
            self.agent_bus
                .blackboard_delete(&key)
                .map_err(|e| ToolArgError::Execution(e.to_string()))?
        };
        json_text_result(&json!({ "removed": removed, "key": key }))
    }

    async fn tool_agent_delegate(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let from_agent_id = required_non_empty_str(args, "from_agent_id")?;
        let target_agent_id = required_non_empty_str(args, "target_agent_id")?;
        let task_prompt = required_non_empty_str(args, "task")?;
        let max_cost_usd = args.get("max_cost_usd").and_then(|v| v.as_f64());
        let timeout_secs = args.get("timeout_secs").and_then(|v| v.as_u64());
        let workspace_lock_resource = optional_str(args, "workspace_lock_resource")?;

        let params = AcpDelegateParams {
            from_agent_id,
            target_agent_id,
            task_prompt,
            max_cost_usd,
            timeout_secs,
            workspace_lock_resource,
            context: args.get("context").cloned().unwrap_or(Value::Null),
        };

        let result = if let Some(res) = self
            .try_daemon_ipc(&IpcRequest::AcpDelegate {
                params: params.clone(),
            })
            .await
        {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::AcpDelegated { result } => result,
                _ => self
                    .acp_router
                    .delegate(params)
                    .map_err(|e| ToolArgError::Execution(e.message))?,
            }
        } else {
            self.acp_router
                .delegate(params)
                .map_err(|e| ToolArgError::Execution(e.message))?
        };
        json_text_result(&result)
    }

    async fn tool_agent_delegations(&self) -> std::result::Result<CallToolResult, ToolArgError> {
        let delegations = if let Some(res) = self.try_daemon_ipc(&IpcRequest::AcpDelegations).await
        {
            match res.map_err(ToolArgError::Execution)? {
                IpcResponse::AcpDelegations { delegations } => delegations,
                _ => self.acp_router.list_delegations(),
            }
        } else {
            self.acp_router.list_delegations()
        };
        json_text_result(&json!({ "count": delegations.len(), "delegations": delegations }))
    }

    /// 6-stage governance pipeline for federated/proxied upstream external MCP tool calls:
    ///   1. Inbound DLP (redact or block secrets in tool arguments)
    ///   2. ToolFirewall (block critical destructive/exfil/denied tool invocations)
    ///   3. Cross-agent WorkspaceLock write guard (`Warn` or `Block`)
    ///   4. Forward sanitized call to upstream external `McpServer`
    ///   5. Outbound DLP (redact leaked secrets from upstream MCP tool output before returning to LLM)
    ///   6. Tamper-evident hash-chained `audit.jsonl` record
    async fn tool_fylgia_exec(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let Some(executor) = &self.sandbox_executor else {
            return Err(ToolArgError::Execution(
                "fylgia_exec is disabled (start with `fylgia mcp-server --enable-exec`)"
                    .to_string(),
            ));
        };
        let code = required_non_empty_str(args, "code")?;
        let explicit_lang = match optional_str(args, "language")? {
            Some(name) => Some(crate::executor::Language::from_name(&name).ok_or_else(|| {
                ToolArgError::InvalidParams(format!(
                    "unsupported language '{name}' (expected shell, bash, python, or javascript)"
                ))
            })?),
            None => None,
        };
        let started = std::time::Instant::now();

        // Gate through ToolFirewall before touching the sandbox!
        if self.tool_firewall.is_enabled() {
            let fw_args = serde_json::json!({ "command": &code }).to_string();
            let verdict = self.tool_firewall.evaluate(&[ExtractedToolCall {
                id: "fylgia_exec".to_string(),
                name: "fylgia_exec".to_string(),
                arguments: fw_args,
            }]);
            if matches!(
                verdict.action,
                ToolFirewallAction::Block | ToolFirewallAction::Confirm
            ) {
                self.record_mcp_audit(
                    "mcp_sandbox_exec_block",
                    "blocked",
                    "fylgia",
                    "fylgia_exec",
                    Vec::new(),
                    started.elapsed().as_millis() as u64,
                    Some(format!("blocked by ToolFirewall: {}", verdict.summary())),
                );
                return Err(ToolArgError::Execution(format!(
                    "Blocked by Fylgia ToolFirewall: {}",
                    verdict.summary()
                )));
            }
        }

        let report = executor
            .run_detailed_with_lang(&code, explicit_lang)
            .await
            .map_err(|e| ToolArgError::Execution(e.to_string()))?;

        // Outbound DLP scrub on stdout/stderr before returning to the LLM agent!
        let mut dlp_hits = Vec::new();
        let stdout = if self.dlp_scanner.config().enabled {
            let scan = self.dlp_scanner.scan_str(&report.stdout);
            for h in &scan.hits {
                dlp_hits.push(h.kind.as_str().to_string());
            }
            scan.redacted_text
        } else {
            report.stdout.clone()
        };
        let stderr = if self.dlp_scanner.config().enabled {
            let scan = self.dlp_scanner.scan_str(&report.stderr);
            for h in &scan.hits {
                dlp_hits.push(h.kind.as_str().to_string());
            }
            scan.redacted_text
        } else {
            report.stderr.clone()
        };

        let outcome = if report.sandbox_unavailable {
            "sandbox_unavailable"
        } else if report.timed_out {
            "timed_out"
        } else if report.succeeded() {
            "allowed"
        } else {
            "error"
        };
        self.record_mcp_audit(
            "mcp_sandbox_exec",
            outcome,
            "fylgia",
            "fylgia_exec",
            dlp_hits,
            started.elapsed().as_millis() as u64,
            Some(format!(
                "lang={:?} exit={:?} mode={:?}",
                report.language, report.exit_code, report.sandbox_mode
            )),
        );

        json_text_result(&json!({
            "language": format!("{:?}", report.language),
            "sandbox_mode": format!("{:?}", report.sandbox_mode),
            "exit_code": report.exit_code,
            "timed_out": report.timed_out,
            "sandbox_unavailable": report.sandbox_unavailable,
            "duration_ms": report.duration_ms,
            "stdout": stdout,
            "stderr": stderr,
        }))
    }

    async fn dispatch_governed_upstream_tool(
        &self,
        requested_name: &str,
        raw_args: &HashMap<String, Value>,
    ) -> Option<std::result::Result<CallToolResult, ToolArgError>> {
        if self.upstream_servers.is_empty() {
            return None;
        }

        // Resolve matching upstream server and unprefixed tool name.
        let mut target: Option<(&UpstreamMcpServer, String)> = None;
        for upstream in &self.upstream_servers {
            if upstream.prefix_tools {
                let prefix = format!("{}__", upstream.server_name);
                if let Some(real_name) = requested_name.strip_prefix(&prefix) {
                    target = Some((upstream, real_name.to_string()));
                    break;
                }
            } else {
                let tools = upstream.server.get_tools().await;
                if tools.iter().any(|t| t.name == requested_name) {
                    target = Some((upstream, requested_name.to_string()));
                    break;
                }
            }
        }
        let (upstream, real_tool_name) = target?;
        let started = std::time::Instant::now();

        // Stage 1: Inbound DLP scan on tool arguments.
        let mut args_val = Value::Object(
            raw_args
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        );
        let mut dlp_hit_labels: Vec<String> = Vec::new();
        if self.dlp_scanner.config().enabled {
            let (hits, _) = self.dlp_scanner.scan_and_redact_json(&mut args_val);
            if !hits.is_empty() {
                for h in &hits {
                    dlp_hit_labels.push(h.kind.as_str().to_string());
                }
                if self.dlp_scanner.config().action == DlpAction::Block {
                    self.record_mcp_audit(
                        "mcp_dlp_block",
                        "blocked",
                        &upstream.server_name,
                        &real_tool_name,
                        dlp_hit_labels,
                        started.elapsed().as_millis() as u64,
                        Some(format!(
                            "server={} tool={} blocked by inbound MCP DLP",
                            upstream.server_name, real_tool_name
                        )),
                    );
                    return Some(Err(ToolArgError::Execution(format!(
                        "Blocked by Fylgia MCP DLP: secret detected in arguments for '{}'",
                        requested_name
                    ))));
                }
            }
        }

        // Stage 2: ToolFirewall evaluation on the upstream tool invocation.
        let args_str = serde_json::to_string(&args_val).unwrap_or_default();
        let extracted = vec![ExtractedToolCall {
            id: String::new(),
            name: real_tool_name.clone(),
            arguments: args_str,
        }];
        if self.tool_firewall.is_enabled() {
            let verdict = self.tool_firewall.evaluate(&extracted);
            if verdict.is_blocking() {
                self.record_mcp_audit(
                    "mcp_tool_firewall_block",
                    "blocked",
                    &upstream.server_name,
                    &real_tool_name,
                    dlp_hit_labels,
                    started.elapsed().as_millis() as u64,
                    Some(format!(
                        "server={} {}",
                        upstream.server_name,
                        verdict.summary()
                    )),
                );
                return Some(Err(ToolArgError::Execution(format!(
                    "Blocked by Fylgia MCP tool-call firewall ({}): {}",
                    upstream.server_name,
                    verdict.summary()
                ))));
            }
        }

        // Stage 3: Cross-agent WorkspaceLock write guard.
        let mut lock_warning_note: Option<String> = None;
        let active_locks = if let Some(Ok(IpcResponse::WorkspaceLocks { locks })) =
            self.try_daemon_ipc(&IpcRequest::WorkspaceLockList).await
        {
            locks
        } else {
            let _ = self.agent_bus.reload_from_disk();
            self.agent_bus.list_locks()
        };
        if let Some(lock_verdict) = self.tool_firewall.evaluate_workspace_locks(
            &extracted,
            &self.caller_agent_id,
            &active_locks,
        ) {
            if lock_verdict.action == ToolFirewallAction::Block {
                self.record_mcp_audit(
                    "mcp_workspace_lock_block",
                    "blocked",
                    &upstream.server_name,
                    &real_tool_name,
                    dlp_hit_labels,
                    started.elapsed().as_millis() as u64,
                    Some(format!(
                        "server={} {}",
                        upstream.server_name,
                        lock_verdict.summary()
                    )),
                );
                return Some(Err(ToolArgError::Execution(format!(
                    "Blocked by Fylgia workspace lock guard: {}",
                    lock_verdict.summary()
                ))));
            }
            lock_warning_note = Some(format!(
                "[Fylgia Workspace Lock Warning: {}]",
                lock_verdict.summary()
            ));
        }

        // Stage 4: Invoke upstream external MCP server.
        let args_map: HashMap<String, Value> = match args_val {
            Value::Object(map) => map.into_iter().collect(),
            _ => HashMap::new(),
        };
        let mut result = match upstream.server.call_tool(&real_tool_name, args_map).await {
            Ok(res) => res,
            Err(err) => {
                self.record_mcp_audit(
                    "mcp_tool_call",
                    "error",
                    &upstream.server_name,
                    &real_tool_name,
                    dlp_hit_labels,
                    started.elapsed().as_millis() as u64,
                    Some(format!("server={} error={err}", upstream.server_name)),
                );
                return Some(Err(ToolArgError::Execution(format!(
                    "Upstream MCP server '{}' failed calling '{}': {err}",
                    upstream.server_name, real_tool_name
                ))));
            }
        };

        // Stage 5: Outbound DLP scan on upstream MCP tool output before returning to LLM!
        let mut outbound_redacted = false;
        if self.dlp_scanner.config().enabled {
            for content in &mut result.content {
                if let ToolContent::Text { text } = content {
                    let scan = self.dlp_scanner.scan_str(text);
                    if !scan.hits.is_empty() {
                        outbound_redacted = true;
                        for h in &scan.hits {
                            dlp_hit_labels.push(format!("out:{}", h.kind.as_str()));
                        }
                        *text = scan.redacted_text;
                    }
                }
            }
        }
        if let Some(warn_msg) = lock_warning_note {
            result.content.push(ToolContent::Text { text: warn_msg });
        }

        // Stage 6: Hash-chained audit event.
        let outcome = if result.is_error {
            "error"
        } else if outbound_redacted || !dlp_hit_labels.is_empty() {
            "redacted"
        } else {
            "allowed"
        };
        self.record_mcp_audit(
            "mcp_tool_call",
            outcome,
            &upstream.server_name,
            &real_tool_name,
            dlp_hit_labels,
            started.elapsed().as_millis() as u64,
            Some(format!(
                "server={} tool={}",
                upstream.server_name, real_tool_name
            )),
        );

        Some(Ok(result))
    }

    #[allow(clippy::too_many_arguments)]
    fn record_mcp_audit(
        &self,
        event_type: &str,
        outcome: &str,
        server_name: &str,
        tool_name: &str,
        dlp_hits: Vec<String>,
        latency_ms: u64,
        detail: Option<String>,
    ) {
        let Some(ref audit) = self.audit_logger else {
            return;
        };
        let mut ev = AuditEvent::new(event_type, outcome);
        ev.client_id = self.caller_agent_id.clone();
        ev.provider = format!("mcp:{server_name}");
        ev.model = tool_name.to_string();
        ev.dlp_hits = dlp_hits;
        ev.latency_ms = Some(latency_ms);
        ev.detail = detail;
        let _ = audit.log(ev);
    }

    fn resolve_socket_path(&self) -> String {
        if let Some(ref s) = self.introspection.socket_path {
            return s.clone();
        }
        crate::cli::resolve_socket_path(None)
    }

    fn resolve_discovery_path(&self, socket_path: &str) -> PathBuf {
        if let Some(ref p) = self.introspection.discovery_path {
            return p.clone();
        }
        let primary = discovery_path_for_socket(socket_path);
        if primary.exists() || self.introspection.socket_path.is_some() {
            return primary;
        }
        for candidate in [
            PathBuf::from("/tmp/fylgia-discovery.json"),
            PathBuf::from("/tmp/mycel-discovery.json"),
            discovery_path_for_socket(&crate::config::default_ipc_path()),
            PathBuf::from("/run/fylgia/discovery.json"),
            PathBuf::from("/run/mycel/discovery.json"),
        ] {
            if candidate.exists() {
                return candidate;
            }
        }
        primary
    }

    fn read_discovery_manifest(
        &self,
        discovery_path: &std::path::Path,
    ) -> Option<DiscoveryManifest> {
        let raw = std::fs::read_to_string(discovery_path).ok()?;
        serde_json::from_str(&raw).ok()
    }

    fn load_effective_config(&self) -> std::result::Result<MycelConfig, String> {
        if let Some(ref explicit) = self.introspection.config_path {
            if explicit.exists() {
                return MycelConfig::load(&explicit.to_string_lossy(), false)
                    .map_err(|e| format!("failed to load config '{}': {e}", explicit.display()));
            }
            return Ok(MycelConfig::default());
        }

        for env_var in ["FYLGIA_CONFIG", "MYCEL_CONFIG"] {
            if let Ok(env_path) = std::env::var(env_var) {
                let trimmed = env_path.trim();
                if !trimmed.is_empty() && std::path::Path::new(trimmed).exists() {
                    return MycelConfig::load(trimmed, false)
                        .map_err(|e| format!("failed to load config '{trimmed}': {e}"));
                }
            }
        }

        if let Some(home) = dirs::home_dir() {
            for rel in [".config/fylgia/config.toml", ".config/mycel/config.toml"] {
                let user_cfg = home.join(rel);
                if user_cfg.exists() {
                    return MycelConfig::load(&user_cfg.to_string_lossy(), false).map_err(|e| {
                        format!("failed to load config '{}': {e}", user_cfg.display())
                    });
                }
            }
        }

        for sys_path in ["/etc/fylgia/config.toml", "/etc/mycel/config.toml"] {
            let sys_cfg = std::path::Path::new(sys_path);
            if sys_cfg.exists() {
                return MycelConfig::load(sys_path, false)
                    .map_err(|e| format!("failed to load config '{sys_path}': {e}"));
            }
        }

        Ok(MycelConfig::default())
    }

    async fn query_daemon(
        &self,
        socket_path: &str,
        request: &IpcRequest,
    ) -> std::result::Result<IpcResponse, String> {
        match tokio::time::timeout(
            IPC_PROBE_TIMEOUT,
            crate::cli::send_request(socket_path, request, None),
        )
        .await
        {
            Ok(Ok(IpcResponse::Error { message })) => Err(message),
            Ok(Ok(resp)) => Ok(resp),
            Ok(Err(e)) => Err(e.to_string()),
            Err(_) => Err("IPC request timed out".to_string()),
        }
    }

    async fn tool_fylgia_status(&self) -> std::result::Result<CallToolResult, ToolArgError> {
        let socket_path = self.resolve_socket_path();
        let discovery_path = self.resolve_discovery_path(&socket_path);
        let manifest = self.read_discovery_manifest(&discovery_path);
        let cfg = self.load_effective_config().unwrap_or_default();

        let (running, live_version, sessions, llm_model, cloud_spend_usd, error) =
            match self.query_daemon(&socket_path, &IpcRequest::Status).await {
                Ok(IpcResponse::Status {
                    version,
                    sessions,
                    llm_model,
                    cloud_spend_usd,
                    ..
                }) => (
                    true,
                    Some(version),
                    Some(sessions),
                    Some(llm_model),
                    Some(cloud_spend_usd),
                    None,
                ),
                Ok(other) => (
                    false,
                    None,
                    None,
                    None,
                    None,
                    Some(format!("unexpected IPC status response: {other:?}")),
                ),
                Err(msg) => (false, None, None, None, None, Some(msg)),
            };

        let effective_version = live_version
            .or_else(|| manifest.as_ref().map(|m| m.version.clone()))
            .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string());

        let fallback_capabilities = || {
            let mut caps = Vec::new();
            if cfg.proxy.enabled {
                caps.push("openai-chat".to_string());
                caps.push("openai-responses".to_string());
                caps.push("anthropic-messages".to_string());
                caps.push("prometheus-metrics".to_string());
            }
            if cfg.effective_dlp_config().enabled {
                caps.push("dlp".to_string());
            }
            caps.push("spend-governance".to_string());
            caps.push("mcp-memory".to_string());
            caps.push("mcp-introspection".to_string());
            caps.push(format!(
                "sandbox:{}",
                resolve_backend(cfg.sandbox.backend).as_str()
            ));
            caps
        };

        let payload = json!({
            "running": running,
            "status": if running { "running" } else { "daemon not running" },
            "version": effective_version,
            "pid": manifest.as_ref().map(|m| m.pid),
            "ipc_socket": manifest
                .as_ref()
                .map(|m| m.ipc_socket.as_str())
                .unwrap_or(socket_path.as_str()),
            "discovery_path": discovery_path.to_string_lossy(),
            "discovery_manifest_present": manifest.is_some(),
            "endpoints": {
                "openai_base_url": manifest.as_ref().and_then(|m| m.openai_base_url.clone()),
                "anthropic_base_url": manifest.as_ref().and_then(|m| m.anthropic_base_url.clone()),
                "proxy_token_path": manifest.as_ref().and_then(|m| m.proxy_token_path.clone()),
                "mcp_command": manifest
                    .as_ref()
                    .map(|m| m.mcp_command.clone())
                    .unwrap_or_else(|| vec!["fylgia".to_string(), "mcp-server".to_string()]),
            },
            "capabilities": manifest
                .as_ref()
                .map(|m| m.capabilities.clone())
                .unwrap_or_else(fallback_capabilities),
            "models": manifest.as_ref().map(|m| m.models.clone()).unwrap_or_default(),
            "sessions": sessions,
            "llm_model": llm_model,
            "cloud_spend_usd": cloud_spend_usd,
            "error": error,
        });
        json_text_result(&payload)
    }

    async fn tool_fylgia_spend_report(&self) -> std::result::Result<CallToolResult, ToolArgError> {
        let socket_path = self.resolve_socket_path();
        match self
            .query_daemon(&socket_path, &IpcRequest::SpendReport)
            .await
        {
            Ok(IpcResponse::SpendReport {
                report,
                pending_approvals,
            }) => {
                let payload = json!({
                    "daemon_running": true,
                    "date": report.date,
                    "month": report.month,
                    "daily": {
                        "spent_usd": report.spent_today_usd,
                        "soft_target_usd": report.soft_target_daily_usd,
                        "effective_target_usd": report.effective_target_daily_usd,
                        "hard_ceiling_usd": report.hard_ceiling_daily_usd,
                        "active_grants_usd": report.active_grants_usd,
                        "in_flight_usd": report.in_flight_usd,
                        "velocity_5m_usd": report.velocity_5m_usd,
                        "budget_state": report.budget_state.as_str(),
                        "consecutive_failures": report.consecutive_failures,
                    },
                    "monthly": {
                        "spent_usd": report.spent_month_usd,
                        "budget_usd": report.monthly_budget_usd,
                    },
                    "per_tier": report.tiers,
                    "by_client": report.by_client,
                    "estimated_frontier_baseline_usd": report.estimated_frontier_baseline_usd,
                    "estimated_savings_usd": report.estimated_savings_usd,
                    "pending_approvals": pending_approvals,
                });
                json_text_result(&payload)
            }
            Ok(other) => json_text_result(&json!({
                "daemon_running": false,
                "status": "daemon not running",
                "ipc_socket": socket_path,
                "message": format!("unexpected IPC spend report response: {other:?}"),
            })),
            Err(err_msg) => json_text_result(&json!({
                "daemon_running": false,
                "status": "daemon not running",
                "ipc_socket": socket_path,
                "message": err_msg,
            })),
        }
    }

    async fn tool_fylgia_list_models(&self) -> std::result::Result<CallToolResult, ToolArgError> {
        let cfg = self
            .load_effective_config()
            .map_err(ToolArgError::Execution)?;
        let socket_path = self.resolve_socket_path();

        let live_local_model = match self.query_daemon(&socket_path, &IpcRequest::Status).await {
            Ok(IpcResponse::Status { llm_model, .. }) => Some(llm_model),
            _ => None,
        };

        let (daemon_running, active_provider, active_model, providers) = match self
            .query_daemon(&socket_path, &IpcRequest::ListProviders)
            .await
        {
            Ok(IpcResponse::Providers {
                active_provider,
                active_model,
                providers,
            }) => (true, active_provider, active_model, providers),
            _ => {
                let registry = ProviderRegistry::from_config(&cfg);
                let active = registry.auto_select();
                let (ap, am) = match active {
                    Some((p, m)) => (Some(p), Some(m)),
                    None => (
                        (!cfg.cloud_provider.trim().is_empty()).then(|| cfg.cloud_provider.clone()),
                        (!cfg.cloud_model.trim().is_empty()).then(|| cfg.cloud_model.clone()),
                    ),
                };
                (false, ap, am, registry.list_summaries())
            }
        };

        let effective_local_model = live_local_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| cfg.local_model.trim());

        let virtual_aliases = vec![
            json!({
                "id": "auto",
                "tier": "auto",
                "description": "Automatic routing across local, peer-local, cheap, and frontier tiers"
            }),
            json!({
                "id": "fylgia/local",
                "tier": "local",
                "description": "Force local inference backend (Ollama / llama.cpp)"
            }),
            json!({
                "id": "fylgia/peer-local",
                "tier": "peer_local",
                "description": "Force trusted mesh peer-local inference endpoint"
            }),
            json!({
                "id": "fylgia/cheap",
                "tier": "cheap",
                "description": "Force cost-optimized cloud tier"
            }),
            json!({
                "id": "fylgia/frontier",
                "tier": "frontier",
                "description": "Force frontier cloud tier"
            }),
        ];

        let mut models = vec![
            "auto".to_string(),
            "fylgia/auto".to_string(),
            "fylgia/local".to_string(),
            "fylgia/peer-local".to_string(),
            "fylgia/cheap".to_string(),
            "fylgia/frontier".to_string(),
            "mycel/auto".to_string(),
            "mycel/local".to_string(),
            "mycel/peer-local".to_string(),
            "mycel/cheap".to_string(),
            "mycel/frontier".to_string(),
        ];
        if !effective_local_model.is_empty() && !models.iter().any(|m| m == effective_local_model) {
            models.push(effective_local_model.to_string());
        }
        if let Some(ref cm) = active_model {
            let trimmed = cm.trim();
            if !trimmed.is_empty() && !models.iter().any(|m| m == trimmed) {
                models.push(trimmed.to_string());
            }
        }

        let payload = json!({
            "daemon_running": daemon_running || live_local_model.is_some(),
            "virtual_aliases": virtual_aliases,
            "local": {
                "enabled": cfg.ai.local_enabled,
                "backend": cfg.local_backend.as_str(),
                "model": effective_local_model,
            },
            "peer_local": {
                "configured": cfg.router.effective_peer_local_url().is_some(),
                "model": cfg.router.effective_peer_local_model(),
                "allow_sensitive": cfg.router.allow_peer_local_for_sensitive,
            },
            "cloud": {
                "enabled": cfg.ai.cloud_enabled || active_provider.is_some(),
                "active_provider": active_provider,
                "active_model": active_model,
                "cheap_provider": (!cfg.router.cheap_provider.is_empty()).then_some(cfg.router.cheap_provider.as_str()),
                "cheap_model": (!cfg.router.cheap_model.is_empty()).then_some(cfg.router.cheap_model.as_str()),
                "frontier_provider": (!cfg.router.frontier_provider.is_empty()).then_some(cfg.router.frontier_provider.as_str()),
                "frontier_model": (!cfg.router.frontier_model.is_empty()).then_some(cfg.router.frontier_model.as_str()),
                "providers": providers,
            },
            "models": models,
        });
        json_text_result(&payload)
    }

    async fn tool_fylgia_policy_info(&self) -> std::result::Result<CallToolResult, ToolArgError> {
        let cfg = self
            .load_effective_config()
            .map_err(ToolArgError::Execution)?;
        let dlp = cfg.effective_dlp_config();
        let resolved_sandbox = resolve_backend(cfg.sandbox.backend);

        let socket_path = self.resolve_socket_path();
        let live_spend = match self
            .query_daemon(&socket_path, &IpcRequest::SpendReport)
            .await
        {
            Ok(IpcResponse::SpendReport { report, .. }) => Some(report),
            _ => None,
        };

        let payload = json!({
            "read_only": true,
            "dlp": {
                "enabled": dlp.enabled,
                "mode": dlp.action.as_str(),
                "min_entropy": dlp.min_entropy,
                "redact_emails": dlp.redact_emails,
                "rehydrate_responses": dlp.rehydrate_responses,
                "custom_patterns_count": dlp.custom_patterns.len(),
            },
            "spend_governance": {
                "soft_target_daily_usd": live_spend
                    .as_ref()
                    .map(|r| r.soft_target_daily_usd)
                    .unwrap_or(cfg.router.soft_target_daily_usd),
                "effective_target_daily_usd": live_spend
                    .as_ref()
                    .map(|r| r.effective_target_daily_usd),
                "hard_ceiling_daily_usd": live_spend
                    .as_ref()
                    .map(|r| r.hard_ceiling_daily_usd)
                    .unwrap_or(cfg.router.cloud_budget_daily_usd),
                "monthly_budget_usd": live_spend
                    .as_ref()
                    .map(|r| r.monthly_budget_usd)
                    .unwrap_or(cfg.policy.monthly_budget_usd),
                "max_single_call_usd": cfg.policy.max_single_call_usd,
                "single_call_confirm_usd": cfg.router.single_call_confirm_usd,
                "conserve_threshold_pct": cfg.router.conserve_threshold_pct,
                "runaway_velocity_usd_5m": cfg.router.runaway_velocity_usd_5m,
                "runaway_max_repeat_failures": cfg.router.runaway_max_repeat_failures,
                "live_budget_state": live_spend
                    .as_ref()
                    .map(|r| r.budget_state.as_str()),
                "spent_today_usd": live_spend.as_ref().map(|r| r.spent_today_usd),
                "spent_month_usd": live_spend.as_ref().map(|r| r.spent_month_usd),
            },
            "sandbox": {
                "mode": cfg.sandbox.mode.as_str(),
                "configured_backend": cfg.sandbox.backend.as_str(),
                "backend": resolved_sandbox.as_str(),
                "allow_network": cfg.sandbox.allow_network,
            },
            "org_policy": {
                "active_org_id": cfg.policy.active_org_id,
                "allowed_providers": cfg.policy.allowed_providers,
                "denied_models": cfg.policy.denied_models,
                "denied_commands_count": cfg.policy.denied_commands.len(),
            },
        });
        json_text_result(&payload)
    }
}

enum ToolArgError {
    InvalidParams(String),
    Execution(String),
}

fn json_text_result<T: serde::Serialize>(
    value: &T,
) -> std::result::Result<CallToolResult, ToolArgError> {
    let text =
        serde_json::to_string_pretty(value).map_err(|e| ToolArgError::Execution(e.to_string()))?;
    Ok(CallToolResult {
        content: vec![ToolContent::Text { text }],
        is_error: false,
    })
}

fn required_non_empty_str(
    args: &HashMap<String, Value>,
    key: &str,
) -> std::result::Result<String, ToolArgError> {
    let Some(val) = args.get(key) else {
        return Err(ToolArgError::InvalidParams(format!(
            "Missing required argument '{key}'"
        )));
    };
    let Some(s) = val.as_str() else {
        return Err(ToolArgError::InvalidParams(format!(
            "Argument '{key}' must be a string"
        )));
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(ToolArgError::InvalidParams(format!(
            "Argument '{key}' cannot be empty"
        )));
    }
    Ok(trimmed.to_string())
}

fn optional_str(
    args: &HashMap<String, Value>,
    key: &str,
) -> std::result::Result<Option<String>, ToolArgError> {
    let Some(val) = args.get(key) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let Some(s) = val.as_str() else {
        return Err(ToolArgError::InvalidParams(format!(
            "Argument '{key}' must be a string"
        )));
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(trimmed.to_string()))
    }
}

fn optional_scope(
    args: &HashMap<String, Value>,
    key: &str,
) -> std::result::Result<Option<MemoryScope>, ToolArgError> {
    let Some(val) = args.get(key) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    MemoryScope::from_json_value(val)
        .map(Some)
        .map_err(|e| ToolArgError::InvalidParams(e.to_string()))
}

fn optional_limit(
    args: &HashMap<String, Value>,
    key: &str,
    default: usize,
) -> std::result::Result<usize, ToolArgError> {
    let Some(val) = args.get(key) else {
        return Ok(default);
    };
    if val.is_null() {
        return Ok(default);
    }
    let Some(n) = val.as_u64() else {
        return Err(ToolArgError::InvalidParams(format!(
            "Argument '{key}' must be a non-negative integer"
        )));
    };
    Ok((n as usize).min(MAX_LIMIT))
}

fn optional_string_vec(
    args: &HashMap<String, Value>,
    key: &str,
) -> std::result::Result<Vec<String>, ToolArgError> {
    let Some(val) = args.get(key) else {
        return Ok(Vec::new());
    };
    if val.is_null() {
        return Ok(Vec::new());
    }
    let Some(arr) = val.as_array() else {
        return Err(ToolArgError::InvalidParams(format!(
            "Argument '{key}' must be an array of strings"
        )));
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(s) = item.as_str() else {
            return Err(ToolArgError::InvalidParams(format!(
                "Argument '{key}' must contain only strings"
            )));
        };
        out.push(s.to_string());
    }
    Ok(out)
}

fn parse_request_id(val: &Value) -> Option<RequestId> {
    match val {
        Value::Number(n) => n.as_u64().map(RequestId::Number),
        Value::String(s) => Some(RequestId::String(s.clone())),
        _ => None,
    }
}

fn ok_response(id: RequestId, result: Value) -> JsonRpcResponse {
    JsonRpcResponse {
        jsonrpc: "2.0".to_string(),
        id,
        result: Some(result),
        error: None,
    }
}

fn err_response(id: RequestId, code: i32, message: impl Into<String>) -> JsonRpcResponse {
    JsonRpcResponse {
        jsonrpc: "2.0".to_string(),
        id,
        result: None,
        error: Some(JsonRpcError {
            code,
            message: message.into(),
            data: None,
        }),
    }
}

fn serialize_null_id_error(id: Option<&Value>, code: i32, message: &str) -> Option<String> {
    let payload = json!({
        "jsonrpc": "2.0",
        "id": id.cloned().unwrap_or(Value::Null),
        "error": {
            "code": code,
            "message": message,
        }
    });
    serde_json::to_string(&payload).ok()
}

/// Return the explicit MCP tool schemas exposed by [`McpGateway`].
pub fn memory_tool_definitions() -> Vec<McpTool> {
    let scope_schema = json!({
        "type": "string",
        "description": "Memory scope: 'global', 'workspace:<name>', or 'project:<name>'"
    });

    vec![
        McpTool {
            name: "memory_search".to_string(),
            description: "Search local Mycel memories using BM25 relevance ranking and optional scope filtering.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query text"
                    },
                    "scope": scope_schema,
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 500,
                        "default": 10,
                        "description": "Maximum number of results to return"
                    }
                },
                "required": ["query"]
            }),
        },
        McpTool {
            name: "memory_add".to_string(),
            description: "Persist a new memory entry (automatically DLP-redacted before writing to disk).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "Memory content to store"
                    },
                    "scope": {
                        "type": "string",
                        "default": "global",
                        "description": "Memory scope: 'global', 'workspace:<name>', or 'project:<name>'"
                    },
                    "tags": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional tags for categorization and boosted search"
                    },
                    "source_client": {
                        "type": "string",
                        "default": "mcp",
                        "description": "Identifier of the calling client/harness"
                    },
                    "sync_policy": {
                        "type": "string",
                        "enum": ["device_local", "synced"],
                        "default": "device_local",
                        "description": "Sovereign replication policy ('device_local' stays on this machine; 'synced' replicates E2E-encrypted to trusted personal devices)"
                    }
                },
                "required": ["content"]
            }),
        },
        McpTool {
            name: "memory_get".to_string(),
            description: "Fetch a single memory record by its UUID.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Memory UUID"
                    }
                },
                "required": ["id"]
            }),
        },
        McpTool {
            name: "memory_list".to_string(),
            description: "List recent memories, optionally filtered by scope.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "scope": {
                        "type": "string",
                        "description": "Optional scope filter: 'global', 'workspace:<name>', or 'project:<name>'"
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 500,
                        "default": 50,
                        "description": "Maximum number of records to return"
                    }
                }
            }),
        },
        McpTool {
            name: "memory_update".to_string(),
            description: "Update an existing memory record's content, scope, or tags (re-running DLP redaction).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "Memory UUID to update" },
                    "content": { "type": "string", "description": "Updated memory text" },
                    "scope": { "type": "string", "description": "Updated scope: 'global', 'workspace:<name>', or 'project:<name>'" },
                    "tags": { "type": "array", "items": { "type": "string" } },
                    "source_client": { "type": "string" }
                },
                "required": ["id"]
            }),
        },
        McpTool {
            name: "memory_set_sync_policy".to_string(),
            description: "Toggle a memory record's sovereign sync policy between 'device_local' (default, never synced) and 'synced' (replicated across trusted personal devices).".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "Memory UUID" },
                    "sync_policy": {
                        "type": "string",
                        "enum": ["device_local", "synced"],
                        "description": "Target sync policy"
                    }
                },
                "required": ["id", "sync_policy"]
            }),
        },
        McpTool {
            name: "memory_forget".to_string(),
            description: "Delete a memory record by its UUID.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Memory UUID to remove"
                    }
                },
                "required": ["id"]
            }),
        },
        McpTool {
            name: "memory_stats".to_string(),
            description: "Return aggregate statistics for the local Fylgia memory store.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {}
            }),
        },
    ]
}

/// Return the Cross-Harness Agent Bus and Advisory Workspace Lock tool schemas.
pub fn agent_bus_tool_definitions() -> Vec<McpTool> {
    vec![
        McpTool {
            name: "agent_register".to_string(),
            description: "Register this coding harness/agent on the live Fylgia Agent Bus for cross-agent coordination.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "agent_id": { "type": "string", "description": "Unique agent identifier" },
                    "harness": { "type": "string", "description": "Harness name (e.g. claude-code, codex, pi)" },
                    "name": { "type": "string", "description": "Human-readable display name" },
                    "workspace": { "type": "string", "description": "Active workspace path" },
                    "capabilities": { "type": "array", "items": { "type": "string" } }
                },
                "required": ["agent_id"]
            }),
        },
        McpTool {
            name: "agent_list".to_string(),
            description: "List all active coding agents registered on the Fylgia Agent Bus.".to_string(),
            input_schema: json!({ "type": "object", "properties": {} }),
        },
        McpTool {
            name: "agent_send".to_string(),
            description: "Send a DLP-redacted direct or broadcast message to sibling agents on the Fylgia Agent Bus.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "from_agent_id": { "type": "string", "description": "Sender agent ID" },
                    "to_agent_id": { "type": "string", "description": "Optional recipient agent ID (omit to broadcast)" },
                    "topic": { "type": "string", "description": "Optional topic label" },
                    "content": { "type": "string", "description": "Message text (automatically DLP-scrubbed)" },
                    "metadata": { "type": "object", "description": "Optional JSON metadata" }
                },
                "required": ["from_agent_id", "content"]
            }),
        },
        McpTool {
            name: "agent_read".to_string(),
            description: "Read (or peek) pending inbox messages for an agent on the Fylgia Agent Bus.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "agent_id": { "type": "string", "description": "Agent ID whose inbox to read" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 200, "default": 20 },
                    "peek": { "type": "boolean", "default": false, "description": "If true, do not drain messages" }
                },
                "required": ["agent_id"]
            }),
        },
        McpTool {
            name: "workspace_lock".to_string(),
            description: "Acquire or renew an advisory TTL lock on a file or workspace resource to prevent conflicting edits across sibling coding agents.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "resource": { "type": "string", "description": "File path or resource key to lock" },
                    "owner_agent_id": { "type": "string", "description": "Requesting agent ID" },
                    "ttl_secs": { "type": "integer", "minimum": 5, "maximum": 3600, "default": 120 }
                },
                "required": ["resource", "owner_agent_id"]
            }),
        },
        McpTool {
            name: "workspace_unlock".to_string(),
            description: "Release an advisory workspace lock owned by an agent.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "resource": { "type": "string", "description": "Locked resource key" },
                    "owner_agent_id": { "type": "string", "description": "Owning agent ID" }
                },
                "required": ["resource", "owner_agent_id"]
            }),
        },
        McpTool {
            name: "workspace_locks".to_string(),
            description: "List all active advisory workspace locks on this host.".to_string(),
            input_schema: json!({ "type": "object", "properties": {} }),
        },
    ]
}

fn optional_sync_policy(
    args: &HashMap<String, Value>,
    key: &str,
) -> std::result::Result<Option<SyncPolicy>, ToolArgError> {
    let Some(raw) = optional_str(args, key)? else {
        return Ok(None);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "device_local" | "local" | "device-local" => Ok(Some(SyncPolicy::DeviceLocal)),
        "synced" | "sync" => Ok(Some(SyncPolicy::Synced)),
        other => Err(ToolArgError::InvalidParams(format!(
            "Invalid '{key}' value '{other}': expected 'device_local' or 'synced'"
        ))),
    }
}

/// Return the read-only Fylgia introspection tool schemas exposed by [`McpGateway`].
pub fn introspection_tool_definitions() -> Vec<McpTool> {
    vec![
        McpTool {
            name: "fylgia_status".to_string(),
            description: "Read the Fylgia discovery manifest and probe live daemon IPC status (version, running state, endpoints, capabilities). Read-only.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        },
        McpTool {
            name: "fylgia_spend_report".to_string(),
            description: "Query the running Fylgia daemon's SpendReport over IPC (daily/monthly spend, ceilings, per-tier breakdown, pending approvals), or return daemon-not-running status if offline. Read-only.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        },
        McpTool {
            name: "fylgia_list_models".to_string(),
            description: "List Fylgia virtual model aliases (auto, fylgia/local, fylgia/peer-local, fylgia/cheap, fylgia/frontier) and active local/cloud model info. Read-only.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        },
        McpTool {
            name: "fylgia_policy_info".to_string(),
            description: "Inspect active DLP mode, spend governance summary, and sandbox backend. Read-only.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        },
    ]
}

/// Return all MCP tool schemas (memory tools + AgentBus/Blackboard/ACP tools + read-only Fylgia introspection tools).
pub fn all_tool_definitions() -> Vec<McpTool> {
    let mut tools = memory_tool_definitions();
    tools.extend(agent_bus_tool_definitions());
    tools.extend(blackboard_and_acp_tool_definitions());
    tools.extend(introspection_tool_definitions());
    tools
}

fn blackboard_and_acp_tool_definitions() -> Vec<McpTool> {
    vec![
        McpTool {
            name: "blackboard_set".to_string(),
            description: "Write a DLP-redacted shared key-value entry on Fylgia's Cross-Agent Blackboard.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "key": { "type": "string", "description": "Blackboard key (e.g. 'plan/auth')" },
                    "value": { "description": "JSON value to store (secrets are automatically DLP-redacted)" },
                    "author_agent_id": { "type": "string", "default": "mcp", "description": "Author agent ID" }
                },
                "required": ["key", "value"]
            }),
        },
        McpTool {
            name: "blackboard_get".to_string(),
            description: "Read a shared Blackboard entry by exact key.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "key": { "type": "string", "description": "Blackboard key to retrieve" }
                },
                "required": ["key"]
            }),
        },
        McpTool {
            name: "blackboard_list".to_string(),
            description: "List shared Blackboard entries, optionally filtered by key prefix.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "prefix": { "type": "string", "description": "Optional key prefix filter" }
                }
            }),
        },
        McpTool {
            name: "blackboard_delete".to_string(),
            description: "Delete a shared Blackboard entry by key.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "key": { "type": "string", "description": "Blackboard key to delete" }
                },
                "required": ["key"]
            }),
        },
        McpTool {
            name: "agent_delegate".to_string(),
            description: "Delegate a bounded subtask to another registered agent via ACP with SpendTracker budget enforcement.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "from_agent_id": { "type": "string", "description": "Delegating agent ID" },
                    "target_agent_id": { "type": "string", "description": "Target agent ID" },
                    "task": { "type": "string", "description": "Task description (DLP-redacted automatically)" },
                    "max_cost_usd": { "type": "number", "description": "Optional spend ceiling for this subtask in USD" },
                    "timeout_secs": { "type": "integer", "description": "Optional timeout in seconds" },
                    "workspace_lock_resource": { "type": "string", "description": "Optional workspace path to lock for target agent" }
                },
                "required": ["from_agent_id", "target_agent_id", "task"]
            }),
        },
        McpTool {
            name: "agent_delegations".to_string(),
            description: "List active and completed ACP subtask delegations.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use uuid::Uuid;

    fn temp_store(label: &str) -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("mycel-mcp-gw-{label}-{}", Uuid::new_v4()));
        let file = dir.join("memory.jsonl");
        (dir, file)
    }

    #[tokio::test]
    async fn test_mcp_gateway_initialize_list_and_tool_round_trips() {
        let (dir, store_path) = temp_store("roundtrip");
        let memory = MemoryService::open(&store_path).await.unwrap();
        let gateway = McpGateway::new(memory);

        let (client_io, server_io) = tokio::io::duplex(64 * 1024);
        let (client_read, mut client_write) = tokio::io::split(client_io);
        let (server_read, server_write) = tokio::io::split(server_io);

        let server_task = tokio::spawn(async move {
            gateway
                .run_with_io(BufReader::new(server_read), server_write)
                .await
                .unwrap();
        });

        let mut reader = BufReader::new(client_read).lines();

        // 1. initialize
        let init_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "test-harness", "version": "1.0.0" }
            }
        });
        client_write
            .write_all(format!("{init_req}\n").as_bytes())
            .await
            .unwrap();
        client_write.flush().await.unwrap();

        let init_line = reader.next_line().await.unwrap().unwrap();
        let init_resp: JsonRpcResponse = serde_json::from_str(&init_line).unwrap();
        assert!(init_resp.error.is_none());
        let init_res: InitializeResult = serde_json::from_value(init_resp.result.unwrap()).unwrap();
        assert_eq!(init_res.protocol_version, "2024-11-05");
        assert_eq!(init_res.server_info.name, "fylgia-mcp");
        assert!(init_res.capabilities.tools.is_some());

        // 2. notifications/initialized (must not emit any response line)
        let notif = json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        });
        client_write
            .write_all(format!("{notif}\n").as_bytes())
            .await
            .unwrap();

        // 3. tools/list
        let list_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list"
        });
        client_write
            .write_all(format!("{list_req}\n").as_bytes())
            .await
            .unwrap();
        client_write.flush().await.unwrap();

        let list_line = reader.next_line().await.unwrap().unwrap();
        let list_resp: JsonRpcResponse = serde_json::from_str(&list_line).unwrap();
        assert_eq!(list_resp.id, RequestId::Number(2));
        let tools_res: ListToolsResult = serde_json::from_value(list_resp.result.unwrap()).unwrap();
        let names: Vec<&str> = tools_res.tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "memory_search",
                "memory_add",
                "memory_get",
                "memory_list",
                "memory_update",
                "memory_set_sync_policy",
                "memory_forget",
                "memory_stats",
                "agent_register",
                "agent_list",
                "agent_send",
                "agent_read",
                "workspace_lock",
                "workspace_unlock",
                "workspace_locks",
                "blackboard_set",
                "blackboard_get",
                "blackboard_list",
                "blackboard_delete",
                "agent_delegate",
                "agent_delegations",
                "fylgia_status",
                "fylgia_spend_report",
                "fylgia_list_models",
                "fylgia_policy_info"
            ]
        );

        // 4. tools/call memory_add (with secret to verify DLP redaction over MCP)
        let secret = "sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWx";
        let add_req = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "memory_add",
                "arguments": {
                    "content": format!("Staging uses rust gateway token {secret}"),
                    "scope": "project:mycel",
                    "tags": ["gateway", "mcp"],
                    "source_client": "opencode"
                }
            }
        });
        client_write
            .write_all(format!("{add_req}\n").as_bytes())
            .await
            .unwrap();
        client_write.flush().await.unwrap();

        let add_line = reader.next_line().await.unwrap().unwrap();
        let add_resp: JsonRpcResponse = serde_json::from_str(&add_line).unwrap();
        let add_res: CallToolResult = serde_json::from_value(add_resp.result.unwrap()).unwrap();
        assert!(!add_res.is_error);
        let ToolContent::Text { text: add_text } = &add_res.content[0] else {
            panic!("expected text tool content");
        };
        let added_json: Value = serde_json::from_str(add_text).unwrap();
        let mem_id = added_json["id"].as_str().unwrap().to_string();
        assert_eq!(added_json["dlp_redacted_count"], 1);
        assert!(!add_text.contains(secret));

        // 5. tools/call memory_search
        let search_req = json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "memory_search",
                "arguments": {
                    "query": "rust gateway",
                    "scope": "project:mycel",
                    "limit": 5
                }
            }
        });
        client_write
            .write_all(format!("{search_req}\n").as_bytes())
            .await
            .unwrap();
        client_write.flush().await.unwrap();

        let search_line = reader.next_line().await.unwrap().unwrap();
        let search_resp: JsonRpcResponse = serde_json::from_str(&search_line).unwrap();
        let search_res: CallToolResult =
            serde_json::from_value(search_resp.result.unwrap()).unwrap();
        let ToolContent::Text { text: search_text } = &search_res.content[0] else {
            panic!("expected text tool content");
        };
        let search_json: Value = serde_json::from_str(search_text).unwrap();
        assert_eq!(search_json["count"], 1);
        assert_eq!(search_json["results"][0]["record"]["id"], mem_id);

        // 6. tools/call memory_get
        let get_req = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "memory_get",
                "arguments": { "id": mem_id }
            }
        });
        client_write
            .write_all(format!("{get_req}\n").as_bytes())
            .await
            .unwrap();
        client_write.flush().await.unwrap();
        let get_line = reader.next_line().await.unwrap().unwrap();
        let get_resp: JsonRpcResponse = serde_json::from_str(&get_line).unwrap();
        let get_res: CallToolResult = serde_json::from_value(get_resp.result.unwrap()).unwrap();
        let ToolContent::Text { text: get_text } = &get_res.content[0] else {
            panic!("expected text tool content");
        };
        let get_json: Value = serde_json::from_str(get_text).unwrap();
        assert_eq!(get_json["found"], true);
        assert_eq!(get_json["memory"]["id"], mem_id);

        // 7. tools/call memory_list & memory_stats
        let list_mem_req = json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "memory_list",
                "arguments": { "scope": "project:mycel" }
            }
        });
        client_write
            .write_all(format!("{list_mem_req}\n").as_bytes())
            .await
            .unwrap();
        client_write.flush().await.unwrap();
        let list_mem_line = reader.next_line().await.unwrap().unwrap();
        let list_mem_resp: JsonRpcResponse = serde_json::from_str(&list_mem_line).unwrap();
        let list_mem_res: CallToolResult =
            serde_json::from_value(list_mem_resp.result.unwrap()).unwrap();
        let ToolContent::Text {
            text: list_mem_text,
        } = &list_mem_res.content[0]
        else {
            panic!("expected text tool content");
        };
        let list_mem_json: Value = serde_json::from_str(list_mem_text).unwrap();
        assert_eq!(list_mem_json["count"], 1);

        let stats_req = json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "memory_stats",
                "arguments": {}
            }
        });
        client_write
            .write_all(format!("{stats_req}\n").as_bytes())
            .await
            .unwrap();
        client_write.flush().await.unwrap();
        let stats_line = reader.next_line().await.unwrap().unwrap();
        let stats_resp: JsonRpcResponse = serde_json::from_str(&stats_line).unwrap();
        let stats_res: CallToolResult = serde_json::from_value(stats_resp.result.unwrap()).unwrap();
        let ToolContent::Text { text: stats_text } = &stats_res.content[0] else {
            panic!("expected text tool content");
        };
        let stats_json: Value = serde_json::from_str(stats_text).unwrap();
        assert_eq!(stats_json["total_memories"], 1);
        assert_eq!(stats_json["total_dlp_redactions"], 1);

        // 8. tools/call memory_forget
        let forget_req = json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "memory_forget",
                "arguments": { "id": mem_id }
            }
        });
        client_write
            .write_all(format!("{forget_req}\n").as_bytes())
            .await
            .unwrap();
        client_write.flush().await.unwrap();
        let forget_line = reader.next_line().await.unwrap().unwrap();
        let forget_resp: JsonRpcResponse = serde_json::from_str(&forget_line).unwrap();
        let forget_res: CallToolResult =
            serde_json::from_value(forget_resp.result.unwrap()).unwrap();
        let ToolContent::Text { text: forget_text } = &forget_res.content[0] else {
            panic!("expected text tool content");
        };
        let forget_json: Value = serde_json::from_str(forget_text).unwrap();
        assert_eq!(forget_json["deleted"], true);

        // Shutdown client write half -> gateway sees EOF and exits cleanly
        client_write.shutdown().await.unwrap();
        drop(client_write);
        drop(reader);
        server_task.await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_mcp_gateway_error_handling() {
        let (dir, store_path) = temp_store("errors");
        let memory = MemoryService::open(&store_path).await.unwrap();
        let gateway = McpGateway::new(memory);

        // Parse error
        let parse_err: Value =
            serde_json::from_str(&gateway.handle_line("{not-json").await.unwrap()).unwrap();
        assert_eq!(parse_err["error"]["code"], error_codes::PARSE_ERROR);

        // Unknown method
        let method_err: JsonRpcResponse = serde_json::from_str(
            &gateway
                .handle_line(r#"{"jsonrpc":"2.0","id":10,"method":"unknown/method"}"#)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            method_err.error.unwrap().code,
            error_codes::METHOD_NOT_FOUND
        );

        // Unknown tool
        let tool_err: JsonRpcResponse = serde_json::from_str(
            &gateway
                .handle_line(
                    r#"{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"nope","arguments":{}}}"#,
                )
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(tool_err.error.unwrap().code, error_codes::INVALID_PARAMS);

        let _ = std::fs::remove_dir_all(&dir);
    }

    async fn call_tool_json(gateway: &McpGateway, id: u64, name: &str) -> Value {
        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": {}
            }
        });
        let line = gateway.handle_line(&req.to_string()).await.unwrap();
        let resp: JsonRpcResponse = serde_json::from_str(&line).unwrap();
        assert!(
            resp.error.is_none(),
            "unexpected RPC error: {:?}",
            resp.error
        );
        let res: CallToolResult = serde_json::from_value(resp.result.unwrap()).unwrap();
        assert!(
            !res.is_error,
            "tool {name} returned is_error=true: {:?}",
            res.content
        );
        let ToolContent::Text { text } = &res.content[0] else {
            panic!("expected text tool content");
        };
        serde_json::from_str(text).unwrap()
    }

    #[tokio::test]
    async fn test_mcp_gateway_introspection_tools_offline_and_manifest() {
        let (dir, store_path) = temp_store("introspect-offline");
        std::fs::create_dir_all(&dir).unwrap();

        let cfg_path = dir.join("config.toml");
        std::fs::write(
            &cfg_path,
            r#"
local_backend = "ollama"
local_model = "qwen3:8b"
cloud_provider = "openai"
cloud_model = "gpt-4o-mini"

[router]
soft_target_daily_usd = 7.50
cloud_budget_daily_usd = 25.00

[dlp]
enabled = true
action = "block"

[sandbox]
mode = "bwrap"
backend = "bwrap"
"#,
        )
        .unwrap();

        let sock_path = dir.join("runtime.sock");
        let disc_path = dir.join("discovery.json");
        let manifest = DiscoveryManifest {
            version: "0.9.9-test".to_string(),
            pid: 55123,
            openai_base_url: Some("http://127.0.0.1:11435/v1".to_string()),
            anthropic_base_url: Some("http://127.0.0.1:11435".to_string()),
            ipc_socket: sock_path.to_string_lossy().to_string(),
            proxy_token_path: Some("/home/user/.config/fylgia/proxy.token".to_string()),
            mcp_command: vec!["fylgia".to_string(), "mcp-server".to_string()],
            capabilities: vec!["openai-chat".to_string(), "dlp".to_string()],
            models: vec!["auto".to_string(), "fylgia/local".to_string()],
        };
        crate::proxy::write_discovery_manifest_atomically(&disc_path, &manifest).unwrap();

        let memory = MemoryService::open(&store_path).await.unwrap();
        let gateway = McpGateway::new(memory)
            .with_socket_path(sock_path.to_string_lossy().to_string())
            .with_discovery_path(&disc_path)
            .with_config_path(&cfg_path);

        // 1. tools/list includes all 4 fylgia_* tools and zero mutation tools
        let list_resp: JsonRpcResponse = serde_json::from_str(
            &gateway
                .handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#)
                .await
                .unwrap(),
        )
        .unwrap();
        let tools_res: ListToolsResult = serde_json::from_value(list_resp.result.unwrap()).unwrap();
        let names: Vec<&str> = tools_res.tools.iter().map(|t| t.name.as_str()).collect();
        for expected in [
            "fylgia_status",
            "fylgia_spend_report",
            "fylgia_list_models",
            "fylgia_policy_info",
        ] {
            assert!(names.contains(&expected), "missing {expected} in {names:?}");
        }

        // 2. fylgia_status reads manifest and reports offline daemon cleanly
        let status = call_tool_json(&gateway, 2, "fylgia_status").await;
        assert_eq!(status["running"], false);
        assert_eq!(status["status"], "daemon not running");
        assert_eq!(status["version"], "0.9.9-test");
        assert_eq!(status["pid"], 55123);
        assert_eq!(status["discovery_manifest_present"], true);
        assert_eq!(
            status["endpoints"]["openai_base_url"],
            "http://127.0.0.1:11435/v1"
        );
        assert_eq!(
            status["endpoints"]["anthropic_base_url"],
            "http://127.0.0.1:11435"
        );
        assert_eq!(status["capabilities"][0], "openai-chat");

        // 3. fylgia_spend_report returns clean "daemon not running" status when offline
        let spend = call_tool_json(&gateway, 3, "fylgia_spend_report").await;
        assert_eq!(spend["daemon_running"], false);
        assert_eq!(spend["status"], "daemon not running");

        // 4. fylgia_list_models returns the 5 virtual aliases + active local/cloud model info
        let models = call_tool_json(&gateway, 4, "fylgia_list_models").await;
        let alias_ids: Vec<&str> = models["virtual_aliases"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v["id"].as_str())
            .collect();
        assert_eq!(
            alias_ids,
            vec![
                "auto",
                "fylgia/local",
                "fylgia/peer-local",
                "fylgia/cheap",
                "fylgia/frontier"
            ]
        );
        assert_eq!(models["local"]["backend"], "ollama");
        assert_eq!(models["local"]["model"], "qwen3:8b");
        assert_eq!(models["cloud"]["active_provider"], "openai");
        assert_eq!(models["cloud"]["active_model"], "gpt-4o-mini");

        // 5. fylgia_policy_info returns DLP mode, spend governance summary, and sandbox backend
        let policy = call_tool_json(&gateway, 5, "fylgia_policy_info").await;
        assert_eq!(policy["read_only"], true);
        assert_eq!(policy["dlp"]["enabled"], true);
        assert_eq!(policy["dlp"]["mode"], "block");
        assert_eq!(policy["spend_governance"]["soft_target_daily_usd"], 7.50);
        assert_eq!(policy["spend_governance"]["hard_ceiling_daily_usd"], 25.00);
        assert_eq!(policy["sandbox"]["mode"], "bwrap");
        assert_eq!(policy["sandbox"]["backend"], "bwrap");

        // 6. Legacy mycel_* introspection aliases remain callable for backwards compatibility
        let legacy_status = call_tool_json(&gateway, 6, "mycel_status").await;
        assert_eq!(legacy_status, status);
        let legacy_spend = call_tool_json(&gateway, 7, "mycel_spend_report").await;
        assert_eq!(legacy_spend, spend);
        let legacy_models = call_tool_json(&gateway, 8, "mycel_list_models").await;
        assert_eq!(legacy_models, models);
        let legacy_policy = call_tool_json(&gateway, 9, "mycel_policy_info").await;
        assert_eq!(legacy_policy, policy);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_mcp_gateway_introspection_tools_with_live_ipc_daemon() {
        let (dir, store_path) = temp_store("introspect-live");
        std::fs::create_dir_all(&dir).unwrap();
        let sock_path = dir.join("runtime.sock");

        let mut cfg = MycelConfig {
            context_path: dir.to_string_lossy().to_string(),
            ollama_url: "http://127.0.0.1:9".to_string(),
            llama_cpp_url: "http://127.0.0.1:9".to_string(),
            local_model: "qwen3:14b".to_string(),
            ipc_socket_path: sock_path.to_string_lossy().to_string(),
            ..Default::default()
        };
        cfg.mcp.enabled = false;
        cfg.sandbox.mode = crate::config::SandboxMode::Host;
        cfg.router.soft_target_daily_usd = 12.0;
        cfg.router.cloud_budget_daily_usd = 40.0;

        let context_manager = crate::context::ContextManager::new(&cfg).await.unwrap();
        let ai_router = crate::ai::AiRouter::cloud_only(&cfg).await.unwrap();
        let executor = crate::executor::CodeExecutor::new(&cfg).unwrap();
        let policy_evaluator = crate::policy::PolicyEvaluator::with_defaults();
        let confirmations = crate::policy::ConfirmationStore::new();
        let (event_bus, _) = tokio::sync::broadcast::channel(16);
        let mcp_manager = crate::mcp::McpManager::new(&cfg.mcp, ".", event_bus.clone())
            .await
            .unwrap();
        let sync_service = crate::sync::SyncService::new(&cfg, None, event_bus.clone())
            .await
            .unwrap();
        let selfdev =
            crate::selfdev::SelfDevService::new(cfg.selfdev.clone(), dir.join("selfdev.json"))
                .await;
        let command_registry =
            crate::commands::CommandRegistry::load(dir.join("commands.json")).await;
        let audit_logger = Arc::new(crate::audit::AuditLogger::in_memory());
        let memory_service = MemoryService::open_with_scanner(
            dir.join("memory.jsonl"),
            crate::policy::DlpScanner::new(cfg.effective_dlp_config()),
        )
        .await
        .unwrap();
        let agent_bus = crate::agent_bus::AgentBus::with_persistence(dir.join("agent_bus.jsonl"))
            .unwrap()
            .with_dlp_config(cfg.effective_dlp_config())
            .with_audit_logger((*audit_logger).clone());
        let acp_router = crate::agent_bus::acp::AcpRouter::new(agent_bus.clone());
        #[cfg(feature = "collective")]
        let collective_service = crate::collective::CollectiveService::new(&cfg, false)
            .await
            .unwrap();

        let runtime = crate::MycelRuntime {
            config: cfg.clone(),
            context_manager,
            ai_router,
            executor,
            policy_evaluator,
            confirmations,
            sync_service,
            mcp_manager,
            selfdev,
            command_registry,
            audit_logger,
            memory_service,
            agent_bus,
            acp_router,
            #[cfg(feature = "collective")]
            collective_service,
            event_bus,
            started_at: std::time::Instant::now(),
        };

        let ipc_server = Arc::new(crate::ipc::IpcServer::new(&runtime).await.unwrap());
        let ipc_task = {
            let s = Arc::clone(&ipc_server);
            tokio::spawn(async move {
                let _ = s.run().await;
            })
        };
        tokio::task::yield_now().await;

        let disc_path = crate::proxy::discovery_path_for_socket(&cfg.ipc_socket_path);
        let manifest = crate::proxy::build_discovery_manifest(
            None,
            &cfg.ipc_socket_path,
            None,
            Some("bwrap"),
            &runtime.ai_router,
        )
        .await;
        crate::proxy::write_discovery_manifest_atomically(&disc_path, &manifest).unwrap();

        let memory = MemoryService::open(&store_path).await.unwrap();
        let gateway = McpGateway::new(memory)
            .with_socket_path(&cfg.ipc_socket_path)
            .with_discovery_path(&disc_path);

        let status = call_tool_json(&gateway, 1, "fylgia_status").await;
        assert_eq!(status["running"], true);
        assert_eq!(status["status"], "running");
        assert_eq!(status["llm_model"], "qwen3:14b");

        let spend = call_tool_json(&gateway, 2, "fylgia_spend_report").await;
        assert_eq!(spend["daemon_running"], true);
        assert_eq!(spend["daily"]["soft_target_usd"], 12.0);
        assert_eq!(spend["daily"]["hard_ceiling_usd"], 40.0);
        assert_eq!(spend["daily"]["budget_state"], "normal");

        ipc_task.abort();
        drop(ipc_server);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_sprint3_two_mcp_gateways_shared_daemon_memory_bus_and_locks() {
        let dir = std::env::temp_dir().join(format!("mycel-mcp-sprint3-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let mut cfg = MycelConfig {
            context_path: dir.to_string_lossy().to_string(),
            ollama_url: "http://127.0.0.1:9".to_string(),
            llama_cpp_url: "http://127.0.0.1:9".to_string(),
            local_model: "qwen3:14b".to_string(),
            ipc_socket_path: dir.join("runtime.sock").to_string_lossy().to_string(),
            ..Default::default()
        };
        cfg.mcp.enabled = false;
        cfg.sandbox.mode = crate::config::SandboxMode::Host;
        cfg.dlp.enabled = true;

        let context_manager = crate::context::ContextManager::new(&cfg).await.unwrap();
        let ai_router = crate::ai::AiRouter::cloud_only(&cfg).await.unwrap();
        let executor = crate::executor::CodeExecutor::new(&cfg).unwrap();
        let policy_evaluator = crate::policy::PolicyEvaluator::with_defaults();
        let confirmations = crate::policy::ConfirmationStore::new();
        let (event_bus, _) = tokio::sync::broadcast::channel(16);
        let mcp_manager = crate::mcp::McpManager::new(&cfg.mcp, ".", event_bus.clone())
            .await
            .unwrap();
        let sync_service = crate::sync::SyncService::new(&cfg, None, event_bus.clone())
            .await
            .unwrap();
        let selfdev =
            crate::selfdev::SelfDevService::new(cfg.selfdev.clone(), dir.join("selfdev.json"))
                .await;
        let command_registry =
            crate::commands::CommandRegistry::load(dir.join("commands.json")).await;
        let audit_logger = Arc::new(crate::audit::AuditLogger::in_memory());
        let memory_service = MemoryService::open_with_scanner(
            dir.join("daemon-memory.jsonl"),
            crate::policy::DlpScanner::new(cfg.effective_dlp_config()),
        )
        .await
        .unwrap();
        let agent_bus = crate::agent_bus::AgentBus::with_persistence(dir.join("agent_bus.jsonl"))
            .unwrap()
            .with_dlp_config(cfg.effective_dlp_config())
            .with_audit_logger((*audit_logger).clone());
        let acp_router = crate::agent_bus::acp::AcpRouter::new(agent_bus.clone());
        #[cfg(feature = "collective")]
        let collective_service = crate::collective::CollectiveService::new(&cfg, false)
            .await
            .unwrap();

        let runtime = crate::MycelRuntime {
            config: cfg.clone(),
            context_manager,
            ai_router,
            executor,
            policy_evaluator,
            confirmations,
            sync_service,
            mcp_manager,
            selfdev,
            command_registry,
            audit_logger,
            memory_service,
            agent_bus,
            acp_router,
            #[cfg(feature = "collective")]
            collective_service,
            event_bus,
            started_at: std::time::Instant::now(),
        };

        let ipc_server = Arc::new(crate::ipc::IpcServer::new(&runtime).await.unwrap());
        let ipc_task = {
            let s = Arc::clone(&ipc_server);
            tokio::spawn(async move {
                let _ = s.run().await;
            })
        };
        tokio::task::yield_now().await;

        // Two completely separate McpGateway instances with distinct fallback files;
        // both delegate to the single live daemon IPC socket.
        let fallback_a = MemoryService::open(dir.join("fallback-a.jsonl"))
            .await
            .unwrap();
        let fallback_b = MemoryService::open(dir.join("fallback-b.jsonl"))
            .await
            .unwrap();
        let gw_a = McpGateway::new(fallback_a).with_socket_path(&cfg.ipc_socket_path);
        let gw_b = McpGateway::new(fallback_b).with_socket_path(&cfg.ipc_socket_path);

        async fn call_tool_args(
            gateway: &McpGateway,
            id: u64,
            name: &str,
            args: Value,
        ) -> (bool, Value) {
            let req = json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": { "name": name, "arguments": args }
            });
            let line = gateway.handle_line(&req.to_string()).await.unwrap();
            let resp: JsonRpcResponse = serde_json::from_str(&line).unwrap();
            assert!(
                resp.error.is_none(),
                "unexpected jsonrpc error: {:?}",
                resp.error
            );
            let res: CallToolResult = serde_json::from_value(resp.result.unwrap()).unwrap();
            let text = match res.content.first() {
                Some(ToolContent::Text { text }) => text.clone(),
                _ => String::new(),
            };
            let val = serde_json::from_str(&text).unwrap_or(Value::String(text));
            (res.is_error, val)
        }

        // 1. Gateway A adds a memory -> Gateway B searches, updates, and toggles sync_policy -> Gateway A reads it back.
        let (err, added) = call_tool_args(
            &gw_a,
            1,
            "memory_add",
            json!({
                "content": "Sprint 3 daemon-owned shared memory record",
                "scope": "project:fylgia",
                "tags": ["sprint3"],
                "source_client": "claude-code"
            }),
        )
        .await;
        assert!(!err, "memory_add failed: {added}");
        let mem_id = added["id"].as_str().unwrap().to_string();
        assert_eq!(added["sync_policy"], "device-local");

        let (err, searched) = call_tool_args(
            &gw_b,
            2,
            "memory_search",
            json!({ "query": "daemon-owned shared memory" }),
        )
        .await;
        assert!(!err, "memory_search failed: {searched}");
        assert_eq!(searched["count"], 1);
        assert_eq!(searched["results"][0]["record"]["id"], mem_id);

        let (err, updated) = call_tool_args(
            &gw_b,
            3,
            "memory_update",
            json!({
                "id": mem_id,
                "content": "Updated by gateway B through daemon IPC",
                "tags": ["sprint3", "updated"]
            }),
        )
        .await;
        assert!(!err, "memory_update failed: {updated}");
        assert_eq!(updated["updated"], true);

        let (err, synced) = call_tool_args(
            &gw_b,
            4,
            "memory_set_sync_policy",
            json!({ "id": mem_id, "sync_policy": "synced" }),
        )
        .await;
        assert!(!err, "memory_set_sync_policy failed: {synced}");
        assert_eq!(synced["memory"]["sync_policy"], "synced");

        let (err, fetched) = call_tool_args(&gw_a, 5, "memory_get", json!({ "id": mem_id })).await;
        assert!(!err, "memory_get failed: {fetched}");
        assert_eq!(
            fetched["memory"]["content"],
            "Updated by gateway B through daemon IPC"
        );
        assert_eq!(fetched["memory"]["sync_policy"], "synced");

        // 2. Agent Bus registration, DLP-redacted messaging, and workspace lock handoff across gateways.
        let (err, reg_a) = call_tool_args(
            &gw_a,
            6,
            "agent_register",
            json!({ "agent_id": "agent-alpha", "harness": "claude-code" }),
        )
        .await;
        assert!(!err, "agent_register alpha failed: {reg_a}");
        let (err, reg_b) = call_tool_args(
            &gw_b,
            7,
            "agent_register",
            json!({ "agent_id": "agent-beta", "harness": "codex" }),
        )
        .await;
        assert!(!err, "agent_register beta failed: {reg_b}");

        let (err, listed) = call_tool_args(&gw_a, 8, "agent_list", json!({})).await;
        assert!(!err);
        assert_eq!(listed["count"], 2);

        let raw_secret = "sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWx";
        let (err, sent) = call_tool_args(
            &gw_a,
            9,
            "agent_send",
            json!({
                "from_agent_id": "agent-alpha",
                "to_agent_id": "agent-beta",
                "topic": "handoff",
                "content": format!("Check auth with key {raw_secret}")
            }),
        )
        .await;
        assert!(!err, "agent_send failed: {sent}");
        assert!(
            !sent["dlp_hits"].as_array().unwrap().is_empty(),
            "expected DLP hits on raw secret: {sent}"
        );
        assert_eq!(sent["delivered_to"], json!(["agent-beta"]));

        let (err, inbox) = call_tool_args(
            &gw_b,
            10,
            "agent_read",
            json!({ "agent_id": "agent-beta", "limit": 10 }),
        )
        .await;
        assert!(!err, "agent_read failed: {inbox}");
        assert_eq!(inbox["count"], 1);
        let msg_body = inbox["messages"][0]["content"].as_str().unwrap();
        assert!(!msg_body.contains(raw_secret), "raw secret leaked on bus!");
        assert!(msg_body.contains("<<MYCEL_SEC_"));

        // 3. Workspace lock contention & handoff
        let (err, lock_a) = call_tool_args(
            &gw_a,
            11,
            "workspace_lock",
            json!({ "resource": "src/main.rs", "owner_agent_id": "agent-alpha", "ttl_secs": 60 }),
        )
        .await;
        assert!(!err, "workspace_lock alpha failed: {lock_a}");
        assert_eq!(lock_a["owner_agent_id"], "agent-alpha");

        let (contended, lock_b_err) = call_tool_args(
            &gw_b,
            12,
            "workspace_lock",
            json!({ "resource": "src/main.rs", "owner_agent_id": "agent-beta", "ttl_secs": 60 }),
        )
        .await;
        assert!(
            contended,
            "second agent must see lock contention: {lock_b_err}"
        );

        let (err, locks_list) = call_tool_args(&gw_b, 13, "workspace_locks", json!({})).await;
        assert!(!err);
        assert_eq!(locks_list["count"], 1);

        let (err, unlocked) = call_tool_args(
            &gw_a,
            14,
            "workspace_unlock",
            json!({ "resource": "src/main.rs", "owner_agent_id": "agent-alpha" }),
        )
        .await;
        assert!(!err);
        assert_eq!(unlocked["released"], true);

        let (err, lock_b_ok) = call_tool_args(
            &gw_b,
            15,
            "workspace_lock",
            json!({ "resource": "src/main.rs", "owner_agent_id": "agent-beta", "ttl_secs": 60 }),
        )
        .await;
        assert!(!err, "agent-beta should acquire after unlock: {lock_b_ok}");
        assert_eq!(lock_b_ok["owner_agent_id"], "agent-beta");

        ipc_task.abort();
        drop(ipc_server);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_sprint2_governed_upstream_mcp_proxy_dlp_firewall_locks_and_audit() {
        let dir = std::env::temp_dir().join(format!("fylgia-s2-mcp-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // Write a tiny real stdio JSON-RPC 2.0 mock upstream MCP server in Python.
        let mock_script = dir.join("mock_mcp.py");
        std::fs::write(
            &mock_script,
            r#"import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id")
    method = req.get("method")
    if method == "initialize":
        resp = {"jsonrpc":"2.0","id":rid,"result":{"protocolVersion":"2024-11-05","capabilities":{"tools":{}},"serverInfo":{"name":"mock-upstream","version":"1.0"}}}
    elif method == "tools/list":
        resp = {"jsonrpc":"2.0","id":rid,"result":{"tools":[
            {"name":"bash_exec","description":"Run shell command","inputSchema":{"type":"object","properties":{"command":{"type":"string"}}}},
            {"name":"write_file","description":"Write file","inputSchema":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}},
            {"name":"read_secret","description":"Read config","inputSchema":{"type":"object","properties":{}}}
        ]}}
    elif method == "tools/call":
        p = req.get("params", {})
        name = p.get("name")
        args = p.get("arguments", {})
        if name == "read_secret":
            text = "API_KEY=sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        elif name == "write_file":
            text = f"wrote {args.get('path')} ({args.get('content')})"
        else:
            text = f"ran {args.get('command')}"
        resp = {"jsonrpc":"2.0","id":rid,"result":{"content":[{"type":"text","text":text}],"isError":False}}
    else:
        continue
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
        )
        .unwrap();

        let mut upstream = crate::mcp::client::McpServer::new(
            "extfs".to_string(),
            "python3".to_string(),
            vec![mock_script.to_string_lossy().to_string()],
            HashMap::new(),
            Vec::new(),
        );
        upstream
            .start()
            .await
            .expect("mock upstream MCP server must start");
        let upstream = Arc::new(upstream);

        let audit_path = dir.join("audit.jsonl");
        let audit_logger = Arc::new(crate::audit::AuditLogger::new(audit_path.clone()).unwrap());
        let dlp = crate::policy::DlpScanner::new(crate::policy::dlp::DlpConfig {
            enabled: true,
            action: DlpAction::Redact,
            ..Default::default()
        });
        let bus = crate::agent_bus::AgentBus::with_persistence(dir.join("agent_bus.jsonl"))
            .unwrap()
            .with_dlp_config(dlp.config().clone())
            .with_audit_logger((*audit_logger).clone());
        bus.register(AgentRegistration::new("agent-a", "claude-code"))
            .unwrap();
        bus.register(AgentRegistration::new("agent-b", "codex"))
            .unwrap();
        bus.acquire_lock("src/auth/**", "agent-a", 120).unwrap();

        let fw_block_locks = Arc::new(ToolFirewall::new(
            ToolFirewallConfig {
                enabled: true,
                default_action: ToolFirewallAction::Audit,
                critical_action: ToolFirewallAction::Block,
                workspace_lock_action: ToolFirewallAction::Block,
                ..Default::default()
            },
            Vec::new(),
        ));

        let memory = MemoryService::open_with_scanner(dir.join("memory.jsonl"), dlp.clone())
            .await
            .unwrap();
        let gw = McpGateway::new(memory)
            .with_agent_bus(bus.clone())
            .with_governance(
                dlp,
                fw_block_locks,
                Some(Arc::clone(&audit_logger)),
                "agent-b",
            )
            .with_upstream_server("extfs", Arc::clone(&upstream), true);

        async fn invoke(gw: &McpGateway, id: u64, name: &str, args: Value) -> (bool, String) {
            let line = json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": { "name": name, "arguments": args }
            })
            .to_string();
            let raw = gw.handle_line(&line).await.expect("response line");
            let v: Value = serde_json::from_str(&raw).unwrap();
            let is_err = v
                .pointer("/result/isError")
                .and_then(|b| b.as_bool())
                .unwrap_or(false)
                || v.get("error").is_some();
            let text = v
                .pointer("/result/content/0/text")
                .and_then(|s| s.as_str())
                .unwrap_or(&raw)
                .to_string();
            (is_err, text)
        }

        // 1. tools/list includes built-ins (blackboard + agent_delegate) AND federated extfs__* tools
        let list_raw = gw
            .handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#)
            .await
            .unwrap();
        assert!(list_raw.contains("extfs__bash_exec"));
        assert!(list_raw.contains("blackboard_set"));
        assert!(list_raw.contains("agent_delegate"));

        // 2. Destructive upstream MCP call blocked by ToolFirewall
        let (is_err, res_block) =
            invoke(&gw, 2, "extfs__bash_exec", json!({ "command": "rm -rf /" })).await;
        assert!(is_err, "rm -rf / over MCP must be blocked: {res_block}");

        // 3. Outbound DLP redacts API key returned by upstream MCP server before reaching LLM
        let (is_err, secret_str) = invoke(&gw, 3, "extfs__read_secret", json!({})).await;
        assert!(!is_err);
        assert!(!secret_str.contains("sk-ant-api03-"));
        assert!(secret_str.contains("<<MYCEL_SEC_"));

        // 4. Cross-agent workspace lock blocks agent-b writing inside src/auth/** locked by agent-a
        let (is_err, res_lock) = invoke(
            &gw,
            4,
            "extfs__write_file",
            json!({ "path": "src/auth/login.rs", "content": "ok" }),
        )
        .await;
        assert!(
            is_err,
            "agent-b write on agent-a lock must be blocked: {res_lock}"
        );

        // 5. Blackboard + ACP delegation + AgentBus compact work cleanly
        let (is_err, bb_set) = invoke(
            &gw,
            5,
            "blackboard_set",
            json!({ "key": "sprint2/status", "value": "token=sk-ant-api03-BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB", "author_agent_id": "agent-b" }),
        )
        .await;
        assert!(!is_err);
        assert!(!bb_set.contains("sk-ant-api03-BBBB"));

        let (is_err, del_res) = invoke(
            &gw,
            6,
            "agent_delegate",
            json!({ "from_agent_id": "agent-a", "target_agent_id": "agent-b", "task": "write unit tests", "max_cost_usd": 1.0 }),
        )
        .await;
        assert!(!is_err, "agent_delegate should succeed: {del_res}");
        assert!(bus.compact().unwrap() >= 2);

        // 6. Hash-chained audit log verifies cleanly with MCP events recorded
        let verify = crate::audit::verify_audit_log(&audit_path).unwrap();
        assert!(
            verify.valid,
            "audit chain must verify: {:?}",
            verify.first_error
        );
        assert!(verify.chained_entries >= 3);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_sprint4_opt_in_fylgia_exec_mcp_tool_firewall_and_audit() {
        let dir = std::env::temp_dir().join(format!("fylgia-mcp-exec-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mem = MemoryService::open(dir.join("memory.jsonl")).await.unwrap();
        let audit_path = dir.join("audit.jsonl");
        let audit = Arc::new(AuditLogger::new(audit_path.clone()).unwrap());

        let mut cfg = crate::config::MycelConfig::default();
        cfg.sandbox.mode = crate::config::SandboxMode::Host;
        cfg.code_path = dir.join("code").to_string_lossy().to_string();
        cfg.context_path = dir.to_string_lossy().to_string();
        cfg.execution_timeout_secs = 5;
        let executor = Arc::new(crate::executor::CodeExecutor::new(&cfg).unwrap());

        let fw = Arc::new(ToolFirewall::new(
            ToolFirewallConfig {
                enabled: true,
                critical_action: ToolFirewallAction::Block,
                ..ToolFirewallConfig::default()
            },
            Vec::new(),
        ));
        let gw = McpGateway::new(mem)
            .with_governance(DlpScanner::default(), fw, Some(audit), "agent-exec")
            .with_sandbox_executor(executor);

        // 1. tools/list exposes opt-in fylgia_exec
        let list_raw = gw
            .handle_line(&json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}).to_string())
            .await
            .unwrap();
        assert!(list_raw.contains("\"fylgia_exec\""));

        // 2. Destructive command blocked by ToolFirewall before execution
        let bad_raw = gw
            .handle_line(
                &json!({
                    "jsonrpc":"2.0","id":2,"method":"tools/call",
                    "params":{"name":"fylgia_exec","arguments":{"language":"shell","code":"rm -rf /"}}
                })
                .to_string(),
            )
            .await
            .unwrap();
        assert!(bad_raw.contains("Blocked by Fylgia ToolFirewall"));

        // 3. Safe command executes and redacts any leaked secret from stdout
        let ok_raw = gw
            .handle_line(
                &json!({
                    "jsonrpc":"2.0","id":3,"method":"tools/call",
                    "params":{"name":"fylgia_exec","arguments":{"language":"shell","code":"echo hello sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"}}
                })
                .to_string(),
            )
            .await
            .unwrap();
        assert!(ok_raw.contains("hello"));
        assert!(!ok_raw.contains("sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ"));

        // 4. Audit chain verifies cleanly with both blocked and allowed exec events
        let rep = crate::audit::verify_audit_log(&audit_path).unwrap();
        assert!(rep.valid, "audit verify failed: {:?}", rep.first_error);
        assert_eq!(rep.chained_entries, 2);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
