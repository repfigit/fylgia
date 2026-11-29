//! Governed local MCP JSON-RPC 2.0 stdio gateway backed by [`MemoryService`].
//!
//! Strictly explicit and tool-driven: exposes memory CRUD/search/stats tools
//! over newline-delimited JSON-RPC (`initialize`, `notifications/initialized`,
//! `tools/list`, `tools/call`) without mutating or injecting into prompts.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::Result;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};

use crate::mcp::protocol::{
    error_codes, CallToolParams, CallToolResult, InitializeParams, InitializeResult, JsonRpcError,
    JsonRpcResponse, ListToolsResult, McpTool, RequestId, ServerCapabilities, ServerInfo,
    ToolContent, ToolsCapability,
};
use crate::memory::{MemoryScope, MemoryService};

const DEFAULT_PROTOCOL_VERSION: &str = "2024-11-05";
const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-03-26", "2024-11-05"];
const DEFAULT_SEARCH_LIMIT: usize = 10;
const DEFAULT_LIST_LIMIT: usize = 50;
const MAX_LIMIT: usize = 500;

#[derive(Debug, Deserialize)]
struct IncomingJsonRpc {
    jsonrpc: Option<String>,
    id: Option<Value>,
    method: Option<String>,
    #[serde(default)]
    params: Option<Value>,
}

/// Local MCP JSON-RPC 2.0 gateway exposing explicit `MemoryService` tools.
#[derive(Clone)]
pub struct McpGateway {
    memory: MemoryService,
    initialized: Arc<AtomicBool>,
}

impl McpGateway {
    /// Create a new [`McpGateway`] backed by `memory`.
    pub fn new(memory: MemoryService) -> Self {
        Self {
            memory,
            initialized: Arc::new(AtomicBool::new(false)),
        }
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
            "tools/list" => self.handle_tools_list(id),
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
                name: "mycel-mcp-gateway".to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
            },
        };

        match serde_json::to_value(result) {
            Ok(val) => ok_response(id, val),
            Err(err) => err_response(id, error_codes::INTERNAL_ERROR, err.to_string()),
        }
    }

    fn handle_tools_list(&self, id: RequestId) -> JsonRpcResponse {
        let result = ListToolsResult {
            tools: memory_tool_definitions(),
        };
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

        let tool_result = match call.name.as_str() {
            "memory_search" => self.tool_memory_search(&call.arguments).await,
            "memory_add" => self.tool_memory_add(&call.arguments).await,
            "memory_get" => self.tool_memory_get(&call.arguments).await,
            "memory_list" => self.tool_memory_list(&call.arguments).await,
            "memory_forget" => self.tool_memory_forget(&call.arguments).await,
            "memory_stats" => self.tool_memory_stats().await,
            unknown => {
                return err_response(
                    id,
                    error_codes::INVALID_PARAMS,
                    format!("Unknown tool: {unknown}"),
                );
            }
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

    async fn tool_memory_search(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let query = required_non_empty_str(args, "query")?;
        let scope = optional_scope(args, "scope")?;
        let limit = optional_limit(args, "limit", DEFAULT_SEARCH_LIMIT)?;

        let hits = self.memory.search(&query, scope.as_ref(), limit).await;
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

        let record = self
            .memory
            .add(&content, scope, tags, &source_client)
            .await
            .map_err(|e| ToolArgError::Execution(e.to_string()))?;

        json_text_result(&record)
    }

    async fn tool_memory_get(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let id = required_non_empty_str(args, "id")?;
        match self.memory.get(&id).await {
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

        let memories = self.memory.list(scope.as_ref(), limit).await;
        let payload = json!({
            "scope": scope.as_ref().map(MemoryScope::as_label),
            "count": memories.len(),
            "memories": memories,
        });
        json_text_result(&payload)
    }

    async fn tool_memory_forget(
        &self,
        args: &HashMap<String, Value>,
    ) -> std::result::Result<CallToolResult, ToolArgError> {
        let id = required_non_empty_str(args, "id")?;
        let deleted = self
            .memory
            .forget(&id)
            .await
            .map_err(|e| ToolArgError::Execution(e.to_string()))?;
        json_text_result(&json!({ "deleted": deleted, "id": id }))
    }

    async fn tool_memory_stats(&self) -> std::result::Result<CallToolResult, ToolArgError> {
        let stats = self.memory.stats().await;
        json_text_result(&stats)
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
            description: "Return aggregate statistics for the local Mycel memory store.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {}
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
        assert_eq!(init_res.server_info.name, "mycel-mcp-gateway");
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
                "memory_forget",
                "memory_stats"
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
}
