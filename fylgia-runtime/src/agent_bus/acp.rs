//! Lightweight Agent Client Protocol (ACP) JSON-RPC 2.0 types and router.
//!
//! Enables one agent harness to delegate bounded subtasks to another registered
//! agent through [`AgentBus`] while enforcing target validation, advisory
//! workspace locking, and automatic outbound DLP redaction on task prompts.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use chrono::{SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::agent_bus::{AgentBus, AgentBusError, AgentMessage};
use crate::policy::dlp::{DlpHit, DlpScanner};

/// JSON-RPC 2.0 protocol version string.
pub const JSONRPC_VERSION: &str = "2.0";

/// Standard JSON-RPC 2.0 error codes.
pub const PARSE_ERROR: i64 = -32700;
pub const INVALID_REQUEST: i64 = -32600;
pub const METHOD_NOT_FOUND: i64 = -32601;
pub const INVALID_PARAMS: i64 = -32602;
pub const INTERNAL_ERROR: i64 = -32603;

/// ACP domain-specific JSON-RPC error codes.
pub const UNKNOWN_TARGET_AGENT: i64 = -32001;
pub const DELEGATION_NOT_FOUND: i64 = -32002;
pub const INVALID_DELEGATION_TARGET: i64 = -32003;
pub const LOCK_CONTENTION: i64 = -32004;

/// JSON-RPC 2.0 request envelope for ACP calls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcpRequest {
    #[serde(default = "default_jsonrpc")]
    pub jsonrpc: String,
    #[serde(default)]
    pub id: Value,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

fn default_jsonrpc() -> String {
    JSONRPC_VERSION.to_string()
}

impl AcpRequest {
    pub fn new(id: impl Into<Value>, method: impl Into<String>, params: Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_string(),
            id: id.into(),
            method: method.into(),
            params,
        }
    }
}

/// JSON-RPC 2.0 error object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcpError {
    pub code: i64,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

impl AcpError {
    pub fn new(code: i64, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            data: None,
        }
    }

    pub fn with_data(mut self, data: Value) -> Self {
        self.data = Some(data);
        self
    }
}

/// JSON-RPC 2.0 response envelope for ACP calls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcpResponse {
    pub jsonrpc: String,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<AcpError>,
}

impl AcpResponse {
    pub fn ok(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_string(),
            id,
            result: Some(result),
            error: None,
        }
    }

    pub fn err(id: Value, error: AcpError) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_string(),
            id,
            result: None,
            error: Some(error),
        }
    }
}

/// Parameters for the `agent/delegate` ACP method.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcpDelegateParams {
    pub from_agent_id: String,
    pub target_agent_id: String,
    pub task_prompt: String,
    #[serde(default)]
    pub context: Value,
    #[serde(default)]
    pub max_cost_usd: Option<f64>,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    #[serde(default)]
    pub workspace_lock_resource: Option<String>,
}

/// Lifecycle state of an ACP delegation request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcpDelegationStatus {
    Delivered,
    Completed,
    Failed,
    Cancelled,
}

/// Result returned from a successful `agent/delegate` call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcpDelegateResult {
    pub delegation_id: String,
    pub message_id: String,
    pub from_agent_id: String,
    pub target_agent_id: String,
    pub status: AcpDelegationStatus,
    pub dlp_redacted: bool,
    pub dlp_hits: Vec<DlpHit>,
    pub redacted_prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_cost_usd: Option<f64>,
}

/// Tracked delegation record maintained by [`AcpRouter`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcpDelegationRecord {
    pub delegation_id: String,
    pub message_id: String,
    pub from_agent_id: String,
    pub target_agent_id: String,
    pub status: AcpDelegationStatus,
    pub dlp_hits: Vec<DlpHit>,
    pub redacted_prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_cost_usd: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workspace_lock_resource: Option<String>,
    pub created_at_utc: String,
    pub updated_at_utc: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct DelegationIdParams {
    delegation_id: String,
}

#[derive(Debug, Clone, Deserialize)]
struct CompleteDelegationParams {
    delegation_id: String,
    #[serde(default)]
    output: Option<String>,
    #[serde(default)]
    error: Option<String>,
}

/// Routes lightweight ACP JSON-RPC 2.0 requests over [`AgentBus`].
#[derive(Clone)]
pub struct AcpRouter {
    bus: AgentBus,
    delegations: Arc<RwLock<HashMap<String, AcpDelegationRecord>>>,
    scanner: DlpScanner,
}

impl AcpRouter {
    pub fn new(bus: AgentBus) -> Self {
        Self {
            bus,
            delegations: Arc::new(RwLock::new(HashMap::new())),
            scanner: DlpScanner::default(),
        }
    }

    /// Parse a raw JSON-RPC 2.0 payload string and route it.
    pub fn handle_json(&self, raw_json: &str) -> AcpResponse {
        let req: AcpRequest = match serde_json::from_str(raw_json) {
            Ok(req) => req,
            Err(err) => {
                return AcpResponse::err(
                    Value::Null,
                    AcpError::new(PARSE_ERROR, format!("invalid JSON-RPC payload: {err}")),
                );
            }
        };
        self.handle_request(req)
    }

    /// Dispatch a parsed [`AcpRequest`] and return an [`AcpResponse`].
    pub fn handle_request(&self, req: AcpRequest) -> AcpResponse {
        if req.jsonrpc != JSONRPC_VERSION {
            return AcpResponse::err(
                req.id,
                AcpError::new(
                    INVALID_REQUEST,
                    format!("unsupported jsonrpc version '{}'", req.jsonrpc),
                ),
            );
        }

        let id = req.id.clone();
        match req.method.as_str() {
            "agent/delegate" | "acp/delegate" => {
                let params: AcpDelegateParams = match serde_json::from_value(req.params) {
                    Ok(p) => p,
                    Err(err) => {
                        return AcpResponse::err(
                            id,
                            AcpError::new(
                                INVALID_PARAMS,
                                format!("invalid delegate params: {err}"),
                            ),
                        );
                    }
                };
                match self.delegate(params) {
                    Ok(result) => match serde_json::to_value(result) {
                        Ok(val) => AcpResponse::ok(id, val),
                        Err(err) => AcpResponse::err(
                            id,
                            AcpError::new(INTERNAL_ERROR, format!("serialization failed: {err}")),
                        ),
                    },
                    Err(err) => AcpResponse::err(id, err),
                }
            }
            "agent/status" | "acp/status" => {
                let params: DelegationIdParams = match serde_json::from_value(req.params) {
                    Ok(p) => p,
                    Err(err) => {
                        return AcpResponse::err(
                            id,
                            AcpError::new(INVALID_PARAMS, format!("invalid status params: {err}")),
                        );
                    }
                };
                match self.get_delegation(&params.delegation_id) {
                    Some(record) => match serde_json::to_value(record) {
                        Ok(val) => AcpResponse::ok(id, val),
                        Err(err) => AcpResponse::err(
                            id,
                            AcpError::new(INTERNAL_ERROR, format!("serialization failed: {err}")),
                        ),
                    },
                    None => AcpResponse::err(
                        id,
                        AcpError::new(
                            DELEGATION_NOT_FOUND,
                            format!("delegation '{}' not found", params.delegation_id),
                        ),
                    ),
                }
            }
            "agent/complete" | "acp/complete" => {
                let params: CompleteDelegationParams = match serde_json::from_value(req.params) {
                    Ok(p) => p,
                    Err(err) => {
                        return AcpResponse::err(
                            id,
                            AcpError::new(
                                INVALID_PARAMS,
                                format!("invalid complete params: {err}"),
                            ),
                        );
                    }
                };
                match self.complete_delegation(&params.delegation_id, params.output, params.error) {
                    Ok(record) => match serde_json::to_value(record) {
                        Ok(val) => AcpResponse::ok(id, val),
                        Err(err) => AcpResponse::err(
                            id,
                            AcpError::new(INTERNAL_ERROR, format!("serialization failed: {err}")),
                        ),
                    },
                    Err(err) => AcpResponse::err(id, err),
                }
            }
            "agent/cancel" | "acp/cancel" => {
                let params: DelegationIdParams = match serde_json::from_value(req.params) {
                    Ok(p) => p,
                    Err(err) => {
                        return AcpResponse::err(
                            id,
                            AcpError::new(INVALID_PARAMS, format!("invalid cancel params: {err}")),
                        );
                    }
                };
                match self.cancel_delegation(&params.delegation_id) {
                    Ok(record) => match serde_json::to_value(record) {
                        Ok(val) => AcpResponse::ok(id, val),
                        Err(err) => AcpResponse::err(
                            id,
                            AcpError::new(INTERNAL_ERROR, format!("serialization failed: {err}")),
                        ),
                    },
                    Err(err) => AcpResponse::err(id, err),
                }
            }
            "agent/list" | "acp/list" => {
                let agents = self.bus.list_agents();
                match serde_json::to_value(agents) {
                    Ok(val) => AcpResponse::ok(id, val),
                    Err(err) => AcpResponse::err(
                        id,
                        AcpError::new(INTERNAL_ERROR, format!("serialization failed: {err}")),
                    ),
                }
            }
            "agent/delegations" | "acp/delegations" => {
                let delegations = self.list_delegations();
                match serde_json::to_value(delegations) {
                    Ok(val) => AcpResponse::ok(id, val),
                    Err(err) => AcpResponse::err(
                        id,
                        AcpError::new(INTERNAL_ERROR, format!("serialization failed: {err}")),
                    ),
                }
            }
            other => AcpResponse::err(
                id,
                AcpError::new(METHOD_NOT_FOUND, format!("unknown ACP method '{other}'")),
            ),
        }
    }

    /// Validate delegation parameters, redact secrets from prompt/context, optionally
    /// acquire an advisory lock, deliver to the target agent's inbox, and track state.
    pub fn delegate(&self, params: AcpDelegateParams) -> Result<AcpDelegateResult, AcpError> {
        let from_agent_id = params.from_agent_id.trim().to_string();
        let target_agent_id = params.target_agent_id.trim().to_string();
        let prompt = params.task_prompt.trim().to_string();

        if from_agent_id.is_empty() || target_agent_id.is_empty() || prompt.is_empty() {
            return Err(AcpError::new(
                INVALID_PARAMS,
                "from_agent_id, target_agent_id, and task_prompt must not be empty",
            ));
        }

        if from_agent_id == target_agent_id {
            return Err(AcpError::new(
                INVALID_DELEGATION_TARGET,
                "cannot delegate a task from an agent to itself",
            ));
        }

        if let Some(cost) = params.max_cost_usd {
            if !cost.is_finite() || cost <= 0.0 {
                return Err(AcpError::new(
                    INVALID_PARAMS,
                    "max_cost_usd must be a positive finite number",
                ));
            }
        }

        if self.bus.get_agent(&target_agent_id).is_none() {
            return Err(AcpError::new(
                UNKNOWN_TARGET_AGENT,
                format!("delegation target '{target_agent_id}' is not registered"),
            ));
        }

        let lock_resource = params
            .workspace_lock_resource
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

        if let Some(ref resource) = lock_resource {
            let ttl_secs = params.timeout_secs.unwrap_or(300).max(1);
            if let Err(err) = self.bus.acquire_lock(resource, &target_agent_id, ttl_secs) {
                let code = match err {
                    AgentBusError::LockContention { .. } => LOCK_CONTENTION,
                    _ => INVALID_PARAMS,
                };
                return Err(AcpError::new(code, err.to_string()));
            }
        }

        let delegation_id = format!("acp-{}", Uuid::new_v4());
        let mut msg = AgentMessage::direct(&from_agent_id, &target_agent_id, &prompt);
        msg.topic = Some("acp/delegate".to_string());
        msg.metadata = serde_json::json!({
            "delegation_id": delegation_id,
            "context": params.context,
            "max_cost_usd": params.max_cost_usd,
            "timeout_secs": params.timeout_secs,
            "workspace_lock_resource": lock_resource,
        });

        let receipt = match self.bus.send(msg) {
            Ok(r) => r,
            Err(err) => {
                if let Some(ref resource) = lock_resource {
                    let _ = self.bus.release_lock(resource, &target_agent_id);
                }
                let code = match err {
                    AgentBusError::UnknownAgent(_) => UNKNOWN_TARGET_AGENT,
                    _ => INTERNAL_ERROR,
                };
                return Err(AcpError::new(code, err.to_string()));
            }
        };

        // Retrieve the redacted prompt that was actually delivered to the inbox.
        let redacted_prompt = self
            .bus
            .peek_inbox(&target_agent_id, 64)
            .into_iter()
            .rev()
            .find(|m| m.message_id == receipt.message_id)
            .map(|m| m.content)
            .unwrap_or_else(|| self.scanner.scan_str(&prompt).redacted_text);

        let now = Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true);
        let record = AcpDelegationRecord {
            delegation_id: delegation_id.clone(),
            message_id: receipt.message_id.clone(),
            from_agent_id: from_agent_id.clone(),
            target_agent_id: target_agent_id.clone(),
            status: AcpDelegationStatus::Delivered,
            dlp_hits: receipt.dlp_hits.clone(),
            redacted_prompt: redacted_prompt.clone(),
            max_cost_usd: params.max_cost_usd,
            workspace_lock_resource: lock_resource,
            created_at_utc: now.clone(),
            updated_at_utc: now,
            output: None,
            error: None,
        };

        self.delegations
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(delegation_id.clone(), record);

        Ok(AcpDelegateResult {
            delegation_id,
            message_id: receipt.message_id,
            from_agent_id,
            target_agent_id,
            status: AcpDelegationStatus::Delivered,
            dlp_redacted: !receipt.dlp_hits.is_empty(),
            dlp_hits: receipt.dlp_hits,
            redacted_prompt,
            max_cost_usd: params.max_cost_usd,
        })
    }

    pub fn get_delegation(&self, delegation_id: &str) -> Option<AcpDelegationRecord> {
        self.delegations
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(delegation_id.trim())
            .cloned()
    }

    /// Delegate a subtask while enforcing an optional remaining spend budget ceiling.
    pub fn delegate_with_budget_check(
        &self,
        params: AcpDelegateParams,
        remaining_budget_usd: Option<f64>,
    ) -> Result<AcpDelegateResult, AcpError> {
        if let (Some(req_budget), Some(rem)) = (params.max_cost_usd, remaining_budget_usd) {
            if req_budget.is_finite() && rem.is_finite() && req_budget > rem.max(0.0) {
                return Err(AcpError::new(
                    INVALID_PARAMS,
                    format!(
                        "requested delegation budget ${req_budget:.4} exceeds remaining daily spend headroom ${:.4}",
                        rem.max(0.0)
                    ),
                ));
            }
        }
        self.delegate(params)
    }

    pub fn list_delegations(&self) -> Vec<AcpDelegationRecord> {
        let mut records: Vec<AcpDelegationRecord> = self
            .delegations
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .values()
            .cloned()
            .collect();
        records.sort_by(|a, b| a.created_at_utc.cmp(&b.created_at_utc));
        records
    }

    pub fn complete_delegation(
        &self,
        delegation_id: &str,
        output: Option<String>,
        error: Option<String>,
    ) -> Result<AcpDelegationRecord, AcpError> {
        let mut guard = self
            .delegations
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(record) = guard.get_mut(delegation_id.trim()) else {
            return Err(AcpError::new(
                DELEGATION_NOT_FOUND,
                format!("delegation '{delegation_id}' not found"),
            ));
        };

        record.output = output.map(|o| self.scanner.scan_str(&o).redacted_text);
        record.error = error.map(|e| self.scanner.scan_str(&e).redacted_text);
        record.status = if record.error.is_some() {
            AcpDelegationStatus::Failed
        } else {
            AcpDelegationStatus::Completed
        };
        record.updated_at_utc = Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true);

        if let Some(ref resource) = record.workspace_lock_resource {
            let _ = self.bus.release_lock(resource, &record.target_agent_id);
        }

        Ok(record.clone())
    }

    pub fn cancel_delegation(&self, delegation_id: &str) -> Result<AcpDelegationRecord, AcpError> {
        let mut guard = self
            .delegations
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(record) = guard.get_mut(delegation_id.trim()) else {
            return Err(AcpError::new(
                DELEGATION_NOT_FOUND,
                format!("delegation '{delegation_id}' not found"),
            ));
        };

        record.status = AcpDelegationStatus::Cancelled;
        record.updated_at_utc = Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true);

        if let Some(ref resource) = record.workspace_lock_resource {
            let _ = self.bus.release_lock(resource, &record.target_agent_id);
        }

        Ok(record.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent_bus::AgentRegistration;
    use crate::policy::dlp::SecretKind;

    #[test]
    fn test_acp_jsonrpc_delegation_routing_dlp_and_tracking() {
        let bus = AgentBus::new();
        bus.register(AgentRegistration::new("orchestrator", "pi"))
            .unwrap();
        bus.register(AgentRegistration::new("reviewer", "claude-code"))
            .unwrap();

        let router = AcpRouter::new(bus.clone());

        let secret = "sk-ant-api03-AbCdEf1234567890GhIjKlMnOpQr";
        let req_json = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "agent/delegate",
            "params": {
                "from_agent_id": "orchestrator",
                "target_agent_id": "reviewer",
                "task_prompt": format!("Audit auth diff without leaking {secret}"),
                "context": { "pr": 12, "token": "AKIAIOSFODNN7EXAMPLE" },
                "max_cost_usd": 0.75,
                "workspace_lock_resource": "/repo/src/auth.rs"
            }
        })
        .to_string();

        let resp = router.handle_json(&req_json);
        assert!(resp.error.is_none(), "unexpected error: {:?}", resp.error);
        assert_eq!(resp.id, Value::from(7));

        let result: AcpDelegateResult = serde_json::from_value(resp.result.unwrap()).unwrap();
        assert_eq!(result.target_agent_id, "reviewer");
        assert_eq!(result.status, AcpDelegationStatus::Delivered);
        assert!(result.dlp_redacted);
        assert_eq!(result.dlp_hits.len(), 2);
        assert_eq!(result.dlp_hits[0].kind, SecretKind::AnthropicKey);
        assert_eq!(result.dlp_hits[1].kind, SecretKind::AwsAccessKey);
        assert!(!result.redacted_prompt.contains(secret));
        assert!(result.redacted_prompt.contains("<<MYCEL_SEC_1>>"));

        // Target agent received the redacted delegation in its inbox and holds the lock.
        let inbox = bus.read_inbox("reviewer", 10).unwrap();
        assert_eq!(inbox.len(), 1);
        assert!(!inbox[0].content.contains(secret));
        assert!(!inbox[0]
            .metadata
            .to_string()
            .contains("AKIAIOSFODNN7EXAMPLE"));
        assert_eq!(bus.list_locks().len(), 1);

        // Status lookup and completion release the advisory lock.
        let complete_resp = router.handle_request(AcpRequest::new(
            8,
            "agent/complete",
            serde_json::json!({
                "delegation_id": result.delegation_id,
                "output": "Approved; rotated AKIAIOSFODNN7EXAMPLE"
            }),
        ));
        assert!(complete_resp.error.is_none());
        let completed: AcpDelegationRecord =
            serde_json::from_value(complete_resp.result.unwrap()).unwrap();
        assert_eq!(completed.status, AcpDelegationStatus::Completed);
        assert_eq!(
            completed.output.as_deref(),
            Some("Approved; rotated <<MYCEL_SEC_1>>")
        );
        assert!(bus.list_locks().is_empty());
    }

    #[test]
    fn test_acp_jsonrpc_error_cases() {
        let bus = AgentBus::new();
        bus.register(AgentRegistration::new("agent-a", "pi"))
            .unwrap();
        let router = AcpRouter::new(bus);

        // Malformed JSON -> PARSE_ERROR
        let parse_err = router.handle_json("{not valid json");
        assert_eq!(parse_err.error.unwrap().code, PARSE_ERROR);

        // Wrong JSON-RPC version -> INVALID_REQUEST
        let bad_ver = router.handle_request(AcpRequest {
            jsonrpc: "1.0".to_string(),
            id: Value::from(1),
            method: "agent/list".to_string(),
            params: Value::Null,
        });
        assert_eq!(bad_ver.error.unwrap().code, INVALID_REQUEST);

        // Unknown method -> METHOD_NOT_FOUND
        let missing_method = router.handle_request(AcpRequest::new(2, "agent/nope", Value::Null));
        assert_eq!(missing_method.error.unwrap().code, METHOD_NOT_FOUND);

        // Unknown target agent -> UNKNOWN_TARGET_AGENT
        let unknown_target = router.handle_request(AcpRequest::new(
            3,
            "agent/delegate",
            serde_json::json!({
                "from_agent_id": "agent-a",
                "target_agent_id": "ghost-agent",
                "task_prompt": "run checks"
            }),
        ));
        assert_eq!(unknown_target.error.unwrap().code, UNKNOWN_TARGET_AGENT);

        // Self-delegation -> INVALID_DELEGATION_TARGET
        let self_delegate = router.handle_request(AcpRequest::new(
            4,
            "agent/delegate",
            serde_json::json!({
                "from_agent_id": "agent-a",
                "target_agent_id": "agent-a",
                "task_prompt": "run checks"
            }),
        ));
        assert_eq!(self_delegate.error.unwrap().code, INVALID_DELEGATION_TARGET);

        // Unknown delegation status -> DELEGATION_NOT_FOUND
        let missing_status = router.handle_request(AcpRequest::new(
            5,
            "agent/status",
            serde_json::json!({ "delegation_id": "acp-does-not-exist" }),
        ));
        assert_eq!(missing_status.error.unwrap().code, DELEGATION_NOT_FOUND);
    }
}
