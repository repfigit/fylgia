//! Optional Herdr workspace adapter (`HERDR_ENV=1` + `HERDR_SOCKET_PATH`).
//!
//! Discovers sibling workspace panes/agents and dispatches native Herdr approval
//! notifications without duplicating terminal management. Gracefully degrades to
//! a no-op/error when not running inside a Herdr workspace.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::process::Command;

use crate::policy::dlp::DlpScanner;

/// Sibling pane metadata discovered from a Herdr workspace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HerdrPane {
    pub pane_id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub active: bool,
}

/// Native approval notification payload sent to Herdr.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HerdrApprovalNotification {
    pub approval_id: String,
    pub title: String,
    pub summary: String,
    #[serde(default)]
    pub client_id: Option<String>,
    #[serde(default)]
    pub estimated_cost_usd: Option<f64>,
}

/// Structured command/socket specification for invoking Herdr.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HerdrCommandSpec {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub socket_path: PathBuf,
    pub json_payload: Value,
}

/// Optional adapter active only when `HERDR_ENV=1` and `HERDR_SOCKET_PATH` are set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HerdrAdapter {
    socket_path: PathBuf,
    workspace_id: Option<String>,
    pane_id: Option<String>,
    herdr_bin: PathBuf,
}

impl HerdrAdapter {
    /// Construct a [`HerdrAdapter`] from process environment variables.
    ///
    /// Returns `None` unless `HERDR_ENV=1` and `HERDR_SOCKET_PATH` is non-empty.
    pub fn from_env() -> Option<Self> {
        Self::from_env_lookup(|key| std::env::var(key).ok())
    }

    /// Construct a [`HerdrAdapter`] from an explicit environment lookup function.
    pub fn from_env_lookup<F>(lookup: F) -> Option<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        let herdr_env = lookup("HERDR_ENV")?;
        if herdr_env.trim() != "1" {
            return None;
        }

        let socket_raw = lookup("HERDR_SOCKET_PATH")?;
        let socket_trimmed = socket_raw.trim();
        if socket_trimmed.is_empty() {
            return None;
        }

        let workspace_id = lookup("HERDR_WORKSPACE_ID")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let pane_id = lookup("HERDR_PANE_ID")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let herdr_bin = lookup("HERDR_BIN")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("herdr"));

        Some(Self {
            socket_path: PathBuf::from(socket_trimmed),
            workspace_id,
            pane_id,
            herdr_bin,
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    pub fn workspace_id(&self) -> Option<&str> {
        self.workspace_id.as_deref()
    }

    pub fn pane_id(&self) -> Option<&str> {
        self.pane_id.as_deref()
    }

    /// Build a structured query specification for discovering sibling workspace panes.
    pub fn build_list_panes_command(&self) -> HerdrCommandSpec {
        let mut args = vec![
            "--socket".to_string(),
            self.socket_path.display().to_string(),
            "panes".to_string(),
            "list".to_string(),
            "--json".to_string(),
        ];
        if let Some(ws) = &self.workspace_id {
            args.push("--workspace".to_string());
            args.push(ws.clone());
        }

        let json_payload = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "panes.list",
            "params": {
                "workspace_id": self.workspace_id,
                "caller_pane_id": self.pane_id,
            }
        });

        HerdrCommandSpec {
            program: self.herdr_bin.clone(),
            args,
            socket_path: self.socket_path.clone(),
            json_payload,
        }
    }

    /// Build a structured notification specification, DLP-redacting `title` and `summary`.
    pub fn build_notify_approval_command(
        &self,
        notification: &HerdrApprovalNotification,
    ) -> HerdrCommandSpec {
        let scanner = DlpScanner::default();
        let clean_title = scanner.scan_str(&notification.title).redacted_text;
        let clean_summary = scanner.scan_str(&notification.summary).redacted_text;

        let mut args = vec![
            "--socket".to_string(),
            self.socket_path.display().to_string(),
            "notify".to_string(),
            "--approval-id".to_string(),
            notification.approval_id.clone(),
            "--title".to_string(),
            clean_title.clone(),
            "--summary".to_string(),
            clean_summary.clone(),
            "--json".to_string(),
        ];
        if let Some(ws) = &self.workspace_id {
            args.push("--workspace".to_string());
            args.push(ws.clone());
        }

        let json_payload = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "notifications.approval_required",
            "params": {
                "approval_id": notification.approval_id,
                "title": clean_title,
                "summary": clean_summary,
                "client_id": notification.client_id,
                "estimated_cost_usd": notification.estimated_cost_usd,
                "workspace_id": self.workspace_id,
                "pane_id": self.pane_id,
            }
        });

        HerdrCommandSpec {
            program: self.herdr_bin.clone(),
            args,
            socket_path: self.socket_path.clone(),
            json_payload,
        }
    }

    /// Parse pane discovery output from either a raw JSON array or `{"panes":[...]}` / JSON-RPC result.
    pub fn parse_panes_output(raw: &str) -> Result<Vec<HerdrPane>> {
        let value: Value =
            serde_json::from_str(raw.trim()).context("invalid JSON in herdr panes response")?;
        let candidate = if let Some(result) = value.get("result") {
            result.get("panes").unwrap_or(result)
        } else if let Some(panes) = value.get("panes") {
            panes
        } else {
            &value
        };

        serde_json::from_value(candidate.clone()).context("failed to decode herdr pane list")
    }

    /// Query sibling workspace panes via `HERDR_SOCKET_PATH`, falling back to `herdr` CLI.
    pub async fn list_workspace_panes(&self) -> Result<Vec<HerdrPane>> {
        let spec = self.build_list_panes_command();
        match self.query_socket(&spec.json_payload).await {
            Ok(raw) => Self::parse_panes_output(&raw),
            Err(sock_err) => match self.run_cli(&spec).await {
                Ok(stdout) => Self::parse_panes_output(&stdout),
                Err(cli_err) => anyhow::bail!(
                    "herdr sibling pane query failed (socket: {sock_err}; cli: {cli_err})"
                ),
            },
        }
    }

    /// Push a native Herdr approval notification via `HERDR_SOCKET_PATH`, falling back to `herdr` CLI.
    pub async fn notify_approval_required(
        &self,
        notification: &HerdrApprovalNotification,
    ) -> Result<()> {
        let spec = self.build_notify_approval_command(notification);
        match self.query_socket(&spec.json_payload).await {
            Ok(_) => Ok(()),
            Err(sock_err) => match self.run_cli(&spec).await {
                Ok(_) => Ok(()),
                Err(cli_err) => anyhow::bail!(
                    "herdr approval notification failed (socket: {sock_err}; cli: {cli_err})"
                ),
            },
        }
    }

    async fn query_socket(&self, payload: &Value) -> Result<String> {
        let stream = UnixStream::connect(&self.socket_path)
            .await
            .with_context(|| format!("cannot connect to {}", self.socket_path.display()))?;
        let (reader, mut writer) = stream.into_split();
        let line = serde_json::to_string(payload)?;
        writer.write_all(line.as_bytes()).await?;
        writer.write_all(b"\n").await?;
        writer.flush().await?;

        let mut buf_reader = BufReader::new(reader);
        let mut resp_line = String::new();
        buf_reader.read_line(&mut resp_line).await?;
        if resp_line.trim().is_empty() {
            anyhow::bail!("empty response from herdr socket");
        }
        Ok(resp_line)
    }

    async fn run_cli(&self, spec: &HerdrCommandSpec) -> Result<String> {
        let output = Command::new(&spec.program)
            .args(&spec.args)
            .output()
            .await
            .with_context(|| format!("failed to execute {}", spec.program.display()))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            anyhow::bail!(
                "{} exited with {}: {}",
                spec.program.display(),
                output.status,
                stderr.trim()
            );
        }

        Ok(String::from_utf8_lossy(&output.stdout).to_string())
    }
}

/// Discover sibling panes when running inside Herdr; degrades to an empty list outside Herdr.
pub async fn discover_sibling_panes_if_available() -> Vec<HerdrPane> {
    let Some(adapter) = HerdrAdapter::from_env() else {
        return Vec::new();
    };
    adapter.list_workspace_panes().await.unwrap_or_default()
}

/// Send a native approval notification when running inside Herdr; degrades to `false` outside Herdr.
pub async fn notify_approval_if_available(notification: &HerdrApprovalNotification) -> bool {
    let Some(adapter) = HerdrAdapter::from_env() else {
        return false;
    };
    adapter.notify_approval_required(notification).await.is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Mutex;
    use tokio::net::UnixListener;
    use uuid::Uuid;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn test_herdr_from_env_gating_unset_vs_set() {
        // Pure lookup cases
        assert!(HerdrAdapter::from_env_lookup(|_| None).is_none());

        let only_env = HashMap::from([("HERDR_ENV", "1")]);
        assert!(
            HerdrAdapter::from_env_lookup(|k| only_env.get(k).map(|s| s.to_string())).is_none()
        );

        let wrong_env =
            HashMap::from([("HERDR_ENV", "0"), ("HERDR_SOCKET_PATH", "/tmp/herdr.sock")]);
        assert!(
            HerdrAdapter::from_env_lookup(|k| wrong_env.get(k).map(|s| s.to_string())).is_none()
        );

        let empty_sock = HashMap::from([("HERDR_ENV", "1"), ("HERDR_SOCKET_PATH", "   ")]);
        assert!(
            HerdrAdapter::from_env_lookup(|k| empty_sock.get(k).map(|s| s.to_string())).is_none()
        );

        let valid = HashMap::from([
            ("HERDR_ENV", "1"),
            ("HERDR_SOCKET_PATH", "/tmp/herdr-ws.sock"),
            ("HERDR_WORKSPACE_ID", "ws-42"),
            ("HERDR_PANE_ID", "pane-1"),
        ]);
        let adapter =
            HerdrAdapter::from_env_lookup(|k| valid.get(k).map(|s| s.to_string())).unwrap();
        assert_eq!(adapter.socket_path(), Path::new("/tmp/herdr-ws.sock"));
        assert_eq!(adapter.workspace_id(), Some("ws-42"));
        assert_eq!(adapter.pane_id(), Some("pane-1"));

        // Actual std::env::var gating check via HerdrAdapter::from_env()
        let _guard = ENV_LOCK.lock().unwrap();
        let prev_env = std::env::var_os("HERDR_ENV");
        let prev_sock = std::env::var_os("HERDR_SOCKET_PATH");

        std::env::remove_var("HERDR_ENV");
        std::env::remove_var("HERDR_SOCKET_PATH");
        assert!(HerdrAdapter::from_env().is_none());

        std::env::set_var("HERDR_ENV", "1");
        assert!(HerdrAdapter::from_env().is_none());

        std::env::set_var("HERDR_SOCKET_PATH", "/tmp/herdr-real-env.sock");
        let from_real_env = HerdrAdapter::from_env().unwrap();
        assert_eq!(
            from_real_env.socket_path(),
            Path::new("/tmp/herdr-real-env.sock")
        );

        match prev_env {
            Some(v) => std::env::set_var("HERDR_ENV", v),
            None => std::env::remove_var("HERDR_ENV"),
        }
        match prev_sock {
            Some(v) => std::env::set_var("HERDR_SOCKET_PATH", v),
            None => std::env::remove_var("HERDR_SOCKET_PATH"),
        }
    }

    #[test]
    fn test_herdr_command_builders_and_dlp_redaction() {
        let valid = HashMap::from([
            ("HERDR_ENV", "1"),
            ("HERDR_SOCKET_PATH", "/tmp/herdr.sock"),
            ("HERDR_WORKSPACE_ID", "ws-1"),
        ]);
        let adapter =
            HerdrAdapter::from_env_lookup(|k| valid.get(k).map(|s| s.to_string())).unwrap();

        let list_spec = adapter.build_list_panes_command();
        assert!(list_spec.args.contains(&"panes".to_string()));
        assert!(list_spec.args.contains(&"list".to_string()));
        assert_eq!(list_spec.json_payload["method"], "panes.list");

        let notify_spec = adapter.build_notify_approval_command(&HerdrApprovalNotification {
            approval_id: "apr-99".to_string(),
            title: "Spend limit approval".to_string(),
            summary: "Using key sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWx".to_string(),
            client_id: Some("opencode".to_string()),
            estimated_cost_usd: Some(2.5),
        });
        assert_eq!(
            notify_spec.json_payload["method"],
            "notifications.approval_required"
        );
        let summary = notify_spec.json_payload["params"]["summary"]
            .as_str()
            .unwrap();
        assert!(!summary.contains("sk-proj-"));
        assert!(summary.contains("<<MYCEL_SEC_1>>"));
    }

    #[tokio::test]
    async fn test_herdr_unix_socket_pane_discovery_and_notification() {
        let dir = std::env::temp_dir().join(format!("mycel-herdr-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let sock_path = dir.join("herdr.sock");
        let listener = UnixListener::bind(&sock_path).unwrap();

        let server = tokio::spawn(async move {
            for idx in 0..2 {
                let (stream, _) = listener.accept().await.unwrap();
                let (reader, mut writer) = stream.into_split();
                let mut lines = BufReader::new(reader);
                let mut req_line = String::new();
                lines.read_line(&mut req_line).await.unwrap();
                let req: Value = serde_json::from_str(&req_line).unwrap();

                if idx == 0 {
                    assert_eq!(req["method"], "panes.list");
                    let resp = serde_json::json!({
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": {
                            "panes": [
                                {
                                    "pane_id": "pane-1",
                                    "title": "opencode",
                                    "agent_id": "agent-opencode",
                                    "active": true
                                },
                                {
                                    "pane_id": "pane-2",
                                    "title": "pi",
                                    "agent_id": "agent-pi",
                                    "active": false
                                }
                            ]
                        }
                    });
                    writer
                        .write_all(format!("{resp}\n").as_bytes())
                        .await
                        .unwrap();
                } else {
                    assert_eq!(req["method"], "notifications.approval_required");
                    assert_eq!(req["params"]["approval_id"], "apr-1");
                    let resp =
                        serde_json::json!({ "jsonrpc": "2.0", "id": 1, "result": { "ok": true } });
                    writer
                        .write_all(format!("{resp}\n").as_bytes())
                        .await
                        .unwrap();
                }
            }
        });

        let env = HashMap::from([
            ("HERDR_ENV", "1".to_string()),
            ("HERDR_SOCKET_PATH", sock_path.display().to_string()),
        ]);
        let adapter = HerdrAdapter::from_env_lookup(|k| env.get(k).cloned()).unwrap();

        let panes = adapter.list_workspace_panes().await.unwrap();
        assert_eq!(panes.len(), 2);
        assert_eq!(panes[0].pane_id, "pane-1");
        assert_eq!(panes[1].agent_id.as_deref(), Some("agent-pi"));

        adapter
            .notify_approval_required(&HerdrApprovalNotification {
                approval_id: "apr-1".to_string(),
                title: "Approval needed".to_string(),
                summary: "Frontier call exceeds soft target".to_string(),
                client_id: Some("pi".to_string()),
                estimated_cost_usd: Some(0.45),
            })
            .await
            .unwrap();

        server.await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_herdr_graceful_degradation_when_outside_herdr() {
        let _guard = ENV_LOCK.lock().unwrap();
        let prev_env = std::env::var_os("HERDR_ENV");
        let prev_sock = std::env::var_os("HERDR_SOCKET_PATH");
        std::env::remove_var("HERDR_ENV");
        std::env::remove_var("HERDR_SOCKET_PATH");

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            assert!(discover_sibling_panes_if_available().await.is_empty());
            assert!(
                !notify_approval_if_available(&HerdrApprovalNotification {
                    approval_id: "apr-noop".to_string(),
                    title: "noop".to_string(),
                    summary: "noop".to_string(),
                    client_id: None,
                    estimated_cost_usd: None,
                })
                .await
            );
        });

        match prev_env {
            Some(v) => std::env::set_var("HERDR_ENV", v),
            None => std::env::remove_var("HERDR_ENV"),
        }
        match prev_sock {
            Some(v) => std::env::set_var("HERDR_SOCKET_PATH", v),
            None => std::env::remove_var("HERDR_SOCKET_PATH"),
        }
    }
}
