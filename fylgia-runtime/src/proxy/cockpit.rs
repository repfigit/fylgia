//! Embedded loopback Flight Recorder Cockpit (`/ui` + `/api/v1/*`).
//!
//! Serves a zero-dependency single-binary web UI strictly on loopback with:
//! - Strict CSP (`default-src 'self'`, `frame-ancestors 'none'`)
//! - Ephemeral random 256-bit UI session cookies (`HttpOnly; SameSite=Strict`)
//!   exchanged from the proxy token via `POST /api/v1/session`
//! - CSRF custom-header check (`X-Fylgia-Requested-With: cockpit`) on mutating cookie calls
//! - Live SSE stream (`GET /api/v1/events`), one-click approval resolution
//!   (`POST /api/v1/approvals/<id>`), and zero-downtime hot-reload (`POST /api/v1/reload`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rand::RngCore;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::agent_bus::AgentBus;
use crate::ai::AiRouter;
use crate::audit::{tail_audit_log, AuditLogger};
use crate::policy::SpendApprovalChoice;

pub const COCKPIT_HTML: &str = include_str!("cockpit.html");
pub const UI_SESSION_COOKIE_NAME: &str = "fylgia_ui_session";
const UI_SESSION_TTL: Duration = Duration::from_secs(12 * 3600);
const MAX_UI_SESSIONS: usize = 64;

#[derive(Debug, Clone, Default)]
pub struct UiSessionStore {
    inner: Arc<Mutex<HashMap<String, Instant>>>,
}

impl UiSessionStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn issue(&self) -> String {
        let mut bytes = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut bytes);
        let token: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        let now = Instant::now();
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.retain(|_, exp| *exp > now);
        if guard.len() >= MAX_UI_SESSIONS {
            if let Some(oldest) = guard
                .iter()
                .min_by_key(|(_, exp)| *exp)
                .map(|(k, _)| k.clone())
            {
                guard.remove(&oldest);
            }
        }
        guard.insert(token.clone(), now + UI_SESSION_TTL);
        token
    }

    pub fn validate(&self, session_id: &str) -> bool {
        let trimmed = session_id.trim();
        if trimmed.is_empty() {
            return false;
        }
        let now = Instant::now();
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.retain(|_, exp| *exp > now);
        guard.get(trimmed).is_some_and(|exp| *exp > now)
    }
}

/// Extract `fylgia_ui_session=<val>` from a raw `Cookie` HTTP header.
pub fn extract_session_cookie(cookie_header: &str) -> Option<String> {
    for part in cookie_header.split(';') {
        let trimmed = part.trim();
        if let Some((name, val)) = trimmed.split_once('=') {
            if name.trim() == UI_SESSION_COOKIE_NAME {
                let v = val.trim();
                if !v.is_empty() {
                    return Some(v.to_string());
                }
            }
        }
    }
    None
}

/// Build the unified Cockpit JSON snapshot served at `GET /api/v1/state` and `GET /api/v1/events`.
pub async fn build_cockpit_state(
    ai_router: &AiRouter,
    audit_logger: &AuditLogger,
    agent_bus: Option<&AgentBus>,
) -> Value {
    let spend = ai_router.spend_report();
    let pending_approvals = ai_router.spend_approvals().list_pending().await;
    let saar_bandit = ai_router.saar_bandit_snapshot();
    let audit_stats = audit_logger.stats();
    let recent_audit = audit_logger
        .path()
        .and_then(|p| tail_audit_log(p, 50).ok())
        .unwrap_or_default();

    let (agents, locks, blackboard) = match agent_bus {
        Some(bus) => (
            bus.list_agents(),
            bus.list_locks(),
            bus.blackboard_list(None),
        ),
        None => (Vec::new(), Vec::new(), Vec::new()),
    };

    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "spend": spend,
        "pending_approvals": pending_approvals,
        "saar_bandit": saar_bandit,
        "audit_stats": audit_stats,
        "recent_audit": recent_audit,
        "agents": agents,
        "locks": locks,
        "blackboard": blackboard,
    })
}

#[derive(Debug, Deserialize)]
pub struct ApprovalActionPayload {
    pub action: String,
    #[serde(default)]
    pub usd: Option<f64>,
}

impl ApprovalActionPayload {
    pub fn into_choice(self) -> Result<SpendApprovalChoice, String> {
        match self.action.trim().to_ascii_lowercase().as_str() {
            "approve_once" | "approve-once" | "once" => Ok(SpendApprovalChoice::ApproveOnce),
            "approve_bump" | "bump" => {
                let usd = self.usd.unwrap_or(5.0);
                if !usd.is_finite() || usd < 0.0 {
                    return Err("usd must be a non-negative finite number".to_string());
                }
                Ok(SpendApprovalChoice::ApproveBump { usd })
            }
            "run_cheap" | "cheap" => Ok(SpendApprovalChoice::RunCheap),
            "run_local" | "local" => Ok(SpendApprovalChoice::RunLocal),
            "deny" => Ok(SpendApprovalChoice::Deny),
            other => Err(format!("unknown approval action '{other}'")),
        }
    }
}
