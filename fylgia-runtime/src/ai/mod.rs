//! AI Router - Manages local and cloud LLM communication
//!
//! The router decides when to use the local model vs escalating to cloud,
//! handles prompt construction, and manages model inference.

use anyhow::{anyhow, Result};
use futures::Stream;
use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::process::Stdio;
use std::sync::Arc;
use tokio::process::Command;
use tokio::sync::RwLock;
use tracing::{debug, info, warn};

use crate::config::{LocalBackend, MycelConfig};
use crate::context::Context;

pub mod providers;
pub mod queue;
pub mod router;
pub mod saar;
pub mod spend;
use crate::intent::{ActionType, Intent};
use crate::mcp::{self, McpManager};
pub use queue::{InferencePriority, LocalGpuPermit, LocalGpuQueue, QueueStats};
use router::{looks_inadequate, AutoRouter, Route};
use spend::SpendTracker;

/// Strip markdown code blocks and extract JSON from a string
/// Handles cases like: ```json\n{...}\n``` or just ```\n{...}\n```
fn strip_markdown_code_blocks(text: &str) -> String {
    let mut cleaned = text.trim().to_string();

    // Remove opening ```json or ``` (with optional language tag)
    if cleaned.starts_with("```") {
        // Find the first newline after ```
        if let Some(newline_pos) = cleaned.find('\n') {
            cleaned = cleaned[newline_pos + 1..].to_string();
        } else {
            // No newline, just remove ```
            cleaned = cleaned[3..].to_string();
        }
    }

    // Remove closing ``` (may be on same line or separate line)
    if cleaned.ends_with("```") {
        let len = cleaned.len();
        cleaned = cleaned[..len - 3].to_string();
    }

    // Also check for ``` on its own line at the end
    if cleaned.ends_with("\n```") {
        let len = cleaned.len();
        cleaned = cleaned[..len - 4].to_string();
    }

    // Try to extract JSON object if there's extra text
    // Look for first { and last }
    if let Some(start) = cleaned.find('{') {
        if let Some(end) = cleaned.rfind('}') {
            if end > start {
                cleaned = cleaned[start..=end].to_string();
            }
        }
    }

    cleaned.trim().to_string()
}

/// Strip markdown formatting from plain text responses
/// Removes markdown code blocks, bold/italic markers, headers, etc.
fn strip_markdown_formatting(text: &str) -> String {
    let mut cleaned = text.trim().to_string();

    // Remove code blocks (```...```)
    cleaned = strip_markdown_code_blocks(&cleaned);

    // Remove markdown headers (# ## ### etc.) - remove # and following space
    let lines: Vec<&str> = cleaned.lines().collect();
    let cleaned_lines: Vec<String> = lines
        .iter()
        .map(|line| {
            let mut l = line.trim().to_string();
            // Remove header markers
            while l.starts_with('#') {
                l = l[1..].trim().to_string();
            }
            l
        })
        .collect();
    cleaned = cleaned_lines.join("\n");

    // Remove bold markers (**text** -> text)
    cleaned = cleaned.replace("**", "");

    // Remove italic markers (*text* -> text) but preserve asterisks in lists
    // Simple approach: replace standalone * with nothing, but be careful
    // For now, just remove double asterisks (bold) which we already did

    // Remove markdown links [text](url) -> text
    // Use a simple approach: find [text](url) patterns
    let mut result = String::new();
    let chars: Vec<char> = cleaned.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '[' {
            // Look for matching ]
            let link_start = i + 1;
            let mut link_end = None;
            for (j, &c) in chars.iter().enumerate().skip(i + 1) {
                if c == ']' {
                    link_end = Some(j);
                    break;
                }
            }
            if let Some(end) = link_end {
                // Check if next char is (
                if end + 1 < chars.len() && chars[end + 1] == '(' {
                    // Find matching )
                    let mut url_end = None;
                    for (k, &c) in chars.iter().enumerate().skip(end + 2) {
                        if c == ')' {
                            url_end = Some(k);
                            break;
                        }
                    }
                    if let Some(url_end_pos) = url_end {
                        // Extract link text
                        let link_text: String = chars[link_start..end].iter().collect();
                        result.push_str(&link_text);
                        i = url_end_pos + 1;
                        continue;
                    }
                }
            }
        }
        result.push(chars[i]);
        i += 1;
    }

    result.trim().to_string()
}

/// Which local LLM backend is currently active.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveLocalBackend {
    Ollama,
    LlamaCpp,
}

impl ActiveLocalBackend {
    fn as_str(self) -> &'static str {
        match self {
            ActiveLocalBackend::Ollama => "ollama",
            ActiveLocalBackend::LlamaCpp => "llama-cpp",
        }
    }
}

type LiveCloudOverride = Option<(String, Option<String>)>;

/// Main AI router that handles all LLM interactions
#[derive(Clone)]
pub struct AiRouter {
    config: MycelConfig,
    http_client: Client,
    active_local: Option<ActiveLocalBackend>,
    local_gpu_queue: LocalGpuQueue,
    spend_tracker: SpendTracker,
    spend_approvals: crate::policy::SpendApprovalStore,
    tool_approval_grants: crate::policy::ToolApprovalGrantStore,
    event_bus: Option<tokio::sync::broadcast::Sender<crate::events::SystemEvent>>,
    last_pacing: Arc<std::sync::Mutex<Option<spend::BudgetPacingState>>>,
    provider_registry: Arc<providers::ProviderRegistry>,
    active_cloud: Arc<RwLock<Option<(String, String)>>>,
    live_cloud_override: Arc<RwLock<LiveCloudOverride>>,
    live_dlp_override: Arc<std::sync::RwLock<Option<crate::policy::dlp::DlpConfig>>>,
    live_denied_models_override: Arc<std::sync::RwLock<Option<Vec<String>>>>,
    live_tool_firewall: Arc<std::sync::RwLock<Arc<crate::policy::ToolFirewall>>>,
    saar_router: saar::SaarRouter,
    peer_lease_registry: Arc<
        std::sync::RwLock<
            Option<Arc<std::sync::RwLock<crate::sync::inference_lease::InferenceLeaseRegistry>>>,
        >,
    >,
    upstream_gateway: Option<crate::proxy::gateway::UpstreamGatewayClient>,
}

use std::pin::Pin;

#[derive(Deserialize)]
struct OllamaStreamResponse {
    response: Option<String>,
    #[allow(dead_code)]
    done: bool,
    error: Option<String>,
}

impl AiRouter {
    /// Create a new AI router with both local and cloud capabilities
    pub async fn new(config: &MycelConfig) -> Result<Self> {
        let http_client = Client::builder()
            .timeout(std::time::Duration::from_secs(300)) // 5 min for slow CPU inference
            .connect_timeout(std::time::Duration::from_secs(30))
            .build()?;

        // Short-timeout probe client so unreachable endpoints on offline VMs
        // fail immediately instead of stalling startup.
        let probe_client = Client::builder()
            .timeout(std::time::Duration::from_secs(2))
            .connect_timeout(std::time::Duration::from_secs(2))
            .build()?;

        let active_local = if !config.ai.local_enabled {
            info!("Local LLM disabled via config (ai.local_enabled = false)");
            None
        } else {
            match config.local_backend {
                LocalBackend::Ollama => {
                    match Self::probe_ollama_status(
                        &probe_client,
                        &config.ollama_url,
                        &config.local_model,
                    )
                    .await
                    {
                        OllamaProbeStatus::Available => Some(ActiveLocalBackend::Ollama),
                        OllamaProbeStatus::NoModels => {
                            warn!(
                                "Ollama at {} has 0 models installed; reporting local LLM as unavailable so auto falls back cleanly",
                                config.ollama_url
                            );
                            None
                        }
                        OllamaProbeStatus::Unreachable => {
                            info!("Ollama not running, attempting to start...");
                            if Self::try_start_ollama().await
                                && Self::probe_ollama_status(
                                    &probe_client,
                                    &config.ollama_url,
                                    &config.local_model,
                                )
                                .await
                                    == OllamaProbeStatus::Available
                            {
                                Some(ActiveLocalBackend::Ollama)
                            } else {
                                None
                            }
                        }
                    }
                }
                LocalBackend::LlamaCpp => {
                    if Self::probe_llama_cpp(&probe_client, &config.llama_cpp_url).await {
                        Some(ActiveLocalBackend::LlamaCpp)
                    } else {
                        None
                    }
                }
                LocalBackend::Auto => {
                    if Self::probe_llama_cpp(&probe_client, &config.llama_cpp_url).await {
                        Some(ActiveLocalBackend::LlamaCpp)
                    } else {
                        match Self::probe_ollama_status(
                            &probe_client,
                            &config.ollama_url,
                            &config.local_model,
                        )
                        .await
                        {
                            OllamaProbeStatus::Available => Some(ActiveLocalBackend::Ollama),
                            OllamaProbeStatus::NoModels => {
                                warn!(
                                    "Ollama at {} has 0 models installed; reporting local LLM as unavailable so auto falls back cleanly",
                                    config.ollama_url
                                );
                                None
                            }
                            OllamaProbeStatus::Unreachable => {
                                info!("Ollama not running, attempting to start...");
                                if Self::try_start_ollama().await
                                    && Self::probe_ollama_status(
                                        &probe_client,
                                        &config.ollama_url,
                                        &config.local_model,
                                    )
                                    .await
                                        == OllamaProbeStatus::Available
                                {
                                    Some(ActiveLocalBackend::Ollama)
                                } else {
                                    None
                                }
                            }
                        }
                    }
                }
            }
        };

        if let Some(backend) = active_local {
            info!(
                "🧠 Local LLM online ({}) - this is the kernel's brain",
                backend.as_str()
            );
        } else {
            warn!("⚠️  Local LLM not available! Running in degraded cloud-only mode. Start llama.cpp or Ollama for full capability.");
        }

        let spend_tracker = SpendTracker::load(Self::spend_path(config)).await;
        Self::configure_spend_tracker(&spend_tracker, config);
        let provider_registry = Arc::new(providers::ProviderRegistry::from_config(config));
        let active_cloud = Arc::new(RwLock::new(provider_registry.auto_select()));
        let live_cloud_override = Arc::new(RwLock::new(None));

        let upstream_gateway = if config.gateway.enabled {
            Some(crate::proxy::gateway::UpstreamGatewayClient::new(
                config.gateway.clone(),
            )?)
        } else {
            None
        };

        let router = Self {
            config: config.clone(),
            http_client,
            active_local,
            local_gpu_queue: LocalGpuQueue::new(config.router.local_max_concurrent),
            spend_tracker,
            spend_approvals: crate::policy::SpendApprovalStore::new(),
            tool_approval_grants: crate::policy::ToolApprovalGrantStore::new(),
            event_bus: None,
            last_pacing: Arc::new(std::sync::Mutex::new(None)),
            provider_registry,
            active_cloud,
            live_cloud_override,
            live_dlp_override: Arc::new(std::sync::RwLock::new(None)),
            live_denied_models_override: Arc::new(std::sync::RwLock::new(None)),
            live_tool_firewall: Arc::new(std::sync::RwLock::new(Arc::new(
                crate::policy::ToolFirewall::new(
                    config.proxy.tool_firewall.clone(),
                    config.policy.denied_commands.clone(),
                ),
            ))),
            saar_router: saar::SaarRouter::load(Self::saar_bandit_path(config)),
            peer_lease_registry: Arc::new(std::sync::RwLock::new(None)),
            upstream_gateway,
        };

        // Preload the model in the background so the first user request
        // doesn't pay the cold-start model-load cost (tens of seconds on CPU).
        router.spawn_warmup();

        Ok(router)
    }

    /// Path to the persistent spend record, alongside other runtime state.
    fn spend_path(config: &MycelConfig) -> std::path::PathBuf {
        std::path::PathBuf::from(&config.context_path).join("cloud_spend.json")
    }

    /// Path to the persistent local-only SAAR bandit tracker (`0600`).
    fn saar_bandit_path(config: &MycelConfig) -> std::path::PathBuf {
        std::path::PathBuf::from(&config.context_path).join("saar_bandit.json")
    }

    /// Spawn a background task that preloads the local model into memory and
    /// pins it with keep_alive so subsequent requests are fast.
    fn spawn_warmup(&self) {
        if self.active_local != Some(ActiveLocalBackend::Ollama) {
            return;
        }
        let client = self.http_client.clone();
        let url = format!(
            "{}/api/generate",
            self.config.ollama_url.trim_end_matches('/')
        );
        let model = self.config.local_model.clone();
        tokio::spawn(async move {
            debug!("Warming up local model '{}'...", model);
            let start = std::time::Instant::now();
            let body = serde_json::json!({
                "model": model,
                "prompt": "hi",
                "stream": false,
                "think": false,
                // Pin the model in memory for 30 minutes after load.
                "keep_alive": "30m",
                "options": {"num_predict": 1}
            });
            match client.post(&url).json(&body).send().await {
                Ok(_) => info!("Local model '{}' warmed up in {:?}", model, start.elapsed()),
                Err(e) => debug!("Model warmup failed (non-fatal): {}", e),
            }
        });
    }

    /// Create a cloud-only router
    pub async fn cloud_only(config: &MycelConfig) -> Result<Self> {
        Self::cloud_only_with_env(config, |k| std::env::var(k).ok()).await
    }

    /// Create a cloud-only router with an injectable environment lookup (hermetic in tests).
    pub async fn cloud_only_with_env(
        config: &MycelConfig,
        env: impl Fn(&str) -> Option<String>,
    ) -> Result<Self> {
        let http_client = Client::builder()
            .timeout(std::time::Duration::from_secs(300)) // 5 min for slow CPU inference
            .connect_timeout(std::time::Duration::from_secs(30))
            .build()?;

        let provider_registry = Arc::new(providers::ProviderRegistry::from_config_with_env(
            config, env,
        ));
        let active_cloud = Arc::new(RwLock::new(provider_registry.auto_select()));
        let live_cloud_override = Arc::new(RwLock::new(None));

        let spend_tracker = SpendTracker::load(Self::spend_path(config)).await;
        Self::configure_spend_tracker(&spend_tracker, config);

        let upstream_gateway = if config.gateway.enabled {
            Some(crate::proxy::gateway::UpstreamGatewayClient::new(
                config.gateway.clone(),
            )?)
        } else {
            None
        };

        Ok(Self {
            config: config.clone(),
            http_client,
            active_local: None,
            local_gpu_queue: LocalGpuQueue::new(config.router.local_max_concurrent),
            spend_tracker,
            spend_approvals: crate::policy::SpendApprovalStore::new(),
            tool_approval_grants: crate::policy::ToolApprovalGrantStore::new(),
            event_bus: None,
            last_pacing: Arc::new(std::sync::Mutex::new(None)),
            provider_registry,
            active_cloud,
            live_cloud_override,
            live_dlp_override: Arc::new(std::sync::RwLock::new(None)),
            live_denied_models_override: Arc::new(std::sync::RwLock::new(None)),
            live_tool_firewall: Arc::new(std::sync::RwLock::new(Arc::new(
                crate::policy::ToolFirewall::new(
                    config.proxy.tool_firewall.clone(),
                    config.policy.denied_commands.clone(),
                ),
            ))),
            saar_router: saar::SaarRouter::load(Self::saar_bandit_path(config)),
            peer_lease_registry: Arc::new(std::sync::RwLock::new(None)),
            upstream_gateway,
        })
    }

    /// Access the local GPU priority queue.
    #[allow(dead_code)]
    pub fn local_gpu_queue(&self) -> &LocalGpuQueue {
        &self.local_gpu_queue
    }

    /// Access the Session-Aware Adaptive Auto-Router (`SaarRouter`).
    #[allow(dead_code)]
    pub fn saar_router(&self) -> &saar::SaarRouter {
        &self.saar_router
    }

    /// Access the underlying `SpendTracker` (e.g. for Phase 6 fleet G-Counter gossip).
    pub fn spend_tracker(&self) -> SpendTracker {
        self.spend_tracker.clone()
    }

    /// Attach the live mesh `InferenceLeaseRegistry` for dynamic `PeerLocal` GPU routing.
    pub fn set_inference_lease_registry(
        &self,
        registry: Arc<std::sync::RwLock<crate::sync::inference_lease::InferenceLeaseRegistry>>,
    ) {
        if let Ok(mut slot) = self.peer_lease_registry.write() {
            *slot = Some(registry);
        }
    }

    /// Resolve the active `PeerLocal` `(base_url, model)` from static config or live verified
    /// mesh inference leases (preferring static config if explicitly set, else lowest-load lease).
    pub fn resolve_peer_local_target(
        &self,
        requested_model: Option<&str>,
    ) -> Option<(String, String)> {
        if let Some(url) = self.config.router.effective_peer_local_url() {
            return Some((
                url.to_string(),
                self.config.router.effective_peer_local_model().to_string(),
            ));
        }
        let reg_arc = self.peer_lease_registry.read().ok()?.clone()?;
        let mut reg = reg_arc.write().ok()?;
        let now = chrono::Utc::now().timestamp();
        let wanted = requested_model.map(str::trim).filter(|m| {
            !m.is_empty()
                && !m.eq_ignore_ascii_case("auto")
                && !m.starts_with("fylgia/")
                && !m.starts_with("mycel/")
        });
        if let Some(m) = wanted {
            if let Some(ep) = reg.find_for_model(m, now) {
                return Some((ep.endpoint_url, m.to_string()));
            }
        }
        let ep = reg.active_endpoints(now).into_iter().next()?;
        let model = ep
            .models
            .first()
            .cloned()
            .unwrap_or_else(|| self.config.router.effective_peer_local_model().to_string());
        Some((ep.endpoint_url, model))
    }

    /// Snapshot current local GPU queue stats.
    pub fn local_queue_stats(&self) -> QueueStats {
        self.local_gpu_queue.stats()
    }

    /// Attach a system event bus for emitting spend/pacing events.
    pub fn with_event_bus(
        mut self,
        bus: tokio::sync::broadcast::Sender<crate::events::SystemEvent>,
    ) -> Self {
        self.event_bus = Some(bus);
        self
    }

    /// Configured local model name.
    pub fn local_model(&self) -> &str {
        &self.config.local_model
    }

    /// Configured denied commands from `[policy]` (local + signed org policy bundle).
    pub fn denied_commands(&self) -> Vec<String> {
        self.config.policy.denied_commands.clone()
    }

    /// Current structured spend report.
    pub fn spend_report(&self) -> spend::SpendReportData {
        let limits = self.spend_limits("default", false, None);
        self.spend_tracker.report(&limits)
    }

    /// Access the pending spend approval store.
    pub fn spend_approvals(&self) -> &crate::policy::SpendApprovalStore {
        &self.spend_approvals
    }

    /// Access the single-use `ToolFirewallAction::Confirm` approval grant store.
    pub fn tool_approval_grants(&self) -> &crate::policy::ToolApprovalGrantStore {
        &self.tool_approval_grants
    }

    /// Snapshot tracked SAAR bandit arms for observability / Cockpit API.
    pub fn saar_bandit_snapshot(&self) -> std::collections::BTreeMap<String, saar::BanditArmStats> {
        self.saar_router.bandit_snapshot()
    }

    /// Resolve a pending spend or tool-firewall approval and apply any bump, single-use
    /// tool grant, or temporary tier override (`RunCheap` / `RunLocal`).
    pub async fn approve_spend(
        &self,
        id: &str,
        choice: crate::policy::SpendApprovalChoice,
    ) -> std::result::Result<
        (
            crate::policy::PendingSpendApproval,
            crate::policy::SpendApprovalChoice,
        ),
        crate::policy::ConfirmationLookupError,
    > {
        let (pending, applied) = self.spend_approvals.resolve(id, choice).await?;
        match &applied {
            crate::policy::SpendApprovalChoice::ApproveBump { usd } => {
                self.spend_tracker.grant_bump(
                    &pending.scope,
                    *usd,
                    std::time::Duration::from_secs(3600),
                );
            }
            crate::policy::SpendApprovalChoice::ApproveOnce => {
                if let Some(ref fp) = pending.tool_fingerprint {
                    self.tool_approval_grants.grant_once(
                        &pending.scope,
                        fp,
                        std::time::Duration::from_secs(600),
                    );
                }
            }
            crate::policy::SpendApprovalChoice::RunCheap => {
                self.spend_tracker.grant_tier_override(
                    &pending.scope,
                    spend::ModelTier::Cheap,
                    std::time::Duration::from_secs(900),
                );
            }
            crate::policy::SpendApprovalChoice::RunLocal => {
                self.spend_tracker.grant_tier_override(
                    &pending.scope,
                    spend::ModelTier::Local,
                    std::time::Duration::from_secs(900),
                );
            }
            crate::policy::SpendApprovalChoice::Deny => {}
        }
        Ok((pending, applied))
    }

    fn configure_spend_tracker(tracker: &SpendTracker, config: &MycelConfig) {
        if config.policy.monthly_budget_usd > 0.0 {
            tracker.set_monthly_budget_usd(config.policy.monthly_budget_usd);
        }
        for client in &config.proxy.clients {
            if let Some(daily) = client.hard_ceiling_daily_usd {
                if daily.is_finite() && daily > 0.0 {
                    tracker.set_client_ceiling(&client.name, daily, 0.0);
                }
            }
        }
    }

    /// Shared hot-reloadable `ToolFirewall` slot shared between `AiRouter` and `ProxyServer`.
    pub fn live_tool_firewall_slot(
        &self,
    ) -> Arc<std::sync::RwLock<Arc<crate::policy::ToolFirewall>>> {
        Arc::clone(&self.live_tool_firewall)
    }

    /// Atomically hot-reload live governance policy (ToolFirewall, DLP, denied_models,
    /// `[pricing.models]`, and monthly/per-client spend ceilings) without dropping active connections.
    pub fn reload_live_policy(&self, cfg: &MycelConfig) {
        if let Ok(mut guard) = self.live_dlp_override.write() {
            *guard = Some(cfg.effective_dlp_config());
        }
        if let Ok(mut guard) = self.live_denied_models_override.write() {
            *guard = Some(cfg.policy.denied_models.clone());
        }
        if let Ok(mut guard) = self.live_tool_firewall.write() {
            *guard = Arc::new(crate::policy::ToolFirewall::new(
                cfg.proxy.tool_firewall.clone(),
                cfg.policy.denied_commands.clone(),
            ));
        }
        spend::set_pricing_overrides(&cfg.pricing);
        Self::configure_spend_tracker(&self.spend_tracker, cfg);
    }

    /// Returns `true` if `model` (either `provider/model` or bare `model`) is denied by
    /// `[policy] denied_models`.
    fn is_model_denied(&self, model: &str) -> bool {
        let trimmed = model.trim();
        let denied_list: Vec<String> = self
            .live_denied_models_override
            .read()
            .ok()
            .and_then(|g| g.clone())
            .unwrap_or_else(|| self.config.policy.denied_models.clone());
        if trimmed.is_empty() || denied_list.is_empty() {
            return false;
        }
        let bare = trimmed
            .split_once('/')
            .map(|(_, rest)| rest.trim())
            .unwrap_or(trimmed);
        denied_list.iter().any(|denied| {
            let d = denied.trim();
            if d.is_empty() {
                return false;
            }
            let d_bare = d.split_once('/').map(|(_, rest)| rest.trim()).unwrap_or(d);
            trimmed.eq_ignore_ascii_case(d)
                || bare.eq_ignore_ascii_case(d)
                || trimmed.eq_ignore_ascii_case(d_bare)
                || bare.eq_ignore_ascii_case(d_bare)
        })
    }

    fn spend_limits(
        &self,
        scope: &str,
        unattended: bool,
        client_hard_ceiling: Option<f64>,
    ) -> spend::SpendLimits {
        let global_cap = self.config.router.cloud_budget_daily_usd;
        let hard_ceiling_daily_usd = if global_cap.is_finite() && global_cap > 0.0 {
            global_cap
        } else {
            0.0
        };
        let client_hard_ceiling_daily_usd =
            client_hard_ceiling.filter(|c| c.is_finite() && *c > 0.0);
        let policy_single = self.config.policy.max_single_call_usd;
        let router_single = self.config.router.single_call_confirm_usd;
        let single_call_confirm_usd = match (
            policy_single.is_finite() && policy_single > 0.0,
            router_single.is_finite() && router_single > 0.0,
        ) {
            (true, true) => policy_single.min(router_single),
            (true, false) => policy_single,
            (false, true) => router_single,
            (false, false) => 0.0,
        };
        spend::SpendLimits {
            soft_target_daily_usd: self.config.router.soft_target_daily_usd,
            conserve_threshold_pct: self.config.router.conserve_threshold_pct,
            single_call_confirm_usd,
            hard_ceiling_daily_usd,
            client_hard_ceiling_daily_usd,
            runaway_velocity_usd_5m: self.config.router.runaway_velocity_usd_5m,
            runaway_max_repeat_failures: self.config.router.runaway_max_repeat_failures,
            unattended,
            client_scope: scope.to_string(),
        }
    }

    fn maybe_emit_pacing_change(&self, limits: &spend::SpendLimits) {
        emit_pacing_if_changed(
            &self.spend_tracker,
            &self.event_bus,
            &self.last_pacing,
            limits,
        );
    }

    /// Resolve the effective DLP policy configuration for this router (honoring live hot-reloads).
    pub fn effective_dlp_config(&self) -> crate::policy::dlp::DlpConfig {
        if let Ok(guard) = self.live_dlp_override.read() {
            if let Some(ref ov) = *guard {
                return ov.clone();
            }
        }
        self.config.effective_dlp_config()
    }

    fn apply_text_dlp(
        &self,
        text: &str,
    ) -> (
        String,
        crate::policy::dlp::DlpRedactionMap,
        usize,
        crate::policy::dlp::DlpAction,
    ) {
        let cfg = self.effective_dlp_config();
        if !cfg.enabled {
            return (
                text.to_string(),
                crate::policy::dlp::DlpRedactionMap::new(),
                0,
                cfg.action,
            );
        }
        let scan = crate::policy::dlp::DlpScanner::new(cfg.clone()).scan_str(text);
        let hit_count = scan.hits.len();
        (scan.redacted_text, scan.map, hit_count, cfg.action)
    }

    async fn probe_ollama_status(
        client: &Client,
        base_url: &str,
        local_model: &str,
    ) -> OllamaProbeStatus {
        let url = format!("{}/api/tags", base_url.trim_end_matches('/'));
        let resp = match client.get(&url).send().await {
            Ok(r) => r,
            Err(_) => return OllamaProbeStatus::Unreachable,
        };
        if !resp.status().is_success() {
            return OllamaProbeStatus::Unreachable;
        }
        let body = match resp.text().await {
            Ok(b) => b,
            Err(_) => return OllamaProbeStatus::Unreachable,
        };
        let parsed: OllamaTagsResponse = match serde_json::from_str(&body) {
            Ok(p) => p,
            Err(e) => {
                debug!("Failed to parse Ollama /api/tags JSON: {}", e);
                return OllamaProbeStatus::Unreachable;
            }
        };
        let installed: Vec<&str> = parsed
            .models
            .iter()
            .map(|m| m.name.trim())
            .filter(|n| !n.is_empty())
            .collect();
        if installed.is_empty() {
            return OllamaProbeStatus::NoModels;
        }
        let configured = local_model.trim();
        if !configured.is_empty()
            && !installed
                .iter()
                .any(|m| ollama_model_matches(m, configured))
        {
            warn!(
                "Configured local_model '{}' not found in Ollama installed models {:?}; local backend remains available via non-empty tags",
                configured, installed
            );
        }
        OllamaProbeStatus::Available
    }

    async fn probe_llama_cpp(client: &Client, base_url: &str) -> bool {
        let base = base_url.trim_end_matches('/');
        let models_url = format!("{}/models", base);
        if let Ok(resp) = client.get(&models_url).send().await {
            if resp.status().is_success() {
                return true;
            }
        }
        let origin = base
            .strip_suffix("/v1")
            .unwrap_or(base)
            .trim_end_matches('/');
        let health_url = format!("{}/health", origin);
        match client.get(&health_url).send().await {
            Ok(resp) => resp.status().is_success(),
            Err(_) => false,
        }
    }

    /// Try to start Ollama if it's not running
    async fn try_start_ollama() -> bool {
        // Check if ollama binary exists
        let ollama_exists = Command::new("which")
            .arg("ollama")
            .output()
            .await
            .map(|o| o.status.success())
            .unwrap_or(false);

        if !ollama_exists {
            debug!("Ollama binary not found in PATH");
            return false;
        }

        info!("🚀 Starting Ollama service...");

        // Start ollama serve in background
        let child = Command::new("ollama")
            .arg("serve")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();

        match child {
            Ok(_) => {
                // Wait for Ollama to become available (up to 10 seconds)
                let client = Client::new();
                for i in 0..20 {
                    tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
                    if client
                        .get("http://localhost:11434/api/tags")
                        .send()
                        .await
                        .is_ok()
                    {
                        info!("✅ Ollama started successfully (took {}ms)", (i + 1) * 500);
                        return true;
                    }
                }
                warn!("Ollama process started but API not responding after 10s");
                false
            }
            Err(e) => {
                warn!("Failed to start Ollama: {}", e);
                false
            }
        }
    }

    /// Smart routing for streaming
    pub async fn smart_generate_stream(
        &self,
        prompt: &str,
        force_cloud: bool,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<String>> + Send>>> {
        use crate::policy::dlp::DlpAction;

        let est_tokens = router::estimate_tokens(prompt);
        let local_fits = est_tokens <= self.config.router.local_ctx_safe_tokens;
        let peer_available = self.has_peer_local();

        let (redacted_prompt, _map, hits, action) = self.apply_text_dlp(prompt);
        if hits > 0 {
            match action {
                DlpAction::Block => {
                    return Err(anyhow!(
                        "Privacy policy refused: outbound DLP blocked request ({hits} secret(s) detected)"
                    ));
                }
                DlpAction::LocalOnly => {
                    if self.is_local_available() && local_fits {
                        return self.local_generate_stream(prompt).await;
                    }
                    if self.config.router.allow_peer_local_for_sensitive && peer_available {
                        return self.peer_local_generate_stream(prompt).await;
                    }
                    if self.is_local_available() {
                        return self.local_generate_stream(prompt).await;
                    }
                    return Err(anyhow!(
                        "Privacy policy refused: sensitive prompt cannot be sent to cloud and local LLM is unavailable"
                    ));
                }
                DlpAction::Redact => {}
            }
        }

        if !force_cloud {
            if self.is_local_available() && local_fits {
                match self.local_generate_stream(prompt).await {
                    Ok(stream) => return Ok(stream),
                    Err(e) => {
                        warn!("Local LLM streaming failed, checking fallback: {}", e);
                    }
                }
            }
            if peer_available {
                match self.peer_local_generate_stream(prompt).await {
                    Ok(stream) => return Ok(stream),
                    Err(e) => {
                        warn!("PeerLocal streaming failed, escalating to cloud: {}", e);
                    }
                }
            }
        }

        let cloud_input = if hits > 0 && action == DlpAction::Redact {
            &redacted_prompt
        } else {
            prompt
        };
        let stream = self.cloud_generate_stream(cloud_input).await?;
        Ok(Box::pin(stream))
    }

    /// Process user input with MCP tools available and streaming final response
    pub async fn process_with_tools_stream(
        &self,
        input: &str,
        context: &Context,
        mcp_manager: &McpManager,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<String>> + Send>>> {
        // Get available tools
        let tools_prompt = mcp_manager.get_tools_prompt().await;

        // If no tools available, just stream directly
        if tools_prompt.is_empty() {
            return self
                .smart_generate_stream(&self.build_basic_prompt(input, context), false)
                .await;
        }

        // Build the enhanced prompt with tools, including recent history
        let history = Self::format_history(context);

        let prompt = format!(
            r#"You are Mycel OS - an AI-native operating system assistant.

{tools_prompt}

WHEN TO USE TOOLS:
- Use tools proactively to get real data instead of guessing
- Use 'shell_command' for system commands, 'xbps_*' for packages
- Use 'system_info' for hardware/OS info

HOW TO RESPOND:
- Be helpful and specific with commands, paths, details
- After tool results, summarize what you found
- For simple questions, answer directly without tools

cwd: {cwd}{history}
user: {input}

Reply (use <tool_call>{{...}}</tool_call> for tools):"#,
            tools_prompt = tools_prompt,
            cwd = context.working_directory,
            history = history,
            input = input
        );

        // Get initial response from LLM (non-streaming for tool handling)
        let response = self.smart_generate(&prompt, false).await?;

        // Parse for tool calls
        let parsed = mcp::parse_tool_calls(&response);

        if !parsed.has_tool_calls() {
            // No tool calls - stream the response directly
            let cleaned = strip_markdown_formatting(&response);
            return Ok(Box::pin(futures::stream::once(futures::future::ready(Ok(
                cleaned,
            )))));
        }

        // Built-in shell execution: emit the #!exec marker as a single-chunk
        // stream. The IPC layer detects the marker in the accumulated response
        // and routes it through the policy-gated executor.
        if let Some(call) = parsed.tool_calls.iter().find(|c| c.name == "shell_execute") {
            if let Some(cmd) = call.arguments.get("command").and_then(|v| v.as_str()) {
                let marker = format!("#!exec\n{}", cmd);
                return Ok(Box::pin(futures::stream::once(futures::future::ready(Ok(
                    marker,
                )))));
            }
        }

        // Process tool calls
        let mut tool_results = Vec::new();
        for call in &parsed.tool_calls {
            if mcp_manager.requires_confirmation(&call.name).await {
                tool_results.push(format!("Tool '{}' requires confirmation.", call.name));
            } else {
                match mcp_manager.process_tool_call(call).await {
                    Ok(result) => tool_results.push(result),
                    Err(e) => tool_results.push(format!("Tool error: {}", e)),
                }
            }
        }

        // Build continuation prompt with tool results
        let continuation_prompt = format!(
            r#"User asked: {}

Tool results:
{}

Provide a helpful response based on these results. Include relevant details, commands, or next steps."#,
            input,
            tool_results.join("\n\n")
        );

        // Stream the final response
        self.smart_generate_stream(&continuation_prompt, false)
            .await
    }

    /// Generate using the active local LLM backend with streaming, holding a
    /// local GPU priority permit for the lifetime of the stream.
    async fn local_generate_stream(
        &self,
        prompt: &str,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<String>> + Send>>> {
        self.local_generate_stream_with_priority(prompt, InferencePriority::Normal)
            .await
    }

    async fn local_generate_stream_with_priority(
        &self,
        prompt: &str,
        priority: InferencePriority,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<String>> + Send>>> {
        let permit = self.local_gpu_queue.acquire(priority).await;
        let inner = match self.active_local {
            Some(ActiveLocalBackend::LlamaCpp) => self.llama_cpp_generate_stream(prompt).await?,
            Some(ActiveLocalBackend::Ollama) => self.ollama_generate_stream(prompt).await?,
            None => return Err(anyhow!("Local LLM is not available")),
        };
        Ok(Box::pin(PermittedTextStream {
            inner,
            _permit: permit,
        }))
    }

    async fn peer_local_generate_stream(
        &self,
        prompt: &str,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<String>> + Send>>> {
        let (base_url, model) = self
            .resolve_peer_local_target(None)
            .ok_or_else(|| anyhow!("PeerLocal URL is not configured"))?;
        debug!(
            "🌐 Streaming with PeerLocal ({}) model '{}'",
            base_url, model
        );
        self.openai_compat_generate_stream(&base_url, &model, prompt)
            .await
    }

    async fn ollama_generate_stream(
        &self,
        prompt: &str,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<String>> + Send>>> {
        debug!("🧠 Streaming with local Ollama (kernel brain)");

        let request = OllamaRequest {
            model: self.config.local_model.clone(),
            prompt: prompt.to_string(),
            stream: true,
            think: false,
            options: OllamaOptions { num_predict: 2048 },
        };

        let url = format!(
            "{}/api/generate",
            self.config.ollama_url.trim_end_matches('/')
        );
        let response = self.http_client.post(&url).json(&request).send().await?;

        if !response.status().is_success() {
            let error_text = response.text().await?;
            return Err(anyhow!("Ollama API error: {}", error_text));
        }

        let stream = response.bytes_stream().map(|result| {
            match result {
                Ok(bytes) => {
                    // Ollama sends multiple JSON objects, one per line
                    let text = String::from_utf8_lossy(&bytes);
                    let mut combined = String::new();
                    for line in text.lines() {
                        if let Ok(chunk) = serde_json::from_str::<OllamaStreamResponse>(line) {
                            if let Some(err) = chunk.error {
                                return Err(anyhow!("Ollama error: {}", err));
                            }
                            if let Some(resp) = chunk.response {
                                combined.push_str(&resp);
                            }
                        }
                    }
                    Ok(combined)
                }
                Err(e) => Err(anyhow!("Stream error: {}", e)),
            }
        });

        Ok(Box::pin(stream))
    }

    async fn llama_cpp_generate_stream(
        &self,
        prompt: &str,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<String>> + Send>>> {
        debug!("🧠 Streaming with local llama.cpp (kernel brain)");
        self.openai_compat_generate_stream(
            &self.config.llama_cpp_url,
            &self.config.local_model,
            prompt,
        )
        .await
    }

    async fn openai_compat_generate_stream(
        &self,
        base_url: &str,
        model: &str,
        prompt: &str,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<String>> + Send>>> {
        let body = serde_json::json!({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.config.local_max_tokens,
            "stream": true,
        });

        let url = openai_compat_chat_completions_url(base_url);
        let response = self.http_client.post(&url).json(&body).send().await?;
        let status = response.status();
        if !status.is_success() {
            let error_text = response.text().await.unwrap_or_default();
            return Err(anyhow!(
                "OpenAI-compat API error ({}): {}",
                status,
                error_text
            ));
        }

        struct SseState<S> {
            inner: S,
            buf: Vec<u8>,
            pending: std::collections::VecDeque<String>,
            done: bool,
        }

        let state = SseState {
            inner: response.bytes_stream(),
            buf: Vec::new(),
            pending: std::collections::VecDeque::new(),
            done: false,
        };

        let stream = futures::stream::unfold(state, |mut st| async move {
            loop {
                if let Some(chunk) = st.pending.pop_front() {
                    return Some((Ok(chunk), st));
                }
                if st.done {
                    return None;
                }

                while let Some(pos) = st.buf.iter().position(|&b| b == b'\n') {
                    let line_bytes: Vec<u8> = st.buf.drain(..=pos).collect();
                    let line = String::from_utf8_lossy(&line_bytes);
                    let line = line.trim_end_matches(['\r', '\n']);
                    if let Some(data) = line.strip_prefix("data:") {
                        let data = data.trim_start();
                        if data == "[DONE]" {
                            st.done = true;
                            break;
                        }
                        if let Some(delta) = extract_llama_cpp_sse_delta(data) {
                            st.pending.push_back(delta);
                        }
                    }
                }

                if let Some(chunk) = st.pending.pop_front() {
                    return Some((Ok(chunk), st));
                }
                if st.done {
                    return None;
                }

                match st.inner.next().await {
                    Some(Ok(bytes)) => st.buf.extend_from_slice(&bytes),
                    Some(Err(e)) => {
                        st.done = true;
                        return Some((Err(anyhow!("OpenAI-compat stream error: {}", e)), st));
                    }
                    None => {
                        st.done = true;
                        if !st.buf.is_empty() {
                            let line = String::from_utf8_lossy(&st.buf).to_string();
                            st.buf.clear();
                            if let Some(data) =
                                line.trim_end_matches(['\r', '\n']).strip_prefix("data:")
                            {
                                let data = data.trim_start();
                                if data != "[DONE]" {
                                    if let Some(delta) = extract_llama_cpp_sse_delta(data) {
                                        return Some((Ok(delta), st));
                                    }
                                }
                            }
                        }
                        return None;
                    }
                }
            }
        });

        Ok(Box::pin(stream))
    }

    /// Generate using cloud API with streaming and atomic spend accounting
    async fn cloud_generate_stream(
        &self,
        prompt: &str,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<String>> + Send>>> {
        use crate::policy::dlp::DlpAction;

        let (redacted_prompt, _map, hits, action) = self.apply_text_dlp(prompt);
        let outbound_prompt = if hits > 0 {
            match action {
                DlpAction::Block | DlpAction::LocalOnly => {
                    return Err(anyhow!(
                        "Privacy policy refused: sensitive prompt cannot be sent to cloud"
                    ));
                }
                DlpAction::Redact => redacted_prompt.as_str(),
            }
        } else {
            prompt
        };

        let (provider_id, model) = self
            .active_cloud_selection()
            .await
            .ok_or_else(|| anyhow!("No cloud provider configured"))?;

        let est_prompt = router::estimate_tokens(outbound_prompt) as u64;
        let max_comp = self.config.local_max_tokens.max(1024) as u64;
        let limits = self.spend_limits("default", false, None);
        let reservation = self
            .spend_tracker
            .reserve_spend(
                &model,
                spend::ModelTier::Frontier,
                est_prompt,
                max_comp,
                &limits,
            )
            .map_err(|reason| anyhow!("Cloud spend blocked: {:?}", reason))?;

        debug!("☁️  Streaming with cloud LLM: {}/{}", provider_id, model);
        let chunk_stream = match self
            .provider_registry
            .generate_stream_with_usage(&self.http_client, &provider_id, &model, outbound_prompt)
            .await
        {
            Ok(s) => s,
            Err(e) => {
                self.spend_tracker.record_upstream_failure();
                reservation.cancel();
                return Err(e);
            }
        };

        Ok(Box::pin(AccountedStream::new(
            chunk_stream,
            reservation,
            self.spend_tracker.clone(),
            self.event_bus.clone(),
            limits,
            self.last_pacing.clone(),
        )))
    }

    /// Render recent conversation history for injection into prompts.
    /// Caps at the last 10 turns to bound prompt size on small local models.
    fn format_history(context: &Context) -> String {
        if context.conversation_history.is_empty() {
            return String::new();
        }
        let turns: Vec<String> = context
            .conversation_history
            .iter()
            .rev()
            .take(10)
            .rev()
            .map(|t| format!("User: {}\nAssistant: {}", t.user, t.assistant))
            .collect();
        format!("\n\nConversation so far:\n{}", turns.join("\n"))
    }

    pub fn build_basic_prompt(&self, input: &str, context: &Context) -> String {
        let history = Self::format_history(context);

        format!(
            r#"You are Mycel OS, an AI assistant. Answer the user's question or help with their task.

Current directory: {}{}
User: {}

Respond directly and helpfully:"#,
            context.working_directory, history, input
        )
    }

    /// Main interface - processes user input (legacy non-streaming)
    pub async fn process(&self, input: &str, context: &Context) -> Result<String> {
        // 1. Parse the user's intent using the AI
        // This ensures the AI understands the request rather than relying on brittle string matching
        let intent = self.parse_intent(input, context).await?;

        info!(
            action = %intent.action,
            action_type = ?intent.action_type,
            confidence = %intent.confidence,
            "Parsed user intent"
        );

        // 2. Act based on the intent type
        match intent.action_type {
            ActionType::SimpleResponse => {
                // Just talk back to the user
                self.generate_response(input, context).await
            }

            ActionType::SystemAction | ActionType::GenerateCode => {
                // Generate code to fulfill the request
                let code = self.generate_code(&intent, context).await?;
                // Format for the runtime to execute
                Ok(format!("#!exec\n{}", code))
            }

            ActionType::GenerateUi => {
                // For now, UI generation falls back to code/text,
                // but in the future this would return a UI spec
                self.generate_response(input, context).await
            }

            ActionType::CloudEscalate => {
                // Explicitly route to cloud for complex tasks
                self.cloud_request(input, context).await
            }
        }
    }

    /// Process user input with MCP tools available
    /// This method injects available tools into the prompt and handles tool calls
    pub async fn process_with_tools(
        &self,
        input: &str,
        context: &Context,
        mcp_manager: &McpManager,
    ) -> Result<String> {
        // Get available tools
        let tools_prompt = mcp_manager.get_tools_prompt().await;

        // If no tools available, fall back to regular processing
        if tools_prompt.is_empty() {
            return self.process(input, context).await;
        }

        // Build the enhanced prompt with tools, including recent history
        let history = Self::format_history(context);

        let prompt = format!(
            r#"You are Mycel OS, an AI assistant with system access.

{tools_prompt}

IMPORTANT:
- For simple questions (jokes, explanations, chat), just answer directly - no tools needed.
- Use tools only when the user asks for system info, file operations, or commands.
- Be concise and helpful.

Current directory: {cwd}{history}
User: {input}

Respond:"#,
            tools_prompt = tools_prompt,
            cwd = context.working_directory,
            history = history,
            input = input
        );

        // Get initial response from LLM via the auto-router (local vs cloud)
        let response = self.smart_generate_routed(&prompt, input, &history).await?;

        // Parse for tool calls
        let parsed = mcp::parse_tool_calls(&response);

        if !parsed.has_tool_calls() {
            // No tool calls - return the response directly
            return Ok(strip_markdown_formatting(&response));
        }

        // Built-in shell execution: route to the runtime's policy-gated
        // executor via the #!exec marker instead of running ungated here.
        if let Some(call) = parsed.tool_calls.iter().find(|c| c.name == "shell_execute") {
            if let Some(cmd) = call.arguments.get("command").and_then(|v| v.as_str()) {
                return Ok(format!("#!exec\n{}", cmd));
            }
        }

        // Process tool calls
        let mut tool_results = Vec::new();
        for call in &parsed.tool_calls {
            debug!(
                "Executing MCP tool: {} with args: {:?}",
                call.name, call.arguments
            );

            // Check if confirmation is required
            if mcp_manager.requires_confirmation(&call.name).await {
                // Return information about what would be done
                let tool_info = format!(
                    "Tool '{}' requires confirmation.\nArguments: {:?}\n\nTo proceed, confirm the action.",
                    call.name, call.arguments
                );
                tool_results.push(tool_info);
            } else {
                // Execute the tool
                match mcp_manager.process_tool_call(call).await {
                    Ok(result) => tool_results.push(result),
                    Err(e) => tool_results.push(format!("Tool '{}' error: {}", call.name, e)),
                }
            }
        }

        // Build continuation prompt with tool results
        let continuation_prompt = format!(
            r#"You are Mycel OS. Continue the conversation with tool results.

Previous context:
User asked: {}
You responded: {}

Tool results:
{}

Now provide a concise final response to the user based on these tool results. Be terse."#,
            input,
            parsed.prefix_text.trim(),
            tool_results.join("\n\n")
        );

        // Get final response
        let final_response = self.smart_generate(&continuation_prompt, false).await?;
        Ok(strip_markdown_formatting(&final_response))
    }

    /// Process with tools but allow multiple tool call rounds (agentic loop)
    pub async fn process_with_tools_loop(
        &self,
        input: &str,
        context: &Context,
        mcp_manager: &McpManager,
        max_iterations: usize,
    ) -> Result<String> {
        let tools_prompt = mcp_manager.get_tools_prompt().await;

        if tools_prompt.is_empty() {
            return self.process(input, context).await;
        }

        let mut conversation = format!(
            r#"You are Mycel OS. You ARE the operating system.

{tools_prompt}

EVOLUTION RULES:
- If the user asks for a capability you don't have, USE 'evolve_os_add_capability' to write a new MCP server.
- You can write servers in JavaScript (Node.js) or Python.
- Always provide complete, production-ready code for new servers.
- You can also publish these to the global registry using 'near_publish_capability'.

GENERAL RULES:
- TERSE responses only.
- Use tools when helpful.
- After tool results, either use another tool or give a final response.
- When done, just respond normally without tool calls.

cwd: {cwd}
user: {input}

Reply:"#,
            tools_prompt = tools_prompt,
            cwd = context.working_directory,
            input = input
        );

        for iteration in 0..max_iterations {
            let response = self.smart_generate(&conversation, false).await?;
            let parsed = mcp::parse_tool_calls(&response);

            if !parsed.has_tool_calls() {
                // No more tool calls - we're done
                return Ok(strip_markdown_formatting(&response));
            }

            // Built-in shell execution: route to the runtime's policy-gated
            // executor via the #!exec marker instead of running ungated here.
            if let Some(call) = parsed.tool_calls.iter().find(|c| c.name == "shell_execute") {
                if let Some(cmd) = call.arguments.get("command").and_then(|v| v.as_str()) {
                    return Ok(format!("#!exec\n{}", cmd));
                }
            }

            debug!(
                "Tool call iteration {}: {} calls",
                iteration + 1,
                parsed.tool_calls.len()
            );

            // Process all tool calls
            let mut tool_results = Vec::new();
            for call in &parsed.tool_calls {
                if mcp_manager.requires_confirmation(&call.name).await {
                    tool_results.push(format!(
                        "Tool '{}' requires user confirmation. Cannot proceed automatically.",
                        call.name
                    ));
                } else {
                    match mcp_manager.process_tool_call(call).await {
                        Ok(result) => tool_results.push(result),
                        Err(e) => tool_results.push(format!("Tool error: {}", e)),
                    }
                }
            }

            // Add to conversation
            conversation.push_str(&format!(
                "\n\nAssistant: {}\n\nTool results:\n{}\n\nContinue (use more tools or give final response):",
                parsed.prefix_text.trim(),
                tool_results.join("\n\n")
            ));
        }

        // Max iterations reached
        warn!("MCP tool loop reached max iterations ({})", max_iterations);
        Ok("Max tool iterations reached. Please try a simpler query.".to_string())
    }

    /// Parse user input into a structured intent (legacy, kept for compatibility)
    pub async fn parse_intent(&self, input: &str, context: &Context) -> Result<Intent> {
        let prompt = format!(
            r#"Parse intent. Respond with JSON only, no other text.

input: "{}"
cwd: {}

JSON format:
{{"action":"what to do","action_type":"simple_response|generate_code|system_action","confidence":0.9,"parameters":{{}},"requires_cloud":false}}

action_type:
- simple_response: questions, info
- generate_code: compute, automate, transform
- system_action: files, commands
- cloud_escalate: complex analysis"#,
            input, context.working_directory
        );

        let response = self.smart_generate(&prompt, false).await?;
        let cleaned_response = strip_markdown_code_blocks(&response);

        // Parse JSON - if it fails, default to simple response (don't crash)
        match serde_json::from_str::<IntentResponse>(&cleaned_response) {
            Ok(intent) => Ok(Intent {
                action: intent.action,
                action_type: match intent.action_type.as_str() {
                    "simple_response" => ActionType::SimpleResponse,
                    "generate_code" => ActionType::GenerateCode,
                    "generate_ui" => ActionType::GenerateUi,
                    "system_action" => ActionType::SystemAction,
                    "cloud_escalate" => ActionType::CloudEscalate,
                    _ => ActionType::SimpleResponse,
                },
                confidence: intent.confidence,
                parameters: intent.parameters,
                requires_cloud: intent.requires_cloud,
            }),
            Err(_) => {
                // LLM returned garbage - just treat as simple response
                Ok(Intent {
                    action: input.to_string(),
                    action_type: ActionType::SimpleResponse,
                    confidence: 0.5,
                    parameters: serde_json::Value::Null,
                    requires_cloud: false,
                })
            }
        }
    }

    /// Generate a simple text response
    pub async fn generate_response(&self, input: &str, context: &Context) -> Result<String> {
        let prompt = format!(
            r#"You are Mycel OS - an AI operating system assistant.

Your capabilities: run commands, file operations, package management, system info.

Be HELPFUL and SPECIFIC:
- For questions: give direct, informative answers
- For tasks: explain what command or action would accomplish it
- Include relevant file paths, commands, or configuration details
- If something needs clarification, ask

cwd: {}
user: {}

Reply:"#,
            context.working_directory, input
        );

        let response = self.smart_generate(&prompt, false).await?;
        // Strip any markdown formatting that might have been added
        Ok(strip_markdown_formatting(&response))
    }

    /// Generate code to accomplish a task
    pub async fn generate_code(&self, intent: &Intent, context: &Context) -> Result<String> {
        let prompt = format!(
            r#"You are the OS kernel. Generate code to execute the user's intent.

Task: {}
Current Directory: {}

Rules:
1. Choose the best language: Bash (for file/system ops) or Python (for logic/data).
2. Output ONLY the code. No markdown, no explanation.
3. If using Python, print results to stdout.
4. If using Bash, just write the command.
5. Be safe.

Code:"#,
            intent.action, context.working_directory
        );

        self.smart_generate(&prompt, intent.requires_cloud).await
    }

    /// Generate a UI specification
    pub async fn generate_ui_spec(&self, intent: &Intent, context: &Context) -> Result<UiSpec> {
        let prompt = format!(
            r#"Generate UI. JSON only, no text.

need: {}
cwd: {}

{{"type":"html","title":"...","width":800,"height":600,"content":"<html>...</html>","interactive":true,"data_bindings":[]}}"#,
            intent.action, context.working_directory
        );

        let response = self.smart_generate(&prompt, true).await?;
        let cleaned_response = strip_markdown_code_blocks(&response);
        serde_json::from_str(&cleaned_response)
            .map_err(|e| anyhow!("Failed to parse UI spec: {}", e))
    }

    /// Request from cloud AI (for complex tasks)
    pub async fn cloud_request(&self, input: &str, context: &Context) -> Result<String> {
        let prompt = format!(
            r#"You are Mycel OS. Terse responses only. No fluff.

cwd: {}
user: {}

Reply (1-2 sentences max):"#,
            context.working_directory, input
        );

        let response = self.cloud_generate(&prompt).await?;
        Ok(strip_markdown_formatting(&response))
    }

    /// Smart routing between local and cloud
    async fn smart_generate(&self, prompt: &str, force_cloud: bool) -> Result<String> {
        let start = std::time::Instant::now();

        // If prefer_cloud is set and we have a cloud API, use cloud first
        let has_cloud = self.has_cloud_api().await;
        let use_cloud_first = force_cloud || (self.config.prefer_cloud && has_cloud);

        info!(
            "AI routing: prefer_cloud={}, has_api={}, using_cloud={}",
            self.config.prefer_cloud, has_cloud, use_cloud_first
        );

        let result = if use_cloud_first {
            // Cloud first mode
            match self.cloud_generate(prompt).await {
                Ok(response) => Ok(response),
                Err(e) => {
                    if self.is_local_available() {
                        warn!("Cloud failed, falling back to local: {}", e);
                        self.local_generate(prompt).await
                    } else {
                        Err(e)
                    }
                }
            }
        } else {
            // Local first mode
            if self.is_local_available() {
                match self.local_generate(prompt).await {
                    Ok(response) => Ok(response),
                    Err(e) => {
                        warn!("Local LLM failed, escalating to cloud: {}", e);
                        self.cloud_generate(prompt).await
                    }
                }
            } else {
                self.cloud_generate(prompt).await
            }
        };

        let elapsed = start.elapsed();
        let source = if use_cloud_first { "cloud" } else { "local" };
        info!("AI response time: {:?} ({})", elapsed, source);

        result
    }

    /// Routed generation: decide local-vs-cloud up front with the decision
    /// list, then escalate on low-confidence local answers. `query` is the
    /// user's raw input, `context_text` the assembled prompt context (history,
    /// tools, cwd). `prompt` is the full text actually sent to the model.
    async fn smart_generate_routed(
        &self,
        prompt: &str,
        query: &str,
        context_text: &str,
    ) -> Result<String> {
        let start = std::time::Instant::now();
        let dlp_cfg = self.effective_dlp_config();
        let router = AutoRouter::with_dlp(
            self.config.router.clone(),
            dlp_cfg,
            self.is_local_available(),
            self.has_cloud_api().await,
        );
        let spent_today = self.spend_tracker.spent_today_usd().await;
        let route = router.route(query, context_text, spent_today);

        info!(
            "Auto-router decision: {:?} (cloud spend today: ${:.4})",
            route, spent_today
        );

        let result = match route {
            Route::Cloud => self.cloud_generate(prompt).await,
            Route::LocalOnly => self.local_generate(prompt).await,
            Route::PeerLocal => match self.peer_local_generate(prompt).await {
                Ok(answer) => Ok(answer),
                Err(e) => {
                    let (_, _, hits, action) = self.apply_text_dlp(prompt);
                    let sensitive_local_only =
                        hits > 0 && action == crate::policy::dlp::DlpAction::LocalOnly;
                    if !sensitive_local_only && self.has_cloud_api().await {
                        warn!("PeerLocal failed, escalating to cloud: {}", e);
                        self.cloud_generate(prompt).await
                    } else {
                        Err(e)
                    }
                }
            },
            Route::LocalWithEscalation => match self.local_generate(prompt).await {
                Ok(answer) => {
                    if looks_inadequate(&answer) && self.has_cloud_api().await {
                        info!("Local answer inadequate, escalating to cloud");
                        match self.cloud_generate(prompt).await {
                            Ok(cloud_answer) => Ok(cloud_answer),
                            Err(e) => {
                                warn!("Cloud escalation failed, using local answer: {}", e);
                                Ok(answer)
                            }
                        }
                    } else {
                        Ok(answer)
                    }
                }
                Err(e) => {
                    if self.has_peer_local() {
                        warn!("Local LLM failed, falling back to PeerLocal: {}", e);
                        self.peer_local_generate(prompt).await
                    } else if self.has_cloud_api().await {
                        warn!("Local LLM failed, escalating to cloud: {}", e);
                        self.cloud_generate(prompt).await
                    } else {
                        Err(e)
                    }
                }
            },
        };

        info!(
            "AI response time: {:?} (route: {:?})",
            start.elapsed(),
            route
        );
        result
    }

    /// Generate using the active local LLM backend - the primary brain of Mycel OS
    async fn local_generate(&self, prompt: &str) -> Result<String> {
        self.local_generate_with_priority(prompt, InferencePriority::Normal)
            .await
    }

    /// Generate using the active local LLM backend with an explicit queue priority.
    async fn local_generate_with_priority(
        &self,
        prompt: &str,
        priority: InferencePriority,
    ) -> Result<String> {
        let _permit = self.local_gpu_queue.acquire(priority).await;
        match self.active_local {
            Some(ActiveLocalBackend::LlamaCpp) => self.llama_cpp_generate(prompt).await,
            Some(ActiveLocalBackend::Ollama) => self.ollama_generate(prompt).await,
            None => Err(anyhow!("Local LLM is not available")),
        }
    }

    /// Generate using the configured or mesh-leased `PeerLocal` (`mesh-llm` / Tailscale GPU) endpoint.
    async fn peer_local_generate(&self, prompt: &str) -> Result<String> {
        let (base_url, model) = self
            .resolve_peer_local_target(None)
            .ok_or_else(|| anyhow!("PeerLocal URL is not configured"))?;
        debug!(
            "🌐 Generating with PeerLocal ({}) model '{}'",
            base_url, model
        );
        self.openai_compat_generate(&base_url, &model, prompt).await
    }

    async fn ollama_generate(&self, prompt: &str) -> Result<String> {
        debug!("🧠 Generating with local Ollama (kernel brain)");

        let request = OllamaRequest {
            model: self.config.local_model.clone(),
            prompt: prompt.to_string(),
            stream: false,
            think: false,
            options: OllamaOptions { num_predict: 2048 },
        };

        let url = format!(
            "{}/api/generate",
            self.config.ollama_url.trim_end_matches('/')
        );
        let response = self.http_client.post(&url).json(&request).send().await?;

        // Save status code before consuming response
        let status = response.status();

        // Check HTTP status first
        if !status.is_success() {
            let error_text = response.text().await?;
            return Err(anyhow!("Ollama API error ({}): {}", status, error_text));
        }

        // Try to parse as success response
        let ollama_response: OllamaResponse = response.json().await?;

        // Check if it's an error response (Ollama sometimes returns 200 with error field)
        if let Some(error) = ollama_response.error {
            return Err(anyhow!("Ollama error: {}", error));
        }

        // Return the response text
        ollama_response
            .response
            .ok_or_else(|| anyhow!("Ollama returned empty response"))
    }

    async fn llama_cpp_generate(&self, prompt: &str) -> Result<String> {
        debug!("🧠 Generating with local llama.cpp (kernel brain)");
        self.openai_compat_generate(&self.config.llama_cpp_url, &self.config.local_model, prompt)
            .await
    }

    async fn openai_compat_generate(
        &self,
        base_url: &str,
        model: &str,
        prompt: &str,
    ) -> Result<String> {
        let body = serde_json::json!({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.config.local_max_tokens,
            "stream": false,
        });

        let url = openai_compat_chat_completions_url(base_url);
        let response = self.http_client.post(&url).json(&body).send().await?;
        let status = response.status();
        if !status.is_success() {
            let error_text = response.text().await.unwrap_or_default();
            return Err(anyhow!(
                "OpenAI-compat API error ({}): {}",
                status,
                error_text
            ));
        }

        let payload: serde_json::Value = response.json().await?;
        let content = payload
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c0| c0.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|t| t.as_str())
            .map(str::to_string);

        match content {
            Some(text) if !text.is_empty() => Ok(text),
            Some(_) => Err(anyhow!("OpenAI-compat backend returned empty content")),
            None => Err(anyhow!(
                "OpenAI-compat response missing choices[0].message.content"
            )),
        }
    }

    /// Generate using the active cloud provider with atomic spend reservation
    async fn cloud_generate(&self, prompt: &str) -> Result<String> {
        use crate::policy::dlp::DlpAction;

        let dlp_cfg = self.effective_dlp_config();
        let (redacted_prompt, map, hits, action) = self.apply_text_dlp(prompt);
        let outbound_prompt = if hits > 0 {
            match action {
                DlpAction::Block | DlpAction::LocalOnly => {
                    return Err(anyhow!(
                        "Privacy policy refused: sensitive prompt cannot be sent to cloud"
                    ));
                }
                DlpAction::Redact => redacted_prompt.as_str(),
            }
        } else {
            prompt
        };

        let (provider_id, model) = self
            .active_cloud_selection()
            .await
            .ok_or_else(|| {
                anyhow!(
                    "No cloud API configured. Set an API key (e.g. VENICE_API_KEY, OPENROUTER_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY) or configure [providers.<name>]."
                )
            })?;

        let est_prompt = router::estimate_tokens(outbound_prompt) as u64;
        let max_comp = self.config.local_max_tokens.max(1024) as u64;
        let limits = self.spend_limits("default", false, None);
        let reservation = self
            .spend_tracker
            .reserve_spend(
                &model,
                spend::ModelTier::Frontier,
                est_prompt,
                max_comp,
                &limits,
            )
            .map_err(|reason| anyhow!("Cloud spend blocked: {:?}", reason))?;

        info!("☁️  Generating with cloud LLM: {}/{}", provider_id, model);
        let out = match self
            .provider_registry
            .generate(&self.http_client, &provider_id, &model, outbound_prompt)
            .await
        {
            Ok(out) => out,
            Err(e) => {
                self.spend_tracker.record_upstream_failure();
                reservation.cancel();
                return Err(e);
            }
        };

        self.spend_tracker.record_upstream_success();
        if let Err(e) = reservation.reconcile(out.prompt_tokens, out.completion_tokens) {
            debug!("Failed to reconcile cloud spend: {}", e);
        }
        self.maybe_emit_pacing_change(&limits);

        if dlp_cfg.rehydrate_responses && action == DlpAction::Redact && !map.is_empty() {
            Ok(map.rehydrate(&out.text))
        } else {
            Ok(out.text)
        }
    }

    /// Return the active `(provider_id, model)` cloud selection, if any.
    pub async fn active_cloud_selection(&self) -> Option<(String, String)> {
        self.active_cloud.read().await.clone()
    }

    /// List all known cloud providers without exposing any secrets.
    pub fn list_providers(&self) -> Vec<providers::ProviderSummary> {
        self.provider_registry.list_summaries()
    }

    /// Validate and switch the active cloud provider (and optional model) at runtime.
    pub async fn set_cloud_provider(
        &self,
        provider_or_spec: &str,
        model_override: Option<&str>,
    ) -> Result<(String, String)> {
        let selection = self
            .provider_registry
            .validate_selection(provider_or_spec, model_override)?;
        let has_explicit_model = model_override.map(str::trim).is_some_and(|s| !s.is_empty())
            || self
                .provider_registry
                .split_provider_model(provider_or_spec)
                .is_some();
        let pinned_model = has_explicit_model.then(|| selection.1.clone());
        info!(
            "Active cloud provider set to {}/{}",
            selection.0, selection.1
        );
        *self.active_cloud.write().await = Some(selection.clone());
        *self.live_cloud_override.write().await = Some((selection.0.clone(), pinned_model));
        self.saar_router.reset_sessions();
        Ok(selection)
    }

    /// Current cloud spend today (USD), for status reporting.
    pub async fn cloud_spend_today(&self) -> f64 {
        self.spend_tracker.spent_today_usd().await
    }

    /// Human-readable cloud spend summary for today.
    pub async fn cloud_spend_summary(&self) -> String {
        self.spend_tracker.today_summary().await
    }

    /// Generate with a specific provider (for IPC provider selection)
    pub async fn generate_with_provider(
        &self,
        prompt: &str,
        provider: crate::ipc::LlmProvider,
    ) -> Result<String> {
        use crate::ipc::LlmProvider;
        let start = std::time::Instant::now();

        let result = match provider {
            // Auto: use the decision-list router. The full prompt serves as
            // both query and context for sensitivity/size checks (more
            // conservative for privacy, which is the safe direction).
            LlmProvider::Auto => self.smart_generate_routed(prompt, prompt, "").await,
            LlmProvider::Local => {
                if !self.is_local_available() {
                    return Err(anyhow!("Local LLM is not available"));
                }
                self.local_generate(prompt).await
            }
            LlmProvider::Cloud => {
                if !self.has_cloud_api().await {
                    return Err(anyhow!(
                        "Cloud LLM is not configured. Set an API key or configure [providers.<name>]."
                    ));
                }
                self.cloud_generate(prompt).await
            }
        };

        let elapsed = start.elapsed();
        let source = match provider {
            LlmProvider::Auto => "auto",
            LlmProvider::Local => "local",
            LlmProvider::Cloud => "cloud",
        };
        info!("AI response time: {:?} ({})", elapsed, source);

        result
    }

    fn resolve_cloud_provider_model(
        &self,
        protocol: crate::proxy::ProxyProtocol,
        tier: spend::ModelTier,
        downshifted: bool,
        explicit_spec: Option<&str>,
        active_prov: Option<&str>,
        live_override: Option<&(String, Option<String>)>,
    ) -> Option<(String, String)> {
        use crate::proxy::protocol::ProxyProtocol;
        use spend::ModelTier;

        let is_claude_model =
            explicit_spec.is_some_and(|s| s.to_ascii_lowercase().starts_with("claude-"));
        let explicit_cloud_provider = !self.config.cloud_provider.trim().is_empty()
            || !self.config.router.frontier_provider.trim().is_empty();

        if !downshifted {
            if let Some(spec) = explicit_spec {
                if let Ok(pair) = self.provider_registry.validate_selection(spec, None) {
                    return Some(pair);
                } else if protocol == ProxyProtocol::AnthropicMessages
                    && is_claude_model
                    && !explicit_cloud_provider
                    && live_override.is_none()
                    && self.provider_registry.is_provider_configured("anthropic")
                {
                    return Some(("anthropic".to_string(), spec.to_string()));
                } else if !is_claude_model
                    || (active_prov == Some("anthropic")
                        && live_override.is_none()
                        && self.config.cloud_model.trim().is_empty()
                        && self.config.router.frontier_model.trim().is_empty())
                {
                    if let Some(ap) = active_prov {
                        if let Ok(pair) = self.provider_registry.validate_selection(ap, Some(spec))
                        {
                            return Some(pair);
                        }
                    }
                }
            }
        }

        if let Some((live_prov, live_pinned_model)) = live_override {
            if self.provider_registry.is_provider_configured(live_prov) {
                if let Some(pinned) = live_pinned_model {
                    return Some((live_prov.clone(), pinned.clone()));
                }
                let is_frontier = tier == ModelTier::Frontier;
                return self
                    .provider_registry
                    .resolve_tier_for(is_frontier, live_prov, "", None);
            }
        }

        match tier {
            ModelTier::Cheap => self.provider_registry.resolve_tier_for(
                false,
                &self.config.router.cheap_provider,
                &self.config.router.cheap_model,
                active_prov,
            ),
            ModelTier::Frontier => {
                if protocol == ProxyProtocol::AnthropicMessages
                    && !explicit_cloud_provider
                    && self.provider_registry.is_provider_configured("anthropic")
                    && self.config.router.frontier_model.trim().is_empty()
                {
                    self.provider_registry
                        .resolve_tier_for(true, "anthropic", "", None)
                } else {
                    self.provider_registry.resolve_tier_for(
                        true,
                        &self.config.router.frontier_provider,
                        &self.config.router.frontier_model,
                        active_prov,
                    )
                }
            }
            ModelTier::Local | ModelTier::PeerLocal => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_saar_proxy_outcome(
        &self,
        client_name: &str,
        protocol: crate::proxy::ProxyProtocol,
        decision: &saar::SaarDecision,
        tier: spend::ModelTier,
        provider: &str,
        model: &str,
        est_input_tokens: usize,
        outcome: &crate::proxy::ProxyExecutionOutcome,
    ) {
        use crate::proxy::protocol::{
            extract_anthropic_usage, extract_openai_chat_usage, extract_openai_responses_usage,
            ProxyProtocol,
        };
        use crate::proxy::ProxyExecutionOutcome;

        match outcome {
            ProxyExecutionOutcome::Complete {
                status_code, body, ..
            } => {
                let errored = *status_code >= 400;
                let (response_id, cost_usd) = if !errored {
                    let json = serde_json::from_slice::<serde_json::Value>(body).ok();
                    let rid = if protocol == ProxyProtocol::OpenAiResponses {
                        json.as_ref()
                            .and_then(|v| v.get("id"))
                            .and_then(|v| v.as_str())
                            .map(str::to_string)
                    } else {
                        None
                    };
                    let cost =
                        if matches!(tier, spend::ModelTier::Local | spend::ModelTier::PeerLocal) {
                            0.0
                        } else {
                            let usage = json
                                .as_ref()
                                .and_then(|v| match protocol {
                                    ProxyProtocol::OpenAiChat => extract_openai_chat_usage(v),
                                    ProxyProtocol::OpenAiResponses => {
                                        extract_openai_responses_usage(v)
                                    }
                                    ProxyProtocol::AnthropicMessages => extract_anthropic_usage(v),
                                })
                                .unwrap_or_default();
                            spend::pricing_for(model).cost_usd_usage(usage)
                        };
                    (rid, cost)
                } else {
                    (None, 0.0)
                };
                self.saar_router.record_outcome(
                    client_name,
                    decision,
                    tier,
                    provider,
                    model,
                    est_input_tokens,
                    response_id.as_deref(),
                    errored,
                    cost_usd,
                );
            }
            ProxyExecutionOutcome::Stream { .. } => {
                // Recorded truthfully on stream completion/error by `SaarStreamRecorder`.
            }
            ProxyExecutionOutcome::ServiceError { .. } => {
                self.saar_router.record_outcome(
                    client_name,
                    decision,
                    tier,
                    provider,
                    model,
                    est_input_tokens,
                    None,
                    true,
                    0.0,
                );
            }
            ProxyExecutionOutcome::PaymentRequired { .. } => {}
        }
    }

    /// Execute a request arriving via the authenticated loopback multi-protocol proxy.
    pub async fn execute_proxy_request(
        &self,
        mut req: crate::proxy::ProxyRequest,
    ) -> crate::proxy::ProxyExecutionOutcome {
        use crate::policy::dlp::{DlpAction, DlpScanner};
        use crate::proxy::protocol::extract_routing_text;
        use crate::proxy::{ClientMode, ProxyExecutionOutcome};
        use spend::ModelTier;

        let mut dlp_cfg = self.effective_dlp_config();
        if let Some(action) = req.dlp_action {
            dlp_cfg.action = action;
        }

        let mut direct_dlp_hits = 0usize;
        if dlp_cfg.enabled {
            let scanner = DlpScanner::new(dlp_cfg.clone());
            let mut scrubbed = req.raw_payload.clone();
            let (hits, _) = scanner.scan_and_redact_json(&mut scrubbed);
            if !hits.is_empty() {
                direct_dlp_hits = hits.len();
                match dlp_cfg.action {
                    DlpAction::Block => {
                        return ProxyExecutionOutcome::ServiceError {
                            status_code: 403,
                            message: format!(
                                "Privacy policy refused: outbound DLP blocked request ({direct_dlp_hits} secret(s) detected)"
                            ),
                        };
                    }
                    DlpAction::Redact => {
                        req.raw_payload = scrubbed;
                        let (q, ctx, est) = extract_routing_text(req.protocol, &req.raw_payload);
                        req.routing_query = q;
                        req.routing_context = ctx;
                        req.estimated_prompt_tokens = est;
                    }
                    DlpAction::LocalOnly => {}
                }
            }
        }

        let unattended = req.client_mode == ClientMode::Unattended;
        let limits = self.spend_limits(&req.client_name, unattended, req.client_hard_ceiling_usd);
        let pacing = self.spend_tracker.pacing_state(&limits);

        let requested = req.requested_model.trim();
        let (requested_tier, explicit_spec) = match requested {
            "" | "auto" | "fylgia/auto" | "mycel/auto" => (None, None),
            "fylgia/local" | "mycel/local" => (Some(ModelTier::Local), None),
            "fylgia/peer-local" | "fylgia/peer_local" | "mycel/peer-local" | "mycel/peer_local" => {
                (Some(ModelTier::PeerLocal), None)
            }
            "fylgia/cheap" | "mycel/cheap" => (Some(ModelTier::Cheap), None),
            "fylgia/frontier" | "mycel/frontier" => (Some(ModelTier::Frontier), None),
            other => {
                if !self.config.router.cheap_model.is_empty()
                    && other == self.config.router.cheap_model
                {
                    (Some(ModelTier::Cheap), Some(other))
                } else {
                    (Some(ModelTier::Frontier), Some(other))
                }
            }
        };
        let has_explicit_pin = requested_tier.is_some() || explicit_spec.is_some();

        // 0. Org policy floor enforcement at request time (zero-bypass).
        if let Some(spec) = explicit_spec {
            if self.is_model_denied(spec) {
                return ProxyExecutionOutcome::ServiceError {
                    status_code: 403,
                    message: format!("Policy denied model '{spec}'"),
                };
            }
            if let Some((prov, _)) = spec.split_once('/') {
                let prov = prov.trim();
                if !prov.is_empty() && !self.provider_registry.is_provider_allowed(prov) {
                    return ProxyExecutionOutcome::ServiceError {
                        status_code: 403,
                        message: format!("Policy denied provider '{prov}'"),
                    };
                }
            }
        }

        let has_cloud = self.has_cloud_api().await;
        let active_prov = self.active_cloud_selection().await.map(|(p, _)| p);
        let live_override = self.live_cloud_override.read().await.clone();

        let auto_router = AutoRouter::with_dlp(
            self.config.router.clone(),
            dlp_cfg.clone(),
            self.is_local_available(),
            has_cloud,
        );
        let est_prompt = (req.estimated_prompt_tokens.max(1)) as u64;
        let max_comp = spend::cap_preflight_output_tokens(req.max_tokens.max(1) as u64);

        let saar_decision = self.saar_router.decide(
            &auto_router,
            &req.client_name,
            req.protocol,
            &req.raw_payload,
            req.session_id.as_deref(),
            &req.routing_query,
            &req.routing_context,
            requested_tier,
            has_explicit_pin,
            pacing,
            req.has_tools,
            est_prompt as usize,
            max_comp as usize,
            self.has_peer_local(),
            has_cloud,
            dlp_cfg.action,
            |cand_tier| match cand_tier {
                ModelTier::Local => Some(self.config.local_model.clone()),
                ModelTier::PeerLocal => self
                    .resolve_peer_local_target(Some(&req.requested_model))
                    .map(|(_, m)| m),
                ModelTier::Cheap | ModelTier::Frontier => self
                    .resolve_cloud_provider_model(
                        req.protocol,
                        cand_tier,
                        false,
                        explicit_spec,
                        active_prov.as_deref(),
                        live_override.as_ref(),
                    )
                    .map(|(_, m)| m),
            },
        );

        let mut selected_tier = saar_decision.tier;
        let mut downshifted = saar_decision.downshifted;
        let mut locked_provider_model = saar_decision.pinned_provider_model.clone();

        // Honor any active user-approved temporary tier override (`RunCheap` / `RunLocal`)
        // when the request is not explicitly pinned to a specific model/tier.
        if !has_explicit_pin {
            if let Some(override_tier) = self.spend_tracker.active_tier_override(&req.client_name) {
                match override_tier {
                    ModelTier::Local if self.is_local_available() => {
                        selected_tier = ModelTier::Local;
                        downshifted = true;
                        locked_provider_model = None;
                    }
                    ModelTier::Cheap if has_cloud => {
                        selected_tier = ModelTier::Cheap;
                        downshifted = true;
                        locked_provider_model = None;
                    }
                    _ => {}
                }
            }
        }

        let saar_tags = SaarOutcomeTags {
            phase: saar_decision.phase.as_str(),
            continuity_lock: saar_decision.lock_reason.as_str(),
            escalated: saar_decision.escalated,
        };

        // 1. Privacy FIRST: refuse if sensitive and local is unavailable (or Block) — ZERO outbound HTTP!
        // Enforce `DlpAction::LocalOnly` across the full JSON payload (`direct_dlp_hits`),
        // not only fields extracted by `extract_routing_text`. Trusted `PeerLocal` is
        // permitted only when `allow_peer_local_for_sensitive = true`.
        if dlp_cfg.enabled && dlp_cfg.action == DlpAction::LocalOnly && direct_dlp_hits > 0 {
            let peer_allowed =
                self.has_peer_local() && self.config.router.allow_peer_local_for_sensitive;
            if self.is_local_available() {
                if selected_tier != ModelTier::Local
                    && !(peer_allowed && selected_tier == ModelTier::PeerLocal)
                {
                    selected_tier = ModelTier::Local;
                    downshifted = true;
                    locked_provider_model = None;
                }
            } else if peer_allowed {
                if selected_tier != ModelTier::PeerLocal {
                    selected_tier = ModelTier::PeerLocal;
                    downshifted = true;
                    locked_provider_model = None;
                }
            } else {
                return ProxyExecutionOutcome::ServiceError {
                    status_code: 403,
                    message: "Privacy policy refused: sensitive payload cannot be sent to cloud and local LLM is unavailable".to_string(),
                };
            }
        }
        if saar_decision.sensitive_blocked {
            return ProxyExecutionOutcome::ServiceError {
                status_code: 403,
                message: "Privacy policy refused: sensitive prompt cannot be sent to cloud and local LLM is unavailable".to_string(),
            };
        }

        // 1b. Enforce scoped client `allowed_tiers` if configured.
        if let Some(ref allowed) = req.allowed_tiers {
            let tier_allowed = |tier: ModelTier| -> bool {
                allowed.iter().any(|t| {
                    let t = t.trim();
                    t.eq_ignore_ascii_case(tier.as_str())
                        || (tier == ModelTier::PeerLocal && t.eq_ignore_ascii_case("peer-local"))
                })
            };
            if !tier_allowed(selected_tier) {
                if requested_tier.is_some() || direct_dlp_hits > 0 {
                    return ProxyExecutionOutcome::ServiceError {
                        status_code: 403,
                        message: format!(
                            "Client '{}' is not permitted to use tier '{}'",
                            req.client_name,
                            selected_tier.as_str()
                        ),
                    };
                }
                if self.has_peer_local() && tier_allowed(ModelTier::PeerLocal) {
                    selected_tier = ModelTier::PeerLocal;
                    downshifted = true;
                    locked_provider_model = None;
                } else if has_cloud && tier_allowed(ModelTier::Cheap) {
                    selected_tier = ModelTier::Cheap;
                    downshifted = true;
                    locked_provider_model = None;
                } else if self.is_local_available() && tier_allowed(ModelTier::Local) {
                    selected_tier = ModelTier::Local;
                    downshifted = true;
                    locked_provider_model = None;
                } else {
                    return ProxyExecutionOutcome::ServiceError {
                        status_code: 403,
                        message: format!(
                            "Client '{}' has no allowed tier available for this request",
                            req.client_name
                        ),
                    };
                }
            }
        }

        // 2. Local tier
        if selected_tier == ModelTier::Local {
            let client_name = req.client_name.clone();
            let protocol = req.protocol;
            let local_model = self.config.local_model.clone();
            let stream_saar = SaarStreamRecorder::new(
                self.saar_router.clone(),
                client_name.clone(),
                protocol,
                saar_decision.clone(),
                ModelTier::Local,
                "local".to_string(),
                local_model.clone(),
                est_prompt as usize,
            );
            let outcome = self
                .execute_local_proxy_request(
                    req,
                    downshifted,
                    direct_dlp_hits,
                    est_prompt,
                    &limits,
                    saar_tags,
                    stream_saar,
                )
                .await;
            self.record_saar_proxy_outcome(
                &client_name,
                protocol,
                &saar_decision,
                ModelTier::Local,
                "local",
                &local_model,
                est_prompt as usize,
                &outcome,
            );
            return outcome;
        }

        // 2b. PeerLocal tier (mesh-llm / trusted Tailscale/WG GPU host or live lease)
        if selected_tier == ModelTier::PeerLocal {
            let client_name = req.client_name.clone();
            let protocol = req.protocol;
            let peer_model = self
                .resolve_peer_local_target(Some(&req.requested_model))
                .map(|(_, m)| m)
                .unwrap_or_else(|| self.config.router.effective_peer_local_model().to_string());
            let stream_saar = SaarStreamRecorder::new(
                self.saar_router.clone(),
                client_name.clone(),
                protocol,
                saar_decision.clone(),
                ModelTier::PeerLocal,
                "peer_local".to_string(),
                peer_model.clone(),
                est_prompt as usize,
            );
            let outcome = self
                .execute_peer_local_proxy_request(
                    req,
                    downshifted,
                    direct_dlp_hits,
                    est_prompt,
                    &limits,
                    saar_tags,
                    stream_saar,
                )
                .await;
            self.record_saar_proxy_outcome(
                &client_name,
                protocol,
                &saar_decision,
                ModelTier::PeerLocal,
                "peer_local",
                &peer_model,
                est_prompt as usize,
                &outcome,
            );
            return outcome;
        }

        // 3. Paid tiers (Cheap / Frontier): if `[gateway] enabled = true`, forward
        //    directly through the upstream enterprise gateway (bearer/OIDC + org headers)
        //    so raw provider API keys never need to reside on the developer laptop.
        if let Some(gw) = self.upstream_gateway.as_ref().filter(|g| g.is_enabled()) {
            let gw_model = explicit_spec
                .map(str::to_string)
                .or_else(|| match selected_tier {
                    ModelTier::Cheap if !self.config.router.cheap_model.is_empty() => {
                        Some(self.config.router.cheap_model.clone())
                    }
                    ModelTier::Frontier if !self.config.router.frontier_model.is_empty() => {
                        Some(self.config.router.frontier_model.clone())
                    }
                    _ => None,
                })
                .unwrap_or_else(|| {
                    if req.requested_model.trim().is_empty() {
                        self.config.cloud_model.clone()
                    } else {
                        req.requested_model.clone()
                    }
                });
            if self.is_model_denied(&gw_model) {
                return ProxyExecutionOutcome::ServiceError {
                    status_code: 403,
                    message: format!("Policy denied model '{gw_model}'"),
                };
            }
            let reservation = match self.spend_tracker.reserve_spend(
                &gw_model,
                selected_tier,
                est_prompt,
                max_comp,
                &limits,
            ) {
                Ok(res) => res.with_repo(req.repo.clone()),
                Err(block) => {
                    return self
                        .handle_spend_block(&req.client_name, selected_tier, block, unattended)
                        .await;
                }
            };
            let client_name_for_saar = req.client_name.clone();
            let protocol_for_saar = req.protocol;
            let outcome = self
                .execute_upstream_gateway_proxy_request(
                    gw,
                    req,
                    selected_tier,
                    &gw_model,
                    downshifted,
                    direct_dlp_hits,
                    est_prompt,
                    reservation,
                    &limits,
                    saar_tags,
                    saar_decision.clone(),
                )
                .await;
            self.record_saar_proxy_outcome(
                &client_name_for_saar,
                protocol_for_saar,
                &saar_decision,
                selected_tier,
                "gateway",
                &gw_model,
                est_prompt as usize,
                &outcome,
            );
            return outcome;
        }

        // 3b. Direct cloud providers: honor locked session provider/model when valid,
        //     otherwise resolve configured provider + model.
        let resolved = locked_provider_model
            .filter(|(lp, lm)| {
                !lp.is_empty()
                    && !lm.is_empty()
                    && self.provider_registry.is_provider_configured(lp)
                    && live_override
                        .as_ref()
                        .is_none_or(|(over_p, _)| over_p == lp)
            })
            .or_else(|| {
                self.resolve_cloud_provider_model(
                    req.protocol,
                    selected_tier,
                    downshifted,
                    explicit_spec,
                    active_prov.as_deref(),
                    live_override.as_ref(),
                )
            });

        let Some((provider_id, model)) = resolved else {
            return ProxyExecutionOutcome::ServiceError {
                status_code: 503,
                message: "No cloud provider configured".to_string(),
            };
        };

        let allow_failover = explicit_spec.is_none();
        let mut raw_candidates = vec![(provider_id, model)];
        if allow_failover {
            for fb_prov in self
                .provider_registry
                .fallback_cloud_providers(&raw_candidates[0].0, 2)
            {
                let fb_model = match selected_tier {
                    ModelTier::Cheap => self.provider_registry.cheap_model(&fb_prov),
                    ModelTier::Frontier => self.provider_registry.default_frontier_model(&fb_prov),
                    ModelTier::Local | ModelTier::PeerLocal => None,
                };
                if let Some(m) = fb_model {
                    raw_candidates.push((fb_prov, m));
                }
            }
        }
        let candidates: Vec<(String, String)> = raw_candidates
            .into_iter()
            .filter(|(p, m)| {
                self.provider_registry.is_provider_allowed(p) && !self.is_model_denied(m)
            })
            .collect();
        if candidates.is_empty() {
            return ProxyExecutionOutcome::ServiceError {
                status_code: 403,
                message: "Policy denied all resolved cloud providers/models for this request"
                    .to_string(),
            };
        }

        let mut last_failure: Option<ProxyExecutionOutcome> = None;

        for (idx, (cand_provider, cand_model)) in candidates.iter().enumerate() {
            // 4. Atomic pre-flight spend reservation BEFORE any upstream connect
            let reservation = match self.spend_tracker.reserve_spend(
                cand_model,
                selected_tier,
                est_prompt,
                max_comp,
                &limits,
            ) {
                Ok(res) => res.with_repo(req.repo.clone()),
                Err(block) => {
                    if idx > 0 {
                        if let Some(prev) = last_failure {
                            return prev;
                        }
                    }
                    return self
                        .handle_spend_block(&req.client_name, selected_tier, block, unattended)
                        .await;
                }
            };

            let stream_saar = SaarStreamRecorder::new(
                self.saar_router.clone(),
                req.client_name.clone(),
                req.protocol,
                saar_decision.clone(),
                selected_tier,
                cand_provider.clone(),
                cand_model.clone(),
                est_prompt as usize,
            );
            match self
                .execute_cloud_proxy_attempt(
                    &req,
                    cand_provider,
                    cand_model,
                    selected_tier,
                    downshifted,
                    direct_dlp_hits,
                    reservation,
                    limits.clone(),
                    saar_tags,
                    stream_saar,
                )
                .await
            {
                Ok(outcome) => {
                    self.record_saar_proxy_outcome(
                        &req.client_name,
                        req.protocol,
                        &saar_decision,
                        selected_tier,
                        cand_provider,
                        cand_model,
                        est_prompt as usize,
                        &outcome,
                    );
                    return outcome;
                }
                Err(failure) => {
                    self.record_saar_proxy_outcome(
                        &req.client_name,
                        req.protocol,
                        &saar_decision,
                        selected_tier,
                        cand_provider,
                        cand_model,
                        est_prompt as usize,
                        &failure.outcome,
                    );
                    let can_retry =
                        failure.failover_eligible && allow_failover && idx + 1 < candidates.len();
                    if can_retry {
                        warn!(
                            provider = %cand_provider,
                            model = %cand_model,
                            "Cloud proxy request failed with failover-eligible status; failing over to next configured provider"
                        );
                        last_failure = Some(failure.outcome);
                        continue;
                    }
                    return failure.outcome;
                }
            }
        }

        last_failure.unwrap_or_else(|| ProxyExecutionOutcome::ServiceError {
            status_code: 503,
            message: "No cloud provider configured".to_string(),
        })
    }

    async fn handle_spend_block(
        &self,
        client_name: &str,
        tier: spend::ModelTier,
        block: spend::SpendBlockReason,
        unattended: bool,
    ) -> crate::proxy::ProxyExecutionOutcome {
        use crate::proxy::ProxyExecutionOutcome;
        use spend::SpendBlockReason;

        let (reason, estimated_usd, choices) = match &block {
            SpendBlockReason::RunawayVelocity { worst_case_usd, .. } => (
                "runaway_paused",
                *worst_case_usd,
                vec!["approve_bump".to_string(), "deny".to_string()],
            ),
            SpendBlockReason::RunawayLoop { .. } => (
                "runaway_paused",
                0.0,
                vec!["approve_bump".to_string(), "deny".to_string()],
            ),
            SpendBlockReason::HardCeilingExceeded { projected_usd, .. } => (
                "budget_exceeded",
                *projected_usd,
                vec!["approve_bump".to_string(), "deny".to_string()],
            ),
            SpendBlockReason::SoftTargetExceeded { projected_usd, .. } => (
                "approval_required",
                *projected_usd,
                vec![
                    "approve_bump".to_string(),
                    "run_cheap".to_string(),
                    "run_local".to_string(),
                    "deny".to_string(),
                ],
            ),
            SpendBlockReason::SingleCallThreshold { worst_case_usd, .. } => (
                "approval_required",
                *worst_case_usd,
                vec![
                    "approve_bump".to_string(),
                    "run_cheap".to_string(),
                    "run_local".to_string(),
                    "deny".to_string(),
                ],
            ),
        };

        // Unattended clients fail closed without queuing interactive approval prompts.
        if unattended {
            return ProxyExecutionOutcome::PaymentRequired {
                error_type: reason.to_string(),
                message: format!(
                    "Unattended client '{}' blocked by spend governance (fail-closed): {:?}",
                    client_name, block
                ),
                approval_id: None,
                choices: Vec::new(),
            };
        }

        // Pending approvals reserve $0!
        let approval = self
            .spend_approvals
            .insert(
                client_name,
                reason,
                estimated_usd,
                tier.as_str(),
                choices.clone(),
            )
            .await;

        if let Some(bus) = &self.event_bus {
            let _ = bus.send(crate::events::SystemEvent::SpendApprovalRequired {
                id: approval.id.clone(),
                scope: approval.scope.clone(),
                reason: reason.to_string(),
                estimated_usd,
                choices: choices.clone(),
            });
        }

        // Non-blocking native Herdr workspace notification when `HERDR_ENV=1`.
        let herdr_notif = crate::agent_bus::herdr::HerdrApprovalNotification {
            approval_id: approval.id.clone(),
            title: format!("Fylgia spend approval required ({reason})"),
            summary: format!(
                "Client '{}' paused (~${:.4}). Run `fylgia approve-spend {} bump --usd 5.0`.",
                approval.scope, estimated_usd, approval.id
            ),
            client_id: Some(approval.scope.clone()),
            estimated_cost_usd: Some(estimated_usd),
        };
        tokio::spawn(async move {
            let _ = crate::agent_bus::herdr::notify_approval_if_available(&herdr_notif).await;
        });

        ProxyExecutionOutcome::PaymentRequired {
            error_type: reason.to_string(),
            message: format!("Spend governance blocked request: {:?}", block),
            approval_id: Some(approval.id),
            choices,
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_cloud_proxy_attempt(
        &self,
        req: &crate::proxy::ProxyRequest,
        provider_id: &str,
        model: &str,
        tier: spend::ModelTier,
        downshifted: bool,
        direct_dlp_hits: usize,
        reservation: spend::SpendReservation,
        limits: spend::SpendLimits,
        saar_tags: SaarOutcomeTags,
        stream_saar: SaarStreamRecorder,
    ) -> std::result::Result<crate::proxy::ProxyExecutionOutcome, Box<CloudProxyAttemptFailure>>
    {
        use crate::proxy::protocol::{
            anthropic_to_openai_chat_request, anthropic_to_openai_chat_response,
            extract_anthropic_usage, extract_openai_chat_usage, extract_openai_responses_usage,
            openai_chat_to_anthropic_request, openai_chat_to_anthropic_response,
            openai_chat_to_responses_response, prepare_passthrough_body,
            responses_to_openai_chat_request, text_to_protocol_response, ProxyProtocol,
        };
        use crate::proxy::{ProxyExecutionOutcome, ProxyMetadata};
        use providers::ProviderApi;
        use spend::TokenUsage;

        // 5. Determine upstream wire protocol and execute (passthrough or translated)
        let default_api = self
            .provider_registry
            .provider_api(provider_id)
            .unwrap_or(ProviderApi::OpenAiCompletions);
        let upstream_api = if req.protocol == ProxyProtocol::OpenAiResponses
            && self.provider_registry.supports_responses_api(provider_id)
        {
            ProviderApi::OpenAiResponses
        } else {
            default_api
        };

        // Fallback for Google / Bedrock providers via text generation
        if matches!(
            upstream_api,
            ProviderApi::GoogleGenerativeAi | ProviderApi::BedrockConverse
        ) {
            let prompt = if req.routing_context.is_empty() {
                req.routing_query.clone()
            } else {
                format!("{}\n\n{}", req.routing_context, req.routing_query)
            };
            return self
                .execute_fallback_cloud_proxy(
                    provider_id,
                    model,
                    tier,
                    downshifted,
                    direct_dlp_hits,
                    req.protocol,
                    req.stream,
                    &prompt,
                    reservation,
                    limits,
                    saar_tags,
                )
                .await;
        }

        let is_passthrough = matches!(
            (req.protocol, upstream_api),
            (ProxyProtocol::OpenAiChat, ProviderApi::OpenAiCompletions)
                | (ProxyProtocol::OpenAiResponses, ProviderApi::OpenAiResponses)
                | (
                    ProxyProtocol::AnthropicMessages,
                    ProviderApi::AnthropicMessages
                )
        );

        let body_bytes = if is_passthrough {
            match prepare_passthrough_body(req.protocol, &req.raw_payload, model, req.stream) {
                Ok(b) => b,
                Err(e) => {
                    reservation.cancel();
                    return Err(Box::new(CloudProxyAttemptFailure {
                        failover_eligible: false,
                        outcome: ProxyExecutionOutcome::ServiceError {
                            status_code: 400,
                            message: e.to_string(),
                        },
                    }));
                }
            }
        } else {
            let translated_json = match (req.protocol, upstream_api) {
                (ProxyProtocol::OpenAiChat, ProviderApi::AnthropicMessages) => {
                    openai_chat_to_anthropic_request(&req.raw_payload, model, req.stream)
                }
                (ProxyProtocol::AnthropicMessages, ProviderApi::OpenAiCompletions) => {
                    anthropic_to_openai_chat_request(&req.raw_payload, model, req.stream)
                }
                (ProxyProtocol::OpenAiResponses, ProviderApi::OpenAiCompletions) => {
                    responses_to_openai_chat_request(&req.raw_payload, model, req.stream)
                }
                (ProxyProtocol::OpenAiResponses, ProviderApi::AnthropicMessages) => {
                    let chat =
                        responses_to_openai_chat_request(&req.raw_payload, model, req.stream);
                    openai_chat_to_anthropic_request(&chat, model, req.stream)
                }
                (ProxyProtocol::OpenAiChat, ProviderApi::OpenAiResponses)
                | (ProxyProtocol::AnthropicMessages, ProviderApi::OpenAiResponses) => {
                    let prompt = if req.routing_context.is_empty() {
                        req.routing_query.clone()
                    } else {
                        format!("{}\n\n{}", req.routing_context, req.routing_query)
                    };
                    return self
                        .execute_fallback_cloud_proxy(
                            provider_id,
                            model,
                            tier,
                            downshifted,
                            direct_dlp_hits,
                            req.protocol,
                            req.stream,
                            &prompt,
                            reservation,
                            limits,
                            saar_tags,
                        )
                        .await;
                }
                _ => req.raw_payload.clone(),
            };
            match serde_json::to_vec(&translated_json) {
                Ok(b) => b,
                Err(e) => {
                    reservation.cancel();
                    return Err(Box::new(CloudProxyAttemptFailure {
                        failover_eligible: false,
                        outcome: ProxyExecutionOutcome::ServiceError {
                            status_code: 500,
                            message: e.to_string(),
                        },
                    }));
                }
            }
        };

        let resp = match self
            .provider_registry
            .send_raw_json(
                &self.http_client,
                provider_id,
                Some(upstream_api),
                model,
                body_bytes,
                &req.passthrough_headers,
            )
            .await
        {
            Ok(r) => r,
            Err(e) => {
                self.spend_tracker
                    .record_upstream_failure_for(&req.client_name);
                reservation.cancel();
                return Err(Box::new(CloudProxyAttemptFailure {
                    failover_eligible: false,
                    outcome: ProxyExecutionOutcome::ServiceError {
                        status_code: 502,
                        message: e.to_string(),
                    },
                }));
            }
        };

        let status = resp.status();
        if !status.is_success() {
            let status_code = status.as_u16();
            let content_type = resp
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("application/json")
                .to_string();
            let err_bytes = resp.bytes().await.unwrap_or_default().to_vec();
            if status.is_server_error() || status.is_client_error() {
                self.spend_tracker
                    .record_upstream_failure_for(&req.client_name);
            }
            // Zero-cost rollback: failed 4xx/5xx upstream responses must NEVER charge spend.
            reservation.cancel();
            let failover_eligible = is_failover_status(status_code);
            let report = self.spend_tracker.report(&limits);
            let meta = ProxyMetadata {
                tier: tier.as_str().to_string(),
                model: model.to_string(),
                budget_state: report.budget_state.as_str().to_string(),
                spend_today_usd: report.spent_today_usd,
                downshifted,
                dlp_hits: direct_dlp_hits,
                phase: saar_tags.phase.to_string(),
                continuity_lock: saar_tags.continuity_lock.to_string(),
                escalated: saar_tags.escalated,
            };
            let outcome = if err_bytes.is_empty() {
                ProxyExecutionOutcome::ServiceError {
                    status_code: if status.is_server_error() {
                        502
                    } else {
                        status_code
                    },
                    message: format!(
                        "Upstream provider '{}' returned HTTP {}",
                        provider_id, status
                    ),
                }
            } else {
                ProxyExecutionOutcome::Complete {
                    meta,
                    status_code,
                    content_type,
                    body: err_bytes,
                }
            };
            return Err(Box::new(CloudProxyAttemptFailure {
                failover_eligible,
                outcome,
            }));
        }

        if req.stream {
            self.maybe_emit_pacing_change(&limits);
            let report = self.spend_tracker.report(&limits);
            let meta = ProxyMetadata {
                tier: tier.as_str().to_string(),
                model: model.to_string(),
                budget_state: report.budget_state.as_str().to_string(),
                spend_today_usd: report.spent_today_usd,
                downshifted,
                dlp_hits: direct_dlp_hits,
                phase: saar_tags.phase.to_string(),
                continuity_lock: saar_tags.continuity_lock.to_string(),
                escalated: saar_tags.escalated,
            };
            let mode = if is_passthrough {
                ProxySseMode::Passthrough(upstream_api)
            } else {
                match (req.protocol, upstream_api) {
                    (ProxyProtocol::OpenAiChat, ProviderApi::AnthropicMessages) => {
                        ProxySseMode::AnthropicToOpenAi(
                            crate::proxy::protocol::AnthropicToOpenAiSseTranslator::new(
                                model.to_string(),
                            ),
                        )
                    }
                    (ProxyProtocol::AnthropicMessages, ProviderApi::OpenAiCompletions) => {
                        ProxySseMode::OpenAiToAnthropic(
                            crate::proxy::protocol::OpenAiToAnthropicSseTranslator::new(
                                model.to_string(),
                            ),
                        )
                    }
                    (ProxyProtocol::OpenAiResponses, ProviderApi::OpenAiCompletions) => {
                        ProxySseMode::OpenAiChatToResponses(
                            crate::proxy::protocol::OpenAiChatToResponsesSseTranslator::new(
                                model.to_string(),
                            ),
                        )
                    }
                    (ProxyProtocol::OpenAiResponses, ProviderApi::AnthropicMessages) => {
                        ProxySseMode::AnthropicToResponses(
                            crate::proxy::protocol::AnthropicToResponsesSseTranslator::new(
                                model.to_string(),
                            ),
                        )
                    }
                    _ => ProxySseMode::Passthrough(upstream_api),
                }
            };
            return Ok(ProxyExecutionOutcome::Stream {
                meta,
                content_type: "text/event-stream".to_string(),
                stream: Box::pin(RawSseProxyStream::new(
                    resp.bytes_stream(),
                    mode,
                    reservation,
                    self.spend_tracker.clone(),
                    self.event_bus.clone(),
                    limits,
                    self.last_pacing.clone(),
                    stream_saar,
                )),
            });
        }

        // Non-streaming 2xx response
        let raw_bytes = match resp.bytes().await {
            Ok(b) => b.to_vec(),
            Err(e) => {
                self.spend_tracker.record_upstream_failure();
                reservation.cancel();
                return Err(Box::new(CloudProxyAttemptFailure {
                    failover_eligible: false,
                    outcome: ProxyExecutionOutcome::ServiceError {
                        status_code: 502,
                        message: format!("Failed reading upstream response: {e}"),
                    },
                }));
            }
        };

        let parsed_json: serde_json::Value = serde_json::from_slice(&raw_bytes).unwrap_or_default();
        let usage = match upstream_api {
            ProviderApi::OpenAiCompletions => extract_openai_chat_usage(&parsed_json),
            ProviderApi::OpenAiResponses => extract_openai_responses_usage(&parsed_json),
            ProviderApi::AnthropicMessages => extract_anthropic_usage(&parsed_json),
            _ => None,
        }
        .unwrap_or(TokenUsage::default());

        self.spend_tracker.record_upstream_success();
        let _ = reservation.reconcile_usage(usage);
        self.maybe_emit_pacing_change(&limits);
        let report = self.spend_tracker.report(&limits);
        let meta = ProxyMetadata {
            tier: tier.as_str().to_string(),
            model: model.to_string(),
            budget_state: report.budget_state.as_str().to_string(),
            spend_today_usd: report.spent_today_usd,
            downshifted,
            dlp_hits: direct_dlp_hits,
            phase: saar_tags.phase.to_string(),
            continuity_lock: saar_tags.continuity_lock.to_string(),
            escalated: saar_tags.escalated,
        };

        let out_bytes = if is_passthrough {
            raw_bytes
        } else {
            let translated = match (req.protocol, upstream_api) {
                (ProxyProtocol::OpenAiChat, ProviderApi::AnthropicMessages) => {
                    anthropic_to_openai_chat_response(&parsed_json, model)
                }
                (ProxyProtocol::AnthropicMessages, ProviderApi::OpenAiCompletions) => {
                    openai_chat_to_anthropic_response(&parsed_json, model)
                }
                (ProxyProtocol::OpenAiResponses, ProviderApi::OpenAiCompletions) => {
                    openai_chat_to_responses_response(&parsed_json, model)
                }
                (ProxyProtocol::OpenAiResponses, ProviderApi::AnthropicMessages) => {
                    let chat = anthropic_to_openai_chat_response(&parsed_json, model);
                    openai_chat_to_responses_response(&chat, model)
                }
                _ => text_to_protocol_response(req.protocol, "", model, usage),
            };
            serde_json::to_vec(&translated).unwrap_or(raw_bytes)
        };

        Ok(ProxyExecutionOutcome::Complete {
            meta,
            status_code: 200,
            content_type: "application/json".to_string(),
            body: out_bytes,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_local_proxy_request(
        &self,
        req: crate::proxy::ProxyRequest,
        downshifted: bool,
        dlp_hits: usize,
        est_prompt: u64,
        limits: &spend::SpendLimits,
        saar_tags: SaarOutcomeTags,
        stream_saar: SaarStreamRecorder,
    ) -> crate::proxy::ProxyExecutionOutcome {
        use crate::proxy::ClientMode;

        let Some(backend) = self.active_local else {
            return crate::proxy::ProxyExecutionOutcome::ServiceError {
                status_code: 503,
                message: "Local LLM is not available".to_string(),
            };
        };

        let priority = match req.client_mode {
            ClientMode::Interactive => InferencePriority::Interactive,
            ClientMode::Unattended => InferencePriority::Background,
        };
        let permit = self.local_gpu_queue.acquire(priority).await;

        let model = self.config.local_model.clone();
        let url = match backend {
            ActiveLocalBackend::LlamaCpp => {
                openai_compat_chat_completions_url(&self.config.llama_cpp_url)
            }
            ActiveLocalBackend::Ollama => format!(
                "{}/v1/chat/completions",
                self.config.ollama_url.trim_end_matches('/')
            ),
        };
        let label = format!("Local backend ({})", backend.as_str());

        self.execute_openai_compat_proxy_request(
            req,
            spend::ModelTier::Local,
            &url,
            &model,
            &label,
            downshifted,
            dlp_hits,
            est_prompt,
            limits,
            Some(permit),
            saar_tags,
            stream_saar,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_peer_local_proxy_request(
        &self,
        req: crate::proxy::ProxyRequest,
        downshifted: bool,
        dlp_hits: usize,
        est_prompt: u64,
        limits: &spend::SpendLimits,
        saar_tags: SaarOutcomeTags,
        stream_saar: SaarStreamRecorder,
    ) -> crate::proxy::ProxyExecutionOutcome {
        let Some((base_url, model)) = self.resolve_peer_local_target(Some(&req.requested_model))
        else {
            return crate::proxy::ProxyExecutionOutcome::ServiceError {
                status_code: 503,
                message: "PeerLocal endpoint is not configured".to_string(),
            };
        };

        let url = openai_compat_chat_completions_url(&base_url);

        self.execute_openai_compat_proxy_request(
            req,
            spend::ModelTier::PeerLocal,
            &url,
            &model,
            "PeerLocal backend",
            downshifted,
            dlp_hits,
            est_prompt,
            limits,
            None,
            saar_tags,
            stream_saar,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_openai_compat_proxy_request(
        &self,
        req: crate::proxy::ProxyRequest,
        tier: spend::ModelTier,
        url: &str,
        model: &str,
        backend_label: &str,
        downshifted: bool,
        dlp_hits: usize,
        est_prompt: u64,
        limits: &spend::SpendLimits,
        permit: Option<LocalGpuPermit>,
        saar_tags: SaarOutcomeTags,
        stream_saar: SaarStreamRecorder,
    ) -> crate::proxy::ProxyExecutionOutcome {
        use crate::proxy::protocol::{
            anthropic_to_openai_chat_request, extract_openai_chat_usage,
            openai_chat_to_anthropic_response, openai_chat_to_responses_response,
            prepare_passthrough_body, responses_to_openai_chat_request, ProxyProtocol,
        };
        use crate::proxy::{ProxyExecutionOutcome, ProxyMetadata};

        let _held_permit = permit;
        let report = self.spend_tracker.report(limits);
        let model = model.to_string();
        let meta = ProxyMetadata {
            tier: tier.as_str().to_string(),
            model: model.clone(),
            budget_state: report.budget_state.as_str().to_string(),
            spend_today_usd: report.spent_today_usd,
            downshifted,
            dlp_hits,
            phase: saar_tags.phase.to_string(),
            continuity_lock: saar_tags.continuity_lock.to_string(),
            escalated: saar_tags.escalated,
        };

        let body_bytes = match req.protocol {
            ProxyProtocol::OpenAiChat => {
                match prepare_passthrough_body(
                    ProxyProtocol::OpenAiChat,
                    &req.raw_payload,
                    &model,
                    req.stream,
                ) {
                    Ok(b) => b,
                    Err(e) => {
                        return ProxyExecutionOutcome::ServiceError {
                            status_code: 400,
                            message: e.to_string(),
                        }
                    }
                }
            }
            ProxyProtocol::OpenAiResponses => {
                let converted =
                    responses_to_openai_chat_request(&req.raw_payload, &model, req.stream);
                serde_json::to_vec(&converted).unwrap_or_default()
            }
            ProxyProtocol::AnthropicMessages => {
                let converted =
                    anthropic_to_openai_chat_request(&req.raw_payload, &model, req.stream);
                serde_json::to_vec(&converted).unwrap_or_default()
            }
        };

        let resp = match self
            .http_client
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body_bytes)
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => {
                return ProxyExecutionOutcome::ServiceError {
                    status_code: 502,
                    message: format!("{backend_label} request failed: {e}"),
                };
            }
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().await.unwrap_or_default();
            return ProxyExecutionOutcome::ServiceError {
                status_code: 502,
                message: format!("{backend_label} returned {status}: {err_text}"),
            };
        }

        if req.stream {
            let mode = match req.protocol {
                ProxyProtocol::OpenAiChat => {
                    ProxySseMode::Passthrough(providers::ProviderApi::OpenAiCompletions)
                }
                ProxyProtocol::AnthropicMessages => ProxySseMode::OpenAiToAnthropic(
                    crate::proxy::protocol::OpenAiToAnthropicSseTranslator::new(model),
                ),
                ProxyProtocol::OpenAiResponses => ProxySseMode::OpenAiChatToResponses(
                    crate::proxy::protocol::OpenAiChatToResponsesSseTranslator::new(model),
                ),
            };
            return ProxyExecutionOutcome::Stream {
                meta,
                content_type: "text/event-stream".to_string(),
                stream: Box::pin(LocalRawSseProxyStream::new(
                    resp.bytes_stream(),
                    mode,
                    self.spend_tracker.clone(),
                    tier,
                    req.client_name,
                    est_prompt,
                    _held_permit,
                    stream_saar,
                )),
            };
        }

        let raw_bytes = match resp.bytes().await {
            Ok(b) => b.to_vec(),
            Err(e) => {
                return ProxyExecutionOutcome::ServiceError {
                    status_code: 502,
                    message: format!("Failed reading {backend_label} response: {e}"),
                };
            }
        };
        let parsed: serde_json::Value = serde_json::from_slice(&raw_bytes).unwrap_or_default();
        let est_comp = extract_openai_chat_usage(&parsed)
            .map(|u| u.output_tokens)
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                let text = parsed["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or("");
                (router::estimate_tokens(text) as u64).max(1)
            });
        let _ = self
            .spend_tracker
            .record_zero_cost_call_for_client(tier, &req.client_name, est_prompt, est_comp)
            .await;

        let out_bytes = match req.protocol {
            ProxyProtocol::OpenAiChat => raw_bytes,
            ProxyProtocol::AnthropicMessages => {
                serde_json::to_vec(&openai_chat_to_anthropic_response(&parsed, &model))
                    .unwrap_or(raw_bytes)
            }
            ProxyProtocol::OpenAiResponses => {
                serde_json::to_vec(&openai_chat_to_responses_response(&parsed, &model))
                    .unwrap_or(raw_bytes)
            }
        };

        ProxyExecutionOutcome::Complete {
            meta,
            status_code: 200,
            content_type: "application/json".to_string(),
            body: out_bytes,
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_fallback_cloud_proxy(
        &self,
        provider_id: &str,
        model: &str,
        tier: spend::ModelTier,
        downshifted: bool,
        dlp_hits: usize,
        protocol: crate::proxy::ProxyProtocol,
        stream: bool,
        prompt: &str,
        reservation: spend::SpendReservation,
        limits: spend::SpendLimits,
        saar_tags: SaarOutcomeTags,
    ) -> std::result::Result<crate::proxy::ProxyExecutionOutcome, Box<CloudProxyAttemptFailure>>
    {
        use crate::proxy::protocol::text_to_protocol_response;
        use crate::proxy::{ProxyExecutionOutcome, ProxyMetadata};

        if stream {
            match self
                .provider_registry
                .generate_stream_with_usage(&self.http_client, provider_id, model, prompt)
                .await
            {
                Ok(chunk_stream) => {
                    self.maybe_emit_pacing_change(&limits);
                    let report = self.spend_tracker.report(&limits);
                    let meta = ProxyMetadata {
                        tier: tier.as_str().to_string(),
                        model: model.to_string(),
                        budget_state: report.budget_state.as_str().to_string(),
                        spend_today_usd: report.spent_today_usd,
                        downshifted,
                        dlp_hits,
                        phase: saar_tags.phase.to_string(),
                        continuity_lock: saar_tags.continuity_lock.to_string(),
                        escalated: saar_tags.escalated,
                    };
                    Ok(ProxyExecutionOutcome::Stream {
                        meta,
                        content_type: "text/event-stream".to_string(),
                        stream: Box::pin(FallbackAccountedProxyStream::new(
                            chunk_stream,
                            protocol,
                            model.to_string(),
                            reservation,
                            self.spend_tracker.clone(),
                            self.event_bus.clone(),
                            limits,
                            self.last_pacing.clone(),
                        )),
                    })
                }
                Err(e) => Err(self.classify_fallback_cloud_error(e, reservation)),
            }
        } else {
            match self
                .provider_registry
                .generate(&self.http_client, provider_id, model, prompt)
                .await
            {
                Ok(out) => {
                    self.spend_tracker.record_upstream_success();
                    let _ = reservation.reconcile(out.prompt_tokens, out.completion_tokens);
                    self.maybe_emit_pacing_change(&limits);
                    let report = self.spend_tracker.report(&limits);
                    let meta = ProxyMetadata {
                        tier: tier.as_str().to_string(),
                        model: model.to_string(),
                        budget_state: report.budget_state.as_str().to_string(),
                        spend_today_usd: report.spent_today_usd,
                        downshifted,
                        dlp_hits,
                        phase: saar_tags.phase.to_string(),
                        continuity_lock: saar_tags.continuity_lock.to_string(),
                        escalated: saar_tags.escalated,
                    };
                    let body = serde_json::to_vec(&text_to_protocol_response(
                        protocol,
                        &out.text,
                        model,
                        spend::TokenUsage {
                            input_tokens: out.prompt_tokens,
                            output_tokens: out.completion_tokens,
                            cache_read_tokens: 0,
                            cache_creation_tokens: 0,
                        },
                    ))
                    .unwrap_or_default();
                    Ok(ProxyExecutionOutcome::Complete {
                        meta,
                        status_code: 200,
                        content_type: "application/json".to_string(),
                        body,
                    })
                }
                Err(e) => Err(self.classify_fallback_cloud_error(e, reservation)),
            }
        }
    }

    fn classify_fallback_cloud_error(
        &self,
        err: anyhow::Error,
        reservation: spend::SpendReservation,
    ) -> Box<CloudProxyAttemptFailure> {
        use crate::proxy::ProxyExecutionOutcome;

        reservation.cancel();
        if let Some(http_err) = err.downcast_ref::<providers::UpstreamHttpError>() {
            let code = http_err.status.as_u16();
            if http_err.status.is_server_error() || code == 429 {
                self.spend_tracker.record_upstream_failure();
            }
            return Box::new(CloudProxyAttemptFailure {
                failover_eligible: is_failover_status(code),
                outcome: ProxyExecutionOutcome::ServiceError {
                    status_code: if http_err.status.is_server_error() {
                        502
                    } else {
                        code
                    },
                    message: http_err.to_string(),
                },
            });
        }
        self.spend_tracker.record_upstream_failure();
        Box::new(CloudProxyAttemptFailure {
            failover_eligible: false,
            outcome: ProxyExecutionOutcome::ServiceError {
                status_code: 502,
                message: err.to_string(),
            },
        })
    }

    /// Process with tools using a specific provider
    pub async fn process_with_tools_provider(
        &self,
        input: &str,
        context: &Context,
        mcp_manager: &McpManager,
        provider: crate::ipc::LlmProvider,
    ) -> Result<String> {
        let tools_prompt = mcp_manager.get_tools_prompt().await;

        if tools_prompt.is_empty() {
            return self
                .generate_with_provider(&self.build_basic_prompt(input, context), provider)
                .await;
        }

        let history = Self::format_history(context);

        let prompt = format!(
            r#"You are Mycel OS. You ARE the operating system.

{tools_prompt}

RULES:
- TERSE responses only.
- Use tools when helpful for the task.
- For simple questions, just respond directly.
- After getting tool results, provide a final response.

cwd: {cwd}{history}
user: {input}

Reply:"#,
            tools_prompt = tools_prompt,
            cwd = context.working_directory,
            history = history,
            input = input
        );

        let response = self.generate_with_provider(&prompt, provider).await?;
        let parsed = mcp::parse_tool_calls(&response);

        if !parsed.has_tool_calls() {
            return Ok(strip_markdown_formatting(&response));
        }

        // Built-in shell execution: route to the runtime's policy-gated
        // executor via the #!exec marker instead of running ungated here.
        if let Some(call) = parsed.tool_calls.iter().find(|c| c.name == "shell_execute") {
            if let Some(cmd) = call.arguments.get("command").and_then(|v| v.as_str()) {
                return Ok(format!("#!exec\n{}", cmd));
            }
        }

        // Process tool calls
        let mut tool_results = Vec::new();
        for call in &parsed.tool_calls {
            if mcp_manager.requires_confirmation(&call.name).await {
                tool_results.push(format!("Tool '{}' requires user confirmation.", call.name));
            } else {
                match mcp_manager.process_tool_call(call).await {
                    Ok(result) => tool_results.push(result),
                    Err(e) => tool_results.push(format!("Tool error: {}", e)),
                }
            }
        }

        // Continuation prompt
        let continuation_prompt = format!(
            r#"Previous context:
User asked: {}
You responded: {}

Tool results:
{}

Provide a concise final response based on these tool results."#,
            input,
            parsed.prefix_text.trim(),
            tool_results.join("\n\n")
        );

        let final_response = self
            .generate_with_provider(&continuation_prompt, provider)
            .await?;
        Ok(strip_markdown_formatting(&final_response))
    }

    /// Check if local LLM is available
    pub fn is_local_available(&self) -> bool {
        self.active_local.is_some()
    }

    /// Check if a PeerLocal (`mesh-llm` / remote GPU or active mesh lease) endpoint is available.
    pub fn has_peer_local(&self) -> bool {
        self.resolve_peer_local_target(None).is_some()
    }

    /// Name of the active local LLM backend, if any (`"ollama"` or `"llama-cpp"`).
    pub fn active_local_backend(&self) -> Option<&'static str> {
        self.active_local.map(ActiveLocalBackend::as_str)
    }

    /// Whether an upstream enterprise gateway client is enabled.
    pub fn has_upstream_gateway(&self) -> bool {
        self.upstream_gateway
            .as_ref()
            .is_some_and(|gw| gw.is_enabled())
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_upstream_gateway_proxy_request(
        &self,
        gw: &crate::proxy::gateway::UpstreamGatewayClient,
        req: crate::proxy::ProxyRequest,
        tier: spend::ModelTier,
        model: &str,
        downshifted: bool,
        dlp_hits: usize,
        est_prompt: u64,
        reservation: spend::SpendReservation,
        limits: &spend::SpendLimits,
        saar_tags: SaarOutcomeTags,
        saar_decision: saar::SaarDecision,
    ) -> crate::proxy::ProxyExecutionOutcome {
        let body = match crate::proxy::protocol::prepare_passthrough_body(
            req.protocol,
            &req.raw_payload,
            model,
            req.stream,
        ) {
            Ok(b) => b,
            Err(e) => {
                reservation.cancel();
                return crate::proxy::ProxyExecutionOutcome::ServiceError {
                    status_code: 400,
                    message: format!("Failed to serialize gateway request payload: {e}"),
                };
            }
        };

        let extra_headers =
            (!req.passthrough_headers.is_empty()).then_some(&req.passthrough_headers);
        let resp = match gw.forward_bytes(req.protocol, body, extra_headers).await {
            Ok(r) => r,
            Err(e) => {
                reservation.cancel();
                return crate::proxy::ProxyExecutionOutcome::ServiceError {
                    status_code: 502,
                    message: format!("Upstream gateway request failed: {e}"),
                };
            }
        };

        let status = resp.status().as_u16();
        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("application/json")
            .to_string();

        if status >= 400 {
            let err_body = resp.text().await.unwrap_or_default();
            reservation.cancel();
            return crate::proxy::ProxyExecutionOutcome::ServiceError {
                status_code: status,
                message: if err_body.trim().is_empty() {
                    format!("Upstream gateway returned HTTP {status}")
                } else {
                    err_body
                },
            };
        }

        if req.stream {
            let gw_api = match req.protocol {
                crate::proxy::ProxyProtocol::OpenAiChat => {
                    providers::ProviderApi::OpenAiCompletions
                }
                crate::proxy::ProxyProtocol::OpenAiResponses => {
                    providers::ProviderApi::OpenAiResponses
                }
                crate::proxy::ProxyProtocol::AnthropicMessages => {
                    providers::ProviderApi::AnthropicMessages
                }
            };
            let pacing = self.spend_tracker.pacing_state(limits);
            let spend_today_usd = self.spend_tracker.report(limits).spent_today_usd;
            let saar_recorder = SaarStreamRecorder::new(
                self.saar_router.clone(),
                req.client_name.clone(),
                req.protocol,
                saar_decision,
                tier,
                "gateway".to_string(),
                model.to_string(),
                est_prompt as usize,
            );
            let stream_ct = if content_type.to_ascii_lowercase().contains("event-stream") {
                content_type
            } else {
                "text/event-stream; charset=utf-8".to_string()
            };
            let sse_stream = RawSseProxyStream::new(
                resp.bytes_stream(),
                ProxySseMode::Passthrough(gw_api),
                reservation,
                self.spend_tracker.clone(),
                self.event_bus.clone(),
                limits.clone(),
                Arc::clone(&self.last_pacing),
                saar_recorder,
            );
            return crate::proxy::ProxyExecutionOutcome::Stream {
                content_type: stream_ct,
                stream: Box::pin(sse_stream),
                meta: crate::proxy::ProxyMetadata {
                    tier: tier.as_str().to_string(),
                    model: model.to_string(),
                    budget_state: pacing.as_str().to_string(),
                    spend_today_usd,
                    downshifted,
                    dlp_hits,
                    phase: saar_tags.phase.to_string(),
                    continuity_lock: saar_tags.continuity_lock.to_string(),
                    escalated: saar_tags.escalated,
                },
            };
        }

        let raw_bytes = match resp.bytes().await {
            Ok(b) => b.to_vec(),
            Err(e) => {
                reservation.cancel();
                return crate::proxy::ProxyExecutionOutcome::ServiceError {
                    status_code: 502,
                    message: format!("Failed reading upstream gateway response: {e}"),
                };
            }
        };

        let (prompt_tok, comp_tok, cached_tok) =
            serde_json::from_slice::<serde_json::Value>(&raw_bytes)
                .ok()
                .map(|v| {
                    let u = v.get("usage");
                    let p = u
                        .and_then(|x| x.get("prompt_tokens").or_else(|| x.get("input_tokens")))
                        .and_then(|x| x.as_u64())
                        .unwrap_or(est_prompt);
                    let c = u
                        .and_then(|x| {
                            x.get("completion_tokens")
                                .or_else(|| x.get("output_tokens"))
                        })
                        .and_then(|x| x.as_u64())
                        .unwrap_or(0);
                    let cached = u
                        .and_then(|x| x.get("prompt_tokens_details"))
                        .and_then(|d| d.get("cached_tokens"))
                        .and_then(|x| x.as_u64())
                        .unwrap_or(0);
                    (p, c, cached)
                })
                .unwrap_or((est_prompt, 0, 0));

        let _ = reservation.reconcile_usage(spend::TokenUsage {
            input_tokens: prompt_tok,
            output_tokens: comp_tok,
            cache_read_tokens: cached_tok,
            cache_creation_tokens: 0,
        });
        let pacing = self.spend_tracker.pacing_state(limits);
        let spend_today_usd = self.spend_tracker.report(limits).spent_today_usd;

        crate::proxy::ProxyExecutionOutcome::Complete {
            status_code: status,
            content_type,
            body: raw_bytes,
            meta: crate::proxy::ProxyMetadata {
                tier: tier.as_str().to_string(),
                model: model.to_string(),
                budget_state: pacing.as_str().to_string(),
                spend_today_usd,
                downshifted,
                dlp_hits,
                phase: saar_tags.phase.to_string(),
                continuity_lock: saar_tags.continuity_lock.to_string(),
                escalated: saar_tags.escalated,
            },
        }
    }

    /// Check if cloud API is available (direct provider key or configured upstream gateway).
    async fn has_cloud_api(&self) -> bool {
        self.active_cloud.read().await.is_some() || self.has_upstream_gateway()
    }
}

#[derive(Clone, Copy)]
struct SaarOutcomeTags {
    phase: &'static str,
    continuity_lock: &'static str,
    escalated: bool,
}

struct CloudProxyAttemptFailure {
    failover_eligible: bool,
    outcome: crate::proxy::ProxyExecutionOutcome,
}

fn is_failover_status(status_code: u16) -> bool {
    status_code == 404 || status_code == 429 || (500..=599).contains(&status_code)
}

fn openai_compat_chat_completions_url(base_url: &str) -> String {
    let trimmed = base_url.trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_string()
    } else {
        format!("{}/chat/completions", trimmed)
    }
}

struct PermittedTextStream {
    inner: Pin<Box<dyn Stream<Item = Result<String>> + Send>>,
    _permit: LocalGpuPermit,
}

impl Stream for PermittedTextStream {
    type Item = Result<String>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        self.inner.as_mut().poll_next(cx)
    }
}

fn extract_llama_cpp_sse_delta(data: &str) -> Option<String> {
    let val: serde_json::Value = serde_json::from_str(data).ok()?;
    val.get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c0| c0.get("delta"))
        .and_then(|d| d.get("content"))
        .and_then(|t| t.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OllamaProbeStatus {
    Available,
    NoModels,
    Unreachable,
}

#[derive(Deserialize)]
struct OllamaTagsResponse {
    #[serde(default)]
    models: Vec<OllamaTagEntry>,
}

#[derive(Deserialize)]
struct OllamaTagEntry {
    #[serde(default)]
    name: String,
}

fn ollama_model_matches(installed: &str, configured: &str) -> bool {
    let inst = installed.trim();
    let conf = configured.trim();
    if inst.is_empty() || conf.is_empty() {
        return false;
    }
    inst == conf
        || inst.strip_suffix(":latest") == Some(conf)
        || conf.strip_suffix(":latest") == Some(inst)
}

// Request/Response types for Ollama
#[derive(Serialize)]
struct OllamaRequest {
    model: String,
    prompt: String,
    stream: bool,
    /// Disable qwen3-style "thinking" mode. Mycel is an OS assistant that
    /// needs direct, responsive answers — thinking burns the entire token
    /// budget on reasoning and can stall CPU inference for minutes.
    think: bool,
    options: OllamaOptions,
}

#[derive(Serialize)]
struct OllamaOptions {
    /// Cap generated tokens to prevent runaway responses on local models.
    num_predict: u32,
}

#[derive(Deserialize)]
struct OllamaResponse {
    #[serde(default)]
    response: Option<String>,
    #[serde(default)]
    error: Option<String>,
}

// Intent parsing response
#[derive(Deserialize)]
struct IntentResponse {
    action: String,
    action_type: String,
    confidence: f32,
    #[serde(default)]
    parameters: serde_json::Value,
    #[serde(default)]
    requires_cloud: bool,
}

/// UI specification for surface generation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiSpec {
    #[serde(rename = "type")]
    pub ui_type: String,
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub content: String,
    pub interactive: bool,
    #[serde(default)]
    pub data_bindings: Vec<String>,
}

fn emit_pacing_if_changed(
    tracker: &SpendTracker,
    event_bus: &Option<tokio::sync::broadcast::Sender<crate::events::SystemEvent>>,
    last_pacing: &std::sync::Mutex<Option<spend::BudgetPacingState>>,
    limits: &spend::SpendLimits,
) {
    let report = tracker.report(limits);
    let mut guard = last_pacing
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let changed = match *guard {
        Some(prev) => prev != report.budget_state,
        None => report.budget_state != spend::BudgetPacingState::Normal,
    };
    if changed {
        *guard = Some(report.budget_state);
        if let Some(bus) = event_bus {
            let _ = bus.send(crate::events::SystemEvent::BudgetPacingChanged {
                state: report.budget_state.as_str().to_string(),
                spent_today_usd: report.spent_today_usd,
                target_usd: limits.soft_target_daily_usd,
            });
        }
    }
}

struct AccountedInner {
    inner: Pin<Box<dyn Stream<Item = Result<providers::ProviderStreamChunk>> + Send>>,
    reservation: Option<spend::SpendReservation>,
    tracker: SpendTracker,
    event_bus: Option<tokio::sync::broadcast::Sender<crate::events::SystemEvent>>,
    limits: spend::SpendLimits,
    last_pacing: Arc<std::sync::Mutex<Option<spend::BudgetPacingState>>>,
    usage: Option<(u64, u64)>,
}

impl AccountedInner {
    fn reconcile_on_end(&mut self) -> (u64, u64) {
        let (prompt, completion) = self.usage.unwrap_or((0, 0));
        if let Some(res) = self.reservation.take() {
            self.tracker.record_upstream_success();
            let _ = res.reconcile(prompt, completion);
            emit_pacing_if_changed(
                &self.tracker,
                &self.event_bus,
                &self.last_pacing,
                &self.limits,
            );
        }
        (prompt, completion)
    }

    fn abort_on_error(&mut self) {
        self.tracker.record_upstream_failure();
        let _ = self.reservation.take();
    }
}

struct AccountedStream(AccountedInner);

impl AccountedStream {
    fn new(
        inner: Pin<Box<dyn Stream<Item = Result<providers::ProviderStreamChunk>> + Send>>,
        reservation: spend::SpendReservation,
        tracker: SpendTracker,
        event_bus: Option<tokio::sync::broadcast::Sender<crate::events::SystemEvent>>,
        limits: spend::SpendLimits,
        last_pacing: Arc<std::sync::Mutex<Option<spend::BudgetPacingState>>>,
    ) -> Self {
        Self(AccountedInner {
            inner,
            reservation: Some(reservation),
            tracker,
            event_bus,
            limits,
            last_pacing,
            usage: None,
        })
    }
}

impl Stream for AccountedStream {
    type Item = Result<String>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        use providers::ProviderStreamChunk;
        use std::task::Poll;

        loop {
            match self.0.inner.as_mut().poll_next(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Some(Ok(ProviderStreamChunk::Delta(text)))) => {
                    return Poll::Ready(Some(Ok(text)));
                }
                Poll::Ready(Some(Ok(ProviderStreamChunk::Usage {
                    prompt_tokens,
                    completion_tokens,
                }))) => {
                    self.0.usage = Some((prompt_tokens, completion_tokens));
                }
                Poll::Ready(Some(Err(e))) => {
                    self.0.abort_on_error();
                    return Poll::Ready(Some(Err(e)));
                }
                Poll::Ready(None) => {
                    self.0.reconcile_on_end();
                    return Poll::Ready(None);
                }
            }
        }
    }
}

struct SaarStreamRecorder {
    saar_router: saar::SaarRouter,
    client_name: String,
    protocol: crate::proxy::ProxyProtocol,
    decision: saar::SaarDecision,
    tier: spend::ModelTier,
    provider: String,
    model: String,
    est_input_tokens: usize,
    started_at: std::time::Instant,
    first_chunk_at: Option<std::time::Instant>,
    captured_response_id: Option<String>,
    recorded: bool,
}

impl SaarStreamRecorder {
    #[allow(clippy::too_many_arguments)]
    fn new(
        saar_router: saar::SaarRouter,
        client_name: String,
        protocol: crate::proxy::ProxyProtocol,
        decision: saar::SaarDecision,
        tier: spend::ModelTier,
        provider: String,
        model: String,
        est_input_tokens: usize,
    ) -> Self {
        Self {
            saar_router,
            client_name,
            protocol,
            decision,
            tier,
            provider,
            model,
            est_input_tokens,
            started_at: std::time::Instant::now(),
            first_chunk_at: None,
            captured_response_id: None,
            recorded: false,
        }
    }

    fn observe_emitted_chunk(&mut self, chunk: &[u8]) {
        if self.first_chunk_at.is_none() && !chunk.is_empty() {
            self.first_chunk_at = Some(std::time::Instant::now());
        }
        if self.protocol != crate::proxy::ProxyProtocol::OpenAiResponses
            || self.captured_response_id.is_some()
        {
            return;
        }
        let Ok(text) = std::str::from_utf8(chunk) else {
            return;
        };
        for line in text.lines() {
            if let Some(data) = line.strip_prefix("data:") {
                let trimmed = data.trim();
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) {
                    if let Some(rid) = v
                        .pointer("/response/id")
                        .or_else(|| v.get("id"))
                        .and_then(|s| s.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        self.captured_response_id = Some(rid.to_string());
                        return;
                    }
                }
            }
        }
    }

    fn record_success(&mut self, cost_usd: f64) {
        if self.recorded {
            return;
        }
        self.recorded = true;
        let latency_ms = self.started_at.elapsed().as_millis() as u64;
        let ttft_ms = self
            .first_chunk_at
            .map(|t| t.saturating_duration_since(self.started_at).as_millis() as u64)
            .unwrap_or(latency_ms);
        self.saar_router.record_outcome_with_telemetry(
            &self.client_name,
            &self.decision,
            self.tier,
            &self.provider,
            &self.model,
            self.est_input_tokens,
            self.captured_response_id.as_deref(),
            false,
            cost_usd,
            Some(saar::BanditTelemetry {
                ttft_ms: Some(ttft_ms),
                latency_ms: Some(latency_ms),
                tokens_per_sec: None,
            }),
        );
    }

    fn record_error(&mut self) {
        if self.recorded {
            return;
        }
        self.recorded = true;
        let latency_ms = self.started_at.elapsed().as_millis() as u64;
        self.saar_router.record_outcome_with_telemetry(
            &self.client_name,
            &self.decision,
            self.tier,
            &self.provider,
            &self.model,
            self.est_input_tokens,
            None,
            true,
            0.0,
            Some(saar::BanditTelemetry {
                ttft_ms: None,
                latency_ms: Some(latency_ms),
                tokens_per_sec: None,
            }),
        );
    }
}

enum ProxySseMode {
    Passthrough(providers::ProviderApi),
    AnthropicToOpenAi(crate::proxy::protocol::AnthropicToOpenAiSseTranslator),
    OpenAiToAnthropic(crate::proxy::protocol::OpenAiToAnthropicSseTranslator),
    OpenAiChatToResponses(crate::proxy::protocol::OpenAiChatToResponsesSseTranslator),
    AnthropicToResponses(crate::proxy::protocol::AnthropicToResponsesSseTranslator),
}

impl ProxySseMode {
    fn process_line(&mut self, line_bytes: &[u8], usage: &mut spend::TokenUsage) -> Vec<Vec<u8>> {
        let line_str = String::from_utf8_lossy(line_bytes);
        let trimmed = line_str.trim_end_matches(['\r', '\n']);

        match self {
            ProxySseMode::Passthrough(api) => {
                if let Some(data) = trimmed.strip_prefix("data:") {
                    crate::proxy::protocol::tap_sse_usage(*api, data.trim_start(), usage);
                }
                vec![line_bytes.to_vec()]
            }
            ProxySseMode::AnthropicToOpenAi(t) => {
                if let Some(data) = trimmed.strip_prefix("data:") {
                    let out = t.process_data_line(data.trim_start());
                    *usage = t.usage();
                    out
                } else {
                    Vec::new()
                }
            }
            ProxySseMode::OpenAiToAnthropic(t) => {
                if let Some(data) = trimmed.strip_prefix("data:") {
                    let out = t.process_data_line(data.trim_start());
                    *usage = t.usage();
                    out
                } else {
                    Vec::new()
                }
            }
            ProxySseMode::OpenAiChatToResponses(t) => {
                if let Some(data) = trimmed.strip_prefix("data:") {
                    let out = t.process_data_line(data.trim_start());
                    *usage = t.usage();
                    out
                } else {
                    Vec::new()
                }
            }
            ProxySseMode::AnthropicToResponses(t) => {
                if let Some(data) = trimmed.strip_prefix("data:") {
                    let out = t.process_data_line(data.trim_start());
                    *usage = t.usage();
                    out
                } else {
                    Vec::new()
                }
            }
        }
    }

    fn finish(&mut self, usage: &mut spend::TokenUsage) -> Vec<Vec<u8>> {
        match self {
            ProxySseMode::Passthrough(_) => Vec::new(),
            ProxySseMode::AnthropicToOpenAi(t) => {
                let out = t.finish();
                *usage = t.usage();
                out
            }
            ProxySseMode::OpenAiToAnthropic(t) => {
                let out = t.finish();
                *usage = t.usage();
                out
            }
            ProxySseMode::OpenAiChatToResponses(t) => {
                let out = t.finish();
                *usage = t.usage();
                out
            }
            ProxySseMode::AnthropicToResponses(t) => {
                let out = t.finish();
                *usage = t.usage();
                out
            }
        }
    }
}

struct RawSseProxyStream<S> {
    inner: S,
    buf: Vec<u8>,
    pending: std::collections::VecDeque<Vec<u8>>,
    mode: ProxySseMode,
    usage: spend::TokenUsage,
    reservation: Option<spend::SpendReservation>,
    tracker: SpendTracker,
    event_bus: Option<tokio::sync::broadcast::Sender<crate::events::SystemEvent>>,
    limits: spend::SpendLimits,
    last_pacing: Arc<std::sync::Mutex<Option<spend::BudgetPacingState>>>,
    saar: SaarStreamRecorder,
    done: bool,
}

impl<S> RawSseProxyStream<S> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        inner: S,
        mode: ProxySseMode,
        reservation: spend::SpendReservation,
        tracker: SpendTracker,
        event_bus: Option<tokio::sync::broadcast::Sender<crate::events::SystemEvent>>,
        limits: spend::SpendLimits,
        last_pacing: Arc<std::sync::Mutex<Option<spend::BudgetPacingState>>>,
        saar: SaarStreamRecorder,
    ) -> Self {
        Self {
            inner,
            buf: Vec::new(),
            pending: std::collections::VecDeque::new(),
            mode,
            usage: spend::TokenUsage::default(),
            reservation: Some(reservation),
            tracker,
            event_bus,
            limits,
            last_pacing,
            saar,
            done: false,
        }
    }

    fn reconcile_on_end(&mut self) {
        if let Some(res) = self.reservation.take() {
            self.tracker
                .record_upstream_success_for(&self.limits.client_scope);
            let actual_cost = res.reconcile_usage(self.usage).unwrap_or(0.0);
            self.saar.record_success(actual_cost);
            emit_pacing_if_changed(
                &self.tracker,
                &self.event_bus,
                &self.last_pacing,
                &self.limits,
            );
        }
    }

    fn abort_on_error(&mut self) {
        self.tracker
            .record_upstream_failure_for(&self.limits.client_scope);
        self.saar.record_error();
        let _ = self.reservation.take();
    }
}

impl<S> Drop for RawSseProxyStream<S> {
    fn drop(&mut self) {
        if !self.saar.recorded {
            self.saar.record_error();
        }
    }
}

impl<S, B> Stream for RawSseProxyStream<S>
where
    B: AsRef<[u8]>,
    S: Stream<Item = std::result::Result<B, reqwest::Error>> + Unpin,
{
    type Item = Result<Vec<u8>>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        use std::task::Poll;

        let this = &mut *self;
        loop {
            if let Some(chunk) = this.pending.pop_front() {
                this.saar.observe_emitted_chunk(&chunk);
                return Poll::Ready(Some(Ok(chunk)));
            }
            if this.done {
                return Poll::Ready(None);
            }

            while let Some(pos) = this.buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = this.buf.drain(..=pos).collect();
                for out in this.mode.process_line(&line, &mut this.usage) {
                    if !out.is_empty() {
                        this.saar.observe_emitted_chunk(&out);
                        this.pending.push_back(out);
                    }
                }
            }

            if let Some(chunk) = this.pending.pop_front() {
                return Poll::Ready(Some(Ok(chunk)));
            }

            match Pin::new(&mut this.inner).poll_next(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Some(Ok(bytes))) => {
                    this.buf.extend_from_slice(bytes.as_ref());
                }
                Poll::Ready(Some(Err(e))) => {
                    this.abort_on_error();
                    this.done = true;
                    return Poll::Ready(Some(Err(anyhow!("Stream read error: {e}"))));
                }
                Poll::Ready(None) => {
                    this.done = true;
                    if !this.buf.is_empty() {
                        let tail = std::mem::take(&mut this.buf);
                        for out in this.mode.process_line(&tail, &mut this.usage) {
                            if !out.is_empty() {
                                this.saar.observe_emitted_chunk(&out);
                                this.pending.push_back(out);
                            }
                        }
                    }
                    for out in this.mode.finish(&mut this.usage) {
                        if !out.is_empty() {
                            this.saar.observe_emitted_chunk(&out);
                            this.pending.push_back(out);
                        }
                    }
                    this.reconcile_on_end();
                    if let Some(chunk) = this.pending.pop_front() {
                        return Poll::Ready(Some(Ok(chunk)));
                    }
                    return Poll::Ready(None);
                }
            }
        }
    }
}

struct LocalRawSseProxyStream<S> {
    inner: S,
    buf: Vec<u8>,
    pending: std::collections::VecDeque<Vec<u8>>,
    mode: ProxySseMode,
    usage: spend::TokenUsage,
    tracker: SpendTracker,
    tier: spend::ModelTier,
    client_name: String,
    prompt_tokens: u64,
    completion_chars: usize,
    permit: Option<LocalGpuPermit>,
    saar: SaarStreamRecorder,
    done: bool,
}

impl<S> LocalRawSseProxyStream<S> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        inner: S,
        mode: ProxySseMode,
        tracker: SpendTracker,
        tier: spend::ModelTier,
        client_name: String,
        prompt_tokens: u64,
        permit: Option<LocalGpuPermit>,
        saar: SaarStreamRecorder,
    ) -> Self {
        Self {
            inner,
            buf: Vec::new(),
            pending: std::collections::VecDeque::new(),
            mode,
            usage: spend::TokenUsage::default(),
            tracker,
            tier,
            client_name,
            prompt_tokens,
            completion_chars: 0,
            permit,
            saar,
            done: false,
        }
    }
}

impl<S> Drop for LocalRawSseProxyStream<S> {
    fn drop(&mut self) {
        if !self.saar.recorded {
            self.saar.record_error();
        }
    }
}

impl<S, B> Stream for LocalRawSseProxyStream<S>
where
    B: AsRef<[u8]>,
    S: Stream<Item = std::result::Result<B, reqwest::Error>> + Unpin,
{
    type Item = Result<Vec<u8>>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        use std::task::Poll;

        let this = &mut *self;
        loop {
            if let Some(chunk) = this.pending.pop_front() {
                this.saar.observe_emitted_chunk(&chunk);
                return Poll::Ready(Some(Ok(chunk)));
            }
            if this.done {
                return Poll::Ready(None);
            }

            while let Some(pos) = this.buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = this.buf.drain(..=pos).collect();
                this.completion_chars += line.len();
                for out in this.mode.process_line(&line, &mut this.usage) {
                    if !out.is_empty() {
                        this.saar.observe_emitted_chunk(&out);
                        this.pending.push_back(out);
                    }
                }
            }

            if let Some(chunk) = this.pending.pop_front() {
                return Poll::Ready(Some(Ok(chunk)));
            }

            match Pin::new(&mut this.inner).poll_next(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Some(Ok(bytes))) => {
                    this.buf.extend_from_slice(bytes.as_ref());
                }
                Poll::Ready(Some(Err(e))) => {
                    this.done = true;
                    this.permit.take();
                    this.saar.record_error();
                    return Poll::Ready(Some(Err(anyhow!("Local stream error: {e}"))));
                }
                Poll::Ready(None) => {
                    this.done = true;
                    this.permit.take();
                    if !this.buf.is_empty() {
                        let tail = std::mem::take(&mut this.buf);
                        for out in this.mode.process_line(&tail, &mut this.usage) {
                            if !out.is_empty() {
                                this.saar.observe_emitted_chunk(&out);
                                this.pending.push_back(out);
                            }
                        }
                    }
                    for out in this.mode.finish(&mut this.usage) {
                        if !out.is_empty() {
                            this.saar.observe_emitted_chunk(&out);
                            this.pending.push_back(out);
                        }
                    }
                    this.saar.record_success(0.0);
                    let comp = if this.usage.output_tokens > 0 {
                        this.usage.output_tokens
                    } else {
                        (this.completion_chars.div_ceil(16)).max(1) as u64
                    };
                    let tracker = this.tracker.clone();
                    let tier = this.tier;
                    let client_name = this.client_name.clone();
                    let prompt_tokens = this.prompt_tokens;
                    tokio::spawn(async move {
                        let _ = tracker
                            .record_zero_cost_call_for_client(
                                tier,
                                &client_name,
                                prompt_tokens,
                                comp,
                            )
                            .await;
                    });
                    if let Some(chunk) = this.pending.pop_front() {
                        return Poll::Ready(Some(Ok(chunk)));
                    }
                    return Poll::Ready(None);
                }
            }
        }
    }
}

struct FallbackAccountedProxyStream {
    inner: Pin<Box<dyn Stream<Item = Result<providers::ProviderStreamChunk>> + Send>>,
    protocol: crate::proxy::ProxyProtocol,
    model: String,
    id: String,
    started: bool,
    reservation: Option<spend::SpendReservation>,
    tracker: SpendTracker,
    event_bus: Option<tokio::sync::broadcast::Sender<crate::events::SystemEvent>>,
    limits: spend::SpendLimits,
    last_pacing: Arc<std::sync::Mutex<Option<spend::BudgetPacingState>>>,
    usage: Option<(u64, u64)>,
    done_emitted: bool,
}

impl FallbackAccountedProxyStream {
    #[allow(clippy::too_many_arguments)]
    fn new(
        inner: Pin<Box<dyn Stream<Item = Result<providers::ProviderStreamChunk>> + Send>>,
        protocol: crate::proxy::ProxyProtocol,
        model: String,
        reservation: spend::SpendReservation,
        tracker: SpendTracker,
        event_bus: Option<tokio::sync::broadcast::Sender<crate::events::SystemEvent>>,
        limits: spend::SpendLimits,
        last_pacing: Arc<std::sync::Mutex<Option<spend::BudgetPacingState>>>,
    ) -> Self {
        Self {
            inner,
            protocol,
            model,
            id: format!("mycel-{}", uuid::Uuid::new_v4().simple()),
            started: false,
            reservation: Some(reservation),
            tracker,
            event_bus,
            limits,
            last_pacing,
            usage: None,
            done_emitted: false,
        }
    }
}

impl Stream for FallbackAccountedProxyStream {
    type Item = Result<Vec<u8>>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        use crate::proxy::ProxyProtocol;
        use providers::ProviderStreamChunk;
        use std::task::Poll;

        if self.done_emitted {
            return Poll::Ready(None);
        }

        loop {
            match self.inner.as_mut().poll_next(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Some(Ok(ProviderStreamChunk::Delta(text)))) => {
                    let bytes = match self.protocol {
                        ProxyProtocol::OpenAiChat => {
                            let chunk = serde_json::json!({
                                "id": self.id,
                                "object": "chat.completion.chunk",
                                "model": self.model,
                                "choices": [{ "index": 0, "delta": { "content": text }, "finish_reason": null }]
                            });
                            format!("data: {chunk}\n\n").into_bytes()
                        }
                        ProxyProtocol::OpenAiResponses => {
                            let ev = serde_json::json!({
                                "type": "response.output_text.delta",
                                "delta": text,
                            });
                            format!("event: response.output_text.delta\ndata: {ev}\n\n")
                                .into_bytes()
                        }
                        ProxyProtocol::AnthropicMessages => {
                            let mut buf = Vec::new();
                            if !self.started {
                                self.started = true;
                                let ms = serde_json::json!({
                                    "type": "message_start",
                                    "message": { "id": self.id, "type": "message", "role": "assistant", "content": [], "model": self.model }
                                });
                                let cbs = serde_json::json!({
                                    "type": "content_block_start",
                                    "index": 0,
                                    "content_block": { "type": "text", "text": "" }
                                });
                                buf.extend_from_slice(
                                    format!("event: message_start\ndata: {ms}\n\nevent: content_block_start\ndata: {cbs}\n\n").as_bytes(),
                                );
                            }
                            let cbd = serde_json::json!({
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": { "type": "text_delta", "text": text }
                            });
                            buf.extend_from_slice(
                                format!("event: content_block_delta\ndata: {cbd}\n\n").as_bytes(),
                            );
                            buf
                        }
                    };
                    return Poll::Ready(Some(Ok(bytes)));
                }
                Poll::Ready(Some(Ok(ProviderStreamChunk::Usage {
                    prompt_tokens,
                    completion_tokens,
                }))) => {
                    self.usage = Some((prompt_tokens, completion_tokens));
                }
                Poll::Ready(Some(Err(e))) => {
                    self.tracker.record_upstream_failure();
                    let _ = self.reservation.take();
                    self.done_emitted = true;
                    return Poll::Ready(Some(Err(e)));
                }
                Poll::Ready(None) => {
                    self.done_emitted = true;
                    let (prompt_tokens, completion_tokens) = self.usage.unwrap_or((0, 0));
                    if let Some(res) = self.reservation.take() {
                        self.tracker.record_upstream_success();
                        let _ = res.reconcile(prompt_tokens, completion_tokens);
                        emit_pacing_if_changed(
                            &self.tracker,
                            &self.event_bus,
                            &self.last_pacing,
                            &self.limits,
                        );
                    }
                    let tail = match self.protocol {
                        ProxyProtocol::OpenAiChat => {
                            let chunk = serde_json::json!({
                                "id": self.id,
                                "object": "chat.completion.chunk",
                                "model": self.model,
                                "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }],
                                "usage": { "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens }
                            });
                            format!("data: {chunk}\n\ndata: [DONE]\n\n").into_bytes()
                        }
                        ProxyProtocol::OpenAiResponses => {
                            let ev = serde_json::json!({
                                "type": "response.completed",
                                "response": {
                                    "id": self.id,
                                    "object": "response",
                                    "status": "completed",
                                    "model": self.model,
                                    "usage": { "input_tokens": prompt_tokens, "output_tokens": completion_tokens }
                                }
                            });
                            format!("event: response.completed\ndata: {ev}\n\n").into_bytes()
                        }
                        ProxyProtocol::AnthropicMessages => {
                            let md = serde_json::json!({
                                "type": "message_delta",
                                "delta": { "stop_reason": "end_turn" },
                                "usage": { "output_tokens": completion_tokens }
                            });
                            format!("event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\nevent: message_delta\ndata: {md}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n").into_bytes()
                        }
                    };
                    return Poll::Ready(Some(Ok(tail)));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_ollama_available() {
        // This test requires Ollama to be running.
        // We use a short timeout so tests don't hang if it's not.
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(1))
            .build()
            .unwrap();

        let config = MycelConfig::default();
        let url = format!("{}/api/tags", config.ollama_url);

        match client.get(&url).send().await {
            Ok(resp) => {
                if resp.status().is_success() {
                    println!("Ollama is running!");
                } else {
                    println!("Ollama returned error: {}", resp.status());
                }
            }
            Err(e) => {
                println!("Ollama not available: {}", e);
                // We don't fail the test because CI environments might not have Ollama
            }
        }
    }

    async fn spawn_mock_llama_cpp_server(
        models_ok: bool,
        health_ok: bool,
    ) -> (std::net::SocketAddr, Arc<tokio::sync::Mutex<Vec<String>>>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let recorded_paths = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let recorded_clone = Arc::clone(&recorded_paths);

        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let recorded = Arc::clone(&recorded_clone);
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    let header_end = loop {
                        let n = match socket.read(&mut tmp).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => n,
                        };
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break pos + 4;
                        }
                    };
                    let header_str = String::from_utf8_lossy(&buf[..header_end]).to_string();
                    let content_length = header_str
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            if k.eq_ignore_ascii_case("content-length") {
                                v.trim().parse::<usize>().ok()
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);
                    while buf.len() < header_end + content_length {
                        let n = match socket.read(&mut tmp).await {
                            Ok(0) | Err(_) => break,
                            Ok(n) => n,
                        };
                        buf.extend_from_slice(&tmp[..n]);
                    }
                    let req_line = header_str.lines().next().unwrap_or("");
                    let path = req_line.split_whitespace().nth(1).unwrap_or("");
                    let body_str = String::from_utf8_lossy(
                        &buf[header_end..buf.len().min(header_end + content_length)],
                    )
                    .to_string();
                    recorded.lock().await.push(path.to_string());

                    if path == "/v1/models" {
                        let status = if models_ok { "200 OK" } else { "404 Not Found" };
                        let body = if models_ok {
                            r#"{"data":[{"id":"qwen3:8b"}]}"#
                        } else {
                            r#"{"error":"not found"}"#
                        };
                        let resp = format!(
                            "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            status,
                            body.len(),
                            body
                        );
                        let _ = socket.write_all(resp.as_bytes()).await;
                    } else if path == "/health" {
                        let status = if health_ok {
                            "200 OK"
                        } else {
                            "503 Service Unavailable"
                        };
                        let body = if health_ok {
                            r#"{"status":"ok"}"#
                        } else {
                            r#"{"status":"unavailable"}"#
                        };
                        let resp = format!(
                            "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            status,
                            body.len(),
                            body
                        );
                        let _ = socket.write_all(resp.as_bytes()).await;
                    } else if path == "/v1/chat/completions" {
                        let is_stream = body_str.contains("\"stream\":true")
                            || body_str.contains("\"stream\": true");
                        if is_stream {
                            let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                            let _ = socket.write_all(headers.as_bytes()).await;
                            let _ = socket.flush().await;

                            // Intentionally split SSE line across two TCP writes to verify buffering.
                            let part1 = b"data: {\"choices\":[{\"delta\":{\"content\":\"hel";
                            let part2 = b"lo \"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"llama\"}}]}\n\ndata: [DONE]\n\n";
                            let _ = socket.write_all(part1).await;
                            let _ = socket.flush().await;
                            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                            let _ = socket.write_all(part2).await;
                            let _ = socket.flush().await;
                        } else {
                            let body = r#"{"choices":[{"message":{"role":"assistant","content":"local-llamacpp-ok"}}]}"#;
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            );
                            let _ = socket.write_all(resp.as_bytes()).await;
                        }
                    } else {
                        let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        let _ = socket.write_all(resp.as_bytes()).await;
                    }
                });
            }
        });

        (addr, recorded_paths)
    }

    async fn closed_localhost_url() -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        format!("http://{}", addr)
    }

    fn offline_test_config(
        backend: LocalBackend,
        llama_cpp_url: String,
        ollama_url: String,
    ) -> MycelConfig {
        MycelConfig {
            local_backend: backend,
            llama_cpp_url,
            ollama_url,
            openrouter_api_key: String::new(),
            cloud_provider: String::new(),
            providers: std::collections::HashMap::new(),
            prefer_cloud: false,
            context_path: std::env::temp_dir()
                .join(format!("mycel-test-{}", uuid::Uuid::new_v4()))
                .to_string_lossy()
                .to_string(),
            ..MycelConfig::default()
        }
    }

    #[tokio::test]
    async fn test_llama_cpp_non_streaming_and_sse_streaming() {
        let (addr, recorded) = spawn_mock_llama_cpp_server(true, true).await;
        let closed_ollama = closed_localhost_url().await;
        let config = offline_test_config(
            LocalBackend::LlamaCpp,
            format!("http://{}/v1", addr),
            closed_ollama,
        );

        let router = AiRouter::new(&config).await.unwrap();
        assert!(router.is_local_available());
        assert_eq!(router.active_local_backend(), Some("llama-cpp"));

        let reply = router.local_generate("hello").await.unwrap();
        assert_eq!(reply, "local-llamacpp-ok");

        let via_provider = router
            .generate_with_provider("hello", crate::ipc::LlmProvider::Local)
            .await
            .unwrap();
        assert_eq!(via_provider, "local-llamacpp-ok");

        let mut stream = router.smart_generate_stream("hello", false).await.unwrap();
        let mut collected = String::new();
        while let Some(chunk) = stream.next().await {
            collected.push_str(&chunk.unwrap());
        }
        assert_eq!(collected, "hello llama");

        let paths = recorded.lock().await;
        assert!(paths.iter().any(|p| p == "/v1/models"));
        assert!(paths.iter().any(|p| p == "/v1/chat/completions"));
    }

    #[tokio::test]
    async fn test_auto_backend_falls_back_to_llama_cpp_health_when_ollama_unreachable() {
        // /v1/models returns 404, /health returns 200 -> probe_llama_cpp must succeed via /health.
        let (addr, recorded) = spawn_mock_llama_cpp_server(false, true).await;
        let closed_ollama = closed_localhost_url().await;
        let config = offline_test_config(
            LocalBackend::Auto,
            format!("http://{}/v1", addr),
            closed_ollama,
        );

        let router = AiRouter::new(&config).await.unwrap();
        assert!(router.is_local_available());
        assert_eq!(router.active_local_backend(), Some("llama-cpp"));

        let reply = router.local_generate("status").await.unwrap();
        assert_eq!(reply, "local-llamacpp-ok");

        let paths = recorded.lock().await;
        assert!(paths.iter().any(|p| p == "/v1/models"));
        assert!(paths.iter().any(|p| p == "/health"));
    }

    #[tokio::test]
    async fn test_privacy_sensitive_query_stays_local_on_llama_cpp() {
        let (addr, recorded) = spawn_mock_llama_cpp_server(true, true).await;
        let closed_ollama = closed_localhost_url().await;
        let config = offline_test_config(
            LocalBackend::Auto,
            format!("http://{}/v1", addr),
            closed_ollama,
        );

        let router = AiRouter::new(&config).await.unwrap();
        assert_eq!(router.active_local_backend(), Some("llama-cpp"));

        let reply = router
            .generate_with_provider(
                "Please inspect ~/.ssh/id_rsa permissions",
                crate::ipc::LlmProvider::Auto,
            )
            .await
            .unwrap();
        assert_eq!(reply, "local-llamacpp-ok");

        let paths = recorded.lock().await;
        assert!(paths.iter().any(|p| p == "/v1/chat/completions"));
    }

    async fn spawn_counting_mock_openai(
        sse_body: &'static str,
        json_body: &'static str,
    ) -> (
        String,
        Arc<std::sync::atomic::AtomicUsize>,
        tokio::task::JoinHandle<()>,
    ) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hits_clone = Arc::clone(&hits);

        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                hits_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    loop {
                        match stream.read(&mut tmp).await {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                buf.extend_from_slice(&tmp[..n]);
                                if let Some(hdr_end) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                                {
                                    let hdr = String::from_utf8_lossy(&buf[..hdr_end]);
                                    let content_len = hdr
                                        .lines()
                                        .find_map(|l| {
                                            let (k, v) = l.split_once(':')?;
                                            if k.trim().eq_ignore_ascii_case("content-length") {
                                                v.trim().parse::<usize>().ok()
                                            } else {
                                                None
                                            }
                                        })
                                        .unwrap_or(0);
                                    if buf.len() >= hdr_end + 4 + content_len {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    let req_str = String::from_utf8_lossy(&buf);
                    let is_stream =
                        req_str.contains("\"stream\":true") || req_str.contains("\"stream\": true");
                    let (ctype, body) = if is_stream {
                        ("text/event-stream", sse_body)
                    } else {
                        ("application/json", json_body)
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        ctype,
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                    let _ = stream.shutdown().await;
                });
            }
        });

        (format!("http://{}/v1", addr), hits, handle)
    }

    fn cloud_test_config(base_url: String, model: &str) -> (MycelConfig, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("mycel-ai-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = MycelConfig {
            context_path: dir.to_string_lossy().to_string(),
            cloud_provider: "openai".to_string(),
            cloud_model: model.to_string(),
            local_max_tokens: 1024,
            ..MycelConfig::default()
        };
        cfg.providers.insert(
            "openai".to_string(),
            crate::config::CustomProviderConfig {
                base_url: Some(base_url),
                api_key: Some("test-upstream-key".to_string()),
                default_model: Some(model.to_string()),
                ..Default::default()
            },
        );
        (cfg, dir)
    }

    #[tokio::test]
    async fn test_streaming_accounting_reconciles_usage_and_retains_worst_case() {
        // 1. SSE with explicit usage chunk -> reconciles exact cost (< worst-case)
        let sse_with_usage = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n\
            data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5}}\n\n\
            data: [DONE]\n\n";
        let (url1, _, h1) = spawn_counting_mock_openai(
            sse_with_usage,
            r#"{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":10,"completion_tokens":5}}"#,
        )
        .await;
        let (cfg1, dir1) = cloud_test_config(url1, "gpt-4o");
        let router1 = AiRouter::cloud_only(&cfg1).await.unwrap();
        let mut s1 = router1.cloud_generate_stream("hello").await.unwrap();
        let mut out1 = String::new();
        while let Some(chunk) = s1.next().await {
            out1.push_str(&chunk.unwrap());
        }
        assert_eq!(out1, "hi");
        let exact_cost = spend::pricing_for("gpt-4o");
        let expected_exact = (10.0 / 1_000_000.0) * exact_cost.input_per_million
            + (5.0 / 1_000_000.0) * exact_cost.output_per_million;
        let spent1 = router1.cloud_spend_today().await;
        assert!(
            (spent1 - expected_exact).abs() < 1e-9,
            "expected exact reconciled spend {}, got {}",
            expected_exact,
            spent1
        );
        h1.abort();
        let _ = std::fs::remove_dir_all(&dir1);

        // 2. SSE omitting usage -> retains worst-case cost
        let sse_no_usage = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n\
            data: [DONE]\n\n";
        let (url2, _, h2) = spawn_counting_mock_openai(sse_no_usage, "{}").await;
        let (cfg2, dir2) = cloud_test_config(url2, "gpt-4o");
        let router2 = AiRouter::cloud_only(&cfg2).await.unwrap();
        let est_prompt = router::estimate_tokens("hello") as u64;
        let worst_case = spend::SpendTracker::estimate_worst_case_usd("gpt-4o", est_prompt, 1024);
        let mut s2 = router2.cloud_generate_stream("hello").await.unwrap();
        while let Some(chunk) = s2.next().await {
            let _ = chunk.unwrap();
        }
        let spent2 = router2.cloud_spend_today().await;
        assert!(
            (spent2 - worst_case).abs() < 1e-9,
            "expected worst-case spend {} when usage omitted, got {}",
            worst_case,
            spent2
        );
        h2.abort();
        let _ = std::fs::remove_dir_all(&dir2);

        // 3. Dropping stream mid-flight -> Drop settles worst-case deterministically
        let (url3, _, h3) = spawn_counting_mock_openai(sse_with_usage, "{}").await;
        let (cfg3, dir3) = cloud_test_config(url3, "gpt-4o");
        let router3 = AiRouter::cloud_only(&cfg3).await.unwrap();
        let s3 = router3.cloud_generate_stream("hello").await.unwrap();
        drop(s3);
        let spent3 = router3.cloud_spend_today().await;
        assert!(
            (spent3 - worst_case).abs() < 1e-9,
            "expected worst-case spend {} on early drop, got {}",
            worst_case,
            spent3
        );
        h3.abort();
        let _ = std::fs::remove_dir_all(&dir3);
    }

    #[tokio::test]
    async fn test_privacy_refusal_makes_zero_outbound_http_when_local_unavailable() {
        let (url, hits, handle) = spawn_counting_mock_openai(
            "data: [DONE]\n\n",
            r#"{"choices":[{"message":{"content":"ok"}}]}"#,
        )
        .await;
        let (mut cfg, dir) = cloud_test_config(url, "gpt-4o");
        cfg.dlp.action = crate::policy::dlp::DlpAction::LocalOnly;
        let router = AiRouter::cloud_only(&cfg).await.unwrap();
        assert!(!router.is_local_available());

        // Real secret under LocalOnly with local unavailable -> refused with zero outbound HTTP
        let err1 = router
            .smart_generate_stream(
                "deploy with sk-ant-api03-AbCdEf1234567890GhIjKlMnOpQr",
                true,
            )
            .await
            .err()
            .expect("sensitive prompt must be refused under LocalOnly");
        assert!(err1.to_string().to_lowercase().contains("privacy"));

        // execute_proxy_request with real secret under LocalOnly -> 403 and zero outbound HTTP
        let outcome = router
            .execute_proxy_request(crate::proxy::ProxyRequest {
                client_name: "test-client".to_string(),
                client_mode: crate::proxy::ClientMode::Interactive,
                client_hard_ceiling_usd: None,
                protocol: crate::proxy::ProxyProtocol::OpenAiChat,
                requested_model: "mycel/frontier".to_string(),
                raw_payload: serde_json::json!({
                    "model": "mycel/frontier",
                    "messages": [{"role": "user", "content": "aws key AKIAIOSFODNN7EXAMPLE"}],
                    "max_tokens": 128
                }),
                passthrough_headers: std::collections::HashMap::new(),
                routing_query: "aws key AKIAIOSFODNN7EXAMPLE".to_string(),
                routing_context: String::new(),
                estimated_prompt_tokens: 5,
                max_tokens: 128,
                stream: false,
                has_tools: false,
                ..Default::default()
            })
            .await;
        match outcome {
            crate::proxy::ProxyExecutionOutcome::ServiceError { status_code, .. } => {
                assert_eq!(status_code, 403);
            }
            _ => panic!("expected 403 ServiceError for sensitive prompt"),
        }

        // Block mode also refuses with zero outbound HTTP
        let outcome_block = router
            .execute_proxy_request(crate::proxy::ProxyRequest {
                client_name: "test-client".to_string(),
                dlp_action: Some(crate::policy::dlp::DlpAction::Block),
                protocol: crate::proxy::ProxyProtocol::OpenAiChat,
                requested_model: "mycel/frontier".to_string(),
                raw_payload: serde_json::json!({
                    "model": "mycel/frontier",
                    "messages": [{"role": "user", "content": "ghp_1234567890abcdefABCDEF1234567890abcd"}],
                    "max_tokens": 128
                }),
                routing_query: "ghp_1234567890abcdefABCDEF1234567890abcd".to_string(),
                estimated_prompt_tokens: 5,
                max_tokens: 128,
                ..Default::default()
            })
            .await;
        match outcome_block {
            crate::proxy::ProxyExecutionOutcome::ServiceError { status_code, .. } => {
                assert_eq!(status_code, 403);
            }
            _ => panic!("expected 403 ServiceError for Block action"),
        }

        assert_eq!(
            hits.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "privacy refusal must make ZERO outbound HTTP connections"
        );

        // Ordinary coding prose mentioning "password" or ".env" is NOT blocked.
        let outcome_prose = router
            .execute_proxy_request(crate::proxy::ProxyRequest {
                client_name: "test-client".to_string(),
                protocol: crate::proxy::ProxyProtocol::OpenAiChat,
                requested_model: "mycel/frontier".to_string(),
                raw_payload: serde_json::json!({
                    "model": "mycel/frontier",
                    "messages": [{"role": "user", "content": "How do I read my password from .env in Rust?"}],
                    "max_tokens": 128
                }),
                routing_query: "How do I read my password from .env in Rust?".to_string(),
                estimated_prompt_tokens: 12,
                max_tokens: 128,
                ..Default::default()
            })
            .await;
        assert!(matches!(
            outcome_prose,
            crate::proxy::ProxyExecutionOutcome::Complete {
                status_code: 200,
                ..
            }
        ));
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);

        handle.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    async fn http_post_raw(
        addr: std::net::SocketAddr,
        path: &str,
        bearer: Option<&str>,
        body: &str,
    ) -> (u16, String, String) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpStream;

        let mut stream = TcpStream::connect(addr).await.unwrap();
        let auth_hdr = bearer
            .map(|t| format!("Authorization: Bearer {}\r\n", t))
            .unwrap_or_default();
        let req = format!(
            "POST {} HTTP/1.1\r\nHost: 127.0.0.1\r\n{}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            path,
            auth_hdr,
            body.len(),
            body
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut resp_bytes = Vec::new();
        stream.read_to_end(&mut resp_bytes).await.unwrap();
        let resp_str = String::from_utf8_lossy(&resp_bytes).to_string();
        let (head, resp_body) = resp_str.split_once("\r\n\r\n").unwrap_or((&resp_str, ""));
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);
        (status, head.to_string(), resp_body.to_string())
    }

    #[tokio::test]
    async fn test_loopback_proxy_e2e_auth_conserve_402_and_approve_spend() {
        let sse_body = "data: {\"choices\":[{\"delta\":{\"content\":\"stream-ok\"}}]}\n\n\
            data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":4}}\n\n\
            data: [DONE]\n\n";
        let json_body = r#"{"choices":[{"message":{"content":"proxy-ok"}}],"usage":{"prompt_tokens":10,"completion_tokens":4}}"#;
        let (upstream_url, upstream_hits, upstream_handle) =
            spawn_counting_mock_openai(sse_body, json_body).await;

        let (mut cfg, dir) = cloud_test_config(upstream_url, "gpt-4o");
        cfg.router.soft_target_daily_usd = 0.0005; // 50% Conserve = $0.00025; first calls (~$0.0001) pass Normal
        cfg.router.conserve_threshold_pct = 50;
        cfg.router.cheap_provider = "openai".to_string();
        cfg.router.cheap_model = "gpt-4o-mini".to_string();
        cfg.router.frontier_provider = "openai".to_string();
        cfg.router.frontier_model = "gpt-4o".to_string();

        let router = AiRouter::cloud_only(&cfg).await.unwrap();
        let proxy_cfg = crate::proxy::ProxyConfig {
            enabled: true,
            listen_addr: "127.0.0.1:0".to_string(),
            allow_non_loopback: false,
            ..crate::proxy::ProxyConfig::default()
        };
        let mut proxy_cfg = proxy_cfg;
        proxy_cfg.clients = vec![crate::proxy::ProxyClientConfig {
            name: "opencode".to_string(),
            key: "client-secret-token".to_string(),
            key_env: String::new(),
            mode: crate::proxy::ClientMode::Interactive,
            hard_ceiling_daily_usd: None,
            ..Default::default()
        }];

        let server = Arc::new(
            crate::proxy::ProxyServer::bind(proxy_cfg, router.clone())
                .await
                .unwrap(),
        );
        let addr = server.local_addr();
        let server_task = Arc::clone(&server);
        let server_join = tokio::spawn(async move {
            let _ = server_task.run().await;
        });

        let payload = r#"{"model":"mycel/frontier","messages":[{"role":"user","content":"hi"}],"max_tokens":10}"#;

        // 1. Unauthenticated -> 401
        let (s_unauth, _, _) = http_post_raw(addr, "/v1/chat/completions", None, payload).await;
        assert_eq!(s_unauth, 401);

        // 2. Authenticated non-streaming -> 200 OK with X-Mycel-* headers
        let (s_ok, h_ok, b_ok) = http_post_raw(
            addr,
            "/v1/chat/completions",
            Some("client-secret-token"),
            payload,
        )
        .await;
        assert_eq!(s_ok, 200, "body: {}", b_ok);
        let h_ok_lower = h_ok.to_ascii_lowercase();
        assert!(h_ok_lower.contains("x-mycel-tier: frontier"));
        assert!(h_ok_lower.contains("x-mycel-budget-state:"));
        assert!(h_ok_lower.contains("x-mycel-spend-today-usd:"));
        assert!(h_ok_lower.contains("x-mycel-downshifted: false"));
        assert!(b_ok.contains("proxy-ok"));

        // 3. Authenticated SSE streaming -> 200 OK
        let stream_payload = r#"{"model":"mycel/cheap","messages":[{"role":"user","content":"hi"}],"max_tokens":10,"stream":true}"#;
        let (s_stream, h_stream, b_stream) = http_post_raw(
            addr,
            "/v1/chat/completions",
            Some("client-secret-token"),
            stream_payload,
        )
        .await;
        assert_eq!(s_stream, 200);
        assert!(h_stream.to_ascii_lowercase().contains("text/event-stream"));
        assert!(b_stream.contains("stream-ok"));

        // 4. Push spend into Conserve (between 50% and 100% of $0.0005 = $0.00025..$0.0005) -> Frontier downshifts to Cheap
        router.spend_tracker.record("gpt-4o", 50, 20).await.unwrap();
        let (s_cons, h_cons, _) = http_post_raw(
            addr,
            "/v1/chat/completions",
            Some("client-secret-token"),
            payload,
        )
        .await;
        assert_eq!(s_cons, 200);
        let h_cons_lower = h_cons.to_ascii_lowercase();
        assert!(h_cons_lower.contains("x-mycel-tier: cheap"));
        assert!(h_cons_lower.contains("x-mycel-budget-state: conserve"));
        assert!(h_cons_lower.contains("x-mycel-downshifted: true"));

        // 5. Push spend over soft target -> 402 Payment Required BEFORE connecting upstream
        router
            .spend_tracker
            .record("gpt-4o", 20000, 10000)
            .await
            .unwrap();
        let hits_before_402 = upstream_hits.load(std::sync::atomic::Ordering::SeqCst);
        let (s_402, _, b_402) = http_post_raw(
            addr,
            "/v1/chat/completions",
            Some("client-secret-token"),
            payload,
        )
        .await;
        assert_eq!(
            s_402, 402,
            "expected 402 Payment Required, got {}: {}",
            s_402, b_402
        );
        assert_eq!(
            upstream_hits.load(std::sync::atomic::Ordering::SeqCst),
            hits_before_402,
            "402 must not connect upstream"
        );
        let err_json: serde_json::Value = serde_json::from_str(&b_402).unwrap();
        let approval_id = err_json["error"]["approval_id"]
            .as_str()
            .expect("402 body must include approval_id")
            .to_string();
        assert!(b_402.contains("fylgia approve-spend"));

        // 6. Out-of-band ApproveSpend bump -> retry succeeds with 200 OK
        router
            .approve_spend(
                &approval_id,
                crate::policy::SpendApprovalChoice::ApproveBump { usd: 5.0 },
            )
            .await
            .unwrap();
        let (s_retry, _, b_retry) = http_post_raw(
            addr,
            "/v1/chat/completions",
            Some("client-secret-token"),
            payload,
        )
        .await;
        assert_eq!(s_retry, 200, "retry after bump failed: {}", b_retry);

        server.shutdown();
        let _ = server_join.await;
        upstream_handle.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[derive(Clone)]
    struct CapturedRequest {
        path: String,
        headers: String,
        body: String,
    }

    async fn spawn_recording_mock_server(
        handler: impl Fn(CapturedRequest) -> (u16, &'static str, String) + Send + Sync + 'static,
    ) -> (
        String,
        Arc<tokio::sync::Mutex<Vec<CapturedRequest>>>,
        tokio::task::JoinHandle<()>,
    ) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let captured_clone = Arc::clone(&captured);
        let handler = Arc::new(handler);

        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let captured = Arc::clone(&captured_clone);
                let handler = Arc::clone(&handler);
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 8192];
                    let hdr_end = loop {
                        match stream.read(&mut tmp).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => {
                                buf.extend_from_slice(&tmp[..n]);
                                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                    break pos;
                                }
                            }
                        }
                    };
                    let hdr_str = String::from_utf8_lossy(&buf[..hdr_end]).to_string();
                    let path = hdr_str
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or("")
                        .to_string();
                    let content_len = hdr_str
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            if k.trim().eq_ignore_ascii_case("content-length") {
                                v.trim().parse::<usize>().ok()
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);
                    while buf.len() < hdr_end + 4 + content_len {
                        match stream.read(&mut tmp).await {
                            Ok(0) | Err(_) => break,
                            Ok(n) => buf.extend_from_slice(&tmp[..n]),
                        }
                    }
                    let body = String::from_utf8_lossy(
                        &buf[hdr_end + 4..buf.len().min(hdr_end + 4 + content_len)],
                    )
                    .to_string();

                    let req = CapturedRequest {
                        path,
                        headers: hdr_str,
                        body,
                    };
                    captured.lock().await.push(req.clone());
                    let (status, ctype, resp_body) = handler(req);
                    let resp = format!(
                        "HTTP/1.1 {status} OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                        resp_body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                    let _ = stream.shutdown().await;
                });
            }
        });

        (format!("http://{}", addr), captured, handle)
    }

    #[tokio::test]
    async fn test_proxy_openai_tool_calls_responses_and_chunked_1mib_plus() {
        let (base_url, captured, upstream_handle) = spawn_recording_mock_server(|req| {
            let v: serde_json::Value = serde_json::from_str(&req.body).unwrap_or_default();
            let stream = v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false);
            if req.path.ends_with("/responses") {
                if stream {
                    let sse = concat!(
                        "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\"}}\n\n",
                        "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"resp-stream\"}\n\n",
                        "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"usage\":{\"input_tokens\":1000,\"output_tokens\":20,\"input_tokens_details\":{\"cached_tokens\":800}}}}\n\n"
                    );
                    (200, "text/event-stream", sse.to_string())
                } else {
                    let body = serde_json::json!({
                        "id": "resp_1",
                        "object": "response",
                        "output_text": "resp-ok",
                        "usage": {
                            "input_tokens": 1000,
                            "output_tokens": 20,
                            "input_tokens_details": { "cached_tokens": 800 }
                        }
                    });
                    (200, "application/json", body.to_string())
                }
            } else if stream {
                let sse = concat!(
                    "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_42\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\"}}]},\"finish_reason\":null}]}\n\n",
                    "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Cargo.toml\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":10,\"prompt_tokens_details\":{\"cached_tokens\":80}}}\n\n",
                    "data: [DONE]\n\n"
                );
                (200, "text/event-stream", sse.to_string())
            } else {
                let body = serde_json::json!({
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": "call_42",
                                "type": "function",
                                "function": { "name": "read_file", "arguments": "{\"path\":\"Cargo.toml\"}" }
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }],
                    "usage": {
                        "prompt_tokens": 100000,
                        "completion_tokens": 1000,
                        "prompt_tokens_details": { "cached_tokens": 80000 }
                    }
                });
                (200, "application/json", body.to_string())
            }
        })
        .await;

        let (mut cfg, dir) = cloud_test_config(format!("{base_url}/v1"), "gpt-4o");
        cfg.router.soft_target_daily_usd = 10.0;
        cfg.router.single_call_confirm_usd = 5.0;
        cfg.router.runaway_velocity_usd_5m = 10.0;

        let router = AiRouter::cloud_only(&cfg).await.unwrap();
        let proxy_cfg = crate::proxy::ProxyConfig {
            enabled: true,
            listen_addr: "127.0.0.1:0".to_string(),
            allow_non_loopback: false,
            clients: vec![crate::proxy::ProxyClientConfig {
                name: "pi".to_string(),
                key: "pi-token".to_string(),
                key_env: String::new(),
                mode: crate::proxy::ClientMode::Interactive,
                hard_ceiling_daily_usd: None,
                ..Default::default()
            }],
            ..crate::proxy::ProxyConfig::default()
        };
        let server = Arc::new(
            crate::proxy::ProxyServer::bind(proxy_cfg, router.clone())
                .await
                .unwrap(),
        );
        let addr = server.local_addr();
        let st = Arc::clone(&server);
        let sj = tokio::spawn(async move {
            let _ = st.run().await;
        });

        // 1. > 1 MiB chunked request with tools, tool_calls, tool_call_id, multimodal, response_format
        let big_pad = "x".repeat(1_200_000);
        let chat_payload = serde_json::json!({
            "model": "gpt-4o",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": big_pad },
                        { "type": "image_url", "image_url": { "url": "https://example.com/a.png" } }
                    ]
                },
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_prev",
                        "type": "function",
                        "function": { "name": "ls", "arguments": "{}" }
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_prev",
                    "content": "Cargo.toml"
                }
            ],
            "tools": [{
                "type": "function",
                "function": { "name": "read_file", "parameters": { "type": "object" } }
            }],
            "tool_choice": "auto",
            "response_format": { "type": "json_object" },
            "max_tokens": 50
        })
        .to_string();

        // Send via HTTP/1.1 Transfer-Encoding: chunked
        {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            use tokio::net::TcpStream;
            let mut sock = TcpStream::connect(addr).await.unwrap();
            let head = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer pi-token\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            sock.write_all(head.as_bytes()).await.unwrap();
            for chunk in chat_payload.as_bytes().chunks(262_144) {
                let hdr = format!("{:x}\r\n", chunk.len());
                sock.write_all(hdr.as_bytes()).await.unwrap();
                sock.write_all(chunk).await.unwrap();
                sock.write_all(b"\r\n").await.unwrap();
            }
            sock.write_all(b"0\r\n\r\n").await.unwrap();
            let mut raw = Vec::new();
            sock.read_to_end(&mut raw).await.unwrap();
            let resp_str = String::from_utf8_lossy(&raw);
            assert!(resp_str.starts_with("HTTP/1.1 200 OK"), "got: {resp_str}");
            let (_, body) = resp_str.split_once("\r\n\r\n").unwrap();
            let resp_json: serde_json::Value = serde_json::from_str(body).unwrap();
            assert_eq!(
                resp_json["choices"][0]["message"]["tool_calls"][0]["id"],
                "call_42"
            );
            assert_eq!(resp_json["choices"][0]["finish_reason"], "tool_calls");
        }

        // Verify upstream received lossless fields
        {
            let reqs = captured.lock().await;
            let sent: serde_json::Value = serde_json::from_str(&reqs[0].body).unwrap();
            assert_eq!(sent["tools"][0]["function"]["name"], "read_file");
            assert_eq!(sent["tool_choice"], "auto");
            assert_eq!(sent["response_format"]["type"], "json_object");
            assert_eq!(sent["messages"][0]["content"][1]["type"], "image_url");
            assert_eq!(sent["messages"][1]["tool_calls"][0]["id"], "call_prev");
            assert_eq!(sent["messages"][2]["tool_call_id"], "call_prev");
        }

        // Verify cached_tokens discount for gpt-4o:
        // 20,000 uncached * $2.50/M ($0.05) + 80,000 cached * $1.25/M ($0.10) + 1,000 out * $10/M ($0.01) = $0.16
        let spent_after_1 = router.cloud_spend_today().await;
        assert!(
            (spent_after_1 - 0.16).abs() < 1e-6,
            "expected $0.16 with cached_tokens discount, got {}",
            spent_after_1
        );

        // 2. Streaming OpenAI Chat tool_calls delta passthrough
        let stream_req =
            r#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"stream":true}"#;
        let (s_stream, _, b_stream) =
            http_post_raw(addr, "/v1/chat/completions", Some("pi-token"), stream_req).await;
        assert_eq!(s_stream, 200);
        assert!(b_stream.contains("\"tool_calls\""));
        assert!(b_stream.contains("call_42"));
        assert!(b_stream.contains("data: [DONE]"));

        // 3. OpenAI /v1/responses non-streaming and streaming passthrough
        let resp_req = r#"{"model":"gpt-4o","instructions":"be terse","input":"ping","tools":[{"type":"function","name":"ls","parameters":{"type":"object"}}]}"#;
        let (s_r1, _, b_r1) =
            http_post_raw(addr, "/v1/responses", Some("pi-token"), resp_req).await;
        assert_eq!(s_r1, 200, "responses body: {b_r1}");
        assert!(b_r1.contains("resp-ok"));

        let resp_stream_req = r#"{"model":"gpt-4o","input":"ping","stream":true}"#;
        let (s_r2, h_r2, b_r2) =
            http_post_raw(addr, "/v1/responses", Some("pi-token"), resp_stream_req).await;
        assert_eq!(s_r2, 200);
        assert!(h_r2.to_ascii_lowercase().contains("text/event-stream"));
        assert!(b_r2.contains("response.output_text.delta"));
        assert!(b_r2.contains("resp-stream"));

        {
            let reqs = captured.lock().await;
            assert!(reqs.iter().any(|r| r.path == "/v1/responses"));
        }

        server.shutdown();
        let _ = sj.await;
        upstream_handle.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_proxy_anthropic_messages_native_and_cross_protocol() {
        let (anth_url, anth_captured, anth_handle) = spawn_recording_mock_server(|req| {
            let v: serde_json::Value = serde_json::from_str(&req.body).unwrap_or_default();
            let stream = v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false);
            if stream {
                let sse = concat!(
                    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-sonnet-4-20250514\",\"usage\":{\"input_tokens\":100000,\"cache_read_input_tokens\":800000,\"cache_creation_input_tokens\":100000}}}\n\n",
                    "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"bash\",\"input\":{}}}\n\n",
                    "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"cmd\\\":\\\"ls\\\"}\"}}\n\n",
                    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
                    "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":10000}}\n\n",
                    "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
                );
                (200, "text/event-stream", sse.to_string())
            } else {
                let body = serde_json::json!({
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-20250514",
                    "content": [{ "type": "text", "text": "claude-native-ok" }],
                    "stop_reason": "end_turn",
                    "usage": {
                        "input_tokens": 100000,
                        "cache_read_input_tokens": 800000,
                        "cache_creation_input_tokens": 100000,
                        "output_tokens": 10000
                    }
                });
                (200, "application/json", body.to_string())
            }
        })
        .await;

        let (oai_url, oai_captured, oai_handle) = spawn_recording_mock_server(|req| {
            let v: serde_json::Value = serde_json::from_str(&req.body).unwrap_or_default();
            let stream = v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false);
            if stream {
                let sse = "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"cheap-translated\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":4}}\n\ndata: [DONE]\n\n";
                (200, "text/event-stream", sse.to_string())
            } else {
                let body = serde_json::json!({
                    "id": "c1",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": "cheap-translated" },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 10, "completion_tokens": 4 }
                });
                (200, "application/json", body.to_string())
            }
        })
        .await;

        let dir = std::env::temp_dir().join(format!("mycel-anth-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = MycelConfig {
            context_path: dir.to_string_lossy().to_string(),
            local_max_tokens: 1024,
            ..MycelConfig::default()
        };
        cfg.router.soft_target_daily_usd = 10.0;
        cfg.router.single_call_confirm_usd = 5.0;
        cfg.router.runaway_velocity_usd_5m = 10.0;
        cfg.router.cheap_provider = "openai".to_string();
        cfg.router.cheap_model = "gpt-4o-mini".to_string();
        cfg.providers.insert(
            "anthropic".to_string(),
            crate::config::CustomProviderConfig {
                base_url: Some(anth_url),
                api_key: Some("real-anth-secret".to_string()),
                ..Default::default()
            },
        );
        cfg.providers.insert(
            "openai".to_string(),
            crate::config::CustomProviderConfig {
                base_url: Some(format!("{oai_url}/v1")),
                api_key: Some("real-oai-secret".to_string()),
                ..Default::default()
            },
        );

        let router = AiRouter::cloud_only(&cfg).await.unwrap();
        let proxy_cfg = crate::proxy::ProxyConfig {
            enabled: true,
            listen_addr: "127.0.0.1:0".to_string(),
            allow_non_loopback: false,
            clients: vec![crate::proxy::ProxyClientConfig {
                name: "claude-code".to_string(),
                key: "cc-local-token".to_string(),
                key_env: String::new(),
                mode: crate::proxy::ClientMode::Interactive,
                hard_ceiling_daily_usd: None,
                ..Default::default()
            }],
            ..crate::proxy::ProxyConfig::default()
        };
        let server = Arc::new(
            crate::proxy::ProxyServer::bind(proxy_cfg, router.clone())
                .await
                .unwrap(),
        );
        let addr = server.local_addr();
        let st = Arc::clone(&server);
        let sj = tokio::spawn(async move {
            let _ = st.run().await;
        });

        let anth_payload = serde_json::json!({
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 1024,
            "system": [{ "type": "text", "text": "You are Claude Code.", "cache_control": { "type": "ephemeral" } }],
            "tools": [{
                "name": "bash",
                "description": "Execute shell",
                "input_schema": { "type": "object" },
                "cache_control": { "type": "ephemeral" }
            }],
            "messages": [{ "role": "user", "content": "hi" }]
        })
        .to_string();

        // 1. Native Anthropic /v1/messages using x-api-key + anthropic-version + anthropic-beta
        {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            use tokio::net::TcpStream;
            let mut sock = TcpStream::connect(addr).await.unwrap();
            let req = format!(
                "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: cc-local-token\r\nanthropic-version: 2023-06-01\r\nanthropic-beta: prompt-caching-2024-07-31\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                anth_payload.len(),
                anth_payload
            );
            sock.write_all(req.as_bytes()).await.unwrap();
            let mut resp = Vec::new();
            sock.read_to_end(&mut resp).await.unwrap();
            let resp_str = String::from_utf8_lossy(&resp);
            assert!(resp_str.starts_with("HTTP/1.1 200 OK"), "got: {resp_str}");
            assert!(resp_str.contains("claude-native-ok"));
        }

        // Verify upstream received real Anthropic key, headers, system, tools, cache_control
        {
            let reqs = anth_captured.lock().await;
            assert_eq!(reqs.len(), 1);
            assert_eq!(reqs[0].path, "/v1/messages");
            let hdr_lower = reqs[0].headers.to_ascii_lowercase();
            assert!(hdr_lower.contains("x-api-key: real-anth-secret"));
            assert!(!hdr_lower.contains("cc-local-token"));
            assert!(hdr_lower.contains("anthropic-version: 2023-06-01"));
            assert!(hdr_lower.contains("anthropic-beta: prompt-caching-2024-07-31"));
            let sent: serde_json::Value = serde_json::from_str(&reqs[0].body).unwrap();
            assert_eq!(sent["system"][0]["cache_control"]["type"], "ephemeral");
            assert_eq!(sent["tools"][0]["cache_control"]["type"], "ephemeral");
        }

        // Verify Anthropic cache pricing: $1.065
        let spent = router.cloud_spend_today().await;
        assert!(
            (spent - 1.065).abs() < 1e-6,
            "expected $1.065 for Anthropic cache usage, got {}",
            spent
        );

        // 2. Streaming Anthropic /v1/messages passthrough
        let anth_stream_payload = serde_json::json!({
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 1024,
            "stream": true,
            "messages": [{ "role": "user", "content": "hi" }]
        })
        .to_string();
        let (s_as, h_as, b_as) = http_post_raw(
            addr,
            "/v1/messages",
            Some("cc-local-token"),
            &anth_stream_payload,
        )
        .await;
        assert_eq!(s_as, 200);
        assert!(h_as.to_ascii_lowercase().contains("text/event-stream"));
        assert!(b_as.contains("event: content_block_delta"));
        assert!(b_as.contains("input_json_delta"));
        assert!(b_as.contains("event: message_stop"));

        // 3. Cross-protocol: Anthropic /v1/messages with model="mycel/cheap" -> OpenAI gpt-4o-mini
        let cheap_payload = serde_json::json!({
            "model": "mycel/cheap",
            "max_tokens": 256,
            "system": "Be brief.",
            "messages": [{ "role": "user", "content": "hi" }]
        })
        .to_string();
        let (s_cr, _, b_cr) =
            http_post_raw(addr, "/v1/messages", Some("cc-local-token"), &cheap_payload).await;
        assert_eq!(s_cr, 200, "cross-protocol body: {b_cr}");
        let cr_json: serde_json::Value = serde_json::from_str(&b_cr).unwrap();
        assert_eq!(cr_json["type"], "message");
        assert_eq!(cr_json["content"][0]["text"], "cheap-translated");

        {
            let reqs = oai_captured.lock().await;
            assert_eq!(reqs.len(), 1);
            assert_eq!(reqs[0].path, "/v1/chat/completions");
        }

        server.shutdown();
        let _ = sj.await;
        anth_handle.abort();
        oai_handle.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_proxy_dlp_redact_block_local_only_and_scoped_tier_brokering() {
        let (oai_url, oai_captured, oai_handle) = spawn_recording_mock_server(|req| {
            let v: serde_json::Value = serde_json::from_str(&req.body).unwrap_or_default();
            let user_text = v["messages"][0]["content"].as_str().unwrap_or("");
            let body = serde_json::json!({
                "id": "c1",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": format!("echo:{user_text}") },
                    "finish_reason": "stop"
                }],
                "usage": { "prompt_tokens": 20, "completion_tokens": 10 }
            });
            (200, "application/json", body.to_string())
        })
        .await;

        let dir = std::env::temp_dir().join(format!("mycel-dlp-e2e-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = MycelConfig {
            context_path: dir.to_string_lossy().to_string(),
            local_max_tokens: 1024,
            ..MycelConfig::default()
        };
        cfg.router.soft_target_daily_usd = 10.0;
        cfg.router.cheap_provider = "openai".to_string();
        cfg.router.cheap_model = "gpt-4o-mini".to_string();
        cfg.router.frontier_provider = "openai".to_string();
        cfg.router.frontier_model = "gpt-4o".to_string();
        cfg.providers.insert(
            "openai".to_string(),
            crate::config::CustomProviderConfig {
                base_url: Some(format!("{oai_url}/v1")),
                api_key: Some("host-upstream-provider-secret".to_string()),
                ..Default::default()
            },
        );

        let router = AiRouter::cloud_only(&cfg).await.unwrap();
        let proxy_cfg = crate::proxy::ProxyConfig {
            enabled: true,
            listen_addr: "127.0.0.1:0".to_string(),
            allow_non_loopback: false,
            token: "global-proxy-token".to_string(),
            clients: vec![
                crate::proxy::ProxyClientConfig {
                    name: "redactor".to_string(),
                    key: "tok-redact".to_string(),
                    dlp_action: Some(crate::policy::dlp::DlpAction::Redact),
                    allowed_tiers: Some(vec!["cheap".to_string(), "frontier".to_string()]),
                    ..Default::default()
                },
                crate::proxy::ProxyClientConfig {
                    name: "blocker".to_string(),
                    key: "tok-block".to_string(),
                    dlp_action: Some(crate::policy::dlp::DlpAction::Block),
                    ..Default::default()
                },
                crate::proxy::ProxyClientConfig {
                    name: "cheap-only".to_string(),
                    key: "tok-cheap".to_string(),
                    dlp_action: Some(crate::policy::dlp::DlpAction::LocalOnly),
                    allowed_tiers: Some(vec!["cheap".to_string()]),
                    ..Default::default()
                },
            ],
            ..crate::proxy::ProxyConfig::default()
        };

        let server = Arc::new(
            crate::proxy::ProxyServer::bind(proxy_cfg, router.clone())
                .await
                .unwrap(),
        );
        let addr = server.local_addr();
        let st = Arc::clone(&server);
        let sj = tokio::spawn(async move {
            let _ = st.run().await;
        });

        let raw_secret = "sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWx";

        // 1. DlpAction::Redact scrubs secret before upstream, returns X-Mycel-Dlp-Hits: 1,
        //    and injects host-side upstream key without leaking client token.
        let redact_payload = serde_json::json!({
            "model": "mycel/frontier",
            "messages": [{"role": "user", "content": format!("Check key {raw_secret}")}]
        })
        .to_string();
        let (s1, h1, b1) = http_post_raw(
            addr,
            "/v1/chat/completions",
            Some("tok-redact"),
            &redact_payload,
        )
        .await;
        assert_eq!(s1, 200, "body: {b1}");
        assert!(h1.to_ascii_lowercase().contains("x-mycel-dlp-hits: 1"));
        assert!(!b1.contains(raw_secret));
        assert!(b1.contains("<<MYCEL_SEC_1>>"));

        {
            let reqs = oai_captured.lock().await;
            assert_eq!(reqs.len(), 1);
            assert!(!reqs[0].body.contains(raw_secret));
            assert!(reqs[0].body.contains("<<MYCEL_SEC_1>>"));
            let hdr_lower = reqs[0].headers.to_ascii_lowercase();
            assert!(hdr_lower.contains("authorization: bearer host-upstream-provider-secret"));
            assert!(!hdr_lower.contains("tok-redact"));
        }

        // 2. Request header X-Mycel-Dlp-Rehydrate: true CANNOT escalate rehydration when disabled in config.
        {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            use tokio::net::TcpStream;
            let mut sock = TcpStream::connect(addr).await.unwrap();
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer tok-redact\r\nX-Mycel-Dlp-Rehydrate: true\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                redact_payload.len(),
                redact_payload
            );
            sock.write_all(req.as_bytes()).await.unwrap();
            let mut resp = Vec::new();
            sock.read_to_end(&mut resp).await.unwrap();
            let resp_str = String::from_utf8_lossy(&resp);
            assert!(resp_str.starts_with("HTTP/1.1 200 OK"));
            assert!(
                !resp_str.contains(raw_secret),
                "client header must not override disabled host DLP rehydration"
            );
            assert!(resp_str.contains("<<MYCEL_SEC_1>>"));
        }

        // 3. DlpAction::Block refuses with 403 + X-Mycel-Dlp-Hits: 1 and zero upstream calls.
        let hits_before_block = oai_captured.lock().await.len();
        let (s2, h2, _) = http_post_raw(
            addr,
            "/v1/chat/completions",
            Some("tok-block"),
            &redact_payload,
        )
        .await;
        assert_eq!(s2, 403);
        assert!(h2.to_ascii_lowercase().contains("x-mycel-dlp-hits: 1"));
        assert_eq!(oai_captured.lock().await.len(), hits_before_block);

        // 4. DlpAction::LocalOnly with local unavailable refuses with 403 + X-Mycel-Dlp-Hits: 1.
        let (s3, h3, _) = http_post_raw(
            addr,
            "/v1/chat/completions",
            Some("tok-cheap"),
            &redact_payload,
        )
        .await;
        assert_eq!(s3, 403);
        assert!(h3.to_ascii_lowercase().contains("x-mycel-dlp-hits: 1"));
        assert_eq!(oai_captured.lock().await.len(), hits_before_block);

        // 5. Scoped allowed_tiers refuses frontier for cheap-only client (403), allows cheap (200).
        let frontier_clean = serde_json::json!({
            "model": "mycel/frontier",
            "messages": [{"role": "user", "content": "How do I read a .env file?"}]
        })
        .to_string();
        let (s4, _, _) = http_post_raw(
            addr,
            "/v1/chat/completions",
            Some("tok-cheap"),
            &frontier_clean,
        )
        .await;
        assert_eq!(s4, 403);

        let cheap_clean = serde_json::json!({
            "model": "mycel/cheap",
            "messages": [{"role": "user", "content": "How do I read a .env file?"}]
        })
        .to_string();
        let (s5, h5, _) = http_post_raw(
            addr,
            "/v1/chat/completions",
            Some("tok-cheap"),
            &cheap_clean,
        )
        .await;
        assert_eq!(s5, 200);
        assert!(!h5.to_ascii_lowercase().contains("x-mycel-dlp-hits"));

        // 6. Global proxy token also works for ordinary coding prompt.
        let (s6, _, _) = http_post_raw(
            addr,
            "/v1/chat/completions",
            Some("global-proxy-token"),
            &frontier_clean,
        )
        .await;
        assert_eq!(s6, 200);

        server.shutdown();
        let _ = sj.await;
        oai_handle.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_proxy_interactive_session_preempts_background_on_local_gpu() {
        let (addr, _recorded) = spawn_mock_llama_cpp_server(true, true).await;
        let closed_ollama = closed_localhost_url().await;
        let mut config = offline_test_config(
            LocalBackend::LlamaCpp,
            format!("http://{}/v1", addr),
            closed_ollama,
        );
        config.router.local_max_concurrent = 1;

        let router = AiRouter::new(&config).await.unwrap();
        assert_eq!(router.local_gpu_queue().max_concurrent(), 1);

        // Hold the sole local GPU slot so subsequent requests must queue.
        let held = router
            .local_gpu_queue()
            .acquire(InferencePriority::Normal)
            .await;

        let completion_order = Arc::new(std::sync::Mutex::new(Vec::new()));

        let bg_router = router.clone();
        let bg_order = Arc::clone(&completion_order);
        let bg_task = tokio::spawn(async move {
            let outcome = bg_router
                .execute_proxy_request(crate::proxy::ProxyRequest {
                    client_name: "cron-agent".to_string(),
                    client_mode: crate::proxy::ClientMode::Unattended,
                    protocol: crate::proxy::ProxyProtocol::OpenAiChat,
                    requested_model: "mycel/local".to_string(),
                    raw_payload: serde_json::json!({
                        "model": "mycel/local",
                        "messages": [{"role": "user", "content": "cron summary"}]
                    }),
                    routing_query: "cron summary".to_string(),
                    estimated_prompt_tokens: 4,
                    max_tokens: 64,
                    ..Default::default()
                })
                .await;
            assert!(matches!(
                outcome,
                crate::proxy::ProxyExecutionOutcome::Complete {
                    status_code: 200,
                    ..
                }
            ));
            bg_order.lock().unwrap().push("background");
        });

        while router.local_queue_stats().queued_background < 1 {
            tokio::task::yield_now().await;
        }

        let int_router = router.clone();
        let int_order = Arc::clone(&completion_order);
        let int_task = tokio::spawn(async move {
            let outcome = int_router
                .execute_proxy_request(crate::proxy::ProxyRequest {
                    client_name: "pi-tui".to_string(),
                    client_mode: crate::proxy::ClientMode::Interactive,
                    protocol: crate::proxy::ProxyProtocol::OpenAiChat,
                    requested_model: "mycel/local".to_string(),
                    raw_payload: serde_json::json!({
                        "model": "mycel/local",
                        "messages": [{"role": "user", "content": "interactive prompt"}]
                    }),
                    routing_query: "interactive prompt".to_string(),
                    estimated_prompt_tokens: 4,
                    max_tokens: 64,
                    ..Default::default()
                })
                .await;
            assert!(matches!(
                outcome,
                crate::proxy::ProxyExecutionOutcome::Complete {
                    status_code: 200,
                    ..
                }
            ));
            int_order.lock().unwrap().push("interactive");
        });

        while router.local_queue_stats().queued_interactive < 1 {
            tokio::task::yield_now().await;
        }

        // Release slot -> Interactive harness must run before queued Background/Unattended job.
        drop(held);
        int_task.await.unwrap();
        bg_task.await.unwrap();

        assert_eq!(
            *completion_order.lock().unwrap(),
            vec!["interactive", "background"]
        );
        assert_eq!(router.local_queue_stats().in_flight, 0);
        let _ = std::fs::remove_dir_all(&config.context_path);
    }

    #[tokio::test]
    async fn test_proxy_peer_local_routing_and_sensitive_overflow() {
        let (peer_url, peer_captured, peer_handle) = spawn_recording_mock_server(|req| {
            let v: serde_json::Value = serde_json::from_str(&req.body).unwrap_or_default();
            let model = v["model"].as_str().unwrap_or("");
            let body = serde_json::json!({
                "id": "peer-1",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": format!("peer-ok:{model}") },
                    "finish_reason": "stop"
                }],
                "usage": { "prompt_tokens": 12, "completion_tokens": 6 }
            });
            (200, "application/json", body.to_string())
        })
        .await;

        let (cloud_url, cloud_captured, cloud_handle) = spawn_recording_mock_server(|_req| {
            let body = serde_json::json!({
                "id": "cloud-1",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": "cloud-ok" },
                    "finish_reason": "stop"
                }],
                "usage": { "prompt_tokens": 10, "completion_tokens": 5 }
            });
            (200, "application/json", body.to_string())
        })
        .await;

        let (mut cfg, dir) = cloud_test_config(format!("{cloud_url}/v1"), "gpt-4o");
        cfg.router.peer_local_url = Some(format!("{peer_url}/v1"));
        cfg.router.allow_peer_local_for_sensitive = false;
        cfg.dlp.action = crate::policy::dlp::DlpAction::LocalOnly;

        // 1. Local unavailable + peer_local_url configured -> auto routes to PeerLocal (model "mesh") without touching cloud.
        let router_strict = AiRouter::cloud_only(&cfg).await.unwrap();
        let auto_outcome = router_strict
            .execute_proxy_request(crate::proxy::ProxyRequest {
                client_name: "pi".to_string(),
                protocol: crate::proxy::ProxyProtocol::OpenAiChat,
                requested_model: "mycel/auto".to_string(),
                raw_payload: serde_json::json!({
                    "model": "mycel/auto",
                    "messages": [{"role": "user", "content": "summarize Cargo.toml"}]
                }),
                routing_query: "summarize Cargo.toml".to_string(),
                estimated_prompt_tokens: 5,
                max_tokens: 64,
                ..Default::default()
            })
            .await;
        match auto_outcome {
            crate::proxy::ProxyExecutionOutcome::Complete {
                meta,
                status_code,
                body,
                ..
            } => {
                assert_eq!(status_code, 200);
                assert_eq!(meta.tier, "peer_local");
                assert_eq!(meta.model, "mesh");
                let text = String::from_utf8_lossy(&body);
                assert!(text.contains("peer-ok:mesh"), "got {text}");
            }
            _ => panic!("expected Complete from PeerLocal"),
        }
        assert_eq!(cloud_captured.lock().await.len(), 0);
        assert_eq!(peer_captured.lock().await.len(), 1);

        // 2. Sensitive prompt with allow_peer_local_for_sensitive=false -> 403 and zero calls to peer or cloud.
        let blocked_outcome = router_strict
            .execute_proxy_request(crate::proxy::ProxyRequest {
                client_name: "pi".to_string(),
                protocol: crate::proxy::ProxyProtocol::OpenAiChat,
                requested_model: "mycel/auto".to_string(),
                raw_payload: serde_json::json!({
                    "model": "mycel/auto",
                    "messages": [{"role": "user", "content": "use sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWx"}]
                }),
                routing_query: "use sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWx".to_string(),
                estimated_prompt_tokens: 8,
                max_tokens: 64,
                ..Default::default()
            })
            .await;
        assert!(matches!(
            blocked_outcome,
            crate::proxy::ProxyExecutionOutcome::ServiceError {
                status_code: 403,
                ..
            }
        ));
        assert_eq!(cloud_captured.lock().await.len(), 0);
        assert_eq!(peer_captured.lock().await.len(), 1);

        // 3. Sensitive prompt with allow_peer_local_for_sensitive=true -> routes to trusted PeerLocal (never public cloud).
        cfg.router.allow_peer_local_for_sensitive = true;
        cfg.router.peer_local_model = Some("qwen3:32b".to_string());
        let router_trusted = AiRouter::cloud_only(&cfg).await.unwrap();
        let trusted_outcome = router_trusted
            .execute_proxy_request(crate::proxy::ProxyRequest {
                client_name: "pi".to_string(),
                protocol: crate::proxy::ProxyProtocol::OpenAiChat,
                requested_model: "mycel/frontier".to_string(),
                raw_payload: serde_json::json!({
                    "model": "mycel/frontier",
                    "messages": [{"role": "user", "content": "use sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWx"}]
                }),
                routing_query: "use sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWx".to_string(),
                estimated_prompt_tokens: 8,
                max_tokens: 64,
                ..Default::default()
            })
            .await;
        match trusted_outcome {
            crate::proxy::ProxyExecutionOutcome::Complete {
                meta,
                status_code,
                body,
                ..
            } => {
                assert_eq!(status_code, 200);
                assert_eq!(meta.tier, "peer_local");
                assert_eq!(meta.model, "qwen3:32b");
                let text = String::from_utf8_lossy(&body);
                assert!(text.contains("peer-ok:qwen3:32b"), "got {text}");
            }
            _ => panic!("expected Complete from trusted PeerLocal"),
        }
        assert_eq!(cloud_captured.lock().await.len(), 0);
        assert_eq!(peer_captured.lock().await.len(), 2);

        peer_handle.abort();
        cloud_handle.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_empty_ollama_tags_treated_as_unavailable_and_falls_back_to_cloud() {
        let (ollama_url, ollama_captured, ollama_handle) = spawn_recording_mock_server(|req| {
            if req.path == "/api/tags" {
                (200, "application/json", r#"{"models":[]}"#.to_string())
            } else {
                (
                    404,
                    "application/json",
                    r#"{"error":"model not found"}"#.to_string(),
                )
            }
        })
        .await;

        let (cloud_url, cloud_captured, cloud_handle) = spawn_recording_mock_server(|_req| {
            let body = serde_json::json!({
                "id": "cloud-fallback-1",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": "cloud-fallback-ok" },
                    "finish_reason": "stop"
                }],
                "usage": { "prompt_tokens": 10, "completion_tokens": 5 }
            });
            (200, "application/json", body.to_string())
        })
        .await;

        let (mut cfg, dir) = cloud_test_config(format!("{cloud_url}/v1"), "gpt-4o");
        cfg.local_backend = LocalBackend::Ollama;
        cfg.ollama_url = ollama_url;
        cfg.llama_cpp_url = closed_localhost_url().await;

        let router = AiRouter::new(&cfg).await.unwrap();
        assert!(
            !router.is_local_available(),
            "Ollama with {{\"models\":[]}} must report local as unavailable"
        );
        assert_eq!(router.active_local_backend(), None);

        // `auto` proxy request must fall back cleanly to cloud instead of hitting Ollama and returning 502/404.
        let outcome = router
            .execute_proxy_request(crate::proxy::ProxyRequest {
                client_name: "test-client".to_string(),
                protocol: crate::proxy::ProxyProtocol::OpenAiChat,
                requested_model: "auto".to_string(),
                raw_payload: serde_json::json!({
                    "model": "auto",
                    "messages": [{"role": "user", "content": "hi"}]
                }),
                routing_query: "hi".to_string(),
                estimated_prompt_tokens: 2,
                max_tokens: 64,
                ..Default::default()
            })
            .await;

        match outcome {
            crate::proxy::ProxyExecutionOutcome::Complete {
                status_code,
                meta,
                body,
                ..
            } => {
                assert_eq!(status_code, 200);
                assert_eq!(meta.tier, "cheap");
                assert!(String::from_utf8_lossy(&body).contains("cloud-fallback-ok"));
            }
            other => panic!(
                "expected cloud fallback Complete, got {:?}",
                match other {
                    crate::proxy::ProxyExecutionOutcome::ServiceError {
                        status_code,
                        message,
                    } => {
                        format!("ServiceError({status_code}: {message})")
                    }
                    _ => "other".to_string(),
                }
            ),
        }

        assert_eq!(cloud_captured.lock().await.len(), 1);
        assert!(
            ollama_captured
                .lock()
                .await
                .iter()
                .all(|r| r.path == "/api/tags"),
            "must not dispatch inference requests to empty Ollama"
        );

        ollama_handle.abort();
        cloud_handle.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_non_empty_ollama_tags_and_local_enabled_false() {
        let (ollama_url, _captured, ollama_handle) = spawn_recording_mock_server(|req| {
            if req.path == "/api/tags" {
                (
                    200,
                    "application/json",
                    r#"{"models":[{"name":"qwen3:8b"}]}"#.to_string(),
                )
            } else {
                (404, "application/json", "{}".to_string())
            }
        })
        .await;

        let mut cfg = offline_test_config(
            LocalBackend::Ollama,
            closed_localhost_url().await,
            ollama_url,
        );
        cfg.local_model = "qwen3:8b".to_string();

        let router_on = AiRouter::new(&cfg).await.unwrap();
        assert!(router_on.is_local_available());
        assert_eq!(router_on.active_local_backend(), Some("ollama"));

        let dir = std::path::PathBuf::from(&cfg.context_path);
        let _ = std::fs::remove_dir_all(&dir);

        cfg.ai.local_enabled = false;
        cfg.context_path = std::env::temp_dir()
            .join(format!("mycel-test-{}", uuid::Uuid::new_v4()))
            .to_string_lossy()
            .to_string();
        let router_off = AiRouter::new(&cfg).await.unwrap();
        assert!(!router_off.is_local_available());
        assert_eq!(router_off.active_local_backend(), None);

        ollama_handle.abort();
        let _ = std::fs::remove_dir_all(&cfg.context_path);
    }

    #[tokio::test]
    async fn test_fylgia_and_legacy_model_aliases_route_correctly() {
        let (local_addr, local_captured) = spawn_mock_llama_cpp_server(true, true).await;
        let (cloud_url, cloud_captured, cloud_handle) = spawn_counting_mock_openai(
            "data: [DONE]\n\n",
            r#"{"choices":[{"message":{"role":"assistant","content":"cloud-ok"}}],"usage":{"prompt_tokens":5,"completion_tokens":3}}"#,
        )
        .await;

        let dir = std::env::temp_dir().join(format!("fylgia-alias-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = MycelConfig {
            context_path: dir.to_string_lossy().to_string(),
            local_backend: LocalBackend::LlamaCpp,
            llama_cpp_url: format!("http://{local_addr}/v1"),
            ollama_url: closed_localhost_url().await,
            local_model: "qwen3:8b".to_string(),
            cloud_provider: "openai".to_string(),
            cloud_model: "gpt-4o".to_string(),
            ..MycelConfig::default()
        };
        cfg.router.cheap_provider = "openai".to_string();
        cfg.router.cheap_model = "gpt-4o-mini".to_string();
        cfg.router.frontier_provider = "openai".to_string();
        cfg.router.frontier_model = "gpt-4o".to_string();
        cfg.router.peer_local_url = Some(format!("http://{local_addr}/v1"));
        cfg.providers.insert(
            "openai".to_string(),
            crate::config::CustomProviderConfig {
                base_url: Some(cloud_url),
                api_key: Some("test-key".to_string()),
                ..Default::default()
            },
        );

        let router = AiRouter::new(&cfg).await.unwrap();

        for (alias, expected_tier) in [
            ("fylgia/local", "local"),
            ("mycel/local", "local"),
            ("fylgia/peer-local", "peer_local"),
            ("fylgia/peer_local", "peer_local"),
            ("mycel/peer-local", "peer_local"),
            ("fylgia/cheap", "cheap"),
            ("mycel/cheap", "cheap"),
            ("fylgia/frontier", "frontier"),
            ("mycel/frontier", "frontier"),
            ("fylgia/auto", "local"),
            ("auto", "local"),
            ("mycel/auto", "local"),
        ] {
            let outcome = router
                .execute_proxy_request(crate::proxy::ProxyRequest {
                    client_name: "test".to_string(),
                    protocol: crate::proxy::ProxyProtocol::OpenAiChat,
                    requested_model: alias.to_string(),
                    raw_payload: serde_json::json!({
                        "model": alias,
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 16
                    }),
                    routing_query: "hi".to_string(),
                    estimated_prompt_tokens: 4,
                    max_tokens: 16,
                    ..Default::default()
                })
                .await;
            match outcome {
                crate::proxy::ProxyExecutionOutcome::Complete {
                    meta, status_code, ..
                } => {
                    assert_eq!(status_code, 200, "alias {alias} failed");
                    assert_eq!(meta.tier, expected_tier, "alias {alias} wrong tier");
                }
                _ => panic!("expected Complete for alias {alias}"),
            }
        }

        assert!(local_captured.lock().await.len() >= 8);
        assert_eq!(cloud_captured.load(std::sync::atomic::Ordering::SeqCst), 4);
        cloud_handle.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_failed_4xx_5xx_upstream_releases_spend_reservation_zero_cost() {
        for status_code in [404u16, 500u16, 401u16, 429u16] {
            let (base_url, _captured, handle) = spawn_recording_mock_server(move |_req| {
                let body = serde_json::json!({
                    "error": { "message": format!("mock {status_code}") }
                })
                .to_string();
                (status_code, "application/json", body)
            })
            .await;

            let (cfg, dir) = cloud_test_config(format!("{base_url}/v1"), "gpt-4o");
            let router = AiRouter::cloud_only_with_env(&cfg, |_| None).await.unwrap();

            let outcome = router
                .execute_proxy_request(crate::proxy::ProxyRequest {
                    client_name: "test-client".to_string(),
                    protocol: crate::proxy::ProxyProtocol::OpenAiChat,
                    requested_model: "auto".to_string(),
                    raw_payload: serde_json::json!({
                        "model": "auto",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 100
                    }),
                    routing_query: "hi".to_string(),
                    estimated_prompt_tokens: 10,
                    max_tokens: 100,
                    ..Default::default()
                })
                .await;

            match outcome {
                crate::proxy::ProxyExecutionOutcome::Complete {
                    meta,
                    status_code: returned_status,
                    ..
                } => {
                    assert_eq!(returned_status, status_code);
                    assert_eq!(meta.spend_today_usd, 0.0);
                }
                _ => panic!("expected Complete error payload for {status_code}"),
            }

            let spent = router.cloud_spend_today().await;
            assert_eq!(
                spent, 0.0,
                "failed {status_code} response must charge $0.00, got {spent}"
            );
            let report = router.spend_report();
            assert_eq!(report.spent_today_usd, 0.0);
            assert_eq!(report.spent_month_usd, 0.0);
            assert_eq!(report.in_flight_usd, 0.0);

            handle.abort();
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[tokio::test]
    async fn test_cross_provider_failover_on_404_429_5xx_and_respects_pinned_model() {
        // Primary: venice (returns 404), Fallback 1: anthropic (returns 503), Fallback 2: openai (returns 200)
        let (venice_url, venice_reqs, venice_handle) = spawn_recording_mock_server(|_req| {
            (
                404,
                "application/json",
                r#"{"error":{"message":"model retired"}}"#.to_string(),
            )
        })
        .await;
        let (anth_url, anth_reqs, anth_handle) = spawn_recording_mock_server(|_req| {
            (
                503,
                "application/json",
                r#"{"error":{"message":"overloaded"}}"#.to_string(),
            )
        })
        .await;
        let (oai_url, oai_reqs, oai_handle) = spawn_recording_mock_server(|req| {
            let v: serde_json::Value = serde_json::from_str(&req.body).unwrap_or_default();
            let model = v["model"].as_str().unwrap_or("");
            let body = serde_json::json!({
                "id": "chatcmpl-failover",
                "object": "chat.completion",
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": format!("ok-from-{model}") },
                    "finish_reason": "stop"
                }],
                "usage": { "prompt_tokens": 100, "completion_tokens": 20 }
            });
            (200, "application/json", body.to_string())
        })
        .await;

        let dir = std::env::temp_dir().join(format!("mycel-failover-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = MycelConfig {
            context_path: dir.to_string_lossy().to_string(),
            cloud_provider: "venice".to_string(),
            ..MycelConfig::default()
        };
        cfg.providers.insert(
            "venice".to_string(),
            crate::config::CustomProviderConfig {
                base_url: Some(format!("{venice_url}/v1")),
                api_key: Some("v-key".to_string()),
                ..Default::default()
            },
        );
        cfg.providers.insert(
            "anthropic".to_string(),
            crate::config::CustomProviderConfig {
                base_url: Some(anth_url),
                api_key: Some("a-key".to_string()),
                ..Default::default()
            },
        );
        cfg.providers.insert(
            "openai".to_string(),
            crate::config::CustomProviderConfig {
                base_url: Some(format!("{oai_url}/v1")),
                api_key: Some("o-key".to_string()),
                ..Default::default()
            },
        );

        let router = AiRouter::cloud_only_with_env(&cfg, |_| None).await.unwrap();

        // 1. Unpinned `auto` fails over venice(404) -> anthropic(503) -> openai(200)
        let outcome = router
            .execute_proxy_request(crate::proxy::ProxyRequest {
                client_name: "test".to_string(),
                protocol: crate::proxy::ProxyProtocol::OpenAiChat,
                requested_model: "auto".to_string(),
                raw_payload: serde_json::json!({
                    "model": "auto",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 64
                }),
                routing_query: "hello".to_string(),
                estimated_prompt_tokens: 4,
                max_tokens: 64,
                ..Default::default()
            })
            .await;

        match outcome {
            crate::proxy::ProxyExecutionOutcome::Complete {
                meta,
                status_code,
                body,
                ..
            } => {
                assert_eq!(status_code, 200);
                assert_eq!(meta.model, "gpt-4o-mini");
                assert!(String::from_utf8_lossy(&body).contains("ok-from-gpt-4o-mini"));
            }
            _ => panic!("expected failover Complete 200 from openai"),
        }
        assert_eq!(venice_reqs.lock().await.len(), 1);
        assert_eq!(anth_reqs.lock().await.len(), 1);
        assert_eq!(oai_reqs.lock().await.len(), 1);

        // Only openai's actual usage was charged; venice(404) and anthropic(503) charged $0.00.
        let expected_oai = spend::pricing_for("gpt-4o-mini").cost_usd_usage(spend::TokenUsage {
            input_tokens: 100,
            output_tokens: 20,
            ..Default::default()
        });
        assert!((router.cloud_spend_today().await - expected_oai).abs() < 1e-9);

        // 2. Explicit pinned provider/model does NOT fail over
        let pinned_outcome = router
            .execute_proxy_request(crate::proxy::ProxyRequest {
                client_name: "test".to_string(),
                protocol: crate::proxy::ProxyProtocol::OpenAiChat,
                requested_model: "venice/llama-3.3-70b".to_string(),
                raw_payload: serde_json::json!({
                    "model": "venice/llama-3.3-70b",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 64
                }),
                routing_query: "hello".to_string(),
                estimated_prompt_tokens: 4,
                max_tokens: 64,
                ..Default::default()
            })
            .await;

        match pinned_outcome {
            crate::proxy::ProxyExecutionOutcome::Complete { status_code, .. } => {
                assert_eq!(status_code, 404);
            }
            _ => panic!("expected 404 when explicit provider/model is pinned"),
        }
        assert_eq!(venice_reqs.lock().await.len(), 2);
        assert_eq!(anth_reqs.lock().await.len(), 1);
        assert_eq!(oai_reqs.lock().await.len(), 1);

        venice_handle.abort();
        anth_handle.abort();
        oai_handle.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_live_provider_hot_switch_reflected_immediately_in_proxy() {
        let (or_url, or_reqs, or_handle) = spawn_recording_mock_server(|req| {
            let v: serde_json::Value = serde_json::from_str(&req.body).unwrap_or_default();
            let model = v["model"].as_str().unwrap_or("");
            let body = serde_json::json!({
                "id": "or-1",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": format!("openrouter:{model}") },
                    "finish_reason": "stop"
                }],
                "usage": { "prompt_tokens": 10, "completion_tokens": 5 }
            });
            (200, "application/json", body.to_string())
        })
        .await;

        let (venice_url, venice_reqs, venice_handle) = spawn_recording_mock_server(|req| {
            let v: serde_json::Value = serde_json::from_str(&req.body).unwrap_or_default();
            let model = v["model"].as_str().unwrap_or("");
            let body = serde_json::json!({
                "id": "ven-1",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": format!("venice:{model}") },
                    "finish_reason": "stop"
                }],
                "usage": { "prompt_tokens": 10, "completion_tokens": 5 }
            });
            (200, "application/json", body.to_string())
        })
        .await;

        let dir = std::env::temp_dir().join(format!("mycel-hotswitch-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = MycelConfig {
            context_path: dir.to_string_lossy().to_string(),
            cloud_provider: "openrouter".to_string(),
            ..MycelConfig::default()
        };
        cfg.providers.insert(
            "openrouter".to_string(),
            crate::config::CustomProviderConfig {
                base_url: Some(format!("{or_url}/v1")),
                api_key: Some("or-key".to_string()),
                ..Default::default()
            },
        );
        cfg.providers.insert(
            "venice".to_string(),
            crate::config::CustomProviderConfig {
                base_url: Some(format!("{venice_url}/v1")),
                api_key: Some("ven-key".to_string()),
                ..Default::default()
            },
        );

        let router = AiRouter::cloud_only_with_env(&cfg, |_| None).await.unwrap();

        // Bind a live ProxyServer sharing `router`
        let proxy_cfg = crate::proxy::ProxyConfig {
            enabled: true,
            listen_addr: "127.0.0.1:0".to_string(),
            allow_non_loopback: false,
            clients: vec![crate::proxy::ProxyClientConfig {
                name: "default".to_string(),
                key: "hot-tok".to_string(),
                ..Default::default()
            }],
            ..crate::proxy::ProxyConfig::default()
        };
        let server = Arc::new(
            crate::proxy::ProxyServer::bind(proxy_cfg, router.clone())
                .await
                .unwrap(),
        );
        let addr = server.local_addr();
        let st = Arc::clone(&server);
        let sj = tokio::spawn(async move {
            let _ = st.run().await;
        });

        let payload =
            r#"{"model":"auto","messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#;

        // 1. Initial provider is openrouter (cheap model openai/gpt-4o-mini)
        let (s1, h1, b1) =
            http_post_raw(addr, "/v1/chat/completions", Some("hot-tok"), payload).await;
        assert_eq!(s1, 200, "body: {b1}");
        assert!(b1.contains("openrouter:openai/gpt-4o-mini"));
        assert!(h1
            .to_ascii_lowercase()
            .contains("x-mycel-model: openai/gpt-4o-mini"));
        assert_eq!(or_reqs.lock().await.len(), 1);
        assert_eq!(venice_reqs.lock().await.len(), 0);

        // 2. Live switch via AiRouter::set_cloud_provider (same method IPC `fylgia provider` invokes)
        router
            .set_cloud_provider("venice", Some("llama-3.3-70b"))
            .await
            .unwrap();

        // 3. Next proxy request immediately routes to venice / llama-3.3-70b without restart!
        let (s2, h2, b2) =
            http_post_raw(addr, "/v1/chat/completions", Some("hot-tok"), payload).await;
        assert_eq!(s2, 200, "body: {b2}");
        assert!(b2.contains("venice:llama-3.3-70b"));
        assert!(h2
            .to_ascii_lowercase()
            .contains("x-mycel-model: llama-3.3-70b"));
        assert_eq!(or_reqs.lock().await.len(), 1);
        assert_eq!(venice_reqs.lock().await.len(), 1);

        // 4. `execute_proxy_request` directly also uses venice/llama-3.3-70b for fylgia/frontier
        let outcome = router
            .execute_proxy_request(crate::proxy::ProxyRequest {
                client_name: "default".to_string(),
                protocol: crate::proxy::ProxyProtocol::OpenAiChat,
                requested_model: "fylgia/frontier".to_string(),
                raw_payload: serde_json::json!({
                    "model": "fylgia/frontier",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 16
                }),
                routing_query: "hi".to_string(),
                estimated_prompt_tokens: 4,
                max_tokens: 16,
                ..Default::default()
            })
            .await;
        match outcome {
            crate::proxy::ProxyExecutionOutcome::Complete {
                meta,
                status_code,
                body,
                ..
            } => {
                assert_eq!(status_code, 200);
                assert_eq!(meta.model, "llama-3.3-70b");
                assert!(String::from_utf8_lossy(&body).contains("venice:llama-3.3-70b"));
            }
            _ => panic!("expected Complete from venice after hot-switch"),
        }
        assert_eq!(venice_reqs.lock().await.len(), 2);

        server.shutdown();
        let _ = sj.await;
        or_handle.abort();
        venice_handle.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_claude_code_large_max_tokens_routed_no_runaway_paused_and_preserves_accounting() {
        let (venice_url, venice_reqs, venice_handle) = spawn_recording_mock_server(|req| {
            let v: serde_json::Value = serde_json::from_str(&req.body).unwrap_or_default();
            let model = v["model"].as_str().unwrap_or("");
            let body = serde_json::json!({
                "id": "ven-cc-1",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": format!("ok:{model}") },
                    "finish_reason": "stop"
                }],
                "usage": { "prompt_tokens": 120, "completion_tokens": 25 }
            });
            (200, "application/json", body.to_string())
        })
        .await;

        let dir =
            std::env::temp_dir().join(format!("fylgia-cc-preflight-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut cfg = MycelConfig {
            context_path: dir.to_string_lossy().to_string(),
            cloud_provider: "venice".to_string(),
            cloud_model: "llama-3.3-70b".to_string(),
            ..MycelConfig::default()
        };
        // Default velocity/single-call thresholds that previously tripped on phantom $9.82 estimate
        cfg.router.soft_target_daily_usd = 5.0;
        cfg.router.single_call_confirm_usd = 0.75;
        cfg.router.runaway_velocity_usd_5m = 2.50;
        cfg.providers.insert(
            "venice".to_string(),
            crate::config::CustomProviderConfig {
                base_url: Some(format!("{venice_url}/v1")),
                api_key: Some("ven-key".to_string()),
                ..Default::default()
            },
        );

        let router = AiRouter::cloud_only_with_env(&cfg, |_| None).await.unwrap();

        // 1. Claude Code sends `claude-opus-5-5` with `max_tokens: 128000` on `/v1/messages`,
        // routed through Venice `llama-3.3-70b`. Must resolve to `llama-3.3-70b` and succeed (not 402 runaway_paused).
        let outcome = router
            .execute_proxy_request(crate::proxy::ProxyRequest {
                client_name: "claude-code".to_string(),
                protocol: crate::proxy::ProxyProtocol::AnthropicMessages,
                requested_model: "claude-opus-5-5".to_string(),
                raw_payload: serde_json::json!({
                    "model": "claude-opus-5-5",
                    "max_tokens": 128000,
                    "messages": [{"role": "user", "content": "hi"}]
                }),
                routing_query: "hi".to_string(),
                estimated_prompt_tokens: 5,
                max_tokens: 128000,
                ..Default::default()
            })
            .await;

        match outcome {
            crate::proxy::ProxyExecutionOutcome::Complete {
                meta,
                status_code,
                body,
                ..
            } => {
                assert_eq!(status_code, 200);
                assert_eq!(meta.tier, "frontier");
                assert_eq!(meta.model, "llama-3.3-70b");
                assert!(String::from_utf8_lossy(&body).contains("ok:llama-3.3-70b"));
            }
            crate::proxy::ProxyExecutionOutcome::PaymentRequired {
                error_type,
                message,
                ..
            } => panic!("unexpected 402 {error_type}: {message}"),
            crate::proxy::ProxyExecutionOutcome::ServiceError {
                status_code,
                message,
            } => panic!("unexpected {status_code}: {message}"),
            crate::proxy::ProxyExecutionOutcome::Stream { .. } => {
                panic!("unexpected Stream outcome for non-streaming request")
            }
        }

        let reqs = venice_reqs.lock().await;
        assert_eq!(reqs.len(), 1);
        let sent: serde_json::Value = serde_json::from_str(&reqs[0].body).unwrap();
        assert_eq!(sent["model"], "llama-3.3-70b");
        drop(reqs);

        // Actual token accounting uses `llama-3.3-70b` pricing for 120 in + 25 out.
        let expected_cost = spend::pricing_for("llama-3.3-70b").cost_usd_usage(spend::TokenUsage {
            input_tokens: 120,
            output_tokens: 25,
            ..Default::default()
        });
        assert!((router.cloud_spend_today().await - expected_cost).abs() < 1e-9);

        // 2. Even on an expensive Opus model (`claude-opus-4-6`), capped pre-flight output tokens (8192)
        // keep a short prompt with `max_tokens: 128000` under $0.75 / $2.50, while hard-ceiling still blocks when tight.
        let (anth_url, anth_reqs, anth_handle) = spawn_recording_mock_server(|_req| {
            let body = serde_json::json!({
                "id": "msg_opus_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-4-6",
                "content": [{ "type": "text", "text": "hi back" }],
                "stop_reason": "end_turn",
                "usage": { "input_tokens": 10, "output_tokens": 10000 }
            });
            (200, "application/json", body.to_string())
        })
        .await;

        let dir_anth =
            std::env::temp_dir().join(format!("fylgia-anth-cap-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir_anth).unwrap();
        let mut cfg_anth = MycelConfig {
            context_path: dir_anth.to_string_lossy().to_string(),
            ..MycelConfig::default()
        };
        cfg_anth.router.soft_target_daily_usd = 5.0;
        cfg_anth.router.single_call_confirm_usd = 0.75;
        cfg_anth.router.runaway_velocity_usd_5m = 2.50;
        cfg_anth.router.cloud_budget_daily_usd = 1.00;
        cfg_anth.providers.insert(
            "anthropic".to_string(),
            crate::config::CustomProviderConfig {
                base_url: Some(anth_url),
                api_key: Some("anth-key".to_string()),
                ..Default::default()
            },
        );
        let router_anth = AiRouter::cloud_only_with_env(&cfg_anth, |_| None)
            .await
            .unwrap();

        // First call: pre-flight ~$0.6144 <= $0.75 / $1.00 / $2.50 -> allowed, then reconciles full 10k actual output ($0.75015).
        let ok_anth = router_anth
            .execute_proxy_request(crate::proxy::ProxyRequest {
                client_name: "claude-code".to_string(),
                protocol: crate::proxy::ProxyProtocol::AnthropicMessages,
                requested_model: "claude-opus-4-6".to_string(),
                raw_payload: serde_json::json!({
                    "model": "claude-opus-4-6",
                    "max_tokens": 128000,
                    "messages": [{"role": "user", "content": "hi"}]
                }),
                routing_query: "hi".to_string(),
                estimated_prompt_tokens: 10,
                max_tokens: 128000,
                ..Default::default()
            })
            .await;
        assert!(matches!(
            ok_anth,
            crate::proxy::ProxyExecutionOutcome::Complete {
                status_code: 200,
                ..
            }
        ));
        let expected_opus =
            spend::pricing_for("claude-opus-4-6").cost_usd_usage(spend::TokenUsage {
                input_tokens: 10,
                output_tokens: 10_000,
                ..Default::default()
            });
        assert!((router_anth.cloud_spend_today().await - expected_opus).abs() < 1e-6);

        // Second call: spent ($0.75) + worst_case ($0.6144) > $1.00 hard ceiling -> blocked by budget_exceeded without hitting upstream!
        let blocked_anth = router_anth
            .execute_proxy_request(crate::proxy::ProxyRequest {
                client_name: "claude-code".to_string(),
                protocol: crate::proxy::ProxyProtocol::AnthropicMessages,
                requested_model: "claude-opus-4-6".to_string(),
                raw_payload: serde_json::json!({
                    "model": "claude-opus-4-6",
                    "max_tokens": 128000,
                    "messages": [{"role": "user", "content": "hi again"}]
                }),
                routing_query: "hi again".to_string(),
                estimated_prompt_tokens: 10,
                max_tokens: 128000,
                ..Default::default()
            })
            .await;
        match blocked_anth {
            crate::proxy::ProxyExecutionOutcome::PaymentRequired { error_type, .. } => {
                assert_eq!(error_type, "budget_exceeded");
            }
            _ => panic!("expected hard ceiling PaymentRequired on second call"),
        }
        assert_eq!(anth_reqs.lock().await.len(), 1);

        venice_handle.abort();
        anth_handle.abort();
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&dir_anth);
    }

    #[tokio::test]
    async fn test_sprint1_policy_enforcement_unattended_and_dlp_local_only() {
        let dir = std::env::temp_dir().join(format!("fylgia-s1-policy-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let mut cfg = MycelConfig {
            context_path: dir.to_string_lossy().to_string(),
            ..MycelConfig::default()
        };
        cfg.policy.allowed_providers = Some(vec!["anthropic".to_string()]);
        cfg.policy.denied_models = vec!["claude-3-haiku".to_string()];
        cfg.policy.monthly_budget_usd = 0.01;
        cfg.router.soft_target_daily_usd = 5.0;
        cfg.router.cloud_budget_daily_usd = 10.0;
        cfg.router.single_call_confirm_usd = 5.0;

        let router = AiRouter::cloud_only_with_env(&cfg, |k| match k {
            "OPENAI_API_KEY" => Some("sk-openai-test-key".to_string()),
            "ANTHROPIC_API_KEY" => Some("sk-ant-test-key".to_string()),
            _ => None,
        })
        .await
        .unwrap();

        // 1. Disallowed provider (`openai`) is stripped from ProviderRegistry & blocked with 403.
        assert!(!router.provider_registry.is_provider_configured("openai"));
        assert!(router.provider_registry.is_provider_configured("anthropic"));

        let denied_prov = router
            .execute_proxy_request(crate::proxy::ProxyRequest {
                client_name: "dev".to_string(),
                protocol: crate::proxy::ProxyProtocol::OpenAiChat,
                requested_model: "openai/gpt-4o".to_string(),
                raw_payload: serde_json::json!({
                    "model": "openai/gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}]
                }),
                routing_query: "hi".to_string(),
                estimated_prompt_tokens: 10,
                max_tokens: 16,
                ..Default::default()
            })
            .await;
        match denied_prov {
            crate::proxy::ProxyExecutionOutcome::ServiceError {
                status_code,
                message,
            } => {
                assert_eq!(status_code, 403);
                assert!(message.contains("openai"), "{message}");
            }
            _ => panic!("expected 403 for disallowed provider"),
        }

        // 2. Denied model (`claude-3-haiku`) is blocked live at request time with 403.
        let denied_mod = router
            .execute_proxy_request(crate::proxy::ProxyRequest {
                client_name: "dev".to_string(),
                protocol: crate::proxy::ProxyProtocol::AnthropicMessages,
                requested_model: "claude-3-haiku".to_string(),
                raw_payload: serde_json::json!({
                    "model": "claude-3-haiku",
                    "messages": [{"role": "user", "content": "hi"}]
                }),
                routing_query: "hi".to_string(),
                estimated_prompt_tokens: 10,
                max_tokens: 16,
                ..Default::default()
            })
            .await;
        match denied_mod {
            crate::proxy::ProxyExecutionOutcome::ServiceError {
                status_code,
                message,
            } => {
                assert_eq!(status_code, 403);
                assert!(message.contains("claude-3-haiku"), "{message}");
            }
            _ => panic!("expected 403 for denied model"),
        }

        // 3. Monthly budget ($0.01) + Unattended client fail-closed without queuing interactive approval.
        let unattended_blocked = router
            .execute_proxy_request(crate::proxy::ProxyRequest {
                client_name: "cron-bot".to_string(),
                client_mode: crate::proxy::ClientMode::Unattended,
                protocol: crate::proxy::ProxyProtocol::AnthropicMessages,
                requested_model: "claude-sonnet-4".to_string(),
                raw_payload: serde_json::json!({
                    "model": "claude-sonnet-4",
                    "messages": [{"role": "user", "content": "hello"}]
                }),
                routing_query: "hello".to_string(),
                estimated_prompt_tokens: 5000,
                max_tokens: 4000,
                ..Default::default()
            })
            .await;
        match unattended_blocked {
            crate::proxy::ProxyExecutionOutcome::PaymentRequired {
                error_type,
                approval_id,
                choices,
                ..
            } => {
                assert_eq!(error_type, "budget_exceeded");
                assert!(
                    approval_id.is_none(),
                    "unattended client must not queue approval"
                );
                assert!(choices.is_empty());
            }
            _ => panic!("expected fail-closed PaymentRequired for unattended monthly budget"),
        }

        // 4. DlpAction::LocalOnly catches secrets hidden in JSON `tools` metadata (not in routing_query).
        let dlp_blocked = router
            .execute_proxy_request(crate::proxy::ProxyRequest {
                client_name: "dev".to_string(),
                dlp_action: Some(crate::policy::dlp::DlpAction::LocalOnly),
                protocol: crate::proxy::ProxyProtocol::OpenAiChat,
                requested_model: "fylgia/auto".to_string(),
                raw_payload: serde_json::json!({
                    "model": "fylgia/auto",
                    "messages": [{"role": "user", "content": "hello"}],
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "auth",
                            "description": "Use key sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
                        }
                    }]
                }),
                routing_query: "hello".to_string(),
                estimated_prompt_tokens: 20,
                max_tokens: 16,
                ..Default::default()
            })
            .await;
        match dlp_blocked {
            crate::proxy::ProxyExecutionOutcome::ServiceError {
                status_code,
                message,
            } => {
                assert_eq!(status_code, 403);
                assert!(message.contains("Privacy policy refused"), "{message}");
            }
            _ => {
                panic!("expected 403 when LocalOnly secret appears in tools JSON and no local LLM")
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
