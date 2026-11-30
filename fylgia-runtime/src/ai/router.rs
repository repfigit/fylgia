//! Auto-router for local-vs-cloud and 3-tier soft-pacing LLM inference.
//!
//! Evaluated in order, first match wins:
//!
//!   1. Privacy   — sensitive content NEVER goes to cloud (hard stop)
//!   2. Cloud     — cloud disabled/unavailable => stay local
//!   3. Budget    — over hard cap => stay local
//!   4. Size/Task — oversized or known-hard tasks go to cloud (with Conserve downshift)
//!   5. Default   — local (with escalation if enabled)

use serde::{Deserialize, Serialize};

use crate::policy::dlp::{DlpAction, DlpConfig, DlpScanner};

use super::spend::{BudgetPacingState, ModelTier};

/// Where a query should be routed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Route {
    /// Must stay on-device. Cloud is not an option (privacy).
    LocalOnly,
    /// Route to a trusted peer GPU host (`mesh-llm` / Tailscale / WireGuard).
    PeerLocal,
    /// Prefer local, but escalate to cloud if the answer looks inadequate.
    LocalWithEscalation,
    /// Go straight to cloud (too big, too hard, or local unavailable).
    Cloud,
}

impl Route {
    /// Whether this route permits public cloud inference at all.
    /// Used by callers deciding if escalation is even an option.
    #[allow(dead_code)]
    pub fn allows_cloud(self) -> bool {
        matches!(self, Route::LocalWithEscalation | Route::Cloud)
    }
}

/// 4-tier routing decision produced by `AutoRouter::select_tier`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierSelection {
    pub tier: ModelTier,
    pub pacing: BudgetPacingState,
    pub downshifted: bool,
    pub sensitive_blocked: bool,
}

fn default_local_max_concurrent() -> usize {
    1
}

/// Configuration for the router.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RouterConfig {
    /// Max estimated tokens to keep a prompt on the local model.
    /// Local CPU context is ~4096; leave headroom for the response.
    pub local_ctx_safe_tokens: usize,
    /// Daily cloud hard budget in USD. 0.0 = unlimited. Over budget => local.
    pub cloud_budget_daily_usd: f64,
    /// Latency preference: true = favor fast local answers.
    pub prefer_fast: bool,
    /// Enable escalation to cloud on low-confidence local answers.
    pub escalate_on_low_confidence: bool,
    /// Soft daily spend target in USD before prompting/pausing.
    pub soft_target_daily_usd: f64,
    /// Percentage of soft target at which Frontier downshifts to Cheap.
    pub conserve_threshold_pct: u8,
    /// Single-call worst-case USD threshold requiring confirmation.
    pub single_call_confirm_usd: f64,
    /// 5-minute rolling USD velocity limit for runaway protection.
    pub runaway_velocity_usd_5m: f64,
    /// Consecutive upstream failures before tripping the runaway loop breaker.
    pub runaway_max_repeat_failures: u32,
    /// Configured cheap-tier provider name (optional override).
    pub cheap_provider: String,
    /// Configured cheap-tier model id (optional override).
    pub cheap_model: String,
    /// Configured frontier-tier provider name (optional override).
    pub frontier_provider: String,
    /// Configured frontier-tier model id (optional override).
    pub frontier_model: String,
    /// Max concurrent requests dispatched to the local GPU queue (default: 1).
    #[serde(default = "default_local_max_concurrent")]
    pub local_max_concurrent: usize,
    /// Optional OpenAI-compatible peer GPU endpoint (e.g. `http://127.0.0.1:9337/v1` for `mesh-llm`).
    #[serde(default)]
    pub peer_local_url: Option<String>,
    /// Optional model name for `PeerLocal` requests (defaults to `"mesh"` when URL is set).
    #[serde(default)]
    pub peer_local_model: Option<String>,
    /// Allow `LocalOnly` overflow to route to the trusted `PeerLocal` GPU host (never public cloud).
    #[serde(default)]
    pub allow_peer_local_for_sensitive: bool,
    /// Structured outbound DLP configuration.
    #[serde(default)]
    pub dlp: DlpConfig,
}

impl RouterConfig {
    /// Returns the configured `PeerLocal` base URL if non-empty.
    pub fn effective_peer_local_url(&self) -> Option<&str> {
        self.peer_local_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }

    /// Returns the configured `PeerLocal` model name, defaulting to `"mesh"`.
    pub fn effective_peer_local_model(&self) -> &str {
        self.peer_local_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("mesh")
    }
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            local_ctx_safe_tokens: 3000,
            cloud_budget_daily_usd: 0.0,
            prefer_fast: false,
            escalate_on_low_confidence: true,
            soft_target_daily_usd: 5.0,
            conserve_threshold_pct: 75,
            single_call_confirm_usd: 0.75,
            runaway_velocity_usd_5m: 2.50,
            runaway_max_repeat_failures: 4,
            cheap_provider: String::new(),
            cheap_model: String::new(),
            frontier_provider: String::new(),
            frontier_model: String::new(),
            local_max_concurrent: default_local_max_concurrent(),
            peer_local_url: None,
            peer_local_model: None,
            allow_peer_local_for_sensitive: false,
            dlp: DlpConfig::default(),
        }
    }
}

/// The auto-router. Cheap to construct; all state is borrowed.
pub struct AutoRouter {
    config: RouterConfig,
    local_available: bool,
    cloud_available: bool,
}

impl AutoRouter {
    #[allow(dead_code)]
    pub fn new(config: RouterConfig, local_available: bool, cloud_available: bool) -> Self {
        Self {
            config,
            local_available,
            cloud_available,
        }
    }

    pub fn with_dlp(
        mut config: RouterConfig,
        dlp: DlpConfig,
        local_available: bool,
        cloud_available: bool,
    ) -> Self {
        config.dlp = dlp;
        Self::new(config, local_available, cloud_available)
    }

    pub fn has_dlp_hits(&self, query: &str, context: &str) -> bool {
        if !self.config.dlp.enabled {
            return false;
        }
        let scanner = DlpScanner::new(self.config.dlp.clone());
        !scanner.scan_str(query).hits.is_empty() || !scanner.scan_str(context).hits.is_empty()
    }

    pub fn prefer_fast(&self) -> bool {
        self.config.prefer_fast
    }

    fn has_peer_local(&self) -> bool {
        self.config.effective_peer_local_url().is_some()
    }

    /// Decide where to route a query. `cloud_spent_today_usd` is the caller's
    /// running total for budget enforcement.
    pub fn route(&self, query: &str, context: &str, cloud_spent_today_usd: f64) -> Route {
        let est = estimate_tokens(query) + estimate_tokens(context);
        let local_overflow = !self.local_available || est > self.config.local_ctx_safe_tokens;
        let peer_available = self.has_peer_local();

        // 1. Privacy FIRST: obey structured DLP policy when secrets are detected.
        //    Under `DlpAction::Redact`, callers scrub secrets before forwarding to cloud.
        if self.has_dlp_hits(query, context) {
            match self.config.dlp.action {
                DlpAction::Block => return Route::LocalOnly,
                DlpAction::LocalOnly => {
                    if local_overflow
                        && self.config.allow_peer_local_for_sensitive
                        && peer_available
                    {
                        return Route::PeerLocal;
                    }
                    return Route::LocalOnly;
                }
                DlpAction::Redact => {}
            }
        }

        // 2. PeerLocal absorbs local unavailability / context overflow before paid cloud.
        if local_overflow && peer_available {
            return Route::PeerLocal;
        }

        // 3. Cloud availability.
        if !self.cloud_available {
            return Route::LocalOnly;
        }

        // 4. Budget / hard cap: over the daily cloud cap => stay local.
        if self.config.cloud_budget_daily_usd > 0.0
            && cloud_spent_today_usd >= self.config.cloud_budget_daily_usd
        {
            return Route::LocalOnly;
        }

        // If local is unavailable and cloud is allowed & within budget, use cloud.
        if !self.local_available {
            return Route::Cloud;
        }

        // 5. Size: too big for the local context window.
        if est > self.config.local_ctx_safe_tokens {
            return Route::Cloud;
        }

        // 6. Task type: known-hard for small local models.
        if is_known_hard_task(query) && !self.config.prefer_fast {
            return Route::Cloud;
        }

        // 7. Default: local, escalate if inadequate.
        if self.config.escalate_on_low_confidence {
            Route::LocalWithEscalation
        } else {
            Route::LocalOnly
        }
    }

    /// Select a 4-tier model target (`Local`, `PeerLocal`, `Cheap`, `Frontier`) with soft-pacing downshift.
    pub fn select_tier(
        &self,
        query: &str,
        context: &str,
        requested_tier: Option<ModelTier>,
        pacing: BudgetPacingState,
        has_tools: bool,
    ) -> TierSelection {
        let est = estimate_tokens(query) + estimate_tokens(context);
        let local_overflow = !self.local_available || est > self.config.local_ctx_safe_tokens;
        let peer_available = self.has_peer_local();

        // 1. Privacy FIRST: enforce structured DLP policy when secrets are detected.
        if self.has_dlp_hits(query, context) {
            match self.config.dlp.action {
                DlpAction::Block => {
                    return TierSelection {
                        tier: ModelTier::Local,
                        pacing,
                        downshifted: false,
                        sensitive_blocked: true,
                    };
                }
                DlpAction::LocalOnly => {
                    if local_overflow
                        && self.config.allow_peer_local_for_sensitive
                        && peer_available
                    {
                        return TierSelection {
                            tier: ModelTier::PeerLocal,
                            pacing,
                            downshifted: false,
                            sensitive_blocked: false,
                        };
                    }
                    return TierSelection {
                        tier: ModelTier::Local,
                        pacing,
                        downshifted: false,
                        sensitive_blocked: !self.local_available,
                    };
                }
                DlpAction::Redact => {
                    // Scrubbed before forwarding to upstream cloud.
                }
            }
        }

        // 2. Explicit PeerLocal request when configured.
        if requested_tier == Some(ModelTier::PeerLocal) && peer_available {
            return TierSelection {
                tier: ModelTier::PeerLocal,
                pacing,
                downshifted: false,
                sensitive_blocked: false,
            };
        }

        // 3. Cloud unavailable => Local (or PeerLocal on overflow when configured).
        if !self.cloud_available {
            let tier = if local_overflow && peer_available {
                ModelTier::PeerLocal
            } else {
                ModelTier::Local
            };
            return TierSelection {
                tier,
                pacing,
                downshifted: false,
                sensitive_blocked: false,
            };
        }

        // 4. RunawayPaused / HardCeiling => Local (or PeerLocal on overflow) if available, else keep requested so caller returns 402.
        if matches!(
            pacing,
            BudgetPacingState::RunawayPaused | BudgetPacingState::HardCeiling
        ) {
            if self.local_available && est <= self.config.local_ctx_safe_tokens {
                return TierSelection {
                    tier: ModelTier::Local,
                    pacing,
                    downshifted: requested_tier.is_some_and(|t| t != ModelTier::Local),
                    sensitive_blocked: false,
                };
            }
            if peer_available {
                return TierSelection {
                    tier: ModelTier::PeerLocal,
                    pacing,
                    downshifted: requested_tier.is_some_and(|t| t != ModelTier::PeerLocal),
                    sensitive_blocked: false,
                };
            }
            if self.local_available {
                return TierSelection {
                    tier: ModelTier::Local,
                    pacing,
                    downshifted: requested_tier.is_some_and(|t| t != ModelTier::Local),
                    sensitive_blocked: false,
                };
            }
            return TierSelection {
                tier: requested_tier.unwrap_or(ModelTier::Cheap),
                pacing,
                downshifted: false,
                sensitive_blocked: false,
            };
        }

        // 5. Normal / Conserve / OverTarget routing with PeerLocal preferred over paid tiers on local overflow.
        let hard_task = is_known_hard_task(query) && !self.config.prefer_fast;
        let needs_frontier = match requested_tier {
            Some(ModelTier::Frontier) => true,
            Some(ModelTier::Cheap) | Some(ModelTier::Local) | Some(ModelTier::PeerLocal) => false,
            None => hard_task || (est > self.config.local_ctx_safe_tokens && !peer_available),
        };

        if needs_frontier {
            if pacing == BudgetPacingState::Conserve && !has_tools {
                return TierSelection {
                    tier: ModelTier::Cheap,
                    pacing,
                    downshifted: true,
                    sensitive_blocked: false,
                };
            }
            return TierSelection {
                tier: ModelTier::Frontier,
                pacing,
                downshifted: false,
                sensitive_blocked: false,
            };
        }

        if let Some(ModelTier::Cheap) = requested_tier {
            return TierSelection {
                tier: ModelTier::Cheap,
                pacing,
                downshifted: false,
                sensitive_blocked: false,
            };
        }

        if let Some(ModelTier::Local) = requested_tier {
            let tier = if self.local_available {
                ModelTier::Local
            } else if peer_available {
                ModelTier::PeerLocal
            } else {
                ModelTier::Cheap
            };
            return TierSelection {
                tier,
                pacing,
                downshifted: false,
                sensitive_blocked: false,
            };
        }

        // Auto (None) or unavailable PeerLocal fallback:
        let tier = if !self.local_available || est > self.config.local_ctx_safe_tokens {
            if peer_available {
                ModelTier::PeerLocal
            } else {
                ModelTier::Cheap
            }
        } else {
            ModelTier::Local
        };

        TierSelection {
            tier,
            pacing,
            downshifted: false,
            sensitive_blocked: false,
        }
    }
}

/// Rough token estimate: ~4 chars per token for English text.
/// Good enough for routing decisions; not for billing.
pub fn estimate_tokens(text: &str) -> usize {
    text.len().div_ceil(4)
}

/// Detect content containing structured secrets using the default DLP scanner.
///
/// Ordinary coding prose mentioning words like `"secret"`, `"password"`, or
/// `".env"` does NOT trigger this check.
pub fn is_sensitive(text: &str) -> bool {
    !DlpScanner::default().scan_str(text).hits.is_empty()
}

/// Detect task types that small local models handle poorly.
fn is_known_hard_task(query: &str) -> bool {
    let lower = query.to_lowercase();
    const HARD_MARKERS: &[&str] = &[
        "analyze this",
        "analyse this",
        "refactor",
        "across multiple files",
        "entire codebase",
        "whole codebase",
        "write a full",
        "write an entire",
        "step by step tutorial",
        "research",
        "compare and contrast",
        "long document",
        "summarize this book",
        "legal implications",
        "security audit",
    ];
    HARD_MARKERS.iter().any(|m| lower.contains(m))
}

/// Heuristic: does a local answer look inadequate, warranting escalation?
pub fn looks_inadequate(answer: &str) -> bool {
    let trimmed = answer.trim();

    if trimmed.len() < 3 {
        return true;
    }

    let lower = trimmed.to_lowercase();

    const PUNT_MARKERS: &[&str] = &[
        "i cannot",
        "i can't",
        "i am unable",
        "i'm unable",
        "i don't have access",
        "i do not have access",
        "as an ai language model",
        "i'm just a language model",
        "i cannot execute",
        "i cannot run",
    ];
    if PUNT_MARKERS.iter().any(|m| lower.contains(m)) {
        return true;
    }

    let lines: Vec<&str> = trimmed.lines().collect();
    if lines.len() >= 6 {
        let first = lines[0];
        let repeats = lines.iter().filter(|&&l| l == first).count();
        if repeats >= lines.len() / 2 {
            return true;
        }
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn router(local: bool, cloud: bool) -> AutoRouter {
        AutoRouter::new(RouterConfig::default(), local, cloud)
    }

    #[test]
    fn test_dlp_actions_on_real_secrets_and_ordinary_prose() {
        let secret_prompt = "deploy with sk-ant-api03-AbCdEf1234567890GhIjKlMnOpQr";
        let coding_prose = "refactor the entire codebase to read password and secret from .env";

        // Ordinary coding prose is never blocked or forced local under any DLP action.
        for action in [DlpAction::Redact, DlpAction::LocalOnly, DlpAction::Block] {
            let cfg = RouterConfig {
                dlp: DlpConfig {
                    action,
                    ..Default::default()
                },
                ..Default::default()
            };
            let r = AutoRouter::new(cfg, true, true);
            assert_eq!(r.route(coding_prose, "", 0.0), Route::Cloud);
            let sel = r.select_tier(
                coding_prose,
                "",
                Some(ModelTier::Frontier),
                BudgetPacingState::Normal,
                false,
            );
            assert_eq!(sel.tier, ModelTier::Frontier);
            assert!(!sel.sensitive_blocked);
        }

        // LocalOnly forces local when local is available, and blocks when local is down.
        let local_only_cfg = RouterConfig {
            dlp: DlpConfig {
                action: DlpAction::LocalOnly,
                ..Default::default()
            },
            ..Default::default()
        };
        let r_local_up = AutoRouter::new(local_only_cfg.clone(), true, true);
        assert_eq!(r_local_up.route(secret_prompt, "", 0.0), Route::LocalOnly);
        let sel_up = r_local_up.select_tier(
            secret_prompt,
            "",
            Some(ModelTier::Frontier),
            BudgetPacingState::Normal,
            false,
        );
        assert_eq!(sel_up.tier, ModelTier::Local);
        assert!(!sel_up.sensitive_blocked);

        let r_local_down = AutoRouter::new(local_only_cfg, false, true);
        assert_eq!(r_local_down.route(secret_prompt, "", 0.0), Route::LocalOnly);
        let sel_down = r_local_down.select_tier(
            secret_prompt,
            "",
            Some(ModelTier::Frontier),
            BudgetPacingState::Normal,
            false,
        );
        assert_eq!(sel_down.tier, ModelTier::Local);
        assert!(sel_down.sensitive_blocked);

        // Block refuses unconditionally even when local is available.
        let block_cfg = RouterConfig {
            dlp: DlpConfig {
                action: DlpAction::Block,
                ..Default::default()
            },
            ..Default::default()
        };
        let r_block = AutoRouter::new(block_cfg, true, true);
        let sel_block = r_block.select_tier(
            secret_prompt,
            "",
            Some(ModelTier::Frontier),
            BudgetPacingState::Normal,
            false,
        );
        assert!(sel_block.sensitive_blocked);

        // Redact allows routing to cloud (callers scrub before sending).
        let r_redact = router(false, true);
        assert_eq!(r_redact.route(secret_prompt, "", 0.0), Route::Cloud);
        let sel_redact = r_redact.select_tier(
            secret_prompt,
            "",
            Some(ModelTier::Frontier),
            BudgetPacingState::Normal,
            false,
        );
        assert_eq!(sel_redact.tier, ModelTier::Frontier);
        assert!(!sel_redact.sensitive_blocked);
    }

    #[test]
    fn test_ordinary_home_coding_paths_not_sensitive() {
        assert!(!is_sensitive("edit /home/dev/project/src/main.rs"));
        assert!(!is_sensitive(r"open C:\Users\dev\code\app.rs"));
        assert!(!is_sensitive("load .env and read process.env.SECRET"));
        assert!(!is_sensitive("my password variable in config"));
        assert!(is_sensitive(
            "key is sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWx"
        ));
        assert!(is_sensitive("aws key AKIAIOSFODNN7EXAMPLE"));
    }

    #[test]
    fn test_big_prompt_goes_cloud() {
        let r = router(true, true);
        let big = "x".repeat(20_000); // ~5000 tokens
        assert_eq!(r.route(&big, "", 0.0), Route::Cloud);
    }

    #[test]
    fn test_budget_cap() {
        let r = router(true, true);
        assert_eq!(r.route("hi", "", 10.0), Route::LocalWithEscalation);
        let r_budget = AutoRouter::new(
            RouterConfig {
                cloud_budget_daily_usd: 5.0,
                ..Default::default()
            },
            true,
            true,
        );
        assert_eq!(r_budget.route("hi", "", 6.0), Route::LocalOnly);
        let big = "x".repeat(20_000);
        assert_eq!(r_budget.route(&big, "", 6.0), Route::LocalOnly);
    }

    #[test]
    fn test_hard_task_goes_cloud() {
        let r = router(true, true);
        assert_eq!(
            r.route("refactor the entire codebase", "", 0.0),
            Route::Cloud
        );
    }

    #[test]
    fn test_conserve_downshifts_frontier_to_cheap() {
        let r = router(true, true);
        let sel = r.select_tier(
            "refactor the entire codebase",
            "",
            Some(ModelTier::Frontier),
            BudgetPacingState::Conserve,
            false,
        );
        assert_eq!(sel.tier, ModelTier::Cheap);
        assert!(sel.downshifted);
        assert!(!sel.sensitive_blocked);

        // With tools, Frontier is preserved even in Conserve
        let sel_tools = r.select_tier(
            "refactor the entire codebase",
            "",
            Some(ModelTier::Frontier),
            BudgetPacingState::Conserve,
            true,
        );
        assert_eq!(sel_tools.tier, ModelTier::Frontier);
        assert!(!sel_tools.downshifted);
    }

    #[test]
    fn test_default_local_with_escalation() {
        let r = router(true, true);
        assert_eq!(
            r.route("what time is it", "", 0.0),
            Route::LocalWithEscalation
        );
    }

    #[test]
    fn test_no_cloud_means_local_only() {
        let r = router(true, false);
        assert_eq!(r.route("refactor everything", "", 0.0), Route::LocalOnly);
    }

    #[test]
    fn test_no_local_means_cloud() {
        let r = router(false, true);
        assert_eq!(r.route("hi", "", 0.0), Route::Cloud);
    }

    #[test]
    fn test_looks_inadequate() {
        assert!(looks_inadequate(""));
        assert!(looks_inadequate("  "));
        assert!(looks_inadequate("I cannot execute shell commands."));
        assert!(looks_inadequate("I don't have access to previous messages"));
        assert!(!looks_inadequate("You are running Ubuntu 26.04 LTS."));
        assert!(!looks_inadequate("234"));
    }

    #[test]
    fn test_estimate_tokens() {
        assert_eq!(estimate_tokens(""), 0);
        assert_eq!(estimate_tokens("abcd"), 1);
        assert_eq!(estimate_tokens(&"x".repeat(400)), 100);
    }

    #[test]
    fn test_router_config_toml_backwards_compatible_defaults() {
        let empty_cfg: RouterConfig = toml::from_str("").unwrap();
        assert_eq!(empty_cfg.local_ctx_safe_tokens, 3000);
        assert_eq!(empty_cfg.local_max_concurrent, 1);
        assert_eq!(empty_cfg.peer_local_url, None);
        assert_eq!(empty_cfg.peer_local_model, None);
        assert_eq!(empty_cfg.effective_peer_local_url(), None);
        assert_eq!(empty_cfg.effective_peer_local_model(), "mesh");
        assert!(!empty_cfg.allow_peer_local_for_sensitive);

        let legacy_toml = r#"
            local_ctx_safe_tokens = 2048
            cloud_budget_daily_usd = 3.5
            prefer_fast = true
            cheap_provider = "openai"
            cheap_model = "gpt-4o-mini"
        "#;
        let legacy_cfg: RouterConfig = toml::from_str(legacy_toml).unwrap();
        assert_eq!(legacy_cfg.local_ctx_safe_tokens, 2048);
        assert_eq!(legacy_cfg.cloud_budget_daily_usd, 3.5);
        assert!(legacy_cfg.prefer_fast);
        assert_eq!(legacy_cfg.local_max_concurrent, 1);
        assert_eq!(legacy_cfg.peer_local_url, None);
        assert!(!legacy_cfg.allow_peer_local_for_sensitive);

        let peer_toml = r#"
            peer_local_url = "http://127.0.0.1:9337/v1"
            allow_peer_local_for_sensitive = true
            local_max_concurrent = 2
        "#;
        let peer_cfg: RouterConfig = toml::from_str(peer_toml).unwrap();
        assert_eq!(
            peer_cfg.effective_peer_local_url(),
            Some("http://127.0.0.1:9337/v1")
        );
        assert_eq!(peer_cfg.effective_peer_local_model(), "mesh");
        assert!(peer_cfg.allow_peer_local_for_sensitive);
        assert_eq!(peer_cfg.local_max_concurrent, 2);
    }

    #[test]
    fn test_peer_local_routing_between_local_and_cheap() {
        let cfg = RouterConfig {
            local_ctx_safe_tokens: 100,
            peer_local_url: Some("http://127.0.0.1:9337/v1".to_string()),
            ..Default::default()
        };

        // 1. Local available & fits -> stays Local.
        let r_up = AutoRouter::new(cfg.clone(), true, true);
        let sel_local = r_up.select_tier("hi", "", None, BudgetPacingState::Normal, false);
        assert_eq!(sel_local.tier, ModelTier::Local);
        assert_eq!(r_up.route("hi", "", 0.0), Route::LocalWithEscalation);

        // 2. Local unavailable -> prefers PeerLocal over paid Cheap.
        let r_down = AutoRouter::new(cfg.clone(), false, true);
        let sel_peer = r_down.select_tier("hi", "", None, BudgetPacingState::Normal, false);
        assert_eq!(sel_peer.tier, ModelTier::PeerLocal);
        assert_eq!(r_down.route("hi", "", 0.0), Route::PeerLocal);
        assert!(!Route::PeerLocal.allows_cloud());

        // 3. Context exceeds local_ctx_safe_tokens -> prefers PeerLocal over paid Frontier/Cheap.
        let big = "x".repeat(800); // ~200 tokens > 100
        let sel_overflow = r_up.select_tier(&big, "", None, BudgetPacingState::Normal, false);
        assert_eq!(sel_overflow.tier, ModelTier::PeerLocal);
        assert_eq!(r_up.route(&big, "", 0.0), Route::PeerLocal);

        // 4. Explicit Frontier request still goes to Frontier.
        let sel_frontier = r_up.select_tier(
            "hi",
            "",
            Some(ModelTier::Frontier),
            BudgetPacingState::Normal,
            false,
        );
        assert_eq!(sel_frontier.tier, ModelTier::Frontier);

        // 5. When peer_local_url is unset, local unavailable falls back to Cheap / Cloud.
        let no_peer = AutoRouter::new(
            RouterConfig {
                local_ctx_safe_tokens: 100,
                ..Default::default()
            },
            false,
            true,
        );
        assert_eq!(
            no_peer
                .select_tier("hi", "", None, BudgetPacingState::Normal, false)
                .tier,
            ModelTier::Cheap
        );
        assert_eq!(no_peer.route("hi", "", 0.0), Route::Cloud);
    }

    #[test]
    fn test_allow_peer_local_for_sensitive_behavior() {
        let secret = "deploy with sk-ant-api03-AbCdEf1234567890GhIjKlMnOpQr";

        // Default (allow_peer_local_for_sensitive = false): LocalOnly with local down NEVER routes to PeerLocal or cloud.
        let strict_cfg = RouterConfig {
            local_ctx_safe_tokens: 100,
            peer_local_url: Some("http://127.0.0.1:9337/v1".to_string()),
            allow_peer_local_for_sensitive: false,
            dlp: DlpConfig {
                action: DlpAction::LocalOnly,
                ..Default::default()
            },
            ..Default::default()
        };
        let r_strict_down = AutoRouter::new(strict_cfg.clone(), false, true);
        let sel_blocked =
            r_strict_down.select_tier(secret, "", None, BudgetPacingState::Normal, false);
        assert_eq!(sel_blocked.tier, ModelTier::Local);
        assert!(sel_blocked.sensitive_blocked);
        assert_eq!(r_strict_down.route(secret, "", 0.0), Route::LocalOnly);

        // Opt-in (allow_peer_local_for_sensitive = true): LocalOnly overflow routes to trusted PeerLocal.
        let peer_cfg = RouterConfig {
            allow_peer_local_for_sensitive: true,
            ..strict_cfg
        };
        // Local up & fits -> stays Local.
        let r_peer_up = AutoRouter::new(peer_cfg.clone(), true, true);
        let sel_local = r_peer_up.select_tier(secret, "", None, BudgetPacingState::Normal, false);
        assert_eq!(sel_local.tier, ModelTier::Local);
        assert!(!sel_local.sensitive_blocked);
        assert_eq!(r_peer_up.route(secret, "", 0.0), Route::LocalOnly);

        // Local down -> routes to PeerLocal without blocking, never public cloud.
        let r_peer_down = AutoRouter::new(peer_cfg.clone(), false, true);
        let sel_peer = r_peer_down.select_tier(
            secret,
            "",
            Some(ModelTier::Frontier),
            BudgetPacingState::Normal,
            false,
        );
        assert_eq!(sel_peer.tier, ModelTier::PeerLocal);
        assert!(!sel_peer.sensitive_blocked);
        assert_eq!(r_peer_down.route(secret, "", 0.0), Route::PeerLocal);

        // Local up but context overflows -> routes to PeerLocal.
        let big_secret = format!("{secret} {}", "x".repeat(800));
        let sel_overflow =
            r_peer_up.select_tier(&big_secret, "", None, BudgetPacingState::Normal, false);
        assert_eq!(sel_overflow.tier, ModelTier::PeerLocal);
        assert!(!sel_overflow.sensitive_blocked);
        assert_eq!(r_peer_up.route(&big_secret, "", 0.0), Route::PeerLocal);

        // DlpAction::Block still refuses unconditionally even when allow_peer_local_for_sensitive = true.
        let block_cfg = RouterConfig {
            dlp: DlpConfig {
                action: DlpAction::Block,
                ..Default::default()
            },
            ..peer_cfg
        };
        let r_block = AutoRouter::new(block_cfg, false, true);
        let sel_block = r_block.select_tier(secret, "", None, BudgetPacingState::Normal, false);
        assert!(sel_block.sensitive_blocked);
    }
}
