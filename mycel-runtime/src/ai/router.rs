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

use super::spend::{BudgetPacingState, ModelTier};

/// Where a query should be routed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Route {
    /// Must stay on-device. Cloud is not an option (privacy).
    LocalOnly,
    /// Prefer local, but escalate to cloud if the answer looks inadequate.
    LocalWithEscalation,
    /// Go straight to cloud (too big, too hard, or local unavailable).
    Cloud,
}

impl Route {
    /// Whether this route permits cloud inference at all.
    /// Used by callers deciding if escalation is even an option.
    #[allow(dead_code)]
    pub fn allows_cloud(self) -> bool {
        !matches!(self, Route::LocalOnly)
    }
}

/// 3-tier routing decision produced by `AutoRouter::select_tier`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierSelection {
    pub tier: ModelTier,
    pub pacing: BudgetPacingState,
    pub downshifted: bool,
    pub sensitive_blocked: bool,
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
    pub fn new(config: RouterConfig, local_available: bool, cloud_available: bool) -> Self {
        Self {
            config,
            local_available,
            cloud_available,
        }
    }

    /// Decide where to route a query. `cloud_spent_today_usd` is the caller's
    /// running total for budget enforcement.
    pub fn route(&self, query: &str, context: &str, cloud_spent_today_usd: f64) -> Route {
        // 1. Privacy FIRST: sensitive content NEVER leaves the device, even if local is down.
        if is_sensitive(query) || is_sensitive(context) {
            return Route::LocalOnly;
        }

        // 2. Cloud availability.
        if !self.cloud_available {
            return Route::LocalOnly;
        }

        // 3. Budget / hard cap: over the daily cloud cap => stay local.
        if self.config.cloud_budget_daily_usd > 0.0
            && cloud_spent_today_usd >= self.config.cloud_budget_daily_usd
        {
            return Route::LocalOnly;
        }

        // If local is unavailable and cloud is allowed & within budget, use cloud.
        if !self.local_available {
            return Route::Cloud;
        }

        // 4. Size: too big for the local context window.
        let est = estimate_tokens(query) + estimate_tokens(context);
        if est > self.config.local_ctx_safe_tokens {
            return Route::Cloud;
        }

        // 5. Task type: known-hard for small local models.
        if is_known_hard_task(query) && !self.config.prefer_fast {
            return Route::Cloud;
        }

        // 6. Default: local, escalate if inadequate.
        if self.config.escalate_on_low_confidence {
            Route::LocalWithEscalation
        } else {
            Route::LocalOnly
        }
    }

    /// Select a 3-tier model target (`Local`, `Cheap`, `Frontier`) with soft-pacing downshift.
    pub fn select_tier(
        &self,
        query: &str,
        context: &str,
        requested_tier: Option<ModelTier>,
        pacing: BudgetPacingState,
        has_tools: bool,
    ) -> TierSelection {
        // 1. Privacy FIRST: never spill sensitive prompts off-host.
        if is_sensitive(query) || is_sensitive(context) {
            return TierSelection {
                tier: ModelTier::Local,
                pacing,
                downshifted: false,
                sensitive_blocked: !self.local_available,
            };
        }

        // 2. Cloud unavailable => Local.
        if !self.cloud_available {
            return TierSelection {
                tier: ModelTier::Local,
                pacing,
                downshifted: false,
                sensitive_blocked: false,
            };
        }

        // 3. RunawayPaused / HardCeiling => Local if available, else keep requested so caller returns 402.
        if matches!(
            pacing,
            BudgetPacingState::RunawayPaused | BudgetPacingState::HardCeiling
        ) {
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

        let est = estimate_tokens(query) + estimate_tokens(context);
        let needs_frontier = match requested_tier {
            Some(ModelTier::Frontier) => true,
            Some(ModelTier::Cheap) | Some(ModelTier::Local) => false,
            None => {
                (is_known_hard_task(query) && !self.config.prefer_fast)
                    || est > self.config.local_ctx_safe_tokens
            }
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

        let tier = if self.local_available {
            ModelTier::Local
        } else {
            ModelTier::Cheap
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

/// Detect content that must not leave the device.
///
/// Checks credentials, secret keys, sensitive dotfiles (`.ssh`, `.gnupg`, `.env`),
/// and PII patterns. Ordinary coding paths (e.g. `/home/dev/project/src/main.rs`)
/// are allowed to route to cloud.
pub fn is_sensitive(text: &str) -> bool {
    let lower = text.to_lowercase();

    // Credentials, secrets, and sensitive dotfiles
    const SECRET_MARKERS: &[&str] = &[
        "password",
        "passwd",
        "api_key",
        "apikey",
        "secret",
        "private_key",
        "begin rsa private key",
        "begin openssh private key",
        "begin pgp private key",
        "bearer ",
        "sk-ant-",
        "sk-or-",
        "sk-",   // generic API key prefix
        "ghp_",  // GitHub PAT
        "gho_",  // GitHub OAuth
        "xoxb-", // Slack bot token
        "akia",  // AWS access key id
        "-----begin",
        "~/.ssh",
        "/.ssh/",
        "~/.gnupg",
        "/.gnupg/",
        ".env",
    ];
    if SECRET_MARKERS.iter().any(|m| lower.contains(m)) {
        return true;
    }

    // PII patterns
    if contains_email_like(text) || contains_ssn_like(text) || contains_card_like(text) {
        return true;
    }

    false
}

fn contains_email_like(text: &str) -> bool {
    let bytes = text.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'@' && i > 0 && i + 3 < bytes.len() {
            let after = &text[i..];
            if after.contains('.') && !after.chars().take(2).any(|c| c.is_whitespace()) {
                return true;
            }
        }
    }
    false
}

fn contains_ssn_like(text: &str) -> bool {
    for w in text.split_whitespace() {
        let w = w.trim_matches(|c: char| !c.is_ascii_digit() && c != '-');
        let parts: Vec<&str> = w.split('-').collect();
        if parts.len() == 3
            && parts[0].len() == 3
            && parts[1].len() == 2
            && parts[2].len() == 4
            && parts.iter().all(|p| p.chars().all(|c| c.is_ascii_digit()))
        {
            return true;
        }
    }
    false
}

fn contains_card_like(text: &str) -> bool {
    let mut run = 0;
    for c in text.chars() {
        if c.is_ascii_digit() {
            run += 1;
            if run >= 15 {
                return true;
            }
        } else if c == ' ' || c == '-' {
            continue;
        } else {
            run = 0;
        }
    }
    false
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
    fn test_sensitive_stays_local_even_when_local_unavailable() {
        let r = router(false, true);
        assert_eq!(r.route("my password is hunter2", "", 0.0), Route::LocalOnly);
        assert_eq!(
            r.route("send this to sk-or-abc123", "", 0.0),
            Route::LocalOnly
        );
        assert_eq!(
            r.route("email me at bob@example.com", "", 0.0),
            Route::LocalOnly
        );
        assert_eq!(r.route("cat ~/.ssh/id_rsa", "", 0.0), Route::LocalOnly);
        assert_eq!(r.route("read .env.production", "", 0.0), Route::LocalOnly);

        let sel = r.select_tier(
            "cat ~/.ssh/id_rsa",
            "",
            Some(ModelTier::Frontier),
            BudgetPacingState::Normal,
            false,
        );
        assert_eq!(sel.tier, ModelTier::Local);
        assert!(sel.sensitive_blocked);
    }

    #[test]
    fn test_ordinary_home_coding_paths_not_sensitive() {
        assert!(!is_sensitive("edit /home/dev/project/src/main.rs"));
        assert!(!is_sensitive(r"open C:\Users\dev\code\app.rs"));
        assert!(is_sensitive("cat ~/.ssh/id_rsa"));
        assert!(is_sensitive("cat /home/dev/.ssh/authorized_keys"));
        assert!(is_sensitive("load .env"));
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
}
