//! Cloud spend tracking and atomic pre-flight reservation ledger.
//!
//! Records token usage per UTC day, estimates cost from a per-model pricing
//! table, enforces soft/hard daily budgets and 5-minute runaway velocity/loop
//! breakers via atomic pre-flight reservations, and persists to disk with
//! `0600` permissions so budgets survive restarts.

use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tracing::{debug, warn};
use uuid::Uuid;

const VELOCITY_WINDOW: Duration = Duration::from_secs(300);
const FRONTIER_BASELINE_MODEL: &str = "anthropic/claude-3.5-sonnet";

/// Realistic ceiling on assumed completion tokens for pre-flight proxy pacing/velocity
/// estimates when a harness omits `max_tokens` or requests a huge ceiling (64k–128k).
pub const PREFLIGHT_OUTPUT_TOKENS_CEILING: u64 = 8192;

/// Cap requested completion tokens to [`PREFLIGHT_OUTPUT_TOKENS_CEILING`] for pre-flight
/// worst-case estimates while preserving full post-call actual token accounting.
pub fn cap_preflight_output_tokens(requested_max_tokens: u64) -> u64 {
    requested_max_tokens.clamp(1, PREFLIGHT_OUTPUT_TOKENS_CEILING)
}

/// Routing / spend tier for an inference call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelTier {
    Local,
    #[serde(rename = "peer_local", alias = "peer-local", alias = "peerlocal")]
    PeerLocal,
    Cheap,
    Frontier,
}

impl ModelTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            ModelTier::Local => "local",
            ModelTier::PeerLocal => "peer_local",
            ModelTier::Cheap => "cheap",
            ModelTier::Frontier => "frontier",
        }
    }
}

/// Current budget pacing state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetPacingState {
    Normal,
    Conserve,
    OverTarget,
    HardCeiling,
    RunawayPaused,
}

impl BudgetPacingState {
    pub fn as_str(&self) -> &'static str {
        match self {
            BudgetPacingState::Normal => "normal",
            BudgetPacingState::Conserve => "conserve",
            BudgetPacingState::OverTarget => "over_target",
            BudgetPacingState::HardCeiling => "hard_ceiling",
            BudgetPacingState::RunawayPaused => "runaway_paused",
        }
    }
}

/// Reason a pre-flight spend reservation was blocked.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SpendBlockReason {
    RunawayVelocity {
        velocity_5m_usd: f64,
        limit_5m_usd: f64,
        worst_case_usd: f64,
    },
    RunawayLoop {
        consecutive_failures: u32,
        max_failures: u32,
    },
    HardCeilingExceeded {
        projected_usd: f64,
        hard_ceiling_usd: f64,
    },
    SoftTargetExceeded {
        projected_usd: f64,
        effective_target_usd: f64,
    },
    SingleCallThreshold {
        worst_case_usd: f64,
        threshold_usd: f64,
    },
}

/// Effective spend limits passed to pre-flight reservation and pacing checks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpendLimits {
    pub soft_target_daily_usd: f64,
    pub conserve_threshold_pct: u8,
    pub single_call_confirm_usd: f64,
    pub hard_ceiling_daily_usd: f64,
    #[serde(default)]
    pub client_hard_ceiling_daily_usd: Option<f64>,
    pub runaway_velocity_usd_5m: f64,
    pub runaway_max_repeat_failures: u32,
    pub unattended: bool,
    pub client_scope: String,
}

impl Default for SpendLimits {
    fn default() -> Self {
        Self {
            soft_target_daily_usd: 5.0,
            conserve_threshold_pct: 75,
            single_call_confirm_usd: 0.75,
            hard_ceiling_daily_usd: 0.0,
            client_hard_ceiling_daily_usd: None,
            runaway_velocity_usd_5m: 2.50,
            runaway_max_repeat_failures: 4,
            unattended: false,
            client_scope: "default".to_string(),
        }
    }
}

/// Per-tier accumulated usage statistics for a day.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TierStats {
    pub calls: u64,
    pub cost_usd: f64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    #[serde(default)]
    pub cache_read_tokens: u64,
    #[serde(default)]
    pub cache_creation_tokens: u64,
}

/// Detailed token usage reported by an upstream provider, including prompt cache hits/writes.
///
/// `input_tokens` represents **uncached** input tokens billed at 1.0x input price.
/// OpenAI-style `prompt_tokens` (which includes `cached_tokens`) should be normalized
/// by subtracting `cached_tokens` before constructing `TokenUsage`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_creation_tokens: u64,
}

impl TokenUsage {
    pub fn total_prompt_tokens(&self) -> u64 {
        self.input_tokens
            .saturating_add(self.cache_read_tokens)
            .saturating_add(self.cache_creation_tokens)
    }

    pub fn is_empty(&self) -> bool {
        self.input_tokens == 0
            && self.output_tokens == 0
            && self.cache_read_tokens == 0
            && self.cache_creation_tokens == 0
    }
}

/// Per-client accumulated spend and token usage.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ClientSpendSummary {
    #[serde(default)]
    pub requests: u64,
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub cached_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default)]
    pub cost_usd: f64,
}

impl ClientSpendSummary {
    fn record_usage(&mut self, usage: TokenUsage, cost_usd: f64) {
        self.requests += 1;
        // input_tokens + cached_tokens == total_prompt_tokens()
        self.input_tokens += usage
            .input_tokens
            .saturating_add(usage.cache_creation_tokens);
        self.cached_tokens += usage.cache_read_tokens;
        self.output_tokens += usage.output_tokens;
        self.cost_usd += cost_usd;
    }
}

/// Optional per-client daily and monthly spend ceilings (0.0 = unlimited).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ClientSpendCeiling {
    pub daily_usd: f64,
    pub monthly_usd: f64,
}

/// Normalize a client identifier, defaulting to `"default"` when unspecified.
pub fn normalize_client_id(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        "default".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Per-device monotonic G-Counter spend slot for a UTC day or month.
///
/// Costs are represented in integer micro-USD (`1 USD = 1_000_000 micro_usd`)
/// so component-wise `max` merges across peers are exact, associative,
/// commutative, and idempotent without floating-point drift.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceSpendSlot {
    #[serde(default)]
    pub micro_usd: u64,
    #[serde(default)]
    pub calls: u64,
    #[serde(default)]
    pub tokens: u64,
    #[serde(default)]
    pub seq: u64,
}

impl DeviceSpendSlot {
    /// Convert integer micro-USD into USD (`f64`).
    pub fn usd(&self) -> f64 {
        self.micro_usd as f64 / 1_000_000.0
    }

    /// Component-wise G-Counter `max` merge. Returns `true` if any field increased.
    fn merge_max(&mut self, other: &Self) -> bool {
        let mut changed = false;
        if other.micro_usd > self.micro_usd {
            self.micro_usd = other.micro_usd;
            changed = true;
        }
        if other.calls > self.calls {
            self.calls = other.calls;
            changed = true;
        }
        if other.tokens > self.tokens {
            self.tokens = other.tokens;
            changed = true;
        }
        if other.seq > self.seq {
            self.seq = other.seq;
            changed = true;
        }
        changed
    }
}

/// Compact CRDT digest broadcast by a device for its current UTC day and month.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FleetSpendDigest {
    #[serde(default)]
    pub device_id: String,
    #[serde(default)]
    pub day: String,
    #[serde(default)]
    pub day_slot: DeviceSpendSlot,
    #[serde(default)]
    pub month: String,
    #[serde(default)]
    pub month_slot: DeviceSpendSlot,
}

fn usd_to_micro(usd: f64) -> u64 {
    if !usd.is_finite() || usd <= 0.0 {
        return 0;
    }
    let scaled = (usd * 1_000_000.0).round();
    if scaled >= u64::MAX as f64 {
        u64::MAX
    } else {
        scaled as u64
    }
}

/// Structured spend report for status/IPC/proxy endpoints.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpendReportData {
    pub date: String,
    #[serde(default)]
    pub month: String,
    pub spent_today_usd: f64,
    #[serde(default)]
    pub spent_month_usd: f64,
    #[serde(default)]
    pub monthly_budget_usd: f64,
    pub in_flight_usd: f64,
    pub velocity_5m_usd: f64,
    pub budget_state: BudgetPacingState,
    pub soft_target_daily_usd: f64,
    pub effective_target_daily_usd: f64,
    pub hard_ceiling_daily_usd: f64,
    pub active_grants_usd: f64,
    pub consecutive_failures: u32,
    pub tiers: HashMap<String, TierStats>,
    #[serde(default)]
    pub by_client: BTreeMap<String, ClientSpendSummary>,
    pub estimated_frontier_baseline_usd: f64,
    pub estimated_savings_usd: f64,
    #[serde(default)]
    pub fleet_spent_today_usd: f64,
    #[serde(default)]
    pub fleet_spent_month_usd: f64,
    /// Per-device accumulated spend for the current UTC month (local + merged peers).
    #[serde(default)]
    pub by_device: BTreeMap<String, DeviceSpendSlot>,
    /// Per-model spend attribution for the current UTC day.
    #[serde(default)]
    pub by_model: BTreeMap<String, ClientSpendSummary>,
    /// Per-repository spend attribution for the current UTC day (from `X-Fylgia-Repo`).
    #[serde(default)]
    pub by_repo: BTreeMap<String, ClientSpendSummary>,
}

/// Alias for structured spend report used by audit/telemetry modules.
#[allow(dead_code)]
pub type SpendReport = SpendReportData;

/// Per-model pricing override entry configurable under `[pricing.models.<name>]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelPricingOverride {
    pub input_per_million: f64,
    pub output_per_million: f64,
    #[serde(default)]
    pub cache_read_per_million: Option<f64>,
    #[serde(default)]
    pub cache_write_per_million: Option<f64>,
}

impl ModelPricingOverride {
    pub fn to_model_pricing(self) -> ModelPricing {
        let input = self.input_per_million.max(0.0);
        let output = self.output_per_million.max(0.0);
        ModelPricing {
            input_per_million: input,
            output_per_million: output,
            cache_read_per_million: self
                .cache_read_per_million
                .map(|v| v.max(0.0))
                .unwrap_or(input * 0.25),
            cache_write_per_million: self
                .cache_write_per_million
                .map(|v| v.max(0.0))
                .unwrap_or(input),
        }
    }
}

/// Optional `[pricing]` section in `config.toml` allowing user overrides for any model ID.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PricingConfig {
    #[serde(default)]
    pub models: BTreeMap<String, ModelPricingOverride>,
}

static RUNTIME_PRICING_OVERRIDES: once_cell::sync::Lazy<
    std::sync::RwLock<HashMap<String, ModelPricing>>,
> = once_cell::sync::Lazy::new(|| std::sync::RwLock::new(HashMap::new()));

/// Register runtime `[pricing.models]` overrides (hot-reloadable without restart).
pub fn set_pricing_overrides(cfg: &PricingConfig) {
    if let Ok(mut map) = RUNTIME_PRICING_OVERRIDES.write() {
        map.clear();
        for (k, v) in &cfg.models {
            let norm = k.trim().to_ascii_lowercase();
            if !norm.is_empty()
                && v.input_per_million.is_finite()
                && v.output_per_million.is_finite()
            {
                map.insert(norm, v.to_model_pricing());
            }
        }
    }
}

/// Per-model pricing in USD per 1M tokens.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ModelPricing {
    pub input_per_million: f64,
    pub output_per_million: f64,
    pub cache_read_per_million: f64,
    pub cache_write_per_million: f64,
}

impl ModelPricing {
    fn cost_usd(&self, prompt_tokens: u64, completion_tokens: u64) -> f64 {
        (prompt_tokens as f64 / 1_000_000.0) * self.input_per_million
            + (completion_tokens as f64 / 1_000_000.0) * self.output_per_million
    }

    pub fn cost_usd_usage(&self, usage: TokenUsage) -> f64 {
        (usage.input_tokens as f64 / 1_000_000.0) * self.input_per_million
            + (usage.cache_read_tokens as f64 / 1_000_000.0) * self.cache_read_per_million
            + (usage.cache_creation_tokens as f64 / 1_000_000.0) * self.cache_write_per_million
            + (usage.output_tokens as f64 / 1_000_000.0) * self.output_per_million
    }
}

/// Look up pricing for a cloud model id, honoring explicit `[pricing.models]` overrides first,
/// followed by longest/most-specific built-in model matching across providers.
pub fn pricing_for_with_overrides(
    model: &str,
    overrides: &HashMap<String, ModelPricing>,
) -> ModelPricing {
    let m = model.trim().to_ascii_lowercase();
    let bare = m
        .split_once('/')
        .map(|(_, rest)| rest.trim())
        .unwrap_or(m.as_str());

    if !overrides.is_empty() {
        if let Some(p) = overrides.get(&m).or_else(|| overrides.get(bare)) {
            return *p;
        }
        // Longest prefix match against configured overrides (e.g. "claude-sonnet-4" matches dated variants)
        let mut best_prefix: Option<(usize, ModelPricing)> = None;
        for (pat, p) in overrides {
            if (m.starts_with(pat.as_str()) || bare.starts_with(pat.as_str()))
                && best_prefix.is_none_or(|(len, _)| pat.len() > len)
            {
                best_prefix = Some((pat.len(), *p));
            }
        }
        if let Some((_, p)) = best_prefix {
            return p;
        }
    }

    // Specific-first built-in table (longest / most specific variants before family fallbacks).
    let (input, output, cache_read_mult, cache_write_mult) = match bare {
        // Anthropic Claude (prompt cache read = 0.1x, 5m write = 1.25x)
        s if s.contains("claude-opus-4-5") || s.contains("claude-opus-4.5") => {
            (5.0, 25.0, 0.10, 1.25)
        }
        s if s.contains("claude-opus-4") || s.contains("claude-opus") => (15.0, 75.0, 0.10, 1.25),
        s if s.contains("claude-sonnet-4-5")
            || s.contains("claude-sonnet-4.5")
            || s.contains("claude-sonnet-4")
            || s.contains("claude-3.5-sonnet")
            || s.contains("claude-3-5-sonnet")
            || s.contains("claude-3-7-sonnet")
            || s.contains("claude-3.7-sonnet") =>
        {
            (3.0, 15.0, 0.10, 1.25)
        }
        s if s.contains("claude-haiku-4-5") || s.contains("claude-haiku-4.5") => {
            (1.0, 5.0, 0.10, 1.25)
        }
        s if s.contains("claude-3.5-haiku")
            || s.contains("claude-3-5-haiku")
            || s.contains("claude-haiku") =>
        {
            (0.8, 4.0, 0.10, 1.25)
        }
        // OpenAI (most specific before family prefixes)
        s if s.contains("gpt-5-nano") => (0.05, 0.40, 0.10, 1.0),
        s if s.contains("gpt-5-mini") => (0.25, 2.00, 0.10, 1.0),
        s if s.contains("gpt-5") => (1.25, 10.0, 0.10, 1.0),
        s if s.contains("gpt-4o-mini") => (0.15, 0.60, 0.50, 1.0),
        s if s.contains("gpt-4o") => (2.50, 10.0, 0.50, 1.0),
        s if s.contains("gpt-4.1-nano") => (0.10, 0.40, 0.25, 1.0),
        s if s.contains("gpt-4.1-mini") => (0.40, 1.60, 0.25, 1.0),
        s if s.contains("gpt-4.1") => (2.00, 8.00, 0.25, 1.0),
        s if s.contains("gpt-4-turbo") => (10.0, 30.0, 0.50, 1.0),
        s if s.contains("o3-mini") || s.contains("o4-mini") => (1.10, 4.40, 0.25, 1.0),
        s if s.contains("o3-pro") => (20.0, 80.0, 0.25, 1.0),
        s if s == "o3" || s.starts_with("o3-") => (2.00, 8.00, 0.25, 1.0),
        s if s.contains("o1-mini") => (1.10, 4.40, 0.50, 1.0),
        s if s == "o1" || s.starts_with("o1-") => (15.0, 60.0, 0.50, 1.0),
        s if s.contains("gpt-oss-120b") => (0.15, 0.60, 0.50, 1.0),
        // Google Gemini
        s if s.contains("gemini-2.5-flash-lite") => (0.10, 0.40, 0.25, 1.0),
        s if s.contains("gemini-2.5-pro") || s.contains("gemini-1.5-pro") => {
            (1.25, 10.0, 0.25, 1.0)
        }
        s if s.contains("gemini-2.5-flash") || s.contains("gemini-2.0-flash") => {
            (0.15, 0.60, 0.25, 1.0)
        }
        s if s.contains("gemini") => (0.30, 1.20, 0.25, 1.0),
        // xAI Grok (fast/mini separated cleanly from flagship grok-4/grok-3)
        s if s.contains("grok-4-fast") || s.contains("grok-code-fast") => (0.20, 0.50, 0.25, 1.0),
        s if s.contains("grok-3-mini") => (0.30, 0.50, 0.25, 1.0),
        s if s.contains("grok-4") || s.contains("grok-3") || s.contains("grok") => {
            (3.00, 15.0, 0.25, 1.0)
        }
        // DeepSeek (0.1x cache hit)
        s if s.contains("deepseek-r1") || s.contains("deepseek-reasoner") => {
            (0.55, 2.19, 0.10, 1.0)
        }
        s if s.contains("deepseek-v3") || s.contains("deepseek-chat") => (0.27, 1.10, 0.10, 1.0),
        s if s.contains("deepseek") => (0.14, 0.28, 0.10, 1.0),
        // MiniMax & Kimi / Moonshot
        s if s.contains("minimax") => (0.30, 1.20, 0.10, 1.25),
        s if s.contains("kimi") || s.contains("moonshot") => (0.60, 2.50, 0.25, 1.0),
        // Amazon Bedrock Nova
        s if s.contains("nova-pro") => (0.80, 3.20, 0.25, 1.0),
        s if s.contains("nova-lite") => (0.06, 0.24, 0.25, 1.0),
        s if s.contains("nova-micro") => (0.035, 0.14, 0.25, 1.0),
        // Venice / Llama / Qwen / Mistral
        s if s.contains("venice-uncensored") => (0.20, 0.90, 0.50, 1.0),
        s if s.contains("llama-3.1-405b") || s.contains("llama-4") => (2.70, 2.70, 0.50, 1.0),
        s if s.contains("llama-3.3-70b") || s.contains("llama-3.1-70b") => (0.35, 0.40, 0.50, 1.0),
        s if s.contains("llama") => (0.20, 0.40, 0.50, 1.0),
        s if s.contains("qwen") => (0.30, 0.60, 0.50, 1.0),
        s if s.contains("mistral-large") => (2.0, 6.0, 0.50, 1.0),
        // Conservative default: assume a mid-tier paid model.
        _ => (1.0, 4.0, 0.50, 1.0),
    };
    ModelPricing {
        input_per_million: input,
        output_per_million: output,
        cache_read_per_million: input * cache_read_mult,
        cache_write_per_million: input * cache_write_mult,
    }
}

/// Look up pricing for a cloud model id using active runtime `[pricing.models]` overrides
/// plus the built-in model table.
pub fn pricing_for(model: &str) -> ModelPricing {
    if let Ok(guard) = RUNTIME_PRICING_OVERRIDES.read() {
        return pricing_for_with_overrides(model, &guard);
    }
    pricing_for_with_overrides(model, &HashMap::new())
}

/// A single day's accumulated spend.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct DaySpend {
    /// Total estimated cost in USD.
    cost_usd: f64,
    /// Token totals (for observability / debugging).
    prompt_tokens: u64,
    completion_tokens: u64,
    #[serde(default)]
    cache_read_tokens: u64,
    #[serde(default)]
    cache_creation_tokens: u64,
    /// Number of cloud calls.
    calls: u64,
    /// Per-tier breakdown.
    #[serde(default)]
    tiers: HashMap<String, TierStats>,
    /// What these calls would have cost at frontier baseline pricing.
    #[serde(default)]
    estimated_frontier_baseline_usd: f64,
    /// Per-client spend attribution for this UTC day.
    #[serde(default)]
    by_client: BTreeMap<String, ClientSpendSummary>,
    /// Per-model spend attribution for this UTC day.
    #[serde(default)]
    by_model: BTreeMap<String, ClientSpendSummary>,
    /// Per-repository spend attribution for this UTC day.
    #[serde(default)]
    by_repo: BTreeMap<String, ClientSpendSummary>,
    /// Monotonic local sequence counter for CRDT digest emission.
    #[serde(default)]
    local_seq: u64,
}

/// A single UTC month's (`YYYY-MM`) accumulated spend.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct MonthSpend {
    #[serde(default)]
    cost_usd: f64,
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: u64,
    #[serde(default)]
    cache_read_tokens: u64,
    #[serde(default)]
    cache_creation_tokens: u64,
    #[serde(default)]
    calls: u64,
    #[serde(default)]
    by_client: BTreeMap<String, ClientSpendSummary>,
    /// Monotonic local sequence counter for CRDT digest emission.
    #[serde(default)]
    local_seq: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedVelocitySample {
    at_unix_ms: i64,
    cost_usd: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedSpendGrant {
    scope: String,
    extra_usd: f64,
    expires_at_unix_ms: i64,
}

/// On-disk record. Keyed by ISO date (YYYY-MM-DD, UTC) and UTC month (YYYY-MM).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct SpendRecord {
    #[serde(default)]
    days: HashMap<String, DaySpend>,
    #[serde(default)]
    months: HashMap<String, MonthSpend>,
    /// UTC day (`YYYY-MM-DD`) corresponding to `peer_day_spend`.
    #[serde(default)]
    peer_day: String,
    /// Per-device peer G-Counter slots for the current UTC day.
    #[serde(default)]
    peer_day_spend: BTreeMap<String, DeviceSpendSlot>,
    /// UTC month (`YYYY-MM`) corresponding to `peer_month_spend`.
    #[serde(default)]
    peer_month: String,
    /// Per-device peer G-Counter slots for the current UTC month.
    #[serde(default)]
    peer_month_spend: BTreeMap<String, DeviceSpendSlot>,
    /// Crash-durable 5-minute rolling burn velocity samples.
    #[serde(default)]
    recent_settled: Vec<PersistedVelocitySample>,
    /// Crash-durable global consecutive failure streak.
    #[serde(default)]
    consecutive_failures: u32,
    /// Crash-durable per-client consecutive failure streaks.
    #[serde(default)]
    consecutive_failures_by_scope: BTreeMap<String, u32>,
    /// Crash-durable active spend bump grants.
    #[serde(default)]
    active_grants: Vec<PersistedSpendGrant>,
}

impl SpendRecord {
    /// Backfill missing `months` buckets from legacy `days` entries loaded from
    /// older ledger JSON files so monthly budgets reflect prior days in the month.
    fn backfill_missing_months(&mut self) {
        let mut derived: HashMap<String, MonthSpend> = HashMap::new();
        for (day_key, day) in &self.days {
            if day_key.len() < 7 {
                continue;
            }
            let month_key = &day_key[..7];
            if self.months.contains_key(month_key) {
                continue;
            }
            let m = derived.entry(month_key.to_string()).or_default();
            m.cost_usd += day.cost_usd;
            m.prompt_tokens += day.prompt_tokens;
            m.completion_tokens += day.completion_tokens;
            m.cache_read_tokens += day.cache_read_tokens;
            m.cache_creation_tokens += day.cache_creation_tokens;
            m.calls += day.calls;
            for (cid, summary) in &day.by_client {
                let entry = m.by_client.entry(cid.clone()).or_default();
                entry.requests += summary.requests;
                entry.input_tokens += summary.input_tokens;
                entry.cached_tokens += summary.cached_tokens;
                entry.output_tokens += summary.output_tokens;
                entry.cost_usd += summary.cost_usd;
            }
        }
        for (month_key, month_spend) in derived {
            self.months.insert(month_key, month_spend);
        }
    }
}

#[derive(Debug, Clone)]
struct InFlightReservation {
    worst_case_usd: f64,
    created_at: Instant,
    client_id: String,
}

#[derive(Debug, Clone)]
struct VelocitySample {
    at: Instant,
    at_unix_ms: i64,
    cost_usd: f64,
}

#[derive(Debug, Clone)]
struct SpendGrant {
    scope: String,
    extra_usd: f64,
    expires_at: Instant,
    expires_at_unix_ms: i64,
}

#[derive(Debug, Clone)]
struct TierOverrideGrant {
    scope: String,
    tier: ModelTier,
    expires_at: Instant,
}

#[derive(Debug, Default)]
struct SpendInner {
    record: SpendRecord,
    local_device_id: Option<String>,
    in_flight: HashMap<u64, InFlightReservation>,
    next_reservation_id: u64,
    recent_settled: VecDeque<VelocitySample>,
    grants: Vec<SpendGrant>,
    tier_overrides: Vec<TierOverrideGrant>,
    consecutive_failures: u32,
    consecutive_failures_by_scope: BTreeMap<String, u32>,
    monthly_budget_usd: f64,
    client_ceilings: HashMap<String, ClientSpendCeiling>,
    #[cfg(test)]
    clock_override: Option<DateTime<Utc>>,
}

impl SpendInner {
    fn now_utc(&self) -> DateTime<Utc> {
        #[cfg(test)]
        if let Some(dt) = self.clock_override {
            return dt;
        }
        Utc::now()
    }

    fn hydrate_runtime_from_record(&mut self, now: Instant) {
        let now_ms = self.now_utc().timestamp_millis();
        let window_ms = VELOCITY_WINDOW.as_millis() as i64;

        self.recent_settled.clear();
        for sample in &self.record.recent_settled {
            let age_ms = now_ms.saturating_sub(sample.at_unix_ms);
            if age_ms >= 0
                && age_ms < window_ms
                && sample.cost_usd.is_finite()
                && sample.cost_usd > 0.0
            {
                if let Some(at) = now.checked_sub(Duration::from_millis(age_ms as u64)) {
                    self.recent_settled.push_back(VelocitySample {
                        at,
                        at_unix_ms: sample.at_unix_ms,
                        cost_usd: sample.cost_usd,
                    });
                } else {
                    self.recent_settled.push_back(VelocitySample {
                        at: now,
                        at_unix_ms: sample.at_unix_ms,
                        cost_usd: sample.cost_usd,
                    });
                }
            }
        }

        self.grants.clear();
        for grant in &self.record.active_grants {
            let rem_ms = grant.expires_at_unix_ms.saturating_sub(now_ms);
            if rem_ms > 0 && grant.extra_usd.is_finite() && grant.extra_usd > 0.0 {
                self.grants.push(SpendGrant {
                    scope: grant.scope.clone(),
                    extra_usd: grant.extra_usd,
                    expires_at: now + Duration::from_millis(rem_ms as u64),
                    expires_at_unix_ms: grant.expires_at_unix_ms,
                });
            }
        }

        self.consecutive_failures = self.record.consecutive_failures;
        self.consecutive_failures_by_scope = self.record.consecutive_failures_by_scope.clone();
    }

    fn sync_runtime_to_record(&mut self) {
        self.record.recent_settled = self
            .recent_settled
            .iter()
            .map(|s| PersistedVelocitySample {
                at_unix_ms: s.at_unix_ms,
                cost_usd: s.cost_usd,
            })
            .collect();
        self.record.active_grants = self
            .grants
            .iter()
            .map(|g| PersistedSpendGrant {
                scope: g.scope.clone(),
                extra_usd: g.extra_usd,
                expires_at_unix_ms: g.expires_at_unix_ms,
            })
            .collect();
        self.record.consecutive_failures = self.consecutive_failures;
        self.record.consecutive_failures_by_scope = self.consecutive_failures_by_scope.clone();
    }

    fn failure_count_for(&self, client_id: &str) -> u32 {
        let scoped = self
            .consecutive_failures_by_scope
            .get(client_id)
            .copied()
            .unwrap_or(0);
        self.consecutive_failures.max(scoped)
    }

    fn effective_client_ceiling(
        &self,
        client_id: &str,
        override_daily: Option<f64>,
    ) -> Option<ClientSpendCeiling> {
        let registered = self.client_ceilings.get(client_id).copied();
        let override_daily = override_daily.filter(|v| v.is_finite() && *v > 0.0);
        match (registered, override_daily) {
            (Some(mut c), Some(d)) => {
                c.daily_usd = if c.daily_usd > 0.0 {
                    c.daily_usd.min(d)
                } else {
                    d
                };
                Some(c)
            }
            (Some(c), None) => Some(c),
            (None, Some(d)) => Some(ClientSpendCeiling {
                daily_usd: d,
                monthly_usd: 0.0,
            }),
            (None, None) => None,
        }
    }

    fn prune(&mut self, now: Instant) {
        while let Some(front) = self.recent_settled.front() {
            if now.saturating_duration_since(front.at) >= VELOCITY_WINDOW {
                self.recent_settled.pop_front();
            } else {
                break;
            }
        }
        self.grants.retain(|g| g.expires_at > now);
        self.tier_overrides.retain(|g| g.expires_at > now);
    }

    fn in_flight_total_usd(&self) -> f64 {
        self.in_flight.values().map(|r| r.worst_case_usd).sum()
    }

    fn in_flight_for_client_usd(&self, client_id: &str) -> f64 {
        self.in_flight
            .values()
            .filter(|r| r.client_id == client_id)
            .map(|r| r.worst_case_usd)
            .sum()
    }

    fn velocity_5m_usd(&self, now: Instant) -> f64 {
        let settled_5m: f64 = self
            .recent_settled
            .iter()
            .filter(|s| now.saturating_duration_since(s.at) < VELOCITY_WINDOW)
            .map(|s| s.cost_usd)
            .sum();
        let in_flight_5m: f64 = self
            .in_flight
            .values()
            .filter(|r| now.saturating_duration_since(r.created_at) < VELOCITY_WINDOW)
            .map(|r| r.worst_case_usd)
            .sum();
        settled_5m + in_flight_5m
    }

    fn active_grants_usd(&self, scope: &str, now: Instant) -> f64 {
        self.grants
            .iter()
            .filter(|g| g.expires_at > now && (g.scope == scope || g.scope == "*"))
            .map(|g| g.extra_usd)
            .sum()
    }

    fn spent_today_usd(&self, today: &str) -> f64 {
        self.record
            .days
            .get(today)
            .map(|d| d.cost_usd)
            .unwrap_or(0.0)
    }

    fn spent_month_usd(&self, month: &str) -> f64 {
        self.record
            .months
            .get(month)
            .map(|m| m.cost_usd)
            .unwrap_or(0.0)
    }

    fn client_spent_today_usd(&self, today: &str, client_id: &str) -> f64 {
        self.record
            .days
            .get(today)
            .and_then(|d| d.by_client.get(client_id))
            .map(|c| c.cost_usd)
            .unwrap_or(0.0)
    }

    fn client_spent_month_usd(&self, month: &str, client_id: &str) -> f64 {
        self.record
            .months
            .get(month)
            .and_then(|m| m.by_client.get(client_id))
            .map(|c| c.cost_usd)
            .unwrap_or(0.0)
    }

    fn rollover_peer_periods(&mut self, today: &str, month: &str) {
        if self.record.peer_day != today {
            self.record.peer_day_spend.clear();
            self.record.peer_day = today.to_string();
            let _ = self.prune_old_days(today, 90);
        }
        if self.record.peer_month != month {
            self.record.peer_month_spend.clear();
            self.record.peer_month = month.to_string();
        }
    }

    /// Prune daily breakdown buckets older than `retain_days` UTC days while keeping
    /// monthly rollups (`self.record.months`) intact so `cloud_spend.json` stays O(1) bounded.
    fn prune_old_days(&mut self, today: &str, retain_days: i64) -> usize {
        let Ok(today_date) = chrono::NaiveDate::parse_from_str(today, "%Y-%m-%d") else {
            return 0;
        };
        let cutoff = today_date - chrono::Duration::days(retain_days.max(1));
        let before = self.record.days.len();
        self.record.days.retain(|day_key, _| {
            chrono::NaiveDate::parse_from_str(day_key, "%Y-%m-%d")
                .map(|d| d >= cutoff)
                .unwrap_or(true)
        });
        before.saturating_sub(self.record.days.len())
    }

    fn peer_spent_today_usd(&self) -> f64 {
        self.record.peer_day_spend.values().map(|s| s.usd()).sum()
    }

    fn peer_spent_month_usd(&self) -> f64 {
        self.record.peer_month_spend.values().map(|s| s.usd()).sum()
    }

    fn fleet_spent_today_usd(&self, today: &str) -> f64 {
        self.spent_today_usd(today) + self.peer_spent_today_usd()
    }

    fn fleet_spent_month_usd(&self, month: &str) -> f64 {
        self.spent_month_usd(month) + self.peer_spent_month_usd()
    }

    fn local_day_slot(&self, today: &str) -> DeviceSpendSlot {
        match self.record.days.get(today) {
            Some(day) => DeviceSpendSlot {
                micro_usd: usd_to_micro(day.cost_usd),
                calls: day.calls,
                tokens: day.prompt_tokens.saturating_add(day.completion_tokens),
                seq: day.local_seq.max(day.calls),
            },
            None => DeviceSpendSlot::default(),
        }
    }

    fn local_month_slot(&self, month: &str) -> DeviceSpendSlot {
        match self.record.months.get(month) {
            Some(m) => DeviceSpendSlot {
                micro_usd: usd_to_micro(m.cost_usd),
                calls: m.calls,
                tokens: m.prompt_tokens.saturating_add(m.completion_tokens),
                seq: m.local_seq.max(m.calls),
            },
            None => DeviceSpendSlot::default(),
        }
    }
}

/// RAII handle for an atomic pre-flight spend reservation.
///
/// Must be reconciled via `reconcile(prompt_tokens, completion_tokens)` once
/// the upstream call finishes. If dropped without reconciling (panic, stream
/// disconnect, task cancellation), `Drop` deterministically settles
/// `worst_case_usd` so aborted streams never under-count spend.
pub struct SpendReservation {
    id: u64,
    model: String,
    tier: ModelTier,
    client_id: String,
    repo: Option<String>,
    worst_case_usd: f64,
    tracker: SpendTracker,
    reconciled: bool,
}

impl SpendReservation {
    /// Attach an optional sanitized git repository name for `by_repo` spend attribution.
    pub fn with_repo(mut self, repo: Option<String>) -> Self {
        self.repo = repo.map(|r| r.trim().to_string()).filter(|r| !r.is_empty());
        self
    }

    #[allow(dead_code)]
    pub fn worst_case_usd(&self) -> f64 {
        self.worst_case_usd
    }

    #[allow(dead_code)]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Settle the reservation with actual token counts and persist atomically.
    ///
    /// If `prompt_tokens == 0 && completion_tokens == 0` (e.g. provider omitted
    /// usage), `worst_case_usd` is retained conservatively.
    pub fn reconcile(self, prompt_tokens: u64, completion_tokens: u64) -> Result<f64> {
        self.reconcile_usage(TokenUsage {
            input_tokens: prompt_tokens,
            output_tokens: completion_tokens,
            cache_read_tokens: 0,
            cache_creation_tokens: 0,
        })
    }

    /// Settle the reservation with detailed cache-aware [`TokenUsage`] and persist atomically.
    ///
    /// If all token counts are zero (e.g. provider omitted usage), `worst_case_usd`
    /// is retained conservatively.
    pub fn reconcile_usage(mut self, usage: TokenUsage) -> Result<f64> {
        self.reconciled = true;
        let actual_cost = if usage.is_empty() {
            self.worst_case_usd
        } else {
            pricing_for(&self.model).cost_usd_usage(usage)
        };

        let json = self.tracker.settle_reservation(
            self.id,
            self.tier,
            &self.client_id,
            &self.model,
            self.repo.as_deref(),
            actual_cost,
            usage,
            true,
        )?;

        if let (Some(path), Some(payload)) = (&self.tracker.path, json) {
            write_atomic_0600(path, &payload)?;
        }

        debug!(
            "Reconciled cloud call: {} ({} in + {} cache_read + {} cache_write + {} out) = ${:.6}",
            self.model,
            usage.input_tokens,
            usage.cache_read_tokens,
            usage.cache_creation_tokens,
            usage.output_tokens,
            actual_cost
        );
        Ok(actual_cost)
    }

    /// Release the reservation without charging any spend (`$0.00` settled).
    ///
    /// Used when an upstream request fails with a non-2xx HTTP response
    /// (`4xx`/`5xx`) or fails before receiving a successful response.
    pub fn cancel(mut self) {
        self.reconciled = true;
        self.tracker.release_reservation(self.id);
        debug!(
            "Cancelled cloud spend reservation #{} ({}, worst_case=${:.6}) -> $0.00 settled",
            self.id, self.model, self.worst_case_usd
        );
    }
}

impl Drop for SpendReservation {
    fn drop(&mut self) {
        if self.reconciled {
            return;
        }
        self.reconciled = true;
        let json = match self.tracker.settle_reservation(
            self.id,
            self.tier,
            &self.client_id,
            &self.model,
            self.repo.as_deref(),
            self.worst_case_usd,
            TokenUsage::default(),
            false,
        ) {
            Ok(j) => j,
            Err(e) => {
                warn!("Failed to settle dropped SpendReservation: {}", e);
                return;
            }
        };
        if let (Some(path), Some(payload)) = (&self.tracker.path, json) {
            if let Err(e) = write_atomic_0600(path, &payload) {
                warn!("Failed to persist dropped SpendReservation: {}", e);
            }
        }
    }
}

/// Thread-safe, persistent cloud spend tracker with atomic pre-flight reservations.
#[derive(Clone)]
pub struct SpendTracker {
    inner: Arc<Mutex<SpendInner>>,
    /// `None` = in-memory only (tests); persistence is skipped.
    path: Option<PathBuf>,
}

impl SpendTracker {
    /// Load (or create) the tracker at `path` (a JSON file).
    pub async fn load(path: PathBuf) -> Self {
        let mut record = match tokio::fs::read_to_string(&path).await {
            Ok(content) => serde_json::from_str(&content).unwrap_or_else(|e| {
                warn!("Corrupt spend record at {:?}, starting fresh: {}", path, e);
                SpendRecord::default()
            }),
            Err(_) => SpendRecord::default(),
        };
        record.backfill_missing_months();
        let mut inner = SpendInner {
            record,
            ..Default::default()
        };
        inner.hydrate_runtime_from_record(Instant::now());
        Self {
            inner: Arc::new(Mutex::new(inner)),
            path: Some(path),
        }
    }

    /// An in-memory tracker (no persistence).
    #[allow(dead_code)]
    pub fn in_memory() -> Self {
        Self {
            inner: Arc::new(Mutex::new(SpendInner::default())),
            path: None,
        }
    }

    /// Configure the UTC monthly spend ceiling (`0.0` = unlimited).
    #[allow(dead_code)]
    pub fn set_monthly_budget_usd(&self, usd: f64) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.monthly_budget_usd = if usd.is_finite() && usd > 0.0 {
            usd
        } else {
            0.0
        };
    }

    /// Builder convenience for setting the monthly spend ceiling (`0.0` = unlimited).
    #[allow(dead_code)]
    pub fn with_monthly_budget_usd(self, usd: f64) -> Self {
        self.set_monthly_budget_usd(usd);
        self
    }

    /// Current monthly spend ceiling in USD (`0.0` = unlimited).
    #[allow(dead_code)]
    pub fn monthly_budget_usd(&self) -> f64 {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.monthly_budget_usd
    }

    /// Configure optional per-client daily and monthly spend ceilings (`0.0` = unlimited).
    #[allow(dead_code)]
    pub fn set_client_ceiling(&self, client_id: &str, daily_usd: f64, monthly_usd: f64) {
        let key = normalize_client_id(client_id);
        let ceiling = ClientSpendCeiling {
            daily_usd: if daily_usd.is_finite() && daily_usd > 0.0 {
                daily_usd
            } else {
                0.0
            },
            monthly_usd: if monthly_usd.is_finite() && monthly_usd > 0.0 {
                monthly_usd
            } else {
                0.0
            },
        };
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if ceiling.daily_usd == 0.0 && ceiling.monthly_usd == 0.0 {
            inner.client_ceilings.remove(&key);
        } else {
            inner.client_ceilings.insert(key, ceiling);
        }
    }

    /// Configure the local device identifier used for fleet spend CRDT digests.
    #[allow(dead_code)]
    pub fn set_local_device_id(&self, device_id: &str) {
        let trimmed = device_id.trim();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.local_device_id = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        };
    }

    /// Builder convenience for setting the local device identifier.
    #[allow(dead_code)]
    pub fn with_local_device_id(self, device_id: &str) -> Self {
        self.set_local_device_id(device_id);
        self
    }

    /// Export this device's current UTC day and month G-Counter slot digest.
    #[allow(dead_code)]
    pub fn export_fleet_digest(&self, local_device_id: &str) -> FleetSpendDigest {
        let trimmed = local_device_id.trim();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if inner.local_device_id.is_none() && !trimmed.is_empty() {
            inner.local_device_id = Some(trimmed.to_string());
        }
        let (today, month) = Self::day_and_month_keys(inner.now_utc());
        inner.rollover_peer_periods(&today, &month);
        FleetSpendDigest {
            device_id: trimmed.to_string(),
            day: today.clone(),
            day_slot: inner.local_day_slot(&today),
            month: month.clone(),
            month_slot: inner.local_month_slot(&month),
        }
    }

    /// Merge a peer's [`FleetSpendDigest`] using component-wise `max` per
    /// `(period, device_id)` G-Counter slot.
    ///
    /// Strictly idempotent and immune to replays or out-of-order delivery.
    /// Ignores digests for empty/local device IDs or non-current days/months.
    /// Returns `true` if any local peer slot increased.
    #[allow(dead_code)]
    pub fn merge_peer_digest(&self, digest: &FleetSpendDigest) -> bool {
        let peer_id = digest.device_id.trim();
        if peer_id.is_empty() {
            return false;
        }

        let (changed, json) = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if inner
                .local_device_id
                .as_deref()
                .is_some_and(|local_id| local_id == peer_id)
            {
                return false;
            }

            let (today, month) = Self::day_and_month_keys(inner.now_utc());
            inner.rollover_peer_periods(&today, &month);

            let mut changed = false;

            if digest.day == today && digest.day_slot != DeviceSpendSlot::default() {
                let slot = inner
                    .record
                    .peer_day_spend
                    .entry(peer_id.to_string())
                    .or_default();
                if slot.merge_max(&digest.day_slot) {
                    changed = true;
                }
            }

            if digest.month == month && digest.month_slot != DeviceSpendSlot::default() {
                let slot = inner
                    .record
                    .peer_month_spend
                    .entry(peer_id.to_string())
                    .or_default();
                if slot.merge_max(&digest.month_slot) {
                    changed = true;
                }
            }

            let json = if changed && self.path.is_some() {
                serde_json::to_string_pretty(&inner.record).ok()
            } else {
                None
            };
            (changed, json)
        };

        if let (Some(path), Some(payload)) = (&self.path, json) {
            if let Err(e) = write_atomic_0600(path, &payload) {
                warn!("Failed to persist merged fleet spend digest: {}", e);
            }
        }

        changed
    }

    #[cfg(test)]
    pub(crate) fn set_test_utc(&self, dt: Option<DateTime<Utc>>) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.clock_override = dt;
    }

    fn day_and_month_keys(dt: DateTime<Utc>) -> (String, String) {
        (
            dt.format("%Y-%m-%d").to_string(),
            dt.format("%Y-%m").to_string(),
        )
    }

    /// Conservative worst-case USD estimate for pre-flight reservation.
    pub fn estimate_worst_case_usd(
        model: &str,
        prompt_tokens: u64,
        max_completion_tokens: u64,
    ) -> f64 {
        pricing_for(model).cost_usd(prompt_tokens, max_completion_tokens)
    }

    /// Atomically check limits and reserve worst-case spend for an upcoming cloud call.
    ///
    /// Never awaits while holding the mutex.
    pub fn reserve_spend(
        &self,
        model: &str,
        tier: ModelTier,
        prompt_tokens: u64,
        max_completion_tokens: u64,
        limits: &SpendLimits,
    ) -> std::result::Result<SpendReservation, SpendBlockReason> {
        let worst_case_usd =
            Self::estimate_worst_case_usd(model, prompt_tokens, max_completion_tokens);
        let now = Instant::now();
        let client_id = normalize_client_id(&limits.client_scope);

        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (today, month) = Self::day_and_month_keys(inner.now_utc());
        inner.prune(now);
        inner.rollover_peer_periods(&today, &month);

        let grants = inner.active_grants_usd(&limits.client_scope, now);
        let failures = inner.failure_count_for(&client_id);
        if limits.runaway_max_repeat_failures > 0 && failures >= limits.runaway_max_repeat_failures
        {
            return Err(SpendBlockReason::RunawayLoop {
                consecutive_failures: failures,
                max_failures: limits.runaway_max_repeat_failures,
            });
        }

        let velocity_5m_usd = inner.velocity_5m_usd(now);
        let effective_velocity_limit = limits.runaway_velocity_usd_5m + grants;
        if limits.runaway_velocity_usd_5m > 0.0
            && velocity_5m_usd + worst_case_usd > effective_velocity_limit
        {
            return Err(SpendBlockReason::RunawayVelocity {
                velocity_5m_usd,
                limit_5m_usd: effective_velocity_limit,
                worst_case_usd,
            });
        }

        let spent_today = inner.fleet_spent_today_usd(&today);
        let in_flight = inner.in_flight_total_usd();
        let projected_usd = spent_today + in_flight + worst_case_usd;

        if limits.hard_ceiling_daily_usd > 0.0
            && projected_usd > limits.hard_ceiling_daily_usd + grants
        {
            return Err(SpendBlockReason::HardCeilingExceeded {
                projected_usd,
                hard_ceiling_usd: limits.hard_ceiling_daily_usd + grants,
            });
        }

        let spent_month = inner.fleet_spent_month_usd(&month);
        let projected_month_usd = spent_month + in_flight + worst_case_usd;
        if inner.monthly_budget_usd > 0.0 && projected_month_usd > inner.monthly_budget_usd + grants
        {
            return Err(SpendBlockReason::HardCeilingExceeded {
                projected_usd: projected_month_usd,
                hard_ceiling_usd: inner.monthly_budget_usd + grants,
            });
        }

        if let Some(client_limit) =
            inner.effective_client_ceiling(&client_id, limits.client_hard_ceiling_daily_usd)
        {
            let client_in_flight = inner.in_flight_for_client_usd(&client_id);
            if client_limit.daily_usd > 0.0 {
                let projected_client_day = inner.client_spent_today_usd(&today, &client_id)
                    + client_in_flight
                    + worst_case_usd;
                if projected_client_day > client_limit.daily_usd + grants {
                    return Err(SpendBlockReason::HardCeilingExceeded {
                        projected_usd: projected_client_day,
                        hard_ceiling_usd: client_limit.daily_usd + grants,
                    });
                }
            }
            if client_limit.monthly_usd > 0.0 {
                let projected_client_month = inner.client_spent_month_usd(&month, &client_id)
                    + client_in_flight
                    + worst_case_usd;
                if projected_client_month > client_limit.monthly_usd + grants {
                    return Err(SpendBlockReason::HardCeilingExceeded {
                        projected_usd: projected_client_month,
                        hard_ceiling_usd: client_limit.monthly_usd + grants,
                    });
                }
            }
        }

        if limits.single_call_confirm_usd > 0.0
            && worst_case_usd > limits.single_call_confirm_usd + grants
        {
            return Err(SpendBlockReason::SingleCallThreshold {
                worst_case_usd,
                threshold_usd: limits.single_call_confirm_usd + grants,
            });
        }

        if limits.soft_target_daily_usd > 0.0 {
            let effective_target_usd = limits.soft_target_daily_usd + grants;
            if projected_usd > effective_target_usd {
                return Err(SpendBlockReason::SoftTargetExceeded {
                    projected_usd,
                    effective_target_usd,
                });
            }
        }

        let id = inner.next_reservation_id;
        inner.next_reservation_id = inner.next_reservation_id.wrapping_add(1);
        inner.in_flight.insert(
            id,
            InFlightReservation {
                worst_case_usd,
                created_at: now,
                client_id: client_id.clone(),
            },
        );

        Ok(SpendReservation {
            id,
            model: model.to_string(),
            tier,
            client_id,
            repo: None,
            worst_case_usd,
            tracker: self.clone(),
            reconciled: false,
        })
    }

    fn release_reservation(&self, id: u64) {
        let now = Instant::now();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.in_flight.remove(&id);
        inner.prune(now);
    }

    #[allow(clippy::too_many_arguments)]
    fn settle_reservation(
        &self,
        id: u64,
        tier: ModelTier,
        client_id: &str,
        model: &str,
        repo: Option<&str>,
        actual_cost: f64,
        usage: TokenUsage,
        reset_failures: bool,
    ) -> Result<Option<String>> {
        let now = Instant::now();
        let total_prompt = usage.total_prompt_tokens();
        let baseline_cost = pricing_for(FRONTIER_BASELINE_MODEL).cost_usd_usage(usage);
        let client_key = normalize_client_id(client_id);
        let model_key = model.trim().to_string();
        let repo_key = repo
            .map(str::trim)
            .filter(|r| !r.is_empty())
            .map(|r| r.chars().take(128).collect::<String>());

        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (today, month) = Self::day_and_month_keys(inner.now_utc());
        inner.in_flight.remove(&id);
        inner.prune(now);

        {
            let day = inner.record.days.entry(today).or_default();
            day.cost_usd += actual_cost.max(0.0);
            day.prompt_tokens += total_prompt;
            day.completion_tokens += usage.output_tokens;
            day.cache_read_tokens += usage.cache_read_tokens;
            day.cache_creation_tokens += usage.cache_creation_tokens;
            day.calls += 1;
            day.local_seq = day.local_seq.max(day.calls).saturating_add(1);
            day.estimated_frontier_baseline_usd += baseline_cost;

            let tier_stats = day.tiers.entry(tier.as_str().to_string()).or_default();
            tier_stats.calls += 1;
            tier_stats.cost_usd += actual_cost.max(0.0);
            tier_stats.prompt_tokens += total_prompt;
            tier_stats.completion_tokens += usage.output_tokens;
            tier_stats.cache_read_tokens += usage.cache_read_tokens;
            tier_stats.cache_creation_tokens += usage.cache_creation_tokens;

            day.by_client
                .entry(client_key.clone())
                .or_default()
                .record_usage(usage, actual_cost);
            if !model_key.is_empty() {
                day.by_model
                    .entry(model_key)
                    .or_default()
                    .record_usage(usage, actual_cost);
            }
            if let Some(ref rk) = repo_key {
                day.by_repo
                    .entry(rk.clone())
                    .or_default()
                    .record_usage(usage, actual_cost);
            }
        }

        {
            let month_entry = inner.record.months.entry(month).or_default();
            month_entry.cost_usd += actual_cost.max(0.0);
            month_entry.prompt_tokens += total_prompt;
            month_entry.completion_tokens += usage.output_tokens;
            month_entry.cache_read_tokens += usage.cache_read_tokens;
            month_entry.cache_creation_tokens += usage.cache_creation_tokens;
            month_entry.calls += 1;
            month_entry.local_seq = month_entry
                .local_seq
                .max(month_entry.calls)
                .saturating_add(1);
            month_entry
                .by_client
                .entry(client_key.clone())
                .or_default()
                .record_usage(usage, actual_cost);
        }

        let at_unix_ms = inner.now_utc().timestamp_millis();
        inner.recent_settled.push_back(VelocitySample {
            at: now,
            at_unix_ms,
            cost_usd: actual_cost,
        });
        if reset_failures {
            inner.consecutive_failures = 0;
            inner.consecutive_failures_by_scope.remove(&client_key);
        }
        inner.sync_runtime_to_record();

        if self.path.is_some() {
            Ok(Some(serde_json::to_string_pretty(&inner.record)?))
        } else {
            Ok(None)
        }
    }

    /// Record a local inference call (zero USD cost, tracks frontier baseline savings).
    #[allow(dead_code)]
    pub async fn record_local_call(
        &self,
        prompt_tokens: u64,
        completion_tokens: u64,
    ) -> Result<()> {
        self.record_local_call_for_client("default", prompt_tokens, completion_tokens)
            .await
    }

    /// Record a local inference call attributed to `client_id` (zero USD cost).
    #[allow(dead_code)]
    pub async fn record_local_call_for_client(
        &self,
        client_id: &str,
        prompt_tokens: u64,
        completion_tokens: u64,
    ) -> Result<()> {
        self.record_zero_cost_call_for_client(
            ModelTier::Local,
            client_id,
            prompt_tokens,
            completion_tokens,
        )
        .await
    }

    /// Record a peer-local (`mesh-llm` / Tailscale GPU) inference call (zero USD cost).
    #[allow(dead_code)]
    pub async fn record_peer_local_call(
        &self,
        prompt_tokens: u64,
        completion_tokens: u64,
    ) -> Result<()> {
        self.record_zero_cost_call_for_client(
            ModelTier::PeerLocal,
            "default",
            prompt_tokens,
            completion_tokens,
        )
        .await
    }

    /// Record a zero-USD-cost inference call under `tier` (`Local` or `PeerLocal`).
    pub async fn record_zero_cost_call_for_client(
        &self,
        tier: ModelTier,
        client_id: &str,
        prompt_tokens: u64,
        completion_tokens: u64,
    ) -> Result<()> {
        let baseline_cost =
            pricing_for(FRONTIER_BASELINE_MODEL).cost_usd(prompt_tokens, completion_tokens);
        let client_key = normalize_client_id(client_id);
        let usage = TokenUsage {
            input_tokens: prompt_tokens,
            output_tokens: completion_tokens,
            cache_read_tokens: 0,
            cache_creation_tokens: 0,
        };

        let json = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let (today, month) = Self::day_and_month_keys(inner.now_utc());
            {
                let day = inner.record.days.entry(today).or_default();
                day.estimated_frontier_baseline_usd += baseline_cost;
                day.local_seq = day.local_seq.max(day.calls).saturating_add(1);
                let tier_stats = day.tiers.entry(tier.as_str().to_string()).or_default();
                tier_stats.calls += 1;
                tier_stats.prompt_tokens += prompt_tokens;
                tier_stats.completion_tokens += completion_tokens;
                day.by_client
                    .entry(client_key.clone())
                    .or_default()
                    .record_usage(usage, 0.0);
            }
            {
                let month_entry = inner.record.months.entry(month).or_default();
                month_entry.prompt_tokens += prompt_tokens;
                month_entry.completion_tokens += completion_tokens;
                month_entry.calls += 1;
                month_entry.local_seq = month_entry
                    .local_seq
                    .max(month_entry.calls)
                    .saturating_add(1);
                month_entry
                    .by_client
                    .entry(client_key)
                    .or_default()
                    .record_usage(usage, 0.0);
            }

            if self.path.is_some() {
                Some(serde_json::to_string_pretty(&inner.record)?)
            } else {
                None
            }
        };

        if let (Some(path), Some(payload)) = (&self.path, json) {
            let path = path.clone();
            tokio::task::spawn_blocking(move || write_atomic_0600(&path, &payload)).await??;
        }
        Ok(())
    }

    fn persist_record_sync(&self, payload: Option<String>) {
        if let (Some(path), Some(json)) = (&self.path, payload) {
            if let Err(e) = write_atomic_0600(path, &json) {
                warn!(
                    "Failed to persist spend governance state to {:?}: {}",
                    path, e
                );
            }
        }
    }

    /// Record a global upstream failure for the runaway loop circuit breaker.
    pub fn record_upstream_failure(&self) {
        let payload = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            inner.consecutive_failures = inner.consecutive_failures.saturating_add(1);
            inner.sync_runtime_to_record();
            self.path
                .as_ref()
                .and_then(|_| serde_json::to_string_pretty(&inner.record).ok())
        };
        self.persist_record_sync(payload);
    }

    /// Record a client-scoped upstream failure (including repeated 4xx loops) so one
    /// broken client does not trip the runaway circuit breaker for unrelated clients.
    pub fn record_upstream_failure_for(&self, client_scope: &str) {
        let key = normalize_client_id(client_scope);
        let payload = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let entry = inner.consecutive_failures_by_scope.entry(key).or_insert(0);
            *entry = entry.saturating_add(1);
            inner.sync_runtime_to_record();
            self.path
                .as_ref()
                .and_then(|_| serde_json::to_string_pretty(&inner.record).ok())
        };
        self.persist_record_sync(payload);
    }

    /// Reset the global runaway loop circuit breaker on upstream success.
    pub fn record_upstream_success(&self) {
        let payload = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            inner.consecutive_failures = 0;
            inner.sync_runtime_to_record();
            self.path
                .as_ref()
                .and_then(|_| serde_json::to_string_pretty(&inner.record).ok())
        };
        self.persist_record_sync(payload);
    }

    /// Reset a client-scoped failure streak on upstream success.
    pub fn record_upstream_success_for(&self, client_scope: &str) {
        let key = normalize_client_id(client_scope);
        let payload = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            inner.consecutive_failures = 0;
            inner.consecutive_failures_by_scope.remove(&key);
            inner.sync_runtime_to_record();
            self.path
                .as_ref()
                .and_then(|_| serde_json::to_string_pretty(&inner.record).ok())
        };
        self.persist_record_sync(payload);
    }

    /// Grant a session-scoped temporary spend bump and clear any runaway failure streak.
    pub fn grant_bump(&self, scope: &str, extra_usd: f64, ttl: Duration) {
        let now = Instant::now();
        let key = normalize_client_id(scope);
        let payload = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            inner.prune(now);
            let expires_at_unix_ms = inner
                .now_utc()
                .timestamp_millis()
                .saturating_add(ttl.as_millis() as i64);
            inner.grants.push(SpendGrant {
                scope: scope.to_string(),
                extra_usd: extra_usd.max(0.0),
                expires_at: now + ttl,
                expires_at_unix_ms,
            });
            inner.consecutive_failures = 0;
            inner.consecutive_failures_by_scope.remove(&key);
            if scope == "*" {
                inner.consecutive_failures_by_scope.clear();
            }
            inner.sync_runtime_to_record();
            self.path
                .as_ref()
                .and_then(|_| serde_json::to_string_pretty(&inner.record).ok())
        };
        self.persist_record_sync(payload);
    }

    /// Grant a session-scoped temporary tier override (`RunCheap` / `RunLocal`) and clear
    /// any runaway failure streak so the next request routes immediately to the chosen tier.
    pub fn grant_tier_override(&self, scope: &str, tier: ModelTier, ttl: Duration) {
        let now = Instant::now();
        let key = normalize_client_id(scope);
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.prune(now);
        inner
            .tier_overrides
            .retain(|g| !(g.scope == key || g.scope == scope));
        inner.tier_overrides.push(TierOverrideGrant {
            scope: key.clone(),
            tier,
            expires_at: now + ttl,
        });
        inner.consecutive_failures = 0;
        inner.consecutive_failures_by_scope.remove(&key);
        if scope == "*" {
            inner.consecutive_failures_by_scope.clear();
        }
    }

    /// Return the active temporary tier override (`RunCheap` / `RunLocal`) for `scope`, if any.
    pub fn active_tier_override(&self, scope: &str) -> Option<ModelTier> {
        let now = Instant::now();
        let key = normalize_client_id(scope);
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.prune(now);
        inner
            .tier_overrides
            .iter()
            .rev()
            .find(|g| g.expires_at > now && (g.scope == key || g.scope == "*"))
            .map(|g| g.tier)
    }

    /// Compute current budget pacing state under `limits`.
    pub fn pacing_state(&self, limits: &SpendLimits) -> BudgetPacingState {
        let now = Instant::now();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (today, month) = Self::day_and_month_keys(inner.now_utc());
        inner.prune(now);
        inner.rollover_peer_periods(&today, &month);
        Self::compute_pacing(&inner, &today, &month, now, limits)
    }

    fn compute_pacing(
        inner: &SpendInner,
        today: &str,
        month: &str,
        now: Instant,
        limits: &SpendLimits,
    ) -> BudgetPacingState {
        let client_id = normalize_client_id(&limits.client_scope);
        let grants = inner.active_grants_usd(&limits.client_scope, now);
        let failures = inner.failure_count_for(&client_id);
        if limits.runaway_max_repeat_failures > 0 && failures >= limits.runaway_max_repeat_failures
        {
            return BudgetPacingState::RunawayPaused;
        }

        let velocity_5m = inner.velocity_5m_usd(now);
        if limits.runaway_velocity_usd_5m > 0.0
            && velocity_5m >= limits.runaway_velocity_usd_5m + grants
        {
            return BudgetPacingState::RunawayPaused;
        }

        let in_flight = inner.in_flight_total_usd();
        let projected = inner.fleet_spent_today_usd(today) + in_flight;
        if limits.hard_ceiling_daily_usd > 0.0
            && projected >= limits.hard_ceiling_daily_usd + grants
        {
            return BudgetPacingState::HardCeiling;
        }

        if inner.monthly_budget_usd > 0.0
            && inner.fleet_spent_month_usd(month) + in_flight >= inner.monthly_budget_usd + grants
        {
            return BudgetPacingState::HardCeiling;
        }

        if let Some(client_limit) =
            inner.effective_client_ceiling(&client_id, limits.client_hard_ceiling_daily_usd)
        {
            let client_in_flight = inner.in_flight_for_client_usd(&client_id);
            if client_limit.daily_usd > 0.0
                && inner.client_spent_today_usd(today, &client_id) + client_in_flight
                    >= client_limit.daily_usd + grants
            {
                return BudgetPacingState::HardCeiling;
            }
            if client_limit.monthly_usd > 0.0
                && inner.client_spent_month_usd(month, &client_id) + client_in_flight
                    >= client_limit.monthly_usd + grants
            {
                return BudgetPacingState::HardCeiling;
            }
        }

        if limits.soft_target_daily_usd > 0.0 {
            let effective_target = limits.soft_target_daily_usd + grants;
            if projected >= effective_target {
                return BudgetPacingState::OverTarget;
            }
            if limits.conserve_threshold_pct > 0 && effective_target > 0.0 {
                let conserve_at = effective_target * (limits.conserve_threshold_pct as f64 / 100.0);
                if projected >= conserve_at {
                    return BudgetPacingState::Conserve;
                }
            }
        }

        BudgetPacingState::Normal
    }

    /// Generate a full spend report snapshot under `limits`.
    pub fn report(&self, limits: &SpendLimits) -> SpendReportData {
        let now = Instant::now();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (today, month) = Self::day_and_month_keys(inner.now_utc());
        inner.prune(now);
        inner.rollover_peer_periods(&today, &month);

        let spent_today_usd = inner.spent_today_usd(&today);
        let spent_month_usd = inner.spent_month_usd(&month);
        let fleet_spent_today_usd = inner.fleet_spent_today_usd(&today);
        let fleet_spent_month_usd = inner.fleet_spent_month_usd(&month);
        let monthly_budget_usd = inner.monthly_budget_usd;
        let in_flight_usd = inner.in_flight_total_usd();
        let velocity_5m_usd = inner.velocity_5m_usd(now);
        let active_grants_usd = inner.active_grants_usd(&limits.client_scope, now);
        let effective_target_daily_usd = if limits.soft_target_daily_usd > 0.0 {
            limits.soft_target_daily_usd + active_grants_usd
        } else {
            0.0
        };
        let budget_state = Self::compute_pacing(&inner, &today, &month, now, limits);

        let (tiers, estimated_frontier_baseline_usd) = match inner.record.days.get(&today) {
            Some(day) => (day.tiers.clone(), day.estimated_frontier_baseline_usd),
            None => (HashMap::new(), 0.0),
        };
        let by_client = inner
            .record
            .months
            .get(&month)
            .map(|m| m.by_client.clone())
            .unwrap_or_default();
        let mut by_device = inner.record.peer_month_spend.clone();
        let local_month_slot = inner.local_month_slot(&month);
        if local_month_slot != DeviceSpendSlot::default() || inner.local_device_id.is_some() {
            let local_key = inner
                .local_device_id
                .clone()
                .unwrap_or_else(|| "local".to_string());
            by_device.insert(local_key, local_month_slot);
        }
        let (by_model, by_repo) = match inner.record.days.get(&today) {
            Some(day) => (day.by_model.clone(), day.by_repo.clone()),
            None => (BTreeMap::new(), BTreeMap::new()),
        };
        let estimated_savings_usd = (estimated_frontier_baseline_usd - spent_today_usd).max(0.0);

        SpendReportData {
            date: today,
            month,
            spent_today_usd,
            spent_month_usd,
            monthly_budget_usd,
            in_flight_usd,
            velocity_5m_usd,
            budget_state,
            soft_target_daily_usd: limits.soft_target_daily_usd,
            effective_target_daily_usd,
            hard_ceiling_daily_usd: limits.hard_ceiling_daily_usd,
            active_grants_usd,
            consecutive_failures: inner.consecutive_failures,
            tiers,
            by_client,
            estimated_frontier_baseline_usd,
            estimated_savings_usd,
            fleet_spent_today_usd,
            fleet_spent_month_usd,
            by_device,
            by_model,
            by_repo,
        }
    }

    /// Backwards-compatible: record a completed cloud call and persist.
    #[allow(dead_code)]
    pub async fn record(
        &self,
        model: &str,
        prompt_tokens: u64,
        completion_tokens: u64,
    ) -> Result<()> {
        self.record_for_client("default", model, prompt_tokens, completion_tokens)
            .await
    }

    /// Record a completed cloud call attributed to `client_id` and persist.
    #[allow(dead_code)]
    pub async fn record_for_client(
        &self,
        client_id: &str,
        model: &str,
        prompt_tokens: u64,
        completion_tokens: u64,
    ) -> Result<()> {
        let cost = pricing_for(model).cost_usd(prompt_tokens, completion_tokens);
        let baseline =
            pricing_for(FRONTIER_BASELINE_MODEL).cost_usd(prompt_tokens, completion_tokens);
        let now = Instant::now();
        let client_key = normalize_client_id(client_id);
        let usage = TokenUsage {
            input_tokens: prompt_tokens,
            output_tokens: completion_tokens,
            cache_read_tokens: 0,
            cache_creation_tokens: 0,
        };

        let json = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let (today, month) = Self::day_and_month_keys(inner.now_utc());
            inner.prune(now);
            {
                let day = inner.record.days.entry(today.clone()).or_default();
                day.cost_usd += cost.max(0.0);
                day.prompt_tokens += prompt_tokens;
                day.completion_tokens += completion_tokens;
                day.calls += 1;
                day.local_seq = day.local_seq.max(day.calls).saturating_add(1);
                day.estimated_frontier_baseline_usd += baseline;
                day.by_client
                    .entry(client_key.clone())
                    .or_default()
                    .record_usage(usage, cost);
            }
            {
                let month_entry = inner.record.months.entry(month.clone()).or_default();
                month_entry.cost_usd += cost.max(0.0);
                month_entry.prompt_tokens += prompt_tokens;
                month_entry.completion_tokens += completion_tokens;
                month_entry.calls += 1;
                month_entry.local_seq = month_entry
                    .local_seq
                    .max(month_entry.calls)
                    .saturating_add(1);
                month_entry
                    .by_client
                    .entry(client_key)
                    .or_default()
                    .record_usage(usage, cost);
            }
            inner.rollover_peer_periods(&today, &month);
            let at_unix_ms = inner.now_utc().timestamp_millis();
            inner.recent_settled.push_back(VelocitySample {
                at: now,
                at_unix_ms,
                cost_usd: cost,
            });
            inner.consecutive_failures = 0;
            inner.sync_runtime_to_record();

            if self.path.is_some() {
                Some(serde_json::to_string_pretty(&inner.record)?)
            } else {
                None
            }
        };

        debug!(
            "Cloud call: {} ({}+{} tokens) = ${:.6}",
            model, prompt_tokens, completion_tokens, cost
        );

        if let (Some(path), Some(payload)) = (&self.path, json) {
            let path = path.clone();
            tokio::task::spawn_blocking(move || write_atomic_0600(&path, &payload)).await??;
        }
        Ok(())
    }

    /// Estimated USD spent today (UTC).
    pub async fn spent_today_usd(&self) -> f64 {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (today, _) = Self::day_and_month_keys(inner.now_utc());
        inner.spent_today_usd(&today)
    }

    /// Estimated USD spent in the current UTC month (`YYYY-MM`).
    #[allow(dead_code)]
    pub async fn spent_month_usd(&self) -> f64 {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (_, month) = Self::day_and_month_keys(inner.now_utc());
        inner.spent_month_usd(&month)
    }

    /// Unified fleet USD spent today (UTC): local spend + merged peer G-Counter slots.
    #[allow(dead_code)]
    pub async fn fleet_spent_today_usd(&self) -> f64 {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (today, month) = Self::day_and_month_keys(inner.now_utc());
        inner.rollover_peer_periods(&today, &month);
        inner.fleet_spent_today_usd(&today)
    }

    /// Unified fleet USD spent in the current UTC month (`YYYY-MM`).
    #[allow(dead_code)]
    pub async fn fleet_spent_month_usd(&self) -> f64 {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (today, month) = Self::day_and_month_keys(inner.now_utc());
        inner.rollover_peer_periods(&today, &month);
        inner.fleet_spent_month_usd(&month)
    }

    /// Human-readable summary of today's usage (for status/observability).
    pub async fn today_summary(&self) -> String {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (today, _) = Self::day_and_month_keys(inner.now_utc());
        match inner.record.days.get(&today) {
            Some(d) => format!(
                "${:.4} ({} calls, {} prompt + {} completion tokens)",
                d.cost_usd, d.calls, d.prompt_tokens, d.completion_tokens
            ),
            None => "$0.0000 (0 calls)".to_string(),
        }
    }
}

fn write_atomic_0600(path: &Path, contents: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp.{}", Uuid::new_v4()));
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(&tmp)?;
    file.write_all(contents.as_bytes())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    file.sync_all()?;
    drop(file);
    std::fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_limits() -> SpendLimits {
        SpendLimits {
            soft_target_daily_usd: 10.0,
            conserve_threshold_pct: 75,
            single_call_confirm_usd: 5.0,
            hard_ceiling_daily_usd: 20.0,
            client_hard_ceiling_daily_usd: None,
            runaway_velocity_usd_5m: 10.0,
            runaway_max_repeat_failures: 4,
            unattended: false,
            client_scope: "sess-1".to_string(),
        }
    }

    #[tokio::test]
    async fn test_record_and_total() {
        let t = SpendTracker::in_memory();
        t.record("anthropic/claude-3.5-sonnet", 1_000_000, 100_000)
            .await
            .unwrap();
        let spent = t.spent_today_usd().await;
        assert!((spent - 4.5).abs() < 0.001, "spent was {}", spent);
    }

    #[tokio::test]
    async fn test_unknown_model_uses_fallback() {
        let t = SpendTracker::in_memory();
        t.record("some/new-model", 1_000_000, 1_000_000)
            .await
            .unwrap();
        let spent = t.spent_today_usd().await;
        assert!((spent - 5.0).abs() < 0.001, "spent was {}", spent);
    }

    #[tokio::test]
    async fn test_summary() {
        let t = SpendTracker::in_memory();
        assert_eq!(t.today_summary().await, "$0.0000 (0 calls)");
        t.record("gpt-4o-mini", 1_000_000, 1_000_000).await.unwrap();
        let s = t.today_summary().await;
        assert!(s.contains("1 calls"), "summary: {}", s);
    }

    #[test]
    fn test_pricing_table() {
        let p = pricing_for("anthropic/claude-3.5-sonnet");
        assert_eq!(p.input_per_million, 3.0);
        let cheap = pricing_for("gpt-4o-mini");
        assert!(cheap.input_per_million < 1.0);
    }

    #[test]
    fn test_pricing_new_model_families() {
        let gemini = pricing_for("gemini-2.5-flash");
        assert_eq!(gemini.input_per_million, 0.15);
        let gemini_pro = pricing_for("gemini-2.5-pro");
        assert_eq!(gemini_pro.input_per_million, 1.25);

        let grok = pricing_for("grok-3");
        assert_eq!(grok.input_per_million, 3.0);

        let deepseek_r1 = pricing_for("deepseek-r1");
        assert_eq!(deepseek_r1.input_per_million, 0.55);

        let minimax = pricing_for("MiniMax-M2.5");
        assert_eq!(minimax.input_per_million, 0.30);

        let kimi = pricing_for("kimi-k2.5");
        assert_eq!(kimi.input_per_million, 0.60);

        let nova = pricing_for("amazon.nova-pro-v1:0");
        assert_eq!(nova.input_per_million, 0.80);

        let venice = pricing_for("venice-uncensored");
        assert_eq!(venice.input_per_million, 0.20);

        let llama33 = pricing_for("llama-3.3-70b");
        assert_eq!(llama33.input_per_million, 0.35);
    }

    #[tokio::test]
    async fn test_concurrent_20_tasks_never_breach_hard_ceiling() {
        let tracker = SpendTracker::in_memory();
        let mut limits = test_limits();
        limits.soft_target_daily_usd = 0.0;
        limits.hard_ceiling_daily_usd = 1.00;
        limits.runaway_velocity_usd_5m = 0.0;
        limits.single_call_confirm_usd = 0.0;

        // Each call: gpt-4o-mini with 0 prompt, 250_000 max completion => $0.15 worst case.
        // At most 6 reservations can fit under $1.00 ($0.90 <= $1.00 < $1.05).
        let mut handles = Vec::new();
        for _ in 0..20 {
            let t = tracker.clone();
            let l = limits.clone();
            handles.push(tokio::spawn(async move {
                t.reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 250_000, &l)
            }));
        }

        let mut reserved = Vec::new();
        let mut blocked = 0usize;
        for h in handles {
            match h.await.unwrap() {
                Ok(res) => reserved.push(res),
                Err(SpendBlockReason::HardCeilingExceeded { .. }) => blocked += 1,
                Err(other) => panic!("unexpected block reason: {:?}", other),
            }
        }

        assert_eq!(reserved.len(), 6);
        assert_eq!(blocked, 14);
        let report = tracker.report(&limits);
        assert!(report.spent_today_usd + report.in_flight_usd <= 1.00 + 1e-9);
    }

    #[tokio::test]
    async fn test_concurrent_20_tasks_never_breach_5m_velocity_limit() {
        let tracker = SpendTracker::in_memory();
        let mut limits = test_limits();
        limits.soft_target_daily_usd = 0.0;
        limits.hard_ceiling_daily_usd = 0.0;
        limits.runaway_velocity_usd_5m = 1.00;
        limits.single_call_confirm_usd = 0.0;

        // $0.15 worst case per call => max 6 fit under $1.00 5-min velocity limit.
        let mut handles = Vec::new();
        for _ in 0..20 {
            let t = tracker.clone();
            let l = limits.clone();
            handles.push(tokio::spawn(async move {
                t.reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 250_000, &l)
            }));
        }

        let mut reserved = Vec::new();
        let mut blocked = 0usize;
        for h in handles {
            match h.await.unwrap() {
                Ok(res) => reserved.push(res),
                Err(SpendBlockReason::RunawayVelocity { .. }) => blocked += 1,
                Err(other) => panic!("unexpected block reason: {:?}", other),
            }
        }

        assert_eq!(reserved.len(), 6);
        assert_eq!(blocked, 14);
        let report = tracker.report(&limits);
        assert!(report.velocity_5m_usd <= 1.00 + 1e-9);
    }

    #[tokio::test]
    async fn test_reconcile_zero_tokens_and_drop_retain_worst_case() {
        let tracker = SpendTracker::in_memory();
        let limits = test_limits();

        let res1 = tracker
            .reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 250_000, &limits)
            .unwrap();
        let wc1 = res1.worst_case_usd();
        assert!((wc1 - 0.15).abs() < 1e-6);

        let settled = res1.reconcile(0, 0).unwrap();
        assert!((settled - wc1).abs() < 1e-6);
        assert!((tracker.spent_today_usd().await - wc1).abs() < 1e-6);

        // Now drop without reconciling -> must also retain worst_case_usd
        let res2 = tracker
            .reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 250_000, &limits)
            .unwrap();
        drop(res2);

        let report = tracker.report(&limits);
        assert_eq!(report.in_flight_usd, 0.0);
        assert!((report.spent_today_usd - 0.30).abs() < 1e-6);
    }

    #[tokio::test]
    async fn test_restart_persistence_and_0600_perms() {
        let dir = std::env::temp_dir().join(format!("mycel-spend-test-{}", Uuid::new_v4()));
        let path = dir.join("spend.json");
        let limits = test_limits();

        {
            let tracker = SpendTracker::load(path.clone()).await;
            let res = tracker
                .reserve_spend(
                    "anthropic/claude-3.5-sonnet",
                    ModelTier::Frontier,
                    1_000_000,
                    100_000,
                    &limits,
                )
                .unwrap();
            res.reconcile(1_000_000, 100_000).unwrap();
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "expected 0600 perms, got {:o}", mode);
        }

        let reloaded = SpendTracker::load(path.clone()).await;
        let spent = reloaded.spent_today_usd().await;
        assert!((spent - 4.5).abs() < 1e-6, "reloaded spent was {}", spent);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_grant_bump_and_runaway_loop_breaker() {
        let tracker = SpendTracker::in_memory();
        let mut limits = test_limits();
        limits.soft_target_daily_usd = 0.20;
        limits.runaway_max_repeat_failures = 3;

        // Exceed soft target ($0.15 * 2 = $0.30 > $0.20)
        let r1 = tracker
            .reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 250_000, &limits)
            .unwrap();
        r1.reconcile(0, 250_000).unwrap();

        let err = tracker
            .reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 250_000, &limits)
            .err()
            .unwrap();
        assert!(matches!(err, SpendBlockReason::SoftTargetExceeded { .. }));

        // Trigger runaway loop breaker
        tracker.record_upstream_failure();
        tracker.record_upstream_failure();
        tracker.record_upstream_failure();
        assert_eq!(
            tracker.pacing_state(&limits),
            BudgetPacingState::RunawayPaused
        );
        let loop_err = tracker
            .reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 250_000, &limits)
            .err()
            .unwrap();
        assert!(matches!(loop_err, SpendBlockReason::RunawayLoop { .. }));

        // Grant bump clears runaway failure streak and raises effective target
        tracker.grant_bump("sess-1", 1.00, Duration::from_secs(60));
        assert_eq!(tracker.pacing_state(&limits), BudgetPacingState::Normal);
        let r2 = tracker
            .reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 250_000, &limits)
            .unwrap();
        r2.reconcile(0, 250_000).unwrap();
    }

    #[tokio::test]
    async fn test_cache_token_accounting_reduces_cost_and_tracks_stats() {
        let tracker = SpendTracker::in_memory();
        let limits = test_limits();

        // claude-sonnet-4: input=$3/M, output=$15/M, cache_read=$0.30/M (0.1x), cache_write=$3.75/M (1.25x)
        let res = tracker
            .reserve_spend(
                "claude-sonnet-4-20250514",
                ModelTier::Frontier,
                1_000_000,
                100_000,
                &limits,
            )
            .unwrap();

        let settled = res
            .reconcile_usage(TokenUsage {
                input_tokens: 100_000,
                cache_read_tokens: 800_000,
                cache_creation_tokens: 100_000,
                output_tokens: 10_000,
            })
            .unwrap();

        // 0.1 * $3.00 + 0.8 * $0.30 + 0.1 * $3.75 + 0.01 * $15.00
        // = $0.30 + $0.24 + $0.375 + $0.15 = $1.065
        assert!(
            (settled - 1.065).abs() < 1e-6,
            "expected $1.065 with cache pricing, got {}",
            settled
        );

        let report = tracker.report(&limits);
        assert!((report.spent_today_usd - 1.065).abs() < 1e-6);
        let frontier_stats = report.tiers.get("frontier").expect("frontier tier stats");
        assert_eq!(frontier_stats.prompt_tokens, 1_000_000);
        assert_eq!(frontier_stats.completion_tokens, 10_000);
        assert_eq!(frontier_stats.cache_read_tokens, 800_000);
        assert_eq!(frontier_stats.cache_creation_tokens, 100_000);

        // OpenAI cached_tokens: gpt-4o input=$2.50/M, cache_read=$1.25/M (0.5x), output=$10/M
        let res2 = tracker
            .reserve_spend("gpt-4o", ModelTier::Cheap, 1_000_000, 10_000, &limits)
            .unwrap();
        let settled2 = res2
            .reconcile_usage(TokenUsage {
                input_tokens: 200_000, // 1_000_000 total - 800_000 cached
                cache_read_tokens: 800_000,
                cache_creation_tokens: 0,
                output_tokens: 10_000,
            })
            .unwrap();
        // 0.2 * $2.50 + 0.8 * $1.25 + 0.01 * $10.00 = $0.50 + $1.00 + $0.10 = $1.60
        assert!(
            (settled2 - 1.60).abs() < 1e-6,
            "expected $1.60 for OpenAI cached tokens, got {}",
            settled2
        );
    }

    #[tokio::test]
    async fn test_monthly_ceiling_enforcement_and_utc_rollover() {
        use chrono::TimeZone;

        let tracker = SpendTracker::in_memory().with_monthly_budget_usd(0.40);
        assert_eq!(tracker.monthly_budget_usd(), 0.40);

        let mut limits = test_limits();
        limits.soft_target_daily_usd = 0.0;
        limits.hard_ceiling_daily_usd = 0.0;
        limits.runaway_velocity_usd_5m = 0.0;
        limits.single_call_confirm_usd = 0.0;

        // April 30, 2026 23:59:00 UTC
        let apr30 = Utc.with_ymd_and_hms(2026, 4, 30, 23, 59, 0).unwrap();
        tracker.set_test_utc(Some(apr30));

        // Each call: gpt-4o-mini with 0 prompt, 250_000 max completion => $0.15
        let r1 = tracker
            .reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 250_000, &limits)
            .unwrap();
        r1.reconcile(0, 250_000).unwrap();

        let r2 = tracker
            .reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 250_000, &limits)
            .unwrap();
        r2.reconcile(0, 250_000).unwrap();

        // Now $0.30 spent in 2026-04; third call ($0.15) would project $0.45 > $0.40 monthly ceiling.
        let err = tracker
            .reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 250_000, &limits)
            .err()
            .expect("monthly ceiling should block 3rd call");
        assert!(matches!(
            err,
            SpendBlockReason::HardCeilingExceeded {
                hard_ceiling_usd,
                ..
            } if (hard_ceiling_usd - 0.40).abs() < 1e-9
        ));

        // If another $0.10 settles so month spend hits $0.40 exactly, pacing becomes HardCeiling (fail-closed to local-only).
        tracker
            .record_for_client("sess-1", "gpt-4o-mini", 0, 166_667)
            .await
            .unwrap();
        assert_eq!(
            tracker.pacing_state(&limits),
            BudgetPacingState::HardCeiling
        );

        let apr_report = tracker.report(&limits);
        assert_eq!(apr_report.month, "2026-04");
        assert!(apr_report.spent_month_usd >= 0.40 - 1e-4);
        assert_eq!(apr_report.monthly_budget_usd, 0.40);

        // Roll over to May 1, 2026 00:00:05 UTC -> monthly bucket resets!
        let may01 = Utc.with_ymd_and_hms(2026, 5, 1, 0, 0, 5).unwrap();
        tracker.set_test_utc(Some(may01));

        assert_eq!(tracker.pacing_state(&limits), BudgetPacingState::Normal);
        assert_eq!(tracker.spent_month_usd().await, 0.0);

        let may_report = tracker.report(&limits);
        assert_eq!(may_report.month, "2026-05");
        assert_eq!(may_report.spent_month_usd, 0.0);
        assert!(may_report.by_client.is_empty());

        let r_may = tracker
            .reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 250_000, &limits)
            .unwrap();
        r_may.reconcile(0, 250_000).unwrap();
        assert!((tracker.spent_month_usd().await - 0.15).abs() < 1e-6);

        // Unlimited monthly ceiling (default 0.0) never triggers HardCeiling on monthly spend.
        tracker.set_monthly_budget_usd(0.0);
        assert_eq!(tracker.monthly_budget_usd(), 0.0);
        assert_eq!(tracker.pacing_state(&limits), BudgetPacingState::Normal);
    }

    #[tokio::test]
    async fn test_per_client_attribution_and_client_ceilings() {
        let tracker = SpendTracker::in_memory();
        let mut limits_a = test_limits();
        limits_a.client_scope = "opencode".to_string();
        limits_a.soft_target_daily_usd = 0.0;
        limits_a.hard_ceiling_daily_usd = 0.0;
        limits_a.runaway_velocity_usd_5m = 0.0;

        let mut limits_blank = limits_a.clone();
        limits_blank.client_scope = "   ".to_string();

        // Client "opencode" makes 1 cached cloud call
        let res_a = tracker
            .reserve_spend("gpt-4o", ModelTier::Cheap, 1_000_000, 10_000, &limits_a)
            .unwrap();
        res_a
            .reconcile_usage(TokenUsage {
                input_tokens: 200_000,
                cache_read_tokens: 800_000,
                cache_creation_tokens: 0,
                output_tokens: 10_000,
            })
            .unwrap();

        // Unspecified/whitespace client_scope attributes to "default"
        let res_def = tracker
            .reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 250_000, &limits_blank)
            .unwrap();
        res_def.reconcile(100_000, 250_000).unwrap();

        // Local call for "opencode" adds tokens & request count with $0 cost
        tracker
            .record_local_call_for_client("opencode", 500, 100)
            .await
            .unwrap();

        let report = tracker.report(&limits_a);
        assert_eq!(report.by_client.len(), 2);

        let oc = report.by_client.get("opencode").expect("opencode client");
        assert_eq!(oc.requests, 2);
        assert_eq!(oc.input_tokens, 200_500);
        assert_eq!(oc.cached_tokens, 800_000);
        assert_eq!(oc.output_tokens, 10_100);
        assert!((oc.cost_usd - 1.60).abs() < 1e-6);

        let def = report.by_client.get("default").expect("default client");
        assert_eq!(def.requests, 1);
        assert_eq!(def.input_tokens, 100_000);
        assert_eq!(def.cached_tokens, 0);
        assert_eq!(def.output_tokens, 250_000);
        assert!((def.cost_usd - 0.165).abs() < 1e-6);

        // Per-client ceiling ($1.65) blocks "opencode" ($1.60 + $0.15 > $1.65) while leaving "default" unblocked.
        tracker.set_client_ceiling("opencode", 1.65, 0.0);
        let blocked = tracker.reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 250_000, &limits_a);
        assert!(matches!(
            blocked,
            Err(SpendBlockReason::HardCeilingExceeded { .. })
        ));
        // Once client spend reaches/exceeds the client ceiling ($1.60 >= $1.60), pacing fails closed to HardCeiling.
        tracker.set_client_ceiling("opencode", 1.60, 0.0);
        assert_eq!(
            tracker.pacing_state(&limits_a),
            BudgetPacingState::HardCeiling
        );

        assert_eq!(
            tracker.pacing_state(&limits_blank),
            BudgetPacingState::Normal
        );
        let ok_default = tracker
            .reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 250_000, &limits_blank)
            .unwrap();
        ok_default.reconcile(0, 10_000).unwrap();
    }

    #[tokio::test]
    async fn test_backwards_compatible_legacy_ledger_deserialization() {
        use chrono::TimeZone;

        let dir = std::env::temp_dir().join(format!("mycel-spend-legacy-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("spend.json");

        // Legacy spend.json without `months` or `by_client`
        let legacy_json = r#"{
  "days": {
    "2026-04-02": {
      "cost_usd": 1.25,
      "prompt_tokens": 1000,
      "completion_tokens": 500,
      "calls": 3,
      "tiers": {
        "cheap": {
          "calls": 3,
          "cost_usd": 1.25,
          "prompt_tokens": 1000,
          "completion_tokens": 500
        }
      },
      "estimated_frontier_baseline_usd": 3.50
    }
  }
}"#;
        std::fs::write(&path, legacy_json).unwrap();

        let tracker = SpendTracker::load(path.clone())
            .await
            .with_monthly_budget_usd(2.0);
        let apr14 = Utc.with_ymd_and_hms(2026, 4, 14, 12, 0, 0).unwrap();
        tracker.set_test_utc(Some(apr14));

        // Legacy day in April 2026 is backfilled into 2026-04 monthly bucket
        assert!((tracker.spent_month_usd().await - 1.25).abs() < 1e-6);
        assert_eq!(tracker.spent_today_usd().await, 0.0);

        let limits = SpendLimits {
            soft_target_daily_usd: 0.0,
            hard_ceiling_daily_usd: 0.0,
            runaway_velocity_usd_5m: 0.0,
            single_call_confirm_usd: 0.0,
            client_scope: "legacy-client".to_string(),
            ..Default::default()
        };

        // Calling $0.90 would project $1.25 + $0.90 = $2.15 > $2.00 monthly ceiling -> blocked!
        let err = tracker
            .reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 1_500_000, &limits)
            .err()
            .unwrap();
        assert!(matches!(err, SpendBlockReason::HardCeilingExceeded { .. }));

        // Smaller call ($0.15) fits under $2.00 and persists new fields
        let res = tracker
            .reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 250_000, &limits)
            .unwrap();
        res.reconcile(0, 250_000).unwrap();

        let reloaded = SpendTracker::load(path.clone()).await;
        reloaded.set_test_utc(Some(apr14));
        assert!((reloaded.spent_month_usd().await - 1.40).abs() < 1e-6);
        let report = reloaded.report(&limits);
        assert_eq!(report.by_client["legacy-client"].requests, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_fleet_spend_g_counter_idempotent_merge_and_replay_immunity() {
        use chrono::TimeZone;

        let fixed_now = Utc.with_ymd_and_hms(2026, 4, 14, 15, 0, 0).unwrap();
        let dev_a = SpendTracker::in_memory().with_local_device_id("dev-a");
        let dev_b = SpendTracker::in_memory().with_local_device_id("dev-b");
        dev_a.set_test_utc(Some(fixed_now));
        dev_b.set_test_utc(Some(fixed_now));

        // Peer A records first call ($0.15)
        dev_a
            .record_for_client("sess-a", "gpt-4o-mini", 0, 250_000)
            .await
            .unwrap();
        let digest_a1 = dev_a.export_fleet_digest("dev-a");
        assert_eq!(digest_a1.device_id, "dev-a");
        assert_eq!(digest_a1.day_slot.micro_usd, 150_000);
        assert_eq!(digest_a1.day_slot.calls, 1);

        // First merge succeeds; exact replay is a no-op (zero double counting).
        assert!(dev_b.merge_peer_digest(&digest_a1));
        assert!(!dev_b.merge_peer_digest(&digest_a1));
        assert!(!dev_b.merge_peer_digest(&digest_a1));
        assert!((dev_b.fleet_spent_today_usd().await - 0.15).abs() < 1e-6);
        assert!((dev_b.fleet_spent_month_usd().await - 0.15).abs() < 1e-6);

        // Peer A records second call ($0.30 -> cumulative $0.45)
        dev_a
            .record_for_client("sess-a", "gpt-4o-mini", 0, 500_000)
            .await
            .unwrap();
        let digest_a2 = dev_a.export_fleet_digest("dev-a");
        assert_eq!(digest_a2.day_slot.micro_usd, 450_000);
        assert_eq!(digest_a2.day_slot.calls, 2);

        // Merge newer digest; stale out-of-order digest_a1 is ignored.
        assert!(dev_b.merge_peer_digest(&digest_a2));
        assert!(!dev_b.merge_peer_digest(&digest_a1));
        assert!((dev_b.fleet_spent_today_usd().await - 0.45).abs() < 1e-6);

        // Local device's own digest is ignored on merge.
        dev_b
            .record_for_client("sess-b", "gpt-4o-mini", 0, 250_000)
            .await
            .unwrap();
        let digest_b = dev_b.export_fleet_digest("dev-b");
        assert!(!dev_b.merge_peer_digest(&digest_b));

        // Fleet totals = local ($0.15) + peer A ($0.45) = $0.60, while host-local
        // spent_today_usd remains $0.15 and velocity/in_flight/failures remain host-local.
        let mut limits = test_limits();
        limits.runaway_velocity_usd_5m = 0.35; // Peer A spent $0.45, but B only spent $0.15 locally!
        limits.hard_ceiling_daily_usd = 0.70;
        limits.soft_target_daily_usd = 0.0;
        limits.single_call_confirm_usd = 0.0;

        let report = dev_b.report(&limits);
        assert!((report.spent_today_usd - 0.15).abs() < 1e-6);
        assert!((report.fleet_spent_today_usd - 0.60).abs() < 1e-6);
        assert!((report.fleet_spent_month_usd - 0.60).abs() < 1e-6);
        assert!((report.velocity_5m_usd - 0.15).abs() < 1e-6);
        assert_eq!(report.consecutive_failures, 0);
        assert_eq!(report.by_device.len(), 2);
        assert_eq!(report.by_device["dev-a"].micro_usd, 450_000);
        assert_eq!(report.by_device["dev-b"].micro_usd, 150_000);

        // Host-local 5m velocity ($0.15 + $0.06 = $0.21 <= $0.25) and fleet hard ceiling
        // ($0.60 + $0.06 = $0.66 <= $0.70) allow a $0.06 call, even though peer A spent $0.45.
        let ok = dev_b
            .reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 100_000, &limits)
            .unwrap();
        ok.cancel();

        // A $0.15 call breaches the unified fleet hard ceiling ($0.60 + $0.15 = $0.75 > $0.70).
        let blocked = dev_b
            .reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 250_000, &limits)
            .err()
            .unwrap();
        assert!(matches!(
            blocked,
            SpendBlockReason::HardCeilingExceeded { .. }
        ));
    }

    #[tokio::test]
    async fn test_fleet_spend_day_and_month_rollover() {
        use chrono::TimeZone;

        let apr30 = Utc.with_ymd_and_hms(2026, 4, 30, 23, 50, 0).unwrap();
        let may01 = Utc.with_ymd_and_hms(2026, 5, 1, 0, 5, 0).unwrap();
        let apr29 = Utc.with_ymd_and_hms(2026, 4, 29, 12, 0, 0).unwrap();

        let dev_a = SpendTracker::in_memory().with_local_device_id("dev-a");
        let dev_b = SpendTracker::in_memory().with_local_device_id("dev-b");

        dev_a.set_test_utc(Some(apr29));
        dev_a
            .record_for_client("c1", "gpt-4o-mini", 0, 250_000)
            .await
            .unwrap();
        let digest_apr29 = dev_a.export_fleet_digest("dev-a");

        // On Apr 30: digest from Apr 29 (older day, same month 2026-04) ignores day_slot
        // while merging month_slot.
        dev_b.set_test_utc(Some(apr30));
        assert!(dev_b.merge_peer_digest(&digest_apr29));
        assert_eq!(dev_b.fleet_spent_today_usd().await, 0.0);
        assert!((dev_b.fleet_spent_month_usd().await - 0.15).abs() < 1e-6);

        // On May 1: month rolls over; prior-month digest is ignored completely.
        dev_b.set_test_utc(Some(may01));
        assert_eq!(dev_b.fleet_spent_today_usd().await, 0.0);
        assert_eq!(dev_b.fleet_spent_month_usd().await, 0.0);
        assert!(!dev_b.merge_peer_digest(&digest_apr29));
        assert_eq!(dev_b.fleet_spent_month_usd().await, 0.0);
    }

    #[tokio::test]
    async fn test_fleet_spend_backwards_compat_load_and_persistence() {
        use chrono::TimeZone;

        let dir = std::env::temp_dir().join(format!("mycel-fleet-spend-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("spend.json");

        // Legacy JSON without peer_* or local_seq fields.
        let legacy_json = r#"{
  "days": {
    "2026-04-14": {
      "cost_usd": 0.25,
      "prompt_tokens": 0,
      "completion_tokens": 1000,
      "calls": 1
    }
  }
}"#;
        std::fs::write(&path, legacy_json).unwrap();

        let apr14 = Utc.with_ymd_and_hms(2026, 4, 14, 12, 0, 0).unwrap();
        let tracker = SpendTracker::load(path.clone())
            .await
            .with_local_device_id("dev-local");
        tracker.set_test_utc(Some(apr14));

        let peer_digest = FleetSpendDigest {
            device_id: "dev-peer".to_string(),
            day: "2026-04-14".to_string(),
            day_slot: DeviceSpendSlot {
                micro_usd: 500_000,
                calls: 2,
                tokens: 20_000,
                seq: 2,
            },
            month: "2026-04".to_string(),
            month_slot: DeviceSpendSlot {
                micro_usd: 750_000,
                calls: 3,
                tokens: 30_000,
                seq: 3,
            },
        };
        assert!(tracker.merge_peer_digest(&peer_digest));

        // Reload from disk and verify peer G-Counter slots persisted.
        let reloaded = SpendTracker::load(path.clone())
            .await
            .with_local_device_id("dev-local");
        reloaded.set_test_utc(Some(apr14));
        assert!((reloaded.fleet_spent_today_usd().await - 0.75).abs() < 1e-6);
        assert!((reloaded.fleet_spent_month_usd().await - 1.00).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_sprint1_bump_unblocks_all_reasons_and_crash_durability() {
        let dir = std::env::temp_dir().join(format!("fylgia-s1-spend-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cloud_spend.json");

        let tracker = SpendTracker::load(path.clone()).await;
        tracker.set_monthly_budget_usd(1.0);
        tracker.set_client_ceiling("client-a", 0.50, 0.0);
        tracker.set_client_ceiling("client-b", 5.00, 0.0);

        // 1. Client B spends $0.60 -> Client A (having spent $0.00) must NOT be blocked by its own $0.50 ceiling.
        let limits_b = SpendLimits {
            soft_target_daily_usd: 10.0,
            single_call_confirm_usd: 10.0,
            hard_ceiling_daily_usd: 10.0,
            runaway_velocity_usd_5m: 10.0,
            client_scope: "client-b".to_string(),
            ..Default::default()
        };
        let res_b = tracker
            .reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 1_000_000, &limits_b)
            .unwrap();
        let cost_b = res_b.reconcile(0, 1_000_000).unwrap();
        assert!((cost_b - 0.60).abs() < 1e-6);

        let limits_a = SpendLimits {
            soft_target_daily_usd: 10.0,
            single_call_confirm_usd: 10.0,
            hard_ceiling_daily_usd: 10.0,
            runaway_velocity_usd_5m: 10.0,
            client_scope: "client-a".to_string(),
            ..Default::default()
        };
        // Client A's $0.30 call fits under its $0.50 daily ceiling AND under the $1.00 monthly ceiling ($0.60+$0.30=$0.90).
        let res_a = tracker
            .reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 500_000, &limits_a)
            .expect("client-a must not be locked out by client-b spend");
        res_a.cancel();

        // 2. Scoped failure isolation + crash durability across reload.
        tracker.record_upstream_failure_for("client-a");
        tracker.record_upstream_failure_for("client-a");
        tracker.record_upstream_failure_for("client-a");
        let strict_loop = SpendLimits {
            runaway_max_repeat_failures: 3,
            soft_target_daily_usd: 10.0,
            single_call_confirm_usd: 10.0,
            hard_ceiling_daily_usd: 10.0,
            runaway_velocity_usd_5m: 0.70,
            client_scope: "client-a".to_string(),
            ..Default::default()
        };

        // Reload from disk to simulate daemon restart.
        let reloaded = SpendTracker::load(path.clone()).await;
        reloaded.set_monthly_budget_usd(1.0);
        reloaded.set_client_ceiling("client-a", 0.50, 0.0);

        // Failure streak survived restart for client-a, but NOT for client-b!
        assert!(matches!(
            reloaded.reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 100_000, &strict_loop),
            Err(SpendBlockReason::RunawayLoop {
                consecutive_failures: 3,
                ..
            })
        ));
        let b_loop = SpendLimits {
            client_scope: "client-b".to_string(),
            runaway_velocity_usd_5m: 0.70,
            ..strict_loop.clone()
        };
        // Velocity ($0.60 from before restart) also survived restart -> $0.60 + $0.30 > $0.70 -> RunawayVelocity!
        assert!(matches!(
            reloaded.reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 500_000, &b_loop),
            Err(SpendBlockReason::RunawayVelocity { .. })
        ));

        // 3. `grant_bump` unblocks RunawayLoop, RunawayVelocity, SingleCallThreshold, AND HardCeilingExceeded,
        // and survives restart too!
        reloaded.grant_bump("client-a", 5.0, Duration::from_secs(600));
        let reloaded2 = SpendTracker::load(path.clone()).await;
        reloaded2.set_monthly_budget_usd(1.0);
        reloaded2.set_client_ceiling("client-a", 0.50, 0.0);
        let strict_all = SpendLimits {
            soft_target_daily_usd: 0.10,
            single_call_confirm_usd: 0.10,
            hard_ceiling_daily_usd: 0.10,
            runaway_velocity_usd_5m: 0.10,
            runaway_max_repeat_failures: 3,
            client_scope: "client-a".to_string(),
            ..Default::default()
        };
        let bumped_res = reloaded2
            .reserve_spend("gpt-4o-mini", ModelTier::Cheap, 0, 1_000_000, &strict_all)
            .expect("grant_bump must unblock loop, velocity, hard ceiling, single-call, and monthly cap");
        bumped_res.cancel();

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_sprint1_v2_pricing_fixes_overrides_and_model_repo_attribution() {
        assert!(
            (pricing_for("xai/grok-4").input_per_million - 3.0).abs() < 1e-6,
            "grok-4 must not match grok-3-mini cheap tier"
        );
        assert!((pricing_for("xai/grok-4").output_per_million - 15.0).abs() < 1e-6);
        assert!((pricing_for("xai/grok-3-mini").input_per_million - 0.30).abs() < 1e-6);
        assert!((pricing_for("openai/o3").input_per_million - 2.00).abs() < 1e-6);
        assert!((pricing_for("openai/o1").input_per_million - 15.0).abs() < 1e-6);

        let mut ov = HashMap::new();
        ov.insert(
            "custom/my-model".to_string(),
            ModelPricingOverride {
                input_per_million: 4.5,
                output_per_million: 12.0,
                cache_read_per_million: Some(0.45),
                cache_write_per_million: Some(5.0),
            }
            .to_model_pricing(),
        );
        let p = pricing_for_with_overrides("custom/my-model-2026", &ov);
        assert!((p.input_per_million - 4.5).abs() < 1e-6);
        assert!((p.output_per_million - 12.0).abs() < 1e-6);

        let tracker = SpendTracker::in_memory();
        let limits = SpendLimits {
            soft_target_daily_usd: 10.0,
            hard_ceiling_daily_usd: 20.0,
            runaway_velocity_usd_5m: 10.0,
            client_scope: "claude".to_string(),
            ..SpendLimits::default()
        };
        let res = tracker
            .reserve_spend(
                "anthropic/claude-sonnet-4",
                ModelTier::Frontier,
                1000,
                500,
                &limits,
            )
            .expect("reservation succeeds")
            .with_repo(Some("repfigit/fylgia".to_string()));
        res.reconcile_usage(TokenUsage {
            input_tokens: 1000,
            output_tokens: 500,
            cache_read_tokens: 200,
            cache_creation_tokens: 0,
        })
        .expect("reconcile succeeds");
        let rep = tracker.report(&limits);
        assert!(rep.by_model.contains_key("anthropic/claude-sonnet-4"));
        assert!(rep.by_repo.contains_key("repfigit/fylgia"));

        tracker.grant_tier_override("claude", ModelTier::Cheap, Duration::from_secs(60));
        assert_eq!(
            tracker.active_tier_override("claude"),
            Some(ModelTier::Cheap)
        );
        tracker.grant_tier_override("claude", ModelTier::Local, Duration::from_secs(60));
        assert_eq!(
            tracker.active_tier_override("claude"),
            Some(ModelTier::Local)
        );
    }

    #[test]
    fn test_sprint4_spend_daily_retention_rollup_preserves_months() {
        let tracker = SpendTracker::in_memory();
        let today = Utc::now().format("%Y-%m-%d").to_string();
        let old_day = (Utc::now().date_naive() - chrono::Duration::days(120))
            .format("%Y-%m-%d")
            .to_string();
        let old_month = old_day[..7].to_string();
        let recent_day = (Utc::now().date_naive() - chrono::Duration::days(10))
            .format("%Y-%m-%d")
            .to_string();
        {
            let mut inner = tracker.inner.lock().unwrap();
            inner.record.days.insert(
                old_day.clone(),
                DaySpend {
                    cost_usd: 42.0,
                    calls: 5,
                    ..DaySpend::default()
                },
            );
            inner.record.days.insert(
                recent_day.clone(),
                DaySpend {
                    cost_usd: 3.5,
                    calls: 1,
                    ..DaySpend::default()
                },
            );
            inner.record.months.insert(
                old_month.clone(),
                MonthSpend {
                    cost_usd: 42.0,
                    calls: 5,
                    ..MonthSpend::default()
                },
            );
            let pruned = inner.prune_old_days(&today, 90);
            assert_eq!(pruned, 1);
            assert!(!inner.record.days.contains_key(&old_day));
            assert!(inner.record.days.contains_key(&recent_day));
            assert_eq!(inner.record.months.get(&old_month).unwrap().cost_usd, 42.0);
        }
    }
}
