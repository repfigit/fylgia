//! Cloud spend tracking and atomic pre-flight reservation ledger.
//!
//! Records token usage per UTC day, estimates cost from a per-model pricing
//! table, enforces soft/hard daily budgets and 5-minute runaway velocity/loop
//! breakers via atomic pre-flight reservations, and persists to disk with
//! `0600` permissions so budgets survive restarts.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tracing::{debug, warn};
use uuid::Uuid;

const VELOCITY_WINDOW: Duration = Duration::from_secs(300);
const FRONTIER_BASELINE_MODEL: &str = "anthropic/claude-3.5-sonnet";

/// Routing / spend tier for an inference call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelTier {
    Local,
    Cheap,
    Frontier,
}

impl ModelTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            ModelTier::Local => "local",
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
}

/// Structured spend report for status/IPC/proxy endpoints.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpendReportData {
    pub date: String,
    pub spent_today_usd: f64,
    pub in_flight_usd: f64,
    pub velocity_5m_usd: f64,
    pub budget_state: BudgetPacingState,
    pub soft_target_daily_usd: f64,
    pub effective_target_daily_usd: f64,
    pub hard_ceiling_daily_usd: f64,
    pub active_grants_usd: f64,
    pub consecutive_failures: u32,
    pub tiers: HashMap<String, TierStats>,
    pub estimated_frontier_baseline_usd: f64,
    pub estimated_savings_usd: f64,
}

/// Per-model pricing in USD per 1M tokens.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ModelPricing {
    pub input_per_million: f64,
    pub output_per_million: f64,
}

impl ModelPricing {
    fn cost_usd(&self, prompt_tokens: u64, completion_tokens: u64) -> f64 {
        (prompt_tokens as f64 / 1_000_000.0) * self.input_per_million
            + (completion_tokens as f64 / 1_000_000.0) * self.output_per_million
    }
}

/// Look up pricing for a cloud model id (across OpenRouter, Venice, Anthropic,
/// OpenAI, Google, DeepSeek, xAI, MiniMax, Kimi, Bedrock, Llama, etc.). Falls
/// back to a conservative mid-tier estimate for unknown models so budgets still bind.
pub fn pricing_for(model: &str) -> ModelPricing {
    let m = model.to_ascii_lowercase();
    let (input, output) = match m.as_str() {
        // Anthropic Claude
        s if s.contains("claude-opus-4") || s.contains("claude-opus") => (15.0, 75.0),
        s if s.contains("claude-3.5-sonnet")
            || s.contains("claude-3-5-sonnet")
            || s.contains("claude-sonnet-4") =>
        {
            (3.0, 15.0)
        }
        s if s.contains("claude-3.5-haiku")
            || s.contains("claude-3-5-haiku")
            || s.contains("claude-haiku") =>
        {
            (0.8, 4.0)
        }
        // OpenAI
        s if s.contains("gpt-4o-mini") => (0.15, 0.60),
        s if s.contains("gpt-4o") => (2.50, 10.0),
        s if s.contains("gpt-4.1-nano") => (0.10, 0.40),
        s if s.contains("gpt-4.1-mini") => (0.40, 1.60),
        s if s.contains("gpt-4.1") => (2.00, 8.00),
        s if s.contains("gpt-4-turbo") => (10.0, 30.0),
        s if s.contains("o3-mini") || s.contains("o4-mini") => (1.10, 4.40),
        s if s.contains("gpt-5") => (1.25, 10.0),
        s if s.contains("gpt-oss-120b") => (0.15, 0.60),
        // Google Gemini
        s if s.contains("gemini-2.5-pro") || s.contains("gemini-1.5-pro") => (1.25, 10.0),
        s if s.contains("gemini-2.5-flash") || s.contains("gemini-2.0-flash") => (0.15, 0.60),
        s if s.contains("gemini") => (0.30, 1.20),
        // xAI Grok
        s if s.contains("grok-4") || s.contains("grok-3-mini") => (0.30, 0.50),
        s if s.contains("grok-3") || s.contains("grok") => (3.00, 15.0),
        // DeepSeek
        s if s.contains("deepseek-r1") || s.contains("deepseek-reasoner") => (0.55, 2.19),
        s if s.contains("deepseek") => (0.14, 0.28),
        // MiniMax & Kimi / Moonshot
        s if s.contains("minimax") => (0.30, 1.20),
        s if s.contains("kimi") || s.contains("moonshot") => (0.60, 2.50),
        // Amazon Bedrock Nova
        s if s.contains("nova-pro") => (0.80, 3.20),
        s if s.contains("nova-lite") => (0.06, 0.24),
        s if s.contains("nova-micro") => (0.035, 0.14),
        // Venice / Llama / Qwen / Mistral
        s if s.contains("venice-uncensored") => (0.20, 0.90),
        s if s.contains("llama-3.1-405b") || s.contains("llama-4") => (2.70, 2.70),
        s if s.contains("llama-3.3-70b") || s.contains("llama-3.1-70b") => (0.35, 0.40),
        s if s.contains("llama") => (0.20, 0.40),
        s if s.contains("qwen") => (0.30, 0.60),
        s if s.contains("mistral-large") => (2.0, 6.0),
        // Conservative default: assume a mid-tier paid model.
        _ => (1.0, 4.0),
    };
    ModelPricing {
        input_per_million: input,
        output_per_million: output,
    }
}

/// A single day's accumulated spend.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct DaySpend {
    /// Total estimated cost in USD.
    cost_usd: f64,
    /// Token totals (for observability / debugging).
    prompt_tokens: u64,
    completion_tokens: u64,
    /// Number of cloud calls.
    calls: u64,
    /// Per-tier breakdown.
    #[serde(default)]
    tiers: HashMap<String, TierStats>,
    /// What these calls would have cost at frontier baseline pricing.
    #[serde(default)]
    estimated_frontier_baseline_usd: f64,
}

/// On-disk record. Keyed by ISO date (YYYY-MM-DD, UTC).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct SpendRecord {
    days: HashMap<String, DaySpend>,
}

#[derive(Debug, Clone)]
struct InFlightReservation {
    worst_case_usd: f64,
    created_at: Instant,
}

#[derive(Debug, Clone)]
struct VelocitySample {
    at: Instant,
    cost_usd: f64,
}

#[derive(Debug, Clone)]
struct SpendGrant {
    scope: String,
    extra_usd: f64,
    expires_at: Instant,
}

#[derive(Debug, Default)]
struct SpendInner {
    record: SpendRecord,
    in_flight: HashMap<u64, InFlightReservation>,
    next_reservation_id: u64,
    recent_settled: VecDeque<VelocitySample>,
    grants: Vec<SpendGrant>,
    consecutive_failures: u32,
}

impl SpendInner {
    fn prune(&mut self, now: Instant) {
        while let Some(front) = self.recent_settled.front() {
            if now.saturating_duration_since(front.at) >= VELOCITY_WINDOW {
                self.recent_settled.pop_front();
            } else {
                break;
            }
        }
        self.grants.retain(|g| g.expires_at > now);
    }

    fn in_flight_total_usd(&self) -> f64 {
        self.in_flight.values().map(|r| r.worst_case_usd).sum()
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
    worst_case_usd: f64,
    tracker: SpendTracker,
    reconciled: bool,
}

impl SpendReservation {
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
    pub fn reconcile(mut self, prompt_tokens: u64, completion_tokens: u64) -> Result<f64> {
        self.reconciled = true;
        let actual_cost = if prompt_tokens == 0 && completion_tokens == 0 {
            self.worst_case_usd
        } else {
            pricing_for(&self.model).cost_usd(prompt_tokens, completion_tokens)
        };

        let json = self.tracker.settle_reservation(
            self.id,
            self.tier,
            actual_cost,
            prompt_tokens,
            completion_tokens,
            true,
        )?;

        if let (Some(path), Some(payload)) = (&self.tracker.path, json) {
            write_atomic_0600(path, &payload)?;
        }

        debug!(
            "Reconciled cloud call: {} ({}+{} tokens) = ${:.6}",
            self.model, prompt_tokens, completion_tokens, actual_cost
        );
        Ok(actual_cost)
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
            self.worst_case_usd,
            0,
            0,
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
        let record = match tokio::fs::read_to_string(&path).await {
            Ok(content) => serde_json::from_str(&content).unwrap_or_else(|e| {
                warn!("Corrupt spend record at {:?}, starting fresh: {}", path, e);
                SpendRecord::default()
            }),
            Err(_) => SpendRecord::default(),
        };
        Self {
            inner: Arc::new(Mutex::new(SpendInner {
                record,
                ..Default::default()
            })),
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

    fn today_key() -> String {
        chrono::Utc::now().format("%Y-%m-%d").to_string()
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
        let today = Self::today_key();

        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.prune(now);

        if limits.runaway_max_repeat_failures > 0
            && inner.consecutive_failures >= limits.runaway_max_repeat_failures
        {
            return Err(SpendBlockReason::RunawayLoop {
                consecutive_failures: inner.consecutive_failures,
                max_failures: limits.runaway_max_repeat_failures,
            });
        }

        let velocity_5m_usd = inner.velocity_5m_usd(now);
        if limits.runaway_velocity_usd_5m > 0.0
            && velocity_5m_usd + worst_case_usd > limits.runaway_velocity_usd_5m
        {
            return Err(SpendBlockReason::RunawayVelocity {
                velocity_5m_usd,
                limit_5m_usd: limits.runaway_velocity_usd_5m,
                worst_case_usd,
            });
        }

        let spent_today = inner.spent_today_usd(&today);
        let in_flight = inner.in_flight_total_usd();
        let projected_usd = spent_today + in_flight + worst_case_usd;

        if limits.hard_ceiling_daily_usd > 0.0 && projected_usd > limits.hard_ceiling_daily_usd {
            return Err(SpendBlockReason::HardCeilingExceeded {
                projected_usd,
                hard_ceiling_usd: limits.hard_ceiling_daily_usd,
            });
        }

        if limits.single_call_confirm_usd > 0.0 && worst_case_usd > limits.single_call_confirm_usd {
            return Err(SpendBlockReason::SingleCallThreshold {
                worst_case_usd,
                threshold_usd: limits.single_call_confirm_usd,
            });
        }

        if limits.soft_target_daily_usd > 0.0 {
            let grants = inner.active_grants_usd(&limits.client_scope, now);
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
            },
        );

        Ok(SpendReservation {
            id,
            model: model.to_string(),
            tier,
            worst_case_usd,
            tracker: self.clone(),
            reconciled: false,
        })
    }

    fn settle_reservation(
        &self,
        id: u64,
        tier: ModelTier,
        actual_cost: f64,
        prompt_tokens: u64,
        completion_tokens: u64,
        reset_failures: bool,
    ) -> Result<Option<String>> {
        let now = Instant::now();
        let today = Self::today_key();
        let baseline_cost =
            pricing_for(FRONTIER_BASELINE_MODEL).cost_usd(prompt_tokens, completion_tokens);

        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.in_flight.remove(&id);
        inner.prune(now);

        {
            let day = inner.record.days.entry(today).or_default();
            day.cost_usd += actual_cost;
            day.prompt_tokens += prompt_tokens;
            day.completion_tokens += completion_tokens;
            day.calls += 1;
            day.estimated_frontier_baseline_usd += baseline_cost;

            let tier_stats = day.tiers.entry(tier.as_str().to_string()).or_default();
            tier_stats.calls += 1;
            tier_stats.cost_usd += actual_cost;
            tier_stats.prompt_tokens += prompt_tokens;
            tier_stats.completion_tokens += completion_tokens;
        }

        inner.recent_settled.push_back(VelocitySample {
            at: now,
            cost_usd: actual_cost,
        });
        if reset_failures {
            inner.consecutive_failures = 0;
        }

        if self.path.is_some() {
            Ok(Some(serde_json::to_string_pretty(&inner.record)?))
        } else {
            Ok(None)
        }
    }

    /// Record a local inference call (zero USD cost, tracks frontier baseline savings).
    pub async fn record_local_call(
        &self,
        prompt_tokens: u64,
        completion_tokens: u64,
    ) -> Result<()> {
        let today = Self::today_key();
        let baseline_cost =
            pricing_for(FRONTIER_BASELINE_MODEL).cost_usd(prompt_tokens, completion_tokens);

        let json = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let day = inner.record.days.entry(today).or_default();
            day.estimated_frontier_baseline_usd += baseline_cost;
            let tier_stats = day
                .tiers
                .entry(ModelTier::Local.as_str().to_string())
                .or_default();
            tier_stats.calls += 1;
            tier_stats.prompt_tokens += prompt_tokens;
            tier_stats.completion_tokens += completion_tokens;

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

    /// Record an upstream failure for the runaway loop circuit breaker.
    pub fn record_upstream_failure(&self) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.consecutive_failures = inner.consecutive_failures.saturating_add(1);
    }

    /// Reset the runaway loop circuit breaker on upstream success.
    pub fn record_upstream_success(&self) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.consecutive_failures = 0;
    }

    /// Grant a session-scoped temporary spend bump and clear any runaway failure streak.
    pub fn grant_bump(&self, scope: &str, extra_usd: f64, ttl: Duration) {
        let now = Instant::now();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.prune(now);
        inner.grants.push(SpendGrant {
            scope: scope.to_string(),
            extra_usd: extra_usd.max(0.0),
            expires_at: now + ttl,
        });
        inner.consecutive_failures = 0;
    }

    /// Compute current budget pacing state under `limits`.
    pub fn pacing_state(&self, limits: &SpendLimits) -> BudgetPacingState {
        let now = Instant::now();
        let today = Self::today_key();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.prune(now);
        Self::compute_pacing(&inner, &today, now, limits)
    }

    fn compute_pacing(
        inner: &SpendInner,
        today: &str,
        now: Instant,
        limits: &SpendLimits,
    ) -> BudgetPacingState {
        if limits.runaway_max_repeat_failures > 0
            && inner.consecutive_failures >= limits.runaway_max_repeat_failures
        {
            return BudgetPacingState::RunawayPaused;
        }

        let velocity_5m = inner.velocity_5m_usd(now);
        if limits.runaway_velocity_usd_5m > 0.0 && velocity_5m >= limits.runaway_velocity_usd_5m {
            return BudgetPacingState::RunawayPaused;
        }

        let projected = inner.spent_today_usd(today) + inner.in_flight_total_usd();
        if limits.hard_ceiling_daily_usd > 0.0 && projected >= limits.hard_ceiling_daily_usd {
            return BudgetPacingState::HardCeiling;
        }

        if limits.soft_target_daily_usd > 0.0 {
            let grants = inner.active_grants_usd(&limits.client_scope, now);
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
        let today = Self::today_key();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.prune(now);

        let spent_today_usd = inner.spent_today_usd(&today);
        let in_flight_usd = inner.in_flight_total_usd();
        let velocity_5m_usd = inner.velocity_5m_usd(now);
        let active_grants_usd = inner.active_grants_usd(&limits.client_scope, now);
        let effective_target_daily_usd = if limits.soft_target_daily_usd > 0.0 {
            limits.soft_target_daily_usd + active_grants_usd
        } else {
            0.0
        };
        let budget_state = Self::compute_pacing(&inner, &today, now, limits);

        let (tiers, estimated_frontier_baseline_usd) = match inner.record.days.get(&today) {
            Some(day) => (day.tiers.clone(), day.estimated_frontier_baseline_usd),
            None => (HashMap::new(), 0.0),
        };
        let estimated_savings_usd = (estimated_frontier_baseline_usd - spent_today_usd).max(0.0);

        SpendReportData {
            date: today,
            spent_today_usd,
            in_flight_usd,
            velocity_5m_usd,
            budget_state,
            soft_target_daily_usd: limits.soft_target_daily_usd,
            effective_target_daily_usd,
            hard_ceiling_daily_usd: limits.hard_ceiling_daily_usd,
            active_grants_usd,
            consecutive_failures: inner.consecutive_failures,
            tiers,
            estimated_frontier_baseline_usd,
            estimated_savings_usd,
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
        let cost = pricing_for(model).cost_usd(prompt_tokens, completion_tokens);
        let baseline =
            pricing_for(FRONTIER_BASELINE_MODEL).cost_usd(prompt_tokens, completion_tokens);
        let key = Self::today_key();
        let now = Instant::now();

        let json = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            inner.prune(now);
            let day = inner.record.days.entry(key).or_default();
            day.cost_usd += cost;
            day.prompt_tokens += prompt_tokens;
            day.completion_tokens += completion_tokens;
            day.calls += 1;
            day.estimated_frontier_baseline_usd += baseline;
            inner.recent_settled.push_back(VelocitySample {
                at: now,
                cost_usd: cost,
            });
            inner.consecutive_failures = 0;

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
        inner.spent_today_usd(&Self::today_key())
    }

    /// Human-readable summary of today's usage (for status/observability).
    pub async fn today_summary(&self) -> String {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match inner.record.days.get(&Self::today_key()) {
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
}
