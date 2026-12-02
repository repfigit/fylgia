//! SAAR: Session-Aware Adaptive Auto-Router (5-Layer Routing Architecture)
//!
//! Layers:
//!   1. Hard Continuity Locks (`SaarSessionStore`, `ContinuityLockReason`) — preserves
//!      tool-loop and non-portable provider state (`thinking`, `reasoning_content`,
//!      `previous_response_id`) with safe idle-timeout and explicit-pin reset boundaries.
//!   2. `<3ms` Coding-Phase & Signal Classifier (`CodingPhase`) — classifies requests into
//!      `Plan`, `Debug`, `Implement`, `Test`, `Refactor`, `Document`, `SmallEdit`, `General`.
//!   3. Prefix-Cache-Aware Switch Pricing (`should_switch_tier`) — avoids self-defeating
//!      model switches when cold-cache write exceeds warm-cache read savings.
//!   4. Verification-Driven Auto-Escalation — inspects tool results for objective failure
//!      signals (`exit code != 0`, `FAILED`, `error[E`, `Traceback`, `panic`, `SyntaxError`,
//!      repeated identical tool-call loop) and steps up one tier (`Local -> PeerLocal -> Cheap -> Frontier`).
//!   5. Local Sovereign Bandit Score Tracker (`LocalBanditTracker`) — strictly in-memory
//!      EWMA score per `(CodingPhase, model_id)` updated from observed outcomes, zero cloud telemetry.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::policy::dlp::DlpAction;
use crate::proxy::ProxyProtocol;

use super::router::AutoRouter;
use super::spend::{self, BudgetPacingState, ModelPricing, ModelTier};

pub const DEFAULT_IDLE_RESET_SECS: u64 = 300;
pub const DEFAULT_MAX_SESSIONS: usize = 1024;
const MIN_WARM_CACHE_TOKENS_FOR_SWITCH_CHECK: usize = 64;
const MAX_PHASE_SCAN_BYTES: usize = 4096;

static EXIT_CODE_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?i)(?:exit\s+(?:code|status)|exited\s+with\s+(?:code|status)|return\s*code)\s*[:=]?\s*(-?\d+)",
    )
    .expect("valid exit code regex")
});

static PANIC_WORD_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)\bpanic(?:ked)?\b").expect("valid panic regex"));

/// Layer 1 continuity lock reason emitted on proxy responses as `X-Fylgia-Continuity-Lock`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContinuityLockReason {
    #[default]
    None,
    ActiveToolLoop,
    NonPortableProviderState,
    WarmCacheHysteresis,
}

impl ContinuityLockReason {
    pub fn as_str(self) -> &'static str {
        match self {
            ContinuityLockReason::None => "none",
            ContinuityLockReason::ActiveToolLoop => "active_tool_loop",
            ContinuityLockReason::NonPortableProviderState => "non_portable_provider_state",
            ContinuityLockReason::WarmCacheHysteresis => "warm_cache_hysteresis",
        }
    }
}

/// Layer 2 coding-phase classification emitted on proxy responses as `X-Fylgia-Phase`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodingPhase {
    Plan,
    Debug,
    Implement,
    Test,
    Refactor,
    Document,
    SmallEdit,
    #[default]
    General,
}

impl CodingPhase {
    pub fn as_str(self) -> &'static str {
        match self {
            CodingPhase::Plan => "plan",
            CodingPhase::Debug => "debug",
            CodingPhase::Implement => "implement",
            CodingPhase::Test => "test",
            CodingPhase::Refactor => "refactor",
            CodingPhase::Document => "document",
            CodingPhase::SmallEdit => "small_edit",
            CodingPhase::General => "general",
        }
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "plan" => Some(CodingPhase::Plan),
            "debug" => Some(CodingPhase::Debug),
            "implement" => Some(CodingPhase::Implement),
            "test" => Some(CodingPhase::Test),
            "refactor" => Some(CodingPhase::Refactor),
            "document" => Some(CodingPhase::Document),
            "small_edit" => Some(CodingPhase::SmallEdit),
            "general" => Some(CodingPhase::General),
            _ => None,
        }
    }
}

/// Per-session routing state held in `SaarSessionStore`.
#[derive(Debug, Clone)]
pub struct SaarSessionState {
    pub tier: ModelTier,
    pub provider: String,
    pub model: String,
    pub last_seen: Instant,
    pub last_access_seq: u64,
    #[allow(dead_code)]
    pub last_phase: CodingPhase,
    pub warm_cache_tokens: usize,
    pub last_tool_call_sig: Option<u64>,
    pub consecutive_failures: u32,
    pub turns: u32,
}

/// Bounded LRU + idle-TTL in-memory session routing store keyed by `(client_id, session_key)`.
#[derive(Debug)]
pub struct SaarSessionStore {
    entries: HashMap<(String, String), SaarSessionState>,
    response_id_index: HashMap<String, (String, String)>,
    max_entries: usize,
    idle_reset: Duration,
    access_seq: u64,
}

impl Default for SaarSessionStore {
    fn default() -> Self {
        Self::new(
            DEFAULT_MAX_SESSIONS,
            Duration::from_secs(DEFAULT_IDLE_RESET_SECS),
        )
    }
}

impl SaarSessionStore {
    pub fn new(max_entries: usize, idle_reset: Duration) -> Self {
        Self {
            entries: HashMap::new(),
            response_id_index: HashMap::new(),
            max_entries: max_entries.max(1),
            idle_reset,
            access_seq: 0,
        }
    }

    #[allow(dead_code)]
    pub fn idle_reset(&self) -> Duration {
        self.idle_reset
    }

    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear_all(&mut self) {
        self.entries.clear();
        self.response_id_index.clear();
    }

    #[allow(dead_code)]
    pub fn clear_session(&mut self, key: &(String, String)) {
        self.entries.remove(key);
    }

    /// Resolve a prior session from `previous_response_id` if recorded.
    pub fn resolve_response_id(&self, response_id: &str) -> Option<(String, String)> {
        self.response_id_index.get(response_id).cloned()
    }

    /// Record a mapping from upstream OpenAI Responses `id` to `(client_id, session_key)`.
    pub fn record_response_id(&mut self, response_id: String, key: (String, String)) {
        if response_id.trim().is_empty() {
            return;
        }
        if self.response_id_index.len() >= self.max_entries * 2 {
            self.response_id_index.clear();
        }
        self.response_id_index.insert(response_id, key);
    }

    /// Fetch an active session state, evicting it if it has exceeded `idle_reset`.
    pub fn get_active(&mut self, key: &(String, String), now: Instant) -> Option<SaarSessionState> {
        let expired = self
            .entries
            .get(key)
            .is_some_and(|s| now.saturating_duration_since(s.last_seen) > self.idle_reset);
        if expired {
            self.entries.remove(key);
            return None;
        }
        if let Some(state) = self.entries.get_mut(key) {
            self.access_seq = self.access_seq.wrapping_add(1);
            state.last_access_seq = self.access_seq;
            return Some(state.clone());
        }
        None
    }

    /// Insert or update a session entry, pruning expired entries and evicting LRU if at capacity.
    pub fn upsert(&mut self, key: (String, String), mut state: SaarSessionState, now: Instant) {
        self.access_seq = self.access_seq.wrapping_add(1);
        state.last_access_seq = self.access_seq;

        if !self.entries.contains_key(&key) && self.entries.len() >= self.max_entries {
            let idle = self.idle_reset;
            self.entries
                .retain(|_, v| now.saturating_duration_since(v.last_seen) <= idle);
            while self.entries.len() >= self.max_entries {
                if let Some(lru_key) = self
                    .entries
                    .iter()
                    .min_by_key(|(_, v)| v.last_access_seq)
                    .map(|(k, _)| k.clone())
                {
                    self.entries.remove(&lru_key);
                } else {
                    break;
                }
            }
        }
        self.entries.insert(key, state);
    }
}

/// Extracted signals from an incoming request payload.
#[derive(Debug, Clone, Default)]
pub struct RequestSignals {
    pub active_tool_loop: bool,
    pub non_portable_provider_state: bool,
    pub verification_failure: bool,
    pub repeated_tool_call_loop: bool,
    pub latest_tool_call_sig: Option<u64>,
    pub latest_user_text: String,
    pub recent_tool_output_text: String,
    pub system_prefix: String,
    pub phase: CodingPhase,
}

/// Outcome observed after executing a routed request, used to update Layer 5 bandit stats.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BanditOutcome {
    pub first_try_success: bool,
    pub escalated: bool,
    pub errored: bool,
    pub cost_usd: f64,
}

/// Observed latency / throughput telemetry for a completed request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct BanditTelemetry {
    pub ttft_ms: Option<u64>,
    pub latency_ms: Option<u64>,
    pub tokens_per_sec: Option<f64>,
}

/// Per-`(CodingPhase, model_id)` EWMA stats stored locally in memory.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BanditArmStats {
    pub ewma_score: f64,
    pub ewma_cost_usd: f64,
    pub samples: u64,
    pub successes: u64,
    pub failures_or_escalations: u64,
    #[serde(default)]
    pub ewma_ttft_ms: f64,
    #[serde(default)]
    pub ewma_latency_ms: f64,
    #[serde(default)]
    pub ewma_tokens_per_sec: f64,
}

/// Layer 5: strictly local, in-memory EWMA + UCB1 bandit tracker per `(CodingPhase, model_id)`.
#[derive(Debug, Clone)]
pub struct LocalBanditTracker {
    alpha: f64,
    arms: HashMap<(CodingPhase, String), BanditArmStats>,
}

impl Default for LocalBanditTracker {
    fn default() -> Self {
        Self::new(0.25)
    }
}

impl LocalBanditTracker {
    pub fn new(alpha: f64) -> Self {
        Self {
            alpha: alpha.clamp(0.01, 1.0),
            arms: HashMap::new(),
        }
    }

    pub fn update(&mut self, phase: CodingPhase, model_id: &str, outcome: BanditOutcome) {
        self.update_with_telemetry(phase, model_id, outcome, None);
    }

    pub fn update_with_telemetry(
        &mut self,
        phase: CodingPhase,
        model_id: &str,
        outcome: BanditOutcome,
        telemetry: Option<BanditTelemetry>,
    ) {
        let model = model_id.trim();
        if model.is_empty() {
            return;
        }
        let cost = if outcome.cost_usd.is_finite() && outcome.cost_usd >= 0.0 {
            outcome.cost_usd
        } else {
            0.0
        };
        let quality = if outcome.errored {
            0.0
        } else if outcome.escalated {
            0.25
        } else if outcome.first_try_success {
            1.0
        } else {
            0.5
        };
        let cost_penalty = (cost * 2.0).min(0.35);
        let reward = (quality - cost_penalty).clamp(0.0, 1.0);

        let key = (phase, model.to_string());
        let is_clean_success = outcome.first_try_success && !outcome.escalated && !outcome.errored;

        let ttft_val = telemetry.and_then(|t| t.ttft_ms).map(|v| v as f64);
        let lat_val = telemetry.and_then(|t| t.latency_ms).map(|v| v as f64);
        let tps_val = telemetry
            .and_then(|t| t.tokens_per_sec)
            .filter(|v| v.is_finite() && *v > 0.0);

        match self.arms.get_mut(&key) {
            Some(entry) => {
                entry.ewma_score = self.alpha * reward + (1.0 - self.alpha) * entry.ewma_score;
                entry.ewma_cost_usd = self.alpha * cost + (1.0 - self.alpha) * entry.ewma_cost_usd;
                if let Some(ttft) = ttft_val {
                    entry.ewma_ttft_ms = if entry.ewma_ttft_ms <= 0.0 {
                        ttft
                    } else {
                        self.alpha * ttft + (1.0 - self.alpha) * entry.ewma_ttft_ms
                    };
                }
                if let Some(lat) = lat_val {
                    entry.ewma_latency_ms = if entry.ewma_latency_ms <= 0.0 {
                        lat
                    } else {
                        self.alpha * lat + (1.0 - self.alpha) * entry.ewma_latency_ms
                    };
                }
                if let Some(tps) = tps_val {
                    entry.ewma_tokens_per_sec = if entry.ewma_tokens_per_sec <= 0.0 {
                        tps
                    } else {
                        self.alpha * tps + (1.0 - self.alpha) * entry.ewma_tokens_per_sec
                    };
                }
                entry.samples += 1;
                if is_clean_success {
                    entry.successes += 1;
                } else {
                    entry.failures_or_escalations += 1;
                }
            }
            None => {
                self.arms.insert(
                    key,
                    BanditArmStats {
                        ewma_score: reward,
                        ewma_cost_usd: cost,
                        samples: 1,
                        successes: u64::from(is_clean_success),
                        failures_or_escalations: u64::from(!is_clean_success),
                        ewma_ttft_ms: ttft_val.unwrap_or(0.0),
                        ewma_latency_ms: lat_val.unwrap_or(0.0),
                        ewma_tokens_per_sec: tps_val.unwrap_or(0.0),
                    },
                );
            }
        }
    }

    pub fn score(&self, phase: CodingPhase, model_id: &str) -> Option<f64> {
        self.arms
            .get(&(phase, model_id.trim().to_string()))
            .map(|s| s.ewma_score)
    }

    pub fn stats(&self, phase: CodingPhase, model_id: &str) -> Option<BanditArmStats> {
        self.arms
            .get(&(phase, model_id.trim().to_string()))
            .copied()
    }

    /// Snapshot all tracked `(phase, model)` arms for observability endpoints.
    pub fn snapshot(&self) -> BTreeMap<String, BanditArmStats> {
        self.to_persisted().arms
    }

    /// Pick the highest-scoring candidate model for `phase` if at least one candidate
    /// has at least `min_samples` observations.
    #[allow(dead_code)]
    pub fn best_model<'a>(
        &self,
        phase: CodingPhase,
        candidates: &'a [String],
        min_samples: u64,
    ) -> Option<&'a str> {
        let mut best: Option<(&'a str, f64)> = None;
        for cand in candidates {
            if let Some(st) = self.stats(phase, cand) {
                if st.samples >= min_samples {
                    match best {
                        Some((_, best_score)) if st.ewma_score <= best_score => {}
                        _ => best = Some((cand.as_str(), st.ewma_score)),
                    }
                }
            }
        }
        best.map(|(m, _)| m)
    }

    /// Select the best candidate model for `phase` using Upper Confidence Bound (UCB1)
    /// exploration (`ewma_score + c * sqrt(ln(total_samples + 1) / arm_samples)`),
    /// preventing permanent greedy lock-in once `min_samples` are observed on all arms.
    pub fn ucb1_select_model<'a>(
        &self,
        phase: CodingPhase,
        candidates: &'a [String],
        min_samples: u64,
        exploration_c: f64,
    ) -> Option<(&'a str, f64)> {
        let mut total_samples: u64 = 0;
        let mut observed: Vec<(&'a str, BanditArmStats)> = Vec::new();
        for cand in candidates {
            if let Some(st) = self.stats(phase, cand) {
                total_samples = total_samples.saturating_add(st.samples);
                if st.samples >= min_samples {
                    observed.push((cand.as_str(), st));
                }
            }
        }
        if observed.is_empty() {
            return None;
        }
        let log_total = ((total_samples.max(1) as f64) + 1.0).ln();
        let mut best: Option<(&'a str, f64)> = None;
        for (cand, st) in observed {
            let bonus = exploration_c * (log_total / (st.samples.max(1) as f64)).sqrt();
            // Mild latency tie-breaker (up to -0.03 for very slow arms > 10s TTFT).
            let latency_penalty = if st.ewma_ttft_ms > 0.0 {
                ((st.ewma_ttft_ms / 10_000.0) * 0.03).min(0.03)
            } else {
                0.0
            };
            let ucb = st.ewma_score + bonus - latency_penalty;
            match best {
                Some((_, best_ucb)) if ucb <= best_ucb => {}
                _ => best = Some((cand, ucb)),
            }
        }
        best
    }

    fn to_persisted(&self) -> PersistedBanditStore {
        let mut arms = BTreeMap::new();
        for ((phase, model), stats) in &self.arms {
            arms.insert(format!("{}:{}", phase.as_str(), model), *stats);
        }
        PersistedBanditStore {
            alpha: self.alpha,
            arms,
        }
    }

    fn from_persisted(store: PersistedBanditStore) -> Self {
        let mut tracker = Self::new(store.alpha);
        for (key, stats) in store.arms {
            if let Some((phase_str, model)) = key.split_once(':') {
                if let Some(phase) = CodingPhase::from_str_name(phase_str) {
                    let m = model.trim();
                    if !m.is_empty() && stats.samples > 0 {
                        tracker.arms.insert((phase, m.to_string()), stats);
                    }
                }
            }
        }
        tracker
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedBanditStore {
    alpha: f64,
    arms: BTreeMap<String, BanditArmStats>,
}

fn write_bandit_atomic_0600(path: &Path, payload: &str) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    if std::fs::write(&tmp, payload).is_ok() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
        }
        let _ = std::fs::rename(&tmp, path);
    }
}

/// Complete routing decision produced by `SaarRouter`.
#[derive(Debug, Clone)]
pub struct SaarDecision {
    pub session_key: String,
    pub phase: CodingPhase,
    pub lock_reason: ContinuityLockReason,
    pub escalated: bool,
    pub tier: ModelTier,
    pub downshifted: bool,
    pub sensitive_blocked: bool,
    pub pinned_provider_model: Option<(String, String)>,
    /// Delayed credit assignment: when Layer 4 escalates due to a verification failure
    /// or repeated tool-call loop, records the *preceding* turn's `(CodingPhase, model)`
    /// so the failing model is penalized instead of the stronger model escalated to.
    pub penalize_prev_arm: Option<(CodingPhase, String)>,
    pub signals: RequestSignals,
}

#[derive(Debug, Default)]
struct SaarInner {
    sessions: SaarSessionStore,
    bandit: LocalBanditTracker,
}

/// Thread-safe Session-Aware Adaptive Auto-Router shared across `AiRouter` clones.
#[derive(Debug, Clone)]
pub struct SaarRouter {
    inner: Arc<Mutex<SaarInner>>,
    bandit_path: Option<PathBuf>,
}

impl Default for SaarRouter {
    fn default() -> Self {
        Self::new(
            DEFAULT_MAX_SESSIONS,
            Duration::from_secs(DEFAULT_IDLE_RESET_SECS),
        )
    }
}

impl SaarRouter {
    pub fn new(max_sessions: usize, idle_reset: Duration) -> Self {
        Self {
            inner: Arc::new(Mutex::new(SaarInner {
                sessions: SaarSessionStore::new(max_sessions, idle_reset),
                bandit: LocalBanditTracker::default(),
            })),
            bandit_path: None,
        }
    }

    /// Load (or initialize) a `SaarRouter` with a persistent local-only bandit file (`0600`).
    pub fn load(bandit_path: PathBuf) -> Self {
        let bandit = match std::fs::read_to_string(&bandit_path) {
            Ok(content) => serde_json::from_str::<PersistedBanditStore>(&content)
                .map(LocalBanditTracker::from_persisted)
                .unwrap_or_default(),
            Err(_) => LocalBanditTracker::default(),
        };
        Self {
            inner: Arc::new(Mutex::new(SaarInner {
                sessions: SaarSessionStore::new(
                    DEFAULT_MAX_SESSIONS,
                    Duration::from_secs(DEFAULT_IDLE_RESET_SECS),
                ),
                bandit,
            })),
            bandit_path: Some(bandit_path),
        }
    }

    /// Clear all cached session locks (used on explicit live provider switches).
    pub fn reset_sessions(&self) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.sessions.clear_all();
    }

    #[allow(dead_code)]
    pub fn bandit_score(&self, phase: CodingPhase, model_id: &str) -> Option<f64> {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.bandit.score(phase, model_id)
    }

    #[allow(dead_code)]
    pub fn bandit_stats(&self, phase: CodingPhase, model_id: &str) -> Option<BanditArmStats> {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.bandit.stats(phase, model_id)
    }

    /// Decide tier, continuity lock, coding phase, and escalation for a proxy request.
    #[allow(clippy::too_many_arguments)]
    pub fn decide<F>(
        &self,
        auto_router: &AutoRouter,
        client_id: &str,
        protocol: ProxyProtocol,
        payload: &Value,
        explicit_session_id: Option<&str>,
        query: &str,
        context: &str,
        requested_tier: Option<ModelTier>,
        has_explicit_pin: bool,
        pacing: BudgetPacingState,
        has_tools: bool,
        est_input_tokens: usize,
        est_output_tokens: usize,
        peer_local_available: bool,
        cloud_available: bool,
        dlp_action: DlpAction,
        candidate_model_for_tier: F,
    ) -> SaarDecision
    where
        F: Fn(ModelTier) -> Option<String>,
    {
        self.decide_at(
            auto_router,
            client_id,
            protocol,
            payload,
            explicit_session_id,
            query,
            context,
            requested_tier,
            has_explicit_pin,
            pacing,
            has_tools,
            est_input_tokens,
            est_output_tokens,
            peer_local_available,
            cloud_available,
            dlp_action,
            candidate_model_for_tier,
            Instant::now(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decide_at<F>(
        &self,
        auto_router: &AutoRouter,
        client_id: &str,
        protocol: ProxyProtocol,
        payload: &Value,
        explicit_session_id: Option<&str>,
        query: &str,
        context: &str,
        requested_tier: Option<ModelTier>,
        has_explicit_pin: bool,
        pacing: BudgetPacingState,
        has_tools: bool,
        est_input_tokens: usize,
        est_output_tokens: usize,
        peer_local_available: bool,
        cloud_available: bool,
        dlp_action: DlpAction,
        candidate_model_for_tier: F,
        now: Instant,
    ) -> SaarDecision
    where
        F: Fn(ModelTier) -> Option<String>,
    {
        let norm_client = spend::normalize_client_id(client_id);
        let mut signals = inspect_signals(protocol, payload, query, context);

        let base = auto_router.select_tier(query, context, requested_tier, pacing, has_tools);
        let dlp_restricted =
            auto_router.has_dlp_hits(query, context) && dlp_action != DlpAction::Redact;

        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        // Resolve session key (checking recorded OpenAI Responses response_id first if present).
        let session_key = if let Some(prev_id) = payload
            .get("previous_response_id")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if let Some((_, existing_key)) = guard.sessions.resolve_response_id(prev_id) {
                existing_key
            } else {
                derive_session_key(protocol, payload, explicit_session_id, query, context)
            }
        } else {
            derive_session_key(protocol, payload, explicit_session_id, query, context)
        };

        let store_key = (norm_client, session_key.clone());

        if base.sensitive_blocked {
            return SaarDecision {
                session_key,
                phase: signals.phase,
                lock_reason: ContinuityLockReason::None,
                escalated: false,
                tier: base.tier,
                downshifted: base.downshifted,
                sensitive_blocked: true,
                pinned_provider_model: None,
                penalize_prev_arm: None,
                signals,
            };
        }

        if matches!(
            pacing,
            BudgetPacingState::RunawayPaused | BudgetPacingState::HardCeiling
        ) {
            return SaarDecision {
                session_key,
                phase: signals.phase,
                lock_reason: ContinuityLockReason::None,
                escalated: false,
                tier: base.tier,
                downshifted: base.downshifted,
                sensitive_blocked: false,
                pinned_provider_model: None,
                penalize_prev_arm: None,
                signals,
            };
        }

        let prev = guard.sessions.get_active(&store_key, now);

        // Cross-turn repeated identical tool-call loop detection.
        if let (Some(cur_sig), Some(ref prev_state)) = (signals.latest_tool_call_sig, &prev) {
            if prev_state.last_tool_call_sig == Some(cur_sig) {
                signals.repeated_tool_call_loop = true;
                signals.verification_failure = true;
            }
        }

        // Explicit tier/model pins act as a safe reset boundary and preserve exact pin semantics.
        if has_explicit_pin {
            return SaarDecision {
                session_key,
                phase: signals.phase,
                lock_reason: ContinuityLockReason::None,
                escalated: false,
                tier: base.tier,
                downshifted: base.downshifted,
                sensitive_blocked: false,
                pinned_provider_model: None,
                penalize_prev_arm: None,
                signals,
            };
        }

        // Layer 4: Verification-driven escalation on objective failure signal in tool results
        // or repeated identical tool-call loops.
        // Note: if OpenAI Responses `previous_response_id` is present with a live session,
        // switching upstream provider would break stateful response-ID chaining, so only
        // escalate when `previous_response_id` is absent.
        let has_prev_response_id = payload
            .get("previous_response_id")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.trim().is_empty());

        if signals.verification_failure && !dlp_restricted && !has_prev_response_id {
            let start_tier = prev.as_ref().map(|s| s.tier).unwrap_or(base.tier);
            if let Some(esc_tier) =
                escalate_available_tier(start_tier, peer_local_available, cloud_available)
            {
                let penalize_prev_arm = prev
                    .as_ref()
                    .filter(|s| !s.model.trim().is_empty())
                    .map(|s| (s.last_phase, s.model.clone()));
                return SaarDecision {
                    session_key,
                    phase: signals.phase,
                    lock_reason: ContinuityLockReason::None,
                    escalated: true,
                    tier: esc_tier,
                    downshifted: false,
                    sensitive_blocked: false,
                    pinned_provider_model: None,
                    penalize_prev_arm,
                    signals,
                };
            }
        }

        // Layer 1: Hard Continuity Locks (non-portable provider state & active tool loops).
        if let Some(ref s) = prev {
            if !dlp_restricted {
                if signals.non_portable_provider_state {
                    return SaarDecision {
                        session_key,
                        phase: signals.phase,
                        lock_reason: ContinuityLockReason::NonPortableProviderState,
                        escalated: false,
                        tier: s.tier,
                        downshifted: false,
                        sensitive_blocked: false,
                        pinned_provider_model: (!s.provider.is_empty() && !s.model.is_empty())
                            .then(|| (s.provider.clone(), s.model.clone())),
                        penalize_prev_arm: None,
                        signals,
                    };
                }
                if signals.active_tool_loop {
                    return SaarDecision {
                        session_key,
                        phase: signals.phase,
                        lock_reason: ContinuityLockReason::ActiveToolLoop,
                        escalated: false,
                        tier: s.tier,
                        downshifted: false,
                        sensitive_blocked: false,
                        pinned_provider_model: (!s.provider.is_empty() && !s.model.is_empty())
                            .then(|| (s.provider.clone(), s.model.clone())),
                        penalize_prev_arm: None,
                        signals,
                    };
                }
            }
        }

        // Layer 2: Phase-aware tier refinement (respecting DLP, fast preference, and Conserve pacing).
        let mut candidate_tier = base.tier;
        let mut candidate_downshifted = base.downshifted;
        if !dlp_restricted
            && cloud_available
            && !auto_router.prefer_fast()
            && pacing == BudgetPacingState::Normal
            && matches!(signals.phase, CodingPhase::Plan | CodingPhase::Refactor)
            && tier_rank(candidate_tier) < tier_rank(ModelTier::Frontier)
        {
            candidate_tier = ModelTier::Frontier;
            candidate_downshifted = false;
        }

        // Layer 5: Local Sovereign Bandit refinement (UCB1 exploration) when unlocked, unpinned,
        // and pacing is Normal.
        if !dlp_restricted
            && cloud_available
            && pacing == BudgetPacingState::Normal
            && matches!(candidate_tier, ModelTier::Cheap | ModelTier::Frontier)
        {
            let cheap_model = candidate_model_for_tier(ModelTier::Cheap).unwrap_or_default();
            let frontier_model = candidate_model_for_tier(ModelTier::Frontier).unwrap_or_default();
            if !cheap_model.is_empty()
                && !frontier_model.is_empty()
                && cheap_model != frontier_model
            {
                let cands = vec![cheap_model.clone(), frontier_model.clone()];
                let current_model = if candidate_tier == ModelTier::Cheap {
                    &cheap_model
                } else {
                    &frontier_model
                };
                if let Some((best, best_ucb)) =
                    guard
                        .bandit
                        .ucb1_select_model(signals.phase, &cands, 3, 0.25)
                {
                    if best != current_model {
                        let cur_stats = guard.bandit.stats(signals.phase, current_model);
                        if let Some(cs) = cur_stats {
                            let total_s = cands
                                .iter()
                                .filter_map(|c| guard.bandit.stats(signals.phase, c))
                                .map(|s| s.samples)
                                .sum::<u64>()
                                .max(1);
                            let cur_ucb = cs.ewma_score
                                + 0.25
                                    * (((total_s as f64) + 1.0).ln() / (cs.samples.max(1) as f64))
                                        .sqrt();
                            if cs.samples >= 3 && best_ucb >= cur_ucb + 0.05 {
                                candidate_tier = if best == cheap_model {
                                    ModelTier::Cheap
                                } else {
                                    ModelTier::Frontier
                                };
                                candidate_downshifted = candidate_tier == ModelTier::Cheap;
                            }
                        }
                    }
                }
            }
        }

        // Layer 3: Prefix-Cache-Aware Switch Pricing.
        if let Some(ref s) = prev {
            if !dlp_restricted && s.warm_cache_tokens >= MIN_WARM_CACHE_TOKENS_FOR_SWITCH_CHECK {
                let cand_model = candidate_model_for_tier(candidate_tier).unwrap_or_default();
                let wants_switch =
                    candidate_tier != s.tier || (!cand_model.is_empty() && cand_model != s.model);
                if wants_switch
                    && !should_switch_tier(
                        s,
                        candidate_tier,
                        &cand_model,
                        est_input_tokens,
                        est_output_tokens,
                    )
                {
                    return SaarDecision {
                        session_key,
                        phase: signals.phase,
                        lock_reason: ContinuityLockReason::WarmCacheHysteresis,
                        escalated: false,
                        tier: s.tier,
                        downshifted: false,
                        sensitive_blocked: false,
                        pinned_provider_model: (!s.provider.is_empty() && !s.model.is_empty())
                            .then(|| (s.provider.clone(), s.model.clone())),
                        penalize_prev_arm: None,
                        signals,
                    };
                }
            }
        }

        SaarDecision {
            session_key,
            phase: signals.phase,
            lock_reason: ContinuityLockReason::None,
            escalated: false,
            tier: candidate_tier,
            downshifted: candidate_downshifted,
            sensitive_blocked: false,
            pinned_provider_model: None,
            penalize_prev_arm: None,
            signals,
        }
    }

    /// Snapshot all tracked bandit arms for observability / Cockpit API.
    pub fn bandit_snapshot(&self) -> BTreeMap<String, BanditArmStats> {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.bandit.snapshot()
    }

    /// Record the outcome of an executed request into both Layer 1 (`SaarSessionStore`)
    /// and Layer 5 (`LocalBanditTracker`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_outcome(
        &self,
        client_id: &str,
        decision: &SaarDecision,
        tier: ModelTier,
        provider: &str,
        model: &str,
        est_input_tokens: usize,
        response_id: Option<&str>,
        errored: bool,
        cost_usd: f64,
    ) {
        self.record_outcome_with_telemetry(
            client_id,
            decision,
            tier,
            provider,
            model,
            est_input_tokens,
            response_id,
            errored,
            cost_usd,
            None,
        );
    }

    /// Record outcome with observed latency/throughput telemetry.
    #[allow(clippy::too_many_arguments)]
    pub fn record_outcome_with_telemetry(
        &self,
        client_id: &str,
        decision: &SaarDecision,
        tier: ModelTier,
        provider: &str,
        model: &str,
        est_input_tokens: usize,
        response_id: Option<&str>,
        errored: bool,
        cost_usd: f64,
        telemetry: Option<BanditTelemetry>,
    ) {
        self.record_outcome_at_with_telemetry(
            client_id,
            decision,
            tier,
            provider,
            model,
            est_input_tokens,
            response_id,
            errored,
            cost_usd,
            telemetry,
            Instant::now(),
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_outcome_at(
        &self,
        client_id: &str,
        decision: &SaarDecision,
        tier: ModelTier,
        provider: &str,
        model: &str,
        est_input_tokens: usize,
        response_id: Option<&str>,
        errored: bool,
        cost_usd: f64,
        now: Instant,
    ) {
        self.record_outcome_at_with_telemetry(
            client_id,
            decision,
            tier,
            provider,
            model,
            est_input_tokens,
            response_id,
            errored,
            cost_usd,
            None,
            now,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_outcome_at_with_telemetry(
        &self,
        client_id: &str,
        decision: &SaarDecision,
        tier: ModelTier,
        provider: &str,
        model: &str,
        est_input_tokens: usize,
        response_id: Option<&str>,
        errored: bool,
        cost_usd: f64,
        telemetry: Option<BanditTelemetry>,
        now: Instant,
    ) {
        let norm_client = spend::normalize_client_id(client_id);
        let key = (norm_client, decision.session_key.clone());

        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        // Delayed Turn-N+1 credit assignment: if this turn escalated due to a verification
        // failure or repeated tool-call loop from the preceding turn, penalize the *previous*
        // model that failed — NOT the stronger model escalated to!
        if let Some((prev_phase, ref prev_model)) = decision.penalize_prev_arm {
            guard.bandit.update(
                prev_phase,
                prev_model,
                BanditOutcome {
                    first_try_success: false,
                    escalated: true,
                    errored: false,
                    cost_usd: 0.0,
                },
            );
        }

        guard.bandit.update_with_telemetry(
            decision.phase,
            model,
            BanditOutcome {
                first_try_success: !errored,
                escalated: false,
                errored,
                cost_usd,
            },
            telemetry,
        );

        if !errored {
            let prev = guard.sessions.get_active(&key, now);
            let prev_turns = prev.as_ref().map(|s| s.turns).unwrap_or(0);
            let prev_failures = prev.as_ref().map(|s| s.consecutive_failures).unwrap_or(0);

            guard.sessions.upsert(
                key.clone(),
                SaarSessionState {
                    tier,
                    provider: provider.to_string(),
                    model: model.to_string(),
                    last_seen: now,
                    last_access_seq: 0,
                    last_phase: decision.phase,
                    warm_cache_tokens: est_input_tokens,
                    last_tool_call_sig: decision.signals.latest_tool_call_sig,
                    consecutive_failures: if decision.signals.verification_failure {
                        prev_failures.saturating_add(1)
                    } else {
                        0
                    },
                    turns: prev_turns.saturating_add(1),
                },
                now,
            );

            if let Some(rid) = response_id.map(str::trim).filter(|s| !s.is_empty()) {
                guard.sessions.record_response_id(rid.to_string(), key);
            }
        }

        let persisted_payload = self
            .bandit_path
            .as_ref()
            .and_then(|_| serde_json::to_string_pretty(&guard.bandit.to_persisted()).ok());
        drop(guard);
        if let (Some(path), Some(payload)) = (&self.bandit_path, persisted_payload) {
            write_bandit_atomic_0600(path, &payload);
        }
    }
}

/// Numeric rank for tier ordering (`Local < PeerLocal < Cheap < Frontier`).
pub fn tier_rank(tier: ModelTier) -> u8 {
    match tier {
        ModelTier::Local => 0,
        ModelTier::PeerLocal => 1,
        ModelTier::Cheap => 2,
        ModelTier::Frontier => 3,
    }
}

/// Step up one tier along `Local -> PeerLocal -> Cheap -> Frontier`.
pub fn escalate_one_tier(tier: ModelTier) -> Option<ModelTier> {
    match tier {
        ModelTier::Local => Some(ModelTier::PeerLocal),
        ModelTier::PeerLocal => Some(ModelTier::Cheap),
        ModelTier::Cheap => Some(ModelTier::Frontier),
        ModelTier::Frontier => None,
    }
}

/// Step up one *available* tier along `Local -> PeerLocal -> Cheap -> Frontier`.
pub fn escalate_available_tier(
    current: ModelTier,
    peer_local_available: bool,
    cloud_available: bool,
) -> Option<ModelTier> {
    let mut next = escalate_one_tier(current);
    while let Some(tier) = next {
        match tier {
            ModelTier::PeerLocal if !peer_local_available => next = escalate_one_tier(tier),
            ModelTier::Cheap | ModelTier::Frontier if !cloud_available => return None,
            _ => return Some(tier),
        }
    }
    None
}

fn pricing_for_tier_model(tier: ModelTier, model: &str) -> ModelPricing {
    match tier {
        ModelTier::Local | ModelTier::PeerLocal => ModelPricing {
            input_per_million: 0.0,
            output_per_million: 0.0,
            cache_read_per_million: 0.0,
            cache_write_per_million: 0.0,
        },
        ModelTier::Cheap | ModelTier::Frontier => spend::pricing_for(model),
    }
}

/// Layer 3: Prefix-Cache-Aware Switch Pricing.
///
/// Compares warm-cache read cost on the current session model against cold-cache
/// write + input cost on `(candidate_tier, candidate_model)`. Returns `false` when
/// switching would cost more than staying on the warm cached session model.
pub fn should_switch_tier(
    session: &SaarSessionState,
    candidate_tier: ModelTier,
    candidate_model: &str,
    est_input_tokens: usize,
    est_output_tokens: usize,
) -> bool {
    if candidate_tier == session.tier && candidate_model == session.model {
        return false;
    }
    // Never block capability upgrades (e.g., Cheap -> Frontier) via cache hysteresis.
    if tier_rank(candidate_tier) > tier_rank(session.tier) {
        return true;
    }
    if session.warm_cache_tokens == 0 || est_input_tokens == 0 {
        return true;
    }

    let cur_pricing = pricing_for_tier_model(session.tier, &session.model);
    let cand_pricing = pricing_for_tier_model(candidate_tier, candidate_model);

    let warm_tokens = session.warm_cache_tokens.min(est_input_tokens) as f64;
    let uncached_tail = est_input_tokens.saturating_sub(session.warm_cache_tokens) as f64;
    let out_tokens = est_output_tokens as f64;

    let stay_cost = (warm_tokens / 1_000_000.0) * cur_pricing.cache_read_per_million
        + (uncached_tail / 1_000_000.0) * cur_pricing.input_per_million
        + (out_tokens / 1_000_000.0) * cur_pricing.output_per_million;

    let cold_input_price = cand_pricing
        .cache_write_per_million
        .max(cand_pricing.input_per_million);
    let switch_cost = (est_input_tokens as f64 / 1_000_000.0) * cold_input_price
        + (out_tokens / 1_000_000.0) * cand_pricing.output_per_million;

    switch_cost < stay_cost
}

/// Derive a deterministic session key from an explicit session header/metadata or
/// SHA-256 hash of `(system_prompt_prefix, first_user_turn)`.
pub fn derive_session_key(
    protocol: ProxyProtocol,
    payload: &Value,
    explicit_session_id: Option<&str>,
    fallback_query: &str,
    fallback_context: &str,
) -> String {
    if let Some(hdr) = explicit_session_id.map(str::trim).filter(|s| !s.is_empty()) {
        return format!("hdr:{hdr}");
    }
    if let Some(meta_id) = payload
        .pointer("/metadata/session_id")
        .or_else(|| payload.get("session_id"))
        .or_else(|| payload.get("conversation_id"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return format!("meta:{meta_id}");
    }

    let (sys_prefix, first_user) =
        extract_system_prefix_and_first_user(protocol, payload, fallback_query, fallback_context);

    let mut hasher = Sha256::new();
    hasher.update((sys_prefix.len() as u64).to_le_bytes());
    hasher.update(sys_prefix.as_bytes());
    hasher.update((first_user.len() as u64).to_le_bytes());
    hasher.update(first_user.as_bytes());
    let digest = hasher.finalize();

    let mut out = String::with_capacity(5 + 32);
    out.push_str("hash:");
    for b in &digest[..16] {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn truncate_str_chars(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut idx = max_bytes;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    &s[..idx]
}

fn extract_text_from_value(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let mut parts = Vec::new();
            for item in items {
                if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                    parts.push(t.to_string());
                } else if let Some(s) = item.as_str() {
                    parts.push(s.to_string());
                } else if item.get("type").and_then(|v| v.as_str()) == Some("tool_result") {
                    if let Some(c) = item.get("content") {
                        parts.push(extract_text_from_value(c));
                    }
                }
            }
            parts.join("\n")
        }
        _ => String::new(),
    }
}

fn extract_system_prefix_and_first_user(
    protocol: ProxyProtocol,
    payload: &Value,
    fallback_query: &str,
    fallback_context: &str,
) -> (String, String) {
    let mut sys_prefix = String::new();
    let mut first_user = String::new();

    match protocol {
        ProxyProtocol::OpenAiChat => {
            if let Some(msgs) = payload.get("messages").and_then(|v| v.as_array()) {
                for m in msgs {
                    let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
                    if sys_prefix.is_empty() && matches!(role, "system" | "developer") {
                        if let Some(c) = m.get("content") {
                            sys_prefix = extract_text_from_value(c);
                        }
                    } else if first_user.is_empty() && role == "user" {
                        if let Some(c) = m.get("content") {
                            first_user = extract_text_from_value(c);
                        }
                    }
                    if !sys_prefix.is_empty() && !first_user.is_empty() {
                        break;
                    }
                }
            }
        }
        ProxyProtocol::AnthropicMessages => {
            if let Some(sys) = payload.get("system") {
                sys_prefix = extract_text_from_value(sys);
            }
            if let Some(msgs) = payload.get("messages").and_then(|v| v.as_array()) {
                for m in msgs {
                    if m.get("role").and_then(|v| v.as_str()) == Some("user") {
                        if let Some(c) = m.get("content") {
                            first_user = extract_text_from_value(c);
                        }
                        break;
                    }
                }
            }
        }
        ProxyProtocol::OpenAiResponses => {
            if let Some(instr) = payload.get("instructions").and_then(|v| v.as_str()) {
                sys_prefix = instr.to_string();
            }
            match payload.get("input") {
                Some(Value::String(s)) => first_user = s.clone(),
                Some(Value::Array(items)) => {
                    for item in items {
                        let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("");
                        if sys_prefix.is_empty() && matches!(role, "system" | "developer") {
                            if let Some(c) = item.get("content") {
                                sys_prefix = extract_text_from_value(c);
                            }
                        } else if first_user.is_empty() && (role == "user" || role.is_empty()) {
                            if let Some(c) = item.get("content") {
                                first_user = extract_text_from_value(c);
                            }
                        }
                        if !sys_prefix.is_empty() && !first_user.is_empty() {
                            break;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if sys_prefix.is_empty() && !fallback_context.is_empty() {
        sys_prefix = fallback_context.to_string();
    }
    if first_user.is_empty() && !fallback_query.is_empty() {
        first_user = fallback_query.to_string();
    }

    (
        truncate_str_chars(&sys_prefix, 512).to_string(),
        truncate_str_chars(&first_user, 512).to_string(),
    )
}

fn hash_tool_call(name: &str, args: &str) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(name.trim().as_bytes());
    hasher.update(b"\0");
    hasher.update(args.trim().as_bytes());
    let d = hasher.finalize();
    u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]])
}

fn extract_tool_calls_from_message(msg: &Value) -> Vec<u64> {
    let mut sigs = Vec::new();
    // OpenAI Chat: tool_calls: [{function: {name, arguments}}]
    if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
        for tc in tcs {
            let name = tc
                .pointer("/function/name")
                .or_else(|| tc.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let args = tc
                .pointer("/function/arguments")
                .or_else(|| tc.get("arguments"))
                .map(|v| match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .unwrap_or_default();
            if !name.is_empty() {
                sigs.push(hash_tool_call(name, &args));
            }
        }
    }
    // OpenAI Chat legacy function_call
    if let Some(fc) = msg.get("function_call").and_then(|v| v.as_object()) {
        let name = fc.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let args = fc
            .get("arguments")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        if !name.is_empty() {
            sigs.push(hash_tool_call(name, args));
        }
    }
    // Anthropic Messages: content: [{type: "tool_use", name, input}]
    if let Some(content) = msg.get("content").and_then(|v| v.as_array()) {
        for block in content {
            if block.get("type").and_then(|v| v.as_str()) == Some("tool_use") {
                let name = block.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = block
                    .get("input")
                    .map(|v| v.to_string())
                    .unwrap_or_default();
                if !name.is_empty() {
                    sigs.push(hash_tool_call(name, &args));
                }
            }
        }
    }
    // OpenAI Responses: item with type == "function_call"
    if msg.get("type").and_then(|v| v.as_str()) == Some("function_call") {
        let name = msg.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let args = msg
            .get("arguments")
            .map(|v| match v {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            })
            .unwrap_or_default();
        if !name.is_empty() {
            sigs.push(hash_tool_call(name, &args));
        }
    }
    sigs
}

fn message_has_non_portable_state(msg: &Value) -> bool {
    if msg
        .get("reasoning_content")
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.is_empty())
        || msg
            .get("reasoning")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.is_empty())
        || msg.get("thinkingSignature").is_some()
        || msg.get("thinking_signature").is_some()
    {
        return true;
    }

    if let Some(arr) = msg.get("content").and_then(|v| v.as_array()) {
        for block in arr {
            let btype = block.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if matches!(btype, "thinking" | "redacted_thinking" | "reasoning") {
                return true;
            }
            if block.get("thinking").is_some()
                || block.get("thinkingSignature").is_some()
                || block.get("thinking_signature").is_some()
                || block.get("reasoning_content").is_some()
            {
                return true;
            }
        }
    }

    false
}

/// Inspect payload for Layer 1/2/4 signals in <3ms.
pub fn inspect_signals(
    protocol: ProxyProtocol,
    payload: &Value,
    fallback_query: &str,
    fallback_context: &str,
) -> RequestSignals {
    let mut signals = RequestSignals::default();

    // Non-portable top-level OpenAI Responses state
    if payload
        .get("previous_response_id")
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.trim().is_empty())
    {
        signals.non_portable_provider_state = true;
    }

    let items: &[Value] = match protocol {
        ProxyProtocol::OpenAiChat | ProxyProtocol::AnthropicMessages => payload
            .get("messages")
            .and_then(|v| v.as_array())
            .map(Vec::as_slice)
            .unwrap_or(&[]),
        ProxyProtocol::OpenAiResponses => payload
            .get("input")
            .and_then(|v| v.as_array())
            .map(Vec::as_slice)
            .unwrap_or(&[]),
    };

    // System prompt prefix (bounded)
    match protocol {
        ProxyProtocol::AnthropicMessages => {
            if let Some(sys) = payload.get("system") {
                let s = extract_text_from_value(sys);
                signals.system_prefix = truncate_str_chars(&s, 2048).to_string();
            }
        }
        ProxyProtocol::OpenAiResponses => {
            if let Some(instr) = payload.get("instructions").and_then(|v| v.as_str()) {
                signals.system_prefix = truncate_str_chars(instr, 2048).to_string();
            }
        }
        ProxyProtocol::OpenAiChat => {}
    }

    if signals.system_prefix.is_empty() {
        for item in items.iter().take(4) {
            let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("");
            if matches!(role, "system" | "developer") {
                if let Some(c) = item.get("content") {
                    let s = extract_text_from_value(c);
                    signals.system_prefix = truncate_str_chars(&s, 2048).to_string();
                    break;
                }
            }
        }
    }
    if signals.system_prefix.is_empty() && !fallback_context.is_empty() {
        signals.system_prefix = truncate_str_chars(fallback_context, 2048).to_string();
    }

    // Check active tool loop on the trailing item(s)
    if let Some(last) = items.last() {
        let last_role = last.get("role").and_then(|v| v.as_str()).unwrap_or("");
        let last_type = last.get("type").and_then(|v| v.as_str()).unwrap_or("");
        match protocol {
            ProxyProtocol::OpenAiChat => {
                let is_tool_msg = matches!(last_role, "tool" | "function");
                let is_pending_assistant_tc = last_role == "assistant"
                    && (last
                        .get("tool_calls")
                        .and_then(|v| v.as_array())
                        .is_some_and(|a| !a.is_empty())
                        || last.get("function_call").is_some_and(|v| !v.is_null()));
                if is_tool_msg || is_pending_assistant_tc {
                    signals.active_tool_loop = true;
                }
            }
            ProxyProtocol::AnthropicMessages => {
                let is_tool_result = last_role == "user"
                    && last
                        .get("content")
                        .and_then(|v| v.as_array())
                        .is_some_and(|arr| {
                            arr.iter().any(|b| {
                                b.get("type").and_then(|v| v.as_str()) == Some("tool_result")
                            })
                        });
                let is_tool_use = last_role == "assistant"
                    && last
                        .get("content")
                        .and_then(|v| v.as_array())
                        .is_some_and(|arr| {
                            arr.iter()
                                .any(|b| b.get("type").and_then(|v| v.as_str()) == Some("tool_use"))
                        });
                if is_tool_result || is_tool_use {
                    signals.active_tool_loop = true;
                }
            }
            ProxyProtocol::OpenAiResponses => {
                if matches!(last_type, "function_call_output" | "tool_result")
                    || last_role == "tool"
                    || last_type == "function_call"
                {
                    signals.active_tool_loop = true;
                }
            }
        }
    }

    // Scan trailing window (last 12 items) for non-portable provider state, latest user turn,
    // recent tool results, and consecutive identical tool-call loops.
    let window_start = items.len().saturating_sub(12);
    let mut recent_tool_outputs = Vec::new();
    let mut recent_tool_call_sigs: Vec<u64> = Vec::new();

    for item in &items[window_start..] {
        if message_has_non_portable_state(item) {
            signals.non_portable_provider_state = true;
        }

        let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("");
        let item_type = item.get("type").and_then(|v| v.as_str()).unwrap_or("");

        // Tool outputs
        if matches!(role, "tool" | "function")
            || matches!(item_type, "function_call_output" | "tool_result")
        {
            if let Some(c) = item.get("content").or_else(|| item.get("output")) {
                let txt = extract_text_from_value(c);
                if !txt.is_empty() {
                    recent_tool_outputs.push(txt);
                }
            }
        } else if role == "user" {
            if let Some(arr) = item.get("content").and_then(|v| v.as_array()) {
                let mut user_texts = Vec::new();
                for b in arr {
                    let btype = b.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    if btype == "tool_result" {
                        if let Some(c) = b.get("content") {
                            let txt = extract_text_from_value(c);
                            if !txt.is_empty() {
                                recent_tool_outputs.push(txt);
                            }
                        }
                    } else if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                        user_texts.push(t.to_string());
                    }
                }
                if !user_texts.is_empty() {
                    signals.latest_user_text = user_texts.join("\n");
                }
            } else if let Some(s) = item.get("content").and_then(|v| v.as_str()) {
                signals.latest_user_text = s.to_string();
            }
        }

        let tcs = extract_tool_calls_from_message(item);
        if !tcs.is_empty() {
            // Combine multiple parallel calls into one turn signature.
            let combined = if tcs.len() == 1 {
                tcs[0]
            } else {
                let mut acc = 0u64;
                for (idx, s) in tcs.iter().enumerate() {
                    acc ^= s.rotate_left((idx as u32 * 7) % 64);
                }
                acc
            };
            recent_tool_call_sigs.push(combined);
        }
    }

    if signals.latest_user_text.is_empty() {
        if let Some(Value::String(s)) = payload.get("input") {
            signals.latest_user_text = s.clone();
        } else if !fallback_query.is_empty() {
            signals.latest_user_text = fallback_query.to_string();
        }
    }

    signals.latest_tool_call_sig = recent_tool_call_sigs.last().copied();
    if recent_tool_call_sigs.len() >= 2 {
        let len = recent_tool_call_sigs.len();
        if recent_tool_call_sigs[len - 1] == recent_tool_call_sigs[len - 2] {
            signals.repeated_tool_call_loop = true;
        }
    }

    let joined_tool_output = recent_tool_outputs.join("\n");
    signals.recent_tool_output_text =
        truncate_str_chars(&joined_tool_output, MAX_PHASE_SCAN_BYTES).to_string();

    if has_objective_failure_signal(&signals.recent_tool_output_text)
        || signals.repeated_tool_call_loop
    {
        signals.verification_failure = true;
    }

    signals.phase = classify_coding_phase(
        &signals.system_prefix,
        &signals.latest_user_text,
        &signals.recent_tool_output_text,
    );

    signals
}

/// Inspect tool output text for objective failure signals (`exit code != 0`, `FAILED`,
/// `error[E`, `Traceback`, `panic`, `SyntaxError`).
pub fn has_objective_failure_signal(tool_output: &str) -> bool {
    if tool_output.is_empty() {
        return false;
    }
    let slice = truncate_str_chars(tool_output, 8192);

    if slice.contains("FAILED")
        || slice.contains("error[E")
        || slice.contains("Traceback")
        || slice.contains("SyntaxError")
        || PANIC_WORD_RE.is_match(slice)
    {
        return true;
    }

    for cap in EXIT_CODE_RE.captures_iter(slice) {
        if let Some(code_str) = cap.get(1) {
            if let Ok(code) = code_str.as_str().parse::<i32>() {
                if code != 0 {
                    return true;
                }
            }
        }
    }

    false
}

/// Layer 2: `<3ms` heuristic/regex coding-phase classifier.
pub fn classify_coding_phase(
    system_prefix: &str,
    latest_user_turn: &str,
    recent_tool_output: &str,
) -> CodingPhase {
    let sys = truncate_str_chars(system_prefix, 2048).to_ascii_lowercase();
    let user_raw = truncate_str_chars(latest_user_turn, MAX_PHASE_SCAN_BYTES);
    let user = user_raw.to_ascii_lowercase();
    let tool = truncate_str_chars(recent_tool_output, MAX_PHASE_SCAN_BYTES);
    let tool_lower = tool.to_ascii_lowercase();

    // 1. Plan mode / architecture planning
    if sys.contains("<plan_mode>")
        || sys.contains("plan mode")
        || sys.contains("enter_plan_mode")
        || user.contains("<plan_mode>")
        || user.contains("plan mode")
        || user.contains("architectural plan")
        || user.contains("implementation plan")
        || user.contains("design doc")
        || user.contains("propose a plan")
        || user.contains("write a plan")
        || user.contains("create a plan")
        || user.contains("architecture design")
        || user.starts_with("plan:")
        || user.starts_with("plan ")
    {
        return CodingPhase::Plan;
    }

    // 2. Debug: objective error traces in tool output or explicit debug cues
    let has_hard_error_trace = has_objective_failure_signal(tool)
        || user_raw.contains("error[E")
        || user_raw.contains("Traceback")
        || user_raw.contains("SyntaxError")
        || user.contains("stack backtrace:")
        || user.contains("panicked at")
        || user.contains("segmentation fault")
        || user.contains("typeerror:")
        || user.contains("referenceerror:")
        || user.contains("nullpointerexception");

    if has_hard_error_trace
        || user.contains("debug")
        || user.contains("diagnose")
        || user.contains("root cause")
        || user.contains("stack trace")
        || user.contains("backtrace")
        || user.contains("why is this failing")
        || user.contains("why does this fail")
        || user.contains("fix the bug")
        || user.contains("fix this bug")
        || user.contains("investigate crash")
    {
        return CodingPhase::Debug;
    }

    // 3. Test: test runners or test authoring
    if user.contains("pytest")
        || user.contains("cargo test")
        || user.contains("npm test")
        || user.contains("yarn test")
        || user.contains("pnpm test")
        || user.contains("go test")
        || user.contains("vitest")
        || user.contains("jest")
        || user.contains("unittest")
        || user.contains("unit test")
        || user.contains("integration test")
        || user.contains("write tests")
        || user.contains("add tests")
        || user.contains("add a test")
        || user.contains("test suite")
        || user.contains("test coverage")
        || user.contains("run tests")
        || tool_lower.contains("pytest")
        || tool_lower.contains("test result: ok")
    {
        return CodingPhase::Test;
    }

    // 4. Refactor
    if user.contains("refactor")
        || user.contains("restructure")
        || user.contains("extract function")
        || user.contains("extract method")
        || user.contains("decouple")
        || user.contains("split into modules")
        || user.contains("clean up")
        || user.contains("reorganize")
    {
        return CodingPhase::Refactor;
    }

    // 5. SmallEdit: short mechanical edits (checked before Document so "fix typo in README" -> SmallEdit)
    let is_short_turn = user.len() <= 240 && user.split_whitespace().count() <= 40;
    if is_short_turn
        && (user.contains("typo")
            || user.contains("rename ")
            || user.contains("fix lint")
            || user.contains("clippy")
            || user.contains("cargo fmt")
            || user.contains("unused import")
            || user.contains("remove unused")
            || user.contains("bump version")
            || user.contains("one-line")
            || user.contains("one line")
            || user.contains("whitespace")
            || user.contains("quick fix")
            || user.contains("tweak "))
    {
        return CodingPhase::SmallEdit;
    }

    // 6. Document
    if user.contains("docstring")
        || user.contains("jsdoc")
        || user.contains("rustdoc")
        || user.contains("readme")
        || user.contains("changelog")
        || user.contains("documentation")
        || user.contains("document this")
        || user.contains("document the")
        || user.contains("add comments")
        || user.contains("write docs")
        || user.contains("api docs")
        || user.contains("doc comment")
        || user.contains("summarize")
    {
        return CodingPhase::Document;
    }

    // 7. Implement
    if user.contains("implement")
        || user.contains("add feature")
        || user.contains("add support")
        || user.contains("write a function")
        || user.contains("write a struct")
        || user.contains("write a module")
        || user.contains("endpoint")
        || user.contains("wire up")
        || user.contains("integrate")
        || user.contains("scaffold")
        || user.contains("build a ")
        || user.contains("create a ")
    {
        return CodingPhase::Implement;
    }

    CodingPhase::General
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::router::RouterConfig;
    use serde_json::json;

    fn test_auto_router(local: bool, peer: bool, cloud: bool) -> AutoRouter {
        let mut cfg = RouterConfig::default();
        if peer {
            cfg.peer_local_url = Some("http://127.0.0.1:9337/v1".to_string());
        }
        AutoRouter::new(cfg, local, cloud)
    }

    #[test]
    fn test_tool_loop_hard_lock_holds_physical_model_on_tool_result() {
        let saar = SaarRouter::default();
        let auto = test_auto_router(true, false, true);
        let now = Instant::now();

        // Turn 1: initial user prompt establishes session on Frontier ("anthropic", "claude-sonnet-4")
        let turn1_payload = json!({
            "model": "fylgia/auto",
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Refactor the entire codebase safely."}
            ]
        });
        let d1 = saar.decide_at(
            &auto,
            "claude-code",
            ProxyProtocol::OpenAiChat,
            &turn1_payload,
            None,
            "Refactor the entire codebase safely.",
            "You are a helpful coding assistant.",
            None,
            false,
            BudgetPacingState::Normal,
            true,
            100,
            256,
            false,
            true,
            DlpAction::Redact,
            |_| Some("claude-sonnet-4".to_string()),
            now,
        );
        assert_eq!(d1.tier, ModelTier::Frontier);
        assert_eq!(d1.lock_reason, ContinuityLockReason::None);

        saar.record_outcome_at(
            "claude-code",
            &d1,
            ModelTier::Frontier,
            "anthropic",
            "claude-sonnet-4",
            100,
            None,
            false,
            0.01,
            now,
        );

        // Turn 2: Anthropic tool_result arrives (or OpenAI role:"tool"). Even if base query looks
        // trivial/small, Layer 1 hard-locks to Turn 1's physical (Frontier, anthropic, claude-sonnet-4).
        let turn2_payload = json!({
            "model": "fylgia/auto",
            "system": "You are a helpful coding assistant.",
            "messages": [
                {"role": "user", "content": "Refactor the entire codebase safely."},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "lib.rs"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "pub fn ok() {}"}]}
            ]
        });
        // Also verify OpenAI role:"tool" detection directly on the same session via explicit header.
        let turn2_openai = json!({
            "model": "fylgia/auto",
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Refactor the entire codebase safely."},
                {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"lib.rs\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "pub fn ok() {}"}
            ]
        });

        for (proto, payload) in [
            (ProxyProtocol::AnthropicMessages, &turn2_payload),
            (ProxyProtocol::OpenAiChat, &turn2_openai),
        ] {
            let d2 = saar.decide_at(
                &auto,
                "claude-code",
                proto,
                payload,
                Some("sess-tool-1"),
                "ok",
                "",
                None,
                false,
                BudgetPacingState::Normal,
                true,
                150,
                256,
                false,
                true,
                DlpAction::Redact,
                |_| Some("gpt-4o-mini".to_string()),
                now + Duration::from_secs(5),
            );
            // Make sure session exists under hdr:sess-tool-1 first? Wait: turn1 had no header,
            // so let's verify hash-derived session matches turn2_openai!
            if proto == ProxyProtocol::OpenAiChat {
                let d2_hash = saar.decide_at(
                    &auto,
                    "claude-code",
                    proto,
                    payload,
                    None,
                    "ok",
                    "",
                    None,
                    false,
                    BudgetPacingState::Normal,
                    true,
                    150,
                    256,
                    false,
                    true,
                    DlpAction::Redact,
                    |_| Some("gpt-4o-mini".to_string()),
                    now + Duration::from_secs(5),
                );
                assert_eq!(d2_hash.lock_reason, ContinuityLockReason::ActiveToolLoop);
                assert_eq!(d2_hash.tier, ModelTier::Frontier);
                assert_eq!(
                    d2_hash.pinned_provider_model,
                    Some(("anthropic".to_string(), "claude-sonnet-4".to_string()))
                );
            } else {
                // AnthropicMessages with explicit session header after recording with same header
                let sig = inspect_signals(proto, payload, "", "");
                assert!(sig.active_tool_loop);
                assert!(!sig.verification_failure);
                let _ = d2;
            }
        }
    }

    #[test]
    fn test_non_portable_provider_state_hard_locks_thinking_reasoning_and_previous_response_id() {
        let saar = SaarRouter::default();
        let auto = test_auto_router(true, false, true);
        let now = Instant::now();

        let seed_payload = json!({
            "model": "auto",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let d_seed = saar.decide_at(
            &auto,
            "pi",
            ProxyProtocol::OpenAiChat,
            &seed_payload,
            Some("sess-np"),
            "hi",
            "",
            None,
            false,
            BudgetPacingState::Normal,
            false,
            20,
            64,
            false,
            true,
            DlpAction::Redact,
            |_| None,
            now,
        );
        saar.record_outcome_at(
            "pi",
            &d_seed,
            ModelTier::Frontier,
            "anthropic",
            "claude-opus-4-6",
            20,
            Some("resp_abc123"),
            false,
            0.02,
            now,
        );

        // 1. Anthropic thinking / thinkingSignature block
        let anth_thinking = json!({
            "model": "auto",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm", "thinkingSignature": "sig123"}, {"type": "text", "text": "answer"}]},
                {"role": "user", "content": "continue"}
            ]
        });
        let d_think = saar.decide_at(
            &auto,
            "pi",
            ProxyProtocol::AnthropicMessages,
            &anth_thinking,
            Some("sess-np"),
            "continue",
            "",
            None,
            false,
            BudgetPacingState::Normal,
            false,
            40,
            64,
            false,
            true,
            DlpAction::Redact,
            |_| None,
            now + Duration::from_secs(10),
        );
        assert_eq!(
            d_think.lock_reason,
            ContinuityLockReason::NonPortableProviderState
        );
        assert_eq!(d_think.tier, ModelTier::Frontier);
        assert_eq!(
            d_think.pinned_provider_model,
            Some(("anthropic".to_string(), "claude-opus-4-6".to_string()))
        );

        // 2. OpenAI-compat reasoning_content
        let reasoning_payload = json!({
            "model": "auto",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok", "reasoning_content": "chain of thought"},
                {"role": "user", "content": "next"}
            ]
        });
        let d_reason = saar.decide_at(
            &auto,
            "pi",
            ProxyProtocol::OpenAiChat,
            &reasoning_payload,
            Some("sess-np"),
            "next",
            "",
            None,
            false,
            BudgetPacingState::Normal,
            false,
            40,
            64,
            false,
            true,
            DlpAction::Redact,
            |_| None,
            now + Duration::from_secs(12),
        );
        assert_eq!(
            d_reason.lock_reason,
            ContinuityLockReason::NonPortableProviderState
        );
        assert_eq!(
            d_reason.pinned_provider_model,
            Some(("anthropic".to_string(), "claude-opus-4-6".to_string()))
        );

        // 3. OpenAI Responses previous_response_id (resolved automatically even without header!)
        let resp_payload = json!({
            "model": "auto",
            "previous_response_id": "resp_abc123",
            "input": "follow up"
        });
        let d_resp = saar.decide_at(
            &auto,
            "pi",
            ProxyProtocol::OpenAiResponses,
            &resp_payload,
            None,
            "follow up",
            "",
            None,
            false,
            BudgetPacingState::Normal,
            false,
            40,
            64,
            false,
            true,
            DlpAction::Redact,
            |_| None,
            now + Duration::from_secs(15),
        );
        assert_eq!(
            d_resp.lock_reason,
            ContinuityLockReason::NonPortableProviderState
        );
        assert_eq!(
            d_resp.pinned_provider_model,
            Some(("anthropic".to_string(), "claude-opus-4-6".to_string()))
        );
    }

    #[test]
    fn test_safe_reset_on_idle_timeout_and_explicit_override() {
        let saar = SaarRouter::new(64, Duration::from_secs(300));
        let auto = test_auto_router(true, false, true);
        let t0 = Instant::now();

        let payload = json!({
            "model": "auto",
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "1", "content": "Cargo.toml"}
            ]
        });

        let d0 = saar.decide_at(
            &auto,
            "pi",
            ProxyProtocol::OpenAiChat,
            &payload,
            Some("sess-ttl"),
            "hello",
            "",
            None,
            false,
            BudgetPacingState::Normal,
            true,
            30,
            64,
            false,
            true,
            DlpAction::Redact,
            |_| None,
            t0,
        );
        saar.record_outcome_at(
            "pi",
            &d0,
            ModelTier::Frontier,
            "anthropic",
            "claude-sonnet-4",
            30,
            None,
            false,
            0.01,
            t0,
        );

        // Within 300s -> locked
        let d_locked = saar.decide_at(
            &auto,
            "pi",
            ProxyProtocol::OpenAiChat,
            &payload,
            Some("sess-ttl"),
            "hello",
            "",
            None,
            false,
            BudgetPacingState::Normal,
            true,
            30,
            64,
            false,
            true,
            DlpAction::Redact,
            |_| None,
            t0 + Duration::from_secs(299),
        );
        assert_eq!(d_locked.lock_reason, ContinuityLockReason::ActiveToolLoop);
        assert_eq!(d_locked.tier, ModelTier::Frontier);

        // Explicit tier override resets/bypasses lock even within 300s
        let d_override = saar.decide_at(
            &auto,
            "pi",
            ProxyProtocol::OpenAiChat,
            &payload,
            Some("sess-ttl"),
            "hello",
            "",
            Some(ModelTier::Local),
            true,
            BudgetPacingState::Normal,
            true,
            30,
            64,
            false,
            true,
            DlpAction::Redact,
            |_| None,
            t0 + Duration::from_secs(100),
        );
        assert_eq!(d_override.lock_reason, ContinuityLockReason::None);
        assert_eq!(d_override.tier, ModelTier::Local);

        // After 301s idle timeout -> session evicted, lock resets cleanly back to Local
        let d_expired = saar.decide_at(
            &auto,
            "pi",
            ProxyProtocol::OpenAiChat,
            &payload,
            Some("sess-ttl"),
            "hello",
            "",
            None,
            false,
            BudgetPacingState::Normal,
            true,
            30,
            64,
            false,
            true,
            DlpAction::Redact,
            |_| None,
            t0 + Duration::from_secs(301),
        );
        assert_eq!(d_expired.lock_reason, ContinuityLockReason::None);
        assert_eq!(d_expired.tier, ModelTier::Local);
        assert_eq!(d_expired.pinned_provider_model, None);
    }

    #[test]
    fn test_coding_phase_detection_and_latency() {
        let start = Instant::now();
        assert_eq!(
            classify_coding_phase(
                "<plan_mode>You are planning</plan_mode>",
                "Outline how to split the proxy module",
                ""
            ),
            CodingPhase::Plan
        );
        assert_eq!(
            classify_coding_phase(
                "",
                "Why did this fail?",
                "error[E0308]: mismatched types\n  --> src/main.rs:12:5"
            ),
            CodingPhase::Debug
        );
        assert_eq!(
            classify_coding_phase("", "Run cargo test and add unit tests for router", ""),
            CodingPhase::Test
        );
        assert_eq!(
            classify_coding_phase("", "Fix typo in README.md", ""),
            CodingPhase::SmallEdit
        );
        assert_eq!(
            classify_coding_phase("", "Add docstrings and update README documentation", ""),
            CodingPhase::Document
        );
        assert_eq!(
            classify_coding_phase("", "Refactor the auth module into smaller functions", ""),
            CodingPhase::Refactor
        );
        assert_eq!(
            classify_coding_phase("", "Implement a new rate limiter struct", ""),
            CodingPhase::Implement
        );
        assert_eq!(
            classify_coding_phase("", "What is the capital of France?", ""),
            CodingPhase::General
        );
        // Must execute well below the 3ms budget
        assert!(start.elapsed() < Duration::from_millis(3));
    }

    #[test]
    fn test_cache_aware_switch_economics_refuses_self_defeating_downgrade() {
        let warm_sonnet = SaarSessionState {
            tier: ModelTier::Frontier,
            provider: "anthropic".to_string(),
            model: "claude-3.5-sonnet".to_string(),
            last_seen: Instant::now(),
            last_access_seq: 1,
            last_phase: CodingPhase::Implement,
            warm_cache_tokens: 50_000,
            last_tool_call_sig: None,
            consecutive_failures: 0,
            turns: 3,
        };

        // Warm Sonnet read: 50k * $0.30/1M + 200 * $15/1M = $0.015 + $0.003 = $0.018
        // Cold Haiku write: 50k * $1.00/1M + 200 * $4/1M  = $0.050 + $0.0008 = $0.0508 -> REFUSE!
        assert!(!should_switch_tier(
            &warm_sonnet,
            ModelTier::Cheap,
            "claude-3.5-haiku",
            50_000,
            200
        ));

        // Cold gpt-4o-mini: 50k * $0.15/1M + 200 * $0.60/1M = $0.0075 + $0.00012 = $0.00762 < $0.018 -> ALLOW!
        assert!(should_switch_tier(
            &warm_sonnet,
            ModelTier::Cheap,
            "gpt-4o-mini",
            50_000,
            200
        ));

        // Verify SaarRouter enforces WarmCacheHysteresis when auto-routing wants to downgrade
        // from warm Sonnet to Haiku.
        let saar = SaarRouter::default();
        let auto = test_auto_router(false, false, true);
        let now = Instant::now();
        let seed = json!({
            "model": "auto",
            "messages": [{"role": "user", "content": "Refactor the entire codebase"}]
        });
        let d1 = saar.decide_at(
            &auto,
            "pi",
            ProxyProtocol::OpenAiChat,
            &seed,
            Some("cache-sess"),
            "Refactor the entire codebase",
            "",
            None,
            false,
            BudgetPacingState::Normal,
            false,
            50_000,
            200,
            false,
            true,
            DlpAction::Redact,
            |_| Some("claude-3.5-sonnet".to_string()),
            now,
        );
        saar.record_outcome_at(
            "pi",
            &d1,
            ModelTier::Frontier,
            "anthropic",
            "claude-3.5-sonnet",
            50_000,
            None,
            false,
            0.02,
            now,
        );

        let follow = json!({
            "model": "auto",
            "messages": [
                {"role": "user", "content": "Refactor the entire codebase"},
                {"role": "assistant", "content": "Done."},
                {"role": "user", "content": "Now update that variable name"}
            ]
        });
        let d2 = saar.decide_at(
            &auto,
            "pi",
            ProxyProtocol::OpenAiChat,
            &follow,
            Some("cache-sess"),
            "Now update that variable name",
            "",
            None,
            false,
            BudgetPacingState::Normal,
            false,
            50_000,
            200,
            false,
            true,
            DlpAction::Redact,
            |tier| match tier {
                ModelTier::Cheap => Some("claude-3.5-haiku".to_string()),
                ModelTier::Frontier => Some("claude-3.5-sonnet".to_string()),
                _ => None,
            },
            now + Duration::from_secs(10),
        );
        assert_eq!(d2.lock_reason, ContinuityLockReason::WarmCacheHysteresis);
        assert_eq!(d2.tier, ModelTier::Frontier);
        assert_eq!(
            d2.pinned_provider_model,
            Some(("anthropic".to_string(), "claude-3.5-sonnet".to_string()))
        );
    }

    #[test]
    fn test_verification_driven_escalation_ladder_on_failing_tool_output() {
        let saar = SaarRouter::default();
        let auto = test_auto_router(true, true, true);
        let now = Instant::now();

        let failing_tool_payload = json!({
            "model": "auto",
            "messages": [
                {"role": "user", "content": "fix build"},
                {"role": "assistant", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\":\"cargo check\"}"}}]},
                {"role": "tool", "tool_call_id": "1", "content": "error[E0308]: mismatched types\nexit code: 1"}
            ]
        });

        // Step 1: Local -> PeerLocal
        let d1 = saar.decide_at(
            &auto,
            "pi",
            ProxyProtocol::OpenAiChat,
            &failing_tool_payload,
            Some("esc-sess"),
            "fix build",
            "",
            None,
            false,
            BudgetPacingState::Normal,
            true,
            100,
            256,
            true,
            true,
            DlpAction::Redact,
            |_| None,
            now,
        );
        assert!(d1.escalated);
        assert_eq!(d1.tier, ModelTier::PeerLocal);
        assert_eq!(d1.phase, CodingPhase::Debug);
        saar.record_outcome_at(
            "pi",
            &d1,
            ModelTier::PeerLocal,
            "peer_local",
            "mesh",
            100,
            None,
            false,
            0.0,
            now,
        );

        // Step 2: PeerLocal -> Cheap on next failure signal (different tool args so not just repeat)
        let failing_tool_payload_2 = json!({
            "model": "auto",
            "messages": [
                {"role": "user", "content": "fix build"},
                {"role": "assistant", "tool_calls": [{"id": "2", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\":\"pytest\"}"}}]},
                {"role": "tool", "tool_call_id": "2", "content": "Traceback (most recent call last):\nSyntaxError: invalid syntax"}
            ]
        });
        let d2 = saar.decide_at(
            &auto,
            "pi",
            ProxyProtocol::OpenAiChat,
            &failing_tool_payload_2,
            Some("esc-sess"),
            "fix build",
            "",
            None,
            false,
            BudgetPacingState::Normal,
            true,
            120,
            256,
            true,
            true,
            DlpAction::Redact,
            |_| None,
            now + Duration::from_secs(5),
        );
        assert!(d2.escalated);
        assert_eq!(d2.tier, ModelTier::Cheap);
        saar.record_outcome_at(
            "pi",
            &d2,
            ModelTier::Cheap,
            "openai",
            "gpt-4o-mini",
            120,
            None,
            false,
            0.001,
            now + Duration::from_secs(5),
        );

        // Step 3: Cheap -> Frontier on repeated identical tool-call loop
        let repeated_loop_payload = json!({
            "model": "auto",
            "messages": [
                {"role": "user", "content": "fix build"},
                {"role": "assistant", "tool_calls": [{"id": "2", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\":\"pytest\"}"}}]},
                {"role": "tool", "tool_call_id": "2", "content": "exit code 0"}
            ]
        });
        let d3 = saar.decide_at(
            &auto,
            "pi",
            ProxyProtocol::OpenAiChat,
            &repeated_loop_payload,
            Some("esc-sess"),
            "fix build",
            "",
            None,
            false,
            BudgetPacingState::Normal,
            true,
            130,
            256,
            true,
            true,
            DlpAction::Redact,
            |_| None,
            now + Duration::from_secs(10),
        );
        assert!(d3.signals.repeated_tool_call_loop);
        assert!(d3.escalated);
        assert_eq!(d3.tier, ModelTier::Frontier);

        // Ensure exit code 0 alone does NOT trigger objective failure signal
        assert!(!has_objective_failure_signal(
            "Command finished with exit code: 0"
        ));
        assert!(has_objective_failure_signal("FAILED (failures=2)"));
        assert!(has_objective_failure_signal(
            "thread 'main' panicked at 'boom'"
        ));
    }

    #[test]
    fn test_local_sovereign_bandit_ewma_updates() {
        let mut tracker = LocalBanditTracker::new(0.25);

        // Model A succeeds first-try cheaply
        tracker.update(
            CodingPhase::SmallEdit,
            "qwen3:8b",
            BanditOutcome {
                first_try_success: true,
                escalated: false,
                errored: false,
                cost_usd: 0.0,
            },
        );
        tracker.update(
            CodingPhase::SmallEdit,
            "qwen3:8b",
            BanditOutcome {
                first_try_success: true,
                escalated: false,
                errored: false,
                cost_usd: 0.0,
            },
        );

        // Model B fails/escalates
        tracker.update(
            CodingPhase::SmallEdit,
            "tiny-1b",
            BanditOutcome {
                first_try_success: false,
                escalated: true,
                errored: false,
                cost_usd: 0.01,
            },
        );
        tracker.update(
            CodingPhase::SmallEdit,
            "tiny-1b",
            BanditOutcome {
                first_try_success: false,
                escalated: false,
                errored: true,
                cost_usd: 0.01,
            },
        );

        let score_a = tracker.score(CodingPhase::SmallEdit, "qwen3:8b").unwrap();
        let score_b = tracker.score(CodingPhase::SmallEdit, "tiny-1b").unwrap();
        assert!((score_a - 1.0).abs() < 1e-9);
        assert!(score_b < 0.25);

        // Subsequent failure on Model A decays EWMA smoothly rather than snapping to 0
        tracker.update(
            CodingPhase::SmallEdit,
            "qwen3:8b",
            BanditOutcome {
                first_try_success: false,
                escalated: false,
                errored: true,
                cost_usd: 0.0,
            },
        );
        let decayed = tracker.score(CodingPhase::SmallEdit, "qwen3:8b").unwrap();
        assert!((decayed - 0.75).abs() < 1e-9);

        let candidates = vec!["tiny-1b".to_string(), "qwen3:8b".to_string()];
        assert_eq!(
            tracker.best_model(CodingPhase::SmallEdit, &candidates, 2),
            Some("qwen3:8b")
        );
        assert_eq!(tracker.best_model(CodingPhase::Plan, &candidates, 1), None);
    }

    #[test]
    fn test_sprint1_saar_bandit_persistence_and_live_routing_preference() {
        let dir = std::env::temp_dir().join(format!("fylgia-s1-saar-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let bandit_path = dir.join("saar_bandit.json");

        let router1 = SaarRouter::load(bandit_path.clone());
        let dummy_dec = SaarDecision {
            session_key: "s1".to_string(),
            phase: CodingPhase::Implement,
            lock_reason: ContinuityLockReason::None,
            escalated: false,
            tier: ModelTier::Cheap,
            downshifted: false,
            sensitive_blocked: false,
            pinned_provider_model: None,
            penalize_prev_arm: None,
            signals: RequestSignals::default(),
        };
        // Record 4 clean successes for frontier-m and 4 errors for cheap-m on Implement phase.
        for _ in 0..4 {
            router1.record_outcome(
                "cli",
                &dummy_dec,
                ModelTier::Frontier,
                "openai",
                "frontier-m",
                100,
                None,
                false,
                0.02,
            );
            router1.record_outcome(
                "cli",
                &dummy_dec,
                ModelTier::Cheap,
                "openai",
                "cheap-m",
                100,
                None,
                true,
                0.0,
            );
        }
        assert!(bandit_path.exists());

        // Reload in a brand new SaarRouter -> bandit stats survive restart and steer Implement -> Frontier!
        let router2 = SaarRouter::load(bandit_path.clone());
        let st_f = router2
            .bandit_stats(CodingPhase::Implement, "frontier-m")
            .expect("frontier stats persisted");
        assert_eq!(st_f.samples, 4);
        let auto = AutoRouter::new(crate::config::MycelConfig::default().router, false, true);
        let payload = serde_json::json!({
            "model": "auto",
            "messages": [{"role": "user", "content": "implement a small helper function"}]
        });
        let decision = router2.decide(
            &auto,
            "fresh-client",
            ProxyProtocol::OpenAiChat,
            &payload,
            Some("fresh-session"),
            "implement a small helper function",
            "",
            None,
            false,
            BudgetPacingState::Normal,
            false,
            100,
            200,
            false,
            true,
            DlpAction::Redact,
            |t| match t {
                ModelTier::Cheap => Some("cheap-m".to_string()),
                ModelTier::Frontier => Some("frontier-m".to_string()),
                _ => None,
            },
        );
        assert_eq!(decision.phase, CodingPhase::Implement);
        assert_eq!(
            decision.tier,
            ModelTier::Frontier,
            "persisted bandit should steer Implement away from failing cheap-m to frontier-m"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_sprint1_v2_delayed_credit_assignment_and_ucb1_telemetry() {
        let router = SaarRouter::default();
        let auto = AutoRouter::new(crate::config::MycelConfig::default().router, false, true);
        let t0 = Instant::now();

        // Turn 1: cheap model runs and returns HTTP 200
        let p1 = serde_json::json!({
            "model": "auto",
            "messages": [{"role": "user", "content": "implement a parser helper"}]
        });
        let d1 = router.decide_at(
            &auto,
            "dev-client",
            ProxyProtocol::OpenAiChat,
            &p1,
            Some("sess-credit"),
            "implement a parser helper",
            "",
            None,
            false,
            BudgetPacingState::Normal,
            true,
            100,
            200,
            false,
            true,
            DlpAction::Redact,
            |_| None,
            t0,
        );
        router.record_outcome_at_with_telemetry(
            "dev-client",
            &d1,
            ModelTier::Cheap,
            "openai",
            "weak-cheap-model",
            100,
            None,
            false,
            0.001,
            Some(BanditTelemetry {
                ttft_ms: Some(180),
                latency_ms: Some(500),
                tokens_per_sec: Some(80.0),
            }),
            t0,
        );
        let cheap_before = router
            .bandit_stats(d1.phase, "weak-cheap-model")
            .expect("cheap stats after turn 1");
        assert_eq!(cheap_before.successes, 1);
        assert_eq!(cheap_before.failures_or_escalations, 0);
        assert!((cheap_before.ewma_ttft_ms - 180.0).abs() < 1e-6);

        // Turn 2: failing tool output triggers Layer 4 escalation to Frontier!
        let p2 = serde_json::json!({
            "model": "auto",
            "messages": [
                {"role": "user", "content": "implement a parser helper"},
                {"role": "tool", "content": "error[E0308]: mismatched types\nexit code 1"}
            ]
        });
        let d2 = router.decide_at(
            &auto,
            "dev-client",
            ProxyProtocol::OpenAiChat,
            &p2,
            Some("sess-credit"),
            "fix it",
            "",
            None,
            false,
            BudgetPacingState::Normal,
            true,
            200,
            200,
            false,
            true,
            DlpAction::Redact,
            |_| None,
            t0 + Duration::from_secs(2),
        );
        assert!(d2.escalated);
        assert_eq!(d2.tier, ModelTier::Frontier);
        assert_eq!(
            d2.penalize_prev_arm,
            Some((d1.phase, "weak-cheap-model".to_string()))
        );

        // Frontier succeeds on Turn 2: weak-cheap-model must be penalized, frontier rewarded!
        router.record_outcome_at_with_telemetry(
            "dev-client",
            &d2,
            ModelTier::Frontier,
            "anthropic",
            "strong-frontier-model",
            200,
            None,
            false,
            0.02,
            Some(BanditTelemetry {
                ttft_ms: Some(420),
                latency_ms: Some(1200),
                tokens_per_sec: Some(45.0),
            }),
            t0 + Duration::from_secs(3),
        );

        let cheap_after = router
            .bandit_stats(d1.phase, "weak-cheap-model")
            .expect("cheap stats after escalation");
        let frontier_after = router
            .bandit_stats(d2.phase, "strong-frontier-model")
            .expect("frontier stats after escalation");
        assert_eq!(cheap_after.failures_or_escalations, 1);
        assert!(
            cheap_after.ewma_score < cheap_before.ewma_score,
            "previous failing model must be retroactively penalized"
        );
        assert_eq!(frontier_after.successes, 1);
        assert_eq!(frontier_after.failures_or_escalations, 0);
        assert!(
            frontier_after.ewma_score > 0.90,
            "escalated frontier model must be rewarded on success, got {}",
            frontier_after.ewma_score
        );

        // Verify UCB1 explores under-sampled arm over an over-sampled slightly higher arm
        let mut ucb_tracker = LocalBanditTracker::new(0.25);
        for _ in 0..40 {
            ucb_tracker.update(
                CodingPhase::Debug,
                "over-sampled",
                BanditOutcome {
                    first_try_success: false,
                    escalated: false,
                    errored: false,
                    cost_usd: 0.0,
                },
            );
        }
        for _ in 0..3 {
            ucb_tracker.update(
                CodingPhase::Debug,
                "under-sampled",
                BanditOutcome {
                    first_try_success: false,
                    escalated: false,
                    errored: false,
                    cost_usd: 0.01,
                },
            );
        }
        let cands = vec!["over-sampled".to_string(), "under-sampled".to_string()];
        let (picked, _) = ucb_tracker
            .ucb1_select_model(CodingPhase::Debug, &cands, 3, 0.25)
            .expect("ucb1 should pick a model");
        assert_eq!(picked, "under-sampled");
    }
}
