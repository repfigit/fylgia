//! Durable governance audit ledger, Prometheus exposition, and optional OTLP export.
//!
//! Writes append-only, secret-redacted JSONL `AuditEvent` records with `0600`
//! Unix permissions, maintains in-memory `AuditStats` seeded from existing logs,
//! renders Prometheus text exposition metrics, and provides a disabled-by-default
//! OTLP/HTTP JSON exporter using `reqwest`.

use anyhow::{Context, Result};
use chrono::{SecondsFormat, Utc};
use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const AUDIT_CHAIN_DOMAIN: &str = "fylgia-audit-v1:";
pub const GENESIS_AUDIT_HASH: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

use crate::ai::spend::{normalize_client_id, SpendReport};

static SECRET_PATTERNS: Lazy<Vec<Regex>> = Lazy::new(|| {
    [
        // OpenAI / Anthropic / Stripe style keys
        r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{12,}\b",
        // GitHub personal/app tokens
        r"\b(?:gh[pousr]|github_pat)_[A-Za-z0-9_]{12,}\b",
        // AWS access key IDs
        r"\bAKIA[0-9A-Z]{16}\b",
        // Google API keys
        r"\bAIza[0-9A-Za-z_-]{20,}\b",
        // Slack tokens
        r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b",
        // Bearer / Authorization headers
        r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}",
        // JWTs
        r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b",
        // PEM private key headers/blocks
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)",
        // Generic key/token/secret assignments
        r"(?i)\b(?:api_key|apikey|secret|password|token|authorization)\s*[:=]\s*[^\s,;]{6,}",
    ]
    .iter()
    .filter_map(|pat| Regex::new(pat).ok())
    .collect()
});

/// Scrub any secret-like tokens from a string before persisting to the audit log.
pub fn redact_sensitive_text(input: &str) -> String {
    let mut out = input.to_string();
    for re in SECRET_PATTERNS.iter() {
        out = re.replace_all(&out, "[REDACTED]").into_owned();
    }
    out
}

/// A single redacted governance audit record persisted as one JSONL line.
///
/// Intentionally omits raw prompts, message payloads, and credentials.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditEvent {
    #[serde(default)]
    pub timestamp_utc: String,
    #[serde(default)]
    pub event_type: String,
    #[serde(default = "default_client_id")]
    pub client_id: String,
    #[serde(default)]
    pub tier: String,
    #[serde(default)]
    pub provider: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub cached_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default)]
    pub cost_usd: f64,
    #[serde(default)]
    pub dlp_hits: Vec<String>,
    #[serde(default)]
    pub approval_id: Option<String>,
    #[serde(default)]
    pub outcome: String,
    /// Optional redacted governance detail (e.g. firewall rule/tool name, approval choice, `#!exec` policy).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// Optional git repository identifier (from `X-Fylgia-Repo` header).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    /// Optional git branch identifier (from `X-Fylgia-Branch` header).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    /// Optional agent session identifier (from `X-Fylgia-Session` header).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Optional time-to-first-token / first-byte latency in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<u64>,
    /// Optional total end-to-end request latency in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
    /// Optional observed output throughput in tokens/sec.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_per_sec: Option<f64>,
    /// Monotonic 1-based sequence number in the tamper-evident audit chain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seq: Option<u64>,
    /// SHA-256 hex digest of the preceding audit entry (`GENESIS_AUDIT_HASH` for entry 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prev_hash: Option<String>,
    /// SHA-256 hex digest over canonical fields + `prev_hash` (`fylgia-audit-v1:`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_hash: Option<String>,
}

fn default_client_id() -> String {
    "default".to_string()
}

impl Default for AuditEvent {
    fn default() -> Self {
        Self {
            timestamp_utc: String::new(),
            event_type: "inference".to_string(),
            client_id: default_client_id(),
            tier: String::new(),
            provider: String::new(),
            model: String::new(),
            input_tokens: 0,
            cached_tokens: 0,
            output_tokens: 0,
            cost_usd: 0.0,
            dlp_hits: Vec::new(),
            approval_id: None,
            outcome: "allowed".to_string(),
            detail: None,
            repo: None,
            branch: None,
            session_id: None,
            ttft_ms: None,
            latency_ms: None,
            tokens_per_sec: None,
            seq: None,
            prev_hash: None,
            entry_hash: None,
        }
    }
}

impl AuditEvent {
    /// Construct a new `AuditEvent` stamped with the current UTC timestamp.
    pub fn new(event_type: impl Into<String>, outcome: impl Into<String>) -> Self {
        Self {
            timestamp_utc: Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true),
            event_type: event_type.into(),
            outcome: outcome.into(),
            ..Default::default()
        }
    }

    /// Normalize defaults and scrub any accidental secret material from metadata fields.
    pub fn sanitized(mut self) -> Self {
        if self.timestamp_utc.trim().is_empty() {
            self.timestamp_utc = Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true);
        }
        self.event_type = redact_sensitive_text(self.event_type.trim());
        self.client_id = redact_sensitive_text(&normalize_client_id(&self.client_id));
        self.tier = redact_sensitive_text(self.tier.trim());
        self.provider = redact_sensitive_text(self.provider.trim());
        self.model = redact_sensitive_text(self.model.trim());
        self.dlp_hits = self
            .dlp_hits
            .into_iter()
            .map(|h| redact_sensitive_text(h.trim()))
            .filter(|h| !h.is_empty())
            .collect();
        self.approval_id = self
            .approval_id
            .map(|id| redact_sensitive_text(id.trim()))
            .filter(|id| !id.is_empty());
        self.outcome = redact_sensitive_text(self.outcome.trim());
        self.detail = self
            .detail
            .map(|d| redact_sensitive_text(d.trim()))
            .filter(|d| !d.is_empty());
        if !self.cost_usd.is_finite() || self.cost_usd < 0.0 {
            self.cost_usd = 0.0;
        }
        self
    }

    /// Compute the deterministic SHA-256 chain hash for this event (excluding `entry_hash`).
    pub fn compute_chain_hash(&self) -> Result<String> {
        let mut clone = self.clone();
        clone.entry_hash = None;
        let canonical = serde_json::to_vec(&clone)?;
        let mut hasher = Sha256::new();
        hasher.update(AUDIT_CHAIN_DOMAIN.as_bytes());
        hasher.update(&canonical);
        let digest = hasher.finalize();
        Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
    }
}

/// Structured verification report returned by [`verify_audit_log`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditVerifyReport {
    pub path: PathBuf,
    pub total_entries: u64,
    pub chained_entries: u64,
    pub legacy_unchained_entries: u64,
    pub valid: bool,
    pub first_error: Option<String>,
    pub head_hash: Option<String>,
}

/// Verify the cryptographic SHA-256 hash chain of an `audit.jsonl` file.
///
/// Legacy unchained entries at the start of an older log are tolerated, but once the
/// hash chain begins every subsequent line must have strictly monotonic `seq`, matching
/// `prev_hash`, and an exact recomputed `entry_hash`. Any JSON corruption or 1-byte
/// modification fails verification immediately.
pub fn verify_audit_log(path: &Path) -> Result<AuditVerifyReport> {
    let file = File::open(path)
        .with_context(|| format!("Failed to open audit log at {}", path.display()))?;
    let reader = BufReader::new(file);

    let mut total_entries = 0u64;
    let mut chained_entries = 0u64;
    let mut legacy_unchained_entries = 0u64;
    let mut expected_prev: Option<String> = None;
    let mut expected_seq: u64 = 0;
    let mut head_hash: Option<String> = None;

    for (idx, line_res) in reader.lines().enumerate() {
        let line_no = idx + 1;
        let line = line_res.with_context(|| format!("Failed reading audit log line {line_no}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        total_entries += 1;

        let ev: AuditEvent = match serde_json::from_str(trimmed) {
            Ok(ev) => ev,
            Err(err) => {
                return Ok(AuditVerifyReport {
                    path: path.to_path_buf(),
                    total_entries,
                    chained_entries,
                    legacy_unchained_entries,
                    valid: false,
                    first_error: Some(format!("line {line_no}: malformed JSON ({err})")),
                    head_hash,
                });
            }
        };

        let has_chain = ev.seq.is_some() || ev.prev_hash.is_some() || ev.entry_hash.is_some();
        if !has_chain {
            if chained_entries > 0 {
                return Ok(AuditVerifyReport {
                    path: path.to_path_buf(),
                    total_entries,
                    chained_entries,
                    legacy_unchained_entries,
                    valid: false,
                    first_error: Some(format!(
                        "line {line_no}: unchained entry appeared after hash chain started"
                    )),
                    head_hash,
                });
            }
            legacy_unchained_entries += 1;
            continue;
        }

        let (Some(seq), Some(prev_hash), Some(stored_hash)) =
            (ev.seq, ev.prev_hash.as_deref(), ev.entry_hash.as_deref())
        else {
            return Ok(AuditVerifyReport {
                path: path.to_path_buf(),
                total_entries,
                chained_entries,
                legacy_unchained_entries,
                valid: false,
                first_error: Some(format!(
                    "line {line_no}: incomplete hash chain metadata (seq/prev_hash/entry_hash)"
                )),
                head_hash,
            });
        };

        let expected_next_seq = if chained_entries == 0 {
            1
        } else {
            expected_seq + 1
        };
        if seq != expected_next_seq {
            return Ok(AuditVerifyReport {
                path: path.to_path_buf(),
                total_entries,
                chained_entries,
                legacy_unchained_entries,
                valid: false,
                first_error: Some(format!(
                    "line {line_no}: sequence gap/mismatch (expected seq {expected_next_seq}, got {seq})"
                )),
                head_hash,
            });
        }

        let want_prev = expected_prev.as_deref().unwrap_or(GENESIS_AUDIT_HASH);
        if prev_hash != want_prev {
            return Ok(AuditVerifyReport {
                path: path.to_path_buf(),
                total_entries,
                chained_entries,
                legacy_unchained_entries,
                valid: false,
                first_error: Some(format!(
                    "line {line_no}: prev_hash mismatch (expected {want_prev}, got {prev_hash})"
                )),
                head_hash,
            });
        }

        let recomputed = ev.compute_chain_hash()?;
        if stored_hash != recomputed {
            return Ok(AuditVerifyReport {
                path: path.to_path_buf(),
                total_entries,
                chained_entries,
                legacy_unchained_entries,
                valid: false,
                first_error: Some(format!(
                    "line {line_no}: entry_hash tampering detected (expected {recomputed}, got {stored_hash})"
                )),
                head_hash,
            });
        }

        chained_entries += 1;
        expected_seq = seq;
        expected_prev = Some(recomputed.clone());
        head_hash = Some(recomputed);
    }

    Ok(AuditVerifyReport {
        path: path.to_path_buf(),
        total_entries,
        chained_entries,
        legacy_unchained_entries,
        valid: true,
        first_error: None,
        head_hash,
    })
}

/// Read the last `limit` parsed [`AuditEvent`] records from `path`.
pub fn tail_audit_log(path: &Path, limit: usize) -> Result<Vec<AuditEvent>> {
    let file = File::open(path)
        .with_context(|| format!("Failed to open audit log at {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut ring = std::collections::VecDeque::with_capacity(limit.max(1));
    for line in reader.lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(ev) = serde_json::from_str::<AuditEvent>(trimmed) {
            if limit > 0 {
                if ring.len() == limit {
                    ring.pop_front();
                }
                ring.push_back(ev);
            }
        }
    }
    Ok(ring.into_iter().collect())
}

/// Aggregated counters derived from recorded `AuditEvent` entries.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditStats {
    pub requests_total: u64,
    pub dlp_hits_total: u64,
    pub input_tokens_total: u64,
    pub cached_tokens_total: u64,
    pub output_tokens_total: u64,
    pub blocked_total: u64,
    pub errors_total: u64,
    #[serde(default)]
    pub by_outcome: BTreeMap<String, u64>,
    #[serde(default)]
    pub by_tier: BTreeMap<String, u64>,
    #[serde(default)]
    pub by_client_requests: BTreeMap<String, u64>,
}

impl AuditStats {
    /// Record an `AuditEvent` into these counters.
    pub fn record(&mut self, event: &AuditEvent) {
        self.requests_total = self.requests_total.saturating_add(1);
        self.dlp_hits_total = self
            .dlp_hits_total
            .saturating_add(event.dlp_hits.len() as u64);
        self.input_tokens_total = self.input_tokens_total.saturating_add(event.input_tokens);
        self.cached_tokens_total = self.cached_tokens_total.saturating_add(event.cached_tokens);
        self.output_tokens_total = self.output_tokens_total.saturating_add(event.output_tokens);

        let outcome_lower = event.outcome.to_ascii_lowercase();
        if outcome_lower.contains("block") || outcome_lower.contains("denied") {
            self.blocked_total = self.blocked_total.saturating_add(1);
        }
        if outcome_lower.contains("error") || outcome_lower.contains("fail") {
            self.errors_total = self.errors_total.saturating_add(1);
        }

        if !event.outcome.is_empty() {
            *self.by_outcome.entry(event.outcome.clone()).or_insert(0) += 1;
        }
        if !event.tier.is_empty() {
            *self.by_tier.entry(event.tier.clone()).or_insert(0) += 1;
        }
        let client_id = normalize_client_id(&event.client_id);
        *self.by_client_requests.entry(client_id).or_insert(0) += 1;
    }
}

struct AuditInner {
    stats: AuditStats,
    last_seq: u64,
    last_hash: Option<String>,
    last_file_len: u64,
    file: Option<File>,
}

#[cfg(unix)]
struct AuditFileLock {
    file: File,
}

#[cfg(unix)]
impl AuditFileLock {
    fn acquire(audit_path: &Path) -> Result<Self> {
        use std::os::unix::fs::OpenOptionsExt;
        use std::os::unix::io::AsRawFd;
        let mut os = audit_path.as_os_str().to_os_string();
        os.push(".lock");
        let lock_path = PathBuf::from(os);
        let f = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .mode(0o600)
            .open(&lock_path)
            .with_context(|| {
                format!("Failed to open audit lock file at {}", lock_path.display())
            })?;
        #[allow(deprecated)]
        nix::fcntl::flock(f.as_raw_fd(), nix::fcntl::FlockArg::LockExclusive)
            .map_err(|errno| anyhow::anyhow!("flock failed on audit lock: {errno}"))?;
        Ok(Self { file: f })
    }
}

#[cfg(unix)]
impl Drop for AuditFileLock {
    fn drop(&mut self) {
        use std::os::unix::io::AsRawFd;
        #[allow(deprecated)]
        let _ = nix::fcntl::flock(self.file.as_raw_fd(), nix::fcntl::FlockArg::Unlock);
    }
}

#[cfg(not(unix))]
struct AuditFileLock;

#[cfg(not(unix))]
impl AuditFileLock {
    fn acquire(_audit_path: &Path) -> Result<Self> {
        Ok(Self)
    }
}

fn fast_forward_chain_from_offset(
    path: &Path,
    from_offset: u64,
    stats: &mut AuditStats,
    last_seq: &mut u64,
    last_hash: &mut Option<String>,
) -> u64 {
    use std::io::{Seek, SeekFrom};
    let Ok(mut file) = File::open(path) else {
        return from_offset;
    };
    let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let start = if file_len < from_offset {
        // File was truncated/rotated externally; re-scan from byte 0.
        *last_seq = 0;
        *last_hash = None;
        0
    } else {
        from_offset
    };
    if file_len == start {
        return file_len;
    }
    if file.seek(SeekFrom::Start(start)).is_err() {
        return file_len;
    }
    let reader = BufReader::new(file);
    for line in reader.lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(ev) = serde_json::from_str::<AuditEvent>(trimmed) {
            stats.record(&ev);
            if let (Some(seq), Some(hash)) = (ev.seq, ev.entry_hash) {
                *last_seq = seq;
                *last_hash = Some(hash);
            }
        }
    }
    file_len
}

enum AuditSyncMsg {
    Dirty,
    Flush(std::sync::mpsc::SyncSender<()>),
    Shutdown,
}

struct AuditSyncWorker {
    tx: Mutex<std::sync::mpsc::SyncSender<AuditSyncMsg>>,
    handle: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl AuditSyncWorker {
    fn spawn(inner: Arc<Mutex<AuditInner>>) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel::<AuditSyncMsg>(64);
        let handle = std::thread::Builder::new()
            .name("fylgia-audit-sync".to_string())
            .spawn(move || {
                let mut dirty = false;
                loop {
                    let msg = if dirty {
                        match rx.recv_timeout(Duration::from_millis(50)) {
                            Ok(m) => Some(m),
                            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                                Self::sync_now(&inner);
                                dirty = false;
                                None
                            }
                            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    } else {
                        match rx.recv() {
                            Ok(m) => Some(m),
                            Err(_) => break,
                        }
                    };
                    if let Some(m) = msg {
                        match m {
                            AuditSyncMsg::Dirty => {
                                dirty = true;
                            }
                            AuditSyncMsg::Flush(ack) => {
                                Self::sync_now(&inner);
                                dirty = false;
                                let _ = ack.send(());
                            }
                            AuditSyncMsg::Shutdown => {
                                if dirty {
                                    Self::sync_now(&inner);
                                }
                                break;
                            }
                        }
                    }
                }
            })
            .ok();
        Self {
            tx: Mutex::new(tx),
            handle: Mutex::new(handle),
        }
    }

    fn sync_now(inner: &Arc<Mutex<AuditInner>>) {
        let dup_file = {
            let guard = inner.lock().unwrap_or_else(|p| p.into_inner());
            guard.file.as_ref().and_then(|f| f.try_clone().ok())
        };
        if let Some(f) = dup_file {
            let _ = f.sync_data();
        }
    }

    fn mark_dirty(&self) {
        if let Ok(tx) = self.tx.lock() {
            let _ = tx.try_send(AuditSyncMsg::Dirty);
        }
    }

    fn flush(&self) {
        let (ack_tx, ack_rx) = std::sync::mpsc::sync_channel(1);
        let sent = self
            .tx
            .lock()
            .map(|tx| tx.send(AuditSyncMsg::Flush(ack_tx)).is_ok())
            .unwrap_or(false);
        if sent {
            let _ = ack_rx.recv_timeout(Duration::from_secs(5));
        }
    }
}

impl Drop for AuditSyncWorker {
    fn drop(&mut self) {
        if let Ok(tx) = self.tx.lock() {
            let _ = tx.try_send(AuditSyncMsg::Shutdown);
        }
        if let Ok(mut guard) = self.handle.lock() {
            if let Some(h) = guard.take() {
                let _ = h.join();
            }
        }
    }
}

/// Thread-safe, append-only JSONL governance audit logger with `0600` permissions,
/// tamper-evident SHA-256 hash chaining, and debounced background `sync_data()` batching.
#[derive(Clone)]
pub struct AuditLogger {
    path: Option<PathBuf>,
    inner: Arc<Mutex<AuditInner>>,
    sync_worker: Option<Arc<AuditSyncWorker>>,
    shipper: Option<Arc<crate::proxy::gateway::AuditShipper>>,
    otlp: Option<Arc<OtlpExporter>>,
}

impl AuditLogger {
    /// Open or create an append-only JSONL audit log at `path`, enforcing `0600`
    /// file permissions on Unix and seeding `AuditStats` and chain head from existing lines.
    pub fn new(path: PathBuf) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("Failed to create audit log directory {}", parent.display())
                })?;
            }
        }

        // Ensure file exists with strict 0600 permissions before reading/appending.
        let append_file = open_append_0600(&path)?;

        let mut stats = AuditStats::default();
        let mut last_seq = 0u64;
        let mut last_hash = None;
        let last_file_len =
            fast_forward_chain_from_offset(&path, 0, &mut stats, &mut last_seq, &mut last_hash);

        let inner = Arc::new(Mutex::new(AuditInner {
            stats,
            last_seq,
            last_hash,
            last_file_len,
            file: Some(append_file),
        }));
        let sync_worker = Some(Arc::new(AuditSyncWorker::spawn(Arc::clone(&inner))));

        Ok(Self {
            path: Some(path),
            inner,
            sync_worker,
            shipper: None,
            otlp: None,
        })
    }

    /// Create an in-memory audit logger (no disk persistence, for tests).
    pub fn in_memory() -> Self {
        Self {
            path: None,
            inner: Arc::new(Mutex::new(AuditInner {
                stats: AuditStats::default(),
                last_seq: 0,
                last_hash: None,
                last_file_len: 0,
                file: None,
            })),
            sync_worker: None,
            shipper: None,
            otlp: None,
        }
    }

    /// Force an immediate `sync_data()` flush of all written audit lines to durable storage.
    #[allow(dead_code)]
    pub fn flush(&self) {
        if let Some(worker) = &self.sync_worker {
            worker.flush();
        }
    }

    /// Attach an optional non-blocking [`crate::proxy::gateway::AuditShipper`].
    pub fn with_audit_shipper(mut self, shipper: crate::proxy::gateway::AuditShipper) -> Self {
        self.shipper = Some(Arc::new(shipper));
        self
    }

    /// Attach an optional non-blocking [`OtlpExporter`] for shipping redacted audit logs.
    pub fn with_otlp_exporter(mut self, exporter: OtlpExporter) -> Self {
        self.otlp = Some(Arc::new(exporter));
        self
    }

    /// Path to the JSONL audit log file, if file-backed.
    #[allow(dead_code)]
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Snapshot of current aggregated audit statistics.
    pub fn stats(&self) -> AuditStats {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .stats
            .clone()
    }

    /// Sanitize, chain with SHA-256 (`seq`/`prev_hash`/`entry_hash`), append to JSONL
    /// (immediately visible in OS page cache with debounced background `sync_data()`),
    /// and record stats.
    pub fn log(&self, event: AuditEvent) -> Result<AuditEvent> {
        let mut clean = event.sanitized();

        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        // Acquire cross-process flock (when file-backed) and fast-forward if another
        // Fylgia process (e.g. `fylgia mcp-proxy` or `fylgia mcp-server`) appended entries.
        let _file_lock = if let Some(path) = &self.path {
            let lock = AuditFileLock::acquire(path)?;
            let disk_len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
            if disk_len != inner.last_file_len {
                let offset = inner.last_file_len;
                let mut stats = std::mem::take(&mut inner.stats);
                let mut seq = inner.last_seq;
                let mut hash = inner.last_hash.take();
                let new_len =
                    fast_forward_chain_from_offset(path, offset, &mut stats, &mut seq, &mut hash);
                inner.stats = stats;
                inner.last_seq = seq;
                inner.last_hash = hash;
                inner.last_file_len = new_len;
            }
            Some(lock)
        } else {
            None
        };

        let next_seq = inner.last_seq.saturating_add(1);
        let prev_hash = inner
            .last_hash
            .clone()
            .unwrap_or_else(|| GENESIS_AUDIT_HASH.to_string());
        clean.seq = Some(next_seq);
        clean.prev_hash = Some(prev_hash);
        let entry_hash = clean.compute_chain_hash()?;
        clean.entry_hash = Some(entry_hash.clone());
        let line = serde_json::to_string(&clean)?;

        if let Some(path) = &self.path {
            if inner.file.is_none() || !path.exists() {
                inner.file = Some(open_append_0600(path)?);
            }
            if let Some(ref mut file) = inner.file {
                if let Err(err) = writeln!(file, "{line}") {
                    // Reopen once on transient handle error/rotation.
                    let mut reopened = open_append_0600(path)?;
                    writeln!(reopened, "{line}").with_context(|| {
                        format!(
                            "Failed writing audit log to {} (initial error: {err})",
                            path.display()
                        )
                    })?;
                    inner.file = Some(reopened);
                }
            }
            inner.last_file_len = std::fs::metadata(path)
                .map(|m| m.len())
                .unwrap_or(inner.last_file_len + (line.len() as u64) + 1);
        }

        inner.last_seq = next_seq;
        inner.last_hash = Some(entry_hash);
        inner.stats.record(&clean);
        drop(_file_lock);
        drop(inner);

        if let Some(worker) = &self.sync_worker {
            worker.mark_dirty();
        }

        if let Some(shipper) = &self.shipper {
            let _ = shipper.enqueue(clean.clone());
        }
        if let Some(exporter) = &self.otlp {
            if exporter.is_enabled() {
                if let Ok(handle) = tokio::runtime::Handle::try_current() {
                    let exp = Arc::clone(exporter);
                    let ev = clean.clone();
                    handle.spawn(async move {
                        let _ = exp.export_audit_events(&[ev]).await;
                    });
                }
            }
        }
        Ok(clean)
    }

    /// Async wrapper for `log` that offloads blocking file I/O to `spawn_blocking`.
    pub async fn log_async(&self, event: AuditEvent) -> Result<AuditEvent> {
        if self.path.is_none() {
            return self.log(event);
        }
        let logger = self.clone();
        tokio::task::spawn_blocking(move || logger.log(event)).await?
    }
}

fn open_append_0600(path: &Path) -> Result<File> {
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts
        .open(path)
        .with_context(|| format!("Failed to open audit log at {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))
            .with_context(|| format!("Failed to set 0600 permissions on {}", path.display()))?;
    }
    Ok(file)
}

fn escape_prom_label(val: &str) -> String {
    let mut out = String::with_capacity(val.len());
    for ch in val.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out
}

/// Render current spend governance and audit metrics in Prometheus text exposition format (0.0.4).
pub fn render_prometheus(report: &SpendReport, stats: &AuditStats) -> String {
    let mut out = String::with_capacity(1024);

    out.push_str("# HELP mycel_spend_daily_usd Cloud spend accumulated in the current UTC day.\n");
    out.push_str("# TYPE mycel_spend_daily_usd gauge\n");
    out.push_str(&format!(
        "mycel_spend_daily_usd {:.6}\n",
        report.spent_today_usd
    ));

    out.push_str(
        "# HELP mycel_spend_monthly_usd Cloud spend accumulated in the current UTC month.\n",
    );
    out.push_str("# TYPE mycel_spend_monthly_usd gauge\n");
    out.push_str(&format!(
        "mycel_spend_monthly_usd {:.6}\n",
        report.spent_month_usd
    ));

    out.push_str(
        "# HELP mycel_spend_monthly_ceiling_usd Configured monthly cloud spend ceiling in USD (0 = unlimited).\n",
    );
    out.push_str("# TYPE mycel_spend_monthly_ceiling_usd gauge\n");
    out.push_str(&format!(
        "mycel_spend_monthly_ceiling_usd {:.6}\n",
        report.monthly_budget_usd
    ));

    out.push_str("# HELP mycel_requests_total Total governed inference requests audited.\n");
    out.push_str("# TYPE mycel_requests_total counter\n");
    out.push_str(&format!("mycel_requests_total {}\n", stats.requests_total));

    out.push_str("# HELP mycel_dlp_hits_total Total outbound DLP rule hits detected.\n");
    out.push_str("# TYPE mycel_dlp_hits_total counter\n");
    out.push_str(&format!("mycel_dlp_hits_total {}\n", stats.dlp_hits_total));

    out.push_str("# HELP mycel_tokens_total Total LLM tokens processed by token type.\n");
    out.push_str("# TYPE mycel_tokens_total counter\n");
    out.push_str(&format!(
        "mycel_tokens_total{{type=\"input\"}} {}\n",
        stats.input_tokens_total
    ));
    out.push_str(&format!(
        "mycel_tokens_total{{type=\"cached\"}} {}\n",
        stats.cached_tokens_total
    ));
    out.push_str(&format!(
        "mycel_tokens_total{{type=\"output\"}} {}\n",
        stats.output_tokens_total
    ));

    if !report.by_client.is_empty() {
        out.push_str(
            "# HELP mycel_client_spend_usd Accumulated USD spend per client in the current UTC month.\n",
        );
        out.push_str("# TYPE mycel_client_spend_usd gauge\n");
        for (client_id, summary) in &report.by_client {
            out.push_str(&format!(
                "mycel_client_spend_usd{{client=\"{}\"}} {:.6}\n",
                escape_prom_label(client_id),
                summary.cost_usd
            ));
        }

        out.push_str(
            "# HELP mycel_client_requests_total Total requests per client in the current UTC month.\n",
        );
        out.push_str("# TYPE mycel_client_requests_total counter\n");
        for (client_id, summary) in &report.by_client {
            out.push_str(&format!(
                "mycel_client_requests_total{{client=\"{}\"}} {}\n",
                escape_prom_label(client_id),
                summary.requests
            ));
        }
    }

    out
}

#[allow(dead_code)]
fn default_service_name() -> String {
    "mycel-runtime".to_string()
}

#[allow(dead_code)]
fn default_otlp_timeout_ms() -> u64 {
    5000
}

/// Optional OTLP/HTTP JSON exporter configuration (disabled by default).
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OtlpConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub endpoint: String,
    #[serde(default = "default_service_name")]
    pub service_name: String,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    #[serde(default = "default_otlp_timeout_ms")]
    pub timeout_ms: u64,
}

impl Default for OtlpConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            endpoint: String::new(),
            service_name: default_service_name(),
            headers: BTreeMap::new(),
            timeout_ms: default_otlp_timeout_ms(),
        }
    }
}

/// Optional, disabled-by-default OTLP/HTTP JSON telemetry exporter backed by `reqwest`.
#[allow(dead_code)]
#[derive(Clone)]
pub struct OtlpExporter {
    config: OtlpConfig,
    client: reqwest::Client,
}

#[allow(dead_code)]
impl OtlpExporter {
    /// Construct an OTLP exporter from `config`.
    pub fn new(config: OtlpConfig) -> Result<Self> {
        let timeout = Duration::from_millis(config.timeout_ms.max(100));
        let client = reqwest::Client::builder()
            .timeout(timeout)
            .build()
            .context("Failed to build OTLP reqwest client")?;
        Ok(Self { config, client })
    }

    /// Construct a disabled exporter (zero network activity).
    pub fn disabled() -> Self {
        Self {
            config: OtlpConfig::default(),
            client: reqwest::Client::new(),
        }
    }

    /// Whether OTLP export is enabled and configured with a non-empty endpoint.
    pub fn is_enabled(&self) -> bool {
        self.config.enabled && !self.config.endpoint.trim().is_empty()
    }

    fn signal_url(&self, signal_path: &str) -> String {
        let base = self.config.endpoint.trim().trim_end_matches('/');
        if base.ends_with(signal_path) {
            base.to_string()
        } else {
            format!("{base}{signal_path}")
        }
    }

    /// Build an OTLP/HTTP JSON `ExportMetricsServiceRequest` payload.
    pub fn build_metrics_payload(
        &self,
        report: &SpendReport,
        stats: &AuditStats,
    ) -> serde_json::Value {
        let time_ns = Utc::now()
            .timestamp_nanos_opt()
            .unwrap_or_default()
            .to_string();

        let token_dp = |token_type: &str, count: u64| {
            serde_json::json!({
                "asInt": count.to_string(),
                "timeUnixNano": time_ns,
                "attributes": [
                    { "key": "type", "value": { "stringValue": token_type } }
                ]
            })
        };

        serde_json::json!({
            "resourceMetrics": [{
                "resource": {
                    "attributes": [
                        {
                            "key": "service.name",
                            "value": { "stringValue": self.config.service_name }
                        }
                    ]
                },
                "scopeMetrics": [{
                    "scope": { "name": "mycel.audit", "version": env!("CARGO_PKG_VERSION") },
                    "metrics": [
                        {
                            "name": "mycel.spend.daily.usd",
                            "unit": "USD",
                            "gauge": {
                                "dataPoints": [{
                                    "asDouble": report.spent_today_usd,
                                    "timeUnixNano": time_ns
                                }]
                            }
                        },
                        {
                            "name": "mycel.spend.monthly.usd",
                            "unit": "USD",
                            "gauge": {
                                "dataPoints": [{
                                    "asDouble": report.spent_month_usd,
                                    "timeUnixNano": time_ns
                                }]
                            }
                        },
                        {
                            "name": "mycel.requests.total",
                            "unit": "1",
                            "sum": {
                                "aggregationTemporality": 2,
                                "isMonotonic": true,
                                "dataPoints": [{
                                    "asInt": stats.requests_total.to_string(),
                                    "timeUnixNano": time_ns
                                }]
                            }
                        },
                        {
                            "name": "mycel.dlp.hits.total",
                            "unit": "1",
                            "sum": {
                                "aggregationTemporality": 2,
                                "isMonotonic": true,
                                "dataPoints": [{
                                    "asInt": stats.dlp_hits_total.to_string(),
                                    "timeUnixNano": time_ns
                                }]
                            }
                        },
                        {
                            "name": "mycel.tokens.total",
                            "unit": "1",
                            "sum": {
                                "aggregationTemporality": 2,
                                "isMonotonic": true,
                                "dataPoints": [
                                    token_dp("input", stats.input_tokens_total),
                                    token_dp("cached", stats.cached_tokens_total),
                                    token_dp("output", stats.output_tokens_total)
                                ]
                            }
                        }
                    ]
                }]
            }]
        })
    }

    /// Build an OTLP/HTTP JSON `ExportLogsServiceRequest` payload from sanitized audit events.
    pub fn build_logs_payload(&self, events: &[AuditEvent]) -> serde_json::Value {
        let log_records: Vec<serde_json::Value> = events
            .iter()
            .map(|ev| {
                let clean = ev.clone().sanitized();
                let time_ns = chrono::DateTime::parse_from_rfc3339(&clean.timestamp_utc)
                    .ok()
                    .and_then(|dt| dt.timestamp_nanos_opt())
                    .unwrap_or_else(|| Utc::now().timestamp_nanos_opt().unwrap_or_default())
                    .to_string();
                let body = serde_json::to_string(&clean).unwrap_or_default();
                serde_json::json!({
                    "timeUnixNano": time_ns,
                    "severityText": "INFO",
                    "body": { "stringValue": body },
                    "attributes": [
                        { "key": "mycel.event_type", "value": { "stringValue": clean.event_type } },
                        { "key": "mycel.client_id", "value": { "stringValue": clean.client_id } },
                        { "key": "mycel.tier", "value": { "stringValue": clean.tier } },
                        { "key": "mycel.provider", "value": { "stringValue": clean.provider } },
                        { "key": "mycel.model", "value": { "stringValue": clean.model } },
                        { "key": "mycel.outcome", "value": { "stringValue": clean.outcome } },
                        { "key": "mycel.cost_usd", "value": { "doubleValue": clean.cost_usd } }
                    ]
                })
            })
            .collect();

        serde_json::json!({
            "resourceLogs": [{
                "resource": {
                    "attributes": [
                        {
                            "key": "service.name",
                            "value": { "stringValue": self.config.service_name }
                        }
                    ]
                },
                "scopeLogs": [{
                    "scope": { "name": "mycel.audit", "version": env!("CARGO_PKG_VERSION") },
                    "logRecords": log_records
                }]
            }]
        })
    }

    async fn post_json(&self, url: &str, payload: &serde_json::Value) -> Result<()> {
        let mut req = self.client.post(url).json(payload);
        for (k, v) in &self.config.headers {
            req = req.header(k, v);
        }
        let resp = req
            .send()
            .await
            .with_context(|| format!("OTLP HTTP request failed for {url}"))?;
        if !resp.status().is_success() {
            anyhow::bail!("OTLP endpoint {} returned HTTP {}", url, resp.status());
        }
        Ok(())
    }

    /// Export spend & audit metrics via OTLP/HTTP JSON. Returns `Ok(false)` when disabled.
    pub async fn export_metrics(&self, report: &SpendReport, stats: &AuditStats) -> Result<bool> {
        if !self.is_enabled() {
            return Ok(false);
        }
        let url = self.signal_url("/v1/metrics");
        let payload = self.build_metrics_payload(report, stats);
        self.post_json(&url, &payload).await?;
        Ok(true)
    }

    /// Export sanitized audit events via OTLP/HTTP JSON. Returns `Ok(false)` when disabled or empty.
    pub async fn export_audit_events(&self, events: &[AuditEvent]) -> Result<bool> {
        if !self.is_enabled() || events.is_empty() {
            return Ok(false);
        }
        let url = self.signal_url("/v1/logs");
        let payload = self.build_logs_payload(events);
        self.post_json(&url, &payload).await?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::spend::{BudgetPacingState, ClientSpendSummary, SpendReportData};
    use std::collections::HashMap;
    use uuid::Uuid;

    fn sample_report() -> SpendReport {
        let mut by_client = BTreeMap::new();
        by_client.insert(
            "default".to_string(),
            ClientSpendSummary {
                requests: 2,
                input_tokens: 1500,
                cached_tokens: 300,
                output_tokens: 400,
                cost_usd: 0.1234,
            },
        );
        by_client.insert(
            "opencode\"beta\\1".to_string(),
            ClientSpendSummary {
                requests: 5,
                input_tokens: 8000,
                cached_tokens: 2000,
                output_tokens: 1200,
                cost_usd: 1.5,
            },
        );
        SpendReportData {
            date: "2026-04-14".to_string(),
            month: "2026-04".to_string(),
            spent_today_usd: 0.42,
            spent_month_usd: 1.6234,
            monthly_budget_usd: 25.0,
            in_flight_usd: 0.0,
            velocity_5m_usd: 0.1,
            budget_state: BudgetPacingState::Normal,
            soft_target_daily_usd: 5.0,
            effective_target_daily_usd: 5.0,
            hard_ceiling_daily_usd: 10.0,
            active_grants_usd: 0.0,
            consecutive_failures: 0,
            tiers: HashMap::new(),
            by_client,
            estimated_frontier_baseline_usd: 2.0,
            estimated_savings_usd: 1.58,
            fleet_spent_today_usd: 0.42,
            fleet_spent_month_usd: 1.6234,
            by_device: BTreeMap::new(),
            by_model: BTreeMap::new(),
            by_repo: BTreeMap::new(),
        }
    }

    #[test]
    fn test_append_only_jsonl_audit_writing_and_0600_permissions() {
        let dir = std::env::temp_dir().join(format!("mycel-audit-test-{}", Uuid::new_v4()));
        let path = dir.join("audit.jsonl");

        // Pre-create with permissive mode to verify 0600 enforcement on existing files too.
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&path, "").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        }

        let logger = AuditLogger::new(path.clone()).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "expected 0600 perms, got {:o}", mode);
        }

        let mut ev1 = AuditEvent::new("inference", "allowed");
        ev1.client_id = "".to_string(); // should default to "default"
        ev1.tier = "cheap".to_string();
        ev1.provider = "openai".to_string();
        ev1.model = "gpt-4o-mini".to_string();
        ev1.input_tokens = 1200;
        ev1.cached_tokens = 300;
        ev1.output_tokens = 250;
        ev1.cost_usd = 0.0012;
        ev1.dlp_hits = vec!["aws_access_key".to_string()];
        ev1.approval_id = Some("apr-1".to_string());
        logger.log(ev1).unwrap();

        let mut ev2 = AuditEvent::new("dlp_block", "blocked");
        ev2.client_id = "opencode".to_string();
        ev2.tier = "frontier".to_string();
        ev2.provider = "anthropic".to_string();
        ev2.model = "claude-sonnet-4".to_string();
        ev2.dlp_hits = vec!["openai_key".to_string(), "pem_private_key".to_string()];
        logger.log(ev2).unwrap();

        // Reopen logger on same file: must append without truncating and restore stats.
        let logger2 = AuditLogger::new(path.clone()).unwrap();
        let mut ev3 = AuditEvent::new("inference", "allowed");
        ev3.client_id = "pi".to_string();
        ev3.input_tokens = 100;
        ev3.output_tokens = 50;
        logger2.log(ev3).unwrap();

        let content = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 3, "expected 3 append-only JSONL lines");

        let parsed1: AuditEvent = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(parsed1.client_id, "default");
        assert!(!parsed1.timestamp_utc.is_empty());
        assert_eq!(parsed1.dlp_hits, vec!["aws_access_key"]);
        assert_eq!(parsed1.approval_id.as_deref(), Some("apr-1"));

        let stats = logger2.stats();
        assert_eq!(stats.requests_total, 3);
        assert_eq!(stats.dlp_hits_total, 3);
        assert_eq!(stats.input_tokens_total, 1300);
        assert_eq!(stats.cached_tokens_total, 300);
        assert_eq!(stats.output_tokens_total, 300);
        assert_eq!(stats.blocked_total, 1);
        assert_eq!(stats.by_client_requests.get("default"), Some(&1));
        assert_eq!(stats.by_client_requests.get("opencode"), Some(&1));
        assert_eq!(stats.by_client_requests.get("pi"), Some(&1));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_audit_redacts_secret_values_never_persisted() {
        let dir = std::env::temp_dir().join(format!("mycel-audit-redact-{}", Uuid::new_v4()));
        let path = dir.join("audit.jsonl");
        let logger = AuditLogger::new(path.clone()).unwrap();

        let mut ev = AuditEvent::new("dlp_block", "blocked secret sk-proj-supersecretkey123456");
        ev.client_id = "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.sig12345678".to_string();
        ev.provider = "AKIAIOSFODNN7EXAMPLE".to_string();
        ev.model = "ghp_1234567890abcdef123456".to_string();
        ev.approval_id = Some("api_key=my_very_secret_value".to_string());
        ev.dlp_hits = vec!["-----BEGIN RSA PRIVATE KEY----- MIIEow".to_string()];

        let logged = logger.log(ev).unwrap();
        let disk = std::fs::read_to_string(&path).unwrap();

        for leaked in [
            "sk-proj-supersecretkey123456",
            "eyJhbGciOiJIUzI1NiJ9",
            "AKIAIOSFODNN7EXAMPLE",
            "ghp_1234567890abcdef123456",
            "my_very_secret_value",
            "BEGIN RSA PRIVATE KEY",
        ] {
            assert!(
                !disk.contains(leaked),
                "secret {leaked} leaked to audit log: {disk}"
            );
        }
        assert!(logged.outcome.contains("[REDACTED]"));
        assert_eq!(logged.provider, "[REDACTED]");
        assert_eq!(logged.model, "[REDACTED]");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_prometheus_metric_rendering() {
        let report = sample_report();
        let stats = AuditStats {
            requests_total: 7,
            dlp_hits_total: 3,
            input_tokens_total: 9500,
            cached_tokens_total: 2300,
            output_tokens_total: 1600,
            blocked_total: 1,
            errors_total: 0,
            ..Default::default()
        };

        let prom = render_prometheus(&report, &stats);

        assert!(
            prom.contains("# TYPE mycel_spend_daily_usd gauge\nmycel_spend_daily_usd 0.420000\n")
        );
        assert!(prom
            .contains("# TYPE mycel_spend_monthly_usd gauge\nmycel_spend_monthly_usd 1.623400\n"));
        assert!(prom.contains(
            "# TYPE mycel_spend_monthly_ceiling_usd gauge\nmycel_spend_monthly_ceiling_usd 25.000000\n"
        ));
        assert!(prom.contains("# TYPE mycel_requests_total counter\nmycel_requests_total 7\n"));
        assert!(prom.contains("# TYPE mycel_dlp_hits_total counter\nmycel_dlp_hits_total 3\n"));
        assert!(prom.contains("# TYPE mycel_tokens_total counter\n"));
        assert!(prom.contains("mycel_tokens_total{type=\"input\"} 9500\n"));
        assert!(prom.contains("mycel_tokens_total{type=\"cached\"} 2300\n"));
        assert!(prom.contains("mycel_tokens_total{type=\"output\"} 1600\n"));
        assert!(prom.contains("mycel_client_spend_usd{client=\"default\"} 0.123400\n"));
        assert!(
            prom.contains("mycel_client_spend_usd{client=\"opencode\\\"beta\\\\1\"} 1.500000\n")
        );
        assert!(prom.contains("mycel_client_requests_total{client=\"default\"} 2\n"));
    }

    #[tokio::test]
    async fn test_otlp_exporter_disabled_by_default_and_posts_when_enabled() {
        let report = sample_report();
        let stats = AuditStats {
            requests_total: 4,
            dlp_hits_total: 1,
            input_tokens_total: 500,
            cached_tokens_total: 100,
            output_tokens_total: 200,
            ..Default::default()
        };

        // Default exporter must be disabled and perform zero network I/O.
        let default_exporter = OtlpExporter::disabled();
        assert!(!default_exporter.is_enabled());
        assert!(!default_exporter
            .export_metrics(&report, &stats)
            .await
            .unwrap());
        assert!(!default_exporter
            .export_audit_events(&[AuditEvent::new("inference", "allowed")])
            .await
            .unwrap());

        // Enabled exporter posts valid OTLP JSON payloads to /v1/metrics and /v1/logs.
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let mut captured = Vec::new();
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                let mut expected_total: Option<usize> = None;
                loop {
                    let n = sock.read(&mut buf).await.unwrap();
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&buf[..n]);
                    if expected_total.is_none() {
                        if let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            let hdr_str = String::from_utf8_lossy(&raw[..hdr_end]);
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
                            expected_total = Some(hdr_end + 4 + content_len);
                        }
                    }
                    if let Some(total) = expected_total {
                        if raw.len() >= total {
                            break;
                        }
                    }
                }
                captured.push(String::from_utf8_lossy(&raw).to_string());
                sock.write_all(
                    b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 2\r\n\r\n{}",
                )
                .await
                .unwrap();
                let _ = sock.shutdown().await;
            }
            captured
        });

        let exporter = OtlpExporter::new(OtlpConfig {
            enabled: true,
            endpoint: format!("http://{addr}"),
            service_name: "mycel-test".to_string(),
            ..Default::default()
        })
        .unwrap();
        assert!(exporter.is_enabled());
        assert!(exporter.export_metrics(&report, &stats).await.unwrap());

        let mut ev = AuditEvent::new("inference", "allowed");
        ev.client_id = "pi".to_string();
        assert!(exporter.export_audit_events(&[ev]).await.unwrap());

        let requests = server.await.unwrap();
        assert!(requests[0].starts_with("POST /v1/metrics "));
        assert!(requests[0].contains("mycel.spend.monthly.usd"));
        assert!(requests[1].starts_with("POST /v1/logs "));
        assert!(requests[1].contains("mycel.event_type"));
    }

    #[test]
    fn test_sprint2_audit_hash_chain_verify_and_single_byte_tamper_detection() {
        let dir = std::env::temp_dir().join(format!("fylgia-s2-audit-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("audit.jsonl");

        let logger1 = AuditLogger::new(path.clone()).unwrap();
        let mut e1 = AuditEvent::new("proxy_chat_completions", "allowed");
        e1.client_id = "pi".to_string();
        e1.cost_usd = 0.01;
        let logged1 = logger1.log(e1).unwrap();
        assert_eq!(logged1.seq, Some(1));
        assert_eq!(logged1.prev_hash.as_deref(), Some(GENESIS_AUDIT_HASH));
        assert!(logged1.entry_hash.is_some());

        let mut e2 = AuditEvent::new("tool_firewall_block", "blocked");
        e2.client_id = "claude-code".to_string();
        e2.detail = Some("tool=bash rule=destructive_rm_rf".to_string());
        logger1.log(e2).unwrap();

        // Reload in a fresh AuditLogger (simulating daemon restart) and append entries 3 & 4.
        let logger2 = AuditLogger::new(path.clone()).unwrap();
        logger2
            .log(AuditEvent::new("spend_approval", "approved"))
            .unwrap();
        logger2
            .log(AuditEvent::new("semantic_loop_block", "blocked"))
            .unwrap();

        let report = verify_audit_log(&path).unwrap();
        assert!(
            report.valid,
            "clean chain must verify: {:?}",
            report.first_error
        );
        assert_eq!(report.total_entries, 4);
        assert_eq!(report.chained_entries, 4);
        assert_eq!(report.legacy_unchained_entries, 0);
        assert!(report.head_hash.is_some());

        let last2 = tail_audit_log(&path, 2).unwrap();
        assert_eq!(last2.len(), 2);
        assert_eq!(last2[0].seq, Some(3));
        assert_eq!(last2[1].seq, Some(4));

        // Flip 1 character in line 2 (`blocked` -> `allowed`) and verify tamper detection.
        let original = std::fs::read_to_string(&path).unwrap();
        let tampered = original.replacen("\"blocked\"", "\"allowed\"", 1);
        assert_ne!(original, tampered);
        std::fs::write(&path, tampered).unwrap();

        let bad = verify_audit_log(&path).unwrap();
        assert!(!bad.valid, "tampered audit log MUST fail verification");
        assert!(
            bad.first_error
                .as_deref()
                .unwrap_or("")
                .contains("line 2: entry_hash tampering detected"),
            "unexpected error: {:?}",
            bad.first_error
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_sprint4_audit_batched_fsync_and_immediate_chain_visibility() {
        let dir = std::env::temp_dir().join(format!("fylgia-audit-batch-{}", uuid::Uuid::new_v4()));
        let path = dir.join("audit.jsonl");
        let logger = AuditLogger::new(path.clone()).unwrap();

        for i in 0..50u64 {
            let mut ev = AuditEvent::new("proxy_chat_completions", "allowed");
            ev.client_id = format!("agent-{}", i % 4);
            ev.output_tokens = 10 + i;
            logger.log(ev).unwrap();
        }
        // Immediately readable & hash-chain verified even before explicit flush/drop!
        let rep1 = verify_audit_log(&path).unwrap();
        assert!(rep1.valid, "chain failed: {:?}", rep1.first_error);
        assert_eq!(rep1.total_entries, 50);

        logger.flush();
        drop(logger);

        let rep2 = verify_audit_log(&path).unwrap();
        assert!(rep2.valid);
        assert_eq!(rep2.total_entries, 50);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_sprint4_audit_cross_process_two_loggers_preserve_hash_chain() {
        let dir = std::env::temp_dir().join(format!("fylgia-audit-xproc-{}", uuid::Uuid::new_v4()));
        let path = dir.join("audit.jsonl");

        // Simulate daemon process AND `fylgia mcp-proxy` process sharing the exact same audit.jsonl!
        let daemon_logger = AuditLogger::new(path.clone()).unwrap();
        let mcp_logger = AuditLogger::new(path.clone()).unwrap();

        daemon_logger
            .log(AuditEvent::new("proxy_chat_completions", "allowed"))
            .unwrap();
        mcp_logger
            .log(AuditEvent::new("mcp_tool_call", "allowed"))
            .unwrap();
        daemon_logger
            .log(AuditEvent::new("tool_firewall_block", "blocked"))
            .unwrap();
        mcp_logger
            .log(AuditEvent::new("mcp_dlp_block", "blocked"))
            .unwrap();
        daemon_logger
            .log(AuditEvent::new("policy_hot_reload", "allowed"))
            .unwrap();

        let report = verify_audit_log(&path).unwrap();
        assert!(
            report.valid,
            "interleaved multi-logger chain MUST verify: {:?}",
            report.first_error
        );
        assert_eq!(report.total_entries, 5);
        assert_eq!(report.chained_entries, 5);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
