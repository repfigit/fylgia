//! Local-first pure-Rust MemoryService.
//!
//! Stores memories in an append-only/compacted JSONL journal with strict `0600`
//! Unix file permissions, maintains an in-memory tokenized BM25 search index,
//! and scans every write/update through [`DlpScanner`] before persisting to disk.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::RwLock;
use uuid::Uuid;

use crate::policy::dlp::{DlpConfig, DlpRedactionMap, DlpScanner};

const COMPACT_MIN_DEAD_ENTRIES: usize = 64;
const BM25_K1: f64 = 1.5;
const BM25_B: f64 = 0.75;

/// Retention window (in days) for `Forget` tombstones across journal compaction
/// so offline peers cannot resurrect deleted synced memories.
pub const TOMBSTONE_GC_DAYS: i64 = 90;

/// Cross-device replication policy for a stored memory.
///
/// Sovereign-by-default: records remain [`SyncPolicy::DeviceLocal`] unless
/// explicitly opted into [`SyncPolicy::Synced`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum SyncPolicy {
    #[default]
    DeviceLocal,
    Synced,
}

/// Visibility scope for a stored memory.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum MemoryScope {
    #[default]
    Global,
    Workspace(String),
    Project(String),
}

impl MemoryScope {
    /// Parse a scope string (`global`, `workspace:<name>`, or `project:<name>`).
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("global") {
            return Ok(Self::Global);
        }
        if let Some((prefix, value)) = trimmed.split_once(':') {
            let val = value.trim();
            if val.is_empty() {
                return Err(anyhow!(
                    "Invalid memory scope '{}': scope value after ':' cannot be empty",
                    raw
                ));
            }
            if prefix.eq_ignore_ascii_case("workspace") {
                return Ok(Self::Workspace(val.to_string()));
            }
            if prefix.eq_ignore_ascii_case("project") {
                return Ok(Self::Project(val.to_string()));
            }
        }
        Err(anyhow!(
            "Invalid memory scope '{}': expected 'global', 'workspace:<name>', or 'project:<name>'",
            raw
        ))
    }

    /// Parse a [`MemoryScope`] from either a JSON string or tagged object.
    pub fn from_json_value(value: &Value) -> Result<Self> {
        match value {
            Value::String(s) => Self::parse(s),
            Value::Object(_) => serde_json::from_value::<Self>(value.clone())
                .map_err(|e| anyhow!("Invalid memory scope object: {e}")),
            _ => Err(anyhow!(
                "Invalid memory scope: expected string or {{kind, value}} object"
            )),
        }
    }

    /// Canonical string representation (`global`, `workspace:<name>`, `project:<name>`).
    pub fn as_label(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for MemoryScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemoryScope::Global => f.write_str("global"),
            MemoryScope::Workspace(name) => write!(f, "workspace:{name}"),
            MemoryScope::Project(name) => write!(f, "project:{name}"),
        }
    }
}

/// A single persisted memory item. Raw secrets are never stored; DLP-redacted
/// placeholders replace detected secrets prior to persistence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryRecord {
    pub id: String,
    pub content: String,
    #[serde(default)]
    pub scope: MemoryScope,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub source_client: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    #[serde(default)]
    pub dlp_redacted_count: usize,
    #[serde(default)]
    pub sync_policy: SyncPolicy,
    #[serde(default)]
    pub origin_device_id: String,
    #[serde(default)]
    pub hlc_ms: u64,
}

/// Tombstone emitted when a synced memory is deleted via [`MemoryService::forget`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryTombstone {
    pub id: String,
    #[serde(default)]
    pub deleted_at_hlc_ms: u64,
    #[serde(default)]
    pub origin_device_id: String,
    pub deleted_at: String,
}

/// Compact anti-entropy digest advertising `Synced` memory and tombstone
/// versions (`id -> (hlc_ms, origin_device_id, is_tombstone)`).
///
/// `DeviceLocal` records and tombstones are never included.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct MemorySyncDigest {
    #[serde(default)]
    pub device_id: String,
    #[serde(default)]
    pub versions: BTreeMap<String, (u64, String, bool)>,
}

/// Delta payload of missing/newer `Synced` records and tombstones computed for a peer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct MemorySyncDelta {
    #[serde(default)]
    pub upserts: Vec<MemoryRecord>,
    #[serde(default)]
    pub tombstones: Vec<MemoryTombstone>,
}

/// Summary counters returned by [`MemoryService::apply_remote_delta`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct MemoryMergeStats {
    pub upserts_applied: usize,
    pub tombstones_applied: usize,
    pub ignored_stale: usize,
    pub ignored_device_local: usize,
    pub dlp_sanitized_remote: usize,
}

/// Search hit returned by [`MemoryService::search`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemorySearchResult {
    pub record: MemoryRecord,
    pub score: f64,
}

/// Aggregate statistics about the local memory store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct MemoryStats {
    pub total_memories: usize,
    pub by_scope: BTreeMap<String, usize>,
    pub total_tags: usize,
    pub total_dlp_redactions: usize,
    pub store_path: String,
    pub store_bytes: u64,
    pub journal_entries: usize,
    pub indexed_terms: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum JournalEntry {
    Upsert {
        record: MemoryRecord,
    },
    Forget {
        id: String,
        deleted_at: DateTime<Utc>,
        #[serde(default)]
        deleted_at_hlc_ms: u64,
        #[serde(default)]
        origin_device_id: String,
        #[serde(default)]
        sync_policy: SyncPolicy,
    },
}

#[derive(Debug, Clone)]
struct StoredTombstone {
    tombstone: MemoryTombstone,
    deleted_at_utc: DateTime<Utc>,
    sync_policy: SyncPolicy,
}

fn wall_clock_ms() -> u64 {
    let ms = Utc::now().timestamp_millis();
    if ms <= 0 {
        1
    } else {
        ms as u64
    }
}

/// Total order for LWW-Element-Set: `(hlc_ms, is_tombstone, origin_device_id)`.
///
/// Tombstones strictly win over equal-HLC upserts regardless of `origin_device_id`,
/// while strictly higher HLC wins across all operations and `origin_device_id`
/// breaks ties deterministically between concurrent operations of the same kind.
#[inline]
fn crdt_version(hlc_ms: u64, origin_device_id: &str, is_tombstone: bool) -> (u64, bool, &str) {
    (hlc_ms, is_tombstone, origin_device_id)
}

/// Pure-Rust in-memory BM25 inverted index over active memory records.
#[derive(Debug, Default)]
struct Bm25Index {
    doc_terms: HashMap<String, HashMap<String, usize>>,
    doc_lengths: HashMap<String, usize>,
    postings: HashMap<String, HashSet<String>>,
    total_doc_len: usize,
}

impl Bm25Index {
    fn insert(&mut self, record: &MemoryRecord) {
        self.remove(&record.id);

        let mut tf: HashMap<String, usize> = HashMap::new();
        let mut doc_len = 0usize;

        for token in tokenize(&record.content) {
            *tf.entry(token).or_insert(0) += 1;
            doc_len += 1;
        }
        // Weight tags slightly higher (2x term frequency) to reward explicit tag matches.
        for tag in &record.tags {
            for token in tokenize(tag) {
                *tf.entry(token).or_insert(0) += 2;
                doc_len += 2;
            }
        }

        for term in tf.keys() {
            self.postings
                .entry(term.clone())
                .or_default()
                .insert(record.id.clone());
        }

        self.total_doc_len += doc_len;
        self.doc_lengths.insert(record.id.clone(), doc_len);
        self.doc_terms.insert(record.id.clone(), tf);
    }

    fn remove(&mut self, id: &str) {
        if let Some(old_tf) = self.doc_terms.remove(id) {
            for term in old_tf.keys() {
                if let Some(ids) = self.postings.get_mut(term) {
                    ids.remove(id);
                    if ids.is_empty() {
                        self.postings.remove(term);
                    }
                }
            }
        }
        if let Some(old_len) = self.doc_lengths.remove(id) {
            self.total_doc_len = self.total_doc_len.saturating_sub(old_len);
        }
    }

    fn score_all(
        &self,
        query: &str,
        records: &HashMap<String, MemoryRecord>,
        scope_filter: Option<&MemoryScope>,
        limit: usize,
    ) -> Vec<MemorySearchResult> {
        if limit == 0 || records.is_empty() {
            return Vec::new();
        }

        let raw_tokens = tokenize(query);
        if raw_tokens.is_empty() {
            return Vec::new();
        }

        // Deduplicate query terms while preserving deterministic order.
        let mut seen = HashSet::new();
        let mut query_terms = Vec::new();
        for tok in raw_tokens {
            if seen.insert(tok.clone()) {
                query_terms.push(tok);
            }
        }

        let n = self.doc_lengths.len() as f64;
        let avgdl = (self.total_doc_len as f64 / n).max(1.0);

        let mut candidate_scores: HashMap<&str, f64> = HashMap::new();
        for term in &query_terms {
            let Some(posting_ids) = self.postings.get(term) else {
                continue;
            };
            let df = posting_ids.len() as f64;
            // Lucene-style positive BM25 IDF so small corpora never yield negative scores.
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();

            for doc_id in posting_ids {
                let Some(record) = records.get(doc_id) else {
                    continue;
                };
                if let Some(expected_scope) = scope_filter {
                    if &record.scope != expected_scope {
                        continue;
                    }
                }
                let tf = self
                    .doc_terms
                    .get(doc_id)
                    .and_then(|m| m.get(term))
                    .copied()
                    .unwrap_or(0) as f64;
                if tf <= 0.0 {
                    continue;
                }
                let dl = self.doc_lengths.get(doc_id).copied().unwrap_or(0) as f64;
                let denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (dl / avgdl));
                let term_score = idf * ((tf * (BM25_K1 + 1.0)) / denom);
                *candidate_scores.entry(doc_id.as_str()).or_insert(0.0) += term_score;
            }
        }

        // Hybrid retrieval: blend Okapi BM25 lexical scores with pure-Rust character-trigram
        // fuzzy matching (catching typos, camelCase/snake_case splits, and partial symbols)
        // plus a mild recency decay boost so fresher identical lessons rank ahead of stale ones.
        let query_trigrams = char_trigrams(query);
        let now_ms = Utc::now().timestamp_millis();

        if !query_trigrams.is_empty() {
            for (doc_id, record) in records {
                if let Some(expected_scope) = scope_filter {
                    if &record.scope != expected_scope {
                        continue;
                    }
                }
                let doc_text = if record.tags.is_empty() {
                    record.content.clone()
                } else {
                    format!("{} {}", record.content, record.tags.join(" "))
                };
                let sim = trigram_overlap_score(&query_trigrams, &doc_text);
                if sim >= 0.18 {
                    let entry = candidate_scores.entry(doc_id.as_str()).or_insert(0.0);
                    *entry += sim * 0.45;
                }
            }
        }

        let mut results: Vec<MemorySearchResult> = candidate_scores
            .into_iter()
            .filter(|(_, score)| *score > 0.0)
            .filter_map(|(id, score)| {
                records.get(id).cloned().map(|record| {
                    let age_days = ((now_ms.saturating_sub(record.updated_at.timestamp_millis()))
                        .max(0) as f64)
                        / 86_400_000.0;
                    let recency_boost = 1.0 + 0.04 * (-age_days / 30.0).exp();
                    MemorySearchResult {
                        record,
                        score: score * recency_boost,
                    }
                })
            })
            .collect();

        results.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.record.updated_at.cmp(&a.record.updated_at))
                .then_with(|| a.record.id.cmp(&b.record.id))
        });
        results.truncate(limit);
        results
    }

    fn term_count(&self) -> usize {
        self.postings.len()
    }
}

/// Build lowercase character trigrams for pure-Rust fuzzy/hybrid search.
fn char_trigrams(text: &str) -> HashSet<String> {
    let chars: Vec<char> = text
        .chars()
        .flat_map(|c| c.to_lowercase())
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .collect();
    let mut out = HashSet::new();
    if chars.len() < 3 {
        return out;
    }
    for win in chars.windows(3) {
        if win.iter().all(|c| c.is_whitespace()) {
            continue;
        }
        out.insert(win.iter().collect());
    }
    out
}

/// Asymmetric containment + Dice overlap of query trigrams against document text.
fn trigram_overlap_score(query_trigrams: &HashSet<String>, doc_text: &str) -> f64 {
    if query_trigrams.is_empty() {
        return 0.0;
    }
    let doc_trigrams = char_trigrams(doc_text);
    if doc_trigrams.is_empty() {
        return 0.0;
    }
    let hits = query_trigrams
        .iter()
        .filter(|t| doc_trigrams.contains(*t))
        .count();
    if hits == 0 {
        return 0.0;
    }
    let containment = hits as f64 / query_trigrams.len() as f64;
    let dice = (2.0 * hits as f64) / (query_trigrams.len() + doc_trigrams.len()) as f64;
    0.7 * containment + 0.3 * dice
}

/// Tokenize text into lowercase alphanumeric terms.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();

    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                current.push(lc);
            }
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }

    tokens
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileFingerprint {
    len: u64,
    modified_ns: u128,
    ino: u64,
}

fn read_file_fingerprint(path: &Path) -> Option<FileFingerprint> {
    let meta = std::fs::metadata(path).ok()?;
    let modified_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    #[cfg(unix)]
    let ino = {
        use std::os::unix::fs::MetadataExt;
        meta.ino()
    };
    #[cfg(not(unix))]
    let ino = 0u64;
    Some(FileFingerprint {
        len: meta.len(),
        modified_ns,
        ino,
    })
}

fn lock_path_for(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("memory.jsonl");
    path.with_file_name(format!(".{file_name}.lock"))
}

struct StoreFileLock {
    _file: File,
}

impl StoreFileLock {
    fn acquire_exclusive(store_path: &Path) -> Result<Self> {
        let lock_path = lock_path_for(store_path);
        let file = open_append_0600(&lock_path)?;
        #[cfg(unix)]
        {
            use nix::fcntl::{flock, FlockArg};
            use std::os::fd::AsRawFd;
            flock(file.as_raw_fd(), FlockArg::LockExclusive).with_context(|| {
                format!(
                    "Failed to acquire exclusive flock on {}",
                    lock_path.display()
                )
            })?;
        }
        Ok(Self { _file: file })
    }

    fn acquire_shared(store_path: &Path) -> Result<Self> {
        let lock_path = lock_path_for(store_path);
        let file = open_append_0600(&lock_path)?;
        #[cfg(unix)]
        {
            use nix::fcntl::{flock, FlockArg};
            use std::os::fd::AsRawFd;
            flock(file.as_raw_fd(), FlockArg::LockShared).with_context(|| {
                format!("Failed to acquire shared flock on {}", lock_path.display())
            })?;
        }
        Ok(Self { _file: file })
    }
}

#[derive(Debug)]
struct MemoryStoreState {
    path: PathBuf,
    local_device_id: String,
    last_hlc_ms: u64,
    records: HashMap<String, MemoryRecord>,
    tombstones: HashMap<String, StoredTombstone>,
    index: Bm25Index,
    journal_entries: usize,
    file_fingerprint: Option<FileFingerprint>,
}

impl MemoryStoreState {
    fn next_hlc_ms(&mut self) -> u64 {
        let wall = wall_clock_ms();
        let next = wall.max(self.last_hlc_ms.saturating_add(1));
        self.last_hlc_ms = next;
        next
    }

    fn observe_hlc_ms(&mut self, remote_hlc_ms: u64) {
        let wall = wall_clock_ms();
        self.last_hlc_ms = self.last_hlc_ms.max(wall).max(remote_hlc_ms);
    }

    fn current_version(&self, id: &str) -> Option<(u64, bool, &str)> {
        let rec_ver = self
            .records
            .get(id)
            .map(|r| crdt_version(r.hlc_ms, &r.origin_device_id, false));
        let tomb_ver = self.tombstones.get(id).map(|t| {
            crdt_version(
                t.tombstone.deleted_at_hlc_ms,
                &t.tombstone.origin_device_id,
                true,
            )
        });
        match (rec_ver, tomb_ver) {
            (Some(rv), Some(tv)) => Some(rv.max(tv)),
            (Some(rv), None) => Some(rv),
            (None, Some(tv)) => Some(tv),
            (None, None) => None,
        }
    }
}

/// Local-first memory service backed by an append-only/compacted JSONL journal
/// (`0600` Unix permissions), an in-memory BM25 index, and automatic DLP redaction.
#[derive(Clone)]
pub struct MemoryService {
    state: Arc<RwLock<MemoryStoreState>>,
    scanner: DlpScanner,
}

impl MemoryService {
    /// Resolve the default JSONL store path (`FYLGIA_MEMORY_PATH`, `MYCEL_MEMORY_PATH`, or `$XDG_DATA_HOME/fylgia/memory.jsonl`).
    pub fn default_store_path() -> PathBuf {
        for var in ["FYLGIA_MEMORY_PATH", "MYCEL_MEMORY_PATH"] {
            if let Ok(override_path) = std::env::var(var) {
                let trimmed = override_path.trim();
                if !trimmed.is_empty() {
                    return PathBuf::from(trimmed);
                }
            }
        }
        if let Some(data_dir) = dirs::data_dir() {
            let primary = data_dir.join("fylgia").join("memory.jsonl");
            if primary.exists() {
                return primary;
            }
            let legacy = data_dir.join("mycel").join("memory.jsonl");
            if legacy.exists() {
                return legacy;
            }
            return primary;
        }
        let sys_primary = PathBuf::from("/var/lib/fylgia/memory.jsonl");
        if sys_primary.exists() {
            return sys_primary;
        }
        let sys_legacy = PathBuf::from("/var/lib/mycel/memory.jsonl");
        if sys_legacy.exists() {
            return sys_legacy;
        }
        sys_primary
    }

    /// Open (or create) a [`MemoryService`] at `path` using the default [`DlpScanner`].
    pub async fn open(path: impl Into<PathBuf>) -> Result<Self> {
        let dlp_cfg = DlpConfig {
            enabled: true,
            ..DlpConfig::default()
        };
        Self::open_with_scanner(path, DlpScanner::new(dlp_cfg)).await
    }

    /// Open (or create) a [`MemoryService`] at `path` with a custom [`DlpScanner`].
    pub async fn open_with_scanner(path: impl Into<PathBuf>, scanner: DlpScanner) -> Result<Self> {
        Self::open_for_device(path, scanner, "local").await
    }

    /// Open (or create) a [`MemoryService`] at `path` bound to a specific mesh `device_id`.
    #[allow(dead_code)]
    pub async fn open_for_device(
        path: impl Into<PathBuf>,
        scanner: DlpScanner,
        device_id: impl Into<String>,
    ) -> Result<Self> {
        let path = path.into();
        let trimmed = device_id.into().trim().to_string();
        let local_device_id = if trimmed.is_empty() {
            "local".to_string()
        } else {
            trimmed
        };
        let loaded =
            tokio::task::spawn_blocking(move || load_store(&path, local_device_id)).await??;
        Ok(Self {
            state: Arc::new(RwLock::new(loaded)),
            scanner,
        })
    }

    /// Configure the local device identifier used for CRDT origin stamps and digests.
    #[allow(dead_code)]
    pub async fn set_local_device_id(&self, device_id: impl Into<String>) {
        let trimmed = device_id.into().trim().to_string();
        let mut state = self.state.write().await;
        state.local_device_id = if trimmed.is_empty() {
            "local".to_string()
        } else {
            trimmed
        };
    }

    /// Return the configured local device identifier.
    #[allow(dead_code)]
    pub async fn local_device_id(&self) -> String {
        self.state.read().await.local_device_id.clone()
    }

    /// Path to the backing JSONL store.
    #[allow(dead_code)]
    pub async fn store_path(&self) -> PathBuf {
        self.state.read().await.path.clone()
    }

    /// Scan `content`, `tags`, and `source_client` via DLP, persist a new [`MemoryRecord`]
    /// with the sovereign default [`SyncPolicy::DeviceLocal`], and index it in memory.
    pub async fn add(
        &self,
        content: &str,
        scope: MemoryScope,
        tags: Vec<String>,
        source_client: &str,
    ) -> Result<MemoryRecord> {
        self.add_with_policy(content, scope, tags, source_client, SyncPolicy::DeviceLocal)
            .await
    }

    /// Reload in-memory index from disk whenever another process modified or compacted `memory.jsonl`.
    async fn refresh_if_stale(&self) {
        let (path, prev_fp, device_id) = {
            let state = self.state.read().await;
            (
                state.path.clone(),
                state.file_fingerprint,
                state.local_device_id.clone(),
            )
        };
        let cur_fp = read_file_fingerprint(&path);
        if cur_fp == prev_fp {
            return;
        }
        let mut state = self.state.write().await;
        if read_file_fingerprint(&state.path) == state.file_fingerprint {
            return;
        }
        let reload_path = state.path.clone();
        if let Ok(Ok(fresh)) = tokio::task::spawn_blocking(move || {
            let _guard = StoreFileLock::acquire_shared(&reload_path)?;
            load_store(&reload_path, device_id)
        })
        .await
        {
            *state = fresh;
        }
    }

    fn reload_locked_if_changed(state: &mut MemoryStoreState) -> Result<()> {
        let cur_fp = read_file_fingerprint(&state.path);
        if cur_fp != state.file_fingerprint {
            let fresh = load_store(&state.path, state.local_device_id.clone())?;
            *state = fresh;
        }
        Ok(())
    }

    /// Scan `content`, `tags`, and `source_client` via DLP, persist a new [`MemoryRecord`]
    /// with an explicit [`SyncPolicy`], and index it in memory.
    pub async fn add_with_policy(
        &self,
        content: &str,
        scope: MemoryScope,
        tags: Vec<String>,
        source_client: &str,
        sync_policy: SyncPolicy,
    ) -> Result<MemoryRecord> {
        let trimmed_content = content.trim();
        if trimmed_content.is_empty() {
            return Err(anyhow!("Memory content cannot be empty"));
        }

        let (redacted_content, redacted_tags, redacted_client, redaction_count) =
            self.scan_fields(trimmed_content, &tags, source_client);

        let now = Utc::now();
        let mut state = self.state.write().await;
        let path = state.path.clone();
        let _file_lock =
            tokio::task::spawn_blocking(move || StoreFileLock::acquire_exclusive(&path)).await??;
        Self::reload_locked_if_changed(&mut state)?;

        let hlc_ms = state.next_hlc_ms();
        let origin_device_id = state.local_device_id.clone();

        let record = MemoryRecord {
            id: Uuid::new_v4().to_string(),
            content: redacted_content,
            scope,
            tags: redacted_tags,
            source_client: if redacted_client.is_empty() {
                "unknown".to_string()
            } else {
                redacted_client
            },
            created_at: now,
            updated_at: now,
            dlp_redacted_count: redaction_count,
            sync_policy,
            origin_device_id,
            hlc_ms,
        };

        let entry = JournalEntry::Upsert {
            record: record.clone(),
        };

        let path = state.path.clone();
        tokio::task::spawn_blocking(move || append_entry(&path, &entry)).await??;

        state.tombstones.remove(&record.id);
        state.index.insert(&record);
        state.records.insert(record.id.clone(), record.clone());
        state.journal_entries += 1;
        state.file_fingerprint = read_file_fingerprint(&state.path);

        Ok(record)
    }

    /// Update an existing memory record, re-running DLP scanning on any modified text/tags.
    pub async fn update(
        &self,
        id: &str,
        content: Option<&str>,
        scope: Option<MemoryScope>,
        tags: Option<Vec<String>>,
        source_client: Option<&str>,
    ) -> Result<Option<MemoryRecord>> {
        let mut state = self.state.write().await;
        let path = state.path.clone();
        let _file_lock =
            tokio::task::spawn_blocking(move || StoreFileLock::acquire_exclusive(&path)).await??;
        Self::reload_locked_if_changed(&mut state)?;

        let Some(existing) = state.records.get(id).cloned() else {
            return Ok(None);
        };

        let next_content_raw = content.unwrap_or(&existing.content).trim();
        if next_content_raw.is_empty() {
            return Err(anyhow!("Memory content cannot be empty"));
        }
        let next_tags_raw = tags.unwrap_or_else(|| existing.tags.clone());
        let next_client_raw = source_client.unwrap_or(&existing.source_client);

        let (redacted_content, redacted_tags, redacted_client, redaction_count) =
            self.scan_fields(next_content_raw, &next_tags_raw, next_client_raw);

        let hlc_ms = state.next_hlc_ms();
        let origin_device_id = state.local_device_id.clone();

        let updated = MemoryRecord {
            id: existing.id,
            content: redacted_content,
            scope: scope.unwrap_or(existing.scope),
            tags: redacted_tags,
            source_client: if redacted_client.is_empty() {
                "unknown".to_string()
            } else {
                redacted_client
            },
            created_at: existing.created_at,
            updated_at: Utc::now(),
            dlp_redacted_count: redaction_count,
            sync_policy: existing.sync_policy,
            origin_device_id,
            hlc_ms,
        };

        let entry = JournalEntry::Upsert {
            record: updated.clone(),
        };
        let path = state.path.clone();
        tokio::task::spawn_blocking(move || append_entry(&path, &entry)).await??;

        state.index.insert(&updated);
        state.records.insert(updated.id.clone(), updated.clone());
        state.journal_entries += 1;
        state.file_fingerprint = read_file_fingerprint(&state.path);

        Ok(Some(updated))
    }

    /// Update the [`SyncPolicy`] of an existing memory record (`DeviceLocal` <-> `Synced`).
    pub async fn set_sync_policy(
        &self,
        id: &str,
        sync_policy: SyncPolicy,
    ) -> Result<Option<MemoryRecord>> {
        let mut state = self.state.write().await;
        let path = state.path.clone();
        let _file_lock =
            tokio::task::spawn_blocking(move || StoreFileLock::acquire_exclusive(&path)).await??;
        Self::reload_locked_if_changed(&mut state)?;

        let Some(mut record) = state.records.get(id).cloned() else {
            return Ok(None);
        };
        record.sync_policy = sync_policy;
        record.hlc_ms = state.next_hlc_ms();
        record.origin_device_id = state.local_device_id.clone();
        record.updated_at = Utc::now();

        let entry = JournalEntry::Upsert {
            record: record.clone(),
        };
        let path = state.path.clone();
        tokio::task::spawn_blocking(move || append_entry(&path, &entry)).await??;

        state.index.insert(&record);
        state.records.insert(record.id.clone(), record.clone());
        state.journal_entries += 1;
        state.file_fingerprint = read_file_fingerprint(&state.path);
        Ok(Some(record))
    }

    /// Search memories using tokenized BM25 ranking and optional scope filtering.
    pub async fn search(
        &self,
        query: &str,
        scope_filter: Option<&MemoryScope>,
        limit: usize,
    ) -> Vec<MemorySearchResult> {
        self.refresh_if_stale().await;
        let state = self.state.read().await;
        state
            .index
            .score_all(query, &state.records, scope_filter, limit)
    }

    /// Fetch a single memory record by ID.
    pub async fn get(&self, id: &str) -> Option<MemoryRecord> {
        self.refresh_if_stale().await;
        let state = self.state.read().await;
        state.records.get(id).cloned()
    }

    /// List memories ordered newest-first (`updated_at` descending), optionally filtered by scope.
    pub async fn list(
        &self,
        scope_filter: Option<&MemoryScope>,
        limit: usize,
    ) -> Vec<MemoryRecord> {
        if limit == 0 {
            return Vec::new();
        }
        self.refresh_if_stale().await;
        let state = self.state.read().await;
        let mut items: Vec<MemoryRecord> = state
            .records
            .values()
            .filter(|r| scope_filter.is_none_or(|s| &r.scope == s))
            .cloned()
            .collect();
        items.sort_by(|a, b| {
            b.updated_at
                .cmp(&a.updated_at)
                .then_with(|| a.id.cmp(&b.id))
        });
        items.truncate(limit);
        items
    }

    /// Remove a memory by ID, immediately dropping its content, appending a tombstone,
    /// and compacting when stale lines accumulate (retaining `Synced` tombstones for
    /// [`TOMBSTONE_GC_DAYS`] days).
    pub async fn forget(&self, id: &str) -> Result<bool> {
        let mut state = self.state.write().await;
        let path = state.path.clone();
        let _file_lock =
            tokio::task::spawn_blocking(move || StoreFileLock::acquire_exclusive(&path)).await??;
        Self::reload_locked_if_changed(&mut state)?;

        let Some(existing) = state.records.get(id).cloned() else {
            return Ok(false);
        };

        let now = Utc::now();
        let hlc_ms = state.next_hlc_ms();
        let origin_device_id = state.local_device_id.clone();
        let sync_policy = existing.sync_policy;

        let entry = JournalEntry::Forget {
            id: id.to_string(),
            deleted_at: now,
            deleted_at_hlc_ms: hlc_ms,
            origin_device_id: origin_device_id.clone(),
            sync_policy,
        };
        let path = state.path.clone();
        tokio::task::spawn_blocking(move || append_entry(&path, &entry)).await??;

        // Immediately drop record content & BM25 postings.
        drop(existing);
        state.records.remove(id);
        state.index.remove(id);
        state.journal_entries += 1;

        if sync_policy == SyncPolicy::Synced {
            state.tombstones.insert(
                id.to_string(),
                StoredTombstone {
                    tombstone: MemoryTombstone {
                        id: id.to_string(),
                        deleted_at_hlc_ms: hlc_ms,
                        origin_device_id,
                        deleted_at: now.to_rfc3339(),
                    },
                    deleted_at_utc: now,
                    sync_policy: SyncPolicy::Synced,
                },
            );
        }

        let live_entries = state.records.len() + state.tombstones.len();
        let dead_entries = state.journal_entries.saturating_sub(live_entries);
        if dead_entries >= COMPACT_MIN_DEAD_ENTRIES && dead_entries > live_entries {
            compact_locked(&mut state).await?;
        }
        state.file_fingerprint = read_file_fingerprint(&state.path);

        Ok(true)
    }

    /// Compact the JSONL journal to active records and non-expired `Synced` tombstones
    /// (within [`TOMBSTONE_GC_DAYS`]), preserving `0600` permissions.
    pub async fn compact(&self) -> Result<()> {
        let mut state = self.state.write().await;
        let path = state.path.clone();
        let _file_lock =
            tokio::task::spawn_blocking(move || StoreFileLock::acquire_exclusive(&path)).await??;
        Self::reload_locked_if_changed(&mut state)?;
        compact_locked(&mut state).await?;
        state.file_fingerprint = read_file_fingerprint(&state.path);
        Ok(())
    }

    /// Build a compact anti-entropy digest covering `SyncPolicy::Synced` records and
    /// tombstones only (`DeviceLocal` entries are never included).
    #[allow(dead_code)]
    pub async fn build_sync_digest(&self) -> MemorySyncDigest {
        self.refresh_if_stale().await;
        let state = self.state.read().await;
        let mut versions = BTreeMap::new();

        for rec in state.records.values() {
            if rec.sync_policy == SyncPolicy::Synced {
                versions.insert(
                    rec.id.clone(),
                    (rec.hlc_ms, rec.origin_device_id.clone(), false),
                );
            }
        }
        for stored in state.tombstones.values() {
            if stored.sync_policy == SyncPolicy::Synced {
                let t = &stored.tombstone;
                versions.insert(
                    t.id.clone(),
                    (t.deleted_at_hlc_ms, t.origin_device_id.clone(), true),
                );
            }
        }

        MemorySyncDigest {
            device_id: state.local_device_id.clone(),
            versions,
        }
    }

    /// Compute the delta of `SyncPolicy::Synced` upserts and tombstones that are
    /// missing or newer locally compared to `peer_digest`.
    ///
    /// `DeviceLocal` entries are strictly excluded.
    #[allow(dead_code)]
    pub async fn diff_for_peer(&self, peer_digest: &MemorySyncDigest) -> MemorySyncDelta {
        self.refresh_if_stale().await;
        let state = self.state.read().await;
        let mut upserts = Vec::new();
        let mut tombstones = Vec::new();

        for rec in state.records.values() {
            if rec.sync_policy != SyncPolicy::Synced {
                continue;
            }
            let local_ver = crdt_version(rec.hlc_ms, &rec.origin_device_id, false);
            let should_send = match peer_digest.versions.get(&rec.id) {
                None => true,
                Some((p_hlc, p_dev, p_tomb)) => local_ver > crdt_version(*p_hlc, p_dev, *p_tomb),
            };
            if should_send {
                upserts.push(rec.clone());
            }
        }

        for stored in state.tombstones.values() {
            if stored.sync_policy != SyncPolicy::Synced {
                continue;
            }
            let t = &stored.tombstone;
            let local_ver = crdt_version(t.deleted_at_hlc_ms, &t.origin_device_id, true);
            let should_send = match peer_digest.versions.get(&t.id) {
                None => true,
                Some((p_hlc, p_dev, p_tomb)) => local_ver > crdt_version(*p_hlc, p_dev, *p_tomb),
            };
            if should_send {
                tombstones.push(t.clone());
            }
        }

        upserts.sort_by(|a, b| a.hlc_ms.cmp(&b.hlc_ms).then_with(|| a.id.cmp(&b.id)));
        tombstones.sort_by(|a, b| {
            a.deleted_at_hlc_ms
                .cmp(&b.deleted_at_hlc_ms)
                .then_with(|| a.id.cmp(&b.id))
        });

        MemorySyncDelta {
            upserts,
            tombstones,
        }
    }

    /// Merge a remote peer's [`MemorySyncDelta`] using LWW-Element-Set CRDT rules
    /// (`(hlc_ms, origin_device_id)` where tombstones win over equal or older upserts)
    /// and defense-in-depth receive-side [`DlpScanner`] sanitization.
    #[allow(dead_code)]
    pub async fn apply_remote_delta(&self, delta: &MemorySyncDelta) -> Result<MemoryMergeStats> {
        let mut stats = MemoryMergeStats::default();
        if delta.upserts.is_empty() && delta.tombstones.is_empty() {
            return Ok(stats);
        }

        // Pre-scan incoming remote records outside the write lock to avoid holding
        // the lock across regex scanning, and reject/ignore any DeviceLocal payload.
        let mut sanitized_upserts: Vec<MemoryRecord> = Vec::with_capacity(delta.upserts.len());
        for raw in &delta.upserts {
            if raw.sync_policy != SyncPolicy::Synced {
                stats.ignored_device_local += 1;
                continue;
            }
            let trimmed = raw.content.trim();
            if trimmed.is_empty() {
                stats.ignored_stale += 1;
                continue;
            }

            // Defense-in-depth: never trust peer's `dlp_redacted_count`; always re-scan.
            let (redacted_content, redacted_tags, redacted_client, hit_count) =
                self.scan_fields(trimmed, &raw.tags, &raw.source_client);
            let mut sanitized = raw.clone();
            if hit_count > 0 {
                stats.dlp_sanitized_remote += 1;
                sanitized.content = redacted_content;
                sanitized.tags = redacted_tags;
                sanitized.source_client = if redacted_client.is_empty() {
                    "unknown".to_string()
                } else {
                    redacted_client
                };
                sanitized.dlp_redacted_count = raw.dlp_redacted_count.max(hit_count);
            }
            sanitized_upserts.push(sanitized);
        }

        let mut state = self.state.write().await;
        let lock_path = state.path.clone();
        let _file_lock =
            tokio::task::spawn_blocking(move || StoreFileLock::acquire_exclusive(&lock_path))
                .await??;
        Self::reload_locked_if_changed(&mut state)?;
        let mut journal_to_append: Vec<JournalEntry> = Vec::new();

        // Collect winning mutations first; apply tombstones and upserts under total LWW order.
        for tomb in &delta.tombstones {
            if state
                .records
                .get(&tomb.id)
                .is_some_and(|r| r.sync_policy == SyncPolicy::DeviceLocal)
            {
                stats.ignored_device_local += 1;
                continue;
            }

            let cand_ver = crdt_version(tomb.deleted_at_hlc_ms, &tomb.origin_device_id, true);
            if let Some(curr_ver) = state.current_version(&tomb.id) {
                if cand_ver <= curr_ver {
                    stats.ignored_stale += 1;
                    continue;
                }
            }

            let deleted_at_utc = DateTime::parse_from_rfc3339(&tomb.deleted_at)
                .map(|dt| dt.with_timezone(&Utc))
                .unwrap_or_else(|_| {
                    DateTime::from_timestamp_millis(tomb.deleted_at_hlc_ms as i64)
                        .unwrap_or_else(Utc::now)
                });

            state.records.remove(&tomb.id);
            state.index.remove(&tomb.id);
            state.observe_hlc_ms(tomb.deleted_at_hlc_ms);

            let stored = StoredTombstone {
                tombstone: MemoryTombstone {
                    id: tomb.id.clone(),
                    deleted_at_hlc_ms: tomb.deleted_at_hlc_ms,
                    origin_device_id: tomb.origin_device_id.clone(),
                    deleted_at: deleted_at_utc.to_rfc3339(),
                },
                deleted_at_utc,
                sync_policy: SyncPolicy::Synced,
            };
            state.tombstones.insert(tomb.id.clone(), stored);

            journal_to_append.push(JournalEntry::Forget {
                id: tomb.id.clone(),
                deleted_at: deleted_at_utc,
                deleted_at_hlc_ms: tomb.deleted_at_hlc_ms,
                origin_device_id: tomb.origin_device_id.clone(),
                sync_policy: SyncPolicy::Synced,
            });
            stats.tombstones_applied += 1;
        }

        for rec in sanitized_upserts {
            if state
                .records
                .get(&rec.id)
                .is_some_and(|r| r.sync_policy == SyncPolicy::DeviceLocal)
            {
                stats.ignored_device_local += 1;
                continue;
            }

            let cand_ver = crdt_version(rec.hlc_ms, &rec.origin_device_id, false);
            if let Some(curr_ver) = state.current_version(&rec.id) {
                if cand_ver <= curr_ver {
                    stats.ignored_stale += 1;
                    continue;
                }
            }

            state.tombstones.remove(&rec.id);
            state.observe_hlc_ms(rec.hlc_ms);
            state.index.insert(&rec);
            state.records.insert(rec.id.clone(), rec.clone());

            journal_to_append.push(JournalEntry::Upsert { record: rec });
            stats.upserts_applied += 1;
        }

        if !journal_to_append.is_empty() {
            let path = state.path.clone();
            let count = journal_to_append.len();
            tokio::task::spawn_blocking(move || append_entries(&path, &journal_to_append))
                .await??;
            state.journal_entries += count;
            state.file_fingerprint = read_file_fingerprint(&state.path);
        }

        Ok(stats)
    }

    /// Return aggregate statistics for the memory store.
    pub async fn stats(&self) -> MemoryStats {
        self.refresh_if_stale().await;
        let state = self.state.read().await;
        let mut by_scope: BTreeMap<String, usize> = BTreeMap::new();
        let mut unique_tags = HashSet::new();
        let mut total_dlp_redactions = 0usize;

        for rec in state.records.values() {
            *by_scope.entry(rec.scope.as_label()).or_insert(0) += 1;
            for tag in &rec.tags {
                unique_tags.insert(tag.clone());
            }
            total_dlp_redactions += rec.dlp_redacted_count;
        }

        let store_bytes = std::fs::metadata(&state.path).map(|m| m.len()).unwrap_or(0);

        MemoryStats {
            total_memories: state.records.len(),
            by_scope,
            total_tags: unique_tags.len(),
            total_dlp_redactions,
            store_path: state.path.display().to_string(),
            store_bytes,
            journal_entries: state.journal_entries,
            indexed_terms: state.index.term_count(),
        }
    }

    fn scan_fields(
        &self,
        content: &str,
        tags: &[String],
        source_client: &str,
    ) -> (String, Vec<String>, String, usize) {
        let mut map = DlpRedactionMap::new();
        let (content_hits, redacted_content) = self.scanner.scan_with_map(content, &mut map);
        let mut hit_count = content_hits.len();

        let mut normalized_tags = Vec::new();
        let mut seen_tags = HashSet::new();
        for raw_tag in tags {
            let trimmed = raw_tag.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (tag_hits, redacted_tag) = self.scanner.scan_with_map(trimmed, &mut map);
            hit_count += tag_hits.len();
            if seen_tags.insert(redacted_tag.clone()) {
                normalized_tags.push(redacted_tag);
            }
        }

        let (client_hits, redacted_client) =
            self.scanner.scan_with_map(source_client.trim(), &mut map);
        hit_count += client_hits.len();

        (
            redacted_content,
            normalized_tags,
            redacted_client,
            hit_count,
        )
    }
}

async fn compact_locked(state: &mut MemoryStoreState) -> Result<()> {
    let path = state.path.clone();
    let cutoff = Utc::now() - chrono::Duration::days(TOMBSTONE_GC_DAYS);

    // Garbage-collect expired or DeviceLocal tombstones while retaining active
    // Synced tombstones up to TOMBSTONE_GC_DAYS so offline peers cannot resurrect
    // deleted memories.
    state
        .tombstones
        .retain(|_, t| t.sync_policy == SyncPolicy::Synced && t.deleted_at_utc > cutoff);

    let mut records: Vec<MemoryRecord> = state.records.values().cloned().collect();
    records.sort_by(|a, b| {
        a.created_at
            .cmp(&b.created_at)
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut tombstones: Vec<&StoredTombstone> = state.tombstones.values().collect();
    tombstones.sort_by(|a, b| {
        a.deleted_at_utc
            .cmp(&b.deleted_at_utc)
            .then_with(|| a.tombstone.id.cmp(&b.tombstone.id))
    });

    let mut entries = Vec::with_capacity(records.len() + tombstones.len());
    for rec in records {
        entries.push(JournalEntry::Upsert { record: rec });
    }
    for stored in tombstones {
        entries.push(JournalEntry::Forget {
            id: stored.tombstone.id.clone(),
            deleted_at: stored.deleted_at_utc,
            deleted_at_hlc_ms: stored.tombstone.deleted_at_hlc_ms,
            origin_device_id: stored.tombstone.origin_device_id.clone(),
            sync_policy: stored.sync_policy,
        });
    }

    let count = entries.len();
    tokio::task::spawn_blocking(move || rewrite_store(&path, &entries)).await??;
    state.journal_entries = count;
    Ok(())
}

fn load_store(path: &Path, local_device_id: String) -> Result<MemoryStoreState> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).with_context(|| {
            format!(
                "Failed to create memory store directory {}",
                parent.display()
            )
        })?;
    }

    // Touch and enforce 0600 permissions immediately.
    let _ = open_append_0600(path)?;

    let file = File::open(path)
        .with_context(|| format!("Failed to open memory store at {}", path.display()))?;
    let reader = BufReader::new(file);

    let mut records: HashMap<String, MemoryRecord> = HashMap::new();
    let mut tombstones: HashMap<String, StoredTombstone> = HashMap::new();
    let mut journal_entries = 0usize;
    let mut last_hlc_ms = 0u64;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res.with_context(|| {
            format!(
                "Failed reading memory store {} line {}",
                path.display(),
                line_idx + 1
            )
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let entry: JournalEntry = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "Corrupt JSONL entry in memory store {} line {}",
                path.display(),
                line_idx + 1
            )
        })?;
        journal_entries += 1;
        match entry {
            JournalEntry::Upsert { record } => {
                last_hlc_ms = last_hlc_ms.max(record.hlc_ms);
                let cand_ver = crdt_version(record.hlc_ms, &record.origin_device_id, false);
                let dominated_by_tomb = tombstones.get(&record.id).is_some_and(|t| {
                    cand_ver
                        <= crdt_version(
                            t.tombstone.deleted_at_hlc_ms,
                            &t.tombstone.origin_device_id,
                            true,
                        )
                });
                let dominated_by_rec = records
                    .get(&record.id)
                    .is_some_and(|r| cand_ver < crdt_version(r.hlc_ms, &r.origin_device_id, false));
                if !dominated_by_tomb && !dominated_by_rec {
                    tombstones.remove(&record.id);
                    records.insert(record.id.clone(), record);
                }
            }
            JournalEntry::Forget {
                id,
                deleted_at,
                deleted_at_hlc_ms,
                origin_device_id,
                sync_policy,
            } => {
                let effective_policy = if sync_policy == SyncPolicy::Synced
                    || records
                        .get(&id)
                        .is_some_and(|r| r.sync_policy == SyncPolicy::Synced)
                {
                    SyncPolicy::Synced
                } else {
                    SyncPolicy::DeviceLocal
                };
                let effective_hlc = if deleted_at_hlc_ms > 0 {
                    deleted_at_hlc_ms
                } else {
                    records.get(&id).map_or(0, |r| r.hlc_ms)
                };
                last_hlc_ms = last_hlc_ms.max(effective_hlc);

                let cand_ver = crdt_version(effective_hlc, &origin_device_id, true);
                let dominated_by_rec = records
                    .get(&id)
                    .is_some_and(|r| cand_ver < crdt_version(r.hlc_ms, &r.origin_device_id, false));
                let dominated_by_tomb = tombstones.get(&id).is_some_and(|t| {
                    cand_ver
                        < crdt_version(
                            t.tombstone.deleted_at_hlc_ms,
                            &t.tombstone.origin_device_id,
                            true,
                        )
                });
                if !dominated_by_rec && !dominated_by_tomb {
                    records.remove(&id);
                    if effective_policy == SyncPolicy::Synced {
                        tombstones.insert(
                            id.clone(),
                            StoredTombstone {
                                tombstone: MemoryTombstone {
                                    id,
                                    deleted_at_hlc_ms: effective_hlc,
                                    origin_device_id,
                                    deleted_at: deleted_at.to_rfc3339(),
                                },
                                deleted_at_utc: deleted_at,
                                sync_policy: SyncPolicy::Synced,
                            },
                        );
                    }
                }
            }
        }
    }

    let mut index = Bm25Index::default();
    for record in records.values() {
        index.insert(record);
    }

    let file_fingerprint = read_file_fingerprint(path);
    Ok(MemoryStoreState {
        path: path.to_path_buf(),
        local_device_id,
        last_hlc_ms,
        records,
        tombstones,
        index,
        journal_entries,
        file_fingerprint,
    })
}

fn append_entry(path: &Path, entry: &JournalEntry) -> Result<()> {
    let mut file = open_append_0600(path)?;
    let line = serde_json::to_string(entry)?;
    writeln!(file, "{line}")?;
    file.flush()?;
    Ok(())
}

fn append_entries(path: &Path, entries: &[JournalEntry]) -> Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    let mut file = open_append_0600(path)?;
    for entry in entries {
        let line = serde_json::to_string(entry)?;
        writeln!(file, "{line}")?;
    }
    file.flush()?;
    Ok(())
}

fn rewrite_store(path: &Path, entries: &[JournalEntry]) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("memory.jsonl");
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}", Uuid::new_v4()));

    {
        let mut opts = OpenOptions::new();
        opts.create(true).write(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut tmp_file = opts.open(&tmp_path).with_context(|| {
            format!("Failed to open temp compaction file {}", tmp_path.display())
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            tmp_file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        }
        for entry in entries {
            let line = serde_json::to_string(entry)?;
            writeln!(tmp_file, "{line}")?;
        }
        tmp_file.sync_all()?;
    }

    std::fs::rename(&tmp_path, path)
        .with_context(|| format!("Failed to replace memory store {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

fn open_append_0600(path: &Path) -> Result<File> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts
        .open(path)
        .with_context(|| format!("Failed to open memory store at {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))
            .with_context(|| format!("Failed to set 0600 permissions on {}", path.display()))?;
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store_path(label: &str) -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("mycel-mem-{label}-{}", Uuid::new_v4()));
        let file = dir.join("memory.jsonl");
        (dir, file)
    }

    #[tokio::test]
    async fn test_memory_crud_persistence_and_0600_perms() {
        let (dir, store_path) = temp_store_path("crud");
        let svc = MemoryService::open(&store_path).await.unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&store_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "memory store must have 0600 permissions");
        }

        let added = svc
            .add(
                "Mycel uses pure-Rust JSONL storage for static musl builds.",
                MemoryScope::Project("mycel-os".to_string()),
                vec!["architecture".to_string(), "musl".to_string()],
                "opencode",
            )
            .await
            .unwrap();

        assert_eq!(added.scope, MemoryScope::Project("mycel-os".to_string()));
        assert_eq!(added.tags, vec!["architecture", "musl"]);
        assert_eq!(added.source_client, "opencode");
        assert_eq!(added.dlp_redacted_count, 0);

        let fetched = svc.get(&added.id).await.expect("added record should exist");
        assert_eq!(fetched.content, added.content);

        // Update record and verify persistence across reopen
        let updated = svc
            .update(
                &added.id,
                Some("Mycel uses compacted JSONL and BM25 search."),
                None,
                Some(vec!["bm25".to_string()]),
                None,
            )
            .await
            .unwrap()
            .expect("update should return record");
        assert_eq!(
            updated.content,
            "Mycel uses compacted JSONL and BM25 search."
        );
        assert_eq!(updated.tags, vec!["bm25"]);

        drop(svc);
        let reopened = MemoryService::open(&store_path).await.unwrap();
        let after_reopen = reopened
            .get(&added.id)
            .await
            .expect("record must persist across reopen");
        assert_eq!(after_reopen.content, updated.content);
        assert_eq!(after_reopen.tags, vec!["bm25"]);

        let listed = reopened.list(None, 10).await;
        assert_eq!(listed.len(), 1);

        // Forget and compact
        assert!(reopened.forget(&added.id).await.unwrap());
        assert!(!reopened.forget(&added.id).await.unwrap());
        assert!(reopened.get(&added.id).await.is_none());
        reopened.compact().await.unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&store_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "compacted store must retain 0600 permissions");
        }

        let stats = reopened.stats().await;
        assert_eq!(stats.total_memories, 0);
        assert_eq!(stats.journal_entries, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_bm25_ranking_and_scope_filtering() {
        let (dir, store_path) = temp_store_path("bm25");
        let svc = MemoryService::open(&store_path).await.unwrap();

        let r_global = svc
            .add(
                "Configure systemd service restarts globally.",
                MemoryScope::Global,
                vec!["linux".to_string()],
                "cli",
            )
            .await
            .unwrap();

        let r_ws = svc
            .add(
                "Workspace rustfmt and clippy rules enforce strict zero warnings.",
                MemoryScope::Workspace("core".to_string()),
                vec!["rust".to_string(), "clippy".to_string()],
                "pi",
            )
            .await
            .unwrap();

        let r_proj_low = svc
            .add(
                "Build target uses rust compiler on x86_64.",
                MemoryScope::Project("alpha".to_string()),
                vec!["build".to_string()],
                "opencode",
            )
            .await
            .unwrap();

        let r_proj_high = svc
            .add(
                "Rust BM25 inverted index scores rust memory queries with BM25 term frequency.",
                MemoryScope::Project("alpha".to_string()),
                vec!["rust".to_string(), "bm25".to_string()],
                "opencode",
            )
            .await
            .unwrap();

        // Search across all scopes: high TF + tag match must rank first.
        let all_hits = svc.search("rust bm25", None, 10).await;
        assert!(all_hits.len() >= 2);
        assert_eq!(all_hits[0].record.id, r_proj_high.id);
        assert!(all_hits[0].score > all_hits[1].score);

        // Scope filter: Project("alpha") excludes Global and Workspace("core").
        let alpha_scope = MemoryScope::Project("alpha".to_string());
        let alpha_hits = svc.search("rust", Some(&alpha_scope), 10).await;
        let alpha_ids: Vec<&str> = alpha_hits.iter().map(|h| h.record.id.as_str()).collect();
        assert!(alpha_ids.contains(&r_proj_high.id.as_str()));
        assert!(alpha_ids.contains(&r_proj_low.id.as_str()));
        assert!(!alpha_ids.contains(&r_ws.id.as_str()));
        assert!(!alpha_ids.contains(&r_global.id.as_str()));

        // List scope filter
        let ws_list = svc
            .list(Some(&MemoryScope::Workspace("core".to_string())), 10)
            .await;
        assert_eq!(ws_list.len(), 1);
        assert_eq!(ws_list[0].id, r_ws.id);

        // Non-matching query returns empty
        let empty = svc.search("nonexistent_xyz_token", None, 10).await;
        assert!(empty.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_automatic_dlp_redaction_on_add_and_update() {
        let (dir, store_path) = temp_store_path("dlp");
        let svc = MemoryService::open(&store_path).await.unwrap();

        let openai_secret = "sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWx";
        let github_secret = "ghp_1234567890abcdefABCDEF1234567890abcd";

        let rec = svc
            .add(
                &format!("Deploy with OpenAI key {openai_secret} and keep it safe."),
                MemoryScope::Project("payments".to_string()),
                vec![format!("token:{github_secret}")],
                "hermes",
            )
            .await
            .unwrap();

        assert_eq!(rec.dlp_redacted_count, 2);
        assert!(!rec.content.contains(openai_secret));
        assert!(rec.content.contains("<<MYCEL_SEC_1>>"));
        assert!(!rec.tags[0].contains(github_secret));
        assert!(rec.tags[0].contains("<<MYCEL_SEC_2>>"));

        // Verify raw secrets never touched the JSONL file on disk.
        let on_disk = std::fs::read_to_string(&store_path).unwrap();
        assert!(!on_disk.contains(openai_secret));
        assert!(!on_disk.contains(github_secret));
        assert!(on_disk.contains("<<MYCEL_SEC_1>>"));

        // Update with another secret and check redaction + stats.
        let aws_secret = "AKIAIOSFODNN7EXAMPLE";
        let updated = svc
            .update(
                &rec.id,
                Some(&format!("Rotated to AWS key {aws_secret}")),
                None,
                None,
                None,
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(updated.dlp_redacted_count, 1);
        assert!(!updated.content.contains(aws_secret));

        let on_disk_after = std::fs::read_to_string(&store_path).unwrap();
        assert!(!on_disk_after.contains(aws_secret));

        let stats = svc.stats().await;
        assert_eq!(stats.total_memories, 1);
        assert_eq!(stats.total_dlp_redactions, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_memory_scope_parse_and_display() {
        assert_eq!(MemoryScope::parse("global").unwrap(), MemoryScope::Global);
        assert_eq!(MemoryScope::parse("GLOBAL").unwrap(), MemoryScope::Global);
        assert_eq!(
            MemoryScope::parse("workspace:mycel").unwrap(),
            MemoryScope::Workspace("mycel".to_string())
        );
        assert_eq!(
            MemoryScope::parse("project:runtime").unwrap(),
            MemoryScope::Project("runtime".to_string())
        );
        assert_eq!(
            MemoryScope::Project("runtime".to_string()).to_string(),
            "project:runtime"
        );
        assert!(MemoryScope::parse("project:").is_err());
        assert!(MemoryScope::parse("unknown:foo").is_err());
    }

    #[tokio::test]
    async fn test_device_local_default_isolation_and_legacy_deserialization() {
        let (dir_a, path_a) = temp_store_path("crdt-local-a");
        let (dir_b, path_b) = temp_store_path("crdt-local-b");

        // Write a legacy JSONL entry without sync_policy, origin_device_id, or hlc_ms.
        std::fs::create_dir_all(&dir_a).unwrap();
        let legacy_line = serde_json::json!({
            "op": "upsert",
            "record": {
                "id": "legacy-rec-1",
                "content": "Legacy local-only memory",
                "scope": { "kind": "global" },
                "tags": ["legacy"],
                "source_client": "cli",
                "created_at": "2026-04-01T00:00:00Z",
                "updated_at": "2026-04-01T00:00:00Z",
                "dlp_redacted_count": 0
            }
        });
        std::fs::write(&path_a, format!("{legacy_line}\n")).unwrap();

        let dev_a = MemoryService::open_for_device(&path_a, DlpScanner::default(), "dev-a")
            .await
            .unwrap();
        let dev_b = MemoryService::open_for_device(&path_b, DlpScanner::default(), "dev-b")
            .await
            .unwrap();

        let legacy_loaded = dev_a.get("legacy-rec-1").await.unwrap();
        assert_eq!(legacy_loaded.sync_policy, SyncPolicy::DeviceLocal);

        // Default add() must produce DeviceLocal.
        let local_rec = dev_a
            .add("Private local note", MemoryScope::Global, vec![], "cli")
            .await
            .unwrap();
        assert_eq!(local_rec.sync_policy, SyncPolicy::DeviceLocal);

        // Explicit Synced record.
        let synced_rec = dev_a
            .add_with_policy(
                "Shared fleet preference",
                MemoryScope::Global,
                vec!["fleet".to_string()],
                "cli",
                SyncPolicy::Synced,
            )
            .await
            .unwrap();
        assert_eq!(synced_rec.sync_policy, SyncPolicy::Synced);
        assert_eq!(synced_rec.origin_device_id, "dev-a");
        assert!(synced_rec.hlc_ms > 0);

        // Digest and delta must ONLY expose Synced records.
        let digest_a = dev_a.build_sync_digest().await;
        assert_eq!(digest_a.device_id, "dev-a");
        assert_eq!(digest_a.versions.len(), 1);
        assert!(digest_a.versions.contains_key(&synced_rec.id));
        assert!(!digest_a.versions.contains_key(&local_rec.id));
        assert!(!digest_a.versions.contains_key("legacy-rec-1"));

        let digest_b = dev_b.build_sync_digest().await;
        let delta_for_b = dev_a.diff_for_peer(&digest_b).await;
        assert_eq!(delta_for_b.upserts.len(), 1);
        assert_eq!(delta_for_b.upserts[0].id, synced_rec.id);

        // Even if a malicious peer crafts a DeviceLocal upsert in delta, apply_remote_delta rejects it.
        let mut forged = delta_for_b.clone();
        forged.upserts.push(local_rec.clone());
        let stats = dev_b.apply_remote_delta(&forged).await.unwrap();
        assert_eq!(stats.upserts_applied, 1);
        assert_eq!(stats.ignored_device_local, 1);
        assert!(dev_b.get(&synced_rec.id).await.is_some());
        assert!(dev_b.get(&local_rec.id).await.is_none());

        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);
    }

    #[tokio::test]
    async fn test_crdt_tombstone_wins_and_persists_across_compaction() {
        let (dir_a, path_a) = temp_store_path("crdt-tomb-a");
        let (dir_b, path_b) = temp_store_path("crdt-tomb-b");

        let dev_a = MemoryService::open_for_device(&path_a, DlpScanner::default(), "dev-a")
            .await
            .unwrap();
        let dev_b = MemoryService::open_for_device(&path_b, DlpScanner::default(), "dev-b")
            .await
            .unwrap();

        let rec = dev_a
            .add_with_policy(
                "Ephemeral synced note",
                MemoryScope::Global,
                vec!["temp".to_string()],
                "cli",
                SyncPolicy::Synced,
            )
            .await
            .unwrap();

        // Sync initial creation to B.
        let delta1 = dev_a.diff_for_peer(&dev_b.build_sync_digest().await).await;
        dev_b.apply_remote_delta(&delta1).await.unwrap();
        assert!(dev_b.get(&rec.id).await.is_some());

        // Delete on A, compact A, and reload A from disk.
        assert!(dev_a.forget(&rec.id).await.unwrap());
        assert!(dev_a.get(&rec.id).await.is_none());
        dev_a.compact().await.unwrap();

        // Verify compacted JSONL dropped content but retained the Forget tombstone.
        let compacted_disk = std::fs::read_to_string(&path_a).unwrap();
        assert!(!compacted_disk.contains("Ephemeral synced note"));
        assert!(compacted_disk.contains("\"op\":\"forget\""));

        drop(dev_a);
        let dev_a_reopened =
            MemoryService::open_for_device(&path_a, DlpScanner::default(), "dev-a")
                .await
                .unwrap();

        let digest_a = dev_a_reopened.build_sync_digest().await;
        let tomb_ver = digest_a
            .versions
            .get(&rec.id)
            .expect("tombstone must persist across compact + reopen");
        assert!(tomb_ver.2, "entry in digest must be marked as tombstone");

        // Offline peer attempts to resurrect via stale Upsert (older HLC) AND concurrent Upsert
        // with equal HLC and lexicographically larger origin_device_id ("dev-z" > "dev-a"):
        // tombstone must win in both cases!
        let mut equal_hlc_upsert = rec.clone();
        equal_hlc_upsert.hlc_ms = tomb_ver.0;
        equal_hlc_upsert.origin_device_id = "dev-z".to_string();

        let resurrect_delta = MemorySyncDelta {
            upserts: vec![rec.clone(), equal_hlc_upsert],
            tombstones: vec![],
        };
        let merge_stats = dev_a_reopened
            .apply_remote_delta(&resurrect_delta)
            .await
            .unwrap();
        assert_eq!(merge_stats.upserts_applied, 0);
        assert_eq!(merge_stats.ignored_stale, 2);
        assert!(dev_a_reopened.get(&rec.id).await.is_none());

        // Replicate tombstone from A to B so B also deletes it.
        let tomb_delta = dev_a_reopened
            .diff_for_peer(&dev_b.build_sync_digest().await)
            .await;
        assert_eq!(tomb_delta.tombstones.len(), 1);
        let b_stats = dev_b.apply_remote_delta(&tomb_delta).await.unwrap();
        assert_eq!(b_stats.tombstones_applied, 1);
        assert!(dev_b.get(&rec.id).await.is_none());

        // Verify expired (> 90 days) synced tombstones ARE garbage-collected on compact().
        {
            let mut state = dev_a_reopened.state.write().await;
            if let Some(stored) = state.tombstones.get_mut(&rec.id) {
                stored.deleted_at_utc = Utc::now() - chrono::Duration::days(TOMBSTONE_GC_DAYS + 1);
            }
        }
        dev_a_reopened.compact().await.unwrap();
        assert!(dev_a_reopened.build_sync_digest().await.versions.is_empty());

        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);
    }

    #[tokio::test]
    async fn test_receive_side_dlp_sanitizes_unredacted_peer_records() {
        let (dir, path) = temp_store_path("crdt-dlp-recv");
        let svc = MemoryService::open_for_device(&path, DlpScanner::default(), "dev-recv")
            .await
            .unwrap();

        let raw_openai = "sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWx";
        let raw_github = "ghp_1234567890abcdefABCDEF1234567890abcd";

        // Peer claims dlp_redacted_count == 0 while sending raw secrets!
        let malicious_rec = MemoryRecord {
            id: Uuid::new_v4().to_string(),
            content: format!("Peer leaked OpenAI key {raw_openai}"),
            scope: MemoryScope::Global,
            tags: vec![format!("gh:{raw_github}")],
            source_client: "peer-cli".to_string(),
            created_at: Utc::now(),
            updated_at: Utc::now(),
            dlp_redacted_count: 0,
            sync_policy: SyncPolicy::Synced,
            origin_device_id: "dev-peer".to_string(),
            hlc_ms: wall_clock_ms(),
        };

        let delta = MemorySyncDelta {
            upserts: vec![malicious_rec.clone()],
            tombstones: vec![],
        };

        let stats = svc.apply_remote_delta(&delta).await.unwrap();
        assert_eq!(stats.upserts_applied, 1);
        assert_eq!(stats.dlp_sanitized_remote, 1);

        let stored = svc.get(&malicious_rec.id).await.unwrap();
        assert!(!stored.content.contains(raw_openai));
        assert!(stored.content.contains("<<MYCEL_SEC_1>>"));
        assert!(!stored.tags[0].contains(raw_github));
        assert!(stored.tags[0].contains("<<MYCEL_SEC_2>>"));
        assert_eq!(stored.dlp_redacted_count, 2);

        let on_disk = std::fs::read_to_string(&path).unwrap();
        assert!(!on_disk.contains(raw_openai));
        assert!(!on_disk.contains(raw_github));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_sprint3_concurrent_handles_live_reload_and_safe_compaction() {
        let (dir, path) = temp_store_path("sprint3-concurrent-handles");
        let handle_a = MemoryService::open_for_device(&path, DlpScanner::default(), "dev-a")
            .await
            .unwrap();
        let handle_b = MemoryService::open_for_device(&path, DlpScanner::default(), "dev-b")
            .await
            .unwrap();

        // 1. Handle A writes; Handle B immediately sees it without reopening.
        let rec = handle_a
            .add(
                "Cross-process architecture note: use flock for JSONL safety",
                MemoryScope::Global,
                vec!["sprint3".to_string()],
                "agent-a",
            )
            .await
            .unwrap();

        let fetched_by_b = handle_b
            .get(&rec.id)
            .await
            .expect("handle B must reload and see handle A's write immediately");
        assert_eq!(fetched_by_b.content, rec.content);
        assert_eq!(fetched_by_b.sync_policy, SyncPolicy::DeviceLocal);

        let hits = handle_b.search("flock JSONL safety", None, 5).await;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].record.id, rec.id);

        // 2. Handle B updates content & flips sync policy to Synced; Handle A sees both immediately.
        handle_b
            .update(
                &rec.id,
                Some("Updated architecture note: flock + atomic compaction"),
                None,
                Some(vec!["sprint3".to_string(), "verified".to_string()]),
                Some("agent-b"),
            )
            .await
            .unwrap()
            .expect("update must succeed");
        handle_b
            .set_sync_policy(&rec.id, SyncPolicy::Synced)
            .await
            .unwrap()
            .expect("sync policy toggle must succeed");

        let refreshed_a = handle_a.get(&rec.id).await.unwrap();
        assert_eq!(
            refreshed_a.content,
            "Updated architecture note: flock + atomic compaction"
        );
        assert_eq!(refreshed_a.sync_policy, SyncPolicy::Synced);
        assert!(refreshed_a.tags.contains(&"verified".to_string()));

        // 3. Concurrent compaction on Handle A + 10 concurrent appends on Handle B => zero lost entries.
        let compact_handle = handle_a.clone();
        let append_handle = handle_b.clone();
        let compactor = tokio::spawn(async move {
            for _ in 0..5 {
                compact_handle.compact().await.unwrap();
                tokio::task::yield_now().await;
            }
        });
        let appender = tokio::spawn(async move {
            for idx in 0..10 {
                append_handle
                    .add(
                        &format!("Concurrent record #{idx} during live compaction"),
                        MemoryScope::Project("fylgia".to_string()),
                        vec!["concurrent".to_string()],
                        "agent-b",
                    )
                    .await
                    .unwrap();
            }
        });

        compactor.await.unwrap();
        appender.await.unwrap();

        let all_a = handle_a.list(None, 50).await;
        let all_b = handle_b.list(None, 50).await;
        assert_eq!(all_a.len(), 11, "zero entries lost on handle A");
        assert_eq!(all_b.len(), 11, "zero entries lost on handle B");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_sprint2_hybrid_trigram_fuzzy_recall() {
        let dir = std::env::temp_dir().join(format!("fylgia-s2-fuzzy-{}", Uuid::new_v4()));
        let svc = MemoryService::open(dir.join("memory.jsonl")).await.unwrap();
        svc.add(
            "Always isolate untrusted code inside bubblewrap sandbox on Linux",
            MemoryScope::Global,
            vec!["sandbox".to_string()],
            "test",
        )
        .await
        .unwrap();
        svc.add(
            "SpendTracker enforces daily and monthly USD ceilings atomically",
            MemoryScope::Project("fylgia".to_string()),
            vec!["finops".to_string()],
            "test",
        )
        .await
        .unwrap();

        // Typo query misses exact BM25 token but succeeds via hybrid trigram overlap
        let typo_hits = svc.search("bubblwrap sandbx", None, 5).await;
        assert!(
            !typo_hits.is_empty() && typo_hits[0].record.content.contains("bubblewrap"),
            "hybrid search must recover typo query, got: {typo_hits:?}"
        );

        // Partial identifier query recalls SpendTracker
        let partial_hits = svc.search("SpendTrack", None, 5).await;
        assert!(
            !partial_hits.is_empty() && partial_hits[0].record.content.contains("SpendTracker"),
            "hybrid search must recover partial symbol query, got: {partial_hits:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
