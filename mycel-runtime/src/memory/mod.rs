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
    },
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

        let mut results: Vec<MemorySearchResult> = candidate_scores
            .into_iter()
            .filter(|(_, score)| *score > 0.0)
            .filter_map(|(id, score)| {
                records
                    .get(id)
                    .cloned()
                    .map(|record| MemorySearchResult { record, score })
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

#[derive(Debug)]
struct MemoryStoreState {
    path: PathBuf,
    records: HashMap<String, MemoryRecord>,
    index: Bm25Index,
    journal_entries: usize,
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
        let path = path.into();
        let loaded = tokio::task::spawn_blocking(move || load_store(&path)).await??;
        Ok(Self {
            state: Arc::new(RwLock::new(loaded)),
            scanner,
        })
    }

    /// Path to the backing JSONL store.
    #[allow(dead_code)]
    pub async fn store_path(&self) -> PathBuf {
        self.state.read().await.path.clone()
    }

    /// Scan `content`, `tags`, and `source_client` via DLP, persist a new [`MemoryRecord`],
    /// and index it in memory.
    pub async fn add(
        &self,
        content: &str,
        scope: MemoryScope,
        tags: Vec<String>,
        source_client: &str,
    ) -> Result<MemoryRecord> {
        let trimmed_content = content.trim();
        if trimmed_content.is_empty() {
            return Err(anyhow!("Memory content cannot be empty"));
        }

        let (redacted_content, redacted_tags, redacted_client, redaction_count) =
            self.scan_fields(trimmed_content, &tags, source_client);

        let now = Utc::now();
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
        };

        let entry = JournalEntry::Upsert {
            record: record.clone(),
        };

        let mut state = self.state.write().await;
        let path = state.path.clone();
        tokio::task::spawn_blocking(move || append_entry(&path, &entry)).await??;

        state.index.insert(&record);
        state.records.insert(record.id.clone(), record.clone());
        state.journal_entries += 1;

        Ok(record)
    }

    /// Update an existing memory record, re-running DLP scanning on any modified text/tags.
    #[allow(dead_code)]
    pub async fn update(
        &self,
        id: &str,
        content: Option<&str>,
        scope: Option<MemoryScope>,
        tags: Option<Vec<String>>,
        source_client: Option<&str>,
    ) -> Result<Option<MemoryRecord>> {
        let mut state = self.state.write().await;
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
        };

        let entry = JournalEntry::Upsert {
            record: updated.clone(),
        };
        let path = state.path.clone();
        tokio::task::spawn_blocking(move || append_entry(&path, &entry)).await??;

        state.index.insert(&updated);
        state.records.insert(updated.id.clone(), updated.clone());
        state.journal_entries += 1;

        Ok(Some(updated))
    }

    /// Search memories using tokenized BM25 ranking and optional scope filtering.
    pub async fn search(
        &self,
        query: &str,
        scope_filter: Option<&MemoryScope>,
        limit: usize,
    ) -> Vec<MemorySearchResult> {
        let state = self.state.read().await;
        state
            .index
            .score_all(query, &state.records, scope_filter, limit)
    }

    /// Fetch a single memory record by ID.
    pub async fn get(&self, id: &str) -> Option<MemoryRecord> {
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

    /// Remove a memory by ID, appending a tombstone and compacting when stale lines accumulate.
    pub async fn forget(&self, id: &str) -> Result<bool> {
        let mut state = self.state.write().await;
        if !state.records.contains_key(id) {
            return Ok(false);
        }

        let entry = JournalEntry::Forget {
            id: id.to_string(),
            deleted_at: Utc::now(),
        };
        let path = state.path.clone();
        tokio::task::spawn_blocking(move || append_entry(&path, &entry)).await??;

        state.records.remove(id);
        state.index.remove(id);
        state.journal_entries += 1;

        let dead_entries = state.journal_entries.saturating_sub(state.records.len());
        if dead_entries >= COMPACT_MIN_DEAD_ENTRIES && dead_entries > state.records.len() {
            compact_locked(&mut state).await?;
        }

        Ok(true)
    }

    /// Compact the JSONL journal to active records only, preserving `0600` permissions.
    #[allow(dead_code)]
    pub async fn compact(&self) -> Result<()> {
        let mut state = self.state.write().await;
        compact_locked(&mut state).await
    }

    /// Return aggregate statistics for the memory store.
    pub async fn stats(&self) -> MemoryStats {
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
    let mut records: Vec<MemoryRecord> = state.records.values().cloned().collect();
    records.sort_by(|a, b| {
        a.created_at
            .cmp(&b.created_at)
            .then_with(|| a.id.cmp(&b.id))
    });
    let count = records.len();
    tokio::task::spawn_blocking(move || rewrite_store(&path, &records)).await??;
    state.journal_entries = count;
    Ok(())
}

fn load_store(path: &Path) -> Result<MemoryStoreState> {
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
    let mut journal_entries = 0usize;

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
                records.insert(record.id.clone(), record);
            }
            JournalEntry::Forget { id, .. } => {
                records.remove(&id);
            }
        }
    }

    let mut index = Bm25Index::default();
    for record in records.values() {
        index.insert(record);
    }

    Ok(MemoryStoreState {
        path: path.to_path_buf(),
        records,
        index,
        journal_entries,
    })
}

fn append_entry(path: &Path, entry: &JournalEntry) -> Result<()> {
    let mut file = open_append_0600(path)?;
    let line = serde_json::to_string(entry)?;
    writeln!(file, "{line}")?;
    file.flush()?;
    Ok(())
}

fn rewrite_store(path: &Path, records: &[MemoryRecord]) -> Result<()> {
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
        for rec in records {
            let entry = JournalEntry::Upsert {
                record: rec.clone(),
            };
            let line = serde_json::to_string(&entry)?;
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
}
