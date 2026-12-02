//! Cross-agent communication layering: Agent Bus, Blackboard, ACP router, and Herdr adapter.
//!
//! Provides a thread-safe local `AgentBus` with:
//! - Agent registration and discovery
//! - Direct and broadcast messaging with automatic outbound DLP redaction
//! - Per-agent bounded/drainable inboxes and shared Blackboard state
//! - Advisory workspace/resource locks with automatic TTL expiration
//! - Optional append-only JSONL persistence (`0600` permissions on Unix)

#![allow(dead_code)]

pub mod acp;
pub mod herdr;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use chrono::{SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::audit::{AuditEvent, AuditLogger};
use crate::policy::dlp::{DlpConfig, DlpHit, DlpRedactionMap, DlpScanner};

/// Errors produced by [`AgentBus`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentBusError {
    InvalidInput(String),
    UnknownAgent(String),
    LockContention {
        resource: String,
        current_owner: String,
        expires_at_utc: String,
    },
    NotLockOwner {
        resource: String,
        current_owner: String,
    },
    Persistence(String),
}

impl fmt::Display for AgentBusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid agent bus input: {msg}"),
            Self::UnknownAgent(id) => write!(f, "unknown target agent: {id}"),
            Self::LockContention {
                resource,
                current_owner,
                expires_at_utc,
            } => write!(
                f,
                "resource '{resource}' is locked by '{current_owner}' until {expires_at_utc}"
            ),
            Self::NotLockOwner {
                resource,
                current_owner,
            } => write!(
                f,
                "cannot release lock on '{resource}': owned by '{current_owner}'"
            ),
            Self::Persistence(msg) => write!(f, "agent bus persistence error: {msg}"),
        }
    }
}

impl std::error::Error for AgentBusError {}

/// Metadata describing an agent registered on [`AgentBus`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentRegistration {
    pub agent_id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub harness: String,
    #[serde(default)]
    pub workspace: Option<String>,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub registered_at_utc: String,
}

impl AgentRegistration {
    pub fn new(agent_id: impl Into<String>, harness: impl Into<String>) -> Self {
        let agent_id = agent_id.into();
        let harness = harness.into();
        Self {
            name: agent_id.clone(),
            agent_id,
            harness,
            workspace: None,
            capabilities: Vec::new(),
            registered_at_utc: String::new(),
        }
    }
}

/// Message routed through [`AgentBus`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentMessage {
    #[serde(default)]
    pub message_id: String,
    pub from_agent_id: String,
    #[serde(default)]
    pub to_agent_id: Option<String>,
    #[serde(default)]
    pub topic: Option<String>,
    pub content: String,
    #[serde(default)]
    pub metadata: Value,
    #[serde(default)]
    pub created_at_utc: String,
    #[serde(default)]
    pub dlp_redacted: bool,
}

impl AgentMessage {
    pub fn direct(
        from_agent_id: impl Into<String>,
        to_agent_id: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            message_id: String::new(),
            from_agent_id: from_agent_id.into(),
            to_agent_id: Some(to_agent_id.into()),
            topic: None,
            content: content.into(),
            metadata: Value::Null,
            created_at_utc: String::new(),
            dlp_redacted: false,
        }
    }

    pub fn broadcast(from_agent_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            message_id: String::new(),
            from_agent_id: from_agent_id.into(),
            to_agent_id: None,
            topic: None,
            content: content.into(),
            metadata: Value::Null,
            created_at_utc: String::new(),
            dlp_redacted: false,
        }
    }
}

/// Receipt returned from [`AgentBus::send`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SendReceipt {
    pub message_id: String,
    pub dlp_hits: Vec<DlpHit>,
    pub delivered_to: Vec<String>,
}

/// Advisory workspace/file lock held by an agent with automatic TTL expiration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceLock {
    pub resource: String,
    pub owner_agent_id: String,
    pub acquired_at_utc: String,
    pub expires_at_utc: String,
    pub expires_at_ms: i64,
    pub ttl_secs: u64,
}

/// Shared key-value Blackboard entry stored on [`AgentBus`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlackboardEntry {
    pub key: String,
    pub value: Value,
    pub author_agent_id: String,
    pub updated_at_utc: String,
    #[serde(default)]
    pub dlp_hits: Vec<DlpHit>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum BusJournalEntry {
    Register(AgentRegistration),
    Unregister {
        agent_id: String,
    },
    MessageSent {
        message: AgentMessage,
        delivered_to: Vec<String>,
    },
    InboxDrained {
        agent_id: String,
        message_ids: Vec<String>,
    },
    LockAcquired(WorkspaceLock),
    LockReleased {
        resource: String,
        owner_agent_id: String,
    },
    BlackboardSet(BlackboardEntry),
    BlackboardDeleted {
        key: String,
    },
}

#[derive(Debug, Default)]
struct AgentBusState {
    agents: BTreeMap<String, AgentRegistration>,
    inboxes: HashMap<String, VecDeque<AgentMessage>>,
    locks: BTreeMap<String, WorkspaceLock>,
    blackboard: BTreeMap<String, BlackboardEntry>,
}

impl AgentBusState {
    fn prune_expired_locks(&mut self, now_ms: i64) {
        self.locks.retain(|_, lock| lock.expires_at_ms > now_ms);
    }

    fn apply_journal_entry(&mut self, entry: BusJournalEntry, now_ms: i64) {
        match entry {
            BusJournalEntry::Register(reg) => {
                self.inboxes.entry(reg.agent_id.clone()).or_default();
                self.agents.insert(reg.agent_id.clone(), reg);
            }
            BusJournalEntry::Unregister { agent_id } => {
                self.agents.remove(&agent_id);
                self.inboxes.remove(&agent_id);
                self.locks.retain(|_, lock| lock.owner_agent_id != agent_id);
            }
            BusJournalEntry::MessageSent {
                message,
                delivered_to,
            } => {
                for target in delivered_to {
                    self.inboxes
                        .entry(target)
                        .or_default()
                        .push_back(message.clone());
                }
            }
            BusJournalEntry::InboxDrained {
                agent_id,
                message_ids,
            } => {
                if let Some(queue) = self.inboxes.get_mut(&agent_id) {
                    queue.retain(|m| !message_ids.iter().any(|id| id == &m.message_id));
                }
            }
            BusJournalEntry::LockAcquired(lock) => {
                if lock.expires_at_ms > now_ms {
                    self.locks.insert(lock.resource.clone(), lock);
                } else {
                    self.locks.remove(&lock.resource);
                }
            }
            BusJournalEntry::LockReleased {
                resource,
                owner_agent_id,
            } => {
                if let Some(existing) = self.locks.get(&resource) {
                    if existing.owner_agent_id == owner_agent_id {
                        self.locks.remove(&resource);
                    }
                }
            }
            BusJournalEntry::BlackboardSet(entry) => {
                self.blackboard.insert(entry.key.clone(), entry);
            }
            BusJournalEntry::BlackboardDeleted { key } => {
                self.blackboard.remove(&key);
            }
        }
    }
}

/// Thread-safe local Agent Bus and Blackboard with DLP redaction and advisory locks.
#[derive(Clone)]
pub struct AgentBus {
    inner: Arc<RwLock<AgentBusState>>,
    persistence_path: Option<PathBuf>,
    scanner: DlpScanner,
    audit: Option<AuditLogger>,
}

impl Default for AgentBus {
    fn default() -> Self {
        Self::new()
    }
}

impl AgentBus {
    /// Create an in-memory [`AgentBus`].
    pub fn new() -> Self {
        Self {
            inner: Arc::new(RwLock::new(AgentBusState::default())),
            persistence_path: None,
            scanner: DlpScanner::default(),
            audit: None,
        }
    }

    /// Open or create a JSONL-persisted [`AgentBus`] at `path` (`0600` on Unix).
    pub fn with_persistence(path: impl Into<PathBuf>) -> Result<Self, AgentBusError> {
        let path = path.into();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    AgentBusError::Persistence(format!(
                        "failed to create directory {}: {e}",
                        parent.display()
                    ))
                })?;
            }
        }

        let _ = open_append_0600(&path)?;

        let mut state = AgentBusState::default();
        let now_ms = Utc::now().timestamp_millis();
        if let Ok(file) = File::open(&path) {
            let reader = BufReader::new(file);
            for line in reader.lines().map_while(Result::ok) {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(entry) = serde_json::from_str::<BusJournalEntry>(trimmed) {
                    state.apply_journal_entry(entry, now_ms);
                }
            }
        }
        state.prune_expired_locks(now_ms);

        Ok(Self {
            inner: Arc::new(RwLock::new(state)),
            persistence_path: Some(path),
            scanner: DlpScanner::default(),
            audit: None,
        })
    }

    /// Override the [`DlpConfig`] used to redact outbound agent messages and blackboard entries.
    pub fn with_dlp_config(mut self, config: DlpConfig) -> Self {
        self.scanner = DlpScanner::new(config);
        self
    }

    /// Attach an [`AuditLogger`] to record redacted agent bus governance events.
    pub fn with_audit_logger(mut self, audit: AuditLogger) -> Self {
        self.audit = Some(audit);
        self
    }

    /// Path to the JSONL persistence file, if enabled.
    pub fn persistence_path(&self) -> Option<&Path> {
        self.persistence_path.as_deref()
    }

    /// Register or update an agent on the bus.
    pub fn register(
        &self,
        mut registration: AgentRegistration,
    ) -> Result<AgentRegistration, AgentBusError> {
        let agent_id = registration.agent_id.trim().to_string();
        if agent_id.is_empty() {
            return Err(AgentBusError::InvalidInput(
                "agent_id must not be empty".to_string(),
            ));
        }
        registration.agent_id = agent_id;
        if registration.name.trim().is_empty() {
            registration.name = registration.agent_id.clone();
        }
        if registration.registered_at_utc.trim().is_empty() {
            registration.registered_at_utc = now_rfc3339();
        }

        let mut state = self
            .inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state
            .inboxes
            .entry(registration.agent_id.clone())
            .or_default();
        state
            .agents
            .insert(registration.agent_id.clone(), registration.clone());
        self.persist_entry(&BusJournalEntry::Register(registration.clone()))?;
        drop(state);

        self.record_audit("agent_register", &registration.agent_id, &[], "allowed");
        Ok(registration)
    }

    /// Unregister an agent, clearing its inbox and releasing any locks it holds.
    pub fn unregister(&self, agent_id: &str) -> Result<bool, AgentBusError> {
        let agent_id = agent_id.trim();
        if agent_id.is_empty() {
            return Err(AgentBusError::InvalidInput(
                "agent_id must not be empty".to_string(),
            ));
        }

        let mut state = self
            .inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let existed = state.agents.remove(agent_id).is_some();
        state.inboxes.remove(agent_id);
        state
            .locks
            .retain(|_, lock| lock.owner_agent_id != agent_id);
        if existed {
            self.persist_entry(&BusJournalEntry::Unregister {
                agent_id: agent_id.to_string(),
            })?;
        }
        drop(state);

        if existed {
            self.record_audit("agent_unregister", agent_id, &[], "allowed");
        }
        Ok(existed)
    }

    /// List all currently registered agents in deterministic `agent_id` order.
    pub fn list_agents(&self) -> Vec<AgentRegistration> {
        let state = self
            .inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.agents.values().cloned().collect()
    }

    /// Look up a single registered agent by ID.
    pub fn get_agent(&self, agent_id: &str) -> Option<AgentRegistration> {
        let state = self
            .inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.agents.get(agent_id.trim()).cloned()
    }

    /// Send a direct message (when `to_agent_id` is `Some`) or broadcast (`None`).
    ///
    /// Automatically scans `content`, `topic`, and `metadata` with [`DlpScanner`]
    /// so detected secrets are replaced with `<<MYCEL_SEC_N>>` placeholders before
    /// delivery or JSONL persistence.
    pub fn send(&self, mut message: AgentMessage) -> Result<SendReceipt, AgentBusError> {
        let from = message.from_agent_id.trim().to_string();
        if from.is_empty() {
            return Err(AgentBusError::InvalidInput(
                "from_agent_id must not be empty".to_string(),
            ));
        }
        message.from_agent_id = from;

        if message.message_id.trim().is_empty() {
            message.message_id = Uuid::new_v4().to_string();
        }
        if message.created_at_utc.trim().is_empty() {
            message.created_at_utc = now_rfc3339();
        }

        // Redact any secrets before touching inboxes or disk.
        let mut map = DlpRedactionMap::new();
        let (mut hits, redacted_content) = self.scanner.scan_with_map(&message.content, &mut map);
        message.content = redacted_content;

        if let Some(topic) = message.topic.take() {
            let (mut topic_hits, redacted_topic) = self.scanner.scan_with_map(&topic, &mut map);
            hits.append(&mut topic_hits);
            message.topic = Some(redacted_topic);
        }

        if !message.metadata.is_null() {
            let (mut meta_hits, _) = self.scanner.scan_and_redact_json(&mut message.metadata);
            hits.append(&mut meta_hits);
        }

        message.dlp_redacted = !hits.is_empty();

        let target = message
            .to_agent_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        message.to_agent_id = target.clone();

        let mut state = self
            .inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let delivered_to: Vec<String> = match target {
            Some(ref target_id) => {
                if !state.agents.contains_key(target_id) {
                    return Err(AgentBusError::UnknownAgent(target_id.clone()));
                }
                state
                    .inboxes
                    .entry(target_id.clone())
                    .or_default()
                    .push_back(message.clone());
                vec![target_id.clone()]
            }
            None => {
                let recipients: Vec<String> = state
                    .agents
                    .keys()
                    .filter(|id| id.as_str() != message.from_agent_id)
                    .cloned()
                    .collect();
                for recipient in &recipients {
                    state
                        .inboxes
                        .entry(recipient.clone())
                        .or_default()
                        .push_back(message.clone());
                }
                recipients
            }
        };

        self.persist_entry(&BusJournalEntry::MessageSent {
            message: message.clone(),
            delivered_to: delivered_to.clone(),
        })?;
        drop(state);

        self.record_audit("agent_send", &message.from_agent_id, &hits, "allowed");

        Ok(SendReceipt {
            message_id: message.message_id,
            dlp_hits: hits,
            delivered_to,
        })
    }

    /// Drain up to `limit` pending messages from `agent_id`'s inbox in FIFO order.
    pub fn read_inbox(
        &self,
        agent_id: &str,
        limit: usize,
    ) -> Result<Vec<AgentMessage>, AgentBusError> {
        let agent_id = agent_id.trim();
        if agent_id.is_empty() {
            return Err(AgentBusError::InvalidInput(
                "agent_id must not be empty".to_string(),
            ));
        }
        if limit == 0 {
            return Ok(Vec::new());
        }

        let mut state = self
            .inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(queue) = state.inboxes.get_mut(agent_id) else {
            return Ok(Vec::new());
        };

        let take_count = limit.min(queue.len());
        let mut messages = Vec::with_capacity(take_count);
        let mut message_ids = Vec::with_capacity(take_count);
        for _ in 0..take_count {
            if let Some(msg) = queue.pop_front() {
                message_ids.push(msg.message_id.clone());
                messages.push(msg);
            }
        }

        if !message_ids.is_empty() {
            self.persist_entry(&BusJournalEntry::InboxDrained {
                agent_id: agent_id.to_string(),
                message_ids,
            })?;
        }

        Ok(messages)
    }

    /// Peek up to `limit` pending messages from `agent_id`'s inbox without removing them.
    pub fn peek_inbox(&self, agent_id: &str, limit: usize) -> Vec<AgentMessage> {
        let agent_id = agent_id.trim();
        if agent_id.is_empty() || limit == 0 {
            return Vec::new();
        }
        let state = self
            .inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state
            .inboxes
            .get(agent_id)
            .map(|q| q.iter().take(limit).cloned().collect())
            .unwrap_or_default()
    }

    /// Acquire or renew an advisory lock on `resource` for `ttl_secs` seconds.
    pub fn acquire_lock(
        &self,
        resource: &str,
        owner_agent_id: &str,
        ttl_secs: u64,
    ) -> Result<WorkspaceLock, AgentBusError> {
        self.acquire_lock_duration(resource, owner_agent_id, Duration::from_secs(ttl_secs))
    }

    /// Acquire or renew an advisory lock on `resource` with a [`Duration`] TTL.
    pub fn acquire_lock_duration(
        &self,
        resource: &str,
        owner_agent_id: &str,
        ttl: Duration,
    ) -> Result<WorkspaceLock, AgentBusError> {
        let resource = resource.trim().to_string();
        let owner = owner_agent_id.trim().to_string();
        if resource.is_empty() {
            return Err(AgentBusError::InvalidInput(
                "resource must not be empty".to_string(),
            ));
        }
        if owner.is_empty() {
            return Err(AgentBusError::InvalidInput(
                "owner_agent_id must not be empty".to_string(),
            ));
        }
        if ttl.is_zero() {
            return Err(AgentBusError::InvalidInput(
                "lock ttl must be greater than zero".to_string(),
            ));
        }

        let now = Utc::now();
        let now_ms = now.timestamp_millis();
        let ttl_ms = i64::try_from(ttl.as_millis()).unwrap_or(i64::MAX);
        let expires_at = now
            + chrono::TimeDelta::try_milliseconds(ttl_ms)
                .unwrap_or_else(|| chrono::TimeDelta::seconds(3600));
        let expires_at_ms = expires_at.timestamp_millis();

        let mut state = self
            .inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.prune_expired_locks(now_ms);

        if let Some(existing) = state.locks.get(&resource) {
            if existing.owner_agent_id != owner {
                self.record_audit("workspace_lock", &owner, &[], "denied");
                return Err(AgentBusError::LockContention {
                    resource,
                    current_owner: existing.owner_agent_id.clone(),
                    expires_at_utc: existing.expires_at_utc.clone(),
                });
            }
        }

        let lock = WorkspaceLock {
            resource: resource.clone(),
            owner_agent_id: owner.clone(),
            acquired_at_utc: now.to_rfc3339_opts(SecondsFormat::Millis, true),
            expires_at_utc: expires_at.to_rfc3339_opts(SecondsFormat::Millis, true),
            expires_at_ms,
            ttl_secs: ttl.as_secs(),
        };

        state.locks.insert(resource, lock.clone());
        self.persist_entry(&BusJournalEntry::LockAcquired(lock.clone()))?;
        drop(state);

        self.record_audit("workspace_lock", &owner, &[], "allowed");
        Ok(lock)
    }

    /// Release an advisory lock held by `owner_agent_id`.
    ///
    /// Returns `Ok(true)` if released, `Ok(false)` if unlocked/expired, or
    /// `Err(AgentBusError::NotLockOwner)` if held by a different agent.
    pub fn release_lock(
        &self,
        resource: &str,
        owner_agent_id: &str,
    ) -> Result<bool, AgentBusError> {
        let resource = resource.trim();
        let owner = owner_agent_id.trim();
        if resource.is_empty() || owner.is_empty() {
            return Err(AgentBusError::InvalidInput(
                "resource and owner_agent_id must not be empty".to_string(),
            ));
        }

        let now_ms = Utc::now().timestamp_millis();
        let mut state = self
            .inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.prune_expired_locks(now_ms);

        match state.locks.get(resource) {
            None => Ok(false),
            Some(existing) if existing.owner_agent_id != owner => {
                Err(AgentBusError::NotLockOwner {
                    resource: resource.to_string(),
                    current_owner: existing.owner_agent_id.clone(),
                })
            }
            Some(_) => {
                state.locks.remove(resource);
                self.persist_entry(&BusJournalEntry::LockReleased {
                    resource: resource.to_string(),
                    owner_agent_id: owner.to_string(),
                })?;
                Ok(true)
            }
        }
    }

    /// Return all currently active (non-expired) workspace locks.
    pub fn list_locks(&self) -> Vec<WorkspaceLock> {
        let now_ms = Utc::now().timestamp_millis();
        let mut state = self
            .inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.prune_expired_locks(now_ms);
        state.locks.values().cloned().collect()
    }

    /// Write a shared Blackboard key-value entry, running DLP redaction on `value`.
    pub fn blackboard_set(
        &self,
        key: &str,
        mut value: Value,
        author_agent_id: &str,
    ) -> Result<BlackboardEntry, AgentBusError> {
        let key = key.trim().to_string();
        let author = author_agent_id.trim().to_string();
        if key.is_empty() || author.is_empty() {
            return Err(AgentBusError::InvalidInput(
                "blackboard key and author_agent_id must not be empty".to_string(),
            ));
        }

        let (hits, _) = self.scanner.scan_and_redact_json(&mut value);
        let entry = BlackboardEntry {
            key: key.clone(),
            value,
            author_agent_id: author.clone(),
            updated_at_utc: now_rfc3339(),
            dlp_hits: hits.clone(),
        };

        let mut state = self
            .inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.blackboard.insert(key, entry.clone());
        self.persist_entry(&BusJournalEntry::BlackboardSet(entry.clone()))?;
        drop(state);

        self.record_audit("blackboard_set", &author, &hits, "allowed");
        Ok(entry)
    }

    /// Read a shared Blackboard entry by key.
    pub fn blackboard_get(&self, key: &str) -> Option<BlackboardEntry> {
        let state = self
            .inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.blackboard.get(key.trim()).cloned()
    }

    /// List Blackboard entries, optionally filtered by key prefix.
    pub fn blackboard_list(&self, prefix: Option<&str>) -> Vec<BlackboardEntry> {
        let state = self
            .inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state
            .blackboard
            .values()
            .filter(|entry| prefix.is_none_or(|p| entry.key.starts_with(p)))
            .cloned()
            .collect()
    }

    /// Remove a Blackboard entry by key.
    pub fn blackboard_delete(&self, key: &str) -> Result<bool, AgentBusError> {
        let key = key.trim();
        if key.is_empty() {
            return Ok(false);
        }
        let mut state = self
            .inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let removed = state.blackboard.remove(key).is_some();
        if removed {
            self.persist_entry(&BusJournalEntry::BlackboardDeleted {
                key: key.to_string(),
            })?;
        }
        Ok(removed)
    }

    fn persist_entry(&self, entry: &BusJournalEntry) -> Result<(), AgentBusError> {
        let Some(path) = &self.persistence_path else {
            return Ok(());
        };
        let line = serde_json::to_string(entry)
            .map_err(|e| AgentBusError::Persistence(format!("serialize failed: {e}")))?;
        let mut file = open_append_0600(path)?;
        let _lock = BusFileLock::exclusive(path)?;
        writeln!(file, "{line}")
            .map_err(|e| AgentBusError::Persistence(format!("write failed: {e}")))?;
        file.sync_data()
            .map_err(|e| AgentBusError::Persistence(format!("sync failed: {e}")))?;
        Ok(())
    }

    /// Reload live state from `agent_bus.jsonl` under a shared `flock` (multi-process coherence).
    pub fn reload_from_disk(&self) -> Result<(), AgentBusError> {
        let Some(path) = &self.persistence_path else {
            return Ok(());
        };
        let _lock = BusFileLock::shared(path)?;
        let mut fresh = AgentBusState::default();
        let now_ms = Utc::now().timestamp_millis();
        if let Ok(file) = File::open(path) {
            let reader = BufReader::new(file);
            for line in reader.lines().map_while(Result::ok) {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(entry) = serde_json::from_str::<BusJournalEntry>(trimmed) {
                    fresh.apply_journal_entry(entry, now_ms);
                }
            }
        }
        fresh.prune_expired_locks(now_ms);
        let mut guard = self
            .inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = fresh;
        Ok(())
    }

    /// Atomically compact `agent_bus.jsonl` to only current live agents, unread inbox messages,
    /// non-expired locks, and live blackboard entries under an exclusive `flock` (`0600` perms).
    pub fn compact(&self) -> Result<usize, AgentBusError> {
        let Some(path) = &self.persistence_path else {
            return Ok(0);
        };
        let _lock = BusFileLock::exclusive(path)?;
        let now_ms = Utc::now().timestamp_millis();
        let entries = {
            let mut state = self
                .inner
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.prune_expired_locks(now_ms);
            let mut out = Vec::new();
            for agent in state.agents.values() {
                out.push(BusJournalEntry::Register(agent.clone()));
            }
            for (agent_id, queue) in &state.inboxes {
                for msg in queue {
                    out.push(BusJournalEntry::MessageSent {
                        message: msg.clone(),
                        delivered_to: vec![agent_id.clone()],
                    });
                }
            }
            for lock in state.locks.values() {
                out.push(BusJournalEntry::LockAcquired(lock.clone()));
            }
            for bb in state.blackboard.values() {
                out.push(BusJournalEntry::BlackboardSet(bb.clone()));
            }
            out
        };

        let tmp = path.with_extension(format!("jsonl.tmp.{}", std::process::id()));
        {
            let mut opts = OpenOptions::new();
            opts.create(true).write(true).truncate(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut f = opts.open(&tmp).map_err(|e| {
                AgentBusError::Persistence(format!("compact open {} failed: {e}", tmp.display()))
            })?;
            for entry in &entries {
                let line = serde_json::to_string(entry)
                    .map_err(|e| AgentBusError::Persistence(format!("serialize failed: {e}")))?;
                writeln!(f, "{line}")
                    .map_err(|e| AgentBusError::Persistence(format!("write failed: {e}")))?;
            }
            f.sync_data()
                .map_err(|e| AgentBusError::Persistence(format!("sync failed: {e}")))?;
        }
        std::fs::rename(&tmp, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            AgentBusError::Persistence(format!("compact rename failed: {e}"))
        })?;
        Ok(entries.len())
    }

    fn record_audit(&self, event_type: &str, client_id: &str, hits: &[DlpHit], outcome: &str) {
        let Some(audit) = &self.audit else {
            return;
        };
        let mut ev = AuditEvent::new(event_type, outcome);
        ev.client_id = client_id.to_string();
        ev.dlp_hits = hits.iter().map(|h| h.kind.as_str().to_string()).collect();
        let _ = audit.log(ev);
    }
}

struct BusFileLock {
    #[cfg(unix)]
    file: File,
}

impl BusFileLock {
    fn lock_path(path: &Path) -> PathBuf {
        let mut os = path.as_os_str().to_os_string();
        os.push(".lock");
        PathBuf::from(os)
    }

    fn exclusive(path: &Path) -> Result<Self, AgentBusError> {
        Self::acquire(path, true)
    }

    fn shared(path: &Path) -> Result<Self, AgentBusError> {
        Self::acquire(path, false)
    }

    fn acquire(path: &Path, exclusive: bool) -> Result<Self, AgentBusError> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            use std::os::unix::io::AsRawFd;
            let lock_p = Self::lock_path(path);
            let file = OpenOptions::new()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .mode(0o600)
                .open(&lock_p)
                .map_err(|e| {
                    AgentBusError::Persistence(format!(
                        "failed to open lock {}: {e}",
                        lock_p.display()
                    ))
                })?;
            let arg = if exclusive {
                nix::fcntl::FlockArg::LockExclusive
            } else {
                nix::fcntl::FlockArg::LockShared
            };
            nix::fcntl::flock(file.as_raw_fd(), arg)
                .map_err(|e| AgentBusError::Persistence(format!("flock failed: {e}")))?;
            Ok(Self { file })
        }
        #[cfg(not(unix))]
        {
            let _ = (path, exclusive);
            Ok(Self {})
        }
    }
}

#[cfg(unix)]
impl Drop for BusFileLock {
    fn drop(&mut self) {
        use std::os::unix::io::AsRawFd;
        let _ = nix::fcntl::flock(self.file.as_raw_fd(), nix::fcntl::FlockArg::Unlock);
    }
}

fn now_rfc3339() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true)
}

fn open_append_0600(path: &Path) -> Result<File, AgentBusError> {
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts.open(path).map_err(|e| {
        AgentBusError::Persistence(format!("failed to open {}: {e}", path.display()))
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))
            .map_err(|e| {
                AgentBusError::Persistence(format!(
                    "failed to set 0600 permissions on {}: {e}",
                    path.display()
                ))
            })?;
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::dlp::SecretKind;

    #[test]
    fn test_agent_registration_direct_inbox_and_broadcast() {
        let bus = AgentBus::new();

        bus.register(AgentRegistration::new("agent-a", "claude-code"))
            .unwrap();
        bus.register(AgentRegistration::new("agent-b", "opencode"))
            .unwrap();
        bus.register(AgentRegistration::new("agent-c", "pi"))
            .unwrap();

        let agents = bus.list_agents();
        assert_eq!(agents.len(), 3);
        assert_eq!(agents[0].agent_id, "agent-a");
        assert_eq!(agents[1].agent_id, "agent-b");
        assert_eq!(agents[2].agent_id, "agent-c");

        // Direct send reaches only the target agent.
        let direct = bus
            .send(AgentMessage::direct(
                "agent-a",
                "agent-b",
                "please review PR #42",
            ))
            .unwrap();
        assert_eq!(direct.delivered_to, vec!["agent-b"]);
        assert!(direct.dlp_hits.is_empty());

        // Broadcast reaches all registered agents except the sender.
        let bcast = bus
            .send(AgentMessage::broadcast("agent-a", "cargo test passed"))
            .unwrap();
        assert_eq!(bcast.delivered_to, vec!["agent-b", "agent-c"]);

        // Peek leaves messages intact; read_inbox drains up to limit in FIFO order.
        let peeked = bus.peek_inbox("agent-b", 10);
        assert_eq!(peeked.len(), 2);
        assert_eq!(peeked[0].content, "please review PR #42");
        assert_eq!(peeked[1].content, "cargo test passed");

        let first = bus.read_inbox("agent-b", 1).unwrap();
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].content, "please review PR #42");

        let remaining = bus.read_inbox("agent-b", 10).unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].content, "cargo test passed");
        assert!(bus.read_inbox("agent-b", 10).unwrap().is_empty());

        let c_msgs = bus.read_inbox("agent-c", 10).unwrap();
        assert_eq!(c_msgs.len(), 1);
        assert_eq!(c_msgs[0].content, "cargo test passed");

        assert!(bus.read_inbox("agent-a", 10).unwrap().is_empty());

        // Sending to an unregistered agent fails cleanly.
        let err = bus
            .send(AgentMessage::direct("agent-a", "missing-agent", "hi"))
            .unwrap_err();
        assert_eq!(
            err,
            AgentBusError::UnknownAgent("missing-agent".to_string())
        );

        assert!(bus.unregister("agent-c").unwrap());
        assert!(!bus.unregister("agent-c").unwrap());
        assert_eq!(bus.list_agents().len(), 2);
    }

    #[test]
    fn test_dlp_secret_redaction_on_agent_send_and_persistence() {
        let dir = std::env::temp_dir().join(format!("mycel-agent-bus-{}", Uuid::new_v4()));
        let journal_path = dir.join("agent_bus.jsonl");

        let audit = AuditLogger::in_memory();
        let bus = AgentBus::with_persistence(&journal_path)
            .unwrap()
            .with_audit_logger(audit.clone());

        bus.register(AgentRegistration::new("planner", "pi"))
            .unwrap();
        bus.register(AgentRegistration::new("worker", "opencode"))
            .unwrap();

        let openai_secret = "sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWx";
        let github_secret = "ghp_1234567890abcdefABCDEF1234567890abcd";

        let mut msg = AgentMessage::direct(
            "planner",
            "worker",
            format!("Use key {openai_secret} to inspect repo"),
        );
        msg.metadata = serde_json::json!({ "token": github_secret });

        let receipt = bus.send(msg).unwrap();
        assert_eq!(receipt.dlp_hits.len(), 2);
        assert_eq!(receipt.dlp_hits[0].kind, SecretKind::OpenAiKey);
        assert_eq!(receipt.dlp_hits[1].kind, SecretKind::GitHubToken);
        assert_eq!(receipt.delivered_to, vec!["worker"]);

        // Reopen persisted bus to verify JSONL replay restores redacted state without leaking secrets.
        let reopened = AgentBus::with_persistence(&journal_path).unwrap();
        let inbox = reopened.read_inbox("worker", 10).unwrap();
        assert_eq!(inbox.len(), 1);
        assert!(inbox[0].dlp_redacted);
        assert!(!inbox[0].content.contains(openai_secret));
        assert!(inbox[0].content.contains("<<MYCEL_SEC_1>>"));
        assert!(!inbox[0].metadata.to_string().contains(github_secret));

        let disk = std::fs::read_to_string(&journal_path).unwrap();
        assert!(!disk.contains(openai_secret));
        assert!(!disk.contains(github_secret));

        let stats = audit.stats();
        assert!(stats.dlp_hits_total >= 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_workspace_lock_contention_and_ttl_expiration() {
        let bus = AgentBus::new();

        // Acquire lock for agent-a.
        let lock = bus
            .acquire_lock("/repo/src/main.rs", "agent-a", 60)
            .unwrap();
        assert_eq!(lock.owner_agent_id, "agent-a");
        assert_eq!(bus.list_locks().len(), 1);

        // Contention from agent-b fails cleanly.
        let err = bus
            .acquire_lock("/repo/src/main.rs", "agent-b", 60)
            .unwrap_err();
        assert!(matches!(
            err,
            AgentBusError::LockContention {
                ref resource,
                ref current_owner,
                ..
            } if resource == "/repo/src/main.rs" && current_owner == "agent-a"
        ));

        // Non-owner cannot release lock.
        let release_err = bus
            .release_lock("/repo/src/main.rs", "agent-b")
            .unwrap_err();
        assert!(matches!(
            release_err,
            AgentBusError::NotLockOwner {
                ref current_owner,
                ..
            } if current_owner == "agent-a"
        ));

        // Re-entrant renewal by same owner succeeds.
        bus.acquire_lock("/repo/src/main.rs", "agent-a", 120)
            .unwrap();

        // Owner can release, allowing agent-b to acquire.
        assert!(bus.release_lock("/repo/src/main.rs", "agent-a").unwrap());
        assert!(!bus.release_lock("/repo/src/main.rs", "agent-a").unwrap());

        // Short TTL expires automatically and frees the resource for another agent.
        bus.acquire_lock_duration("/repo/Cargo.toml", "agent-b", Duration::from_millis(25))
            .unwrap();
        std::thread::sleep(Duration::from_millis(45));

        assert!(bus.list_locks().is_empty());
        let acquired = bus.acquire_lock("/repo/Cargo.toml", "agent-a", 30).unwrap();
        assert_eq!(acquired.owner_agent_id, "agent-a");
    }

    #[test]
    fn test_blackboard_redacts_secrets() {
        let bus = AgentBus::new();
        let entry = bus
            .blackboard_set(
                "deploy/config",
                serde_json::json!({ "aws_key": "AKIAIOSFODNN7EXAMPLE", "env": "staging" }),
                "agent-a",
            )
            .unwrap();

        assert_eq!(entry.dlp_hits.len(), 1);
        assert_eq!(entry.value["aws_key"], "<<MYCEL_SEC_1>>");
        assert_eq!(entry.value["env"], "staging");

        let fetched = bus.blackboard_get("deploy/config").unwrap();
        assert_eq!(fetched.value["aws_key"], "<<MYCEL_SEC_1>>");
        assert_eq!(bus.blackboard_list(Some("deploy/")).len(), 1);
        assert!(bus.blackboard_delete("deploy/config").unwrap());
        assert!(bus.blackboard_get("deploy/config").is_none());
    }
}
