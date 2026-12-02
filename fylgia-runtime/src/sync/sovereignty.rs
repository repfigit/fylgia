//! Sovereign lifecycle operations: peer revocation, encrypted archive export/restore,
//! and secure local state wiping (`fylgia mesh revoke`, `fylgia export`, `fylgia nuke`).

#![allow(dead_code)]

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::num::NonZeroU32;
use std::path::{Component, Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use chacha20poly1305::{
    aead::{Aead, KeyInit, Payload},
    ChaCha20Poly1305,
};
use chrono::{DateTime, Utc};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::{restrict_to_owner, PersistedPeerMeta, PersistedTrustedPeers, TrustedPeersFile};

const ARCHIVE_MAGIC: &str = "fylgia-sovereign-archive-v1";
const ARCHIVE_KDF: &str = "pbkdf2-hmac-sha256";
const ARCHIVE_KDF_ITERATIONS: u32 = 100_000;
const ARCHIVE_FORMAT_VERSION: u32 = 1;
const MAX_ARCHIVE_FILES: usize = 4096;
const MAX_ARCHIVE_PLAINTEXT_BYTES: u64 = 128 * 1024 * 1024;
const WIPE_CHUNK_SIZE: usize = 8192;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RevokedPeerEntry {
    pub device_id: String,
    pub revoked_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct PersistedRevokedPeers {
    #[serde(default)]
    pub revoked_peers: Vec<RevokedPeerEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RevokeReport {
    pub device_id: String,
    pub removed_from_trusted: bool,
    pub already_revoked: bool,
    pub revoked_at: DateTime<Utc>,
    pub trusted_peers_path: PathBuf,
    pub revoked_peers_path: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArchiveEntry {
    pub relative_path: String,
    pub contents_b64: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SovereignArchivePayload {
    pub format_version: u32,
    pub created_at: DateTime<Utc>,
    pub entries: Vec<ArchiveEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SovereignArchiveEnvelope {
    pub magic: String,
    pub kdf: String,
    pub iterations: u32,
    pub salt_b64: String,
    pub nonce_b64: String,
    pub ciphertext_b64: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExportReport {
    pub output_path: PathBuf,
    pub files_exported: usize,
    pub total_plaintext_bytes: u64,
    pub archive_bytes: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NukePaths {
    pub data_dir: Option<PathBuf>,
    pub config_dir: Option<PathBuf>,
    pub device_key: Option<PathBuf>,
    pub proxy_token: Option<PathBuf>,
    pub env_file: Option<PathBuf>,
    pub memory_journal: Option<PathBuf>,
    pub spend_ledger: Option<PathBuf>,
    pub trusted_peers: Option<PathBuf>,
    pub revoked_peers: Option<PathBuf>,
    pub extra_files: Vec<PathBuf>,
}

impl NukePaths {
    /// Construct standard Fylgia/Mycel paths rooted at `data_dir` and `config_dir`.
    pub fn from_dirs(data_dir: &Path, config_dir: &Path) -> Self {
        Self {
            data_dir: Some(data_dir.to_path_buf()),
            config_dir: Some(config_dir.to_path_buf()),
            device_key: Some(data_dir.join("device_key")),
            proxy_token: Some(config_dir.join("proxy.token")),
            env_file: Some(config_dir.join("env")),
            memory_journal: Some(data_dir.join("memory.jsonl")),
            spend_ledger: Some(data_dir.join("cloud_spend.json")),
            trusted_peers: Some(data_dir.join("trusted_peers.json")),
            revoked_peers: Some(data_dir.join("revoked_peers.json")),
            extra_files: vec![
                data_dir.join("spend.json"),
                data_dir.join("audit.jsonl"),
                data_dir.join("saar_bandit.json"),
                data_dir.join("sync_log.jsonl"),
                config_dir.join("config.toml"),
            ],
        }
    }

    fn all_targets(&self) -> Vec<PathBuf> {
        let mut seen = BTreeSet::new();
        let mut add = |p: PathBuf| {
            seen.insert(p);
        };

        if let Some(p) = &self.device_key {
            add(p.clone());
        } else if let Some(d) = &self.data_dir {
            add(d.join("device_key"));
        }

        if let Some(p) = &self.proxy_token {
            add(p.clone());
        } else if let Some(c) = &self.config_dir {
            add(c.join("proxy.token"));
        }

        if let Some(p) = &self.env_file {
            add(p.clone());
        } else if let Some(c) = &self.config_dir {
            add(c.join("env"));
        }

        if let Some(p) = &self.memory_journal {
            add(p.clone());
        } else if let Some(d) = &self.data_dir {
            add(d.join("memory.jsonl"));
        }

        if let Some(p) = &self.spend_ledger {
            add(p.clone());
        } else if let Some(d) = &self.data_dir {
            add(d.join("spend.json"));
        }

        if let Some(p) = &self.trusted_peers {
            add(p.clone());
        } else if let Some(d) = &self.data_dir {
            add(d.join("trusted_peers.json"));
        }

        if let Some(p) = &self.revoked_peers {
            add(p.clone());
        } else if let Some(d) = &self.data_dir {
            add(d.join("revoked_peers.json"));
        }

        for extra in &self.extra_files {
            add(extra.clone());
        }

        seen.into_iter().collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NukeTargetResult {
    pub path: PathBuf,
    pub existed: bool,
    pub bytes_wiped: u64,
    pub deleted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NukeReport {
    pub dry_run: bool,
    pub wiped_count: usize,
    pub total_bytes_wiped: u64,
    pub targets: Vec<NukeTargetResult>,
}

/// Derive the `revoked_peers.json` path adjacent to `trusted_peers.json`.
pub fn revoked_peers_path_for(trusted_peers_path: &Path) -> PathBuf {
    let parent = trusted_peers_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    parent.join("revoked_peers.json")
}

/// Load the set of revoked peer IDs from `revoked_peers.json`.
pub fn load_revoked_peer_ids(revoked_peers_path: &Path) -> Result<HashSet<String>> {
    let persisted = load_revoked_peers_file(revoked_peers_path)?;
    Ok(persisted
        .revoked_peers
        .into_iter()
        .map(|entry| entry.device_id)
        .collect())
}

fn load_revoked_peers_file(path: &Path) -> Result<PersistedRevokedPeers> {
    if !path.exists() {
        return Ok(PersistedRevokedPeers::default());
    }
    restrict_to_owner(path)?;
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read revoked peers at {}", path.display()))?;
    if raw.trim().is_empty() {
        return Ok(PersistedRevokedPeers::default());
    }
    let parsed: PersistedRevokedPeers = serde_json::from_str(&raw)
        .with_context(|| format!("Failed to parse revoked peers JSON at {}", path.display()))?;
    Ok(parsed)
}

fn write_bytes_atomically_0600(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)
        .with_context(|| format!("Failed to create directory {}", parent.display()))?;

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("sovereign.tmp");
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}", Uuid::new_v4()));

    let write_res = (|| -> Result<()> {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts
            .open(&tmp_path)
            .with_context(|| format!("Failed to create temp file {}", tmp_path.display()))?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600))?;
        }
        std::fs::rename(&tmp_path, path)
            .with_context(|| format!("Failed to atomically write {}", path.display()))?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }

    Ok(())
}

fn load_raw_trusted_peers(path: &Path) -> Result<PersistedTrustedPeers> {
    if !path.exists() {
        return Ok(PersistedTrustedPeers::default());
    }
    restrict_to_owner(path)?;
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read trusted peers at {}", path.display()))?;
    if raw.trim().is_empty() {
        return Ok(PersistedTrustedPeers::default());
    }
    match serde_json::from_str::<TrustedPeersFile>(&raw) {
        Ok(TrustedPeersFile::Structured(s)) => Ok(s),
        Ok(TrustedPeersFile::LegacyList(list)) => Ok(PersistedTrustedPeers {
            trusted_peers: list,
            peers: HashMap::<String, PersistedPeerMeta>::new(),
        }),
        Err(e) => Err(anyhow!(
            "Failed to parse trusted peers file {}: {}",
            path.display(),
            e
        )),
    }
}

/// Atomically remove `device_id` from `trusted_peers.json` and persist it in
/// `revoked_peers.json` (`0600`) so stale gossip cannot silently re-add it.
pub fn revoke_peer(trusted_peers_path: &Path, device_id: &str) -> Result<RevokeReport> {
    let clean_id = device_id.trim();
    if clean_id.is_empty() {
        bail!("Device ID to revoke cannot be empty");
    }

    let mut trusted = load_raw_trusted_peers(trusted_peers_path)?;
    let prev_list_len = trusted.trusted_peers.len();
    trusted.trusted_peers.retain(|id| id.trim() != clean_id);
    let removed_meta = trusted.peers.remove(clean_id).is_some();
    let removed_from_trusted = trusted.trusted_peers.len() < prev_list_len || removed_meta;

    if trusted_peers_path.exists() || removed_from_trusted {
        let trusted_json = serde_json::to_string_pretty(&trusted)
            .context("Failed to serialize updated trusted_peers.json")?;
        write_bytes_atomically_0600(trusted_peers_path, trusted_json.as_bytes())?;
    }

    let revoked_path = revoked_peers_path_for(trusted_peers_path);
    let mut revoked = load_revoked_peers_file(&revoked_path)?;
    let existing = revoked
        .revoked_peers
        .iter()
        .find(|entry| entry.device_id == clean_id)
        .cloned();

    let (already_revoked, revoked_at) = match existing {
        Some(entry) => (true, entry.revoked_at),
        None => {
            let now = Utc::now();
            revoked.revoked_peers.push(RevokedPeerEntry {
                device_id: clean_id.to_string(),
                revoked_at: now,
            });
            revoked
                .revoked_peers
                .sort_by(|a, b| a.device_id.cmp(&b.device_id));
            let revoked_json = serde_json::to_string_pretty(&revoked)
                .context("Failed to serialize revoked_peers.json")?;
            write_bytes_atomically_0600(&revoked_path, revoked_json.as_bytes())?;
            (false, now)
        }
    };

    Ok(RevokeReport {
        device_id: clean_id.to_string(),
        removed_from_trusted,
        already_revoked,
        revoked_at,
        trusted_peers_path: trusted_peers_path.to_path_buf(),
        revoked_peers_path: revoked_path,
    })
}

fn archive_aad(magic: &str, kdf: &str, iterations: u32, salt: &[u8], nonce: &[u8]) -> Vec<u8> {
    let mut aad = Vec::with_capacity(64 + salt.len() + nonce.len());
    aad.extend_from_slice(magic.as_bytes());
    aad.push(b'|');
    aad.extend_from_slice(kdf.as_bytes());
    aad.push(b'|');
    aad.extend_from_slice(&iterations.to_be_bytes());
    aad.extend_from_slice(salt);
    aad.extend_from_slice(nonce);
    aad
}

fn derive_archive_key(passphrase: &str, salt: &[u8], iterations: u32) -> Result<[u8; 32]> {
    let iter_nz =
        NonZeroU32::new(iterations).ok_or_else(|| anyhow!("Archive KDF iterations must be > 0"))?;
    let mut key = [0u8; 32];
    ring::pbkdf2::derive(
        ring::pbkdf2::PBKDF2_HMAC_SHA256,
        iter_nz,
        salt,
        passphrase.as_bytes(),
        &mut key,
    );
    Ok(key)
}

fn is_safe_relative_path(rel: &Path) -> bool {
    !rel.is_absolute()
        && rel.components().all(|c| match c {
            Component::Normal(_) => true,
            Component::CurDir => true,
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => false,
        })
}

fn collect_archive_files(
    root: &Path,
    current: &Path,
    excluded_output: Option<&Path>,
    out: &mut Vec<(String, Vec<u8>)>,
    total_bytes: &mut u64,
) -> Result<()> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(current)
        .with_context(|| format!("Failed to read directory {}", current.display()))?
        .filter_map(|res| res.ok().map(|e| e.path()))
        .collect();
    entries.sort();

    for path in entries {
        let meta = std::fs::symlink_metadata(&path)
            .with_context(|| format!("Failed to stat {}", path.display()))?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if let Some(excluded) = excluded_output {
            if path == excluded {
                continue;
            }
        }
        let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if file_name.starts_with('.') && file_name.contains(".tmp.") {
            continue;
        }
        if meta.is_dir() {
            collect_archive_files(root, &path, excluded_output, out, total_bytes)?;
            continue;
        }
        if !meta.is_file() {
            continue;
        }
        if out.len() >= MAX_ARCHIVE_FILES {
            bail!(
                "Archive exceeds maximum supported file count ({})",
                MAX_ARCHIVE_FILES
            );
        }
        let rel = path
            .strip_prefix(root)
            .with_context(|| format!("Failed to compute relative path for {}", path.display()))?;
        if !is_safe_relative_path(rel) {
            continue;
        }
        let data = std::fs::read(&path)
            .with_context(|| format!("Failed to read {} for archive", path.display()))?;
        *total_bytes = total_bytes.saturating_add(data.len() as u64);
        if *total_bytes > MAX_ARCHIVE_PLAINTEXT_BYTES {
            bail!(
                "Archive plaintext exceeds maximum limit ({} bytes)",
                MAX_ARCHIVE_PLAINTEXT_BYTES
            );
        }
        let rel_str = rel
            .components()
            .filter_map(|c| match c {
                Component::Normal(os) => os.to_str(),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("/");
        if !rel_str.is_empty() {
            out.push((rel_str, data));
        }
    }

    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportReport {
    pub archive_path: PathBuf,
    pub files_restored: usize,
    pub files_skipped: usize,
    pub total_bytes_restored: u64,
}

/// Export local Fylgia state across one or more data directories plus an optional config
/// directory (`config.toml`, `proxy.token`, `env`) into a single encrypted archive (`0600`).
pub fn export_sovereign_archive_with_config(
    data_dirs: &[&Path],
    config_dir: Option<&Path>,
    output_path: &Path,
    passphrase: &str,
) -> Result<ExportReport> {
    if passphrase.is_empty() {
        bail!("Export passphrase cannot be empty");
    }

    let excluded_output = output_path
        .canonicalize()
        .ok()
        .or_else(|| Some(output_path.to_path_buf()));

    let mut seen_rel: BTreeSet<String> = BTreeSet::new();
    let mut raw_files: Vec<(String, Vec<u8>)> = Vec::new();
    let mut total_plaintext_bytes = 0u64;
    let mut any_dir_exists = false;

    for dir in data_dirs {
        if dir.exists() && dir.is_dir() {
            any_dir_exists = true;
            let mut dir_files = Vec::new();
            let mut dir_bytes = 0u64;
            collect_archive_files(
                dir,
                dir,
                excluded_output.as_deref(),
                &mut dir_files,
                &mut dir_bytes,
            )?;
            for (rel, data) in dir_files {
                if seen_rel.insert(rel.clone()) {
                    total_plaintext_bytes += data.len() as u64;
                    raw_files.push((rel, data));
                }
            }
        }
    }

    if let Some(cfg_dir) = config_dir {
        if cfg_dir.exists() && cfg_dir.is_dir() {
            any_dir_exists = true;
            let mut cfg_files = Vec::new();
            let mut cfg_bytes = 0u64;
            collect_archive_files(
                cfg_dir,
                cfg_dir,
                excluded_output.as_deref(),
                &mut cfg_files,
                &mut cfg_bytes,
            )?;
            for (rel, data) in cfg_files {
                let prefixed = format!("config/{rel}");
                if seen_rel.insert(prefixed.clone()) {
                    total_plaintext_bytes += data.len() as u64;
                    raw_files.push((prefixed, data));
                }
            }
        }
    }

    if !any_dir_exists {
        bail!("No existing Fylgia data or config directory found to export");
    }

    write_encrypted_archive(raw_files, total_plaintext_bytes, output_path, passphrase)
}

/// Restore a sovereign archive produced by `export_sovereign_archive` or
/// `export_sovereign_archive_with_config` into `data_dir` (and `config_dir` for `config/*`
/// entries) with `0600` file permissions.
pub fn import_sovereign_archive(
    archive_path: &Path,
    data_dir: &Path,
    config_dir: Option<&Path>,
    passphrase: &str,
    force: bool,
) -> Result<ImportReport> {
    let payload = decrypt_sovereign_archive(archive_path, passphrase)?;
    let mut files_restored = 0usize;
    let mut files_skipped = 0usize;
    let mut total_bytes_restored = 0u64;

    for entry in &payload.entries {
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(entry.contents_b64.trim())
            .with_context(|| {
                format!(
                    "Invalid base64 payload for archive entry '{}'",
                    entry.relative_path
                )
            })?;

        let dest = if let Some(cfg_rel) = entry.relative_path.strip_prefix("config/") {
            let rel_path = Path::new(cfg_rel);
            if !is_safe_relative_path(rel_path) || cfg_rel.is_empty() {
                bail!("Unsafe config path '{}' in archive", entry.relative_path);
            }
            match config_dir {
                Some(cdir) => cdir.join(rel_path),
                None => data_dir.join(&entry.relative_path),
            }
        } else {
            data_dir.join(&entry.relative_path)
        };

        if dest.exists() && !force {
            files_skipped += 1;
            continue;
        }
        write_bytes_atomically_0600(&dest, &bytes)?;
        files_restored += 1;
        total_bytes_restored += bytes.len() as u64;
    }

    Ok(ImportReport {
        archive_path: archive_path.to_path_buf(),
        files_restored,
        files_skipped,
        total_bytes_restored,
    })
}

fn write_encrypted_archive(
    raw_files: Vec<(String, Vec<u8>)>,
    total_plaintext_bytes: u64,
    output_path: &Path,
    passphrase: &str,
) -> Result<ExportReport> {
    let entries = raw_files
        .into_iter()
        .map(|(relative_path, data)| ArchiveEntry {
            relative_path,
            contents_b64: base64::engine::general_purpose::STANDARD.encode(data),
        })
        .collect::<Vec<_>>();
    let files_exported = entries.len();

    let payload = SovereignArchivePayload {
        format_version: ARCHIVE_FORMAT_VERSION,
        created_at: Utc::now(),
        entries,
    };
    let plaintext =
        serde_json::to_vec(&payload).context("Failed to serialize sovereign archive payload")?;

    let mut salt = [0u8; 16];
    let mut nonce = [0u8; 12];
    rand::rngs::OsRng.fill_bytes(&mut salt);
    rand::rngs::OsRng.fill_bytes(&mut nonce);

    let key = derive_archive_key(passphrase, &salt, ARCHIVE_KDF_ITERATIONS)?;
    let aad = archive_aad(
        ARCHIVE_MAGIC,
        ARCHIVE_KDF,
        ARCHIVE_KDF_ITERATIONS,
        &salt,
        &nonce,
    );

    let ciphertext = ChaCha20Poly1305::new((&key).into())
        .encrypt(
            (&nonce).into(),
            Payload {
                msg: &plaintext,
                aad: &aad,
            },
        )
        .map_err(|e| anyhow!("Failed to encrypt sovereign archive: {}", e))?;

    let envelope = SovereignArchiveEnvelope {
        magic: ARCHIVE_MAGIC.to_string(),
        kdf: ARCHIVE_KDF.to_string(),
        iterations: ARCHIVE_KDF_ITERATIONS,
        salt_b64: base64::engine::general_purpose::STANDARD.encode(salt),
        nonce_b64: base64::engine::general_purpose::STANDARD.encode(nonce),
        ciphertext_b64: base64::engine::general_purpose::STANDARD.encode(ciphertext),
    };

    let encoded = serde_json::to_vec_pretty(&envelope)
        .context("Failed to serialize sovereign archive envelope")?;
    write_bytes_atomically_0600(output_path, &encoded)?;

    Ok(ExportReport {
        output_path: output_path.to_path_buf(),
        files_exported,
        total_plaintext_bytes,
        archive_bytes: encoded.len() as u64,
    })
}

/// Export local Fylgia state under `data_dir` (config, memory, spend, audit,
/// device keys, peer lists) into a single ChaCha20-Poly1305 encrypted archive
/// (`0600` permissions) keyed from `passphrase`.
pub fn export_sovereign_archive(
    data_dir: &Path,
    output_path: &Path,
    passphrase: &str,
) -> Result<ExportReport> {
    if passphrase.is_empty() {
        bail!("Export passphrase cannot be empty");
    }
    if !data_dir.exists() || !data_dir.is_dir() {
        bail!(
            "Export source directory does not exist or is not a directory: {}",
            data_dir.display()
        );
    }

    let excluded_output = output_path
        .canonicalize()
        .ok()
        .or_else(|| Some(output_path.to_path_buf()));

    let mut raw_files = Vec::new();
    let mut total_plaintext_bytes = 0u64;
    collect_archive_files(
        data_dir,
        data_dir,
        excluded_output.as_deref(),
        &mut raw_files,
        &mut total_plaintext_bytes,
    )?;

    write_encrypted_archive(raw_files, total_plaintext_bytes, output_path, passphrase)
}

/// Decrypt and authenticate a sovereign archive produced by [`export_sovereign_archive`].
pub fn decrypt_sovereign_archive(
    archive_path: &Path,
    passphrase: &str,
) -> Result<SovereignArchivePayload> {
    if passphrase.is_empty() {
        bail!("Archive passphrase cannot be empty");
    }
    let raw = std::fs::read(archive_path)
        .with_context(|| format!("Failed to read archive {}", archive_path.display()))?;
    let envelope: SovereignArchiveEnvelope = serde_json::from_slice(&raw).with_context(|| {
        format!(
            "Invalid sovereign archive format at {}",
            archive_path.display()
        )
    })?;

    if envelope.magic != ARCHIVE_MAGIC {
        bail!("Unsupported sovereign archive magic '{}'", envelope.magic);
    }
    if envelope.kdf != ARCHIVE_KDF {
        bail!("Unsupported sovereign archive KDF '{}'", envelope.kdf);
    }
    if envelope.iterations == 0 {
        bail!("Invalid sovereign archive KDF iteration count 0");
    }

    let salt = base64::engine::general_purpose::STANDARD
        .decode(envelope.salt_b64.trim())
        .context("Invalid base64 salt in sovereign archive")?;
    if salt.len() != 16 {
        bail!("Invalid salt length in sovereign archive");
    }

    let nonce_bytes = base64::engine::general_purpose::STANDARD
        .decode(envelope.nonce_b64.trim())
        .context("Invalid base64 nonce in sovereign archive")?;
    let nonce: [u8; 12] = nonce_bytes
        .try_into()
        .map_err(|_| anyhow!("Invalid nonce length in sovereign archive"))?;

    let ciphertext = base64::engine::general_purpose::STANDARD
        .decode(envelope.ciphertext_b64.trim())
        .context("Invalid base64 ciphertext in sovereign archive")?;

    let key = derive_archive_key(passphrase, &salt, envelope.iterations)?;
    let aad = archive_aad(
        &envelope.magic,
        &envelope.kdf,
        envelope.iterations,
        &salt,
        &nonce,
    );

    let plaintext = ChaCha20Poly1305::new((&key).into())
        .decrypt(
            (&nonce).into(),
            Payload {
                msg: &ciphertext,
                aad: &aad,
            },
        )
        .map_err(|_| {
            anyhow!("Failed to decrypt sovereign archive (wrong passphrase or corrupted archive)")
        })?;

    let payload: SovereignArchivePayload =
        serde_json::from_slice(&plaintext).context("Failed to deserialize decrypted archive")?;

    for entry in &payload.entries {
        let p = Path::new(&entry.relative_path);
        if !is_safe_relative_path(p) || entry.relative_path.is_empty() {
            bail!(
                "Archive contains unsafe relative path '{}'",
                entry.relative_path
            );
        }
    }

    Ok(payload)
}

fn overwrite_file_pass(file: &mut File, len: u64, random: bool) -> Result<()> {
    file.seek(SeekFrom::Start(0))?;
    let mut remaining = len;
    let mut buf = [0u8; WIPE_CHUNK_SIZE];
    while remaining > 0 {
        let chunk = (remaining as usize).min(WIPE_CHUNK_SIZE);
        if random {
            rand::rngs::OsRng.fill_bytes(&mut buf[..chunk]);
        } else {
            buf[..chunk].fill(0);
        }
        file.write_all(&buf[..chunk])?;
        remaining -= chunk as u64;
    }
    file.sync_all()?;
    Ok(())
}

fn secure_wipe_and_delete(path: &Path, dry_run: bool) -> Result<NukeTargetResult> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(NukeTargetResult {
                path: path.to_path_buf(),
                existed: false,
                bytes_wiped: 0,
                deleted: false,
            });
        }
        Err(e) => return Err(e).with_context(|| format!("Failed to stat {}", path.display())),
    };

    if meta.is_dir() {
        bail!("Refusing to wipe directory target {}", path.display());
    }

    let len = meta.len();
    if dry_run {
        return Ok(NukeTargetResult {
            path: path.to_path_buf(),
            existed: true,
            bytes_wiped: len,
            deleted: false,
        });
    }

    if meta.file_type().is_file() && len > 0 {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = meta.permissions().mode();
            if mode & 0o200 == 0 {
                let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
            }
        }
        let mut file = OpenOptions::new()
            .write(true)
            .open(path)
            .with_context(|| format!("Failed to open {} for wiping", path.display()))?;
        overwrite_file_pass(&mut file, len, true)?;
        overwrite_file_pass(&mut file, len, false)?;
    }

    std::fs::remove_file(path).with_context(|| format!("Failed to delete {}", path.display()))?;

    Ok(NukeTargetResult {
        path: path.to_path_buf(),
        existed: true,
        bytes_wiped: len,
        deleted: true,
    })
}

/// Securely overwrite and delete local device keys, proxy token, `env`, memory
/// journal, spend ledger, and `trusted_peers.json` (or preview when `dry_run` is true).
pub fn nuke_local_state(paths: &NukePaths, dry_run: bool) -> Result<NukeReport> {
    let targets_list = paths.all_targets();
    let mut targets = Vec::with_capacity(targets_list.len());
    let mut wiped_count = 0usize;
    let mut total_bytes_wiped = 0u64;

    for target_path in targets_list {
        let res = secure_wipe_and_delete(&target_path, dry_run)?;
        if res.existed {
            if !dry_run && res.deleted {
                wiped_count += 1;
            }
            total_bytes_wiped = total_bytes_wiped.saturating_add(res.bytes_wiped);
        }
        targets.push(res);
    }

    Ok(NukeReport {
        dry_run,
        wiped_count,
        total_bytes_wiped,
        targets,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(prefix: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("{prefix}-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_revoke_peer_updates_trusted_and_persists_revoked_0600() {
        let dir = temp_dir("fylgia-revoke-test");
        let trusted_path = dir.join("trusted_peers.json");

        let mut peers_meta = HashMap::new();
        peers_meta.insert(
            "peer-lost".to_string(),
            PersistedPeerMeta {
                name: Some("lost-laptop".to_string()),
                addresses: vec!["10.77.0.2:51821".to_string()],
                wg_ip: Some("10.77.0.2".to_string()),
                wg_endpoint: None,
            },
        );
        peers_meta.insert(
            "peer-keep".to_string(),
            PersistedPeerMeta {
                name: Some("desktop".to_string()),
                addresses: vec!["10.77.0.3:51821".to_string()],
                wg_ip: None,
                wg_endpoint: None,
            },
        );
        let initial = PersistedTrustedPeers {
            trusted_peers: vec!["peer-keep".to_string(), "peer-lost".to_string()],
            peers: peers_meta,
        };
        write_bytes_atomically_0600(
            &trusted_path,
            serde_json::to_string_pretty(&initial).unwrap().as_bytes(),
        )
        .unwrap();

        let report = revoke_peer(&trusted_path, "peer-lost").unwrap();
        assert_eq!(report.device_id, "peer-lost");
        assert!(report.removed_from_trusted);
        assert!(!report.already_revoked);
        assert!(report.revoked_peers_path.exists());

        // Verify 0600 permissions on revoked_peers.json and trusted_peers.json
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let rev_mode = std::fs::metadata(&report.revoked_peers_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(rev_mode, 0o600);
            let tr_mode = std::fs::metadata(&trusted_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(tr_mode, 0o600);
        }

        // peer-keep remains trusted, peer-lost is gone and present in revoked_peers.json
        let updated_trusted = load_raw_trusted_peers(&trusted_path).unwrap();
        assert_eq!(updated_trusted.trusted_peers, vec!["peer-keep".to_string()]);
        assert!(!updated_trusted.peers.contains_key("peer-lost"));
        assert!(updated_trusted.peers.contains_key("peer-keep"));

        let revoked_ids = load_revoked_peer_ids(&report.revoked_peers_path).unwrap();
        assert!(revoked_ids.contains("peer-lost"));

        // Second revoke is idempotent and reports already_revoked = true
        let report2 = revoke_peer(&trusted_path, "peer-lost").unwrap();
        assert!(!report2.removed_from_trusted);
        assert!(report2.already_revoked);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_export_sovereign_archive_roundtrip_and_wrong_passphrase_rejection() {
        let dir = temp_dir("fylgia-export-test");
        let data_dir = dir.join("data");
        std::fs::create_dir_all(data_dir.join("nested")).unwrap();
        std::fs::write(data_dir.join("config.toml"), "prefer_cloud = false\n").unwrap();
        std::fs::write(data_dir.join("memory.jsonl"), "{\"id\":\"m1\"}\n").unwrap();
        std::fs::write(data_dir.join("spend.json"), "{\"today\":0.42}\n").unwrap();
        std::fs::write(data_dir.join("audit.jsonl"), "{\"event\":\"ok\"}\n").unwrap();
        std::fs::write(data_dir.join("nested/extra.txt"), "secret-notes").unwrap();

        let archive_path = dir.join("backup.fylgia.enc");
        let report =
            export_sovereign_archive(&data_dir, &archive_path, "correct-horse-battery").unwrap();
        assert_eq!(report.files_exported, 5);
        assert!(archive_path.exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&archive_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        // Archive on disk must not leak plaintext contents
        let raw_archive = std::fs::read_to_string(&archive_path).unwrap();
        assert!(!raw_archive.contains("secret-notes"));
        assert!(!raw_archive.contains("prefer_cloud"));

        // Wrong passphrase must fail AEAD decryption
        let err = decrypt_sovereign_archive(&archive_path, "wrong-passphrase").unwrap_err();
        assert!(err.to_string().contains("decrypt"));

        // Correct passphrase decrypts all entries faithfully
        let payload = decrypt_sovereign_archive(&archive_path, "correct-horse-battery").unwrap();
        assert_eq!(payload.format_version, ARCHIVE_FORMAT_VERSION);
        assert_eq!(payload.entries.len(), 5);
        let mut decoded = HashMap::new();
        for entry in payload.entries {
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(&entry.contents_b64)
                .unwrap();
            decoded.insert(entry.relative_path, String::from_utf8(bytes).unwrap());
        }
        assert_eq!(
            decoded.get("config.toml").map(String::as_str),
            Some("prefer_cloud = false\n")
        );
        assert_eq!(
            decoded.get("memory.jsonl").map(String::as_str),
            Some("{\"id\":\"m1\"}\n")
        );
        assert_eq!(
            decoded.get("spend.json").map(String::as_str),
            Some("{\"today\":0.42}\n")
        );
        assert_eq!(
            decoded.get("audit.jsonl").map(String::as_str),
            Some("{\"event\":\"ok\"}\n")
        );
        assert_eq!(
            decoded.get("nested/extra.txt").map(String::as_str),
            Some("secret-notes")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_nuke_local_state_dry_run_and_destructive_wipe() {
        let dir = temp_dir("fylgia-nuke-test");
        let data_dir = dir.join("data");
        let config_dir = dir.join("config");
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::create_dir_all(&config_dir).unwrap();

        let paths = NukePaths::from_dirs(&data_dir, &config_dir);
        std::fs::write(paths.device_key.as_ref().unwrap(), [0xAA; 32]).unwrap();
        std::fs::write(paths.proxy_token.as_ref().unwrap(), "fylgia_local_tok").unwrap();
        std::fs::write(
            paths.env_file.as_ref().unwrap(),
            "ANTHROPIC_API_KEY=sk-test",
        )
        .unwrap();
        std::fs::write(paths.memory_journal.as_ref().unwrap(), "{\"mem\":1}\n").unwrap();
        std::fs::write(paths.spend_ledger.as_ref().unwrap(), "{\"spend\":1.0}\n").unwrap();
        std::fs::write(
            paths.trusted_peers.as_ref().unwrap(),
            "{\"trusted_peers\":[]}",
        )
        .unwrap();

        // Dry run inspects without deleting
        let dry = nuke_local_state(&paths, true).unwrap();
        assert!(dry.dry_run);
        assert_eq!(dry.wiped_count, 0);
        assert!(dry.total_bytes_wiped > 0);
        assert!(paths.device_key.as_ref().unwrap().exists());
        assert!(paths.proxy_token.as_ref().unwrap().exists());
        assert!(paths.env_file.as_ref().unwrap().exists());
        assert!(paths.memory_journal.as_ref().unwrap().exists());
        assert!(paths.spend_ledger.as_ref().unwrap().exists());
        assert!(paths.trusted_peers.as_ref().unwrap().exists());

        // Real nuke wipes & deletes every sensitive artifact
        let real = nuke_local_state(&paths, false).unwrap();
        assert!(!real.dry_run);
        assert_eq!(real.wiped_count, 6);
        assert!(!paths.device_key.as_ref().unwrap().exists());
        assert!(!paths.proxy_token.as_ref().unwrap().exists());
        assert!(!paths.env_file.as_ref().unwrap().exists());
        assert!(!paths.memory_journal.as_ref().unwrap().exists());
        assert!(!paths.spend_ledger.as_ref().unwrap().exists());
        assert!(!paths.trusted_peers.as_ref().unwrap().exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_sprint1_export_nuke_import_roundtrip_with_config_and_cloud_spend() {
        let dir = std::env::temp_dir().join(format!("fylgia-s1-sov-{}", uuid::Uuid::new_v4()));
        let data_dir = dir.join("data");
        let cfg_dir = dir.join("config");
        let restore_data = dir.join("restored_data");
        let restore_cfg = dir.join("restored_config");
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::create_dir_all(&cfg_dir).unwrap();

        std::fs::write(data_dir.join("cloud_spend.json"), "{\"days\":{}}\n").unwrap();
        std::fs::write(data_dir.join("audit.jsonl"), "{\"event\":\"ok\"}\n").unwrap();
        std::fs::write(data_dir.join("memory.jsonl"), "{\"id\":\"m1\"}\n").unwrap();
        std::fs::write(data_dir.join("device_key"), b"secret-key-bytes").unwrap();
        std::fs::write(cfg_dir.join("config.toml"), "[proxy]\nenabled = true\n").unwrap();
        std::fs::write(cfg_dir.join("proxy.token"), "tok-123").unwrap();
        std::fs::write(cfg_dir.join("env"), "FYLGIA_PROXY_API_KEY=tok-123\n").unwrap();

        let archive = dir.join("backup.fylgia.enc");
        let exp = export_sovereign_archive_with_config(
            &[data_dir.as_path()],
            Some(cfg_dir.as_path()),
            &archive,
            "correct-horse-battery",
        )
        .unwrap();
        assert_eq!(exp.files_exported, 7);

        // Nuke wipes cloud_spend.json, audit.jsonl, config.toml, proxy.token, env, memory.jsonl, device_key!
        let paths = NukePaths::from_dirs(&data_dir, &cfg_dir);
        let nuked = nuke_local_state(&paths, false).unwrap();
        assert_eq!(nuked.wiped_count, 7);
        assert!(!data_dir.join("cloud_spend.json").exists());
        assert!(!data_dir.join("audit.jsonl").exists());
        assert!(!cfg_dir.join("config.toml").exists());

        // Import restores all 7 files cleanly into separate dirs with 0600 permissions.
        let imp = import_sovereign_archive(
            &archive,
            &restore_data,
            Some(&restore_cfg),
            "correct-horse-battery",
            false,
        )
        .unwrap();
        assert_eq!(imp.files_restored, 7);
        assert_eq!(imp.files_skipped, 0);
        assert_eq!(
            std::fs::read_to_string(restore_data.join("cloud_spend.json")).unwrap(),
            "{\"days\":{}}\n"
        );
        assert_eq!(
            std::fs::read_to_string(restore_cfg.join("proxy.token")).unwrap(),
            "tok-123"
        );

        // Re-importing without --force skips existing files safely.
        let imp2 = import_sovereign_archive(
            &archive,
            &restore_data,
            Some(&restore_cfg),
            "correct-horse-battery",
            false,
        )
        .unwrap();
        assert_eq!(imp2.files_restored, 0);
        assert_eq!(imp2.files_skipped, 7);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
