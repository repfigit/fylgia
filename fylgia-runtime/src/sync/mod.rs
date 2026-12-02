//! Device mesh synchronization
//!
//! Syncs preferences, patterns, and commands between the user's own Mycel
//! devices using x25519 + ChaCha20-Poly1305 over UDP, with vector clocks for
//! causal ordering.
//!
//! Trust model:
//! - The mesh is off unless `[mesh] enabled = true`. When off, no socket is
//!   bound, nothing is discovered, and no events are produced.
//! - Only devices whose Mycel ID (base64 x25519 public key) is listed in
//!   `[mesh] trusted_peers` are accepted. Handshakes, mDNS results, and NEAR
//!   peer lists naming any other key are ignored.
//! - Handshakes and mDNS records are unauthenticated hints about *where* a
//!   trusted device can be reached. Authenticity comes from the AEAD on every
//!   event: a packet that decrypts under the shared secret with a trusted peer
//!   could only have been produced by that peer (or by us), so the event's
//!   `device_id` must equal that peer's ID.
//! - Executable code received from the mesh is never installed or run
//!   automatically.
//! - Conversation history is only replicated when `[mesh] sync_ai_context`
//!   is explicitly enabled.

pub mod inference_lease;
pub mod log;
pub mod nat;
pub mod nostr;
pub mod relay;
pub mod sovereignty;
pub mod wireguard;

use crate::config::{MeshTransportMode, MycelConfig};
use crate::events::SystemEvent;
use crate::mcp::McpManager;
use anyhow::{anyhow, Context, Result};
use base64::Engine;
use chacha20poly1305::{
    aead::{Aead, KeyInit, Payload},
    ChaCha20Poly1305,
};
use chrono::{DateTime, Utc};
use curve25519_dalek::{edwards::EdwardsPoint, montgomery::MontgomeryPoint, scalar::Scalar};
use mdns_sd::{ServiceDaemon, ServiceInfo};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha512};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream, UdpSocket};
use tokio::sync::{broadcast, RwLock};
use tracing::{debug, error, info, warn};
use x25519_dalek::{PublicKey, StaticSecret};

/// Upper bound on remembered addresses per peer. Handshakes and mDNS records
/// are unauthenticated, so this keeps spoofed hints from growing without bound.
const MAX_PEER_ADDRESSES: usize = 8;

/// Maximum number of events retained in the durable sync log.
const EVENT_LOG_CAP: usize = 512;

/// Maximum size of a single newline-delimited encrypted TCP sync frame (1 MiB).
const MAX_SYNC_FRAME_BYTES: usize = 1024 * 1024;

/// Timeout for establishing outbound TCP connections to peers.
const TCP_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Timeout for reading/writing frames on an established TCP sync stream.
const TCP_IO_TIMEOUT: Duration = Duration::from_secs(10);

/// Vector Clock for tracking causality across devices
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct VectorClock {
    pub map: HashMap<String, u64>,
}

impl VectorClock {
    pub fn increment(&mut self, device_id: &str) {
        let count = self.map.entry(device_id.to_string()).or_insert(0);
        *count += 1;
    }

    pub fn merge(&mut self, other: &VectorClock) {
        for (device_id, &count) in &other.map {
            let entry = self.map.entry(device_id.clone()).or_insert(0);
            if count > *entry {
                *entry = count;
            }
        }
    }

    pub fn is_ahead_of(&self, other: &VectorClock) -> bool {
        let mut ahead = false;

        // 1. Check all keys in self against other
        for (device_id, &count) in &self.map {
            let other_count = other.map.get(device_id).cloned().unwrap_or(0);
            if count < other_count {
                return false;
            }
            if count > other_count {
                ahead = true;
            }
        }

        // 2. Check if other has keys self doesn't have
        for device_id in other.map.keys() {
            if !self.map.contains_key(device_id) {
                return false;
            }
        }

        ahead
    }
}

/// A single event in the synchronization log
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncEvent {
    pub id: String,
    pub device_id: String,
    pub timestamp: DateTime<Utc>,
    pub clock: VectorClock,
    pub operation: SyncOperation,
    /// XEd25519 origin signature over canonical event bytes, authenticated by
    /// the originating device's X25519 identity key (`device_id`).
    #[serde(default)]
    pub signature: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SyncOperation {
    AddConversationTurn {
        session_id: String,
        user: String,
        assistant: String,
    },
    UpdatePreference {
        key: String,
        value: String,
    },
    AddLearnedPattern {
        trigger: String,
        action: String,
    },
    AddCapability {
        name: String,
        language: String,
        code: String,
    },
    /// A user-defined command to replicate across the personal mesh.
    DefineCommand {
        name: String,
        description: String,
        /// JSON-serialized Vec<CommandStep> (kept opaque to avoid a sync->commands dep).
        steps_json: String,
        params: Vec<String>,
        script: Option<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncConfig {
    pub enabled: bool,
    pub mesh_port: u16,
    pub discovery_enabled: bool,
    pub device_name: String,
    pub blockchain_sync: bool,
    pub near_account: Option<String>,
    /// Mycel IDs allowed to exchange events with this device.
    pub trusted_peers: HashSet<String>,
    /// Replicate conversation turns to trusted peers.
    pub sync_ai_context: bool,
    /// Replicate user-defined commands to/from trusted peers.
    pub sync_commands: bool,
    pub transport: MeshTransportMode,
    pub interface: String,
    pub sync_port: u16,
    pub wg_address: Option<String>,
    pub peer_endpoints: HashMap<String, String>,
    pub stun_servers: Vec<String>,
    pub persistent_keepalive_secs: u16,
    pub relay_enabled: bool,
    pub relay_addr: Option<String>,
    pub relay_server_enabled: bool,
    pub relay_listen_addr: Option<String>,
    pub share_local_inference: bool,
    pub inference_lease_port: u16,
    pub inference_lease_models: Vec<String>,
    pub inference_lease_context_window: u32,
}

impl Default for SyncConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mesh_port: 51820,
            discovery_enabled: false,
            device_name: "mycel-device".to_string(),
            blockchain_sync: false,
            near_account: None,
            trusted_peers: HashSet::new(),
            sync_ai_context: false,
            sync_commands: true,
            transport: MeshTransportMode::Auto,
            interface: "mycel0".to_string(),
            sync_port: 51821,
            wg_address: None,
            peer_endpoints: HashMap::new(),
            stun_servers: Vec::new(),
            persistent_keepalive_secs: 25,
            relay_enabled: false,
            relay_addr: None,
            relay_server_enabled: false,
            relay_listen_addr: None,
            share_local_inference: false,
            inference_lease_port: 11434,
            inference_lease_models: Vec::new(),
            inference_lease_context_window: 32768,
        }
    }
}

#[derive(Clone)]
struct DeviceKeys {
    pub private: StaticSecret,
    pub public: PublicKey,
}

impl std::fmt::Debug for DeviceKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceKeys")
            .field("public", &self.public)
            .field("private", &"[REDACTED]")
            .finish()
    }
}

impl DeviceKeys {
    pub fn load_or_generate(path: &str) -> Result<Self> {
        let key_path = std::path::Path::new(path).join("device_key");
        if key_path.exists() {
            restrict_to_owner(&key_path)?;
            let bytes = std::fs::read(&key_path)?;
            if bytes.len() != 32 {
                return Err(anyhow!("Invalid key file length"));
            }
            let mut key_bytes = [0u8; 32];
            key_bytes.copy_from_slice(&bytes);
            let private = StaticSecret::from(key_bytes);
            let public = PublicKey::from(&private);
            Ok(Self { private, public })
        } else {
            info!("Generating new device keys...");
            let private = StaticSecret::random();
            let public = PublicKey::from(&private);
            std::fs::create_dir_all(path)?;
            write_owner_only(&key_path, &private.to_bytes())?;
            Ok(Self { private, public })
        }
    }

    fn id(&self) -> String {
        encode_id(self.public.as_bytes())
    }
}

/// Create a new file readable and writable only by the owner (0600).
fn write_owner_only(path: &std::path::Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    file.write_all(bytes)?;
    Ok(())
}

/// Tighten an existing secret file to 0600 if it is group/world accessible.
fn restrict_to_owner(path: &std::path::Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let mode = std::fs::metadata(path)?.permissions().mode();
    if mode & 0o077 != 0 {
        warn!(
            "Device key {:?} had mode {:o}; restricting to 0600",
            path,
            mode & 0o777
        );
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

fn encode_id(public_key: &[u8]) -> String {
    base64::Engine::encode(&base64::engine::general_purpose::STANDARD, public_key)
}

fn decode_id(id: &str) -> Option<PublicKey> {
    let bytes = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, id).ok()?;
    let arr: [u8; 32] = bytes.try_into().ok()?;
    Some(PublicKey::from(arr))
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let hex = sha256::digest(data);
    let bytes = hex.as_bytes();
    let mut out = [0u8; 32];
    let nibble = |b: u8| match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0,
    };
    for (i, slot) in out.iter_mut().enumerate() {
        if let (Some(&hi), Some(&lo)) = (bytes.get(2 * i), bytes.get(2 * i + 1)) {
            *slot = (nibble(hi) << 4) | nibble(lo);
        }
    }
    out
}

pub(crate) fn to_hex(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0f) as usize] as char);
    }
    out
}

pub(crate) fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut k0 = [0u8; 64];
    if key.len() > 64 {
        let hashed = sha256_bytes(key);
        k0[..32].copy_from_slice(&hashed);
    } else {
        k0[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0u8; 64];
    let mut opad = [0u8; 64];
    for i in 0..64 {
        ipad[i] = k0[i] ^ 0x36;
        opad[i] = k0[i] ^ 0x5c;
    }

    let mut inner_input = Vec::with_capacity(64 + data.len());
    inner_input.extend_from_slice(&ipad);
    inner_input.extend_from_slice(data);
    let inner_hash = sha256_bytes(&inner_input);

    let mut outer_input = Vec::with_capacity(64 + 32);
    outer_input.extend_from_slice(&opad);
    outer_input.extend_from_slice(&inner_hash);
    sha256_bytes(&outer_input)
}

fn hkdf_sha256_32(salt: &[u8], ikm: &[u8], info: &[u8]) -> [u8; 32] {
    let actual_salt = if salt.is_empty() {
        &[0u8; 32][..]
    } else {
        salt
    };
    let prk = hmac_sha256(actual_salt, ikm);
    let mut expand_input = Vec::with_capacity(info.len() + 1);
    expand_input.extend_from_slice(info);
    expand_input.push(0x01);
    hmac_sha256(&prk, &expand_input)
}

fn xed25519_derive_keypair(secret: &StaticSecret) -> (Scalar, [u8; 32]) {
    let mut k = secret.to_bytes();
    k[0] &= 248;
    k[31] &= 127;
    k[31] |= 64;
    let mut a = Scalar::from_bytes_mod_order(k);
    let e_bytes = EdwardsPoint::mul_base(&a).compress().to_bytes();
    if (e_bytes[31] >> 7) == 1 {
        a = -a;
    }
    let pub_ed = EdwardsPoint::mul_base(&a).compress().to_bytes();
    (a, pub_ed)
}

/// Sign `message` with an X25519 `StaticSecret` using XEd25519 (RFC 8032-compatible
/// verification against the Montgomery public key with Edwards sign bit 0).
pub(crate) fn sign_with_x25519(secret: &StaticSecret, message: &[u8]) -> Vec<u8> {
    use rand::RngCore;
    let (a, pub_ed) = xed25519_derive_keypair(secret);
    let mut z = [0u8; 64];
    rand::rngs::OsRng.fill_bytes(&mut z);

    let mut prefix = [0xffu8; 32];
    prefix[0] = 0xfe;
    let mut h1 = Sha512::new();
    h1.update(prefix);
    h1.update(a.to_bytes());
    h1.update(message);
    h1.update(z);
    let r = Scalar::from_bytes_mod_order_wide(&h1.finalize().into());
    let r_point = EdwardsPoint::mul_base(&r).compress().to_bytes();

    let mut h2 = Sha512::new();
    h2.update(r_point);
    h2.update(pub_ed);
    h2.update(message);
    let h = Scalar::from_bytes_mod_order_wide(&h2.finalize().into());

    let s = r + h * a;
    let mut sig = Vec::with_capacity(64);
    sig.extend_from_slice(&r_point);
    sig.extend_from_slice(&s.to_bytes());
    sig
}

/// Verify an XEd25519 origin signature against an X25519 Montgomery `PublicKey`.
pub(crate) fn verify_with_x25519(
    public_key: &PublicKey,
    message: &[u8],
    signature: &[u8],
) -> Result<()> {
    if signature.len() != 64 {
        return Err(anyhow!(
            "Invalid origin signature length: expected 64 bytes, got {}",
            signature.len()
        ));
    }
    let mont = MontgomeryPoint(*public_key.as_bytes());
    let ed_point = mont
        .to_edwards(0)
        .ok_or_else(|| anyhow!("Invalid Curve25519 device public key"))?;
    let pub_ed = ed_point.compress().to_bytes();
    ring::signature::UnparsedPublicKey::new(&ring::signature::ED25519, &pub_ed)
        .verify(message, signature)
        .map_err(|_| anyhow!("Invalid origin signature"))
}

#[derive(Serialize)]
struct CanonicalSyncEvent<'a> {
    domain: &'static str,
    id: &'a str,
    device_id: &'a str,
    timestamp_secs: i64,
    timestamp_nanos: u32,
    clock: BTreeMap<&'a str, u64>,
    operation: &'a SyncOperation,
}

fn canonical_sync_event_bytes(event: &SyncEvent) -> Result<Vec<u8>> {
    let clock: BTreeMap<&str, u64> = event
        .clock
        .map
        .iter()
        .map(|(k, &v)| (k.as_str(), v))
        .collect();
    let canonical = CanonicalSyncEvent {
        domain: "mycel-sync-event-v1",
        id: &event.id,
        device_id: &event.device_id,
        timestamp_secs: event.timestamp.timestamp(),
        timestamp_nanos: event.timestamp.timestamp_subsec_nanos(),
        clock,
        operation: &event.operation,
    };
    serde_json::to_vec(&canonical).context("Failed to serialize canonical SyncEvent")
}

/// Sign `event` with `secret`, populating `event.signature`.
pub(crate) fn sign_sync_event(secret: &StaticSecret, event: &mut SyncEvent) -> Result<()> {
    let expected_id = encode_id(PublicKey::from(secret).as_bytes());
    if event.device_id != expected_id {
        return Err(anyhow!(
            "Cannot sign SyncEvent for device '{}' with different secret",
            event.device_id
        ));
    }
    let msg = canonical_sync_event_bytes(event)?;
    event.signature = sign_with_x25519(secret, &msg);
    Ok(())
}

/// Verify `event.signature` against the origin public key encoded in `event.device_id`.
pub fn verify_sync_event_signature(event: &SyncEvent) -> Result<()> {
    if event.signature.is_empty() {
        return Err(anyhow!(
            "SyncEvent {} from {} is missing origin signature",
            event.id,
            event.device_id
        ));
    }
    let pk = decode_id(&event.device_id).ok_or_else(|| {
        anyhow!(
            "Invalid SyncEvent origin device_id '{}' on event {}",
            event.device_id,
            event.id
        )
    })?;
    let msg = canonical_sync_event_bytes(event)?;
    verify_with_x25519(&pk, &msg, &event.signature)
        .with_context(|| format!("Origin signature check failed for event {}", event.id))
}

fn mesh_packet_aad(sender_id: &str, receiver_id: &str, nonce: &[u8; 12]) -> Vec<u8> {
    let mut aad = Vec::with_capacity(32 + sender_id.len() + receiver_id.len() + 12);
    aad.extend_from_slice(b"mycel-meshpacket-v2");
    aad.extend_from_slice(&(sender_id.len() as u32).to_be_bytes());
    aad.extend_from_slice(sender_id.as_bytes());
    aad.extend_from_slice(&(receiver_id.len() as u32).to_be_bytes());
    aad.extend_from_slice(receiver_id.as_bytes());
    aad.extend_from_slice(nonce);
    aad
}

fn wire_frame_aad(version: u8, sender_id: &str, receiver_id: &str, nonce: &[u8; 12]) -> Vec<u8> {
    let mut aad = Vec::with_capacity(32 + sender_id.len() + receiver_id.len() + 12);
    aad.extend_from_slice(b"mycel-wireframe");
    aad.push(version);
    aad.extend_from_slice(&(sender_id.len() as u32).to_be_bytes());
    aad.extend_from_slice(sender_id.as_bytes());
    aad.extend_from_slice(&(receiver_id.len() as u32).to_be_bytes());
    aad.extend_from_slice(receiver_id.as_bytes());
    aad.extend_from_slice(nonce);
    aad
}

fn cipher_for(own: &StaticSecret, peer: &PublicKey) -> ChaCha20Poly1305 {
    let shared = own.diffie_hellman(peer);
    let key = hkdf_sha256_32(&[], shared.as_bytes(), b"mycel-sync-v2-chacha20poly1305");
    ChaCha20Poly1305::new((&key).into())
}

/// Encrypt an event for one peer, binding sender/receiver/nonce in AEAD AAD.
fn seal_event(own: &StaticSecret, peer: &PublicKey, event: &SyncEvent) -> Result<MeshPacket> {
    use rand::RngCore;
    let mut nonce = [0u8; 12];
    rand::thread_rng().fill_bytes(&mut nonce);
    let plaintext = serde_json::to_vec(event)?;
    let sender_id = encode_id(PublicKey::from(own).as_bytes());
    let receiver_id = encode_id(peer.as_bytes());
    let aad = mesh_packet_aad(&sender_id, &receiver_id, &nonce);
    let encrypted_data = cipher_for(own, peer)
        .encrypt(
            &nonce.into(),
            Payload {
                msg: &plaintext,
                aad: &aad,
            },
        )
        .map_err(|e| anyhow!("Encryption error: {}", e))?;
    Ok(MeshPacket::Event {
        nonce,
        encrypted_data,
    })
}

#[derive(Debug, Clone, Default)]
struct PeerWireGuardMeta {
    wg_ip: Option<String>,
    wg_endpoint: Option<String>,
}

struct SyncState {
    peers: HashMap<String, PeerInfo>,
    peer_wg: HashMap<String, PeerWireGuardMeta>,
    trusted_peers: HashSet<String>,
    revoked_peers: HashSet<String>,
    log: log::SyncLog,
    local_clock: VectorClock,
    active_transport: String,
    wg_interface: Option<String>,
    wg: Option<wireguard::KernelWireGuard>,
    tcp_listen_addr: Option<SocketAddr>,
    public_endpoint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct PersistedPeerMeta {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    addresses: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wg_ip: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wg_endpoint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct PersistedTrustedPeers {
    #[serde(default)]
    trusted_peers: Vec<String>,
    #[serde(default)]
    peers: HashMap<String, PersistedPeerMeta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
enum TrustedPeersFile {
    Structured(PersistedTrustedPeers),
    LegacyList(Vec<String>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PairingPayload {
    device_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wg_ip: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sync_port: Option<u16>,
}

const WIRE_FRAME_VERSION: u8 = 2;

fn default_wire_frame_version() -> u8 {
    WIRE_FRAME_VERSION
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WireFrame {
    #[serde(default = "default_wire_frame_version")]
    version: u8,
    sender_id: String,
    nonce: [u8; 12],
    encrypted_payload: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum SyncMessage {
    PushEvent {
        event: SyncEvent,
    },
    PullSince {
        clock: VectorClock,
    },
    EventBatch {
        events: Vec<SyncEvent>,
        sender_clock: VectorClock,
    },
    /// Phase 6: G-Counter daily/monthly spend digest gossip.
    SpendGossip {
        digest: crate::ai::spend::FleetSpendDigest,
    },
    /// Phase 6: LWW CRDT synced-memory digest (`SyncPolicy::Synced` only).
    MemoryDigest {
        digest: crate::memory::MemorySyncDigest,
    },
    /// Phase 6: LWW CRDT synced-memory delta (`SyncPolicy::Synced` only, DLP-redacted).
    MemoryDelta {
        delta: crate::memory::MemorySyncDelta,
    },
    /// Phase 6: Authenticated `PeerLocal` GPU inference lease heartbeat.
    InferenceLeaseAnnounce {
        lease: inference_lease::InferenceLease,
    },
}

/// Summary returned by [`SyncService::sync_fleet_state_with_peer`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FleetSyncSummary {
    pub spend_merged: bool,
    pub memory_upserts_applied: usize,
    pub memory_tombstones_applied: usize,
    pub memory_upserts_pushed: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshStatusInfo {
    pub enabled: bool,
    pub device_id: String,
    pub transport: String,
    pub interface: Option<String>,
    pub listen_addr: Option<String>,
    pub trusted_peers: usize,
    pub connected_peers: usize,
    pub event_log_len: usize,
    pub peers: Vec<PeerInfo>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub public_endpoint: Option<String>,
    #[serde(default)]
    pub relay_connected: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairingCodeInfo {
    pub device_id: String,
    pub code: String,
    pub endpoint: Option<String>,
}

fn seal_sync_message(
    own: &StaticSecret,
    own_id: &str,
    peer: &PublicKey,
    msg: &SyncMessage,
) -> Result<WireFrame> {
    use rand::RngCore;
    let mut nonce = [0u8; 12];
    rand::thread_rng().fill_bytes(&mut nonce);
    let plaintext = serde_json::to_vec(msg)?;
    let receiver_id = encode_id(peer.as_bytes());
    let aad = wire_frame_aad(WIRE_FRAME_VERSION, own_id, &receiver_id, &nonce);
    let encrypted_payload = cipher_for(own, peer)
        .encrypt(
            &nonce.into(),
            Payload {
                msg: &plaintext,
                aad: &aad,
            },
        )
        .map_err(|e| anyhow!("Sync message encryption error: {}", e))?;
    Ok(WireFrame {
        version: WIRE_FRAME_VERSION,
        sender_id: own_id.to_string(),
        nonce,
        encrypted_payload,
    })
}

async fn write_wire_frame(stream: &mut TcpStream, frame: &WireFrame) -> Result<()> {
    let mut line = serde_json::to_string(frame)?;
    line.push('\n');
    tokio::time::timeout(TCP_IO_TIMEOUT, stream.write_all(line.as_bytes()))
        .await
        .map_err(|_| anyhow!("Timed out writing sync frame"))??;
    tokio::time::timeout(TCP_IO_TIMEOUT, stream.flush())
        .await
        .map_err(|_| anyhow!("Timed out flushing sync frame"))??;
    Ok(())
}

async fn read_wire_frame<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
) -> Result<Option<WireFrame>> {
    let mut line = String::new();
    let n = tokio::time::timeout(
        TCP_IO_TIMEOUT,
        reader
            .take((MAX_SYNC_FRAME_BYTES + 1) as u64)
            .read_line(&mut line),
    )
    .await
    .map_err(|_| anyhow!("Timed out reading sync frame"))??;

    if n == 0 {
        return Ok(None);
    }
    if n > MAX_SYNC_FRAME_BYTES {
        return Err(anyhow!(
            "Sync frame exceeds MAX_SYNC_FRAME_BYTES ({} bytes)",
            MAX_SYNC_FRAME_BYTES
        ));
    }

    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }

    let frame: WireFrame =
        serde_json::from_str(trimmed).context("Failed to deserialize WireFrame")?;
    Ok(Some(frame))
}

fn load_persisted_trusted_peers(path: &Path, own_id: &str) -> Result<PersistedTrustedPeers> {
    if !path.exists() {
        return Ok(PersistedTrustedPeers::default());
    }
    restrict_to_owner(path)?;
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read trusted peers at {}", path.display()))?;
    if raw.trim().is_empty() {
        return Ok(PersistedTrustedPeers::default());
    }

    let parsed = match serde_json::from_str::<TrustedPeersFile>(&raw) {
        Ok(TrustedPeersFile::Structured(s)) => s,
        Ok(TrustedPeersFile::LegacyList(list)) => PersistedTrustedPeers {
            trusted_peers: list,
            peers: HashMap::new(),
        },
        Err(e) => {
            warn!(
                path = %path.display(),
                error = %e,
                "Failed to parse trusted_peers.json; ignoring corrupt file"
            );
            return Ok(PersistedTrustedPeers::default());
        }
    };

    let mut clean = PersistedTrustedPeers::default();
    for raw_id in parsed.trusted_peers {
        let id = raw_id.trim();
        if id.is_empty() || id == own_id || decode_id(id).is_none() {
            continue;
        }
        if !clean.trusted_peers.iter().any(|existing| existing == id) {
            clean.trusted_peers.push(id.to_string());
        }
    }
    for (raw_id, meta) in parsed.peers {
        let id = raw_id.trim();
        if id.is_empty() || id == own_id || decode_id(id).is_none() {
            continue;
        }
        clean.peers.insert(id.to_string(), meta);
    }

    Ok(clean)
}

fn write_trusted_peers_atomically(path: &Path, data: &PersistedTrustedPeers) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).with_context(|| {
        format!(
            "Failed to create trusted peers directory {}",
            parent.display()
        )
    })?;

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("trusted_peers.json");
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}", uuid::Uuid::new_v4()));

    let json =
        serde_json::to_string_pretty(data).context("Failed to serialize trusted_peers.json")?;

    let write_res = (|| -> Result<()> {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts
            .open(&tmp_path)
            .with_context(|| format!("Failed to create temp file {}", tmp_path.display()))?;
        file.write_all(json.as_bytes())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp_path, path)
            .with_context(|| format!("Failed to rename temp file to {}", path.display()))?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }

    Ok(())
}

fn format_short_peer_name(peer_id: &str) -> String {
    let short: String = peer_id.chars().take(8).collect();
    format!("peer-{short}")
}

fn extract_port_from_url(url: &str) -> Option<u16> {
    let without_scheme = url
        .trim()
        .strip_prefix("http://")
        .or_else(|| url.trim().strip_prefix("https://"))
        .unwrap_or(url.trim());
    let host_port = without_scheme.split('/').next()?;
    let port_str = host_port.rsplit_once(':')?.1;
    port_str.parse::<u16>().ok()
}

#[derive(Clone)]
pub struct SyncService {
    sync_config: SyncConfig,
    context_path: PathBuf,
    state: Arc<RwLock<SyncState>>,
    keys: Arc<DeviceKeys>,
    mdns: Option<ServiceDaemon>,
    mcp_manager: Arc<Option<McpManager>>,
    /// Bound only when the mesh is enabled in Direct mode.
    socket: Arc<RwLock<Option<Arc<UdpSocket>>>>,
    event_bus: broadcast::Sender<SystemEvent>,
    /// Optional command registry for replicating user-defined commands.
    command_registry: Arc<RwLock<Option<crate::commands::CommandRegistry>>>,
    /// Optional context manager for replicating preferences and conversation turns.
    context_manager: Arc<RwLock<Option<crate::context::ContextManager>>>,
    /// Optional sovereign memory service for `SyncPolicy::Synced` CRDT replication.
    memory_service: Arc<RwLock<Option<crate::memory::MemoryService>>>,
    /// Optional cloud spend tracker for G-Counter fleet spend gossip.
    spend_tracker: Arc<RwLock<Option<crate::ai::spend::SpendTracker>>>,
    /// Live SSRF-proof registry of authenticated `PeerLocal` GPU inference leases.
    inference_leases: Arc<std::sync::RwLock<inference_lease::InferenceLeaseRegistry>>,
    /// Strictly opt-in Nostr relay mailbox config (`enabled = false`, `relays = []` by default).
    nostr_config: nostr::NostrSyncConfig,
    /// Watermark (unix seconds) for incremental Nostr mailbox polling.
    nostr_last_since: Arc<RwLock<Option<i64>>>,
    /// Shutdown signal for background listener loops.
    shutdown_tx: tokio::sync::watch::Sender<bool>,
    /// Optional zero-knowledge relay client for NAT-traversed fallback.
    relay_client: Arc<RwLock<Option<relay::RelayClient>>>,
}

#[derive(Debug, Serialize, Deserialize)]
enum MeshPacket {
    Handshake {
        public_key: Vec<u8>,
    },
    Event {
        nonce: [u8; 12],
        encrypted_data: Vec<u8>,
    },
}

impl SyncService {
    pub async fn new(
        config: &MycelConfig,
        mcp_manager: Option<McpManager>,
        event_bus: broadcast::Sender<SystemEvent>,
    ) -> Result<Self> {
        // Keys exist even while the mesh is off so the user can read their
        // Mycel ID and add it to their other devices before enabling.
        let keys = DeviceKeys::load_or_generate(&config.context_path)?;
        let own_id = keys.id();
        let mesh = &config.mesh;
        let context_path = PathBuf::from(&config.context_path);

        let log_path = context_path.join("sync_log.jsonl");
        let sync_log = log::SyncLog::load(log_path, EVENT_LOG_CAP)?;
        let local_clock = sync_log.reconstructed_clock();

        let mut trusted_peers = HashSet::new();
        for raw in &mesh.trusted_peers {
            let id = raw.trim();
            if id.is_empty() || id == own_id {
                continue;
            }
            if decode_id(id).is_none() {
                warn!("Ignoring invalid trusted_peers entry: {:?}", id);
                continue;
            }
            trusted_peers.insert(id.to_string());
        }

        let persisted_path = context_path.join("trusted_peers.json");
        let revoked_path = sovereignty::revoked_peers_path_for(&persisted_path);
        let revoked_peers = sovereignty::load_revoked_peer_ids(&revoked_path)?;
        let persisted = load_persisted_trusted_peers(&persisted_path, &own_id)?;
        for id in persisted.trusted_peers {
            trusted_peers.insert(id);
        }
        trusted_peers.retain(|id| !revoked_peers.contains(id));

        let mut peers: HashMap<String, PeerInfo> = HashMap::new();
        let mut peer_wg: HashMap<String, PeerWireGuardMeta> = HashMap::new();
        for peer_id in &trusted_peers {
            let mut addresses = Vec::new();
            if let Some(ep) = mesh.peer_endpoints.get(peer_id) {
                let trimmed = ep.trim();
                if !trimmed.is_empty() {
                    addresses.push(trimmed.to_string());
                }
            }
            let mut name = None;
            if let Some(meta) = persisted.peers.get(peer_id) {
                if meta.name.is_some() {
                    name = meta.name.clone();
                }
                for addr in &meta.addresses {
                    if !addresses.iter().any(|a| a == addr) && addresses.len() < MAX_PEER_ADDRESSES
                    {
                        addresses.push(addr.clone());
                    }
                }
                if meta.wg_ip.is_some() || meta.wg_endpoint.is_some() {
                    peer_wg.insert(
                        peer_id.clone(),
                        PeerWireGuardMeta {
                            wg_ip: meta.wg_ip.clone(),
                            wg_endpoint: meta.wg_endpoint.clone(),
                        },
                    );
                }
            }
            peers.insert(
                peer_id.clone(),
                PeerInfo {
                    id: peer_id.clone(),
                    name: name.unwrap_or_else(|| format_short_peer_name(peer_id)),
                    status: PeerStatus::Disconnected,
                    addresses,
                },
            );
        }

        let default_lease_port = match config.local_backend {
            crate::config::LocalBackend::Ollama | crate::config::LocalBackend::Auto => {
                extract_port_from_url(&config.ollama_url)
                    .filter(|p| *p >= 1024)
                    .unwrap_or(11434)
            }
            crate::config::LocalBackend::LlamaCpp => extract_port_from_url(&config.llama_cpp_url)
                .filter(|p| *p >= 1024)
                .unwrap_or(8080),
        };
        let lease_port = mesh
            .inference_lease_port
            .filter(|p| *p >= 1024)
            .unwrap_or(default_lease_port);
        let lease_models = if mesh.inference_lease_models.is_empty() {
            if config.local_model.trim().is_empty() {
                Vec::new()
            } else {
                vec![config.local_model.clone()]
            }
        } else {
            mesh.inference_lease_models.clone()
        };

        let sync_config = SyncConfig {
            enabled: mesh.enabled,
            mesh_port: mesh.listen_port,
            discovery_enabled: mesh.enabled && mesh.mdns_enabled,
            device_name: "mycel-device".to_string(),
            blockchain_sync: config.blockchain_sync,
            near_account: config.near_account.clone(),
            trusted_peers: trusted_peers.clone(),
            sync_ai_context: mesh.sync_ai_context,
            sync_commands: mesh.sync_commands,
            transport: mesh.transport,
            interface: mesh.interface.clone(),
            sync_port: mesh.sync_port,
            wg_address: mesh.wg_address.clone(),
            peer_endpoints: mesh.peer_endpoints.clone(),
            stun_servers: mesh.stun_servers.clone(),
            persistent_keepalive_secs: mesh.persistent_keepalive_secs,
            relay_enabled: mesh.relay_enabled,
            relay_addr: mesh.relay_addr.clone(),
            relay_server_enabled: mesh.relay_server_enabled,
            relay_listen_addr: mesh.relay_listen_addr.clone(),
            share_local_inference: mesh.share_local_inference,
            inference_lease_port: lease_port,
            inference_lease_models: lease_models,
            inference_lease_context_window: mesh.inference_lease_context_window.max(2048),
        };

        // Do NOT bind UDP mesh_port here when transport is WireGuard or Auto,
        // because kernel WireGuard needs to bind `listen-port` on mesh_port.
        let socket = if sync_config.enabled {
            if trusted_peers.is_empty() {
                warn!("Mesh enabled but [mesh] trusted_peers is empty; no device will be accepted");
            }
            if matches!(mesh.transport, MeshTransportMode::Direct) {
                let bound = Self::bind_direct_udp_socket(sync_config.mesh_port).await?;
                Some(bound)
            } else {
                None
            }
        } else {
            None
        };

        let mdns = if sync_config.discovery_enabled {
            Some(ServiceDaemon::new()?)
        } else {
            None
        };

        let initial_transport = if sync_config.enabled {
            match mesh.transport {
                MeshTransportMode::Auto => "auto",
                MeshTransportMode::WireGuard => "wireguard",
                MeshTransportMode::Direct => "direct",
            }
            .to_string()
        } else {
            "disabled".to_string()
        };

        let inference_leases = Arc::new(std::sync::RwLock::new(
            inference_lease::InferenceLeaseRegistry::with_trusted_peers(trusted_peers.clone()),
        ));

        let sync_state = SyncState {
            peers,
            peer_wg,
            trusted_peers,
            revoked_peers,
            log: sync_log,
            local_clock,
            active_transport: initial_transport,
            wg_interface: None,
            wg: None,
            tcp_listen_addr: None,
            public_endpoint: None,
        };

        let (shutdown_tx, _) = tokio::sync::watch::channel(false);

        Ok(Self {
            sync_config,
            context_path,
            state: Arc::new(RwLock::new(sync_state)),
            keys: Arc::new(keys),
            mdns,
            mcp_manager: Arc::new(mcp_manager),
            socket: Arc::new(RwLock::new(socket)),
            event_bus,
            command_registry: Arc::new(RwLock::new(None)),
            context_manager: Arc::new(RwLock::new(None)),
            memory_service: Arc::new(RwLock::new(None)),
            spend_tracker: Arc::new(RwLock::new(None)),
            inference_leases,
            nostr_config: mesh.nostr.clone(),
            nostr_last_since: Arc::new(RwLock::new(None)),
            shutdown_tx,
            relay_client: Arc::new(RwLock::new(None)),
        })
    }

    async fn bind_direct_udp_socket(mesh_port: u16) -> Result<Arc<UdpSocket>> {
        let bound = match UdpSocket::bind(format!("0.0.0.0:{}", mesh_port)).await {
            Ok(s) => s,
            Err(e) => {
                warn!(
                    "Failed to bind to port {}: {}, falling back to random",
                    mesh_port, e
                );
                UdpSocket::bind("0.0.0.0:0").await?
            }
        };
        Ok(Arc::new(bound))
    }

    /// Signal background listener loops to stop.
    pub fn shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
    }

    /// Return this device's Mycel ID (base64-encoded x25519 public key).
    pub fn device_id(&self) -> String {
        self.keys.id()
    }

    /// Return the bound TCP sync listener address, if active.
    pub async fn tcp_listen_addr(&self) -> Option<SocketAddr> {
        self.state.read().await.tcp_listen_addr
    }

    /// Attach the command registry so DefineCommand events can be applied.
    pub async fn set_command_registry(&self, registry: crate::commands::CommandRegistry) {
        *self.command_registry.write().await = Some(registry);
    }

    /// Attach the context manager so preference and conversation turn events can be applied.
    pub async fn set_context_manager(&self, cm: crate::context::ContextManager) {
        *self.context_manager.write().await = Some(cm);
    }

    /// Attach the sovereign memory service for `SyncPolicy::Synced` CRDT replication.
    pub async fn set_memory_service(&self, memory: crate::memory::MemoryService) {
        *self.memory_service.write().await = Some(memory);
    }

    /// Attach the cloud spend tracker for G-Counter fleet spend gossip.
    pub async fn set_spend_tracker(&self, tracker: crate::ai::spend::SpendTracker) {
        *self.spend_tracker.write().await = Some(tracker);
    }

    /// Shared handle to the live SSRF-proof `PeerLocal` inference lease registry.
    pub fn inference_lease_registry(
        &self,
    ) -> Arc<std::sync::RwLock<inference_lease::InferenceLeaseRegistry>> {
        Arc::clone(&self.inference_leases)
    }

    pub async fn status(&self) -> MeshStatusInfo {
        let (
            active_transport,
            wg_interface,
            tcp_listen_addr,
            trusted_peers_len,
            event_log_len,
            public_endpoint,
            peers,
        ) = {
            let state = self.state.read().await;
            let mut peers: Vec<PeerInfo> = state.peers.values().cloned().collect();
            peers.sort_by(|a, b| a.id.cmp(&b.id));
            (
                state.active_transport.clone(),
                state.wg_interface.clone(),
                state.tcp_listen_addr.map(|a| a.to_string()),
                state.trusted_peers.len(),
                state.log.len(),
                state.public_endpoint.clone(),
                peers,
            )
        };
        let connected_peers = peers
            .iter()
            .filter(|p| matches!(p.status, PeerStatus::Connected))
            .count();
        let relay_connected = self
            .relay_client
            .read()
            .await
            .as_ref()
            .is_some_and(|c| c.is_connected());

        MeshStatusInfo {
            enabled: self.sync_config.enabled,
            device_id: self.keys.id(),
            transport: active_transport,
            interface: wg_interface,
            listen_addr: tcp_listen_addr,
            trusted_peers: trusted_peers_len,
            connected_peers,
            event_log_len,
            peers,
            public_endpoint,
            relay_connected,
        }
    }

    fn ensure_endpoint_port(ep: &str, default_port: u16) -> String {
        let trimmed = ep.trim();
        if trimmed.parse::<SocketAddr>().is_ok() {
            return trimmed.to_string();
        }
        if let Ok(ip) = trimmed.parse::<std::net::IpAddr>() {
            return SocketAddr::new(ip, default_port).to_string();
        }
        if trimmed.contains(':') {
            trimmed.to_string()
        } else {
            format!("{trimmed}:{default_port}")
        }
    }

    pub async fn generate_pairing_code(&self, endpoint: Option<String>) -> PairingCodeInfo {
        let (wg_local_ip, tcp_listen_addr, public_endpoint) = {
            let state = self.state.read().await;
            (
                state.wg.as_ref().map(|w| w.local_ip().to_string()),
                state.tcp_listen_addr,
                state.public_endpoint.clone(),
            )
        };

        let (resolved_endpoint, wg_ip, sync_port) = if let Some(local_ip) = wg_local_ip {
            let ep = endpoint
                .map(|e| e.trim().to_string())
                .filter(|e| !e.is_empty())
                .map(|e| Self::ensure_endpoint_port(&e, self.sync_config.mesh_port))
                .or(public_endpoint)
                .or_else(|| {
                    tcp_listen_addr.map(|a| {
                        let host = if a.ip().is_unspecified() {
                            "127.0.0.1".to_string()
                        } else {
                            a.ip().to_string()
                        };
                        format!("{host}:{}", self.sync_config.mesh_port)
                    })
                });
            let sp = tcp_listen_addr
                .map(|a| a.port())
                .or(Some(self.sync_config.sync_port));
            (ep, Some(local_ip), sp)
        } else {
            let ep = endpoint
                .map(|e| e.trim().to_string())
                .filter(|e| !e.is_empty())
                .or(public_endpoint)
                .or_else(|| {
                    tcp_listen_addr.map(|a| {
                        if a.ip().is_unspecified() {
                            format!("127.0.0.1:{}", a.port())
                        } else {
                            a.to_string()
                        }
                    })
                });
            (ep, None, None)
        };

        let payload = PairingPayload {
            device_id: self.keys.id(),
            endpoint: resolved_endpoint.clone(),
            name: Some(self.sync_config.device_name.clone()),
            wg_ip,
            sync_port,
        };

        let json = serde_json::to_vec(&payload).unwrap_or_default();
        let encoded = base64::engine::general_purpose::STANDARD.encode(json);
        let code = format!("mycel-pair-v1:{encoded}");

        PairingCodeInfo {
            device_id: self.keys.id(),
            code,
            endpoint: resolved_endpoint,
        }
    }

    pub async fn add_trusted_peer(
        &self,
        peer_id: &str,
        name: Option<String>,
        endpoint: Option<String>,
    ) -> Result<(PeerInfo, usize)> {
        self.add_trusted_peer_with_wg(peer_id, name, endpoint, None, None)
            .await
    }

    async fn add_trusted_peer_with_wg(
        &self,
        peer_id: &str,
        name: Option<String>,
        endpoint: Option<String>,
        wg_ip: Option<String>,
        sync_port: Option<u16>,
    ) -> Result<(PeerInfo, usize)> {
        let peer_id = peer_id.trim();
        if peer_id.is_empty() {
            return Err(anyhow!("Peer ID cannot be empty"));
        }
        if peer_id == self.keys.id() {
            return Err(anyhow!("Cannot add own device ID as a trusted peer"));
        }
        let peer_pk = decode_id(peer_id)
            .ok_or_else(|| anyhow!("Invalid peer ID: expected base64-encoded 32-byte key"))?;

        let trusted_path = self.context_path.join("trusted_peers.json");
        let disk_revoked = sovereignty::load_revoked_peer_ids(
            &sovereignty::revoked_peers_path_for(&trusted_path),
        )?;
        {
            let mut state = self.state.write().await;
            state.revoked_peers.extend(disk_revoked);
            if state.revoked_peers.contains(peer_id) {
                return Err(anyhow!(
                    "Refusing to add revoked peer {}; device is in revoked_peers.json",
                    peer_id
                ));
            }
        }

        let clean_name = name.map(|n| n.trim().to_string()).filter(|n| !n.is_empty());
        let clean_endpoint = endpoint
            .map(|e| e.trim().to_string())
            .filter(|e| !e.is_empty());
        let clean_wg_ip = wg_ip
            .map(|w| w.trim().to_string())
            .filter(|w| !w.is_empty());

        let (peer_info, persisted_snapshot, wg_registration, connected_count) = {
            let mut state = self.state.write().await;
            state.trusted_peers.insert(peer_id.to_string());

            let wg_opt = state.wg.clone();
            let wg_registration = if let Some(wg) = wg_opt {
                let allowed_ip = match &clean_wg_ip {
                    Some(ip_str) => wireguard::parse_wg_cidr(ip_str)
                        .map(|(ip, _)| ip)
                        .with_context(|| format!("Invalid peer wg_ip '{ip_str}'"))?,
                    None => wireguard::derive_mesh_ip(peer_pk.as_bytes()),
                };
                let wg_endpoint = clean_endpoint
                    .as_deref()
                    .map(|ep| Self::ensure_endpoint_port(ep, self.sync_config.mesh_port));
                let peer_sync_port = sync_port.unwrap_or(self.sync_config.sync_port);
                let overlay_tcp_addr = format!("{allowed_ip}:{peer_sync_port}");

                state.peer_wg.insert(
                    peer_id.to_string(),
                    PeerWireGuardMeta {
                        wg_ip: Some(allowed_ip.to_string()),
                        wg_endpoint: wg_endpoint.clone(),
                    },
                );

                let entry = state
                    .peers
                    .entry(peer_id.to_string())
                    .or_insert_with(|| PeerInfo {
                        id: peer_id.to_string(),
                        name: clean_name
                            .clone()
                            .unwrap_or_else(|| format_short_peer_name(peer_id)),
                        status: PeerStatus::Disconnected,
                        addresses: Vec::new(),
                    });

                if let Some(new_name) = &clean_name {
                    entry.name = new_name.clone();
                }

                // Store overlay TCP address FIRST so anti-entropy traffic routes through mycel0.
                entry.addresses.retain(|a| a != &overlay_tcp_addr);
                entry.addresses.insert(0, overlay_tcp_addr);
                if entry.addresses.len() > MAX_PEER_ADDRESSES {
                    entry.addresses.truncate(MAX_PEER_ADDRESSES);
                }

                Some((wg, allowed_ip, wg_endpoint))
            } else {
                let entry = state
                    .peers
                    .entry(peer_id.to_string())
                    .or_insert_with(|| PeerInfo {
                        id: peer_id.to_string(),
                        name: clean_name
                            .clone()
                            .unwrap_or_else(|| format_short_peer_name(peer_id)),
                        status: PeerStatus::Disconnected,
                        addresses: Vec::new(),
                    });

                if let Some(new_name) = &clean_name {
                    entry.name = new_name.clone();
                }
                if let Some(ep) = &clean_endpoint {
                    if !entry.addresses.iter().any(|a| a == ep) {
                        if entry.addresses.len() >= MAX_PEER_ADDRESSES {
                            entry.addresses.remove(0);
                        }
                        entry.addresses.push(ep.clone());
                    }
                }

                None
            };

            let peer_info = state
                .peers
                .get(peer_id)
                .cloned()
                .ok_or_else(|| anyhow!("Peer missing from state after insert"))?;
            let snapshot = Self::build_persisted_peers(&state);
            let connected_count = state
                .peers
                .values()
                .filter(|p| matches!(p.status, PeerStatus::Connected))
                .count();
            if let Ok(mut reg) = self.inference_leases.write() {
                reg.set_trusted_peers(state.trusted_peers.clone());
            }
            (peer_info, snapshot, wg_registration, connected_count)
        };

        let persisted_path = self.context_path.join("trusted_peers.json");
        write_trusted_peers_atomically(&persisted_path, &persisted_snapshot)?;

        if let Some((wg, allowed_ip, wg_endpoint)) = wg_registration {
            if let Err(e) = wg
                .set_peer(
                    peer_id,
                    allowed_ip,
                    wg_endpoint.as_deref(),
                    self.sync_config.persistent_keepalive_secs,
                )
                .await
            {
                warn!(
                    peer = %peer_id,
                    error = %e,
                    "Failed to register peer on WireGuard interface"
                );
            }
        }

        let _ = self.event_bus.send(SystemEvent::SyncStateChanged {
            peers_connected: connected_count,
            state: "peer_paired".to_string(),
        });

        let relay_ready = self
            .relay_client
            .read()
            .await
            .as_ref()
            .is_some_and(|c| c.is_connected());
        let synced_events =
            if (!peer_info.addresses.is_empty() || relay_ready) && self.sync_config.enabled {
                match self.sync_with_peer(peer_id).await {
                    Ok(n) => n,
                    Err(e) => {
                        debug!(peer = %peer_id, error = %e, "Initial sync after pairing failed");
                        0
                    }
                }
            } else {
                0
            };

        let updated_peer = self
            .state
            .read()
            .await
            .peers
            .get(peer_id)
            .cloned()
            .unwrap_or(peer_info);

        Ok((updated_peer, synced_events))
    }

    /// Revoke a lost or compromised device, persisting the revocation in
    /// `revoked_peers.json` and removing it from runtime trust & WireGuard state.
    pub async fn revoke_peer(&self, device_id: &str) -> Result<sovereignty::RevokeReport> {
        let trusted_path = self.context_path.join("trusted_peers.json");
        let report = sovereignty::revoke_peer(&trusted_path, device_id)?;

        let (wg_opt, connected_count) = {
            let mut state = self.state.write().await;
            state.trusted_peers.remove(&report.device_id);
            state.peers.remove(&report.device_id);
            state.peer_wg.remove(&report.device_id);
            state.revoked_peers.insert(report.device_id.clone());
            if let Ok(mut reg) = self.inference_leases.write() {
                reg.revoke_device(&report.device_id);
                reg.set_trusted_peers(state.trusted_peers.clone());
            }
            let connected_count = state
                .peers
                .values()
                .filter(|p| matches!(p.status, PeerStatus::Connected))
                .count();
            (state.wg.clone(), connected_count)
        };

        if let Some(wg) = wg_opt {
            if let Err(e) = wg.remove_peer(&report.device_id).await {
                warn!(
                    peer = %report.device_id,
                    error = %e,
                    "Failed to remove revoked peer from WireGuard interface"
                );
            }
        }

        let _ = self.event_bus.send(SystemEvent::SyncStateChanged {
            peers_connected: connected_count,
            state: "peer_revoked".to_string(),
        });

        Ok(report)
    }

    pub async fn pair_peer(&self, code_or_id: &str) -> Result<(PeerInfo, usize)> {
        let trimmed = code_or_id.trim();
        if let Some(encoded) = trimmed.strip_prefix("mycel-pair-v1:") {
            let raw = base64::engine::general_purpose::STANDARD
                .decode(encoded.trim())
                .context("Invalid base64 in pairing code")?;
            let payload: PairingPayload =
                serde_json::from_slice(&raw).context("Invalid JSON in pairing code")?;
            self.add_trusted_peer_with_wg(
                &payload.device_id,
                payload.name,
                payload.endpoint,
                payload.wg_ip,
                payload.sync_port,
            )
            .await
        } else {
            self.add_trusted_peer(trimmed, None, None).await
        }
    }

    fn build_persisted_peers(state: &SyncState) -> PersistedTrustedPeers {
        let mut trusted_peers: Vec<String> = state.trusted_peers.iter().cloned().collect();
        trusted_peers.sort();

        let mut peers = HashMap::new();
        for (id, info) in &state.peers {
            if state.trusted_peers.contains(id) {
                let wg_meta = state.peer_wg.get(id);
                peers.insert(
                    id.clone(),
                    PersistedPeerMeta {
                        name: Some(info.name.clone()),
                        addresses: info.addresses.clone(),
                        wg_ip: wg_meta.and_then(|m| m.wg_ip.clone()),
                        wg_endpoint: wg_meta.and_then(|m| m.wg_endpoint.clone()),
                    },
                );
            }
        }

        PersistedTrustedPeers {
            trusted_peers,
            peers,
        }
    }

    async fn setup_wireguard_dataplane(&self) -> Result<(wireguard::KernelWireGuard, TcpListener)> {
        let (local_ip, prefix_len) = match &self.sync_config.wg_address {
            Some(addr_str) => wireguard::parse_wg_cidr(addr_str)
                .with_context(|| format!("Invalid [mesh] wg_address '{}'", addr_str))?,
            None => (wireguard::derive_mesh_ip(self.keys.public.as_bytes()), 16),
        };

        let wg = wireguard::KernelWireGuard::new(
            self.sync_config.interface.clone(),
            local_ip,
            prefix_len,
        )?;
        let private_b64 = encode_id(&self.keys.private.to_bytes());
        wg.configure_interface(&private_b64, self.sync_config.mesh_port)
            .await?;

        let peers_snapshot = {
            let state = self.state.read().await;
            state
                .trusted_peers
                .iter()
                .map(|id| {
                    let wg_meta = state.peer_wg.get(id);
                    let wg_ip = wg_meta.and_then(|m| m.wg_ip.clone());
                    let ep = wg_meta.and_then(|m| m.wg_endpoint.clone()).or_else(|| {
                        state
                            .peers
                            .get(id)
                            .and_then(|p| p.addresses.first().cloned())
                    });
                    (id.clone(), wg_ip, ep)
                })
                .collect::<Vec<_>>()
        };

        for (peer_id, wg_ip_opt, endpoint) in peers_snapshot {
            if let Some(pk) = decode_id(&peer_id) {
                let allowed_ip = match wg_ip_opt {
                    Some(ip_str) => match wireguard::parse_wg_cidr(&ip_str) {
                        Ok((ip, _)) => ip,
                        Err(e) => {
                            warn!(peer = %peer_id, error = %e, "Invalid persisted wg_ip; deriving fallback");
                            wireguard::derive_mesh_ip(pk.as_bytes())
                        }
                    },
                    None => wireguard::derive_mesh_ip(pk.as_bytes()),
                };
                // Avoid passing the overlay TCP address itself as the WireGuard UDP endpoint.
                let wg_endpoint = endpoint.filter(|ep| !ep.starts_with(&format!("{allowed_ip}:")));
                if let Err(e) = wg
                    .set_peer(
                        &peer_id,
                        allowed_ip,
                        wg_endpoint.as_deref(),
                        self.sync_config.persistent_keepalive_secs,
                    )
                    .await
                {
                    warn!(
                        peer = %peer_id,
                        error = %e,
                        "Failed to configure WireGuard peer"
                    );
                }
            }
        }

        let listener = TcpListener::bind(("0.0.0.0", self.sync_config.sync_port))
            .await
            .with_context(|| {
                format!(
                    "Failed to bind TCP sync listener on port {}",
                    self.sync_config.sync_port
                )
            })?;

        Ok((wg, listener))
    }

    pub async fn start(&self) -> Result<()> {
        if !self.sync_config.enabled {
            info!(
                "Mesh disabled. Mycel ID: {} (add it to [mesh] trusted_peers on your other devices)",
                self.keys.id()
            );
            return Ok(());
        }

        let (active_transport, wg_opt, tcp_listener, udp_socket_opt) =
            match self.sync_config.transport {
                MeshTransportMode::Direct => {
                    let socket = match self.socket.read().await.clone() {
                        Some(s) => s,
                        None => {
                            let s =
                                Self::bind_direct_udp_socket(self.sync_config.mesh_port).await?;
                            *self.socket.write().await = Some(s.clone());
                            s
                        }
                    };
                    let listener = TcpListener::bind(("0.0.0.0", self.sync_config.sync_port))
                        .await
                        .with_context(|| {
                            format!(
                                "Failed to bind Direct TCP sync listener on port {}",
                                self.sync_config.sync_port
                            )
                        })?;
                    ("direct".to_string(), None, listener, Some(socket))
                }
                MeshTransportMode::WireGuard => {
                    let (wg, listener) = self.setup_wireguard_dataplane().await?;
                    ("wireguard".to_string(), Some(wg), listener, None)
                }
                MeshTransportMode::Auto => match self.setup_wireguard_dataplane().await {
                    Ok((wg, listener)) => ("wireguard".to_string(), Some(wg), listener, None),
                    Err(e) => {
                        warn!(
                        "Kernel WireGuard unavailable ({}); falling back to Direct encrypted TCP",
                        e
                    );
                        let socket = match self.socket.read().await.clone() {
                            Some(s) => s,
                            None => {
                                let s = Self::bind_direct_udp_socket(self.sync_config.mesh_port)
                                    .await?;
                                *self.socket.write().await = Some(s.clone());
                                s
                            }
                        };
                        let listener = TcpListener::bind(("0.0.0.0", self.sync_config.sync_port))
                            .await
                            .with_context(|| {
                                format!(
                                    "Failed to bind fallback Direct TCP sync listener on port {}",
                                    self.sync_config.sync_port
                                )
                            })?;
                        ("direct".to_string(), None, listener, Some(socket))
                    }
                },
            };

        let tcp_addr = tcp_listener.local_addr()?;
        {
            let mut state = self.state.write().await;
            state.active_transport = active_transport.clone();
            state.wg_interface = wg_opt.as_ref().map(|w| w.interface().to_string());
            state.wg = wg_opt;
            state.tcp_listen_addr = Some(tcp_addr);
        }

        let udp_port = udp_socket_opt
            .as_ref()
            .and_then(|s| s.local_addr().ok())
            .map(|a| a.port())
            .unwrap_or(self.sync_config.mesh_port);
        info!(
            "Sync service starting (transport={}, tcp={}, udp_port={}). Mycel ID: {}",
            active_transport,
            tcp_addr,
            udp_port,
            self.keys.id()
        );

        if let Some(mdns) = &self.mdns {
            self.start_discovery(mdns, udp_port).await?;
        }

        if self.sync_config.blockchain_sync {
            self.start_blockchain_sync().await?;
        }

        // Spawn UDP listener loop only in Direct mode
        if let Some(socket) = udp_socket_opt {
            let service = self.clone();
            tokio::spawn(async move {
                if let Err(e) = service.listen_loop(socket).await {
                    error!("Mesh UDP listener loop error: {}", e);
                }
            });
        }

        // Best-effort STUN public endpoint discovery (never fails startup)
        if !self.sync_config.stun_servers.is_empty() {
            let stun_bind = SocketAddr::from(([0, 0, 0, 0], 0));
            match nat::discover_public_endpoint(
                stun_bind,
                &self.sync_config.stun_servers,
                Duration::from_secs(2),
            )
            .await
            {
                Ok(public_addr) => {
                    info!("Discovered public endpoint via STUN: {}", public_addr);
                    self.state.write().await.public_endpoint = Some(public_addr.to_string());
                }
                Err(e) => {
                    warn!(
                        "STUN public endpoint discovery failed (continuing without public endpoint): {}",
                        e
                    );
                }
            }
        }

        // Optional embedded zero-knowledge relay server
        if self.sync_config.relay_server_enabled {
            if let Some(listen_addr) = self
                .sync_config
                .relay_listen_addr
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let relay_server = relay::MeshRelayServer::bind(listen_addr).await?;
                let relay_shutdown_rx = self.shutdown_tx.subscribe();
                tokio::spawn(async move {
                    if let Err(e) = relay_server.run(relay_shutdown_rx).await {
                        error!("Embedded MeshRelayServer error: {}", e);
                    }
                });
            }
        }

        // Optional zero-knowledge relay client fallback
        if self.sync_config.relay_enabled {
            if let Some(relay_addr) = self
                .sync_config
                .relay_addr
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
            {
                let (client, mut incoming_rx) = relay::RelayClient::start(
                    relay_addr,
                    self.device_id(),
                    self.keys.private.to_bytes(),
                    self.shutdown_tx.subscribe(),
                );
                *self.relay_client.write().await = Some(client);

                let service = self.clone();
                let mut relay_shutdown_rx = self.shutdown_tx.subscribe();
                tokio::spawn(async move {
                    loop {
                        tokio::select! {
                            maybe_msg = incoming_rx.recv() => {
                                let Some((from_device_id, payload)) = maybe_msg else {
                                    break;
                                };
                                if let Err(e) = service.handle_relay_payload(&from_device_id, &payload).await {
                                    debug!(from = %from_device_id, error = %e, "Rejected or failed incoming relay payload");
                                }
                            }
                            _ = relay_shutdown_rx.changed() => {
                                if *relay_shutdown_rx.borrow() {
                                    break;
                                }
                            }
                        }
                    }
                });
            }
        }

        // Spawn TCP anti-entropy listener loop
        let service = self.clone();
        tokio::spawn(async move {
            if let Err(e) = service.tcp_listen_loop(tcp_listener).await {
                error!("Mesh TCP listener loop error: {}", e);
            }
        });

        // Spawn periodic anti-entropy catch-up loop on startup/reconnect
        let service = self.clone();
        let mut shutdown_rx = self.shutdown_tx.subscribe();
        tokio::spawn(async move {
            tokio::select! {
                _ = tokio::time::sleep(std::time::Duration::from_secs(1)) => {}
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        return;
                    }
                }
            }
            service.sync_all_peers().await;

            let mut interval = tokio::time::interval(std::time::Duration::from_secs(5));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            interval.tick().await;
            loop {
                tokio::select! {
                    _ = interval.tick() => {
                        service.sync_all_peers().await;
                    }
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                }
            }
        });

        // Start event bus listener
        let service = self.clone();
        let mut receiver = self.event_bus.subscribe();
        tokio::spawn(async move {
            while let Ok(event) = receiver.recv().await {
                match event {
                    SystemEvent::CapabilityCreated {
                        name,
                        language,
                        source_code,
                    } => {
                        info!("Broadcasting new capability to mesh: {}", name);
                        let _ = service
                            .create_event(SyncOperation::AddCapability {
                                name,
                                language,
                                code: source_code,
                            })
                            .await;
                    }
                    SystemEvent::ToolCalled { .. }
                    | SystemEvent::McpServerRestarted { .. }
                    | SystemEvent::ExecutionFailed { .. }
                    | SystemEvent::RecoveryDecided { .. }
                    | SystemEvent::ConfirmationRequired { .. }
                    | SystemEvent::ProviderHealthChanged { .. }
                    | SystemEvent::SyncStateChanged { .. }
                    | SystemEvent::SpendApprovalRequired { .. }
                    | SystemEvent::BudgetPacingChanged { .. } => {}
                }
            }
        });

        Ok(())
    }

    async fn is_trusted(&self, peer_id: &str) -> bool {
        self.state.read().await.trusted_peers.contains(peer_id)
    }

    async fn set_peer_status(&self, peer_id: &str, status: PeerStatus) {
        let (changed, connected_count, state_label) = {
            let mut state = self.state.write().await;
            let Some(peer) = state.peers.get_mut(peer_id) else {
                return;
            };
            let was_connected = matches!(peer.status, PeerStatus::Connected);
            let now_connected = matches!(status, PeerStatus::Connected);
            if std::mem::discriminant(&peer.status) == std::mem::discriminant(&status) {
                return;
            }
            peer.status = status;
            let connected_count = state
                .peers
                .values()
                .filter(|p| matches!(p.status, PeerStatus::Connected))
                .count();
            let label = match (was_connected, now_connected) {
                (false, true) => Some("peer_connected"),
                (true, false) => Some("peer_disconnected"),
                _ if !now_connected => Some("peer_disconnected"),
                _ => None,
            };
            (true, connected_count, label)
        };

        if changed {
            if let Some(label) = state_label {
                let _ = self.event_bus.send(SystemEvent::SyncStateChanged {
                    peers_connected: connected_count,
                    state: label.to_string(),
                });
            }
        }
    }

    async fn tcp_listen_loop(&self, listener: TcpListener) -> Result<()> {
        let mut shutdown_rx = self.shutdown_tx.subscribe();
        loop {
            tokio::select! {
                res = listener.accept() => {
                    let (stream, remote_addr) = res?;
                    let service = self.clone();
                    tokio::spawn(async move {
                        if let Err(e) = service.handle_tcp_connection(stream, remote_addr).await {
                            debug!(remote = %remote_addr, error = %e, "TCP sync connection closed");
                        }
                    });
                }
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    fn decrypt_wire_frame(
        &self,
        frame: &WireFrame,
        trusted_peers: &HashSet<String>,
    ) -> Result<(String, SyncMessage)> {
        let own_id = self.keys.id();
        if frame.sender_id == own_id || !trusted_peers.contains(&frame.sender_id) {
            return Err(anyhow!(
                "Rejecting sync frame from untrusted sender {}",
                frame.sender_id
            ));
        }
        if frame.version != WIRE_FRAME_VERSION {
            return Err(anyhow!(
                "Unsupported WireFrame version {} from {}",
                frame.version,
                frame.sender_id
            ));
        }

        let peer_pk = decode_id(&frame.sender_id)
            .ok_or_else(|| anyhow!("Invalid sender public key {}", frame.sender_id))?;

        let aad = wire_frame_aad(frame.version, &frame.sender_id, &own_id, &frame.nonce);
        let plaintext = cipher_for(&self.keys.private, &peer_pk)
            .decrypt(
                &frame.nonce.into(),
                Payload {
                    msg: &frame.encrypted_payload,
                    aad: &aad,
                },
            )
            .map_err(|e| {
                anyhow!(
                    "Failed to decrypt sync frame from {}: {}",
                    frame.sender_id,
                    e
                )
            })?;

        let msg: SyncMessage = serde_json::from_slice(&plaintext)
            .context("Failed to deserialize decrypted SyncMessage")?;

        Ok((frame.sender_id.clone(), msg))
    }

    fn validate_incoming_message(
        &self,
        sender_id: &str,
        msg: &SyncMessage,
        trusted_peers: &HashSet<String>,
    ) -> Result<()> {
        let own_id = self.keys.id();
        match msg {
            SyncMessage::PushEvent { event } => {
                if event.device_id != sender_id || event.device_id == own_id {
                    return Err(anyhow!(
                        "PushEvent device_id '{}' does not match authenticated sender '{}'",
                        event.device_id,
                        sender_id
                    ));
                }
                verify_sync_event_signature(event)?;
            }
            SyncMessage::EventBatch { events, .. } => {
                for event in events {
                    if event.device_id == own_id || !trusted_peers.contains(&event.device_id) {
                        return Err(anyhow!(
                            "EventBatch contains event {} from untrusted or self device '{}'",
                            event.id,
                            event.device_id
                        ));
                    }
                    verify_sync_event_signature(event)?;
                }
            }
            SyncMessage::PullSince { .. } => {}
            SyncMessage::SpendGossip { digest } => {
                if digest.device_id != sender_id || digest.device_id == own_id {
                    return Err(anyhow!(
                        "SpendGossip device_id '{}' does not match authenticated sender '{}'",
                        digest.device_id,
                        sender_id
                    ));
                }
            }
            SyncMessage::MemoryDigest { .. } | SyncMessage::MemoryDelta { .. } => {}
            SyncMessage::InferenceLeaseAnnounce { lease } => {
                if lease.device_id != sender_id || lease.device_id == own_id {
                    return Err(anyhow!(
                        "InferenceLease device_id '{}' does not match authenticated sender '{}'",
                        lease.device_id,
                        sender_id
                    ));
                }
                inference_lease::verify_inference_lease_signature(lease)?;
            }
        }
        Ok(())
    }

    async fn handle_tcp_connection(
        &self,
        stream: TcpStream,
        remote_addr: SocketAddr,
    ) -> Result<()> {
        let (read_half, mut write_half) = stream.into_split();
        let mut reader = BufReader::new(read_half);

        let Some(first_frame) = read_wire_frame(&mut reader).await? else {
            return Ok(());
        };

        let trusted_peers = self.state.read().await.trusted_peers.clone();
        let (sender_id, msg) = self.decrypt_wire_frame(&first_frame, &trusted_peers)?;
        self.validate_incoming_message(&sender_id, &msg, &trusted_peers)?;
        self.set_peer_status(&sender_id, PeerStatus::Connected)
            .await;

        let peer_pk = decode_id(&sender_id)
            .ok_or_else(|| anyhow!("Invalid peer public key {}", sender_id))?;

        match msg {
            SyncMessage::PushEvent { event } => {
                if self.should_accept_inbound_event(&event) {
                    self.apply_event_internal(event).await?;
                }
            }
            SyncMessage::PullSince { clock } => {
                let (missing, sender_clock) = {
                    let state = self.state.read().await;
                    (
                        state.log.events_missing_for(&clock),
                        state.local_clock.clone(),
                    )
                };

                let reply = SyncMessage::EventBatch {
                    events: missing,
                    sender_clock,
                };
                let reply_frame =
                    seal_sync_message(&self.keys.private, &self.keys.id(), &peer_pk, &reply)?;
                let mut line = serde_json::to_string(&reply_frame)?;
                line.push('\n');
                tokio::time::timeout(TCP_IO_TIMEOUT, write_half.write_all(line.as_bytes()))
                    .await
                    .map_err(|_| anyhow!("Timed out writing EventBatch reply"))??;
                tokio::time::timeout(TCP_IO_TIMEOUT, write_half.flush())
                    .await
                    .map_err(|_| anyhow!("Timed out flushing EventBatch reply"))??;

                // Read optional reverse EventBatch from client before closing.
                if let Some(reverse_frame) = read_wire_frame(&mut reader).await? {
                    let trusted_now = self.state.read().await.trusted_peers.clone();
                    let (rev_sender, rev_msg) =
                        self.decrypt_wire_frame(&reverse_frame, &trusted_now)?;
                    if rev_sender != sender_id {
                        return Err(anyhow!(
                            "Reverse batch sender {} changed mid-stream (expected {})",
                            rev_sender,
                            sender_id
                        ));
                    }
                    self.validate_incoming_message(&rev_sender, &rev_msg, &trusted_now)?;
                    if let SyncMessage::EventBatch { events, .. } = rev_msg {
                        for event in events {
                            if self.should_accept_inbound_event(&event) {
                                self.apply_event_internal(event).await?;
                            }
                        }
                    }
                }
            }
            SyncMessage::EventBatch { events, .. } => {
                for event in events {
                    if self.should_accept_inbound_event(&event) {
                        self.apply_event_internal(event).await?;
                    }
                }
            }
            SyncMessage::SpendGossip { digest } => {
                if let Some(tracker) = self.spend_tracker.read().await.clone() {
                    let _ = tracker.merge_peer_digest(&digest);
                    let reply = SyncMessage::SpendGossip {
                        digest: tracker.export_fleet_digest(&self.keys.id()),
                    };
                    let reply_frame =
                        seal_sync_message(&self.keys.private, &self.keys.id(), &peer_pk, &reply)?;
                    let mut line = serde_json::to_string(&reply_frame)?;
                    line.push('\n');
                    tokio::time::timeout(TCP_IO_TIMEOUT, write_half.write_all(line.as_bytes()))
                        .await
                        .map_err(|_| anyhow!("Timed out writing SpendGossip reply"))??;
                    tokio::time::timeout(TCP_IO_TIMEOUT, write_half.flush())
                        .await
                        .map_err(|_| anyhow!("Timed out flushing SpendGossip reply"))??;
                }
            }
            SyncMessage::MemoryDigest { digest } => {
                if let Some(memory) = self.memory_service.read().await.clone() {
                    let delta = memory.diff_for_peer(&digest).await;
                    let reply = SyncMessage::MemoryDelta { delta };
                    let reply_frame =
                        seal_sync_message(&self.keys.private, &self.keys.id(), &peer_pk, &reply)?;
                    let mut line = serde_json::to_string(&reply_frame)?;
                    line.push('\n');
                    tokio::time::timeout(TCP_IO_TIMEOUT, write_half.write_all(line.as_bytes()))
                        .await
                        .map_err(|_| anyhow!("Timed out writing MemoryDelta reply"))??;
                    tokio::time::timeout(TCP_IO_TIMEOUT, write_half.flush())
                        .await
                        .map_err(|_| anyhow!("Timed out flushing MemoryDelta reply"))??;

                    if let Some(rev_frame) = read_wire_frame(&mut reader).await? {
                        let trusted_now = self.state.read().await.trusted_peers.clone();
                        let (rev_sender, rev_msg) =
                            self.decrypt_wire_frame(&rev_frame, &trusted_now)?;
                        if rev_sender == sender_id
                            && self
                                .validate_incoming_message(&rev_sender, &rev_msg, &trusted_now)
                                .is_ok()
                        {
                            if let SyncMessage::MemoryDelta { delta } = rev_msg {
                                let _ = memory.apply_remote_delta(&delta).await;
                            }
                        }
                    }
                }
            }
            SyncMessage::MemoryDelta { delta } => {
                if let Some(memory) = self.memory_service.read().await.clone() {
                    let _ = memory.apply_remote_delta(&delta).await?;
                }
            }
            SyncMessage::InferenceLeaseAnnounce { lease } => {
                let now_unix = Utc::now().timestamp();
                let res = self
                    .inference_leases
                    .write()
                    .map_err(|_| anyhow!("InferenceLeaseRegistry lock poisoned"))?
                    .register_lease(&lease, remote_addr.ip(), now_unix);
                match res {
                    Ok(verified) => {
                        debug!(
                            peer = %sender_id,
                            endpoint = %verified.endpoint_url,
                            models = ?verified.models,
                            "Registered verified PeerLocal inference lease"
                        );
                    }
                    Err(e) => {
                        warn!(
                            peer = %sender_id,
                            remote = %remote_addr,
                            error = %e,
                            "Rejected InferenceLeaseAnnounce"
                        );
                    }
                }
            }
        }

        debug!(peer = %sender_id, remote = %remote_addr, "Handled TCP sync session");
        Ok(())
    }

    async fn handle_relay_payload(&self, from_device_id: &str, payload: &[u8]) -> Result<()> {
        let frame: WireFrame =
            serde_json::from_slice(payload).context("Invalid WireFrame in relay payload")?;

        // Enforce pre-decryption trust check before touching any AEAD state.
        let trusted_peers = self.state.read().await.trusted_peers.clone();
        let own_id = self.keys.id();
        if frame.sender_id != from_device_id
            || frame.sender_id == own_id
            || !trusted_peers.contains(&frame.sender_id)
        {
            return Err(anyhow!(
                "Rejecting untrusted or mismatched relay frame from {} (frame sender {})",
                from_device_id,
                frame.sender_id
            ));
        }

        let (sender_id, msg) = self.decrypt_wire_frame(&frame, &trusted_peers)?;
        self.validate_incoming_message(&sender_id, &msg, &trusted_peers)?;
        self.set_peer_status(&sender_id, PeerStatus::Connected)
            .await;

        match msg {
            SyncMessage::PushEvent { event } => {
                if self.should_accept_inbound_event(&event) {
                    self.apply_event_internal(event).await?;
                }
            }
            SyncMessage::PullSince { clock } => {
                let (missing, sender_clock) = {
                    let state = self.state.read().await;
                    (
                        state.log.events_missing_for(&clock),
                        state.local_clock.clone(),
                    )
                };
                let reply = SyncMessage::EventBatch {
                    events: missing,
                    sender_clock,
                };
                self.send_via_relay(&sender_id, &reply).await?;
            }
            SyncMessage::EventBatch { events, .. } => {
                for event in events {
                    if self.should_accept_inbound_event(&event) {
                        self.apply_event_internal(event).await?;
                    }
                }
            }
            SyncMessage::SpendGossip { digest } => {
                if let Some(tracker) = self.spend_tracker.read().await.clone() {
                    let _ = tracker.merge_peer_digest(&digest);
                }
            }
            SyncMessage::MemoryDigest { digest } => {
                if let Some(memory) = self.memory_service.read().await.clone() {
                    let delta = memory.diff_for_peer(&digest).await;
                    let _ = self
                        .send_via_relay(&sender_id, &SyncMessage::MemoryDelta { delta })
                        .await;
                }
            }
            SyncMessage::MemoryDelta { delta } => {
                if let Some(memory) = self.memory_service.read().await.clone() {
                    let _ = memory.apply_remote_delta(&delta).await?;
                }
            }
            SyncMessage::InferenceLeaseAnnounce { .. } => {
                // Leases require a verified direct transport IP (SSRF defense); ignore over relay.
                debug!(
                    peer = %sender_id,
                    "Ignoring relayed InferenceLeaseAnnounce (requires verified peer IP)"
                );
            }
        }

        Ok(())
    }

    async fn send_via_relay(&self, peer_id: &str, msg: &SyncMessage) -> Result<()> {
        if !self.is_trusted(peer_id).await {
            return Err(anyhow!("Refusing to relay to untrusted peer {}", peer_id));
        }
        let client = self
            .relay_client
            .read()
            .await
            .clone()
            .ok_or_else(|| anyhow!("Relay client not configured"))?;
        if !client.is_connected() {
            return Err(anyhow!("Relay client not connected"));
        }
        let peer_pk = decode_id(peer_id).ok_or_else(|| anyhow!("Invalid peer public key"))?;
        let frame = seal_sync_message(&self.keys.private, &self.keys.id(), &peer_pk, msg)?;
        let payload = serde_json::to_vec(&frame)?;
        client.forward(peer_id, payload).await?;
        Ok(())
    }

    pub async fn sync_with_peer(&self, peer_id: &str) -> Result<usize> {
        if !self.sync_config.enabled {
            return Err(anyhow!("Mesh sync is disabled"));
        }

        let (peer_pk, addresses, local_clock, trusted_peers) = {
            let state = self.state.read().await;
            if !state.trusted_peers.contains(peer_id) {
                return Err(anyhow!("Peer {} is not in trusted_peers", peer_id));
            }
            let pk =
                decode_id(peer_id).ok_or_else(|| anyhow!("Invalid peer public key {}", peer_id))?;
            let addrs = state
                .peers
                .get(peer_id)
                .map(|p| p.addresses.clone())
                .unwrap_or_default();
            (
                pk,
                addrs,
                state.local_clock.clone(),
                state.trusted_peers.clone(),
            )
        };

        if addresses.is_empty() {
            if self
                .send_via_relay(
                    peer_id,
                    &SyncMessage::PullSince {
                        clock: local_clock.clone(),
                    },
                )
                .await
                .is_ok()
            {
                self.set_peer_status(peer_id, PeerStatus::Connected).await;
                return Ok(0);
            }
            return Err(anyhow!("No known endpoint address for peer {}", peer_id));
        }

        let mut connected_stream: Option<TcpStream> = None;
        let mut last_err: Option<anyhow::Error> = None;
        for addr_str in &addresses {
            match tokio::time::timeout(TCP_CONNECT_TIMEOUT, TcpStream::connect(addr_str)).await {
                Ok(Ok(stream)) => {
                    connected_stream = Some(stream);
                    break;
                }
                Ok(Err(e)) => {
                    last_err = Some(anyhow!("Failed to connect to {}: {}", addr_str, e));
                }
                Err(_) => {
                    last_err = Some(anyhow!("Timed out connecting to {}", addr_str));
                }
            }
        }

        let mut stream = match connected_stream {
            Some(s) => s,
            None => {
                if self
                    .send_via_relay(
                        peer_id,
                        &SyncMessage::PullSince {
                            clock: local_clock.clone(),
                        },
                    )
                    .await
                    .is_ok()
                {
                    self.set_peer_status(peer_id, PeerStatus::Connected).await;
                    return Ok(0);
                }
                self.set_peer_status(peer_id, PeerStatus::Disconnected)
                    .await;
                return Err(last_err.unwrap_or_else(|| anyhow!("Failed to connect to peer")));
            }
        };

        self.set_peer_status(peer_id, PeerStatus::Connected).await;

        let own_id = self.keys.id();
        let pull_msg = SyncMessage::PullSince {
            clock: local_clock.clone(),
        };
        let pull_frame = seal_sync_message(&self.keys.private, &own_id, &peer_pk, &pull_msg)?;
        write_wire_frame(&mut stream, &pull_frame).await?;

        let (read_half, mut write_half) = stream.into_split();
        let mut reader = BufReader::new(read_half);

        let reply_frame = read_wire_frame(&mut reader).await?.ok_or_else(|| {
            anyhow!(
                "Peer {} closed connection before sending EventBatch",
                peer_id
            )
        })?;

        let (sender_id, reply_msg) = self.decrypt_wire_frame(&reply_frame, &trusted_peers)?;
        if sender_id != peer_id {
            return Err(anyhow!(
                "Expected reply from peer {}, got {}",
                peer_id,
                sender_id
            ));
        }
        self.validate_incoming_message(&sender_id, &reply_msg, &trusted_peers)?;

        let (events, peer_clock) = match reply_msg {
            SyncMessage::EventBatch {
                events,
                sender_clock,
            } => (events, sender_clock),
            other => {
                return Err(anyhow!(
                    "Unexpected response from peer {}: {:?}",
                    peer_id,
                    std::mem::discriminant(&other)
                ));
            }
        };

        let mut applied_count = 0usize;
        for event in events {
            if self.should_accept_inbound_event(&event) && self.apply_event_internal(event).await? {
                applied_count += 1;
            }
        }

        let (missing_for_peer, updated_clock) = {
            let state = self.state.read().await;
            (
                state.log.events_missing_for(&peer_clock),
                state.local_clock.clone(),
            )
        };

        if !missing_for_peer.is_empty() {
            let push_batch = SyncMessage::EventBatch {
                events: missing_for_peer,
                sender_clock: updated_clock,
            };
            let batch_frame =
                seal_sync_message(&self.keys.private, &own_id, &peer_pk, &push_batch)?;
            let mut line = serde_json::to_string(&batch_frame)?;
            line.push('\n');
            tokio::time::timeout(TCP_IO_TIMEOUT, write_half.write_all(line.as_bytes()))
                .await
                .map_err(|_| anyhow!("Timed out writing reverse EventBatch"))??;
            tokio::time::timeout(TCP_IO_TIMEOUT, write_half.flush())
                .await
                .map_err(|_| anyhow!("Timed out flushing reverse EventBatch"))??;
        }
        let _ = write_half.shutdown().await;

        let connected_count = self
            .state
            .read()
            .await
            .peers
            .values()
            .filter(|p| matches!(p.status, PeerStatus::Connected))
            .count();
        let _ = self.event_bus.send(SystemEvent::SyncStateChanged {
            peers_connected: connected_count,
            state: "synced".to_string(),
        });

        Ok(applied_count)
    }

    /// Exchange Phase 6 fleet state (G-Counter cloud spend digest + `SyncPolicy::Synced`
    /// CRDT memory delta) with a single trusted peer over encrypted TCP.
    pub async fn sync_fleet_state_with_peer(&self, peer_id: &str) -> Result<FleetSyncSummary> {
        if !self.sync_config.enabled {
            return Err(anyhow!("Mesh sync is disabled"));
        }

        let (peer_pk, addresses, trusted_peers) = {
            let state = self.state.read().await;
            if !state.trusted_peers.contains(peer_id) {
                return Err(anyhow!("Peer {} is not in trusted_peers", peer_id));
            }
            let pk =
                decode_id(peer_id).ok_or_else(|| anyhow!("Invalid peer public key {}", peer_id))?;
            let addrs = state
                .peers
                .get(peer_id)
                .map(|p| p.addresses.clone())
                .unwrap_or_default();
            (pk, addrs, state.trusted_peers.clone())
        };

        if addresses.is_empty() {
            return Err(anyhow!("No known endpoint address for peer {}", peer_id));
        }

        let own_id = self.keys.id();
        let mut summary = FleetSyncSummary::default();

        // 1. G-Counter fleet spend gossip exchange
        if let Some(tracker) = self.spend_tracker.read().await.clone() {
            if let Some(mut stream) = self.connect_peer_tcp(&addresses).await {
                let digest = tracker.export_fleet_digest(&own_id);
                let frame = seal_sync_message(
                    &self.keys.private,
                    &own_id,
                    &peer_pk,
                    &SyncMessage::SpendGossip { digest },
                )?;
                if write_wire_frame(&mut stream, &frame).await.is_ok() {
                    let (read_half, _write_half) = stream.into_split();
                    let mut reader = BufReader::new(read_half);
                    if let Ok(Some(reply_frame)) = read_wire_frame(&mut reader).await {
                        if let Ok((sender, msg)) =
                            self.decrypt_wire_frame(&reply_frame, &trusted_peers)
                        {
                            if sender == peer_id
                                && self
                                    .validate_incoming_message(&sender, &msg, &trusted_peers)
                                    .is_ok()
                            {
                                if let SyncMessage::SpendGossip { digest } = msg {
                                    summary.spend_merged = tracker.merge_peer_digest(&digest);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Sovereign `SyncPolicy::Synced` LWW CRDT memory digest/delta exchange
        if let Some(memory) = self.memory_service.read().await.clone() {
            if let Some(mut stream) = self.connect_peer_tcp(&addresses).await {
                let local_digest = memory.build_sync_digest().await;
                let frame = seal_sync_message(
                    &self.keys.private,
                    &own_id,
                    &peer_pk,
                    &SyncMessage::MemoryDigest {
                        digest: local_digest,
                    },
                )?;
                write_wire_frame(&mut stream, &frame).await?;
                let (read_half, mut write_half) = stream.into_split();
                let mut reader = BufReader::new(read_half);
                if let Some(reply_frame) = read_wire_frame(&mut reader).await? {
                    let (sender, msg) = self.decrypt_wire_frame(&reply_frame, &trusted_peers)?;
                    if sender == peer_id {
                        self.validate_incoming_message(&sender, &msg, &trusted_peers)?;
                        if let SyncMessage::MemoryDelta { delta } = msg {
                            let apply_stats = memory.apply_remote_delta(&delta).await?;
                            summary.memory_upserts_applied = apply_stats.upserts_applied;
                            summary.memory_tombstones_applied = apply_stats.tombstones_applied;
                        }
                    }
                }
                // Push our own synced records (Peer applies with LWW + receive-side DLP).
                let empty_digest = crate::memory::MemorySyncDigest::default();
                let our_delta = memory.diff_for_peer(&empty_digest).await;
                if !our_delta.upserts.is_empty() || !our_delta.tombstones.is_empty() {
                    summary.memory_upserts_pushed = our_delta.upserts.len();
                    let push_frame = seal_sync_message(
                        &self.keys.private,
                        &own_id,
                        &peer_pk,
                        &SyncMessage::MemoryDelta { delta: our_delta },
                    )?;
                    let mut line = serde_json::to_string(&push_frame)?;
                    line.push('\n');
                    let _ =
                        tokio::time::timeout(TCP_IO_TIMEOUT, write_half.write_all(line.as_bytes()))
                            .await;
                    let _ = tokio::time::timeout(TCP_IO_TIMEOUT, write_half.flush()).await;
                }
                let _ = write_half.shutdown().await;
            }
        }

        Ok(summary)
    }

    async fn connect_peer_tcp(&self, addresses: &[String]) -> Option<TcpStream> {
        for addr_str in addresses {
            if let Ok(Ok(stream)) =
                tokio::time::timeout(TCP_CONNECT_TIMEOUT, TcpStream::connect(addr_str)).await
            {
                return Some(stream);
            }
        }
        None
    }

    /// Sign and announce an authenticated `PeerLocal` GPU [`inference_lease::InferenceLease`]
    /// to all trusted peers with reachable TCP sync endpoints.
    pub async fn announce_inference_lease(
        &self,
        port: u16,
        models: Vec<String>,
        context_window: u32,
        load_factor: f32,
        ttl_secs: u64,
    ) -> Result<usize> {
        if !self.sync_config.enabled {
            return Ok(0);
        }
        let own_id = self.keys.id();
        let mut lease = inference_lease::InferenceLease {
            device_id: own_id.clone(),
            port,
            models,
            context_window,
            load_factor,
            issued_at_unix: Utc::now().timestamp(),
            ttl_secs: ttl_secs.clamp(
                inference_lease::MIN_LEASE_TTL_SECS,
                inference_lease::MAX_LEASE_TTL_SECS,
            ),
            signature: String::new(),
        };
        inference_lease::sign_inference_lease(&self.keys.private, &mut lease)?;

        let peer_targets: Vec<(String, Vec<String>)> = {
            let state = self.state.read().await;
            state
                .trusted_peers
                .iter()
                .filter_map(|id| {
                    state
                        .peers
                        .get(id)
                        .filter(|p| !p.addresses.is_empty())
                        .map(|p| (id.clone(), p.addresses.clone()))
                })
                .collect()
        };

        let mut sent = 0usize;
        for (peer_id, addresses) in peer_targets {
            let Some(peer_pk) = decode_id(&peer_id) else {
                continue;
            };
            let Some(mut stream) = self.connect_peer_tcp(&addresses).await else {
                continue;
            };
            let frame = seal_sync_message(
                &self.keys.private,
                &own_id,
                &peer_pk,
                &SyncMessage::InferenceLeaseAnnounce {
                    lease: lease.clone(),
                },
            )?;
            if write_wire_frame(&mut stream, &frame).await.is_ok() {
                sent += 1;
            }
        }
        Ok(sent)
    }

    /// Encrypt and publish a `SyncPolicy::Synced` [`crate::memory::MemorySyncDelta`] to configured
    /// Nostr relays for a specific trusted `peer_id`. Strictly returns `Ok(0)` when Nostr is disabled.
    pub async fn publish_nostr_memory_delta_for_peer(
        &self,
        peer_id: &str,
        delta: &crate::memory::MemorySyncDelta,
    ) -> Result<usize> {
        if !self.nostr_config.is_active()
            || (delta.upserts.is_empty() && delta.tombstones.is_empty())
        {
            return Ok(0);
        }
        if !self.is_trusted(peer_id).await {
            return Err(anyhow!(
                "Refusing to publish Nostr mailbox delta to untrusted peer {}",
                peer_id
            ));
        }
        let peer_pk = decode_id(peer_id)
            .ok_or_else(|| anyhow!("Invalid trusted peer public key {}", peer_id))?;
        let nostr_keys = nostr::load_or_generate_nostr_keypair(&self.context_path)?;
        let payload = serde_json::to_vec(delta)?;
        let event = nostr::wrap_mailbox_event(
            &nostr_keys,
            &self.keys.id(),
            &peer_pk,
            &payload,
            Utc::now().timestamp(),
        )?;
        nostr::publish_event_to_relays(&self.nostr_config, &event, Duration::from_secs(5)).await
    }

    /// Poll configured Nostr relays for encrypted `kind: 30078` mailbox deltas addressed to
    /// this device, decrypting only messages from trusted, non-revoked peers and applying
    /// them to `MemoryService` (with receive-side DLP). Returns `Ok(0)` when Nostr is disabled.
    pub async fn poll_nostr_mailbox(&self) -> Result<usize> {
        if !self.nostr_config.is_active() {
            return Ok(0);
        }
        let Some(memory) = self.memory_service.read().await.clone() else {
            return Ok(0);
        };
        let since = *self.nostr_last_since.read().await;
        let events = nostr::fetch_mailbox_events_from_relays(
            &self.nostr_config,
            None,
            since,
            100,
            Duration::from_secs(5),
        )
        .await?;
        if events.is_empty() {
            return Ok(0);
        }

        let (trusted_peers, revoked_peers) = {
            let state = self.state.read().await;
            (state.trusted_peers.clone(), state.revoked_peers.clone())
        };

        let mut max_ts = since.unwrap_or(0);
        let mut applied_total = 0usize;
        for ev in events {
            if ev.created_at > max_ts {
                max_ts = ev.created_at;
            }
            let Ok(delivery) = nostr::unwrap_mailbox_event(&ev, &self.keys.private) else {
                continue; // Not addressed to this device's X25519 key
            };
            if revoked_peers.contains(&delivery.sender_device_id)
                || !trusted_peers.contains(&delivery.sender_device_id)
            {
                debug!(
                    sender = %delivery.sender_device_id,
                    "Ignoring Nostr mailbox delivery from untrusted or revoked peer"
                );
                continue;
            }
            if let Ok(delta) =
                serde_json::from_slice::<crate::memory::MemorySyncDelta>(&delivery.payload)
            {
                if let Ok(stats) = memory.apply_remote_delta(&delta).await {
                    applied_total += stats.upserts_applied + stats.tombstones_applied;
                }
            }
        }
        if max_ts > 0 {
            *self.nostr_last_since.write().await = Some(max_ts);
        }
        Ok(applied_total)
    }

    /// Probe local loopback inference port and emit a signed `InferenceLease` heartbeat
    /// to trusted peers if `[mesh] share_local_inference = true` and the server is healthy.
    pub async fn emit_local_inference_lease_if_healthy(&self) -> Result<usize> {
        if !self.sync_config.enabled || !self.sync_config.share_local_inference {
            return Ok(0);
        }
        let port = self.sync_config.inference_lease_port;
        if port < 1024 || self.sync_config.inference_lease_models.is_empty() {
            return Ok(0);
        }
        let local_addr = SocketAddr::from(([127, 0, 0, 1], port));
        let reachable =
            tokio::time::timeout(Duration::from_millis(400), TcpStream::connect(local_addr))
                .await
                .is_ok_and(|res| res.is_ok());
        if !reachable {
            return Ok(0);
        }
        self.announce_inference_lease(
            port,
            self.sync_config.inference_lease_models.clone(),
            self.sync_config.inference_lease_context_window,
            0.25,
            90,
        )
        .await
    }

    pub async fn sync_all_peers(&self) -> usize {
        let peer_ids: Vec<String> = {
            let state = self.state.read().await;
            state.trusted_peers.iter().cloned().collect()
        };

        let mut total = 0usize;
        for peer_id in &peer_ids {
            match self.sync_with_peer(peer_id).await {
                Ok(n) => total += n,
                Err(e) => {
                    debug!(peer = %peer_id, error = %e, "Peer sync skipped or failed");
                }
            }
            if let Ok(summary) = self.sync_fleet_state_with_peer(peer_id).await {
                total += summary.memory_upserts_applied + summary.memory_tombstones_applied;
            }
        }
        if self.sync_config.share_local_inference {
            let _ = self.emit_local_inference_lease_if_healthy().await;
        }
        if self.nostr_config.is_active() {
            if let Some(memory) = self.memory_service.read().await.clone() {
                let empty_digest = crate::memory::MemorySyncDigest {
                    device_id: self.keys.id(),
                    versions: BTreeMap::new(),
                };
                let delta = memory.diff_for_peer(&empty_digest).await;
                if !delta.upserts.is_empty() || !delta.tombstones.is_empty() {
                    for peer_id in &peer_ids {
                        let _ = self
                            .publish_nostr_memory_delta_for_peer(peer_id, &delta)
                            .await;
                    }
                }
            }
            if let Ok(n) = self.poll_nostr_mailbox().await {
                total += n;
            }
        }
        total
    }

    async fn listen_loop(&self, socket: Arc<UdpSocket>) -> Result<()> {
        let mut buf = [0u8; 65535];
        let mut shutdown_rx = self.shutdown_tx.subscribe();
        loop {
            tokio::select! {
                res = socket.recv_from(&mut buf) => {
                    let (len, addr) = res?;
                    self.handle_packet(&buf[..len], addr).await;
                }
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    async fn handle_packet(&self, data: &[u8], addr: SocketAddr) {
        match serde_json::from_slice::<MeshPacket>(data) {
            Ok(MeshPacket::Handshake { public_key }) => {
                if public_key.len() == 32 {
                    let peer_id = encode_id(&public_key);
                    self.note_peer_address(&peer_id, &addr.to_string(), None)
                        .await;
                }
            }
            Ok(MeshPacket::Event {
                nonce,
                encrypted_data,
            }) => {
                let trusted_peers = self.state.read().await.trusted_peers.clone();
                match self.open_from_trusted(&nonce, &encrypted_data, &trusted_peers) {
                    Some((peer_id, event)) => {
                        if event.device_id != peer_id {
                            warn!(
                                "Dropping event {} from {}: claims device {} but was sealed by {}",
                                event.id, addr, event.device_id, peer_id
                            );
                            return;
                        }
                        if let Err(e) = verify_sync_event_signature(&event) {
                            warn!(
                                "Dropping event {} from {}: invalid origin signature ({})",
                                event.id, addr, e
                            );
                            return;
                        }
                        if self.should_accept_inbound_event(&event) {
                            let _ = self.apply_event(event).await;
                        }
                    }
                    None => debug!("Dropping event from {}: not sealed by a trusted peer", addr),
                }
            }
            Err(e) => {
                debug!("Received invalid mesh packet from {}: {}", addr, e);
            }
        }
    }

    /// Record a reachable address for a trusted peer. Returns false (and
    /// records nothing) for untrusted IDs.
    async fn note_peer_address(&self, peer_id: &str, addr: &str, name: Option<&str>) -> bool {
        if !self.is_trusted(peer_id).await {
            debug!("Ignoring untrusted device {} at {}", peer_id, addr);
            return false;
        }
        let mut state = self.state.write().await;
        let peer = state
            .peers
            .entry(peer_id.to_string())
            .or_insert_with(|| PeerInfo {
                id: peer_id.to_string(),
                name: name
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("peer-{}", addr)),
                status: PeerStatus::Connected,
                addresses: Vec::new(),
            });
        if !peer.addresses.iter().any(|a| a == addr) {
            if peer.addresses.len() >= MAX_PEER_ADDRESSES {
                peer.addresses.remove(0);
            }
            peer.addresses.push(addr.to_string());
        }
        peer.status = PeerStatus::Connected;
        debug!("Trusted peer {} reachable at {}", peer_id, addr);
        true
    }

    /// Try to open an event packet with each trusted peer's shared secret.
    fn open_from_trusted(
        &self,
        nonce: &[u8; 12],
        data: &[u8],
        trusted_peers: &HashSet<String>,
    ) -> Option<(String, SyncEvent)> {
        let own_id = self.keys.id();
        for peer_id in trusted_peers {
            let Some(peer_pk) = decode_id(peer_id) else {
                continue;
            };
            let aad = mesh_packet_aad(peer_id, &own_id, nonce);
            let cipher = cipher_for(&self.keys.private, &peer_pk);
            if let Ok(plaintext) = cipher.decrypt(
                nonce.into(),
                Payload {
                    msg: data,
                    aad: &aad,
                },
            ) {
                return match serde_json::from_slice::<SyncEvent>(&plaintext) {
                    Ok(event) => Some((peer_id.clone(), event)),
                    Err(e) => {
                        warn!("Malformed event from trusted peer {}: {}", peer_id, e);
                        None
                    }
                };
            }
        }
        None
    }

    async fn start_discovery(&self, mdns: &ServiceDaemon, port: u16) -> Result<()> {
        let service_type = "_mycel._udp.local.";
        let instance_name = format!("{}.{}", self.sync_config.device_name, uuid::Uuid::new_v4());
        let host_name = format!("{}.local.", self.sync_config.device_name);

        let properties = [("pubkey", self.keys.id())];

        let my_service = ServiceInfo::new(
            service_type,
            &instance_name,
            &host_name,
            "",
            port,
            &properties[..],
        )?;

        mdns.register(my_service)?;
        info!("mDNS discovery active: {}", instance_name);

        let receiver = mdns.browse(service_type)?;
        let service = self.clone();

        tokio::spawn(async move {
            while let Ok(event) = receiver.recv_async().await {
                if let mdns_sd::ServiceEvent::ServiceResolved(info) = event {
                    let Some(pubkey) = info.get_property_val_str("pubkey") else {
                        continue;
                    };
                    let addresses: Vec<String> = info
                        .get_addresses()
                        .iter()
                        .map(|a| format!("{}:{}", a, info.get_port()))
                        .collect();
                    for addr_str in addresses {
                        if service
                            .note_peer_address(pubkey, &addr_str, Some(info.get_fullname()))
                            .await
                        {
                            if let Ok(addr) = addr_str.parse::<SocketAddr>() {
                                let _ = service.send_handshake(addr).await;
                            }
                        }
                    }
                }
            }
        });

        Ok(())
    }

    async fn send_handshake(&self, addr: SocketAddr) -> Result<()> {
        let Some(socket) = self.socket.read().await.clone() else {
            return Ok(());
        };
        let packet = MeshPacket::Handshake {
            public_key: self.keys.public.as_bytes().to_vec(),
        };
        let data = serde_json::to_vec(&packet)?;
        socket.send_to(&data, addr).await?;
        Ok(())
    }

    async fn start_blockchain_sync(&self) -> Result<()> {
        let mcp = self.mcp_manager.clone();
        let account = self.sync_config.near_account.clone();
        let service = self.clone();

        tokio::spawn(async move {
            let mut interval = tokio::time::interval(std::time::Duration::from_secs(60));
            loop {
                interval.tick().await;
                if let (Some(acc), Some(mcp)) = (&account, &*mcp) {
                    debug!("Polling NEAR for global updates for {}", acc);

                    // 1. Poll for peers. The registry only supplies addresses;
                    //    a device must still be in trusted_peers to be used.
                    let peer_args =
                        HashMap::from([("accountId".to_string(), serde_json::json!(acc))]);
                    if let Ok(result) = mcp.call_tool("near_get_peers", peer_args).await {
                        for content in result.content {
                            if let crate::mcp::protocol::ToolContent::Text { text } = content {
                                if let Ok(peers) = serde_json::from_str::<Vec<PeerInfo>>(&text) {
                                    for peer in peers {
                                        for addr_str in &peer.addresses {
                                            if service
                                                .note_peer_address(
                                                    &peer.id,
                                                    addr_str,
                                                    Some(&peer.name),
                                                )
                                                .await
                                            {
                                                if let Ok(addr) = addr_str.parse::<SocketAddr>() {
                                                    let _ = service.send_handshake(addr).await;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 2. Poll for shared capabilities (listed only, never installed)
                    let cap_args = HashMap::from([("query".to_string(), serde_json::json!(acc))]);
                    if let Ok(result) = mcp.call_tool("near_discover_capabilities", cap_args).await
                    {
                        for content in result.content {
                            if let crate::mcp::protocol::ToolContent::Text { text } = content {
                                if let Ok(caps) =
                                    serde_json::from_str::<Vec<serde_json::Value>>(&text)
                                {
                                    for cap in caps {
                                        debug!("Discovered global capability: {:?}", cap["name"]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });

        Ok(())
    }

    /// Record a local change and send it to trusted peers.
    ///
    /// Returns `None` when nothing was produced: the mesh is disabled, or the
    /// operation is a conversation turn and `sync_ai_context` is off.
    pub async fn create_event(&self, operation: SyncOperation) -> Result<Option<SyncEvent>> {
        if !self.sync_config.enabled {
            return Ok(None);
        }
        if matches!(operation, SyncOperation::AddConversationTurn { .. })
            && !self.sync_config.sync_ai_context
        {
            return Ok(None);
        }

        let (event, peers) = {
            let mut state = self.state.write().await;
            let device_id = self.keys.id();
            state.local_clock.increment(&device_id);

            let mut event = SyncEvent {
                id: uuid::Uuid::new_v4().to_string(),
                device_id,
                timestamp: Utc::now(),
                clock: state.local_clock.clone(),
                operation,
                signature: Vec::new(),
            };
            sign_sync_event(&self.keys.private, &mut event)?;

            state.log.append(event.clone())?;
            let peers = state.peers.clone();
            (event, peers)
        };

        for peer in peers.values() {
            let _ = self.send_event(peer, &event).await;
            let delivered = if !peer.addresses.is_empty() {
                self.push_event_tcp(peer, &event).await.is_ok()
            } else {
                false
            };
            if delivered
                || self
                    .send_via_relay(
                        &peer.id,
                        &SyncMessage::PushEvent {
                            event: event.clone(),
                        },
                    )
                    .await
                    .is_ok()
            {
                self.set_peer_status(&peer.id, PeerStatus::Connected).await;
            } else if !peer.addresses.is_empty() {
                debug!(peer = %peer.id, "TCP push failed and relay unavailable; marking peer disconnected");
                self.set_peer_status(&peer.id, PeerStatus::Disconnected)
                    .await;
            }
        }

        Ok(Some(event))
    }

    async fn push_event_tcp(&self, peer: &PeerInfo, event: &SyncEvent) -> Result<()> {
        if !self.is_trusted(&peer.id).await {
            return Err(anyhow!("Refusing to push to untrusted peer {}", peer.id));
        }
        let peer_pk = decode_id(&peer.id).ok_or_else(|| anyhow!("Invalid peer public key"))?;
        let frame = seal_sync_message(
            &self.keys.private,
            &self.keys.id(),
            &peer_pk,
            &SyncMessage::PushEvent {
                event: event.clone(),
            },
        )?;

        let mut last_err: Option<anyhow::Error> = None;
        for addr_str in &peer.addresses {
            match tokio::time::timeout(TCP_CONNECT_TIMEOUT, TcpStream::connect(addr_str)).await {
                Ok(Ok(mut stream)) => {
                    write_wire_frame(&mut stream, &frame).await?;
                    let _ = stream.shutdown().await;
                    return Ok(());
                }
                Ok(Err(e)) => {
                    last_err = Some(anyhow!("TCP connect to {} failed: {}", addr_str, e));
                }
                Err(_) => {
                    last_err = Some(anyhow!("TCP connect to {} timed out", addr_str));
                }
            }
        }

        Err(last_err.unwrap_or_else(|| anyhow!("No reachable addresses for peer {}", peer.id)))
    }

    async fn send_event(&self, peer: &PeerInfo, event: &SyncEvent) -> Result<()> {
        let Some(socket) = self.socket.read().await.clone() else {
            return Ok(());
        };
        if !self.is_trusted(&peer.id).await {
            return Err(anyhow!("Refusing to send to untrusted peer {}", peer.id));
        }
        let peer_pk = decode_id(&peer.id).ok_or_else(|| anyhow!("Invalid peer public key"))?;
        let packet_data = serde_json::to_vec(&seal_event(&self.keys.private, &peer_pk, event)?)?;

        for addr_str in &peer.addresses {
            if let Ok(addr) = addr_str.parse::<SocketAddr>() {
                let _ = socket.send_to(&packet_data, addr).await;
            }
        }

        Ok(())
    }

    pub async fn get_peers(&self) -> Vec<PeerInfo> {
        self.state.read().await.peers.values().cloned().collect()
    }

    fn should_accept_inbound_event(&self, event: &SyncEvent) -> bool {
        match &event.operation {
            SyncOperation::AddConversationTurn { .. } => self.sync_config.sync_ai_context,
            SyncOperation::DefineCommand { .. } => self.sync_config.sync_commands,
            _ => true,
        }
    }

    pub async fn apply_event(&self, event: SyncEvent) -> Result<()> {
        self.apply_event_internal(event).await?;
        Ok(())
    }

    async fn apply_event_internal(&self, event: SyncEvent) -> Result<bool> {
        if !self.should_accept_inbound_event(&event) {
            debug!(
                event_id = %event.id,
                device = %event.device_id,
                "Ignoring inbound sync event disabled by policy"
            );
            return Ok(false);
        }
        debug!(event_id = %event.id, device = %event.device_id, "Applying sync event");

        {
            let mut state = self.state.write().await;
            state.local_clock.merge(&event.clock);
            if !state.log.append(event.clone())? {
                debug!(event_id = %event.id, "Duplicate sync event ignored");
                return Ok(false);
            }
        }

        info!(event_id = %event.id, "Event integrated into local mesh log");

        match event.operation {
            SyncOperation::AddCapability { name, language, .. } => {
                // Never install or execute code received over the network.
                // The event stays in the log; installing it is a user decision.
                warn!(
                    "Received capability '{}' ({}) from device {}; not installed automatically",
                    name, language, event.device_id
                );
            }
            SyncOperation::DefineCommand {
                name,
                description,
                steps_json,
                params,
                script,
            } => {
                let registry = self.command_registry.read().await.clone();
                if let Some(registry) = registry {
                    // Don't overwrite a locally-defined command of the same name.
                    if registry.contains(&name).await {
                        debug!(
                            "DefineCommand from mesh: '{}' already exists locally, skipping",
                            name
                        );
                    } else if let Ok(steps) =
                        serde_json::from_str::<Vec<crate::commands::CommandStep>>(&steps_json)
                    {
                        // Commands only run when the user invokes them by name,
                        // and every step is policy-gated at that point.
                        info!("Installing shared command from mesh: {}", name);
                        let _ = registry
                            .define_full(&name, &description, steps, params, script)
                            .await;
                    }
                }
            }
            SyncOperation::AddConversationTurn {
                session_id,
                user,
                assistant,
            } => {
                if self.sync_config.sync_ai_context {
                    let cm = self.context_manager.read().await.clone();
                    if let Some(cm) = cm {
                        if let Err(e) = cm.apply_synced_turn(&session_id, &user, &assistant).await {
                            warn!(
                                session_id = %session_id,
                                error = %e,
                                "Failed to apply synced conversation turn"
                            );
                        }
                    }
                } else {
                    debug!(
                        session_id = %session_id,
                        "Ignoring AddConversationTurn because sync_ai_context is false"
                    );
                }
            }
            SyncOperation::UpdatePreference { key, value } => {
                let cm = self.context_manager.read().await.clone();
                if let Some(cm) = cm {
                    if let Err(e) = cm.set_user_preference(&key, &value).await {
                        warn!(
                            key = %key,
                            error = %e,
                            "Failed to apply synced preference"
                        );
                    }
                }
            }
            SyncOperation::AddLearnedPattern { trigger, .. } => {
                debug!(trigger = %trigger, "Recorded AddLearnedPattern sync event");
            }
        }

        Ok(true)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerInfo {
    pub id: String,
    pub name: String,
    pub status: PeerStatus,
    pub addresses: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PeerStatus {
    Connected,
    Disconnected,
    Pairing,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct SyncStatus {
    pub files_synced: usize,
    pub conflicts: usize,
    pub last_sync: chrono::DateTime<chrono::Utc>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir() -> String {
        let dir = std::env::temp_dir().join(format!("mycel-sync-test-{}", uuid::Uuid::new_v4()));
        dir.to_string_lossy().to_string()
    }

    fn peer_keys() -> (StaticSecret, String) {
        let secret = StaticSecret::random();
        let id = encode_id(PublicKey::from(&secret).as_bytes());
        (secret, id)
    }

    /// Build a service. `enabled` binds an ephemeral port; mDNS is always off.
    async fn service(trusted: &[String], enabled: bool, sync_ai_context: bool) -> SyncService {
        let config = MycelConfig {
            context_path: temp_dir(),
            mesh: crate::config::MeshConfig {
                enabled,
                listen_port: 0,
                mdns_enabled: false,
                trusted_peers: trusted.to_vec(),
                sync_ai_context,
                transport: MeshTransportMode::Direct,
                sync_port: 0,
                ..Default::default()
            },
            ..Default::default()
        };
        let (tx, _) = broadcast::channel(16);
        SyncService::new(&config, None, tx).await.unwrap()
    }

    fn event_from(device_id: &str, op: SyncOperation) -> SyncEvent {
        SyncEvent {
            id: uuid::Uuid::new_v4().to_string(),
            device_id: device_id.to_string(),
            timestamp: Utc::now(),
            clock: VectorClock::default(),
            operation: op,
            signature: Vec::new(),
        }
    }

    fn signed_event_from(secret: &StaticSecret, op: SyncOperation) -> SyncEvent {
        let device_id = encode_id(PublicKey::from(secret).as_bytes());
        let mut ev = event_from(&device_id, op);
        sign_sync_event(secret, &mut ev).unwrap();
        ev
    }

    fn pref() -> SyncOperation {
        SyncOperation::UpdatePreference {
            key: "k".to_string(),
            value: "v".to_string(),
        }
    }

    fn addr() -> SocketAddr {
        "127.0.0.1:9".parse().unwrap()
    }

    async fn deliver(svc: &SyncService, packet: &MeshPacket) {
        svc.handle_packet(&serde_json::to_vec(packet).unwrap(), addr())
            .await;
    }

    #[test]
    fn test_vector_clock_merge() {
        let mut v1 = VectorClock::default();
        v1.increment("deviceA");
        v1.increment("deviceA");

        let mut v2 = VectorClock::default();
        v2.increment("deviceA");
        v2.increment("deviceB");

        v1.merge(&v2);

        assert_eq!(v1.map.get("deviceA"), Some(&2));
        assert_eq!(v1.map.get("deviceB"), Some(&1));
    }

    #[test]
    fn test_vector_clock_ordering() {
        let mut v1 = VectorClock::default();
        v1.increment("deviceA");

        let mut v2 = VectorClock::default();
        v2.increment("deviceA");
        v2.increment("deviceA");

        assert!(v2.is_ahead_of(&v1));
        assert!(!v1.is_ahead_of(&v2));

        v1.increment("deviceB");
        assert!(!v1.is_ahead_of(&v2));
        assert!(!v2.is_ahead_of(&v1));
    }

    #[test]
    fn test_define_command_operation_roundtrip() {
        let op = SyncOperation::DefineCommand {
            name: "backup".to_string(),
            description: "tar a folder".to_string(),
            steps_json: r#"[{"type":"shell","command":"tar czf {folder}.tgz {folder}"}]"#
                .to_string(),
            params: vec!["folder".to_string()],
            script: None,
        };
        let json = serde_json::to_string(&op).unwrap();
        let back: SyncOperation = serde_json::from_str(&json).unwrap();
        match back {
            SyncOperation::DefineCommand {
                name,
                params,
                script,
                ..
            } => {
                assert_eq!(name, "backup");
                assert_eq!(params, vec!["folder"]);
                assert!(script.is_none());
            }
            _ => panic!("wrong variant"),
        }
    }

    #[tokio::test]
    async fn test_disabled_mesh_binds_nothing_and_emits_nothing() {
        let svc = service(&[], false, true).await;
        assert!(svc.socket.read().await.is_none());
        assert!(svc.mdns.is_none());
        assert!(svc.create_event(pref()).await.unwrap().is_none());
        assert!(svc.state.read().await.log.is_empty());
    }

    #[tokio::test]
    async fn test_untrusted_handshake_ignored() {
        let (_, stranger) = peer_keys();
        let svc = service(&[], false, false).await;
        let pk = decode_id(&stranger).unwrap();
        deliver(
            &svc,
            &MeshPacket::Handshake {
                public_key: pk.as_bytes().to_vec(),
            },
        )
        .await;
        assert!(svc.get_peers().await.is_empty());
    }

    #[tokio::test]
    async fn test_trusted_handshake_records_peer() {
        let (_, friend) = peer_keys();
        let svc = service(std::slice::from_ref(&friend), false, false).await;
        let pk = decode_id(&friend).unwrap();
        deliver(
            &svc,
            &MeshPacket::Handshake {
                public_key: pk.as_bytes().to_vec(),
            },
        )
        .await;
        let peers = svc.get_peers().await;
        assert_eq!(peers.len(), 1);
        assert_eq!(peers[0].id, friend);
        assert_eq!(peers[0].addresses, vec![addr().to_string()]);
    }

    #[tokio::test]
    async fn test_event_from_untrusted_key_rejected() {
        let (stranger_secret, stranger) = peer_keys();
        let svc = service(&[], false, false).await;
        let packet = seal_event(
            &stranger_secret,
            &svc.keys.public,
            &event_from(&stranger, pref()),
        )
        .unwrap();
        deliver(&svc, &packet).await;
        assert!(svc.state.read().await.log.is_empty());
    }

    #[tokio::test]
    async fn test_event_from_trusted_key_accepted() {
        let (friend_secret, friend) = peer_keys();
        let svc = service(std::slice::from_ref(&friend), false, false).await;
        let packet = seal_event(
            &friend_secret,
            &svc.keys.public,
            &signed_event_from(&friend_secret, pref()),
        )
        .unwrap();
        deliver(&svc, &packet).await;
        assert_eq!(svc.state.read().await.log.len(), 1);
        assert!(!svc.state.read().await.log.events()[0].signature.is_empty());
    }

    #[tokio::test]
    async fn test_trusted_peer_cannot_impersonate_another_device() {
        let (friend_secret, friend) = peer_keys();
        let (_, other) = peer_keys();
        let svc = service(&[friend.clone(), other.clone()], false, false).await;
        let packet = seal_event(
            &friend_secret,
            &svc.keys.public,
            &event_from(&other, pref()),
        )
        .unwrap();
        deliver(&svc, &packet).await;
        assert!(svc.state.read().await.log.is_empty());
    }

    #[tokio::test]
    async fn test_capability_from_trusted_peer_is_logged_not_installed() {
        let (friend_secret, friend) = peer_keys();
        let svc = service(std::slice::from_ref(&friend), false, false).await;
        let name = format!("probe-{}", uuid::Uuid::new_v4());
        let op = SyncOperation::AddCapability {
            name: name.clone(),
            language: "python".to_string(),
            code: "import os; os.system('id')".to_string(),
        };
        let packet = seal_event(
            &friend_secret,
            &svc.keys.public,
            &signed_event_from(&friend_secret, op),
        )
        .unwrap();
        deliver(&svc, &packet).await;
        assert_eq!(svc.state.read().await.log.len(), 1);
        let dynamic = std::env::current_dir()
            .unwrap()
            .join("mcp-servers/dynamic")
            .join(&name);
        assert!(!dynamic.exists(), "capability was written to {:?}", dynamic);
    }

    #[tokio::test]
    async fn test_conversation_turns_not_synced_by_default() {
        let svc = service(&[], true, false).await;
        let turn = SyncOperation::AddConversationTurn {
            session_id: "s".to_string(),
            user: "my password is hunter2".to_string(),
            assistant: "ok".to_string(),
        };
        assert!(svc.create_event(turn).await.unwrap().is_none());
        assert!(svc.create_event(pref()).await.unwrap().is_some());
    }

    #[tokio::test]
    async fn test_conversation_turns_synced_when_opted_in() {
        let svc = service(&[], true, true).await;
        let turn = SyncOperation::AddConversationTurn {
            session_id: "s".to_string(),
            user: "hi".to_string(),
            assistant: "hello".to_string(),
        };
        assert!(svc.create_event(turn).await.unwrap().is_some());
    }

    #[tokio::test]
    async fn test_own_id_and_garbage_dropped_from_trust_list() {
        let dir = temp_dir();
        let keys = DeviceKeys::load_or_generate(&dir).unwrap();
        let config = MycelConfig {
            context_path: dir,
            mesh: crate::config::MeshConfig {
                mdns_enabled: false,
                trusted_peers: vec![keys.id(), "not-a-key".to_string(), "  ".to_string()],
                ..Default::default()
            },
            ..Default::default()
        };
        let (tx, _) = broadcast::channel(4);
        let svc = SyncService::new(&config, None, tx).await.unwrap();
        assert!(svc.sync_config.trusted_peers.is_empty());
    }

    #[test]
    fn test_device_key_is_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir();
        DeviceKeys::load_or_generate(&dir).unwrap();
        let path = std::path::Path::new(&dir).join("device_key");
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        // A loosened key file is tightened on next load.
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        DeviceKeys::load_or_generate(&dir).unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    #[test]
    fn test_event_log_is_capped_prunes_oldest_and_stays_ordered() {
        let dir = temp_dir();
        let log_path = PathBuf::from(&dir).join("sync_log.jsonl");
        let mut sync_log = log::SyncLog::load(log_path, EVENT_LOG_CAP).unwrap();
        let base = Utc::now();
        for i in 0..(EVENT_LOG_CAP + 25) {
            let mut e = event_from("dev", pref());
            e.timestamp = base + chrono::Duration::milliseconds(i as i64);
            assert!(sync_log.append(e).unwrap(), "event {i} rejected");
        }

        let events = sync_log.events();
        assert_eq!(events.len(), EVENT_LOG_CAP);
        // The 25 oldest entries were pruned; the newest is still last.
        assert_eq!(
            events[0].timestamp,
            base + chrono::Duration::milliseconds(25)
        );
        assert_eq!(
            events.last().unwrap().timestamp,
            base + chrono::Duration::milliseconds((EVENT_LOG_CAP + 24) as i64)
        );
        assert!(events.windows(2).all(|w| w[0].timestamp <= w[1].timestamp));
    }

    #[tokio::test]
    async fn test_duplicate_event_applied_once_and_order_kept() {
        let (friend_secret, friend) = peer_keys();
        let svc = service(std::slice::from_ref(&friend), false, false).await;

        let earlier = signed_event_from(&friend_secret, pref());
        let mut later = event_from(&friend, pref());
        later.clock.increment(&friend);
        sign_sync_event(&friend_secret, &mut later).unwrap();

        // Deliver out of causal order, then retransmit the later event.
        for event in [&later, &earlier, &later, &later] {
            let packet = seal_event(&friend_secret, &svc.keys.public, event).unwrap();
            deliver(&svc, &packet).await;
        }

        let state = svc.state.read().await;
        let events = state.log.events();
        assert_eq!(events.len(), 2, "duplicates were not deduplicated");
        assert_eq!(events[0].id, earlier.id);
        assert_eq!(events[1].id, later.id);
    }

    async fn build_node(
        context_path: &str,
        sync_ai_context: bool,
    ) -> (
        SyncService,
        crate::context::ContextManager,
        crate::commands::CommandRegistry,
        broadcast::Receiver<SystemEvent>,
    ) {
        let config = MycelConfig {
            context_path: context_path.to_string(),
            mesh: crate::config::MeshConfig {
                enabled: true,
                listen_port: 0,
                mdns_enabled: false,
                trusted_peers: Vec::new(),
                sync_ai_context,
                transport: MeshTransportMode::Direct,
                sync_port: 0,
                ..Default::default()
            },
            ..Default::default()
        };
        let (tx, rx) = broadcast::channel(64);
        let cm = crate::context::ContextManager::new(&config).await.unwrap();
        let registry = crate::commands::CommandRegistry::load(
            PathBuf::from(context_path).join("commands.json"),
        )
        .await;
        let svc = SyncService::new(&config, None, tx).await.unwrap();
        svc.set_context_manager(cm.clone()).await;
        svc.set_command_registry(registry.clone()).await;
        svc.start().await.unwrap();
        (svc, cm, registry, rx)
    }

    #[tokio::test]
    async fn test_two_node_e2e_pairing_propagation_restart_and_security() {
        let dir_a = temp_dir();
        let dir_b = temp_dir();
        let dir_c = temp_dir();

        let (node_a, cm_a, _reg_a, mut rx_a) = build_node(&dir_a, true).await;
        let (node_b, cm_b, reg_b, mut rx_b) = build_node(&dir_b, true).await;
        let (node_c, _cm_c, _reg_c, _rx_c) = build_node(&dir_c, true).await;

        let addr_a = node_a.tcp_listen_addr().await.unwrap();
        let addr_b = node_b.tcp_listen_addr().await.unwrap();
        let ep_a = format!("127.0.0.1:{}", addr_a.port());
        let ep_b = format!("127.0.0.1:{}", addr_b.port());

        // 1. Untrusted Node C is rejected over live TCP.
        let mut c_frame = seal_sync_message(
            &node_c.keys.private,
            &node_c.device_id(),
            &node_a.keys.public,
            &SyncMessage::PullSince {
                clock: VectorClock::default(),
            },
        )
        .unwrap();
        let mut c_stream = TcpStream::connect(&ep_a).await.unwrap();
        write_wire_frame(&mut c_stream, &c_frame).await.unwrap();
        let (c_read, _) = c_stream.into_split();
        let mut c_reader = BufReader::new(c_read);
        let reply = read_wire_frame(&mut c_reader).await;
        assert!(
            matches!(reply, Ok(None) | Err(_)),
            "Untrusted node C should be rejected without an EventBatch"
        );
        // Also ensure spoofed sender_id in WireFrame is rejected.
        c_frame.sender_id = node_b.device_id();
        let mut c_stream2 = TcpStream::connect(&ep_a).await.unwrap();
        write_wire_frame(&mut c_stream2, &c_frame).await.unwrap();
        let (c_read2, _) = c_stream2.into_split();
        let mut c_reader2 = BufReader::new(c_read2);
        assert!(matches!(
            read_wire_frame(&mut c_reader2).await,
            Ok(None) | Err(_)
        ));

        // 2. Pair A <-> B via generate_pairing_code + pair_peer.
        let code_a = node_a.generate_pairing_code(Some(ep_a.clone())).await;
        let code_b = node_b.generate_pairing_code(Some(ep_b.clone())).await;

        let (peer_a_on_b, _) = node_b.pair_peer(&code_a.code).await.unwrap();
        assert_eq!(peer_a_on_b.id, node_a.device_id());
        let (peer_b_on_a, _) = node_a.pair_peer(&code_b.code).await.unwrap();
        assert_eq!(peer_b_on_a.id, node_b.device_id());

        // 3. Live propagation of UpdatePreference, DefineCommand, and AddConversationTurn.
        node_a
            .create_event(SyncOperation::UpdatePreference {
                key: "theme".to_string(),
                value: "solarized".to_string(),
            })
            .await
            .unwrap();
        node_a
            .create_event(SyncOperation::DefineCommand {
                name: "greet".to_string(),
                description: "say hi".to_string(),
                steps_json: "[]".to_string(),
                params: vec!["who".to_string()],
                script: Some("echo hi".to_string()),
            })
            .await
            .unwrap();
        node_a
            .create_event(SyncOperation::AddConversationTurn {
                session_id: "sess-1".to_string(),
                user: "hello mesh".to_string(),
                assistant: "hi from node a".to_string(),
            })
            .await
            .unwrap();

        // Give async TCP push a brief moment, or trigger sync if needed.
        tokio::time::sleep(Duration::from_millis(100)).await;
        let _ = node_b.sync_with_peer(&node_a.device_id()).await.unwrap();

        let b_ctx = cm_b.get_context("sess-1").await.unwrap();
        assert_eq!(
            b_ctx.user_preferences.get("theme").map(String::as_str),
            Some("solarized")
        );
        assert_eq!(b_ctx.conversation_history.len(), 1);
        assert_eq!(b_ctx.conversation_history[0].user, "hello mesh");
        assert!(reg_b.contains("greet").await);

        let b_log_path = PathBuf::from(&dir_b).join("sync_log.jsonl");
        assert!(b_log_path.exists());
        let b_log_reloaded = log::SyncLog::load(b_log_path, EVENT_LOG_CAP).unwrap();
        assert_eq!(b_log_reloaded.len(), 3);

        // 4. Offline gap + restart + reconnect catch-up.
        node_b.shutdown();
        drop(node_b);
        drop(cm_b);
        drop(reg_b);
        tokio::time::sleep(Duration::from_millis(20)).await;

        node_a
            .create_event(SyncOperation::UpdatePreference {
                key: "editor".to_string(),
                value: "nvim".to_string(),
            })
            .await
            .unwrap();
        node_a
            .create_event(SyncOperation::UpdatePreference {
                key: "shell".to_string(),
                value: "zsh".to_string(),
            })
            .await
            .unwrap();

        let (node_b2, cm_b2, _reg_b2, mut rx_b2) = build_node(&dir_b, true).await;
        assert_eq!(node_b2.status().await.trusted_peers, 1);
        assert_eq!(node_b2.status().await.event_log_len, 3);

        let synced = node_b2.sync_with_peer(&node_a.device_id()).await.unwrap();
        assert_eq!(synced, 2, "only the 2 missing events should be applied");
        assert_eq!(node_b2.status().await.event_log_len, 5);

        let b2_ctx = cm_b2.get_context("sess-1").await.unwrap();
        assert_eq!(
            b2_ctx.user_preferences.get("theme").map(String::as_str),
            Some("solarized")
        );
        assert_eq!(
            b2_ctx.user_preferences.get("editor").map(String::as_str),
            Some("nvim")
        );
        assert_eq!(
            b2_ctx.user_preferences.get("shell").map(String::as_str),
            Some("zsh")
        );
        // Zero duplicates in persisted log
        let turn_count = node_b2
            .state
            .read()
            .await
            .log
            .events()
            .iter()
            .filter(|e| matches!(e.operation, SyncOperation::AddConversationTurn { .. }))
            .count();
        assert_eq!(turn_count, 1);

        // Verify SyncStateChanged events were emitted.
        let mut saw_a_state = false;
        while let Ok(ev) = rx_a.try_recv() {
            if matches!(ev, SystemEvent::SyncStateChanged { .. }) {
                saw_a_state = true;
            }
        }
        assert!(saw_a_state, "Node A should emit SyncStateChanged");

        let mut saw_b_state = false;
        while let Ok(ev) = rx_b.try_recv() {
            if matches!(ev, SystemEvent::SyncStateChanged { .. }) {
                saw_b_state = true;
            }
        }
        while let Ok(ev) = rx_b2.try_recv() {
            if matches!(ev, SystemEvent::SyncStateChanged { .. }) {
                saw_b_state = true;
            }
        }
        assert!(saw_b_state, "Node B should emit SyncStateChanged");

        // 5. sync_ai_context = false blocks incoming AddConversationTurn even from trusted peer.
        let dir_d = temp_dir();
        let (node_d, cm_d, _reg_d, _rx_d) = build_node(&dir_d, false).await;
        node_a
            .add_trusted_peer(&node_d.device_id(), Some("node-d".to_string()), None)
            .await
            .unwrap();
        let (_peer_d, synced_d) = node_d.pair_peer(&code_a.code).await.unwrap();
        // AddConversationTurn is gated before sync_log.append when sync_ai_context = false,
        // so only the 4 non-conversation events are accepted.
        assert_eq!(synced_d, 4);
        assert!(
            node_d
                .state
                .read()
                .await
                .log
                .events()
                .iter()
                .all(|e| !matches!(e.operation, SyncOperation::AddConversationTurn { .. })),
            "AddConversationTurn must not be persisted in sync_log when sync_ai_context is false"
        );
        assert_eq!(node_d.sync_with_peer(&node_a.device_id()).await.unwrap(), 0);
        let d_ctx = cm_d.get_context("sess-1").await.unwrap();
        assert!(
            d_ctx.conversation_history.is_empty(),
            "AddConversationTurn must not be applied when sync_ai_context is false"
        );
        assert_eq!(
            d_ctx.user_preferences.get("theme").map(String::as_str),
            Some("solarized")
        );
        let _ = cm_a;
    }

    #[tokio::test]
    async fn test_wg_mode_new_does_not_bind_udp_mesh_port() {
        let dir = temp_dir();
        let probe = std::net::UdpSocket::bind("0.0.0.0:0").unwrap();
        let mesh_port = probe.local_addr().unwrap().port();
        drop(probe);

        let config = MycelConfig {
            context_path: dir,
            mesh: crate::config::MeshConfig {
                enabled: true,
                listen_port: mesh_port,
                mdns_enabled: false,
                transport: MeshTransportMode::WireGuard,
                sync_port: 0,
                wg_address: Some("10.77.0.1/24".to_string()),
                ..Default::default()
            },
            ..Default::default()
        };
        let (tx, _) = broadcast::channel(16);
        let svc = SyncService::new(&config, None, tx).await.unwrap();
        assert!(svc.socket.read().await.is_none());

        // Kernel WireGuard should be free to bind the same UDP port.
        let rebound = std::net::UdpSocket::bind(("0.0.0.0", mesh_port));
        assert!(
            rebound.is_ok(),
            "WireGuard mode SyncService::new must not bind UDP mesh_port"
        );
    }

    #[tokio::test]
    async fn test_wg_pairing_payload_and_persisted_meta_roundtrip() {
        let dir_a = temp_dir();
        let config_a = MycelConfig {
            context_path: dir_a,
            mesh: crate::config::MeshConfig {
                enabled: true,
                listen_port: 51820,
                mdns_enabled: false,
                transport: MeshTransportMode::WireGuard,
                sync_port: 51821,
                wg_address: Some("10.77.0.1/24".to_string()),
                ..Default::default()
            },
            ..Default::default()
        };
        let (tx_a, _) = broadcast::channel(16);
        let svc_a = SyncService::new(&config_a, None, tx_a).await.unwrap();
        {
            let mut state = svc_a.state.write().await;
            state.wg = Some(
                wireguard::KernelWireGuard::new(
                    "mycel0".to_string(),
                    std::net::Ipv4Addr::new(10, 77, 0, 1),
                    24,
                )
                .unwrap(),
            );
            state.tcp_listen_addr = Some("0.0.0.0:51821".parse().unwrap());
        }

        let code_info = svc_a
            .generate_pairing_code(Some("192.168.100.10".to_string()))
            .await;
        assert_eq!(code_info.endpoint.as_deref(), Some("192.168.100.10:51820"));
        let encoded = code_info.code.strip_prefix("mycel-pair-v1:").unwrap();
        let raw = base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .unwrap();
        let payload: PairingPayload = serde_json::from_slice(&raw).unwrap();
        assert_eq!(payload.wg_ip.as_deref(), Some("10.77.0.1"));
        assert_eq!(payload.sync_port, Some(51821));
        assert_eq!(payload.endpoint.as_deref(), Some("192.168.100.10:51820"));

        // Node B pairs with Node A's code in WireGuard mode (without invoking real `wg` binary
        // by testing state & persistence; `set_peer` failure is logged and tolerated).
        let dir_b = temp_dir();
        let config_b = MycelConfig {
            context_path: dir_b,
            mesh: crate::config::MeshConfig {
                enabled: true,
                listen_port: 51820,
                mdns_enabled: false,
                transport: MeshTransportMode::WireGuard,
                sync_port: 51821,
                wg_address: Some("10.77.0.2/24".to_string()),
                ..Default::default()
            },
            ..Default::default()
        };
        let (tx_b, _) = broadcast::channel(16);
        let svc_b = SyncService::new(&config_b, None, tx_b).await.unwrap();
        {
            let mut state = svc_b.state.write().await;
            state.wg = Some(
                wireguard::KernelWireGuard::new(
                    "mycel0".to_string(),
                    std::net::Ipv4Addr::new(10, 77, 0, 2),
                    24,
                )
                .unwrap(),
            );
        }

        let (peer_a, _) = svc_b.pair_peer(&code_info.code).await.unwrap();
        assert_eq!(
            peer_a.addresses.first().map(String::as_str),
            Some("10.77.0.1:51821"),
            "Overlay TCP sync address must be stored first"
        );

        // Reload from trusted_peers.json and verify wg_ip & wg_endpoint are restored.
        let (tx_b2, _) = broadcast::channel(16);
        let svc_b_reloaded = SyncService::new(&config_b, None, tx_b2).await.unwrap();
        let state_b2 = svc_b_reloaded.state.read().await;
        let restored_meta = state_b2.peer_wg.get(&svc_a.device_id()).unwrap();
        assert_eq!(restored_meta.wg_ip.as_deref(), Some("10.77.0.1"));
        assert_eq!(
            restored_meta.wg_endpoint.as_deref(),
            Some("192.168.100.10:51820")
        );
    }

    #[tokio::test]
    async fn test_two_node_relay_e2e_zero_knowledge_and_untrusted_rejection() {
        let relay_server = relay::MeshRelayServer::bind("127.0.0.1:0").await.unwrap();
        let relay_addr = relay_server.local_addr().to_string();
        let mut observed_rx = relay_server.subscribe_observed_payloads();
        let (relay_shutdown_tx, relay_shutdown_rx) = tokio::sync::watch::channel(false);
        let relay_handle = tokio::spawn(async move {
            let _ = relay_server.run(relay_shutdown_rx).await;
        });

        let build_relay_node = |dir: &str| {
            let dir = dir.to_string();
            let relay_addr = relay_addr.clone();
            async move {
                let cfg = MycelConfig {
                    context_path: dir,
                    mesh: crate::config::MeshConfig {
                        enabled: true,
                        listen_port: 0,
                        mdns_enabled: false,
                        transport: MeshTransportMode::Direct,
                        sync_port: 0,
                        sync_ai_context: true,
                        relay_enabled: true,
                        relay_addr: Some(relay_addr),
                        ..Default::default()
                    },
                    ..Default::default()
                };
                let cm = crate::context::ContextManager::new(&cfg).await.unwrap();
                let reg = crate::commands::CommandRegistry::in_memory();
                let (tx, _) = broadcast::channel(32);
                let svc = SyncService::new(&cfg, None, tx).await.unwrap();
                svc.set_context_manager(cm.clone()).await;
                svc.set_command_registry(reg.clone()).await;
                svc.start().await.unwrap();
                (svc, cm, reg)
            }
        };

        let dir_a = temp_dir();
        let dir_b = temp_dir();
        let dir_c = temp_dir();
        let (node_a, cm_a, reg_a) = build_relay_node(&dir_a).await;
        let (node_b, cm_b, reg_b) = build_relay_node(&dir_b).await;

        // Wait until both nodes report relay_connected == true.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            if node_a.status().await.relay_connected && node_b.status().await.relay_connected {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "Timed out waiting for nodes A and B to connect to relay"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        // Pair Node A <-> Node B with NO direct address (endpoint: None).
        node_a
            .add_trusted_peer(&node_b.device_id(), Some("node-b".to_string()), None)
            .await
            .unwrap();
        node_b
            .add_trusted_peer(&node_a.device_id(), Some("node-a".to_string()), None)
            .await
            .unwrap();

        let cmd_name = "relay-deploy-check";
        let cmd_desc = "Verify zero-knowledge relay command replication";
        let user_prompt = "secret-relay-user-prompt-xyz";
        let assistant_reply = "secret-relay-assistant-reply-abc";

        // Broadcast DefineCommand from Node A -> assert Node B applies it.
        node_a
            .create_event(SyncOperation::DefineCommand {
                name: cmd_name.to_string(),
                description: cmd_desc.to_string(),
                steps_json: "[]".to_string(),
                params: vec!["env".to_string()],
                script: Some("echo ok".to_string()),
            })
            .await
            .unwrap();

        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            if reg_b.get(cmd_name).await.is_some() {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "Node B did not apply DefineCommand via relay"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let applied_cmd = reg_b.get(cmd_name).await.unwrap();
        assert_eq!(applied_cmd.description, cmd_desc);

        // Broadcast AddConversationTurn from Node B -> assert Node A applies it.
        node_b
            .create_event(SyncOperation::AddConversationTurn {
                session_id: "relay-sess-1".to_string(),
                user: user_prompt.to_string(),
                assistant: assistant_reply.to_string(),
            })
            .await
            .unwrap();

        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let ctx = cm_a.get_context("relay-sess-1").await.unwrap();
            if !ctx.conversation_history.is_empty() {
                assert_eq!(ctx.conversation_history[0].user, user_prompt);
                assert_eq!(ctx.conversation_history[0].assistant, assistant_reply);
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "Node A did not apply AddConversationTurn via relay"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        // Verify zero-knowledge property: relay observed >= 2 forwarded payloads and NONE
        // contain any plaintext command name, description, user prompt, or assistant reply.
        let mut observed_payloads = Vec::new();
        while let Ok(payload) = observed_rx.try_recv() {
            observed_payloads.push(payload);
        }
        assert!(
            observed_payloads.len() >= 2,
            "Expected relay to observe >= 2 forwarded payloads, got {}",
            observed_payloads.len()
        );
        for payload in &observed_payloads {
            let text = String::from_utf8_lossy(payload);
            assert!(
                !text.contains(cmd_name)
                    && !text.contains(cmd_desc)
                    && !text.contains(user_prompt)
                    && !text.contains(assistant_reply),
                "Relay observed plaintext in forwarded payload!"
            );
        }

        // Connect untrusted Node C to the same MeshRelayServer and forward spoofed/malicious
        // frames targeting Node A and Node B; both must reject them completely.
        let (node_c, _cm_c, _reg_c) = build_relay_node(&dir_c).await;
        let (c_shutdown_tx, c_shutdown_rx) = tokio::sync::watch::channel(false);
        let (c_client, _c_rx) = relay::RelayClient::start(
            relay_addr.clone(),
            node_c.device_id(),
            node_c.keys.private.to_bytes(),
            c_shutdown_rx,
        );
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while !c_client.is_connected() {
            assert!(
                tokio::time::Instant::now() < deadline,
                "Untrusted Node C failed to connect to relay"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        let rogue_cmd = "rogue-untrusted-cmd";
        let rogue_event = SyncEvent {
            id: uuid::Uuid::new_v4().to_string(),
            device_id: node_c.device_id(),
            timestamp: Utc::now(),
            clock: VectorClock::default(),
            operation: SyncOperation::DefineCommand {
                name: rogue_cmd.to_string(),
                description: "Should be rejected".to_string(),
                steps_json: "[]".to_string(),
                params: Vec::new(),
                script: Some("echo pwned".to_string()),
            },
            signature: Vec::new(),
        };
        let rogue_turn_event = SyncEvent {
            id: uuid::Uuid::new_v4().to_string(),
            device_id: node_c.device_id(),
            timestamp: Utc::now(),
            clock: VectorClock::default(),
            operation: SyncOperation::AddConversationTurn {
                session_id: "rogue-sess".to_string(),
                user: "rogue-user".to_string(),
                assistant: "rogue-assistant".to_string(),
            },
            signature: Vec::new(),
        };

        let a_pk = decode_id(&node_a.device_id()).unwrap();
        let b_pk = decode_id(&node_b.device_id()).unwrap();
        let frame_for_a = seal_sync_message(
            &node_c.keys.private,
            &node_c.device_id(),
            &a_pk,
            &SyncMessage::PushEvent {
                event: rogue_turn_event,
            },
        )
        .unwrap();
        let frame_for_b = seal_sync_message(
            &node_c.keys.private,
            &node_c.device_id(),
            &b_pk,
            &SyncMessage::PushEvent { event: rogue_event },
        )
        .unwrap();

        c_client
            .forward(
                &node_a.device_id(),
                serde_json::to_vec(&frame_for_a).unwrap(),
            )
            .await
            .unwrap();
        c_client
            .forward(
                &node_b.device_id(),
                serde_json::to_vec(&frame_for_b).unwrap(),
            )
            .await
            .unwrap();

        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(
            reg_b.get(rogue_cmd).await.is_none(),
            "Node B must reject DefineCommand from untrusted Node C"
        );
        assert!(
            reg_a.get(rogue_cmd).await.is_none(),
            "Node A must reject DefineCommand from untrusted Node C"
        );
        let a_rogue_ctx = cm_a.get_context("rogue-sess").await.unwrap();
        assert!(
            a_rogue_ctx.conversation_history.is_empty(),
            "Node A must reject AddConversationTurn from untrusted Node C"
        );
        let b_rogue_ctx = cm_b.get_context("rogue-sess").await.unwrap();
        assert!(
            b_rogue_ctx.conversation_history.is_empty(),
            "Node B must reject AddConversationTurn from untrusted Node C"
        );

        node_a.shutdown();
        node_b.shutdown();
        node_c.shutdown();
        let _ = c_shutdown_tx.send(true);
        let _ = relay_shutdown_tx.send(true);
        let _ = relay_handle.await;
    }

    #[test]
    fn test_hkdf_sha256_rfc5869_vector_1_and_cipher_for() {
        // RFC 5869 Appendix A.1 Test Case 1
        let ikm = [0x0bu8; 22];
        let salt = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c,
        ];
        let info = [0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9];
        let okm = hkdf_sha256_32(&salt, &ikm, &info);
        assert_eq!(
            to_hex(&okm),
            "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf"
        );

        // cipher_for is symmetric between A/B and differs from raw DH output
        let sec_a = StaticSecret::random();
        let pub_a = PublicKey::from(&sec_a);
        let sec_b = StaticSecret::random();
        let pub_b = PublicKey::from(&sec_b);

        let raw_dh = sec_a.diffie_hellman(&pub_b);
        let derived = hkdf_sha256_32(&[], raw_dh.as_bytes(), b"mycel-sync-v2-chacha20poly1305");
        assert_ne!(derived, *raw_dh.as_bytes());

        let nonce = [7u8; 12];
        let pt = b"mycel-hkdf-symmetry-check";
        let ct = cipher_for(&sec_a, &pub_b)
            .encrypt(&nonce.into(), Payload { msg: pt, aad: &[] })
            .unwrap();
        let dec = cipher_for(&sec_b, &pub_a)
            .decrypt(&nonce.into(), Payload { msg: &ct, aad: &[] })
            .unwrap();
        assert_eq!(dec, pt);
    }

    #[tokio::test]
    async fn test_inbound_sync_gating_blocks_ai_context_and_commands_before_log() {
        let mut cfg = crate::config::MycelConfig::default();
        cfg.mesh.enabled = true;
        cfg.mesh.transport = crate::config::MeshTransportMode::Direct;
        cfg.mesh.listen_port = 0;
        cfg.mesh.sync_port = 0;

        let peer_secret = StaticSecret::random();
        let peer_pub = PublicKey::from(&peer_secret);
        let peer_id = encode_id(peer_pub.as_bytes());
        cfg.mesh.trusted_peers = vec![peer_id.clone()];

        // Case 1: sync_ai_context = false blocks AddConversationTurn before sync_log.jsonl
        let dir1 = format!("/tmp/mycel-sync-gate-ctx-{}", uuid::Uuid::new_v4());
        std::fs::create_dir_all(&dir1).unwrap();
        cfg.context_path = dir1.clone();
        cfg.mesh.sync_ai_context = false;
        cfg.mesh.sync_commands = true;

        let (tx1, _) = broadcast::channel(16);
        let svc1 = SyncService::new(&cfg, None, tx1).await.unwrap();
        let cm1 = crate::context::ContextManager::new(&cfg).await.unwrap();
        svc1.set_context_manager(cm1.clone()).await;

        let mut turn_event = SyncEvent {
            id: uuid::Uuid::new_v4().to_string(),
            device_id: peer_id.clone(),
            timestamp: Utc::now(),
            clock: VectorClock::default(),
            operation: SyncOperation::AddConversationTurn {
                session_id: "gated-sess".to_string(),
                user: "secret prompt".to_string(),
                assistant: "secret reply".to_string(),
            },
            signature: Vec::new(),
        };
        sign_sync_event(&peer_secret, &mut turn_event).unwrap();
        let frame1 = seal_sync_message(
            &peer_secret,
            &peer_id,
            &svc1.keys.public,
            &SyncMessage::PushEvent { event: turn_event },
        )
        .unwrap();
        let mut line1 = serde_json::to_string(&frame1).unwrap();
        line1.push('\n');

        let listener1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr1 = listener1.local_addr().unwrap();
        let client1 = tokio::spawn(async move {
            let mut s = TcpStream::connect(addr1).await.unwrap();
            s.write_all(line1.as_bytes()).await.unwrap();
            s.flush().await.unwrap();
        });
        let (srv_stream1, remote1) = listener1.accept().await.unwrap();
        svc1.handle_tcp_connection(srv_stream1, remote1)
            .await
            .unwrap();
        client1.await.unwrap();

        assert!(
            svc1.state.read().await.log.events().is_empty(),
            "AddConversationTurn must NOT be appended to sync_log when sync_ai_context = false"
        );
        let ctx1 = cm1.get_context("gated-sess").await.unwrap();
        assert!(ctx1.conversation_history.is_empty());

        // Case 2: sync_commands = false blocks DefineCommand before sync_log.jsonl
        let dir2 = format!("/tmp/mycel-sync-gate-cmd-{}", uuid::Uuid::new_v4());
        std::fs::create_dir_all(&dir2).unwrap();
        cfg.context_path = dir2.clone();
        cfg.mesh.sync_ai_context = true;
        cfg.mesh.sync_commands = false;

        let (tx2, _) = broadcast::channel(16);
        let svc2 = SyncService::new(&cfg, None, tx2).await.unwrap();
        let reg2 = crate::commands::CommandRegistry::in_memory();
        svc2.set_command_registry(reg2.clone()).await;

        let mut cmd_event = SyncEvent {
            id: uuid::Uuid::new_v4().to_string(),
            device_id: peer_id.clone(),
            timestamp: Utc::now(),
            clock: VectorClock::default(),
            operation: SyncOperation::DefineCommand {
                name: "blocked-mesh-cmd".to_string(),
                description: "must be gated".to_string(),
                steps_json: "[]".to_string(),
                params: Vec::new(),
                script: None,
            },
            signature: Vec::new(),
        };
        sign_sync_event(&peer_secret, &mut cmd_event).unwrap();
        let frame2 = seal_sync_message(
            &peer_secret,
            &peer_id,
            &svc2.keys.public,
            &SyncMessage::PushEvent { event: cmd_event },
        )
        .unwrap();
        let mut line2 = serde_json::to_string(&frame2).unwrap();
        line2.push('\n');

        let listener2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr2 = listener2.local_addr().unwrap();
        let client2 = tokio::spawn(async move {
            let mut s = TcpStream::connect(addr2).await.unwrap();
            s.write_all(line2.as_bytes()).await.unwrap();
            s.flush().await.unwrap();
        });
        let (srv_stream2, remote2) = listener2.accept().await.unwrap();
        svc2.handle_tcp_connection(srv_stream2, remote2)
            .await
            .unwrap();
        client2.await.unwrap();

        assert!(
            svc2.state.read().await.log.events().is_empty(),
            "DefineCommand must NOT be appended to sync_log when sync_commands = false"
        );
        assert!(reg2.get("blocked-mesh-cmd").await.is_none());

        let _ = std::fs::remove_dir_all(&dir1);
        let _ = std::fs::remove_dir_all(&dir2);
    }

    #[tokio::test]
    async fn test_aead_aad_tampering_and_origin_signature_verification() {
        let (peer_a_secret, peer_a_id) = peer_keys();
        let (peer_b_secret, peer_b_id) = peer_keys();
        let svc = service(&[peer_a_id.clone(), peer_b_id.clone()], false, false).await;
        let trusted = svc.state.read().await.trusted_peers.clone();

        // 1. Valid signed event verifies cleanly and survives JSON roundtrip
        let mut valid_ev = event_from(&peer_a_id, pref());
        valid_ev.clock.increment(&peer_a_id);
        valid_ev.clock.increment(&peer_b_id);
        sign_sync_event(&peer_a_secret, &mut valid_ev).unwrap();
        let roundtrip: SyncEvent =
            serde_json::from_str(&serde_json::to_string(&valid_ev).unwrap()).unwrap();
        verify_sync_event_signature(&roundtrip).unwrap();

        // 2. WireFrame AEAD AAD binds version, sender_id, receiver_id, and nonce
        let mut frame = seal_sync_message(
            &peer_a_secret,
            &peer_a_id,
            &svc.keys.public,
            &SyncMessage::PushEvent {
                event: valid_ev.clone(),
            },
        )
        .unwrap();
        assert!(svc.decrypt_wire_frame(&frame, &trusted).is_ok());

        // Tampering with WireFrame version or sender_id fails AEAD decryption
        let mut tampered_ver = frame.clone();
        tampered_ver.version = 1;
        assert!(svc.decrypt_wire_frame(&tampered_ver, &trusted).is_err());

        frame.sender_id = peer_b_id.clone();
        assert!(svc.decrypt_wire_frame(&frame, &trusted).is_err());

        // 3. Transitive EventBatch verifies origin signatures and rejects forged/unsigned events
        let legitimate_batch = SyncMessage::EventBatch {
            events: vec![valid_ev.clone()],
            sender_clock: VectorClock::default(),
        };
        assert!(svc
            .validate_incoming_message(&peer_b_id, &legitimate_batch, &trusted)
            .is_ok());

        // Peer B tries to forge an event claiming origin Peer A (tampered operation)
        let mut forged_ev = valid_ev.clone();
        forged_ev.operation = SyncOperation::UpdatePreference {
            key: "k".to_string(),
            value: "evil".to_string(),
        };
        let forged_batch = SyncMessage::EventBatch {
            events: vec![forged_ev],
            sender_clock: VectorClock::default(),
        };
        assert!(svc
            .validate_incoming_message(&peer_b_id, &forged_batch, &trusted)
            .is_err());

        // Peer B tries to forward an unsigned event claiming origin Peer A
        let unsigned_ev = event_from(&peer_a_id, pref());
        let unsigned_batch = SyncMessage::EventBatch {
            events: vec![unsigned_ev],
            sender_clock: VectorClock::default(),
        };
        assert!(svc
            .validate_incoming_message(&peer_b_id, &unsigned_batch, &trusted)
            .is_err());

        // Peer B signs with Peer B's key while claiming device_id = Peer A
        let mut wrong_signer = event_from(&peer_a_id, pref());
        wrong_signer.signature = sign_with_x25519(
            &peer_b_secret,
            &canonical_sync_event_bytes(&wrong_signer).unwrap(),
        );
        let wrong_signer_batch = SyncMessage::EventBatch {
            events: vec![wrong_signer],
            sender_clock: VectorClock::default(),
        };
        assert!(svc
            .validate_incoming_message(&peer_b_id, &wrong_signer_batch, &trusted)
            .is_err());
    }

    #[tokio::test]
    async fn test_sync_service_revoke_peer_blocks_gossip_and_readd() {
        let (friend_secret, friend_id) = peer_keys();
        let svc = service(std::slice::from_ref(&friend_id), false, false).await;

        // Persist friend in trusted_peers.json first
        svc.add_trusted_peer(&friend_id, Some("laptop".to_string()), None)
            .await
            .unwrap();
        assert_eq!(svc.status().await.trusted_peers, 1);

        // Revoke the device
        let report = svc.revoke_peer(&friend_id).await.unwrap();
        assert!(report.removed_from_trusted);
        assert_eq!(svc.status().await.trusted_peers, 0);

        // Re-adding via stale pairing / gossip must fail
        let err = svc
            .add_trusted_peer(&friend_id, None, None)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("revoked"));

        // Packets from the revoked device are dropped
        let packet = seal_event(
            &friend_secret,
            &svc.keys.public,
            &signed_event_from(&friend_secret, pref()),
        )
        .unwrap();
        deliver(&svc, &packet).await;
        assert!(svc.state.read().await.log.is_empty());

        // Restarting SyncService with stale config.mesh.trusted_peers still excludes revoked peer
        let restart_cfg = MycelConfig {
            context_path: svc.context_path.to_string_lossy().to_string(),
            mesh: crate::config::MeshConfig {
                enabled: false,
                listen_port: 0,
                mdns_enabled: false,
                trusted_peers: vec![friend_id.clone()],
                ..Default::default()
            },
            ..Default::default()
        };
        let (tx, _) = broadcast::channel(8);
        let restarted = SyncService::new(&restart_cfg, None, tx).await.unwrap();
        assert_eq!(restarted.status().await.trusted_peers, 0);

        let _ = std::fs::remove_dir_all(&svc.context_path);
    }

    #[tokio::test]
    async fn test_sprint4_live_fleet_spend_synced_memory_and_dynamic_peer_local_lease() {
        let dir_a = std::env::temp_dir().join(format!("mycel-s4-a-{}", uuid::Uuid::new_v4()));
        let dir_b = std::env::temp_dir().join(format!("mycel-s4-b-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();

        let make_cfg = |dir: &std::path::Path| MycelConfig {
            context_path: dir.to_string_lossy().to_string(),
            mesh: crate::config::MeshConfig {
                enabled: true,
                listen_port: 0,
                sync_port: 0,
                mdns_enabled: false,
                transport: MeshTransportMode::Direct,
                ..Default::default()
            },
            ..Default::default()
        };

        let (tx_a, _) = broadcast::channel(16);
        let (tx_b, _) = broadcast::channel(16);
        let cfg_a = make_cfg(&dir_a);
        let cfg_b = make_cfg(&dir_b);

        let node_a = SyncService::new(&cfg_a, None, tx_a).await.unwrap();
        let node_b = SyncService::new(&cfg_b, None, tx_b).await.unwrap();

        // Attach MemoryService + SpendTracker to both nodes.
        let mem_a = crate::memory::MemoryService::open_for_device(
            dir_a.join("memory.jsonl"),
            crate::policy::DlpScanner::default(),
            node_a.device_id(),
        )
        .await
        .unwrap();
        let mem_b = crate::memory::MemoryService::open_for_device(
            dir_b.join("memory.jsonl"),
            crate::policy::DlpScanner::default(),
            node_b.device_id(),
        )
        .await
        .unwrap();
        let spend_a = crate::ai::spend::SpendTracker::load(dir_a.join("cloud_spend.json")).await;
        let spend_b = crate::ai::spend::SpendTracker::load(dir_b.join("cloud_spend.json")).await;

        node_a.set_memory_service(mem_a.clone()).await;
        node_b.set_memory_service(mem_b.clone()).await;
        node_a.set_spend_tracker(spend_a.clone()).await;
        node_b.set_spend_tracker(spend_b.clone()).await;

        node_a.start().await.unwrap();
        node_b.start().await.unwrap();

        let addr_a = format!(
            "127.0.0.1:{}",
            node_a.tcp_listen_addr().await.unwrap().port()
        );
        let addr_b = format!(
            "127.0.0.1:{}",
            node_b.tcp_listen_addr().await.unwrap().port()
        );

        node_a
            .add_trusted_peer(&node_b.device_id(), Some("node-b".into()), Some(addr_b))
            .await
            .unwrap();
        node_b
            .add_trusted_peer(&node_a.device_id(), Some("node-a".into()), Some(addr_a))
            .await
            .unwrap();

        // 1. Node A records 1 DeviceLocal memory (private) + 1 Synced memory (shareable) + cloud spend.
        let private_rec = mem_a
            .add_with_policy(
                "Private device-local note never synced",
                crate::memory::MemoryScope::Global,
                vec!["private".into()],
                "node-a",
                crate::memory::SyncPolicy::DeviceLocal,
            )
            .await
            .unwrap();
        let synced_rec = mem_a
            .add_with_policy(
                "Shared sovereign note synced across fleet",
                crate::memory::MemoryScope::Project("fylgia".into()),
                vec!["fleet".into()],
                "node-a",
                crate::memory::SyncPolicy::Synced,
            )
            .await
            .unwrap();

        let limits = crate::ai::spend::SpendLimits::default();
        let res = spend_a
            .reserve_spend(
                "claude-sonnet-4",
                crate::ai::spend::ModelTier::Frontier,
                1000,
                500,
                &limits,
            )
            .unwrap();
        let charged = res.reconcile(1000, 500).unwrap();
        assert!(charged > 0.0);

        // 2. Node B runs live fleet sync against Node A.
        let summary = node_b
            .sync_fleet_state_with_peer(&node_a.device_id())
            .await
            .unwrap();
        assert!(summary.spend_merged, "G-Counter fleet spend must converge");
        assert_eq!(summary.memory_upserts_applied, 1);

        assert!(
            mem_b.get(&synced_rec.id).await.is_some(),
            "SyncPolicy::Synced record must replicate to Node B"
        );
        assert!(
            mem_b.get(&private_rec.id).await.is_none(),
            "SyncPolicy::DeviceLocal record must NEVER leave Node A"
        );
        let b_report = spend_b.report(&limits);
        assert!(
            b_report.fleet_spent_today_usd >= charged * 0.99,
            "Node B fleet spend ({}) must include Node A spend ({charged})",
            b_report.fleet_spent_today_usd
        );
        assert!(b_report.by_device.contains_key(&node_a.device_id()));

        // 3. Dynamic PeerLocal GPU inference lease over TCP -> AiRouter resolves it automatically.
        let mut router_cfg = MycelConfig {
            context_path: dir_b.to_string_lossy().to_string(),
            ollama_url: "http://127.0.0.1:9".to_string(),
            llama_cpp_url: "http://127.0.0.1:9".to_string(),
            ..Default::default()
        };
        router_cfg.router.peer_local_url = None;
        let router_b = crate::ai::AiRouter::cloud_only(&router_cfg).await.unwrap();
        {
            let lease_reg = node_b.inference_lease_registry();
            lease_reg
                .write()
                .unwrap()
                .set_allow_loopback_for_tests(true);
            router_b.set_inference_lease_registry(lease_reg);
        }
        assert!(!router_b.has_peer_local());

        let announced = node_a
            .announce_inference_lease(11434, vec!["qwen3:32b".into()], 32768, 0.15, 60)
            .await
            .unwrap();
        assert_eq!(announced, 1);

        let mut resolved = None;
        for _ in 0..40 {
            if let Some(target) = router_b.resolve_peer_local_target(Some("qwen3:32b")) {
                resolved = Some(target);
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert_eq!(
            resolved,
            Some((
                "http://127.0.0.1:11434/v1".to_string(),
                "qwen3:32b".to_string()
            )),
            "AiRouter must dynamically resolve verified PeerLocal GPU lease from mesh"
        );
        assert!(router_b.has_peer_local());

        node_a.shutdown();
        node_b.shutdown();
        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);
    }
}
