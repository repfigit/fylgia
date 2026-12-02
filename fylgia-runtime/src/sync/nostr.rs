//! Optional Nostr root identity (`npub1`/`nsec1`), `kind: 30078` device
//! certificates/revocations, and ChaCha20-Poly1305 encrypted mailbox envelopes
//! for off-LAN CRDT delta delivery.
//!
//! Strictly opt-in: `NostrSyncConfig::default()` sets `enabled = false` and
//! `relays = []`. When disabled or when `relays` is empty, zero network calls
//! or metadata leaks are ever permitted.

#![allow(dead_code)]

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use chacha20poly1305::{
    aead::{Aead, KeyInit, Payload},
    ChaCha20Poly1305,
};
use rand::RngCore;
use ring::signature::{Ed25519KeyPair, KeyPair, UnparsedPublicKey, ED25519};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use x25519_dalek::{PublicKey, StaticSecret};

use super::{encode_id, hkdf_sha256_32, to_hex};

/// NIP-78 application-specific replaceable/parameterized data kind.
pub const NOSTR_KIND_APP_DATA: u32 = 30078;

const BECH32_CHARSET: &[u8; 32] = b"qpzry9x8gf2tvdw0s3jn54khce6mua7l";
const BECH32_GEN: [u32; 5] = [0x3b6a57b2, 0x26508e6d, 0x1ea119fa, 0x3d4233dd, 0x2a1462b3];

/// Strictly opt-in configuration for optional Nostr relay mailbox & identity sync.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(deny_unknown_fields)]
pub struct NostrSyncConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub relays: Vec<String>,
    #[serde(default)]
    pub pubkey_hex: Option<String>,
}

/// Result of evaluating whether Nostr relay network I/O is permitted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NostrDispatchPlan {
    /// `enabled == false` or `relays.is_empty()` — zero network calls allowed.
    Disabled,
    /// Opted in with validated relay URLs.
    Active { relays: Vec<String> },
}

impl NostrSyncConfig {
    /// Returns `true` only when explicitly enabled AND at least one relay is configured.
    pub fn is_active(&self) -> bool {
        self.enabled && self.relays.iter().any(|r| !r.trim().is_empty())
    }

    /// Sovereignty guard: returns [`NostrDispatchPlan::Disabled`] when disabled
    /// or when `relays` is empty so no network call or metadata leak can occur.
    pub fn dispatch_plan(&self) -> Result<NostrDispatchPlan> {
        if !self.enabled {
            return Ok(NostrDispatchPlan::Disabled);
        }
        let relays: Vec<String> = self
            .relays
            .iter()
            .map(|r| r.trim().to_string())
            .filter(|r| !r.is_empty())
            .collect();
        if relays.is_empty() {
            return Ok(NostrDispatchPlan::Disabled);
        }
        for relay in &relays {
            validate_relay_url(relay)?;
        }
        Ok(NostrDispatchPlan::Active { relays })
    }
}

fn validate_relay_url(relay: &str) -> Result<()> {
    if let Some(host) = relay.strip_prefix("wss://") {
        if host.is_empty() || host.chars().any(char::is_whitespace) {
            bail!("Invalid Nostr relay URL '{}'", relay);
        }
        return Ok(());
    }
    if relay.starts_with("ws://127.0.0.1")
        || relay.starts_with("ws://localhost")
        || relay.starts_with("ws://[::1]")
    {
        return Ok(());
    }
    bail!(
        "Insecure or unsupported Nostr relay URL '{}': must use wss:// (or loopback ws:// for local tests)",
        relay
    );
}

/// Plan publishing an event under `config`. Never performs any network I/O when
/// `enabled = false` or `relays = []`, returning `Ok(0)`.
pub fn plan_relay_publish(config: &NostrSyncConfig, event: &NostrEvent) -> Result<Vec<String>> {
    verify_nostr_event(event)?;
    match config.dispatch_plan()? {
        NostrDispatchPlan::Disabled => Ok(Vec::new()),
        NostrDispatchPlan::Active { relays } => Ok(relays),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NostrEvent {
    pub id: String,
    pub pubkey: String,
    pub created_at: i64,
    pub kind: u32,
    pub tags: Vec<Vec<String>>,
    pub content: String,
    pub sig: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DeviceCertificate {
    pub action: String,
    pub device_id: String,
    pub device_name: String,
    pub issued_at: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RevokeDevicePayload {
    pub action: String,
    pub device_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub revoked_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MailboxEnvelope {
    pub version: u8,
    pub sender_device_id: String,
    pub ephemeral_pubkey_b64: String,
    pub nonce_b64: String,
    pub ciphertext_b64: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MailboxDelivery {
    pub nostr_event_id: String,
    pub sender_nostr_pubkey: String,
    pub sender_device_id: String,
    pub created_at: i64,
    pub payload: Vec<u8>,
}

/// Root Nostr keypair (`nsec1...` / `npub1...`) backed by `ring` Ed25519.
pub struct NostrKeypair {
    seed: [u8; 32],
    keypair: Ed25519KeyPair,
}

impl std::fmt::Debug for NostrKeypair {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NostrKeypair")
            .field("pubkey_hex", &self.pubkey_hex())
            .field("seed", &"[REDACTED]")
            .finish()
    }
}

impl NostrKeypair {
    /// Generate a fresh random 32-byte Nostr keypair.
    pub fn generate() -> Result<Self> {
        let mut seed = [0u8; 32];
        rand::rngs::OsRng.fill_bytes(&mut seed);
        Self::from_seed(seed)
    }

    /// Construct a [`NostrKeypair`] deterministically from a 32-byte secret seed.
    pub fn from_seed(seed: [u8; 32]) -> Result<Self> {
        let keypair = Ed25519KeyPair::from_seed_unchecked(&seed)
            .map_err(|_| anyhow!("Failed to initialize Nostr Ed25519 keypair from seed"))?;
        Ok(Self { seed, keypair })
    }

    /// Parse a Bech32 `nsec1...` secret key.
    pub fn from_nsec(nsec: &str) -> Result<Self> {
        let seed = decode_nsec(nsec)?;
        Self::from_seed(seed)
    }

    /// Encode the secret key as Bech32 `nsec1...`.
    pub fn to_nsec(&self) -> Result<String> {
        encode_nsec(&self.seed)
    }

    /// Encode the public key as Bech32 `npub1...`.
    pub fn to_npub(&self) -> Result<String> {
        encode_npub(&self.pubkey_bytes())
    }

    /// Raw 32-byte public key.
    pub fn pubkey_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out.copy_from_slice(self.keypair.public_key().as_ref());
        out
    }

    /// Lowercase 64-char hex public key.
    pub fn pubkey_hex(&self) -> String {
        to_hex(&self.pubkey_bytes())
    }

    fn sign_id_bytes(&self, id_bytes: &[u8; 32]) -> [u8; 64] {
        let sig = self.keypair.sign(id_bytes);
        let mut out = [0u8; 64];
        out.copy_from_slice(sig.as_ref());
        out
    }
}

fn bech32_polymod(values: &[u8]) -> u32 {
    let mut chk: u32 = 1;
    for &v in values {
        let top = chk >> 25;
        chk = ((chk & 0x01ff_ffff) << 5) ^ u32::from(v);
        for (i, &gen) in BECH32_GEN.iter().enumerate() {
            if (top >> i) & 1 != 0 {
                chk ^= gen;
            }
        }
    }
    chk
}

fn bech32_hrp_expand(hrp: &str) -> Vec<u8> {
    let mut ret = Vec::with_capacity(hrp.len() * 2 + 1);
    for b in hrp.bytes() {
        ret.push(b >> 5);
    }
    ret.push(0);
    for b in hrp.bytes() {
        ret.push(b & 31);
    }
    ret
}

fn bech32_create_checksum(hrp: &str, data: &[u8]) -> [u8; 6] {
    let mut values = bech32_hrp_expand(hrp);
    values.extend_from_slice(data);
    values.extend_from_slice(&[0u8; 6]);
    let polymod = bech32_polymod(&values) ^ 1;
    let mut out = [0u8; 6];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = ((polymod >> (5 * (5 - i))) & 31) as u8;
    }
    out
}

fn bech32_verify_checksum(hrp: &str, data: &[u8]) -> bool {
    let mut values = bech32_hrp_expand(hrp);
    values.extend_from_slice(data);
    bech32_polymod(&values) == 1
}

fn convert_bits(data: &[u8], from_bits: u32, to_bits: u32, pad: bool) -> Result<Vec<u8>> {
    let mut acc: u32 = 0;
    let mut bits: u32 = 0;
    let maxv: u32 = (1 << to_bits) - 1;
    let max_acc: u32 = (1 << (from_bits + to_bits - 1)) - 1;
    let mut ret = Vec::new();

    for &value in data {
        let v = u32::from(value);
        if (v >> from_bits) != 0 {
            bail!("Bech32 convert_bits input value out of range");
        }
        acc = ((acc << from_bits) | v) & max_acc;
        bits += from_bits;
        while bits >= to_bits {
            bits -= to_bits;
            ret.push(((acc >> bits) & maxv) as u8);
        }
    }

    if pad {
        if bits > 0 {
            ret.push(((acc << (to_bits - bits)) & maxv) as u8);
        }
    } else if bits >= from_bits || ((acc << (to_bits - bits)) & maxv) != 0 {
        bail!("Invalid Bech32 padding bits");
    }

    Ok(ret)
}

/// Pure-Rust BIP-173 Bech32 encoder.
pub fn encode_bech32(hrp: &str, bytes: &[u8]) -> Result<String> {
    if hrp.is_empty() || hrp.len() > 83 {
        bail!("Invalid Bech32 HRP '{}'", hrp);
    }
    if hrp
        .bytes()
        .any(|b| !(33..=126).contains(&b) || b.is_ascii_uppercase())
    {
        bail!("Bech32 HRP '{}' must be lowercase ASCII", hrp);
    }
    let data5 = convert_bits(bytes, 8, 5, true)?;
    let checksum = bech32_create_checksum(hrp, &data5);

    let mut out = String::with_capacity(hrp.len() + 1 + data5.len() + 6);
    out.push_str(hrp);
    out.push('1');
    for &d in data5.iter().chain(checksum.iter()) {
        out.push(BECH32_CHARSET[d as usize] as char);
    }
    Ok(out)
}

/// Pure-Rust BIP-173 Bech32 decoder returning `(hrp, decoded_bytes)`.
pub fn decode_bech32(bech: &str) -> Result<(String, Vec<u8>)> {
    let trimmed = bech.trim();
    if trimmed.len() < 8 || trimmed.len() > 1024 {
        bail!("Invalid Bech32 string length");
    }
    let has_lower = trimmed.bytes().any(|b| b.is_ascii_lowercase());
    let has_upper = trimmed.bytes().any(|b| b.is_ascii_uppercase());
    if has_lower && has_upper {
        bail!("Bech32 string must not mix upper and lower case");
    }
    let lower = trimmed.to_ascii_lowercase();
    let pos = lower
        .rfind('1')
        .ok_or_else(|| anyhow!("Missing Bech32 separator '1'"))?;
    if pos == 0 || pos + 7 > lower.len() {
        bail!("Invalid Bech32 separator position");
    }
    let hrp = &lower[..pos];
    if hrp.bytes().any(|b| !(33..=126).contains(&b)) {
        bail!("Invalid Bech32 HRP characters");
    }
    let data_part = &lower[pos + 1..];
    let mut data5 = Vec::with_capacity(data_part.len());
    for b in data_part.bytes() {
        let idx = BECH32_CHARSET
            .iter()
            .position(|&c| c == b)
            .ok_or_else(|| anyhow!("Invalid Bech32 character '{}'", b as char))?;
        data5.push(idx as u8);
    }
    if !bech32_verify_checksum(hrp, &data5) {
        bail!("Invalid Bech32 checksum");
    }
    let payload5 = &data5[..data5.len() - 6];
    let bytes = convert_bits(payload5, 5, 8, false)?;
    Ok((hrp.to_string(), bytes))
}

/// Encode a 32-byte public key as `npub1...`.
pub fn encode_npub(pubkey: &[u8; 32]) -> Result<String> {
    encode_bech32("npub", pubkey)
}

/// Decode an `npub1...` Bech32 public key into 32 raw bytes.
pub fn decode_npub(npub: &str) -> Result<[u8; 32]> {
    let (hrp, bytes) = decode_bech32(npub)?;
    if hrp != "npub" {
        bail!("Expected 'npub' HRP, got '{}'", hrp);
    }
    bytes
        .try_into()
        .map_err(|_| anyhow!("Invalid npub key length: expected 32 bytes"))
}

/// Encode a 32-byte secret key as `nsec1...`.
pub fn encode_nsec(seckey: &[u8; 32]) -> Result<String> {
    encode_bech32("nsec", seckey)
}

/// Decode an `nsec1...` Bech32 secret key into 32 raw bytes.
pub fn decode_nsec(nsec: &str) -> Result<[u8; 32]> {
    let (hrp, bytes) = decode_bech32(nsec)?;
    if hrp != "nsec" {
        bail!("Expected 'nsec' HRP, got '{}'", hrp);
    }
    bytes
        .try_into()
        .map_err(|_| anyhow!("Invalid nsec key length: expected 32 bytes"))
}

fn decode_hex_fixed<const N: usize>(hex_str: &str, label: &str) -> Result<[u8; N]> {
    let trimmed = hex_str.trim();
    if trimmed.len() != N * 2 {
        bail!(
            "Invalid {} hex length: expected {} chars, got {}",
            label,
            N * 2,
            trimmed.len()
        );
    }
    let bytes = trimmed.as_bytes();
    let nibble = |b: u8| -> Result<u8> {
        match b {
            b'0'..=b'9' => Ok(b - b'0'),
            b'a'..=b'f' => Ok(b - b'a' + 10),
            b'A'..=b'F' => Ok(b - b'A' + 10),
            _ => Err(anyhow!(
                "Invalid hex character '{}' in {}",
                b as char,
                label
            )),
        }
    };
    let mut out = [0u8; N];
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = nibble(bytes[2 * i])?;
        let lo = nibble(bytes[2 * i + 1])?;
        *slot = (hi << 4) | lo;
    }
    Ok(out)
}

/// Compute canonical NIP-01 event ID hash bytes: `sha256([0, pubkey, created_at, kind, tags, content])`.
pub fn compute_nip01_event_id_bytes(
    pubkey_hex: &str,
    created_at: i64,
    kind: u32,
    tags: &[Vec<String>],
    content: &str,
) -> Result<[u8; 32]> {
    let canonical = serde_json::to_string(&serde_json::json!([
        0, pubkey_hex, created_at, kind, tags, content
    ]))
    .context("Failed to serialize canonical NIP-01 event array")?;
    let digest = Sha256::digest(canonical.as_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    Ok(out)
}

/// Compute canonical NIP-01 lowercase hex event ID: `sha256([0, pubkey, created_at, kind, tags, content])`.
pub fn compute_nip01_event_id(
    pubkey_hex: &str,
    created_at: i64,
    kind: u32,
    tags: &[Vec<String>],
    content: &str,
) -> Result<String> {
    let bytes = compute_nip01_event_id_bytes(pubkey_hex, created_at, kind, tags, content)?;
    Ok(to_hex(&bytes))
}

/// Build and sign a canonical NIP-01 [`NostrEvent`].
pub fn sign_nostr_event(
    keys: &NostrKeypair,
    created_at: i64,
    kind: u32,
    tags: Vec<Vec<String>>,
    content: String,
) -> Result<NostrEvent> {
    let pubkey = keys.pubkey_hex();
    let id_bytes = compute_nip01_event_id_bytes(&pubkey, created_at, kind, &tags, &content)?;
    let sig_bytes = keys.sign_id_bytes(&id_bytes);
    Ok(NostrEvent {
        id: to_hex(&id_bytes),
        pubkey,
        created_at,
        kind,
        tags,
        content,
        sig: to_hex(&sig_bytes),
    })
}

/// Verify canonical NIP-01 `id` hash and cryptographic `sig` on a [`NostrEvent`].
pub fn verify_nostr_event(event: &NostrEvent) -> Result<()> {
    let pubkey_bytes = decode_hex_fixed::<32>(&event.pubkey, "pubkey")?;
    let expected_id_bytes = compute_nip01_event_id_bytes(
        &event.pubkey,
        event.created_at,
        event.kind,
        &event.tags,
        &event.content,
    )?;
    let expected_id_hex = to_hex(&expected_id_bytes);
    if event.id != expected_id_hex {
        bail!(
            "NIP-01 event ID mismatch: expected {}, got {}",
            expected_id_hex,
            event.id
        );
    }
    let sig_bytes = decode_hex_fixed::<64>(&event.sig, "sig")?;
    UnparsedPublicKey::new(&ED25519, &pubkey_bytes)
        .verify(&expected_id_bytes, &sig_bytes)
        .map_err(|_| anyhow!("Invalid Nostr event signature"))
}

/// Build and sign a `kind: 30078` `DeviceCertificate` Nostr event.
pub fn build_device_certificate_event(
    keys: &NostrKeypair,
    cert: &DeviceCertificate,
    created_at: i64,
) -> Result<NostrEvent> {
    if cert.device_id.trim().is_empty() {
        bail!("DeviceCertificate device_id cannot be empty");
    }
    let mut normalized = cert.clone();
    if normalized.action.is_empty() {
        normalized.action = "device_certificate".to_string();
    }
    let content =
        serde_json::to_string(&normalized).context("Failed to serialize DeviceCertificate")?;
    let tags = vec![
        vec![
            "d".to_string(),
            format!("fylgia-device-cert:{}", normalized.device_id),
        ],
        vec!["t".to_string(), "fylgia-cert".to_string()],
    ];
    sign_nostr_event(keys, created_at, NOSTR_KIND_APP_DATA, tags, content)
}

/// Build and sign a `kind: 30078` `RevokeDevice` Nostr event.
pub fn build_revoke_device_event(
    keys: &NostrKeypair,
    revocation: &RevokeDevicePayload,
    created_at: i64,
) -> Result<NostrEvent> {
    if revocation.device_id.trim().is_empty() {
        bail!("RevokeDevice device_id cannot be empty");
    }
    let mut normalized = revocation.clone();
    if normalized.action.is_empty() {
        normalized.action = "revoke_device".to_string();
    }
    let content =
        serde_json::to_string(&normalized).context("Failed to serialize RevokeDevicePayload")?;
    let tags = vec![
        vec![
            "d".to_string(),
            format!("fylgia-device-revoke:{}", normalized.device_id),
        ],
        vec!["t".to_string(), "fylgia-revoke".to_string()],
    ];
    sign_nostr_event(keys, created_at, NOSTR_KIND_APP_DATA, tags, content)
}

fn mailbox_aad(
    version: u8,
    sender_nostr_pubkey: &str,
    sender_device_id: &str,
    recipient_device_id: &str,
    ephemeral_pub: &[u8; 32],
    nonce: &[u8; 12],
) -> Vec<u8> {
    let mut aad = Vec::with_capacity(
        32 + sender_nostr_pubkey.len()
            + sender_device_id.len()
            + recipient_device_id.len()
            + 32
            + 12,
    );
    aad.extend_from_slice(b"fylgia-nostr-mailbox");
    aad.push(version);
    aad.extend_from_slice(&(sender_nostr_pubkey.len() as u32).to_be_bytes());
    aad.extend_from_slice(sender_nostr_pubkey.as_bytes());
    aad.extend_from_slice(&(sender_device_id.len() as u32).to_be_bytes());
    aad.extend_from_slice(sender_device_id.as_bytes());
    aad.extend_from_slice(&(recipient_device_id.len() as u32).to_be_bytes());
    aad.extend_from_slice(recipient_device_id.as_bytes());
    aad.extend_from_slice(ephemeral_pub);
    aad.extend_from_slice(nonce);
    aad
}

/// Encrypt a CRDT delta payload with ChaCha20-Poly1305 for `recipient_x25519_pub`
/// and wrap it in a signed `kind: 30078` Nostr mailbox event.
pub fn wrap_mailbox_event(
    keys: &NostrKeypair,
    sender_device_id: &str,
    recipient_x25519_pub: &PublicKey,
    delta_payload: &[u8],
    created_at: i64,
) -> Result<NostrEvent> {
    if sender_device_id.trim().is_empty() {
        bail!("sender_device_id cannot be empty");
    }

    let eph_secret = StaticSecret::random();
    let eph_pub = PublicKey::from(&eph_secret);
    let shared = eph_secret.diffie_hellman(recipient_x25519_pub);
    let key = hkdf_sha256_32(&[], shared.as_bytes(), b"fylgia-nostr-mailbox-v1");

    let mut nonce = [0u8; 12];
    rand::rngs::OsRng.fill_bytes(&mut nonce);

    let sender_nostr_pubkey = keys.pubkey_hex();
    let recipient_device_id = encode_id(recipient_x25519_pub.as_bytes());
    let aad = mailbox_aad(
        1,
        &sender_nostr_pubkey,
        sender_device_id,
        &recipient_device_id,
        eph_pub.as_bytes(),
        &nonce,
    );

    let ciphertext = ChaCha20Poly1305::new((&key).into())
        .encrypt(
            (&nonce).into(),
            Payload {
                msg: delta_payload,
                aad: &aad,
            },
        )
        .map_err(|e| anyhow!("Failed to encrypt Nostr mailbox payload: {}", e))?;

    let envelope = MailboxEnvelope {
        version: 1,
        sender_device_id: sender_device_id.to_string(),
        ephemeral_pubkey_b64: base64::engine::general_purpose::STANDARD.encode(eph_pub.as_bytes()),
        nonce_b64: base64::engine::general_purpose::STANDARD.encode(nonce),
        ciphertext_b64: base64::engine::general_purpose::STANDARD.encode(ciphertext),
    };

    let content =
        serde_json::to_string(&envelope).context("Failed to serialize MailboxEnvelope")?;
    let tags = vec![vec!["d".to_string(), "fylgia-mailbox-v1".to_string()]];
    sign_nostr_event(keys, created_at, NOSTR_KIND_APP_DATA, tags, content)
}

/// Verify a `kind: 30078` Nostr mailbox event and decrypt its ChaCha20-Poly1305
/// CRDT delta envelope using `recipient_x25519_secret`.
pub fn unwrap_mailbox_event(
    event: &NostrEvent,
    recipient_x25519_secret: &StaticSecret,
) -> Result<MailboxDelivery> {
    verify_nostr_event(event)?;
    if event.kind != NOSTR_KIND_APP_DATA {
        bail!(
            "Unexpected Nostr mailbox event kind {}: expected {}",
            event.kind,
            NOSTR_KIND_APP_DATA
        );
    }

    let envelope: MailboxEnvelope =
        serde_json::from_str(&event.content).context("Invalid MailboxEnvelope JSON")?;
    if envelope.version != 1 {
        bail!("Unsupported MailboxEnvelope version {}", envelope.version);
    }

    let eph_bytes = base64::engine::general_purpose::STANDARD
        .decode(envelope.ephemeral_pubkey_b64.trim())
        .context("Invalid base64 ephemeral pubkey in MailboxEnvelope")?;
    let eph_arr: [u8; 32] = eph_bytes
        .try_into()
        .map_err(|_| anyhow!("Invalid ephemeral pubkey length in MailboxEnvelope"))?;
    let eph_pub = PublicKey::from(eph_arr);

    let nonce_bytes = base64::engine::general_purpose::STANDARD
        .decode(envelope.nonce_b64.trim())
        .context("Invalid base64 nonce in MailboxEnvelope")?;
    let nonce: [u8; 12] = nonce_bytes
        .try_into()
        .map_err(|_| anyhow!("Invalid nonce length in MailboxEnvelope"))?;

    let ciphertext = base64::engine::general_purpose::STANDARD
        .decode(envelope.ciphertext_b64.trim())
        .context("Invalid base64 ciphertext in MailboxEnvelope")?;

    let recipient_pub = PublicKey::from(recipient_x25519_secret);
    let recipient_device_id = encode_id(recipient_pub.as_bytes());
    let shared = recipient_x25519_secret.diffie_hellman(&eph_pub);
    let key = hkdf_sha256_32(&[], shared.as_bytes(), b"fylgia-nostr-mailbox-v1");

    let aad = mailbox_aad(
        envelope.version,
        &event.pubkey,
        &envelope.sender_device_id,
        &recipient_device_id,
        &eph_arr,
        &nonce,
    );

    let payload = ChaCha20Poly1305::new((&key).into())
        .decrypt(
            (&nonce).into(),
            Payload {
                msg: &ciphertext,
                aad: &aad,
            },
        )
        .map_err(|_| anyhow!("Failed to decrypt Nostr mailbox envelope"))?;

    Ok(MailboxDelivery {
        nostr_event_id: event.id.clone(),
        sender_nostr_pubkey: event.pubkey.clone(),
        sender_device_id: envelope.sender_device_id,
        created_at: event.created_at,
        payload,
    })
}

/// Persist or load this node's 32-byte Nostr Ed25519 keypair at `<context_path>/nostr_key` (mode `0600`).
pub fn load_or_generate_nostr_keypair(context_path: &std::path::Path) -> Result<NostrKeypair> {
    let key_path = context_path.join("nostr_key");
    if key_path.exists() {
        super::restrict_to_owner(&key_path)?;
        let bytes = std::fs::read(&key_path)
            .with_context(|| format!("Failed to read Nostr key at {}", key_path.display()))?;
        let seed: [u8; 32] = bytes
            .try_into()
            .map_err(|_| anyhow!("Invalid Nostr key length at {}", key_path.display()))?;
        return NostrKeypair::from_seed(seed);
    }
    let kp = NostrKeypair::generate()?;
    std::fs::create_dir_all(context_path)?;
    super::write_owner_only(&key_path, &kp.seed)?;
    Ok(kp)
}

/// Publish a signed NIP-01 [`NostrEvent`] to all configured relays over WebSocket (`["EVENT", event]`).
///
/// Strictly obeys [`NostrSyncConfig::dispatch_plan`]: returns `Ok(0)` with zero
/// network I/O when `enabled == false` or `relays` is empty.
pub async fn publish_event_to_relays(
    config: &NostrSyncConfig,
    event: &NostrEvent,
    timeout: std::time::Duration,
) -> Result<usize> {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::Message;

    let relays = plan_relay_publish(config, event)?;
    if relays.is_empty() {
        return Ok(0);
    }

    let wire = serde_json::to_string(&serde_json::json!(["EVENT", event]))
        .context("Failed to serialize NIP-01 EVENT frame")?;
    let mut accepted = 0usize;

    for relay in relays {
        let publish_one = async {
            let (mut ws, _) = tokio_tungstenite::connect_async(&relay)
                .await
                .with_context(|| format!("Failed to connect to Nostr relay {relay}"))?;
            ws.send(Message::Text(wire.clone()))
                .await
                .with_context(|| format!("Failed to send EVENT to Nostr relay {relay}"))?;

            let mut ok_received = false;
            while let Some(frame) = ws.next().await {
                match frame {
                    Ok(Message::Text(txt)) => {
                        if let Ok(arr) = serde_json::from_str::<Vec<serde_json::Value>>(&txt) {
                            if arr.first().and_then(|v| v.as_str()) == Some("OK")
                                && arr.get(1).and_then(|v| v.as_str()) == Some(event.id.as_str())
                            {
                                ok_received = arr.get(2).and_then(|v| v.as_bool()).unwrap_or(false);
                                break;
                            }
                        }
                    }
                    Ok(Message::Ping(payload)) => {
                        let _ = ws.send(Message::Pong(payload)).await;
                    }
                    Ok(Message::Close(_)) | Err(_) => break,
                    _ => {}
                }
            }
            let _ = ws.close(None).await;
            Ok::<bool, anyhow::Error>(ok_received)
        };

        match tokio::time::timeout(timeout, publish_one).await {
            Ok(Ok(true)) => accepted += 1,
            Ok(Ok(false)) => {
                tracing::debug!(relay = %relay, event_id = %event.id, "Nostr relay rejected or did not OK event");
            }
            Ok(Err(e)) => {
                tracing::debug!(relay = %relay, error = %e, "Nostr relay publish failed");
            }
            Err(_) => {
                tracing::debug!(relay = %relay, "Nostr relay publish timed out");
            }
        }
    }

    Ok(accepted)
}

/// Fetch verified `kind: 30078` (`#d: fylgia-mailbox-v1`) mailbox events from all
/// configured relays over WebSocket (`["REQ", sub_id, filter]` until `["EOSE", sub_id]`).
///
/// Strictly obeys [`NostrSyncConfig::dispatch_plan`]: returns `Ok(vec![])` with zero
/// network I/O when `enabled == false` or `relays` is empty.
pub async fn fetch_mailbox_events_from_relays(
    config: &NostrSyncConfig,
    authors: Option<&[String]>,
    since: Option<i64>,
    limit: usize,
    timeout: std::time::Duration,
) -> Result<Vec<NostrEvent>> {
    use futures_util::{SinkExt, StreamExt};
    use std::collections::HashSet;
    use tokio_tungstenite::tungstenite::Message;

    let relays = match config.dispatch_plan()? {
        NostrDispatchPlan::Disabled => return Ok(Vec::new()),
        NostrDispatchPlan::Active { relays } => relays,
    };

    let mut filter = serde_json::Map::new();
    filter.insert(
        "kinds".to_string(),
        serde_json::json!([NOSTR_KIND_APP_DATA]),
    );
    filter.insert("#d".to_string(), serde_json::json!(["fylgia-mailbox-v1"]));
    if let Some(auths) = authors.filter(|a| !a.is_empty()) {
        filter.insert("authors".to_string(), serde_json::json!(auths));
    }
    if let Some(ts) = since {
        filter.insert("since".to_string(), serde_json::json!(ts));
    }
    filter.insert("limit".to_string(), serde_json::json!(limit.clamp(1, 200)));

    let mut seen_ids = HashSet::new();
    let mut collected = Vec::new();

    for relay in relays {
        let sub_id = format!("fylgia-mb-{}", uuid::Uuid::new_v4().simple());
        let req_wire = serde_json::to_string(&serde_json::json!([
            "REQ",
            sub_id,
            serde_json::Value::Object(filter.clone())
        ]))?;
        let close_wire = serde_json::to_string(&serde_json::json!(["CLOSE", sub_id]))?;

        let fetch_one = async {
            let (mut ws, _) = tokio_tungstenite::connect_async(&relay)
                .await
                .with_context(|| format!("Failed to connect to Nostr relay {relay}"))?;
            ws.send(Message::Text(req_wire))
                .await
                .with_context(|| format!("Failed to send REQ to Nostr relay {relay}"))?;

            let mut relay_events = Vec::new();
            while let Some(frame) = ws.next().await {
                match frame {
                    Ok(Message::Text(txt)) => {
                        let Ok(arr) = serde_json::from_str::<Vec<serde_json::Value>>(&txt) else {
                            continue;
                        };
                        match arr.first().and_then(|v| v.as_str()) {
                            Some("EVENT") => {
                                if arr.get(1).and_then(|v| v.as_str()) == Some(sub_id.as_str()) {
                                    if let Some(ev_val) = arr.get(2) {
                                        if let Ok(ev) =
                                            serde_json::from_value::<NostrEvent>(ev_val.clone())
                                        {
                                            if verify_nostr_event(&ev).is_ok() {
                                                relay_events.push(ev);
                                            }
                                        }
                                    }
                                }
                            }
                            Some("EOSE")
                                if arr.get(1).and_then(|v| v.as_str()) == Some(sub_id.as_str()) =>
                            {
                                break;
                            }
                            _ => {}
                        }
                    }
                    Ok(Message::Ping(payload)) => {
                        let _ = ws.send(Message::Pong(payload)).await;
                    }
                    Ok(Message::Close(_)) | Err(_) => break,
                    _ => {}
                }
            }
            let _ = ws.send(Message::Text(close_wire)).await;
            let _ = ws.close(None).await;
            Ok::<Vec<NostrEvent>, anyhow::Error>(relay_events)
        };

        match tokio::time::timeout(timeout, fetch_one).await {
            Ok(Ok(events)) => {
                for ev in events {
                    if seen_ids.insert(ev.id.clone()) {
                        collected.push(ev);
                    }
                }
            }
            Ok(Err(e)) => {
                tracing::debug!(relay = %relay, error = %e, "Nostr relay mailbox fetch failed");
            }
            Err(_) => {
                tracing::debug!(relay = %relay, "Nostr relay mailbox fetch timed out");
            }
        }
    }

    collected.sort_by_key(|ev| ev.created_at);
    Ok(collected)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nostr_bech32_npub_nsec_roundtrip_and_nip19_vectors() {
        // Official NIP-19 test vectors
        let vec_pub = decode_hex_fixed::<32>(
            "3bf0c63fcb93463407af97a5e5ee64fa883d107ef9e558472c4eb9aaaefa459d",
            "vec_pub",
        )
        .unwrap();
        let npub = encode_npub(&vec_pub).unwrap();
        assert_eq!(
            npub,
            "npub180cvv07tjdrrgpa0j7j7tmnyl2yr6yr7l8j4s3evf6u64th6gkwsyjh6w6"
        );
        assert_eq!(decode_npub(&npub).unwrap(), vec_pub);

        let vec_sec = decode_hex_fixed::<32>(
            "67dea2ed018072d675f5415ecfaed7d2597555e202d85b3d65ea4e58d2d92ffa",
            "vec_sec",
        )
        .unwrap();
        let nsec = encode_nsec(&vec_sec).unwrap();
        assert_eq!(
            nsec,
            "nsec1vl029mgpspedva04g90vltkh6fvh240zqtv9k0t9af8935ke9laqsnlfe5"
        );
        assert_eq!(decode_nsec(&nsec).unwrap(), vec_sec);

        // Keypair roundtrip & wrong-HRP / corrupted-checksum rejection
        let keys = NostrKeypair::generate().unwrap();
        let my_npub = keys.to_npub().unwrap();
        let my_nsec = keys.to_nsec().unwrap();
        assert!(my_npub.starts_with("npub1"));
        assert!(my_nsec.starts_with("nsec1"));

        let restored = NostrKeypair::from_nsec(&my_nsec).unwrap();
        assert_eq!(restored.pubkey_bytes(), keys.pubkey_bytes());
        assert_eq!(decode_npub(&my_npub).unwrap(), keys.pubkey_bytes());

        assert!(decode_npub(&my_nsec).is_err());
        assert!(decode_nsec(&my_npub).is_err());
        let mut tampered_npub = my_npub.clone();
        let replacement = if tampered_npub.ends_with('q') {
            'p'
        } else {
            'q'
        };
        tampered_npub.pop();
        tampered_npub.push(replacement);
        assert!(decode_npub(&tampered_npub).is_err());
    }

    #[test]
    fn test_nip01_event_id_and_device_cert_and_revoke_builders() {
        let keys = NostrKeypair::generate().unwrap();
        let pubkey_hex = keys.pubkey_hex();
        let created_at = 1_760_000_123;
        let tags = vec![vec!["d".to_string(), "test".to_string()]];
        let content = "hello-nip01";

        let expected_serialized = format!(
            "[0,\"{}\",{},{},[[\"d\",\"test\"]],\"{}\"]",
            pubkey_hex, created_at, NOSTR_KIND_APP_DATA, content
        );
        let expected_hash = to_hex(&Sha256::digest(expected_serialized.as_bytes()));
        let computed =
            compute_nip01_event_id(&pubkey_hex, created_at, NOSTR_KIND_APP_DATA, &tags, content)
                .unwrap();
        assert_eq!(computed, expected_hash);

        let cert = DeviceCertificate {
            action: "device_certificate".to_string(),
            device_id: "dev-123".to_string(),
            device_name: "workstation".to_string(),
            issued_at: created_at,
            expires_at: Some(created_at + 86_400),
        };
        let cert_ev = build_device_certificate_event(&keys, &cert, created_at).unwrap();
        assert_eq!(cert_ev.kind, 30078);
        verify_nostr_event(&cert_ev).unwrap();

        let rev = RevokeDevicePayload {
            action: "revoke_device".to_string(),
            device_id: "dev-lost".to_string(),
            reason: Some("lost laptop".to_string()),
            revoked_at: created_at + 10,
        };
        let rev_ev = build_revoke_device_event(&keys, &rev, created_at + 10).unwrap();
        assert_eq!(rev_ev.kind, 30078);
        verify_nostr_event(&rev_ev).unwrap();

        // Tampering with content invalidates ID and signature
        let mut tampered = cert_ev.clone();
        tampered.content.push(' ');
        assert!(verify_nostr_event(&tampered).is_err());
    }

    #[test]
    fn test_nostr_mailbox_wrap_unwrap_and_sovereignty_guard() {
        // Default config MUST have enabled = false and relays = [] (zero network activity)
        let default_cfg = NostrSyncConfig::default();
        assert!(!default_cfg.enabled);
        assert!(default_cfg.relays.is_empty());
        assert!(default_cfg.pubkey_hex.is_none());
        assert!(!default_cfg.is_active());
        assert_eq!(
            default_cfg.dispatch_plan().unwrap(),
            NostrDispatchPlan::Disabled
        );

        // Even with enabled = true, empty relays keeps dispatch disabled (zero leakage)
        let no_relays_cfg = NostrSyncConfig {
            enabled: true,
            relays: Vec::new(),
            pubkey_hex: Some("ab".repeat(32)),
        };
        assert!(!no_relays_cfg.is_active());
        assert_eq!(
            no_relays_cfg.dispatch_plan().unwrap(),
            NostrDispatchPlan::Disabled
        );

        let nostr_keys = NostrKeypair::generate().unwrap();
        let recipient_secret = StaticSecret::random();
        let recipient_pub = PublicKey::from(&recipient_secret);
        let wrong_secret = StaticSecret::random();

        let delta = br#"{"crdt":"memory_delta","items":[{"id":"m1","text":"secret-delta"}]}"#;
        let mailbox_ev = wrap_mailbox_event(
            &nostr_keys,
            "sender-device-abc",
            &recipient_pub,
            delta,
            1_760_000_500,
        )
        .unwrap();
        assert_eq!(mailbox_ev.kind, 30078);
        assert!(!mailbox_ev.content.contains("secret-delta"));
        assert!(plan_relay_publish(&default_cfg, &mailbox_ev)
            .unwrap()
            .is_empty());

        let active_cfg = NostrSyncConfig {
            enabled: true,
            relays: vec!["wss://relay.example.com".to_string()],
            pubkey_hex: Some(nostr_keys.pubkey_hex()),
        };
        assert_eq!(
            plan_relay_publish(&active_cfg, &mailbox_ev).unwrap(),
            vec!["wss://relay.example.com".to_string()]
        );

        let delivered = unwrap_mailbox_event(&mailbox_ev, &recipient_secret).unwrap();
        assert_eq!(delivered.payload, delta);
        assert_eq!(delivered.sender_device_id, "sender-device-abc");
        assert_eq!(delivered.sender_nostr_pubkey, nostr_keys.pubkey_hex());

        // Wrong recipient key or tampered event rejected
        assert!(unwrap_mailbox_event(&mailbox_ev, &wrong_secret).is_err());
        let mut tampered_ev = mailbox_ev.clone();
        tampered_ev.created_at += 1;
        assert!(unwrap_mailbox_event(&tampered_ev, &recipient_secret).is_err());
    }

    #[tokio::test]
    async fn test_sprint4_nostr_websocket_publish_and_mailbox_roundtrip() {
        use futures_util::{SinkExt, StreamExt};
        use std::sync::Arc;
        use tokio::net::TcpListener;
        use tokio::sync::Mutex;
        use tokio_tungstenite::tungstenite::Message;

        // 1. Default disabled config performs zero network calls.
        let nostr_keys = NostrKeypair::generate().unwrap();
        let recipient_secret = StaticSecret::random();
        let recipient_pub = PublicKey::from(&recipient_secret);
        let delta =
            br#"{"upserts":[{"id":"s4-nostr-1","content":"hello-over-ws"}],"tombstones":[]}"#;
        let ev = wrap_mailbox_event(
            &nostr_keys,
            "dev-sender-ws",
            &recipient_pub,
            delta,
            chrono::Utc::now().timestamp(),
        )
        .unwrap();

        let disabled = NostrSyncConfig::default();
        assert_eq!(
            publish_event_to_relays(&disabled, &ev, std::time::Duration::from_secs(2))
                .await
                .unwrap(),
            0
        );
        assert!(fetch_mailbox_events_from_relays(
            &disabled,
            None,
            None,
            10,
            std::time::Duration::from_secs(2)
        )
        .await
        .unwrap()
        .is_empty());

        // 2. Spin up a real local NIP-01 WebSocket mock relay.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let stored: Arc<Mutex<Vec<NostrEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let stored_srv = Arc::clone(&stored);

        let relay_task = tokio::spawn(async move {
            for _ in 0..2 {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let store = Arc::clone(&stored_srv);
                tokio::spawn(async move {
                    let mut ws = tokio_tungstenite::accept_async(stream).await.unwrap();
                    while let Some(Ok(msg)) = ws.next().await {
                        if let Message::Text(txt) = msg {
                            let arr: Vec<serde_json::Value> = serde_json::from_str(&txt).unwrap();
                            match arr[0].as_str().unwrap_or("") {
                                "EVENT" => {
                                    let event: NostrEvent =
                                        serde_json::from_value(arr[1].clone()).unwrap();
                                    let id = event.id.clone();
                                    store.lock().await.push(event);
                                    let ok = serde_json::json!(["OK", id, true, ""]).to_string();
                                    let _ = ws.send(Message::Text(ok)).await;
                                }
                                "REQ" => {
                                    let sub_id = arr[1].as_str().unwrap().to_string();
                                    let events = store.lock().await.clone();
                                    for e in events {
                                        let frame =
                                            serde_json::json!(["EVENT", sub_id, e]).to_string();
                                        let _ = ws.send(Message::Text(frame)).await;
                                    }
                                    let eose = serde_json::json!(["EOSE", sub_id]).to_string();
                                    let _ = ws.send(Message::Text(eose)).await;
                                }
                                "CLOSE" => break,
                                _ => {}
                            }
                        }
                    }
                });
            }
        });

        let active = NostrSyncConfig {
            enabled: true,
            relays: vec![format!("ws://{addr}")],
            pubkey_hex: Some(nostr_keys.pubkey_hex()),
        };

        let published = publish_event_to_relays(&active, &ev, std::time::Duration::from_secs(3))
            .await
            .unwrap();
        assert_eq!(published, 1, "mock relay must accept NIP-01 EVENT");

        let fetched = fetch_mailbox_events_from_relays(
            &active,
            None,
            None,
            10,
            std::time::Duration::from_secs(3),
        )
        .await
        .unwrap();
        assert_eq!(fetched.len(), 1);
        assert_eq!(fetched[0].id, ev.id);

        let delivered = unwrap_mailbox_event(&fetched[0], &recipient_secret).unwrap();
        assert_eq!(delivered.sender_device_id, "dev-sender-ws");
        assert_eq!(delivered.payload, delta);

        relay_task.abort();
    }
}
