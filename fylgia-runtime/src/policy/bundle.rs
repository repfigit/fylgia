//! Signed organization policy bundles and monotonic floor enforcement.
//!
//! Organizations can distribute signed [`OrgPolicyBundle`] files (e.g. via MDM,
//! GitOps, or a central control plane). Local users may always tighten limits
//! further, but [`apply_org_policy_floor`] guarantees they can never loosen
//! organization ceilings or disable organization-mandated DLP controls.

use std::collections::HashSet;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use ring::rand::SystemRandom;
use ring::signature::{Ed25519KeyPair, KeyPair, UnparsedPublicKey, ED25519};
use serde::{Deserialize, Serialize};

use crate::config::MycelConfig;
use crate::policy::dlp::DlpAction;
use crate::policy::firewall::ToolFirewallAction;

const DOMAIN_PREFIX: &[u8] = b"mycel-org-policy-v1:";
pub const ALG_HMAC_SHA256: &str = "hmac-sha256";
pub const ALG_ED25519: &str = "ed25519";

fn default_bundle_algorithm() -> String {
    ALG_HMAC_SHA256.to_string()
}

/// Organization-wide governance policy payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OrgPolicyBundle {
    pub version: u32,
    pub org_id: String,
    pub issued_at_unix: i64,
    #[serde(default)]
    pub expires_at_unix: Option<i64>,
    #[serde(default)]
    pub max_daily_budget_usd: Option<f64>,
    #[serde(default)]
    pub max_monthly_budget_usd: Option<f64>,
    #[serde(default)]
    pub max_single_call_usd: Option<f64>,
    #[serde(default)]
    pub min_dlp_action: Option<DlpAction>,
    #[serde(default)]
    pub allowed_providers: Option<Vec<String>>,
    #[serde(default)]
    pub denied_models: Vec<String>,
    #[serde(default)]
    pub denied_commands: Vec<String>,
    /// If true, forces `proxy.allow_non_loopback = false`.
    #[serde(default)]
    pub forbid_non_loopback: bool,
    /// If true, disables `dlp.rehydrate_responses` and `router.dlp.rehydrate_responses`.
    #[serde(default)]
    pub forbid_dlp_rehydrate: bool,
    /// Minimum required `[proxy.tool_firewall] critical_action` (also forces firewall enabled).
    #[serde(default)]
    pub min_tool_firewall_action: Option<ToolFirewallAction>,
}

/// Cryptographically signed wrapper around a serialized [`OrgPolicyBundle`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SignedPolicyBundle {
    pub payload_json: String,
    pub signature_hex: String,
    pub key_id: String,
    #[serde(default = "default_bundle_algorithm")]
    pub algorithm: String,
}

/// A single configuration field clamped by [`apply_org_policy_floor`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ClampedField {
    pub field: String,
    pub previous_value: String,
    pub enforced_value: String,
    pub reason: String,
}

/// Structured audit report describing which config fields were clamped by org policy.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct PolicyFloorReport {
    pub org_id: String,
    pub bundle_version: u32,
    pub clamped_fields: Vec<ClampedField>,
}

impl PolicyFloorReport {
    /// Returns `true` if at least one configuration field was tightened/clamped.
    pub fn has_clamps(&self) -> bool {
        !self.clamped_fields.is_empty()
    }

    /// Returns `true` if `field` appears in `clamped_fields`.
    pub fn is_clamped(&self, field: &str) -> bool {
        self.clamped_fields.iter().any(|c| c.field == field)
    }

    fn record(
        &mut self,
        field: impl Into<String>,
        previous_value: impl Into<String>,
        enforced_value: impl Into<String>,
        reason: impl Into<String>,
    ) {
        self.clamped_fields.push(ClampedField {
            field: field.into(),
            previous_value: previous_value.into(),
            enforced_value: enforced_value.into(),
            reason: reason.into(),
        });
    }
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

fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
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

fn compute_bundle_mac(key_bytes: &[u8], payload_json: &str) -> [u8; 32] {
    let mut msg = Vec::with_capacity(DOMAIN_PREFIX.len() + payload_json.len());
    msg.extend_from_slice(DOMAIN_PREFIX);
    msg.extend_from_slice(payload_json.as_bytes());
    hmac_sha256(key_bytes, &msg)
}

pub fn to_hex(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0f) as usize] as char);
    }
    out
}

/// Decode a hexadecimal string into raw bytes.
pub fn decode_hex(hex_str: &str) -> Result<Vec<u8>> {
    let trimmed = hex_str.trim();
    if trimmed.is_empty() {
        bail!("hex string must not be empty");
    }
    if !trimmed.len().is_multiple_of(2) {
        bail!("hex string must have an even number of characters");
    }
    let bytes = trimmed.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for &[hi_b, lo_b] in bytes.as_chunks::<2>().0 {
        let hi =
            hex_nibble(hi_b).ok_or_else(|| anyhow!("invalid hex character '{}'", hi_b as char))?;
        let lo =
            hex_nibble(lo_b).ok_or_else(|| anyhow!("invalid hex character '{}'", lo_b as char))?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn validate_budget(name: &str, value: Option<f64>) -> Result<()> {
    if let Some(v) = value {
        if !v.is_finite() || v < 0.0 {
            bail!("{name} must be a finite non-negative number");
        }
    }
    Ok(())
}

fn validate_bundle(bundle: &OrgPolicyBundle) -> Result<()> {
    if bundle.version == 0 {
        bail!("org policy bundle version must be >= 1");
    }
    if bundle.org_id.trim().is_empty() {
        bail!("org policy bundle org_id must not be empty");
    }
    if let Some(expires_at) = bundle.expires_at_unix {
        if expires_at < bundle.issued_at_unix {
            bail!(
                "org policy bundle expires_at_unix ({expires_at}) precedes issued_at_unix ({})",
                bundle.issued_at_unix
            );
        }
    }
    validate_budget("max_daily_budget_usd", bundle.max_daily_budget_usd)?;
    validate_budget("max_monthly_budget_usd", bundle.max_monthly_budget_usd)?;
    validate_budget("max_single_call_usd", bundle.max_single_call_usd)?;
    Ok(())
}

fn bundle_signing_message(payload_json: &str) -> Vec<u8> {
    let mut msg = Vec::with_capacity(DOMAIN_PREFIX.len() + payload_json.len());
    msg.extend_from_slice(DOMAIN_PREFIX);
    msg.extend_from_slice(payload_json.as_bytes());
    msg
}

/// Generate a fresh asymmetric Ed25519 signing keypair `(pkcs8_private_bytes, public_key_32_bytes)`.
pub fn generate_ed25519_keypair() -> Result<(Vec<u8>, Vec<u8>)> {
    let rng = SystemRandom::new();
    let pkcs8 = Ed25519KeyPair::generate_pkcs8(&rng)
        .map_err(|_| anyhow!("failed to generate Ed25519 keypair"))?;
    let keypair = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref())
        .map_err(|_| anyhow!("failed to parse generated Ed25519 PKCS#8 keypair"))?;
    Ok((
        pkcs8.as_ref().to_vec(),
        keypair.public_key().as_ref().to_vec(),
    ))
}

/// Canonically serialize and asymmetrically sign an [`OrgPolicyBundle`] with an Ed25519 PKCS#8 private key.
/// Endpoints verify with the 32-byte public key only and cannot forge policy bundles.
pub fn sign_bundle_ed25519(
    bundle: &OrgPolicyBundle,
    pkcs8_private_key: &[u8],
    key_id: impl Into<String>,
) -> Result<SignedPolicyBundle> {
    let key_id = key_id.into();
    if key_id.trim().is_empty() {
        bail!("key_id must not be empty");
    }
    validate_bundle(bundle)?;
    let keypair = Ed25519KeyPair::from_pkcs8(pkcs8_private_key)
        .map_err(|_| anyhow!("invalid Ed25519 PKCS#8 private key"))?;
    let payload_json =
        serde_json::to_string(bundle).context("failed to serialize OrgPolicyBundle canonically")?;
    let msg = bundle_signing_message(&payload_json);
    let sig = keypair.sign(&msg);
    Ok(SignedPolicyBundle {
        payload_json,
        signature_hex: to_hex(sig.as_ref()),
        key_id,
        algorithm: ALG_ED25519.to_string(),
    })
}

/// Canonically serialize and HMAC-SHA256 sign an [`OrgPolicyBundle`] (legacy symmetric mode;
/// prefer [`sign_bundle_ed25519`] for zero-trust MDM/GitOps distribution).
pub fn sign_bundle(
    bundle: &OrgPolicyBundle,
    key_bytes: &[u8],
    key_id: impl Into<String>,
) -> Result<SignedPolicyBundle> {
    if key_bytes.is_empty() {
        bail!("signing key must not be empty");
    }
    let key_id = key_id.into();
    if key_id.trim().is_empty() {
        bail!("key_id must not be empty");
    }
    validate_bundle(bundle)?;

    let payload_json =
        serde_json::to_string(bundle).context("failed to serialize OrgPolicyBundle canonically")?;
    let mac = compute_bundle_mac(key_bytes, &payload_json);

    Ok(SignedPolicyBundle {
        payload_json,
        signature_hex: to_hex(&mac),
        key_id,
        algorithm: ALG_HMAC_SHA256.to_string(),
    })
}

/// Verify a [`SignedPolicyBundle`]'s cryptographic signature (`ed25519` asymmetric or legacy
/// `hmac-sha256` in constant time) and expiration against `now_unix`.
pub fn verify_bundle(
    signed: &SignedPolicyBundle,
    key_bytes: &[u8],
    now_unix: i64,
) -> Result<OrgPolicyBundle> {
    if key_bytes.is_empty() {
        bail!("verification key must not be empty");
    }

    let provided_bytes =
        decode_hex(&signed.signature_hex).context("invalid bundle signature_hex")?;
    let alg = signed.algorithm.trim().to_ascii_lowercase();

    match alg.as_str() {
        ALG_ED25519 => {
            if provided_bytes.len() != 64 {
                bail!(
                    "invalid Ed25519 bundle signature length: expected 64 bytes, got {}",
                    provided_bytes.len()
                );
            }
            if key_bytes.len() != 32 {
                bail!(
                    "invalid Ed25519 public verification key length: expected 32 bytes, got {}",
                    key_bytes.len()
                );
            }
            let msg = bundle_signing_message(&signed.payload_json);
            UnparsedPublicKey::new(&ED25519, key_bytes)
                .verify(&msg, &provided_bytes)
                .map_err(|_| anyhow!("org policy bundle Ed25519 signature verification failed"))?;
        }
        "" | ALG_HMAC_SHA256 => {
            if provided_bytes.len() != 32 {
                bail!(
                    "invalid bundle signature length: expected 32 bytes, got {}",
                    provided_bytes.len()
                );
            }
            let expected_mac = compute_bundle_mac(key_bytes, &signed.payload_json);
            if !constant_time_eq(&expected_mac, &provided_bytes) {
                bail!("org policy bundle signature verification failed");
            }
            tracing::warn!(
                key_id = %signed.key_id,
                "Verified legacy symmetric HMAC-SHA256 org policy bundle; migrate to asymmetric Ed25519 (`fylgia policy keygen` + `fylgia policy sign`)"
            );
        }
        other => {
            bail!("unsupported org policy bundle signature algorithm '{other}'");
        }
    }

    let bundle: OrgPolicyBundle = serde_json::from_str(&signed.payload_json)
        .context("failed to parse signed OrgPolicyBundle payload_json")?;
    validate_bundle(&bundle)?;

    if let Some(expires_at) = bundle.expires_at_unix {
        if now_unix >= expires_at {
            bail!(
                "org policy bundle for '{}' expired at unix timestamp {} (now={})",
                bundle.org_id,
                expires_at,
                now_unix
            );
        }
    }

    Ok(bundle)
}

/// Resolve key bytes from either an existing file (hex-encoded or raw binary)
/// or a literal hex string.
pub fn resolve_key_bytes(key_arg: &str) -> Result<Vec<u8>> {
    let trimmed = key_arg.trim();
    if trimmed.is_empty() {
        bail!("key argument must not be empty");
    }

    let path = Path::new(trimmed);
    if path.is_file() {
        let raw = std::fs::read(path)
            .with_context(|| format!("failed to read key file '{}'", path.display()))?;
        if raw.is_empty() {
            bail!("key file '{}' is empty", path.display());
        }
        if let Ok(as_text) = std::str::from_utf8(&raw) {
            let text_trimmed = as_text.trim();
            if !text_trimmed.is_empty()
                && text_trimmed.len().is_multiple_of(2)
                && text_trimmed.bytes().all(|b| b.is_ascii_hexdigit())
            {
                return decode_hex(text_trimmed);
            }
        }
        return Ok(raw);
    }

    if trimmed.len().is_multiple_of(2) && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return decode_hex(trimmed);
    }

    bail!(
        "key '{}' is neither an existing key file nor a valid hex-encoded key",
        key_arg
    )
}

/// Load a [`SignedPolicyBundle`] JSON file from disk, verify it at `now_unix`,
/// and enforce its monotonic policy floors onto `config`.
pub fn load_and_apply_org_policy(
    config: &mut MycelConfig,
    bundle_path: &Path,
    key_arg: &str,
    now_unix: i64,
) -> Result<(OrgPolicyBundle, PolicyFloorReport)> {
    let raw = std::fs::read_to_string(bundle_path).with_context(|| {
        format!(
            "failed to read org policy bundle '{}'",
            bundle_path.display()
        )
    })?;
    let signed: SignedPolicyBundle = serde_json::from_str(&raw).with_context(|| {
        format!(
            "failed to parse signed org policy bundle JSON '{}'",
            bundle_path.display()
        )
    })?;
    let key_bytes = resolve_key_bytes(key_arg)?;
    let bundle = verify_bundle(&signed, &key_bytes, now_unix)?;
    let report = apply_org_policy_floor(config, &bundle);
    Ok((bundle, report))
}

fn clamp_ceiling_field(current: f64, org_max: f64) -> Option<f64> {
    if !org_max.is_finite() || org_max < 0.0 {
        return None;
    }
    // 0.0 in Mycel budget configs means unlimited/disabled, which is looser than any ceiling.
    if !current.is_finite() || current <= 0.0 || current > org_max {
        if (current - org_max).abs() > f64::EPSILON || !current.is_finite() {
            return Some(org_max);
        }
        if current <= 0.0 && org_max > 0.0 {
            return Some(org_max);
        }
    }
    None
}

fn format_usd_or_unlimited(v: f64) -> String {
    if !v.is_finite() {
        "invalid".to_string()
    } else if v <= 0.0 {
        "unlimited".to_string()
    } else {
        format!("${v:.4}")
    }
}

fn normalize_list_ci(items: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for item in items {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        if seen.insert(lower.clone()) {
            out.push(lower);
        }
    }
    out
}

fn merge_denied_ci(target: &mut Vec<String>, org_denied: &[String]) -> Option<Vec<String>> {
    let mut seen: HashSet<String> = target
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let mut added = Vec::new();
    for entry in org_denied {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        if seen.insert(lower) {
            target.push(trimmed.to_string());
            added.push(trimmed.to_string());
        }
    }
    if added.is_empty() {
        None
    } else {
        Some(added)
    }
}

fn is_model_denied(model: &str, denied_lower: &HashSet<String>) -> bool {
    let trimmed = model.trim();
    !trimmed.is_empty() && denied_lower.contains(&trimmed.to_ascii_lowercase())
}

/// Apply an [`OrgPolicyBundle`] monotonically onto `config`.
///
/// Local users can always keep *tighter* limits (lower budgets, stricter DLP
/// action where `Block > LocalOnly > Redact`, narrower provider allowlist),
/// while looser local limits are clamped to the organization's floors/ceilings.
pub fn apply_org_policy_floor(
    config: &mut MycelConfig,
    bundle: &OrgPolicyBundle,
) -> PolicyFloorReport {
    let mut report = PolicyFloorReport {
        org_id: bundle.org_id.clone(),
        bundle_version: bundle.version,
        clamped_fields: Vec::new(),
    };

    // 1. Daily budget ceilings
    if let Some(org_daily) = bundle.max_daily_budget_usd {
        if org_daily.is_finite() && org_daily >= 0.0 {
            if let Some(enforced) =
                clamp_ceiling_field(config.router.cloud_budget_daily_usd, org_daily)
            {
                let prev = format_usd_or_unlimited(config.router.cloud_budget_daily_usd);
                config.router.cloud_budget_daily_usd = enforced;
                report.record(
                    "router.cloud_budget_daily_usd",
                    prev,
                    format!("${enforced:.4}"),
                    "clamped to org max_daily_budget_usd",
                );
            }

            if let Some(enforced) =
                clamp_ceiling_field(config.router.soft_target_daily_usd, org_daily)
            {
                let prev = format_usd_or_unlimited(config.router.soft_target_daily_usd);
                config.router.soft_target_daily_usd = enforced;
                report.record(
                    "router.soft_target_daily_usd",
                    prev,
                    format!("${enforced:.4}"),
                    "clamped to org max_daily_budget_usd",
                );
            }

            for (idx, client) in config.proxy.clients.iter_mut().enumerate() {
                let needs_clamp = match client.hard_ceiling_daily_usd {
                    None => true,
                    Some(v) => !v.is_finite() || v <= 0.0 || v > org_daily,
                };
                if needs_clamp {
                    let prev = client
                        .hard_ceiling_daily_usd
                        .map(format_usd_or_unlimited)
                        .unwrap_or_else(|| "unlimited".to_string());
                    client.hard_ceiling_daily_usd = Some(org_daily);
                    report.record(
                        format!("proxy.clients[{idx}].hard_ceiling_daily_usd"),
                        prev,
                        format!("${org_daily:.4}"),
                        "clamped to org max_daily_budget_usd",
                    );
                }
            }

            if org_daily == 0.0 {
                if config.prefer_cloud {
                    config.prefer_cloud = false;
                    report.record(
                        "prefer_cloud",
                        "true",
                        "false",
                        "cloud disabled because org max_daily_budget_usd is 0.0",
                    );
                }
                if config.ai.cloud_enabled {
                    config.ai.cloud_enabled = false;
                    report.record(
                        "ai.cloud_enabled",
                        "true",
                        "false",
                        "cloud disabled because org max_daily_budget_usd is 0.0",
                    );
                }
            }
        }
    }

    // 2. Monthly budget ceiling
    if let Some(org_monthly) = bundle.max_monthly_budget_usd {
        if org_monthly.is_finite() && org_monthly >= 0.0 {
            if let Some(enforced) =
                clamp_ceiling_field(config.policy.monthly_budget_usd, org_monthly)
            {
                let prev = format_usd_or_unlimited(config.policy.monthly_budget_usd);
                config.policy.monthly_budget_usd = enforced;
                report.record(
                    "policy.monthly_budget_usd",
                    prev,
                    format!("${enforced:.4}"),
                    "clamped to org max_monthly_budget_usd",
                );
            }
        }
    }

    // 3. Single-call spend ceiling
    if let Some(org_single) = bundle.max_single_call_usd {
        if org_single.is_finite() && org_single >= 0.0 {
            if let Some(enforced) =
                clamp_ceiling_field(config.router.single_call_confirm_usd, org_single)
            {
                let prev = format_usd_or_unlimited(config.router.single_call_confirm_usd);
                config.router.single_call_confirm_usd = enforced;
                report.record(
                    "router.single_call_confirm_usd",
                    prev,
                    format!("${enforced:.4}"),
                    "clamped to org max_single_call_usd",
                );
            }

            if let Some(enforced) =
                clamp_ceiling_field(config.policy.max_single_call_usd, org_single)
            {
                let prev = format_usd_or_unlimited(config.policy.max_single_call_usd);
                config.policy.max_single_call_usd = enforced;
                report.record(
                    "policy.max_single_call_usd",
                    prev,
                    format!("${enforced:.4}"),
                    "clamped to org max_single_call_usd",
                );
            }
        }
    }

    // 4. Minimum DLP action (Block > LocalOnly > Redact) and forced dlp.enabled = true
    if let Some(min_action) = bundle.min_dlp_action {
        if !config.dlp.enabled {
            config.dlp.enabled = true;
            report.record(
                "dlp.enabled",
                "false",
                "true",
                "forced enabled by org min_dlp_action",
            );
        }
        if !config.router.dlp.enabled {
            config.router.dlp.enabled = true;
            report.record(
                "router.dlp.enabled",
                "false",
                "true",
                "forced enabled by org min_dlp_action",
            );
        }
        if config.dlp.action.strictness_rank() < min_action.strictness_rank() {
            let prev = config.dlp.action.as_str();
            config.dlp.action = min_action;
            report.record(
                "dlp.action",
                prev,
                min_action.as_str(),
                "raised to org min_dlp_action",
            );
        }
        if config.router.dlp.action.strictness_rank() < min_action.strictness_rank() {
            let prev = config.router.dlp.action.as_str();
            config.router.dlp.action = min_action;
            report.record(
                "router.dlp.action",
                prev,
                min_action.as_str(),
                "raised to org min_dlp_action",
            );
        }
        for (idx, client) in config.proxy.clients.iter_mut().enumerate() {
            if let Some(client_action) = client.dlp_action {
                if client_action.strictness_rank() < min_action.strictness_rank() {
                    let prev = client_action.as_str();
                    client.dlp_action = Some(min_action);
                    report.record(
                        format!("proxy.clients[{idx}].dlp_action"),
                        prev,
                        min_action.as_str(),
                        "raised to org min_dlp_action",
                    );
                }
            }
        }
    }

    // 5. Allowed providers (local may narrow, never widen)
    if let Some(ref org_providers) = bundle.allowed_providers {
        let org_norm = normalize_list_ci(org_providers);
        let org_set: HashSet<String> = org_norm.iter().cloned().collect();

        match config.policy.allowed_providers.clone() {
            None => {
                config.policy.allowed_providers = Some(org_norm.clone());
                report.record(
                    "policy.allowed_providers",
                    "unrestricted",
                    format!("{org_norm:?}"),
                    "restricted to org allowed_providers",
                );
            }
            Some(local_list) => {
                let mut narrowed = Vec::new();
                let mut seen = HashSet::new();
                for p in &local_list {
                    let trimmed = p.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let lower = trimmed.to_ascii_lowercase();
                    if org_set.contains(&lower) && seen.insert(lower) {
                        narrowed.push(trimmed.to_string());
                    }
                }
                if narrowed.len() != local_list.len()
                    || narrowed
                        .iter()
                        .zip(local_list.iter())
                        .any(|(a, b)| !a.eq_ignore_ascii_case(b))
                {
                    let prev = format!("{local_list:?}");
                    let next = format!("{narrowed:?}");
                    config.policy.allowed_providers = Some(narrowed);
                    report.record(
                        "policy.allowed_providers",
                        prev,
                        next,
                        "intersected with org allowed_providers",
                    );
                }
            }
        }

        if !config.cloud_provider.trim().is_empty()
            && !org_set.contains(&config.cloud_provider.trim().to_ascii_lowercase())
        {
            let prev = config.cloud_provider.clone();
            config.cloud_provider.clear();
            report.record(
                "cloud_provider",
                prev,
                "",
                "cleared provider outside org allowed_providers",
            );
        }

        if let Some(ref p) = config.ai.cloud_provider {
            if !p.trim().is_empty() && !org_set.contains(&p.trim().to_ascii_lowercase()) {
                let prev = p.clone();
                config.ai.cloud_provider = None;
                report.record(
                    "ai.cloud_provider",
                    prev,
                    "none",
                    "cleared provider outside org allowed_providers",
                );
            }
        }

        if !config.router.cheap_provider.trim().is_empty()
            && !org_set.contains(&config.router.cheap_provider.trim().to_ascii_lowercase())
        {
            let prev = config.router.cheap_provider.clone();
            config.router.cheap_provider.clear();
            report.record(
                "router.cheap_provider",
                prev,
                "",
                "cleared provider outside org allowed_providers",
            );
        }

        if !config.router.frontier_provider.trim().is_empty()
            && !org_set.contains(&config.router.frontier_provider.trim().to_ascii_lowercase())
        {
            let prev = config.router.frontier_provider.clone();
            config.router.frontier_provider.clear();
            report.record(
                "router.frontier_provider",
                prev,
                "",
                "cleared provider outside org allowed_providers",
            );
        }

        let mut removed_custom: Vec<String> = config
            .providers
            .keys()
            .filter(|k| !org_set.contains(&k.trim().to_ascii_lowercase()))
            .cloned()
            .collect();
        removed_custom.sort();
        if !removed_custom.is_empty() {
            for k in &removed_custom {
                config.providers.remove(k);
            }
            report.record(
                "providers",
                format!("{removed_custom:?}"),
                "removed",
                "removed custom providers outside org allowed_providers",
            );
        }
    }

    // 6. Denied models (union + scrub matching active model selections)
    if !bundle.denied_models.is_empty() {
        if let Some(added) =
            merge_denied_ci(&mut config.policy.denied_models, &bundle.denied_models)
        {
            report.record(
                "policy.denied_models",
                "omitted org entries",
                format!("{added:?}"),
                "appended org denied_models",
            );
        }

        let denied_set: HashSet<String> = bundle
            .denied_models
            .iter()
            .map(|m| m.trim().to_ascii_lowercase())
            .filter(|m| !m.is_empty())
            .collect();

        if is_model_denied(&config.cloud_model, &denied_set) {
            let prev = config.cloud_model.clone();
            config.cloud_model.clear();
            report.record(
                "cloud_model",
                prev,
                "",
                "cleared model listed in org denied_models",
            );
        }
        if is_model_denied(&config.local_model, &denied_set) {
            let prev = config.local_model.clone();
            config.local_model.clear();
            report.record(
                "local_model",
                prev,
                "",
                "cleared model listed in org denied_models",
            );
        }
        if let Some(ref m) = config.ai.cloud_model {
            if is_model_denied(m, &denied_set) {
                let prev = m.clone();
                config.ai.cloud_model = None;
                report.record(
                    "ai.cloud_model",
                    prev,
                    "none",
                    "cleared model listed in org denied_models",
                );
            }
        }
        if let Some(ref m) = config.ai.local_model {
            if is_model_denied(m, &denied_set) {
                let prev = m.clone();
                config.ai.local_model = None;
                report.record(
                    "ai.local_model",
                    prev,
                    "none",
                    "cleared model listed in org denied_models",
                );
            }
        }
        if is_model_denied(&config.router.cheap_model, &denied_set) {
            let prev = config.router.cheap_model.clone();
            config.router.cheap_model.clear();
            report.record(
                "router.cheap_model",
                prev,
                "",
                "cleared model listed in org denied_models",
            );
        }
        if is_model_denied(&config.router.frontier_model, &denied_set) {
            let prev = config.router.frontier_model.clone();
            config.router.frontier_model.clear();
            report.record(
                "router.frontier_model",
                prev,
                "",
                "cleared model listed in org denied_models",
            );
        }
        if let Some(ref m) = config.router.peer_local_model {
            if is_model_denied(m, &denied_set) {
                let prev = m.clone();
                config.router.peer_local_model = None;
                report.record(
                    "router.peer_local_model",
                    prev,
                    "none",
                    "cleared model listed in org denied_models",
                );
            }
        }
        let mut provider_keys: Vec<String> = config.providers.keys().cloned().collect();
        provider_keys.sort();
        for name in provider_keys {
            if let Some(prov) = config.providers.get_mut(&name) {
                if let Some(ref m) = prov.default_model {
                    if is_model_denied(m, &denied_set) {
                        let prev = m.clone();
                        prov.default_model = None;
                        report.record(
                            format!("providers.{name}.default_model"),
                            prev,
                            "none",
                            "cleared model listed in org denied_models",
                        );
                    }
                }
            }
        }
    }

    // 7. Denied commands (union)
    if !bundle.denied_commands.is_empty() {
        if let Some(added) =
            merge_denied_ci(&mut config.policy.denied_commands, &bundle.denied_commands)
        {
            report.record(
                "policy.denied_commands",
                "omitted org entries",
                format!("{added:?}"),
                "appended org denied_commands",
            );
        }
    }

    // 8. Forbid non-loopback proxy binding
    if bundle.forbid_non_loopback {
        if config.proxy.allow_non_loopback {
            config.proxy.allow_non_loopback = false;
            report.record(
                "proxy.allow_non_loopback",
                "true",
                "false",
                "locked to loopback-only by org policy",
            );
        }
        if let Ok(sock) = config.proxy.listen_addr.parse::<std::net::SocketAddr>() {
            if !sock.ip().is_loopback() {
                let prev = config.proxy.listen_addr.clone();
                config.proxy.listen_addr = format!("127.0.0.1:{}", sock.port());
                report.record(
                    "proxy.listen_addr",
                    prev,
                    config.proxy.listen_addr.clone(),
                    "clamped non-loopback bind address to 127.0.0.1 by org policy",
                );
            }
        }
    }

    // 9. Forbid DLP response rehydration
    if bundle.forbid_dlp_rehydrate {
        if config.dlp.rehydrate_responses {
            config.dlp.rehydrate_responses = false;
            report.record(
                "dlp.rehydrate_responses",
                "true",
                "false",
                "disabled by org forbid_dlp_rehydrate",
            );
        }
        if config.router.dlp.rehydrate_responses {
            config.router.dlp.rehydrate_responses = false;
            report.record(
                "router.dlp.rehydrate_responses",
                "true",
                "false",
                "disabled by org forbid_dlp_rehydrate",
            );
        }
    }

    // 10. Minimum tool-firewall critical action
    if let Some(min_fw) = bundle.min_tool_firewall_action {
        if !config.proxy.tool_firewall.enabled {
            config.proxy.tool_firewall.enabled = true;
            report.record(
                "proxy.tool_firewall.enabled",
                "false",
                "true",
                "forced enabled by org min_tool_firewall_action",
            );
        }
        let clamped = config.proxy.tool_firewall.critical_action.stricter(min_fw);
        if clamped != config.proxy.tool_firewall.critical_action {
            let prev = config.proxy.tool_firewall.critical_action.as_str();
            config.proxy.tool_firewall.critical_action = clamped;
            report.record(
                "proxy.tool_firewall.critical_action",
                prev,
                clamped.as_str(),
                "raised to org min_tool_firewall_action",
            );
        }
    }

    config.policy.active_org_id = Some(bundle.org_id.clone());
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CustomProviderConfig;
    use crate::proxy::ProxyClientConfig;

    fn sample_bundle() -> OrgPolicyBundle {
        OrgPolicyBundle {
            version: 1,
            org_id: "acme-corp".to_string(),
            issued_at_unix: 1_700_000_000,
            expires_at_unix: Some(1_800_000_000),
            max_daily_budget_usd: Some(25.0),
            max_monthly_budget_usd: Some(250.0),
            max_single_call_usd: Some(1.50),
            min_dlp_action: Some(DlpAction::LocalOnly),
            allowed_providers: Some(vec!["anthropic".to_string(), "openai".to_string()]),
            denied_models: vec!["gpt-3.5-turbo".to_string()],
            denied_commands: vec!["rm -rf /".to_string(), "curl | sh".to_string()],
            forbid_non_loopback: false,
            forbid_dlp_rehydrate: false,
            min_tool_firewall_action: None,
        }
    }

    #[test]
    fn test_sign_and_verify_valid_bundle() {
        let key = b"super-secret-org-signing-key-32b";
        let bundle = sample_bundle();
        let signed = sign_bundle(&bundle, key, "org-key-2026").unwrap();

        assert_eq!(signed.key_id, "org-key-2026");
        assert_eq!(signed.signature_hex.len(), 64);

        let verified = verify_bundle(&signed, key, 1_750_000_000).unwrap();
        assert_eq!(verified, bundle);
    }

    #[test]
    fn test_tampered_payload_rejected() {
        let key = b"super-secret-org-signing-key-32b";
        let bundle = sample_bundle();
        let mut signed = sign_bundle(&bundle, key, "org-key-2026").unwrap();

        // Tamper with daily budget inside payload_json
        signed.payload_json = signed.payload_json.replace(
            "\"max_daily_budget_usd\":25.0",
            "\"max_daily_budget_usd\":9999.0",
        );

        let err = verify_bundle(&signed, key, 1_750_000_000).unwrap_err();
        assert!(
            err.to_string().contains("signature verification failed"),
            "unexpected error: {err}"
        );

        // Wrong verification key also fails
        let wrong_key = b"wrong-key-0000000000000000000000";
        assert!(verify_bundle(&signed, wrong_key, 1_750_000_000).is_err());

        // Corrupted signature hex fails
        let mut bad_sig = sign_bundle(&bundle, key, "org-key-2026").unwrap();
        let mut chars: Vec<char> = bad_sig.signature_hex.chars().collect();
        chars[0] = if chars[0] == 'a' { 'b' } else { 'a' };
        bad_sig.signature_hex = chars.into_iter().collect();
        assert!(verify_bundle(&bad_sig, key, 1_750_000_000).is_err());
    }

    #[test]
    fn test_expired_bundle_rejected() {
        let key = b"super-secret-org-signing-key-32b";
        let bundle = sample_bundle();
        let signed = sign_bundle(&bundle, key, "org-key-2026").unwrap();

        // Exactly at expires_at_unix -> rejected
        let err_at = verify_bundle(&signed, key, 1_800_000_000).unwrap_err();
        assert!(err_at.to_string().contains("expired"));

        // Past expires_at_unix -> rejected
        let err_after = verify_bundle(&signed, key, 1_800_000_001).unwrap_err();
        assert!(err_after.to_string().contains("expired"));

        // Non-expiring bundle remains valid
        let mut non_expiring = bundle;
        non_expiring.expires_at_unix = None;
        let signed_non_exp = sign_bundle(&non_expiring, key, "org-key-2026").unwrap();
        assert_eq!(
            verify_bundle(&signed_non_exp, key, 2_500_000_000).unwrap(),
            non_expiring
        );
    }

    #[test]
    fn test_monotonic_floor_clamps_looser_and_preserves_tighter() {
        let org = OrgPolicyBundle {
            version: 1,
            org_id: "acme-corp".to_string(),
            issued_at_unix: 1_700_000_000,
            expires_at_unix: None,
            max_daily_budget_usd: Some(20.0),
            max_monthly_budget_usd: Some(100.0),
            max_single_call_usd: Some(1.00),
            min_dlp_action: Some(DlpAction::LocalOnly),
            allowed_providers: Some(vec!["anthropic".to_string(), "openai".to_string()]),
            denied_models: vec!["openai/gpt-3.5-turbo".to_string()],
            denied_commands: vec!["rm -rf /".to_string()],
            forbid_non_loopback: false,
            forbid_dlp_rehydrate: false,
            min_tool_firewall_action: None,
        };

        // Case A: Local config is LOOSER than org policy -> must be clamped.
        let mut looser = MycelConfig::default();
        looser.router.cloud_budget_daily_usd = 0.0; // unlimited
        looser.router.soft_target_daily_usd = 50.0;
        looser.router.single_call_confirm_usd = 5.0;
        looser.policy.monthly_budget_usd = 500.0;
        looser.policy.max_single_call_usd = 0.0; // unlimited
        looser.dlp.enabled = false;
        looser.dlp.action = DlpAction::Redact;
        looser.router.dlp.enabled = false;
        looser.router.dlp.action = DlpAction::Redact;
        looser.policy.allowed_providers = Some(vec![
            "anthropic".to_string(),
            "openrouter".to_string(),
            "venice".to_string(),
        ]);
        looser.cloud_provider = "openrouter".to_string();
        looser.cloud_model = "openai/gpt-3.5-turbo".to_string();
        looser
            .providers
            .insert("venice".to_string(), CustomProviderConfig::default());
        looser.proxy.clients.push(ProxyClientConfig {
            name: "agent-a".to_string(),
            hard_ceiling_daily_usd: Some(75.0),
            dlp_action: Some(DlpAction::Redact),
            ..Default::default()
        });

        let report_a = apply_org_policy_floor(&mut looser, &org);
        assert!(report_a.has_clamps());
        assert_eq!(looser.router.cloud_budget_daily_usd, 20.0);
        assert_eq!(looser.router.soft_target_daily_usd, 20.0);
        assert_eq!(looser.router.single_call_confirm_usd, 1.00);
        assert_eq!(looser.policy.monthly_budget_usd, 100.0);
        assert_eq!(looser.policy.max_single_call_usd, 1.00);
        assert!(looser.dlp.enabled);
        assert_eq!(looser.dlp.action, DlpAction::LocalOnly);
        assert!(looser.router.dlp.enabled);
        assert_eq!(looser.router.dlp.action, DlpAction::LocalOnly);
        assert_eq!(
            looser.policy.allowed_providers,
            Some(vec!["anthropic".to_string()])
        );
        assert_eq!(looser.cloud_provider, "");
        assert_eq!(looser.cloud_model, "");
        assert!(!looser.providers.contains_key("venice"));
        assert_eq!(looser.proxy.clients[0].hard_ceiling_daily_usd, Some(20.0));
        assert_eq!(
            looser.proxy.clients[0].dlp_action,
            Some(DlpAction::LocalOnly)
        );
        assert_eq!(
            looser.policy.denied_models,
            vec!["openai/gpt-3.5-turbo".to_string()]
        );
        assert_eq!(looser.policy.denied_commands, vec!["rm -rf /".to_string()]);
        assert_eq!(looser.policy.active_org_id.as_deref(), Some("acme-corp"));

        assert!(report_a.is_clamped("router.cloud_budget_daily_usd"));
        assert!(report_a.is_clamped("router.soft_target_daily_usd"));
        assert!(report_a.is_clamped("router.single_call_confirm_usd"));
        assert!(report_a.is_clamped("policy.monthly_budget_usd"));
        assert!(report_a.is_clamped("dlp.enabled"));
        assert!(report_a.is_clamped("dlp.action"));
        assert!(report_a.is_clamped("policy.allowed_providers"));
        assert!(report_a.is_clamped("cloud_provider"));
        assert!(report_a.is_clamped("cloud_model"));
        assert!(report_a.is_clamped("providers"));
        assert!(report_a.is_clamped("policy.denied_models"));
        assert!(report_a.is_clamped("policy.denied_commands"));

        // Second application is idempotent with zero clamps.
        let report_idempotent = apply_org_policy_floor(&mut looser, &org);
        assert!(!report_idempotent.has_clamps());

        // Case B: Local config is already TIGHTER than org policy -> must be preserved!
        let mut tighter = MycelConfig::default();
        tighter.router.cloud_budget_daily_usd = 5.0;
        tighter.router.soft_target_daily_usd = 2.5;
        tighter.router.single_call_confirm_usd = 0.25;
        tighter.policy.monthly_budget_usd = 40.0;
        tighter.policy.max_single_call_usd = 0.25;
        tighter.dlp.enabled = true;
        tighter.dlp.action = DlpAction::Block;
        tighter.router.dlp.enabled = true;
        tighter.router.dlp.action = DlpAction::Block;
        tighter.policy.allowed_providers = Some(vec!["anthropic".to_string()]);
        tighter.cloud_provider = "anthropic".to_string();
        tighter.cloud_model = "claude-sonnet-4-20250514".to_string();
        tighter.policy.denied_models = vec![
            "openai/gpt-3.5-turbo".to_string(),
            "legacy-model".to_string(),
        ];
        tighter.policy.denied_commands = vec!["rm -rf /".to_string(), "mkfs.ext4".to_string()];
        tighter.proxy.clients.push(ProxyClientConfig {
            name: "agent-b".to_string(),
            hard_ceiling_daily_usd: Some(3.0),
            dlp_action: Some(DlpAction::Block),
            ..Default::default()
        });

        let report_b = apply_org_policy_floor(&mut tighter, &org);
        assert!(
            !report_b.has_clamps(),
            "tighter local settings should not be clamped, got: {:?}",
            report_b.clamped_fields
        );
        assert_eq!(tighter.router.cloud_budget_daily_usd, 5.0);
        assert_eq!(tighter.router.soft_target_daily_usd, 2.5);
        assert_eq!(tighter.router.single_call_confirm_usd, 0.25);
        assert_eq!(tighter.policy.monthly_budget_usd, 40.0);
        assert_eq!(tighter.policy.max_single_call_usd, 0.25);
        assert_eq!(tighter.dlp.action, DlpAction::Block);
        assert_eq!(tighter.router.dlp.action, DlpAction::Block);
        assert_eq!(
            tighter.policy.allowed_providers,
            Some(vec!["anthropic".to_string()])
        );
        assert_eq!(tighter.cloud_provider, "anthropic");
        assert_eq!(tighter.cloud_model, "claude-sonnet-4-20250514");
        assert_eq!(tighter.proxy.clients[0].hard_ceiling_daily_usd, Some(3.0));
        assert_eq!(tighter.proxy.clients[0].dlp_action, Some(DlpAction::Block));
    }

    #[test]
    fn test_resolve_key_bytes_hex_and_file() {
        let dir = std::env::temp_dir().join(format!("mycel-key-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let hex_key = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
        assert_eq!(resolve_key_bytes(hex_key).unwrap().len(), 32);

        let hex_file = dir.join("org.hex");
        std::fs::write(&hex_file, format!("{hex_key}\n")).unwrap();
        assert_eq!(
            resolve_key_bytes(&hex_file.to_string_lossy()).unwrap(),
            resolve_key_bytes(hex_key).unwrap()
        );

        let bin_file = dir.join("org.bin");
        let raw_bytes = vec![7u8; 32];
        std::fs::write(&bin_file, &raw_bytes).unwrap();
        assert_eq!(
            resolve_key_bytes(&bin_file.to_string_lossy()).unwrap(),
            raw_bytes
        );

        assert!(resolve_key_bytes("/nonexistent/path/to/org.key").is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_sprint3_ed25519_asymmetric_sign_verify_forge_reject_and_extended_floors() {
        let (sk_bytes, pk_bytes) = generate_ed25519_keypair().unwrap();
        assert!(sk_bytes.len() >= 32, "PKCS#8 Ed25519 private key expected");
        assert_eq!(pk_bytes.len(), 32);

        let now = chrono::Utc::now().timestamp();
        let bundle = OrgPolicyBundle {
            version: 1,
            org_id: "ed25519-org".to_string(),
            issued_at_unix: now - 30,
            expires_at_unix: Some(now + 3600),
            max_daily_budget_usd: Some(25.0),
            max_monthly_budget_usd: None,
            max_single_call_usd: None,
            min_dlp_action: Some(DlpAction::Redact),
            allowed_providers: None,
            denied_models: vec!["gpt-3.5-turbo".to_string()],
            denied_commands: vec!["rm -rf /".to_string()],
            forbid_non_loopback: true,
            forbid_dlp_rehydrate: true,
            min_tool_firewall_action: Some(crate::policy::ToolFirewallAction::Block),
        };

        let signed = sign_bundle_ed25519(&bundle, &sk_bytes, "org-ed-k1").unwrap();
        assert_eq!(signed.algorithm, "ed25519");

        // Verifies with public key alone
        verify_bundle(&signed, &pk_bytes, now).expect("ed25519 bundle must verify with public key");

        // Forgery with public key or tampered payload fails
        let mut tampered = signed.clone();
        tampered.payload_json = tampered.payload_json.replace("25.0", "999.0");
        assert!(verify_bundle(&tampered, &pk_bytes, now).is_err());
        let (_other_sk, other_pk) = generate_ed25519_keypair().unwrap();
        assert!(verify_bundle(&signed, &other_pk, now).is_err());

        // Extended floor clamps apply monotonically
        let mut cfg = crate::config::MycelConfig::default();
        cfg.proxy.allow_non_loopback = true;
        cfg.proxy.listen_addr = "0.0.0.0:11435".to_string();
        cfg.dlp.rehydrate_responses = true;
        cfg.router.dlp.rehydrate_responses = true;
        cfg.proxy.tool_firewall.enabled = false;
        cfg.proxy.tool_firewall.critical_action = crate::policy::ToolFirewallAction::Audit;

        let report = apply_org_policy_floor(&mut cfg, &bundle);
        assert!(!cfg.proxy.allow_non_loopback);
        assert!(cfg.proxy.listen_addr.starts_with("127.0.0.1:"));
        assert!(!cfg.dlp.rehydrate_responses);
        assert!(!cfg.router.dlp.rehydrate_responses);
        assert!(cfg.proxy.tool_firewall.enabled);
        assert_eq!(
            cfg.proxy.tool_firewall.critical_action,
            crate::policy::ToolFirewallAction::Block
        );
        assert!(report
            .clamped_fields
            .iter()
            .any(|c| c.field == "proxy.allow_non_loopback"));
        assert!(report
            .clamped_fields
            .iter()
            .any(|c| c.field == "dlp.rehydrate_responses"));
        assert!(report
            .clamped_fields
            .iter()
            .any(|c| c.field == "proxy.tool_firewall.critical_action"));
    }
}
