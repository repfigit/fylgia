//! Authenticated, SSRF-proof `InferenceLease` registry for `PeerLocal` inference routing.
//!
//! Peers advertise GPU inference availability via signed short-lived leases
//! (`ttl_secs` bounded to `15..=300`). Target URLs are NEVER taken from peer
//! payloads; instead, [`InferenceLeaseRegistry`] validates the cryptographic
//! signature, expiry, port `>= 1024`, and verified transport IP (rejecting
//! loopback, link-local, metadata `169.254.169.254`, multicast, and unspecified
//! addresses) and synthesizes `http://<verified_peer_ip>:<port>/v1`.

#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::net::{IpAddr, Ipv4Addr};

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use x25519_dalek::StaticSecret;

use super::{decode_id, encode_id, sign_with_x25519, verify_with_x25519};

pub const MIN_LEASE_TTL_SECS: u64 = 15;
pub const MAX_LEASE_TTL_SECS: u64 = 300;
pub const MIN_LEASE_PORT: u16 = 1024;
pub const MAX_LEASE_CLOCK_SKEW_SECS: i64 = 60;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct InferenceLease {
    pub device_id: String,
    pub port: u16,
    pub models: Vec<String>,
    pub context_window: u32,
    pub load_factor: f32,
    pub issued_at_unix: i64,
    pub ttl_secs: u64,
    pub signature: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VerifiedPeerEndpoint {
    pub device_id: String,
    pub endpoint_url: String,
    pub models: Vec<String>,
    pub context_window: u32,
    pub load_factor: f32,
    pub issued_at_unix: i64,
    pub expires_at_unix: i64,
}

#[derive(Serialize)]
struct CanonicalInferenceLease<'a> {
    domain: &'static str,
    device_id: &'a str,
    port: u16,
    models: &'a [String],
    context_window: u32,
    load_factor_bits: u32,
    issued_at_unix: i64,
    ttl_secs: u64,
}

fn canonical_lease_bytes(lease: &InferenceLease) -> Result<Vec<u8>> {
    if !lease.load_factor.is_finite() || lease.load_factor < 0.0 {
        bail!("Invalid inference lease load_factor: must be finite and >= 0.0");
    }
    let canonical = CanonicalInferenceLease {
        domain: "mycel-inference-lease-v1",
        device_id: lease.device_id.trim(),
        port: lease.port,
        models: &lease.models,
        context_window: lease.context_window,
        load_factor_bits: lease.load_factor.to_bits(),
        issued_at_unix: lease.issued_at_unix,
        ttl_secs: lease.ttl_secs,
    };
    serde_json::to_vec(&canonical).context("Failed to serialize canonical InferenceLease")
}

/// Sign `lease` in place using the originating device's X25519 secret key.
pub fn sign_inference_lease(secret: &StaticSecret, lease: &mut InferenceLease) -> Result<()> {
    let expected_id = encode_id(x25519_dalek::PublicKey::from(secret).as_bytes());
    if lease.device_id.trim().is_empty() {
        lease.device_id = expected_id;
    } else if lease.device_id.trim() != expected_id {
        bail!("InferenceLease device_id does not match signing secret");
    }
    let bytes = canonical_lease_bytes(lease)?;
    let sig = sign_with_x25519(secret, &bytes);
    lease.signature = base64::engine::general_purpose::STANDARD.encode(sig);
    Ok(())
}

/// Verify `lease.signature` against the public key encoded in `lease.device_id`.
pub fn verify_inference_lease_signature(lease: &InferenceLease) -> Result<()> {
    let device_id = lease.device_id.trim();
    if device_id.is_empty() {
        bail!("InferenceLease device_id cannot be empty");
    }
    let pk = decode_id(device_id)
        .ok_or_else(|| anyhow!("Invalid InferenceLease device_id '{}'", lease.device_id))?;
    let sig_b64 = lease.signature.trim();
    if sig_b64.is_empty() {
        bail!("Missing InferenceLease signature");
    }
    let sig_bytes = base64::engine::general_purpose::STANDARD
        .decode(sig_b64)
        .context("Invalid base64 InferenceLease signature")?;
    let msg = canonical_lease_bytes(lease)?;
    verify_with_x25519(&pk, &msg, &sig_bytes)
}

/// Reject loopback, link-local, cloud metadata (`169.254.169.254`), unspecified,
/// broadcast, multicast, and documentation IP addresses to prevent SSRF.
pub fn validate_peer_ip(ip: IpAddr) -> Result<()> {
    match ip {
        IpAddr::V4(v4) => {
            if v4 == Ipv4Addr::new(169, 254, 169, 254) || v4.is_link_local() {
                bail!("SSRF blocked: link-local/metadata IP {} is forbidden", v4);
            }
            if v4.is_loopback() {
                bail!("SSRF blocked: loopback IP {} is forbidden", v4);
            }
            if v4.is_unspecified() {
                bail!("SSRF blocked: unspecified IP {} is forbidden", v4);
            }
            if v4.is_broadcast() {
                bail!("SSRF blocked: broadcast IP {} is forbidden", v4);
            }
            if v4.is_multicast() {
                bail!("SSRF blocked: multicast IP {} is forbidden", v4);
            }
            if v4.is_documentation() {
                bail!("SSRF blocked: documentation IP {} is forbidden", v4);
            }
            Ok(())
        }
        IpAddr::V6(v6) => {
            if let Some(mapped_v4) = v6.to_ipv4_mapped() {
                return validate_peer_ip(IpAddr::V4(mapped_v4));
            }
            if v6.is_loopback() {
                bail!("SSRF blocked: IPv6 loopback {} is forbidden", v6);
            }
            if v6.is_unspecified() {
                bail!("SSRF blocked: IPv6 unspecified {} is forbidden", v6);
            }
            if v6.is_multicast() {
                bail!("SSRF blocked: IPv6 multicast {} is forbidden", v6);
            }
            if v6.is_unicast_link_local() {
                bail!("SSRF blocked: IPv6 link-local {} is forbidden", v6);
            }
            Ok(())
        }
    }
}

/// Strictly synthesize `http://<verified_peer_ip>:<port>/v1` after validating
/// both `verified_peer_ip` and `port >= 1024`.
pub fn synthesize_endpoint_url(verified_peer_ip: IpAddr, port: u16) -> Result<String> {
    if port < MIN_LEASE_PORT {
        bail!(
            "Invalid InferenceLease port {}: must be >= {}",
            port,
            MIN_LEASE_PORT
        );
    }
    validate_peer_ip(verified_peer_ip)?;
    match verified_peer_ip {
        IpAddr::V4(v4) => Ok(format!("http://{v4}:{port}/v1")),
        IpAddr::V6(v6) => Ok(format!("http://[{v6}]:{port}/v1")),
    }
}

/// Registry of verified, non-expired `PeerLocal` inference endpoints.
#[derive(Debug, Clone, Default)]
pub struct InferenceLeaseRegistry {
    trusted_peers: Option<HashSet<String>>,
    leases: HashMap<String, VerifiedPeerEndpoint>,
    #[cfg(test)]
    allow_loopback_for_tests: bool,
}

impl InferenceLeaseRegistry {
    /// Create a registry that verifies cryptographic origin signatures, expiry,
    /// port bounds, and SSRF-safe transport peer IPs.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a registry restricted to an explicit set of trusted `device_id`s.
    pub fn with_trusted_peers(trusted_peers: HashSet<String>) -> Self {
        Self {
            trusted_peers: Some(trusted_peers),
            leases: HashMap::new(),
            #[cfg(test)]
            allow_loopback_for_tests: false,
        }
    }

    #[cfg(test)]
    pub fn set_allow_loopback_for_tests(&mut self, allow: bool) {
        self.allow_loopback_for_tests = allow;
    }

    /// Update the optional trusted-peer allowlist and purge any non-trusted leases.
    pub fn set_trusted_peers(&mut self, trusted_peers: HashSet<String>) {
        self.leases.retain(|id, _| trusted_peers.contains(id));
        self.trusted_peers = Some(trusted_peers);
    }

    /// Remove any active lease for `device_id`.
    pub fn revoke_device(&mut self, device_id: &str) {
        self.leases.remove(device_id.trim());
    }

    /// Verify and register an [`InferenceLease`] bound strictly to the
    /// authenticated transport peer's `verified_peer_ip`.
    pub fn register_lease(
        &mut self,
        lease: &InferenceLease,
        verified_peer_ip: IpAddr,
        now_unix: i64,
    ) -> Result<VerifiedPeerEndpoint> {
        let device_id = lease.device_id.trim();
        if let Some(allowlist) = &self.trusted_peers {
            if !allowlist.contains(device_id) {
                bail!(
                    "Rejecting InferenceLease from untrusted device '{}'",
                    device_id
                );
            }
        }

        if lease.ttl_secs < MIN_LEASE_TTL_SECS || lease.ttl_secs > MAX_LEASE_TTL_SECS {
            bail!(
                "Invalid InferenceLease ttl_secs {}: must be in {}..={}",
                lease.ttl_secs,
                MIN_LEASE_TTL_SECS,
                MAX_LEASE_TTL_SECS
            );
        }

        if lease.issued_at_unix > now_unix.saturating_add(MAX_LEASE_CLOCK_SKEW_SECS) {
            bail!(
                "Rejecting future-dated InferenceLease (issued_at_unix={}, now={})",
                lease.issued_at_unix,
                now_unix
            );
        }

        let expires_at_unix = lease.issued_at_unix.saturating_add(lease.ttl_secs as i64);
        if now_unix >= expires_at_unix {
            bail!(
                "Rejecting expired InferenceLease (expired at {}, now={})",
                expires_at_unix,
                now_unix
            );
        }

        if lease.context_window == 0 {
            bail!("Invalid InferenceLease context_window 0");
        }

        if lease.models.is_empty() {
            bail!("InferenceLease must advertise at least one model");
        }
        for model in &lease.models {
            let trimmed = model.trim();
            if trimmed.is_empty()
                || trimmed.chars().any(char::is_control)
                || trimmed.contains("://")
            {
                bail!("Invalid model name '{}' in InferenceLease", model);
            }
        }

        verify_inference_lease_signature(lease)?;
        #[cfg(test)]
        let endpoint_url = if self.allow_loopback_for_tests && verified_peer_ip.is_loopback() {
            if lease.port < MIN_LEASE_PORT {
                bail!(
                    "Invalid InferenceLease port {}: must be >= {}",
                    lease.port,
                    MIN_LEASE_PORT
                );
            }
            match verified_peer_ip {
                IpAddr::V4(v4) => format!("http://{v4}:{}/v1", lease.port),
                IpAddr::V6(v6) => format!("http://[{v6}]:{}/v1", lease.port),
            }
        } else {
            synthesize_endpoint_url(verified_peer_ip, lease.port)?
        };
        #[cfg(not(test))]
        let endpoint_url = synthesize_endpoint_url(verified_peer_ip, lease.port)?;

        let verified = VerifiedPeerEndpoint {
            device_id: device_id.to_string(),
            endpoint_url,
            models: lease.models.clone(),
            context_window: lease.context_window,
            load_factor: lease.load_factor,
            issued_at_unix: lease.issued_at_unix,
            expires_at_unix,
        };

        self.leases.insert(device_id.to_string(), verified.clone());
        Ok(verified)
    }

    /// Prune expired leases and return active `PeerLocal` endpoints ordered by
    /// lowest `load_factor`.
    pub fn active_endpoints(&mut self, now_unix: i64) -> Vec<VerifiedPeerEndpoint> {
        self.leases.retain(|_, ep| ep.expires_at_unix > now_unix);
        let mut out: Vec<VerifiedPeerEndpoint> = self.leases.values().cloned().collect();
        out.sort_by(|a, b| {
            a.load_factor
                .partial_cmp(&b.load_factor)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.device_id.cmp(&b.device_id))
        });
        out
    }

    /// Find the least-loaded active `PeerLocal` endpoint advertising `model`.
    pub fn find_for_model(&mut self, model: &str, now_unix: i64) -> Option<VerifiedPeerEndpoint> {
        let wanted = model.trim();
        self.active_endpoints(now_unix)
            .into_iter()
            .find(|ep| ep.models.iter().any(|m| m.trim() == wanted))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Ipv6Addr;
    use x25519_dalek::PublicKey;

    fn make_signed_lease(
        secret: &StaticSecret,
        port: u16,
        issued_at_unix: i64,
        ttl_secs: u64,
    ) -> InferenceLease {
        let device_id = encode_id(PublicKey::from(secret).as_bytes());
        let mut lease = InferenceLease {
            device_id,
            port,
            models: vec!["qwen3:32b".to_string(), "llama-3.3-70b".to_string()],
            context_window: 32768,
            load_factor: 0.25,
            issued_at_unix,
            ttl_secs,
            signature: String::new(),
        };
        sign_inference_lease(secret, &mut lease).unwrap();
        lease
    }

    #[test]
    fn test_valid_lease_synthesizes_verified_peer_ip_endpoint() {
        let secret = StaticSecret::random();
        let now = 1_760_000_000;
        let lease = make_signed_lease(&secret, 11434, now, 60);

        let mut reg = InferenceLeaseRegistry::new();
        let peer_ip: IpAddr = "10.77.0.12".parse().unwrap();
        let ep = reg.register_lease(&lease, peer_ip, now + 10).unwrap();

        assert_eq!(ep.endpoint_url, "http://10.77.0.12:11434/v1");
        assert_eq!(ep.expires_at_unix, now + 60);
        assert_eq!(
            reg.find_for_model("qwen3:32b", now + 10)
                .unwrap()
                .endpoint_url,
            "http://10.77.0.12:11434/v1"
        );

        // IPv6 ULA (e.g. Tailscale/WireGuard overlay) synthesizes bracketed URL
        let v6_ip: IpAddr = "fd7a:115c:a1e0::1".parse().unwrap();
        let ep_v6 = reg.register_lease(&lease, v6_ip, now + 10).unwrap();
        assert_eq!(ep_v6.endpoint_url, "http://[fd7a:115c:a1e0::1]:11434/v1");
    }

    #[test]
    fn test_ssrf_forbidden_ips_and_ports_and_urls_rejected() {
        let secret = StaticSecret::random();
        let now = 1_760_000_000;
        let lease = make_signed_lease(&secret, 11434, now, 60);
        let mut reg = InferenceLeaseRegistry::new();

        // Loopback IPv4 & IPv6
        assert!(reg
            .register_lease(&lease, "127.0.0.1".parse().unwrap(), now)
            .is_err());
        assert!(reg
            .register_lease(&lease, IpAddr::V6(Ipv6Addr::LOCALHOST), now)
            .is_err());
        // Link-local & cloud metadata IP 169.254.169.254
        assert!(reg
            .register_lease(&lease, "169.254.10.20".parse().unwrap(), now)
            .is_err());
        assert!(reg
            .register_lease(&lease, "169.254.169.254".parse().unwrap(), now)
            .is_err());
        assert!(reg
            .register_lease(&lease, "fe80::1".parse().unwrap(), now)
            .is_err());
        // IPv4-mapped IPv6 bypass attempts
        assert!(reg
            .register_lease(&lease, "::ffff:127.0.0.1".parse().unwrap(), now)
            .is_err());
        assert!(reg
            .register_lease(&lease, "::ffff:169.254.169.254".parse().unwrap(), now)
            .is_err());
        // Unspecified / multicast
        assert!(reg
            .register_lease(&lease, "0.0.0.0".parse().unwrap(), now)
            .is_err());
        assert!(reg
            .register_lease(&lease, "224.0.0.1".parse().unwrap(), now)
            .is_err());

        // Port < 1024 rejected
        let low_port = make_signed_lease(&secret, 80, now, 60);
        assert!(reg
            .register_lease(&low_port, "10.77.0.12".parse().unwrap(), now)
            .is_err());
        let zero_port = make_signed_lease(&secret, 0, now, 60);
        assert!(reg
            .register_lease(&zero_port, "10.77.0.12".parse().unwrap(), now)
            .is_err());

        // Peer-supplied extra URL/hostname fields rejected at deserialization
        let mut val = serde_json::to_value(&lease).unwrap();
        val.as_object_mut().unwrap().insert(
            "url".to_string(),
            serde_json::Value::String("http://169.254.169.254/latest".to_string()),
        );
        assert!(serde_json::from_value::<InferenceLease>(val).is_err());
    }

    #[test]
    fn test_expired_ttl_bounds_and_tampered_signature_rejected() {
        let secret = StaticSecret::random();
        let now = 1_760_000_000;
        let peer_ip: IpAddr = "192.168.1.50".parse().unwrap();
        let mut reg = InferenceLeaseRegistry::new();

        // TTL bounds: < 15s and > 300s rejected
        let too_short = make_signed_lease(&secret, 11434, now, 14);
        assert!(reg.register_lease(&too_short, peer_ip, now).is_err());
        let too_long = make_signed_lease(&secret, 11434, now, 301);
        assert!(reg.register_lease(&too_long, peer_ip, now).is_err());

        // Expired lease rejected
        let lease = make_signed_lease(&secret, 11434, now, 30);
        assert!(reg.register_lease(&lease, peer_ip, now + 30).is_err());
        assert!(reg.register_lease(&lease, peer_ip, now + 35).is_err());

        // Tampered port or model invalidates signature
        let mut tampered = lease.clone();
        tampered.port = 11435;
        assert!(reg.register_lease(&tampered, peer_ip, now + 5).is_err());

        // Impersonating another device fails verification
        let other = StaticSecret::random();
        let mut forged = lease.clone();
        forged.device_id = encode_id(PublicKey::from(&other).as_bytes());
        assert!(reg.register_lease(&forged, peer_ip, now + 5).is_err());

        // Valid lease expires cleanly from active_endpoints
        reg.register_lease(&lease, peer_ip, now + 5).unwrap();
        assert_eq!(reg.active_endpoints(now + 29).len(), 1);
        assert!(reg.active_endpoints(now + 30).is_empty());

        // Trusted peer allowlist and device revocation
        let device_id = lease.device_id.clone();
        let mut trusted_reg =
            InferenceLeaseRegistry::with_trusted_peers(HashSet::from([device_id.clone()]));
        trusted_reg
            .register_lease(&lease, peer_ip, now + 5)
            .unwrap();
        trusted_reg.revoke_device(&device_id);
        assert!(trusted_reg.active_endpoints(now + 5).is_empty());

        trusted_reg.set_trusted_peers(HashSet::new());
        assert!(trusted_reg
            .register_lease(&lease, peer_ip, now + 5)
            .is_err());
    }
}
