//! Central upstream Mycel enterprise gateway client and redacted audit shipper.
//!
//! When enabled, [`UpstreamGatewayClient`] forwards LLM requests to a central
//! enterprise Mycel gateway using short-lived bearer/OIDC tokens (or mTLS) and
//! identity headers (`X-Mycel-Org-Id`, `X-Mycel-Team-Id`, `X-Mycel-User-Id`),
//! keeping raw provider API keys off developer laptops.
//!
//! [`AuditShipper`] buffers redacted [`crate::audit::AuditEvent`] records in a
//! bounded, non-blocking in-memory queue (dropping oldest on overflow) and
//! ships batches to `<gateway_url>/v1/audit/events`.

#![allow(dead_code)]

use std::collections::{HashMap, VecDeque};
use std::net::IpAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use reqwest::header::{HeaderMap, HeaderName, HeaderValue, AUTHORIZATION, CONTENT_TYPE};
use serde::{Deserialize, Serialize};
use tokio::sync::watch;
use tracing::{debug, warn};

use crate::audit::AuditEvent;
use crate::proxy::ProxyProtocol;

pub const DEFAULT_GATEWAY_TIMEOUT_SECS: u64 = 30;
pub const DEFAULT_AUDIT_MAX_BATCH_SIZE: usize = 50;
pub const DEFAULT_AUDIT_MAX_QUEUE_SIZE: usize = 1000;

pub const HEADER_ORG_ID: &str = "X-Mycel-Org-Id";
pub const HEADER_TEAM_ID: &str = "X-Mycel-Team-Id";
pub const HEADER_USER_ID: &str = "X-Mycel-User-Id";

fn default_timeout_secs() -> u64 {
    DEFAULT_GATEWAY_TIMEOUT_SECS
}

/// Authentication mode for connecting to an upstream enterprise Mycel gateway.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum UpstreamAuthMode {
    /// Static or short-lived bearer token read dynamically from `token_env` (or `token_file`).
    #[default]
    #[serde(alias = "bearer-token", alias = "bearer")]
    BearerToken,
    /// Short-lived OIDC/SSO token dynamically re-read from `token_file` on each request.
    #[serde(alias = "oidc-token-file", alias = "oidc")]
    OidcTokenFile,
    /// Mutual TLS client certificate authentication at the transport layer.
    Mtls,
}

/// Configuration for forwarding inference and redacted audit events to a
/// central enterprise Mycel gateway (disabled by default).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct UpstreamGatewayConfig {
    pub enabled: bool,
    pub url: Option<String>,
    pub auth_mode: UpstreamAuthMode,
    pub token_env: Option<String>,
    pub token_file: Option<String>,
    pub org_id: Option<String>,
    pub team_id: Option<String>,
    pub user_id: Option<String>,
    pub forward_audit_events: bool,
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
}

impl Default for UpstreamGatewayConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            url: None,
            auth_mode: UpstreamAuthMode::default(),
            token_env: None,
            token_file: None,
            org_id: None,
            team_id: None,
            user_id: None,
            forward_audit_events: false,
            timeout_secs: DEFAULT_GATEWAY_TIMEOUT_SECS,
        }
    }
}

impl UpstreamGatewayConfig {
    /// Validate gateway URL and transport policy.
    ///
    /// When `enabled` is true, a valid URL is required. Even when `enabled` is
    /// false, any configured `url` is validated so misconfigurations fail early.
    pub fn validate(&self) -> Result<()> {
        match self.url.as_deref() {
            Some(raw) => {
                validate_gateway_url(raw)?;
            }
            None if self.enabled => {
                bail!("upstream gateway url is required when gateway is enabled");
            }
            None => {}
        }
        Ok(())
    }

    /// Return the effective request timeout duration.
    pub fn effective_timeout(&self) -> Duration {
        let secs = if self.timeout_secs == 0 {
            DEFAULT_GATEWAY_TIMEOUT_SECS
        } else {
            self.timeout_secs
        };
        Duration::from_secs(secs)
    }
}

/// Check whether a parsed URL host is an explicit loopback address (`127.0.0.1` / loopback IP or `localhost`).
fn is_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let trimmed = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = trimmed.parse::<IpAddr>() {
        return ip.is_loopback();
    }
    false
}

/// Validate an upstream gateway base URL and return its normalized form (without trailing slash).
///
/// Rejects empty or non-HTTP(S) URLs, embedded credentials, query strings,
/// fragments, and enforces `https://` for all non-loopback hosts. Plain
/// `http://` is permitted only for explicit loopback hosts (`127.0.0.1` / `localhost`).
pub fn validate_gateway_url(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("upstream gateway url must not be empty");
    }

    let parsed = reqwest::Url::parse(trimmed)
        .with_context(|| format!("invalid upstream gateway url '{trimmed}'"))?;

    let scheme = parsed.scheme();
    if scheme != "https" && scheme != "http" {
        bail!("upstream gateway url must use http or https scheme, got '{scheme}'");
    }

    if !parsed.username().is_empty() || parsed.password().is_some() {
        bail!("upstream gateway url must not contain embedded credentials");
    }

    if parsed.query().is_some() || parsed.fragment().is_some() {
        bail!("upstream gateway url must not contain query parameters or fragments");
    }

    let host = parsed
        .host_str()
        .filter(|h| !h.is_empty())
        .ok_or_else(|| anyhow!("upstream gateway url must include a host"))?;

    if scheme == "http" && !is_loopback_host(host) {
        bail!("upstream gateway url must use https:// for non-loopback host '{host}'");
    }

    Ok(parsed.as_str().trim_end_matches('/').to_string())
}

/// HTTP client for communicating with a central enterprise Mycel gateway.
#[derive(Clone)]
pub struct UpstreamGatewayClient {
    config: UpstreamGatewayConfig,
    base_url: Option<String>,
    http_client: reqwest::Client,
}

impl UpstreamGatewayClient {
    /// Validate `config` and construct an [`UpstreamGatewayClient`].
    pub fn new(config: UpstreamGatewayConfig) -> Result<Self> {
        config.validate()?;
        let base_url = match config.url.as_deref() {
            Some(raw) => Some(validate_gateway_url(raw)?),
            None => None,
        };

        let http_client = reqwest::Client::builder()
            .timeout(config.effective_timeout())
            .build()
            .context("failed to build upstream gateway reqwest client")?;

        Ok(Self {
            config,
            base_url,
            http_client,
        })
    }

    /// Construct a disabled client (performs no network activity).
    pub fn disabled() -> Self {
        Self {
            config: UpstreamGatewayConfig::default(),
            base_url: None,
            http_client: reqwest::Client::new(),
        }
    }

    /// Access the underlying gateway configuration.
    pub fn config(&self) -> &UpstreamGatewayConfig {
        &self.config
    }

    /// Access the underlying `reqwest::Client`.
    pub fn http_client(&self) -> &reqwest::Client {
        &self.http_client
    }

    /// Normalized gateway base URL (without trailing slash), if configured.
    pub fn base_url(&self) -> Option<&str> {
        self.base_url.as_deref()
    }

    /// Whether upstream gateway forwarding is enabled and has a validated URL.
    pub fn is_enabled(&self) -> bool {
        self.config.enabled && self.base_url.is_some()
    }

    /// Resolve the current short-lived bearer/OIDC token dynamically.
    ///
    /// Re-reads `token_file` or `token_env` on every invocation so external
    /// SSO/OIDC token refreshers work seamlessly without restarting the runtime.
    pub fn resolve_token(&self) -> Result<Option<String>> {
        match self.config.auth_mode {
            UpstreamAuthMode::BearerToken => {
                if let Some(env_name) = non_empty_trimmed(self.config.token_env.as_deref()) {
                    return read_token_from_env(env_name).map(Some);
                }
                if let Some(file_path) = non_empty_trimmed(self.config.token_file.as_deref()) {
                    return read_token_from_file(file_path).map(Some);
                }
                bail!("bearer_token auth_mode requires token_env or token_file");
            }
            UpstreamAuthMode::OidcTokenFile => {
                let file_path = non_empty_trimmed(self.config.token_file.as_deref())
                    .ok_or_else(|| anyhow!("oidc_token_file auth_mode requires token_file"))?;
                read_token_from_file(file_path).map(Some)
            }
            UpstreamAuthMode::Mtls => {
                if let Some(file_path) = non_empty_trimmed(self.config.token_file.as_deref()) {
                    return read_token_from_file(file_path).map(Some);
                }
                if let Some(env_name) = non_empty_trimmed(self.config.token_env.as_deref()) {
                    return read_token_from_env(env_name).map(Some);
                }
                Ok(None)
            }
        }
    }

    /// Async counterpart to [`UpstreamGatewayClient::resolve_token`] that uses
    /// non-blocking file I/O when reading `token_file`.
    pub async fn resolve_token_async(&self) -> Result<Option<String>> {
        match self.config.auth_mode {
            UpstreamAuthMode::BearerToken => {
                if let Some(env_name) = non_empty_trimmed(self.config.token_env.as_deref()) {
                    return read_token_from_env(env_name).map(Some);
                }
                if let Some(file_path) = non_empty_trimmed(self.config.token_file.as_deref()) {
                    return read_token_from_file_async(file_path).await.map(Some);
                }
                bail!("bearer_token auth_mode requires token_env or token_file");
            }
            UpstreamAuthMode::OidcTokenFile => {
                let file_path = non_empty_trimmed(self.config.token_file.as_deref())
                    .ok_or_else(|| anyhow!("oidc_token_file auth_mode requires token_file"))?;
                read_token_from_file_async(file_path).await.map(Some)
            }
            UpstreamAuthMode::Mtls => {
                if let Some(file_path) = non_empty_trimmed(self.config.token_file.as_deref()) {
                    return read_token_from_file_async(file_path).await.map(Some);
                }
                if let Some(env_name) = non_empty_trimmed(self.config.token_env.as_deref()) {
                    return read_token_from_env(env_name).map(Some);
                }
                Ok(None)
            }
        }
    }

    /// Build outbound HTTP headers (`Authorization`, `X-Mycel-Org-Id`,
    /// `X-Mycel-Team-Id`, `X-Mycel-User-Id`) for a gateway request.
    pub fn build_headers(&self) -> Result<HeaderMap> {
        let token = self.resolve_token()?;
        self.assemble_headers(token.as_deref())
    }

    /// Async counterpart to [`UpstreamGatewayClient::build_headers`].
    pub async fn build_headers_async(&self) -> Result<HeaderMap> {
        let token = self.resolve_token_async().await?;
        self.assemble_headers(token.as_deref())
    }

    fn assemble_headers(&self, token: Option<&str>) -> Result<HeaderMap> {
        let mut headers = HeaderMap::new();

        if let Some(tok) = token {
            let mut auth_val = HeaderValue::from_str(&format!("Bearer {tok}"))
                .context("invalid characters in upstream gateway bearer token")?;
            auth_val.set_sensitive(true);
            headers.insert(AUTHORIZATION, auth_val);
        }

        insert_optional_header(
            &mut headers,
            HeaderName::from_static("x-mycel-org-id"),
            self.config.org_id.as_deref(),
            HEADER_ORG_ID,
        )?;
        insert_optional_header(
            &mut headers,
            HeaderName::from_static("x-mycel-team-id"),
            self.config.team_id.as_deref(),
            HEADER_TEAM_ID,
        )?;
        insert_optional_header(
            &mut headers,
            HeaderName::from_static("x-mycel-user-id"),
            self.config.user_id.as_deref(),
            HEADER_USER_ID,
        )?;

        Ok(headers)
    }

    /// Build a full target URL for an arbitrary gateway endpoint path.
    pub fn build_url(&self, path: &str) -> Result<String> {
        if !self.config.enabled {
            bail!("upstream gateway is disabled");
        }
        let base = self
            .base_url
            .as_deref()
            .ok_or_else(|| anyhow!("upstream gateway url is not configured"))?;
        let normalized_path = if path.starts_with('/') {
            path.to_string()
        } else {
            format!("/{path}")
        };
        if base.ends_with(&normalized_path) {
            Ok(base.to_string())
        } else {
            Ok(format!("{base}{normalized_path}"))
        }
    }

    /// Build the target endpoint URL for a [`ProxyProtocol`] inference route
    /// (`/v1/chat/completions`, `/v1/messages`, or `/v1/responses`).
    pub fn endpoint_url(&self, protocol: ProxyProtocol) -> Result<String> {
        self.build_url(protocol.endpoint_path())
    }

    /// Build the target URL for shipping redacted audit event batches (`/v1/audit/events`).
    pub fn audit_events_url(&self) -> Result<String> {
        self.build_url("/v1/audit/events")
    }

    /// Forward a JSON inference payload to the upstream gateway endpoint for `protocol`.
    pub async fn forward_json(
        &self,
        protocol: ProxyProtocol,
        payload: &serde_json::Value,
    ) -> Result<reqwest::Response> {
        let url = self.endpoint_url(protocol)?;
        let headers = self.build_headers_async().await?;
        self.http_client
            .post(&url)
            .headers(headers)
            .json(payload)
            .send()
            .await
            .with_context(|| format!("upstream gateway request failed for {url}"))
    }

    /// Forward raw JSON request bytes (plus optional safe passthrough headers)
    /// to the upstream gateway endpoint for `protocol`.
    ///
    /// Gateway auth and `X-Mycel-*` identity headers are applied after
    /// `extra_headers` so callers cannot spoof or override them.
    pub async fn forward_bytes(
        &self,
        protocol: ProxyProtocol,
        body: Vec<u8>,
        extra_headers: Option<&HashMap<String, String>>,
    ) -> Result<reqwest::Response> {
        let url = self.endpoint_url(protocol)?;
        let gateway_headers = self.build_headers_async().await?;

        let mut headers = HeaderMap::new();
        if let Some(extras) = extra_headers {
            for (k, v) in extras {
                if let (Ok(name), Ok(val)) = (
                    HeaderName::from_bytes(k.trim().as_bytes()),
                    HeaderValue::from_str(v.trim()),
                ) {
                    headers.insert(name, val);
                }
            }
        }
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        for (name, val) in gateway_headers {
            if let Some(name) = name {
                headers.insert(name, val);
            }
        }

        self.http_client
            .post(&url)
            .headers(headers)
            .body(body)
            .send()
            .await
            .with_context(|| format!("upstream gateway request failed for {url}"))
    }
}

fn non_empty_trimmed(val: Option<&str>) -> Option<&str> {
    val.map(str::trim).filter(|s| !s.is_empty())
}

fn read_token_from_env(env_name: &str) -> Result<String> {
    let raw = std::env::var(env_name).with_context(|| {
        format!("upstream gateway token env var '{env_name}' is not set or unreadable")
    })?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("upstream gateway token env var '{env_name}' is empty");
    }
    Ok(trimmed.to_string())
}

fn read_token_from_file(path: &str) -> Result<String> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read upstream gateway token file '{path}'"))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("upstream gateway token file '{path}' is empty");
    }
    Ok(trimmed.to_string())
}

async fn read_token_from_file_async(path: &str) -> Result<String> {
    let raw = tokio::fs::read_to_string(path)
        .await
        .with_context(|| format!("failed to read upstream gateway token file '{path}'"))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("upstream gateway token file '{path}' is empty");
    }
    Ok(trimmed.to_string())
}

fn insert_optional_header(
    headers: &mut HeaderMap,
    name: HeaderName,
    value: Option<&str>,
    display_name: &str,
) -> Result<()> {
    if let Some(trimmed) = non_empty_trimmed(value) {
        let header_val = HeaderValue::from_str(trimmed)
            .with_context(|| format!("invalid header value for {display_name}"))?;
        headers.insert(name, header_val);
    }
    Ok(())
}

/// JSON payload shipped to `<gateway_url>/v1/audit/events`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditBatchPayload {
    pub events: Vec<AuditEvent>,
}

#[derive(Debug, Default)]
struct AuditShipperState {
    queue: VecDeque<AuditEvent>,
    dropped_total: u64,
    shipped_total: u64,
}

/// Bounded, non-blocking batch shipper for redacted [`AuditEvent`] records.
///
/// Events are sanitized via [`AuditEvent::sanitized`] upon enqueueing and held
/// in a bounded `VecDeque` (`max_queue_size`), dropping the oldest event on
/// overflow so audit shipping never blocks inference.
#[derive(Clone)]
pub struct AuditShipper {
    gateway: UpstreamGatewayClient,
    max_batch_size: usize,
    max_queue_size: usize,
    state: Arc<Mutex<AuditShipperState>>,
}

impl AuditShipper {
    /// Create a new [`AuditShipper`] with the given batch and queue limits.
    ///
    /// Both `max_batch_size` and `max_queue_size` are clamped to at least `1`.
    pub fn new(
        gateway: UpstreamGatewayClient,
        max_batch_size: usize,
        max_queue_size: usize,
    ) -> Self {
        Self {
            gateway,
            max_batch_size: max_batch_size.max(1),
            max_queue_size: max_queue_size.max(1),
            state: Arc::new(Mutex::new(AuditShipperState::default())),
        }
    }

    /// Create an [`AuditShipper`] using [`DEFAULT_AUDIT_MAX_BATCH_SIZE`] and
    /// [`DEFAULT_AUDIT_MAX_QUEUE_SIZE`].
    pub fn with_defaults(gateway: UpstreamGatewayClient) -> Self {
        Self::new(
            gateway,
            DEFAULT_AUDIT_MAX_BATCH_SIZE,
            DEFAULT_AUDIT_MAX_QUEUE_SIZE,
        )
    }

    /// Whether audit shipping is active (`gateway.is_enabled()` and `forward_audit_events`).
    pub fn is_enabled(&self) -> bool {
        self.gateway.is_enabled() && self.gateway.config().forward_audit_events
    }

    pub fn max_batch_size(&self) -> usize {
        self.max_batch_size
    }

    pub fn max_queue_size(&self) -> usize {
        self.max_queue_size
    }

    /// Current number of events buffered in the queue.
    pub fn queued_len(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .queue
            .len()
    }

    /// Total number of oldest events dropped due to queue overflow.
    pub fn dropped_total(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .dropped_total
    }

    /// Total number of events successfully shipped to the upstream gateway.
    pub fn shipped_total(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .shipped_total
    }

    /// Snapshot of currently queued events (primarily for diagnostics/tests).
    pub fn queued_snapshot(&self) -> Vec<AuditEvent> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .queue
            .iter()
            .cloned()
            .collect()
    }

    /// Sanitize and enqueue an [`AuditEvent`] without blocking on network I/O.
    ///
    /// Returns `false` if audit forwarding is disabled. If the queue is at
    /// `max_queue_size`, the oldest queued event is dropped before appending.
    pub fn enqueue(&self, event: AuditEvent) -> bool {
        if !self.is_enabled() {
            return false;
        }
        let clean = event.sanitized();

        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let mut dropped = 0u64;
        while state.queue.len() >= self.max_queue_size {
            state.queue.pop_front();
            dropped = dropped.saturating_add(1);
        }
        if dropped > 0 {
            state.dropped_total = state.dropped_total.saturating_add(dropped);
            debug!(
                dropped,
                max_queue_size = self.max_queue_size,
                "audit shipper queue full; dropped oldest event(s)"
            );
        }
        state.queue.push_back(clean);
        true
    }

    /// Ship up to `max_batch_size` queued events via HTTP POST to `<gateway_url>/v1/audit/events`.
    ///
    /// Returns the number of shipped events (`Ok(0)` if disabled or queue is empty).
    /// On HTTP failure, retains as many events from the failed batch as fit in
    /// the remaining queue capacity without evicting newer events.
    pub async fn flush_batch(&self) -> Result<usize> {
        if !self.is_enabled() {
            return Ok(0);
        }

        let batch: Vec<AuditEvent> = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let count = state.queue.len().min(self.max_batch_size);
            state.queue.drain(..count).collect()
        };

        if batch.is_empty() {
            return Ok(0);
        }

        let batch_len = batch.len();
        match self.send_batch(&batch).await {
            Ok(()) => {
                let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                state.shipped_total = state.shipped_total.saturating_add(batch_len as u64);
                Ok(batch_len)
            }
            Err(err) => {
                let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                let available = self.max_queue_size.saturating_sub(state.queue.len());
                let keep = batch.len().min(available);
                let lost = batch.len().saturating_sub(keep);
                if lost > 0 {
                    state.dropped_total = state.dropped_total.saturating_add(lost as u64);
                }
                for ev in batch.into_iter().rev().take(keep) {
                    state.queue.push_front(ev);
                }
                Err(err)
            }
        }
    }

    /// Flush all currently queued batches sequentially until the queue is empty
    /// or an HTTP error occurs.
    pub async fn flush_all(&self) -> Result<usize> {
        let mut total = 0usize;
        loop {
            let shipped = self.flush_batch().await?;
            if shipped == 0 {
                break;
            }
            total = total.saturating_add(shipped);
        }
        Ok(total)
    }

    async fn send_batch(&self, events: &[AuditEvent]) -> Result<()> {
        let url = self.gateway.audit_events_url()?;
        let headers = self.gateway.build_headers_async().await?;
        let payload = AuditBatchPayload {
            events: events.to_vec(),
        };

        let resp = self
            .gateway
            .http_client()
            .post(&url)
            .headers(headers)
            .json(&payload)
            .send()
            .await
            .with_context(|| format!("audit shipper HTTP POST failed for {url}"))?;

        if !resp.status().is_success() {
            bail!(
                "upstream gateway audit endpoint {url} returned HTTP {}",
                resp.status()
            );
        }
        Ok(())
    }

    /// Spawn a background task that periodically flushes queued audit events
    /// and performs a final flush when `shutdown` signals `true`.
    pub fn spawn_flush_loop(
        &self,
        interval: Duration,
        mut shutdown: watch::Receiver<bool>,
    ) -> tokio::task::JoinHandle<()> {
        let shipper = self.clone();
        let period = interval.max(Duration::from_millis(50));

        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(period);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

            loop {
                tokio::select! {
                    _ = ticker.tick() => {
                        if let Err(err) = shipper.flush_all().await {
                            warn!(error = %err, "periodic upstream audit flush failed");
                        }
                    }
                    changed = shutdown.changed() => {
                        if changed.is_err() || *shutdown.borrow() {
                            break;
                        }
                    }
                }
            }

            if let Err(err) = shipper.flush_all().await {
                warn!(error = %err, "final upstream audit flush on shutdown failed");
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use uuid::Uuid;

    fn unique_env_name(suffix: &str) -> String {
        format!("MYCEL_TEST_GW_{}_{}", suffix, Uuid::new_v4().simple())
    }

    struct EnvVarGuard {
        key: String,
    }

    impl EnvVarGuard {
        fn set(key: String, val: &str) -> Self {
            std::env::set_var(&key, val);
            Self { key }
        }
    }

    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            std::env::remove_var(&self.key);
        }
    }

    struct TempDirGuard {
        path: std::path::PathBuf,
    }

    impl TempDirGuard {
        fn new(prefix: &str) -> Self {
            let path = std::env::temp_dir().join(format!("{prefix}-{}", Uuid::new_v4()));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    async fn read_one_http_request(
        sock: &mut tokio::net::TcpStream,
    ) -> (String, HashMap<String, String>, Vec<u8>) {
        let mut raw = Vec::new();
        let mut buf = [0u8; 4096];
        let mut expected_total: Option<usize> = None;
        let mut hdr_end_pos = 0usize;

        loop {
            let n = sock.read(&mut buf).await.unwrap();
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&buf[..n]);
            if expected_total.is_none() {
                if let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    hdr_end_pos = hdr_end;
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

        let header_str = String::from_utf8_lossy(&raw[..hdr_end_pos]);
        let mut lines = header_str.split("\r\n");
        let request_line = lines.next().unwrap_or("").to_string();
        let mut headers = HashMap::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }
        let body = raw[hdr_end_pos + 4..].to_vec();
        (request_line, headers, body)
    }

    #[test]
    fn test_upstream_gateway_config_defaults_and_serde() {
        let cfg = UpstreamGatewayConfig::default();
        assert!(!cfg.enabled);
        assert!(cfg.url.is_none());
        assert_eq!(cfg.auth_mode, UpstreamAuthMode::BearerToken);
        assert!(cfg.token_env.is_none());
        assert!(cfg.token_file.is_none());
        assert!(cfg.org_id.is_none());
        assert!(cfg.team_id.is_none());
        assert!(cfg.user_id.is_none());
        assert!(!cfg.forward_audit_events);
        assert_eq!(cfg.timeout_secs, DEFAULT_GATEWAY_TIMEOUT_SECS);
        assert!(cfg.validate().is_ok());

        let from_empty_json: UpstreamGatewayConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(from_empty_json, cfg);

        let from_empty_toml: UpstreamGatewayConfig = toml::from_str("").unwrap();
        assert_eq!(from_empty_toml, cfg);

        let partial: UpstreamGatewayConfig =
            serde_json::from_str(r#"{"enabled": true, "auth_mode": "oidc_token_file"}"#).unwrap();
        assert!(partial.enabled);
        assert_eq!(partial.auth_mode, UpstreamAuthMode::OidcTokenFile);
        assert_eq!(partial.timeout_secs, DEFAULT_GATEWAY_TIMEOUT_SECS);
        assert!(!partial.forward_audit_events);

        let mtls: UpstreamGatewayConfig =
            toml::from_str("auth_mode = \"mtls\"\nforward_audit_events = true\n").unwrap();
        assert_eq!(mtls.auth_mode, UpstreamAuthMode::Mtls);
        assert!(mtls.forward_audit_events);
        assert!(!mtls.enabled);
    }

    #[test]
    fn test_gateway_url_validation_https_and_loopback() {
        // Enabled without URL must fail.
        let missing_url = UpstreamGatewayConfig {
            enabled: true,
            url: None,
            ..Default::default()
        };
        assert!(missing_url.validate().is_err());
        assert!(UpstreamGatewayClient::new(missing_url).is_err());

        // Invalid URLs rejected.
        for bad in [
            "",
            "   ",
            "not-a-url",
            "ftp://gateway.example.com",
            "file:///tmp/gateway.sock",
            "ws://gateway.example.com",
            "https://user:pass@gateway.example.com",
            "https://gateway.example.com?foo=bar",
            "https://gateway.example.com#frag",
            // Non-loopback http:// rejected.
            "http://gateway.example.com",
            "http://gateway.corp.internal:8443",
            "http://10.0.0.12:8080",
            "http://192.168.1.50:8080",
            "http://0.0.0.0:8080",
            "http://localhost.evil.com:8080",
            "http://127.0.0.1.evil.com:8080",
        ] {
            assert!(
                validate_gateway_url(bad).is_err(),
                "expected URL '{bad}' to be rejected"
            );
            let cfg = UpstreamGatewayConfig {
                enabled: true,
                url: Some(bad.to_string()),
                ..Default::default()
            };
            assert!(
                cfg.validate().is_err(),
                "expected config with URL '{bad}' to fail validation"
            );
            // Invalid URLs are also rejected even when disabled.
            let disabled_cfg = UpstreamGatewayConfig {
                enabled: false,
                url: Some(bad.to_string()),
                ..Default::default()
            };
            assert!(disabled_cfg.validate().is_err());
        }

        // Valid HTTPS and explicit loopback HTTP URLs accepted.
        for (input, expected_normalized) in [
            ("https://gateway.example.com", "https://gateway.example.com"),
            (
                "https://gateway.example.com/",
                "https://gateway.example.com",
            ),
            (
                "https://gateway.corp.internal:8443/ai/",
                "https://gateway.corp.internal:8443/ai",
            ),
            ("http://127.0.0.1:8080", "http://127.0.0.1:8080"),
            ("http://127.0.0.1:8080/", "http://127.0.0.1:8080"),
            ("http://localhost:9000", "http://localhost:9000"),
            ("http://LOCALHOST:9000/proxy", "http://localhost:9000/proxy"),
            ("http://[::1]:8080", "http://[::1]:8080"),
        ] {
            let normalized = validate_gateway_url(input)
                .unwrap_or_else(|e| panic!("expected '{input}' to be valid: {e}"));
            assert_eq!(normalized, expected_normalized);

            let cfg = UpstreamGatewayConfig {
                enabled: true,
                url: Some(input.to_string()),
                ..Default::default()
            };
            let client = UpstreamGatewayClient::new(cfg).unwrap();
            assert!(client.is_enabled());
            assert_eq!(client.base_url(), Some(expected_normalized));
        }
    }

    #[test]
    fn test_endpoint_url_building() {
        let client = UpstreamGatewayClient::new(UpstreamGatewayConfig {
            enabled: true,
            url: Some("https://gw.mycel.internal/enterprise/".to_string()),
            ..Default::default()
        })
        .unwrap();

        assert_eq!(
            client.endpoint_url(ProxyProtocol::OpenAiChat).unwrap(),
            "https://gw.mycel.internal/enterprise/v1/chat/completions"
        );
        assert_eq!(
            client
                .endpoint_url(ProxyProtocol::AnthropicMessages)
                .unwrap(),
            "https://gw.mycel.internal/enterprise/v1/messages"
        );
        assert_eq!(
            client.endpoint_url(ProxyProtocol::OpenAiResponses).unwrap(),
            "https://gw.mycel.internal/enterprise/v1/responses"
        );
        assert_eq!(
            client.audit_events_url().unwrap(),
            "https://gw.mycel.internal/enterprise/v1/audit/events"
        );

        let disabled = UpstreamGatewayClient::disabled();
        assert!(!disabled.is_enabled());
        assert!(disabled.endpoint_url(ProxyProtocol::OpenAiChat).is_err());
    }

    #[test]
    fn test_bearer_token_dynamic_env_resolution() {
        let env_key = unique_env_name("BEARER");
        let client = UpstreamGatewayClient::new(UpstreamGatewayConfig {
            enabled: true,
            url: Some("https://gw.example.com".to_string()),
            auth_mode: UpstreamAuthMode::BearerToken,
            token_env: Some(env_key.clone()),
            ..Default::default()
        })
        .unwrap();

        // Missing env var fails.
        std::env::remove_var(&env_key);
        assert!(client.resolve_token().is_err());

        // Populated env var succeeds and updates dynamically.
        let _guard1 = EnvVarGuard::set(env_key.clone(), "  tok-alpha-1  \n");
        assert_eq!(
            client.resolve_token().unwrap().as_deref(),
            Some("tok-alpha-1")
        );

        std::env::set_var(&env_key, "tok-alpha-2");
        let headers = client.build_headers().unwrap();
        assert_eq!(
            headers.get(AUTHORIZATION).unwrap().to_str().unwrap(),
            "Bearer tok-alpha-2"
        );

        // Empty env var fails.
        std::env::set_var(&env_key, "   ");
        assert!(client.resolve_token().is_err());
    }

    #[tokio::test]
    async fn test_oidc_token_file_dynamic_reload_on_rotation() {
        let dir = TempDirGuard::new("mycel-gw-oidc");
        let token_path = dir.path.join("oidc.token");

        let client = UpstreamGatewayClient::new(UpstreamGatewayConfig {
            enabled: true,
            url: Some("https://gw.example.com".to_string()),
            auth_mode: UpstreamAuthMode::OidcTokenFile,
            token_file: Some(token_path.to_string_lossy().to_string()),
            ..Default::default()
        })
        .unwrap();

        // Missing file returns an error.
        assert!(client.resolve_token().is_err());

        // Initial token written with trailing newline.
        std::fs::write(&token_path, "oidc-jwt-v1\n").unwrap();
        assert_eq!(
            client.resolve_token().unwrap().as_deref(),
            Some("oidc-jwt-v1")
        );
        let h1 = client.build_headers().unwrap();
        assert_eq!(
            h1.get(AUTHORIZATION).unwrap().to_str().unwrap(),
            "Bearer oidc-jwt-v1"
        );

        // External SSO refresher rotates the token file on disk; the existing
        // client must pick up the new token immediately without restart.
        std::fs::write(&token_path, "  oidc-jwt-v2\r\n").unwrap();
        assert_eq!(
            client.resolve_token().unwrap().as_deref(),
            Some("oidc-jwt-v2")
        );
        assert_eq!(
            client.resolve_token_async().await.unwrap().as_deref(),
            Some("oidc-jwt-v2")
        );
        let h2 = client.build_headers_async().await.unwrap();
        assert_eq!(
            h2.get(AUTHORIZATION).unwrap().to_str().unwrap(),
            "Bearer oidc-jwt-v2"
        );

        // Empty token file returns an error.
        std::fs::write(&token_path, "   \n").unwrap();
        assert!(client.resolve_token().is_err());
        assert!(client.resolve_token_async().await.is_err());
    }

    #[test]
    fn test_org_team_user_header_injection_and_mtls_mode() {
        let env_key = unique_env_name("HEADERS");
        let _guard = EnvVarGuard::set(env_key.clone(), "short-lived-token");

        let client = UpstreamGatewayClient::new(UpstreamGatewayConfig {
            enabled: true,
            url: Some("https://gw.example.com".to_string()),
            auth_mode: UpstreamAuthMode::BearerToken,
            token_env: Some(env_key),
            org_id: Some(" org-acme ".to_string()),
            team_id: Some("team-platform".to_string()),
            user_id: Some("alice@acme.test".to_string()),
            ..Default::default()
        })
        .unwrap();

        let headers = client.build_headers().unwrap();
        assert_eq!(
            headers.get(AUTHORIZATION).unwrap().to_str().unwrap(),
            "Bearer short-lived-token"
        );
        assert_eq!(
            headers.get(HEADER_ORG_ID).unwrap().to_str().unwrap(),
            "org-acme"
        );
        assert_eq!(
            headers.get(HEADER_TEAM_ID).unwrap().to_str().unwrap(),
            "team-platform"
        );
        assert_eq!(
            headers.get(HEADER_USER_ID).unwrap().to_str().unwrap(),
            "alice@acme.test"
        );

        // Whitespace-only identity fields are omitted; mTLS without token omits Authorization.
        let mtls_client = UpstreamGatewayClient::new(UpstreamGatewayConfig {
            enabled: true,
            url: Some("https://gw.example.com".to_string()),
            auth_mode: UpstreamAuthMode::Mtls,
            org_id: Some("org-only".to_string()),
            team_id: Some("   ".to_string()),
            user_id: None,
            ..Default::default()
        })
        .unwrap();
        let mtls_headers = mtls_client.build_headers().unwrap();
        assert!(mtls_headers.get(AUTHORIZATION).is_none());
        assert_eq!(
            mtls_headers.get(HEADER_ORG_ID).unwrap().to_str().unwrap(),
            "org-only"
        );
        assert!(mtls_headers.get(HEADER_TEAM_ID).is_none());
        assert!(mtls_headers.get(HEADER_USER_ID).is_none());

        // Header injection characters are rejected.
        let bad_hdr_client = UpstreamGatewayClient::new(UpstreamGatewayConfig {
            enabled: true,
            url: Some("https://gw.example.com".to_string()),
            auth_mode: UpstreamAuthMode::Mtls,
            org_id: Some("org\r\nEvil: 1".to_string()),
            ..Default::default()
        })
        .unwrap();
        assert!(bad_hdr_client.build_headers().is_err());
    }

    #[tokio::test]
    async fn test_gateway_forward_json_over_loopback_http() {
        let dir = TempDirGuard::new("mycel-gw-http");
        let token_path = dir.path.join("token");
        std::fs::write(&token_path, "gateway-oidc-tok-99\n").unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let req = read_one_http_request(&mut sock).await;
            sock.write_all(
                b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: 11\r\n\r\n{\"ok\":true}",
            )
            .await
            .unwrap();
            let _ = sock.shutdown().await;
            req
        });

        let client = UpstreamGatewayClient::new(UpstreamGatewayConfig {
            enabled: true,
            url: Some(format!("http://{addr}")),
            auth_mode: UpstreamAuthMode::OidcTokenFile,
            token_file: Some(token_path.to_string_lossy().to_string()),
            org_id: Some("org-1".to_string()),
            team_id: Some("team-2".to_string()),
            user_id: Some("user-3".to_string()),
            ..Default::default()
        })
        .unwrap();

        let resp = client
            .forward_json(
                ProxyProtocol::AnthropicMessages,
                &serde_json::json!({"model": "claude-sonnet-4", "messages": []}),
            )
            .await
            .unwrap();
        assert_eq!(resp.status().as_u16(), 200);

        let (req_line, headers, body) = server.await.unwrap();
        assert!(req_line.starts_with("POST /v1/messages "));
        assert_eq!(
            headers.get("authorization").map(String::as_str),
            Some("Bearer gateway-oidc-tok-99")
        );
        assert_eq!(
            headers.get("x-mycel-org-id").map(String::as_str),
            Some("org-1")
        );
        assert_eq!(
            headers.get("x-mycel-team-id").map(String::as_str),
            Some("team-2")
        );
        assert_eq!(
            headers.get("x-mycel-user-id").map(String::as_str),
            Some("user-3")
        );
        let parsed_body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(parsed_body["model"], "claude-sonnet-4");
    }

    #[test]
    fn test_audit_shipper_bounded_queue_drops_oldest_and_redacts() {
        let client = UpstreamGatewayClient::new(UpstreamGatewayConfig {
            enabled: true,
            url: Some("https://gw.example.com".to_string()),
            auth_mode: UpstreamAuthMode::Mtls,
            forward_audit_events: true,
            ..Default::default()
        })
        .unwrap();

        let shipper = AuditShipper::new(client, 2, 3);

        for i in 1..=5 {
            let mut ev = AuditEvent::new("inference", "allowed");
            ev.client_id = format!("client-{i}");
            if i == 5 {
                ev.outcome = "allowed sk-proj-supersecretkey123456".to_string();
                ev.approval_id = Some("AKIAIOSFODNN7EXAMPLE".to_string());
            }
            assert!(shipper.enqueue(ev));
        }

        assert_eq!(shipper.queued_len(), 3);
        assert_eq!(shipper.dropped_total(), 2);

        let queued = shipper.queued_snapshot();
        let clients: Vec<&str> = queued.iter().map(|e| e.client_id.as_str()).collect();
        assert_eq!(clients, vec!["client-3", "client-4", "client-5"]);

        // Secret material was scrubbed before entering the shipping queue.
        let latest = &queued[2];
        assert!(!latest.outcome.contains("sk-proj-supersecretkey123456"));
        assert!(latest.outcome.contains("[REDACTED]"));
        assert_eq!(latest.approval_id.as_deref(), Some("[REDACTED]"));
    }

    #[tokio::test]
    async fn test_audit_shipper_batching_and_http_post() {
        let env_key = unique_env_name("AUDIT_BATCH");
        let _guard = EnvVarGuard::set(env_key.clone(), "audit-bearer-tok");

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        // Expect 3 batches for 5 events with max_batch_size = 2: sizes 2, 2, 1.
        let server = tokio::spawn(async move {
            let mut captured = Vec::new();
            for _ in 0..3 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let req = read_one_http_request(&mut sock).await;
                sock.write_all(
                    b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 2\r\n\r\n{}",
                )
                .await
                .unwrap();
                let _ = sock.shutdown().await;
                captured.push(req);
            }
            captured
        });

        let client = UpstreamGatewayClient::new(UpstreamGatewayConfig {
            enabled: true,
            url: Some(format!("http://{addr}")),
            auth_mode: UpstreamAuthMode::BearerToken,
            token_env: Some(env_key),
            org_id: Some("org-audit".to_string()),
            team_id: Some("team-sec".to_string()),
            user_id: Some("bob".to_string()),
            forward_audit_events: true,
            ..Default::default()
        })
        .unwrap();

        let shipper = AuditShipper::new(client, 2, 10);
        for i in 1..=5 {
            let mut ev = AuditEvent::new("inference", "allowed");
            ev.client_id = format!("harness-{i}");
            ev.model = if i == 2 {
                "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.sig123456".to_string()
            } else {
                "gpt-4o-mini".to_string()
            };
            assert!(shipper.enqueue(ev));
        }

        // First flush ships batch of 2.
        assert_eq!(shipper.flush_batch().await.unwrap(), 2);
        assert_eq!(shipper.queued_len(), 3);
        assert_eq!(shipper.shipped_total(), 2);

        // Flush remaining 3 events (batches of 2 + 1).
        assert_eq!(shipper.flush_all().await.unwrap(), 3);
        assert_eq!(shipper.queued_len(), 0);
        assert_eq!(shipper.shipped_total(), 5);
        assert_eq!(shipper.flush_batch().await.unwrap(), 0);

        let requests = server.await.unwrap();
        assert_eq!(requests.len(), 3);

        let batch_sizes: Vec<usize> = requests
            .iter()
            .map(|(req_line, headers, body)| {
                assert!(req_line.starts_with("POST /v1/audit/events "));
                assert_eq!(
                    headers.get("authorization").map(String::as_str),
                    Some("Bearer audit-bearer-tok")
                );
                assert_eq!(
                    headers.get("x-mycel-org-id").map(String::as_str),
                    Some("org-audit")
                );
                assert_eq!(
                    headers.get("x-mycel-team-id").map(String::as_str),
                    Some("team-sec")
                );
                assert_eq!(
                    headers.get("x-mycel-user-id").map(String::as_str),
                    Some("bob")
                );

                let raw_body = String::from_utf8_lossy(body);
                assert!(!raw_body.contains("eyJhbGciOiJIUzI1NiJ9"));
                let payload: AuditBatchPayload = serde_json::from_slice(body).unwrap();
                payload.events.len()
            })
            .collect();
        assert_eq!(batch_sizes, vec![2, 2, 1]);
    }

    #[tokio::test]
    async fn test_audit_shipper_disabled_and_error_requeue() {
        // Disabled when forward_audit_events is false (zero I/O).
        let disabled_gw = UpstreamGatewayClient::new(UpstreamGatewayConfig {
            enabled: true,
            url: Some("http://127.0.0.1:9".to_string()),
            auth_mode: UpstreamAuthMode::Mtls,
            forward_audit_events: false,
            ..Default::default()
        })
        .unwrap();
        let disabled_shipper = AuditShipper::with_defaults(disabled_gw);
        assert!(!disabled_shipper.is_enabled());
        assert!(!disabled_shipper.enqueue(AuditEvent::new("inference", "allowed")));
        assert_eq!(disabled_shipper.queued_len(), 0);
        assert_eq!(disabled_shipper.flush_all().await.unwrap(), 0);

        // HTTP 500 error returns Err and re-queues failed batch without exceeding max_queue_size.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let _ = read_one_http_request(&mut sock).await;
            sock.write_all(
                b"HTTP/1.1 500 Internal Server Error\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
            )
            .await
            .unwrap();
            let _ = sock.shutdown().await;
        });

        let gw = UpstreamGatewayClient::new(UpstreamGatewayConfig {
            enabled: true,
            url: Some(format!("http://{addr}")),
            auth_mode: UpstreamAuthMode::Mtls,
            forward_audit_events: true,
            ..Default::default()
        })
        .unwrap();
        let shipper = AuditShipper::new(gw, 2, 4);
        for i in 1..=3 {
            let mut ev = AuditEvent::new("inference", "allowed");
            ev.client_id = format!("c-{i}");
            assert!(shipper.enqueue(ev));
        }

        let err = shipper.flush_all().await.unwrap_err();
        assert!(err.to_string().contains("500"));
        assert_eq!(shipper.shipped_total(), 0);
        assert_eq!(shipper.queued_len(), 3);
        let clients: Vec<String> = shipper
            .queued_snapshot()
            .into_iter()
            .map(|e| e.client_id)
            .collect();
        assert_eq!(clients, vec!["c-1", "c-2", "c-3"]);

        server.await.unwrap();
    }
}
