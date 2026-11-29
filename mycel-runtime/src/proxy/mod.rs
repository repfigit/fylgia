//! Authenticated loopback HTTP/1.1 multi-protocol LLM proxy.
//!
//! Exposes `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/responses`,
//! and `POST /v1/messages` on a loopback-enforced TCP listener, authenticating
//! callers with constant-time token checks (`Authorization: Bearer` or
//! `x-api-key`) and delegating routing/spend-governed execution to
//! [`crate::ai::AiRouter`].

pub mod gateway;
pub mod protocol;

use std::collections::HashMap;
use std::net::SocketAddr;
use std::pin::Pin;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use futures::Stream;
use futures_util::StreamExt;
use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tracing::{debug, info, warn};

use crate::policy::dlp::{DlpAction, DlpRedactionMap, DlpScanner};

pub use protocol::ProxyProtocol;

const MAX_HEADER_BYTES: usize = 16 * 1024;
pub const DEFAULT_MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_MAX_TOKENS: u32 = 1024;
const DEFAULT_ANTHROPIC_MAX_TOKENS: u32 = 4096;

fn default_max_body_bytes() -> usize {
    DEFAULT_MAX_BODY_BYTES
}

/// Execution mode for a configured proxy client.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ClientMode {
    #[default]
    Interactive,
    Unattended,
}

/// Configuration for a single authenticated proxy client.
///
/// Supports both `[[proxy.clients]]` array entries (`name`, `key`, `key_env`)
/// and `[proxy.clients.<client_id>]` table entries (`token`, `token_env`,
/// `dlp_action`, `allowed_tiers`).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ProxyClientConfig {
    #[serde(default)]
    pub name: String,
    #[serde(default, alias = "token")]
    pub key: String,
    #[serde(default, alias = "token_env")]
    pub key_env: String,
    #[serde(default)]
    pub mode: ClientMode,
    #[serde(default)]
    pub hard_ceiling_daily_usd: Option<f64>,
    #[serde(default)]
    pub dlp_action: Option<DlpAction>,
    #[serde(default)]
    pub allowed_tiers: Option<Vec<String>>,
}

fn deserialize_proxy_clients<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<ProxyClientConfig>, D::Error>
where
    D: Deserializer<'de>,
{
    struct ProxyClientsVisitor;

    impl<'de> Visitor<'de> for ProxyClientsVisitor {
        type Value = Vec<ProxyClientConfig>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("a sequence or map of proxy client configurations")
        }

        fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let mut out = Vec::new();
            while let Some(client) = seq.next_element::<ProxyClientConfig>()? {
                out.push(client);
            }
            Ok(out)
        }

        fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: MapAccess<'de>,
        {
            let mut out = Vec::new();
            while let Some((client_id, mut client)) =
                map.next_entry::<String, ProxyClientConfig>()?
            {
                if client.name.is_empty() {
                    client.name = client_id;
                }
                out.push(client);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_any(ProxyClientsVisitor)
}

/// Configuration for the loopback HTTP/1.1 LLM proxy server.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProxyConfig {
    pub enabled: bool,
    pub listen_addr: String,
    pub allow_non_loopback: bool,
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: usize,
    #[serde(default)]
    pub token: String,
    #[serde(default)]
    pub token_env: String,
    #[serde(default, deserialize_with = "deserialize_proxy_clients")]
    pub clients: Vec<ProxyClientConfig>,
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            listen_addr: "127.0.0.1:11435".to_string(),
            allow_non_loopback: false,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            token: String::new(),
            token_env: String::new(),
            clients: Vec::new(),
        }
    }
}

impl ProxyConfig {
    /// Return the effective maximum request body size in bytes.
    pub fn effective_max_body_bytes(&self) -> usize {
        if self.max_body_bytes == 0 {
            DEFAULT_MAX_BODY_BYTES
        } else {
            self.max_body_bytes
        }
    }
}

/// Resolved identity and per-client policy for an authenticated proxy request.
#[derive(Debug, Clone, PartialEq)]
pub struct AuthenticatedClient {
    pub client_id: String,
    pub mode: ClientMode,
    pub hard_ceiling_daily_usd: Option<f64>,
    pub dlp_action: Option<DlpAction>,
    pub allowed_tiers: Option<Vec<String>>,
    pub is_global_token: bool,
}

/// Full-fidelity request passed from protocol handlers to [`crate::ai::AiRouter`].
#[derive(Debug, Clone, Default)]
pub struct ProxyRequest {
    pub client_name: String,
    pub client_mode: ClientMode,
    pub client_hard_ceiling_usd: Option<f64>,
    pub dlp_action: Option<DlpAction>,
    pub allowed_tiers: Option<Vec<String>>,
    pub protocol: ProxyProtocol,
    pub requested_model: String,
    pub raw_payload: serde_json::Value,
    pub passthrough_headers: HashMap<String, String>,
    pub routing_query: String,
    pub routing_context: String,
    pub estimated_prompt_tokens: usize,
    pub max_tokens: u32,
    pub stream: bool,
    pub has_tools: bool,
}

/// Metadata attached to successful proxy responses and `X-Mycel-*` headers.
#[derive(Debug, Clone)]
pub struct ProxyMetadata {
    pub tier: String,
    pub model: String,
    pub budget_state: String,
    pub spend_today_usd: f64,
    pub downshifted: bool,
    pub dlp_hits: usize,
}

/// Outcome returned by [`crate::ai::AiRouter::execute_proxy_request`].
pub enum ProxyExecutionOutcome {
    Complete {
        meta: ProxyMetadata,
        status_code: u16,
        content_type: String,
        body: Vec<u8>,
    },
    Stream {
        meta: ProxyMetadata,
        content_type: String,
        stream: Pin<Box<dyn Stream<Item = Result<Vec<u8>>> + Send>>,
    },
    PaymentRequired {
        error_type: String,
        message: String,
        approval_id: Option<String>,
        choices: Vec<String>,
    },
    ServiceError {
        status_code: u16,
        message: String,
    },
}

/// Pure-Rust HTTP/1.1 loopback proxy server.
pub struct ProxyServer {
    listener: TcpListener,
    bound_addr: SocketAddr,
    config: ProxyConfig,
    ai_router: crate::ai::AiRouter,
    shutdown_tx: watch::Sender<bool>,
}

impl ProxyServer {
    /// Bind the proxy listener after validating `listen_addr` and loopback policy.
    pub async fn bind(config: ProxyConfig, ai_router: crate::ai::AiRouter) -> Result<Self> {
        let addr: SocketAddr = config
            .listen_addr
            .parse()
            .with_context(|| format!("invalid proxy listen_addr '{}'", config.listen_addr))?;

        if !addr.ip().is_loopback() && !config.allow_non_loopback {
            return Err(anyhow!(
                "refusing to bind proxy on non-loopback address {} when allow_non_loopback is false",
                addr
            ));
        }

        let listener = TcpListener::bind(addr)
            .await
            .with_context(|| format!("failed to bind proxy listener on {addr}"))?;
        let bound_addr = listener
            .local_addr()
            .context("failed to read bound proxy socket address")?;
        let (shutdown_tx, _) = watch::channel(false);

        info!(addr = %bound_addr, "Mycel HTTP/1.1 proxy bound");
        Ok(Self {
            listener,
            bound_addr,
            config,
            ai_router,
            shutdown_tx,
        })
    }

    /// Return the actual bound socket address.
    #[allow(dead_code)]
    pub fn local_addr(&self) -> SocketAddr {
        self.bound_addr
    }

    /// Signal the accept loop to stop accepting new connections.
    pub fn shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
    }

    /// Run the HTTP/1.1 accept loop until [`ProxyServer::shutdown`] is called.
    pub async fn run(&self) -> Result<()> {
        let mut shutdown_rx = self.shutdown_tx.subscribe();
        let config = std::sync::Arc::new(self.config.clone());

        loop {
            if *shutdown_rx.borrow() {
                break;
            }

            tokio::select! {
                changed = shutdown_rx.changed() => {
                    if changed.is_err() || *shutdown_rx.borrow() {
                        break;
                    }
                }
                accepted = self.listener.accept() => {
                    match accepted {
                        Ok((stream, peer_addr)) => {
                            let cfg = std::sync::Arc::clone(&config);
                            let router = self.ai_router.clone();
                            tokio::spawn(async move {
                                if let Err(err) = handle_connection(stream, &cfg, &router).await {
                                    debug!(peer = %peer_addr, error = %err, "proxy connection ended with error");
                                }
                            });
                        }
                        Err(err) => {
                            warn!(error = %err, "proxy accept failed");
                        }
                    }
                }
            }
        }

        info!(addr = %self.bound_addr, "Mycel HTTP/1.1 proxy stopped");
        Ok(())
    }
}

#[derive(Debug)]
struct ParsedHttpRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

#[derive(Debug)]
enum ReadRequestError {
    CleanEof,
    BadRequest(String),
    HeaderTooLarge,
    PayloadTooLarge,
    Timeout,
    Io(std::io::Error),
}

async fn handle_connection(
    mut stream: TcpStream,
    config: &ProxyConfig,
    ai_router: &crate::ai::AiRouter,
) -> Result<()> {
    let max_body_bytes = config.effective_max_body_bytes();
    let req = match read_http_request(&mut stream, max_body_bytes).await {
        Ok(req) => req,
        Err(ReadRequestError::CleanEof) => return Ok(()),
        Err(ReadRequestError::BadRequest(msg)) => {
            write_json_error(
                &mut stream,
                false,
                400,
                "invalid_request_error",
                "bad_request",
                &msg,
            )
            .await?;
            return Ok(());
        }
        Err(ReadRequestError::HeaderTooLarge) => {
            write_json_error(
                &mut stream,
                false,
                431,
                "invalid_request_error",
                "headers_too_large",
                "Request headers exceed 16 KiB limit",
            )
            .await?;
            return Ok(());
        }
        Err(ReadRequestError::PayloadTooLarge) => {
            let msg = format!("Request body exceeds {} byte limit", max_body_bytes);
            write_json_error(
                &mut stream,
                false,
                413,
                "invalid_request_error",
                "payload_too_large",
                &msg,
            )
            .await?;
            return Ok(());
        }
        Err(ReadRequestError::Timeout) => {
            write_json_error(
                &mut stream,
                false,
                408,
                "invalid_request_error",
                "request_timeout",
                "Timed out reading HTTP request",
            )
            .await?;
            return Ok(());
        }
        Err(ReadRequestError::Io(err)) => return Err(err.into()),
    };

    let is_anthropic = req.path == "/v1/messages";
    let Some(client) = authenticate_proxy_request(&req.headers, config) else {
        write_unauthorized(&mut stream, is_anthropic).await?;
        return Ok(());
    };

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/v1/models") => {
            handle_models(&mut stream, ai_router).await?;
        }
        ("POST", "/v1/chat/completions") => {
            handle_proxy_endpoint(
                &mut stream,
                &client,
                ProxyProtocol::OpenAiChat,
                &req.headers,
                &req.body,
                ai_router,
            )
            .await?;
        }
        ("POST", "/v1/responses") => {
            handle_proxy_endpoint(
                &mut stream,
                &client,
                ProxyProtocol::OpenAiResponses,
                &req.headers,
                &req.body,
                ai_router,
            )
            .await?;
        }
        ("POST", "/v1/messages") => {
            handle_proxy_endpoint(
                &mut stream,
                &client,
                ProxyProtocol::AnthropicMessages,
                &req.headers,
                &req.body,
                ai_router,
            )
            .await?;
        }
        (_, "/v1/models")
        | (_, "/v1/chat/completions")
        | (_, "/v1/responses")
        | (_, "/v1/messages") => {
            write_json_error(
                &mut stream,
                is_anthropic,
                405,
                "invalid_request_error",
                "method_not_allowed",
                "Method not allowed for this endpoint",
            )
            .await?;
        }
        _ => {
            write_json_error(
                &mut stream,
                false,
                404,
                "invalid_request_error",
                "not_found",
                "Unknown endpoint",
            )
            .await?;
        }
    }

    Ok(())
}

async fn read_http_request<S>(
    stream: &mut S,
    max_body_bytes: usize,
) -> std::result::Result<ParsedHttpRequest, ReadRequestError>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let mut buf = Vec::with_capacity(2048);
    let mut tmp = [0u8; 4096];

    let header_end = loop {
        if let Some(pos) = find_header_end(&buf) {
            break pos;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err(ReadRequestError::HeaderTooLarge);
        }

        let n = tokio::time::timeout(IO_TIMEOUT, stream.read(&mut tmp))
            .await
            .map_err(|_| ReadRequestError::Timeout)?
            .map_err(ReadRequestError::Io)?;

        if n == 0 {
            if buf.is_empty() {
                return Err(ReadRequestError::CleanEof);
            }
            return Err(ReadRequestError::BadRequest(
                "Unexpected EOF while reading headers".to_string(),
            ));
        }

        buf.extend_from_slice(&tmp[..n]);
        if buf.len() > MAX_HEADER_BYTES && find_header_end(&buf).is_none() {
            return Err(ReadRequestError::HeaderTooLarge);
        }
    };

    let header_bytes = &buf[..header_end];
    let header_str = std::str::from_utf8(header_bytes)
        .map_err(|_| ReadRequestError::BadRequest("Headers must be valid UTF-8".to_string()))?;

    let mut lines = header_str.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| ReadRequestError::BadRequest("Missing request line".to_string()))?;

    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| ReadRequestError::BadRequest("Missing HTTP method".to_string()))?
        .to_string();
    let raw_target = parts
        .next()
        .ok_or_else(|| ReadRequestError::BadRequest("Missing request target".to_string()))?;
    let version = parts
        .next()
        .ok_or_else(|| ReadRequestError::BadRequest("Missing HTTP version".to_string()))?;
    if !version.starts_with("HTTP/1.") {
        return Err(ReadRequestError::BadRequest(format!(
            "Unsupported HTTP version: {version}"
        )));
    }
    if parts.next().is_some() {
        return Err(ReadRequestError::BadRequest(
            "Malformed HTTP request line".to_string(),
        ));
    }

    let path = normalize_request_path(raw_target);

    let mut headers = HashMap::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| ReadRequestError::BadRequest("Malformed header line".to_string()))?;
        let key = name.trim().to_ascii_lowercase();
        let val = value.trim().to_string();
        if key == "content-length" {
            if let Some(prev) = headers.get(&key) {
                if prev != &val {
                    return Err(ReadRequestError::BadRequest(
                        "Conflicting Content-Length headers".to_string(),
                    ));
                }
            }
            headers.insert(key, val);
        } else if let Some(existing) = headers.get_mut(&key) {
            if matches!(key.as_str(), "transfer-encoding" | "anthropic-beta") && !val.is_empty() {
                existing.push_str(", ");
                existing.push_str(&val);
            } else {
                *existing = val;
            }
        } else {
            headers.insert(key, val);
        }
    }

    let is_chunked = if let Some(te) = headers.get("transfer-encoding") {
        let tokens: Vec<String> = te
            .split(',')
            .map(|t| t.trim().to_ascii_lowercase())
            .filter(|t| !t.is_empty())
            .collect();
        if tokens.last().map(String::as_str) == Some("chunked") {
            true
        } else if tokens.is_empty() || tokens == ["identity"] {
            false
        } else {
            return Err(ReadRequestError::BadRequest(format!(
                "Unsupported Transfer-Encoding: {te}"
            )));
        }
    } else {
        false
    };

    let expect_continue = headers
        .get("expect")
        .is_some_and(|v| v.eq_ignore_ascii_case("100-continue"));

    let body_start = header_end + 4;
    let body = if is_chunked {
        if expect_continue {
            tokio::time::timeout(
                IO_TIMEOUT,
                stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n"),
            )
            .await
            .map_err(|_| ReadRequestError::Timeout)?
            .map_err(ReadRequestError::Io)?;
            let _ = stream.flush().await;
        }
        read_chunked_body(stream, &buf[body_start..], max_body_bytes).await?
    } else {
        let content_length = match headers.get("content-length") {
            Some(raw_len) => raw_len.parse::<usize>().map_err(|_| {
                ReadRequestError::BadRequest("Invalid Content-Length header".to_string())
            })?,
            None => 0,
        };

        if content_length > max_body_bytes {
            return Err(ReadRequestError::PayloadTooLarge);
        }

        if expect_continue && content_length > 0 {
            tokio::time::timeout(
                IO_TIMEOUT,
                stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n"),
            )
            .await
            .map_err(|_| ReadRequestError::Timeout)?
            .map_err(ReadRequestError::Io)?;
            let _ = stream.flush().await;
        }

        let mut body = Vec::with_capacity(content_length);
        if buf.len() > body_start {
            let already = &buf[body_start..];
            let take = already.len().min(content_length);
            body.extend_from_slice(&already[..take]);
        }

        while body.len() < content_length {
            let remaining = content_length - body.len();
            let to_read = remaining.min(tmp.len());
            let n = tokio::time::timeout(IO_TIMEOUT, stream.read(&mut tmp[..to_read]))
                .await
                .map_err(|_| ReadRequestError::Timeout)?
                .map_err(ReadRequestError::Io)?;
            if n == 0 {
                return Err(ReadRequestError::BadRequest(
                    "Unexpected EOF while reading request body".to_string(),
                ));
            }
            body.extend_from_slice(&tmp[..n]);
        }
        body
    };

    Ok(ParsedHttpRequest {
        method,
        path,
        headers,
        body,
    })
}

fn normalize_request_path(raw_target: &str) -> String {
    let without_scheme = if let Some(rest) = raw_target
        .strip_prefix("http://")
        .or_else(|| raw_target.strip_prefix("https://"))
    {
        match rest.find('/') {
            Some(idx) => &rest[idx..],
            None => "/",
        }
    } else {
        raw_target
    };
    without_scheme
        .split_once('?')
        .map(|(p, _)| p)
        .unwrap_or(without_scheme)
        .to_string()
}

async fn read_chunked_body<S>(
    stream: &mut S,
    initial: &[u8],
    max_body_bytes: usize,
) -> std::result::Result<Vec<u8>, ReadRequestError>
where
    S: AsyncRead + Unpin,
{
    let mut pending = initial.to_vec();
    let mut decoded = Vec::new();
    let mut tmp = [0u8; 8192];

    loop {
        let line_end = loop {
            if let Some(pos) = find_crlf(&pending) {
                break pos;
            }
            if pending.len() > MAX_HEADER_BYTES {
                return Err(ReadRequestError::BadRequest(
                    "Chunk size line exceeds maximum length".to_string(),
                ));
            }
            let n = tokio::time::timeout(IO_TIMEOUT, stream.read(&mut tmp))
                .await
                .map_err(|_| ReadRequestError::Timeout)?
                .map_err(ReadRequestError::Io)?;
            if n == 0 {
                return Err(ReadRequestError::BadRequest(
                    "Unexpected EOF while reading chunk size".to_string(),
                ));
            }
            pending.extend_from_slice(&tmp[..n]);
        };

        let size_line = std::str::from_utf8(&pending[..line_end])
            .map_err(|_| ReadRequestError::BadRequest("Invalid UTF-8 in chunk size".to_string()))?;
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        if size_hex.is_empty() {
            return Err(ReadRequestError::BadRequest(
                "Empty chunk size line".to_string(),
            ));
        }
        let chunk_size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| ReadRequestError::BadRequest(format!("Invalid chunk size: {size_hex}")))?;
        pending.drain(..line_end + 2);

        if chunk_size == 0 {
            // Consume trailer section until empty CRLF line.
            let mut trailer_bytes = 0usize;
            loop {
                let trailer_end = loop {
                    if let Some(pos) = find_crlf(&pending) {
                        break pos;
                    }
                    if trailer_bytes + pending.len() > MAX_HEADER_BYTES {
                        return Err(ReadRequestError::HeaderTooLarge);
                    }
                    let n = tokio::time::timeout(IO_TIMEOUT, stream.read(&mut tmp))
                        .await
                        .map_err(|_| ReadRequestError::Timeout)?
                        .map_err(ReadRequestError::Io)?;
                    if n == 0 {
                        return Err(ReadRequestError::BadRequest(
                            "Unexpected EOF while reading chunk trailers".to_string(),
                        ));
                    }
                    pending.extend_from_slice(&tmp[..n]);
                };
                if trailer_end == 0 {
                    pending.drain(..2);
                    break;
                }
                trailer_bytes += trailer_end + 2;
                if trailer_bytes > MAX_HEADER_BYTES {
                    return Err(ReadRequestError::HeaderTooLarge);
                }
                pending.drain(..trailer_end + 2);
            }
            return Ok(decoded);
        }

        let new_total = decoded
            .len()
            .checked_add(chunk_size)
            .ok_or(ReadRequestError::PayloadTooLarge)?;
        if new_total > max_body_bytes {
            return Err(ReadRequestError::PayloadTooLarge);
        }

        let needed = chunk_size + 2;
        while pending.len() < needed {
            let n = tokio::time::timeout(IO_TIMEOUT, stream.read(&mut tmp))
                .await
                .map_err(|_| ReadRequestError::Timeout)?
                .map_err(ReadRequestError::Io)?;
            if n == 0 {
                return Err(ReadRequestError::BadRequest(
                    "Unexpected EOF while reading chunk data".to_string(),
                ));
            }
            pending.extend_from_slice(&tmp[..n]);
        }

        if &pending[chunk_size..chunk_size + 2] != b"\r\n" {
            return Err(ReadRequestError::BadRequest(
                "Missing CRLF after chunk payload".to_string(),
            ));
        }
        decoded.extend_from_slice(&pending[..chunk_size]);
        pending.drain(..needed);
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn find_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(2).position(|w| w == b"\r\n")
}

/// Constant-time byte-slice comparison that folds length mismatch into the accumulator.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let max_len = a.len().max(b.len());
    let mut diff = a.len() ^ b.len();
    for i in 0..max_len {
        let ba = a.get(i).copied().unwrap_or(0);
        let bb = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(ba ^ bb);
    }
    diff == 0
}

fn resolve_client_token(client: &ProxyClientConfig) -> Option<String> {
    if !client.key.is_empty() {
        return Some(client.key.clone());
    }
    if !client.key_env.is_empty() {
        if let Ok(val) = std::env::var(&client.key_env) {
            if !val.is_empty() {
                return Some(val);
            }
        }
    }
    None
}

fn resolve_global_token(config: &ProxyConfig) -> Option<String> {
    if !config.token.is_empty() {
        return Some(config.token.clone());
    }
    if !config.token_env.is_empty() {
        if let Ok(val) = std::env::var(&config.token_env) {
            if !val.is_empty() {
                return Some(val);
            }
        }
    }
    None
}

fn extract_bearer_token(headers: &HashMap<String, String>) -> Option<&str> {
    let auth = headers.get("authorization")?.trim();
    let (scheme, token) = auth.split_once(char::is_whitespace)?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let token = token.trim();
    if token.is_empty() {
        return None;
    }
    Some(token)
}

fn extract_client_token(headers: &HashMap<String, String>) -> Option<&str> {
    extract_bearer_token(headers).or_else(|| {
        headers
            .get("x-api-key")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
    })
}

#[cfg(test)]
fn authenticate_request<'a>(
    headers: &HashMap<String, String>,
    clients: &'a [ProxyClientConfig],
) -> Option<&'a ProxyClientConfig> {
    if clients.is_empty() {
        return None;
    }
    let provided = extract_client_token(headers)?;
    let mut matched: Option<&'a ProxyClientConfig> = None;
    for client in clients {
        if let Some(expected) = resolve_client_token(client) {
            if constant_time_eq(provided.as_bytes(), expected.as_bytes()) && matched.is_none() {
                matched = Some(client);
            }
        }
    }
    matched
}

fn authenticate_proxy_request(
    headers: &HashMap<String, String>,
    config: &ProxyConfig,
) -> Option<AuthenticatedClient> {
    let provided = extract_client_token(headers)?;

    let mut matched_client: Option<&ProxyClientConfig> = None;
    for client in &config.clients {
        if let Some(expected) = resolve_client_token(client) {
            if constant_time_eq(provided.as_bytes(), expected.as_bytes())
                && matched_client.is_none()
            {
                matched_client = Some(client);
            }
        }
    }

    let matched_global = resolve_global_token(config)
        .is_some_and(|expected| constant_time_eq(provided.as_bytes(), expected.as_bytes()));

    if let Some(client) = matched_client {
        return Some(AuthenticatedClient {
            client_id: client.name.clone(),
            mode: client.mode,
            hard_ceiling_daily_usd: client.hard_ceiling_daily_usd,
            dlp_action: client.dlp_action,
            allowed_tiers: client.allowed_tiers.clone(),
            is_global_token: false,
        });
    }

    if matched_global {
        let hinted_id = headers
            .get("x-mycel-client-id")
            .or_else(|| headers.get("x-mycel-client"))
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && s.len() <= 64)
            .unwrap_or("global");
        return Some(AuthenticatedClient {
            client_id: hinted_id.to_string(),
            mode: ClientMode::Interactive,
            hard_ceiling_daily_usd: None,
            dlp_action: None,
            allowed_tiers: None,
            is_global_token: true,
        });
    }

    None
}

async fn handle_models(stream: &mut TcpStream, ai_router: &crate::ai::AiRouter) -> Result<()> {
    let mut ids = vec![
        "mycel/auto".to_string(),
        "mycel/local".to_string(),
        "mycel/cheap".to_string(),
        "mycel/frontier".to_string(),
    ];

    let local = ai_router.local_model().trim().to_string();
    if !local.is_empty() && !ids.iter().any(|existing| existing == &local) {
        ids.push(local);
    }

    if let Some((_provider, cloud_model)) = ai_router.active_cloud_selection().await {
        let trimmed = cloud_model.trim().to_string();
        if !trimmed.is_empty() && !ids.iter().any(|existing| existing == &trimmed) {
            ids.push(trimmed);
        }
    }

    let data: Vec<serde_json::Value> = ids
        .into_iter()
        .map(|id| {
            serde_json::json!({
                "id": id,
                "object": "model",
                "created": 0,
                "owned_by": "mycel"
            })
        })
        .collect();

    let payload = serde_json::json!({
        "object": "list",
        "data": data,
    });
    let body = serde_json::to_vec(&payload)?;
    write_http_response(
        stream,
        200,
        "OK",
        &[("Content-Type", "application/json")],
        &body,
    )
    .await
}

async fn handle_proxy_endpoint(
    stream: &mut TcpStream,
    client: &AuthenticatedClient,
    protocol: ProxyProtocol,
    req_headers: &HashMap<String, String>,
    body: &[u8],
    ai_router: &crate::ai::AiRouter,
) -> Result<()> {
    let is_anthropic = protocol == ProxyProtocol::AnthropicMessages;
    let payload: serde_json::Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(err) => {
            write_json_error(
                stream,
                is_anthropic,
                400,
                "invalid_request_error",
                "invalid_json",
                &format!("Invalid JSON payload: {err}"),
            )
            .await?;
            return Ok(());
        }
    };

    if !payload.is_object() {
        write_json_error(
            stream,
            is_anthropic,
            400,
            "invalid_request_error",
            "invalid_request",
            "Request body must be a JSON object",
        )
        .await?;
        return Ok(());
    }

    match protocol {
        ProxyProtocol::OpenAiChat | ProxyProtocol::AnthropicMessages => {
            let valid_msgs = payload
                .get("messages")
                .and_then(|v| v.as_array())
                .is_some_and(|a| !a.is_empty());
            if !valid_msgs {
                write_json_error(
                    stream,
                    is_anthropic,
                    400,
                    "invalid_request_error",
                    "invalid_messages",
                    "'messages' must be a non-empty array",
                )
                .await?;
                return Ok(());
            }
        }
        ProxyProtocol::OpenAiResponses => {
            let has_input = payload.get("input").is_some_and(|v| !v.is_null());
            let has_prev = payload
                .get("previous_response_id")
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.is_empty());
            if !has_input && !has_prev {
                write_json_error(
                    stream,
                    false,
                    400,
                    "invalid_request_error",
                    "invalid_input",
                    "'input' or 'previous_response_id' is required for /v1/responses",
                )
                .await?;
                return Ok(());
            }
        }
    }

    let mut dlp_cfg = ai_router.effective_dlp_config();
    if let Some(action) = client.dlp_action {
        dlp_cfg.action = action;
    }
    if let Some(rehydrate_hdr) = req_headers.get("x-mycel-dlp-rehydrate") {
        let v = rehydrate_hdr.trim().to_ascii_lowercase();
        if matches!(v.as_str(), "1" | "true" | "yes") {
            dlp_cfg.rehydrate_responses = true;
        } else if matches!(v.as_str(), "0" | "false" | "no") {
            dlp_cfg.rehydrate_responses = false;
        }
    }

    let mut working_payload = payload.clone();
    let (dlp_hits, redaction_map) = if dlp_cfg.enabled {
        DlpScanner::new(dlp_cfg.clone()).scan_and_redact_json(&mut working_payload)
    } else {
        (Vec::new(), DlpRedactionMap::new())
    };
    let pre_dlp_hits = dlp_hits.len();

    if pre_dlp_hits > 0 {
        debug!(
            client_id = %client.client_id,
            hits = pre_dlp_hits,
            action = dlp_cfg.action.as_str(),
            "DLP detected structured secrets in proxy request"
        );
        if dlp_cfg.action == DlpAction::Block {
            let hits_str = pre_dlp_hits.to_string();
            write_json_error_with_headers(
                stream,
                is_anthropic,
                403,
                "permission_error",
                "dlp_blocked",
                &format!("Blocked by outbound DLP policy ({pre_dlp_hits} secret(s) detected)"),
                &[("X-Mycel-Dlp-Hits", hits_str.as_str())],
            )
            .await?;
            return Ok(());
        }
    }

    // For `Redact`, forward the scrubbed payload; for `LocalOnly`, keep the
    // unredacted payload since it may only execute on the local device.
    let forwarded_payload = if dlp_cfg.action == DlpAction::Redact {
        working_payload
    } else {
        payload
    };

    let requested_model = forwarded_payload
        .get("model")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("mycel/auto")
        .to_string();

    let stream_flag = forwarded_payload
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let max_tokens = match protocol {
        ProxyProtocol::OpenAiChat => forwarded_payload
            .get("max_completion_tokens")
            .or_else(|| forwarded_payload.get("max_tokens"))
            .and_then(|v| v.as_u64())
            .map(|n| n.min(u32::MAX as u64) as u32)
            .unwrap_or(DEFAULT_MAX_TOKENS),
        ProxyProtocol::OpenAiResponses => forwarded_payload
            .get("max_output_tokens")
            .or_else(|| forwarded_payload.get("max_tokens"))
            .and_then(|v| v.as_u64())
            .map(|n| n.min(u32::MAX as u64) as u32)
            .unwrap_or(DEFAULT_MAX_TOKENS),
        ProxyProtocol::AnthropicMessages => forwarded_payload
            .get("max_tokens")
            .and_then(|v| v.as_u64())
            .map(|n| n.min(u32::MAX as u64) as u32)
            .unwrap_or(DEFAULT_ANTHROPIC_MAX_TOKENS),
    };

    let has_tools = forwarded_payload
        .get("tools")
        .or_else(|| forwarded_payload.get("functions"))
        .is_some_and(|v| match v {
            serde_json::Value::Null => false,
            serde_json::Value::Array(arr) => !arr.is_empty(),
            _ => true,
        });

    let (routing_query, routing_context, estimated_prompt_tokens) =
        protocol::extract_routing_text(protocol, &forwarded_payload);

    let mut passthrough_headers = HashMap::new();
    for key in ["anthropic-version", "anthropic-beta", "openai-beta"] {
        if let Some(val) = req_headers.get(key) {
            passthrough_headers.insert(key.to_string(), val.clone());
        }
    }

    let proxy_req = ProxyRequest {
        client_name: client.client_id.clone(),
        client_mode: client.mode,
        client_hard_ceiling_usd: client.hard_ceiling_daily_usd,
        dlp_action: Some(dlp_cfg.action),
        allowed_tiers: client.allowed_tiers.clone(),
        protocol,
        requested_model,
        raw_payload: forwarded_payload,
        passthrough_headers,
        routing_query,
        routing_context,
        estimated_prompt_tokens,
        max_tokens,
        stream: stream_flag,
        has_tools,
    };

    match ai_router.execute_proxy_request(proxy_req).await {
        ProxyExecutionOutcome::Complete {
            meta,
            status_code,
            content_type,
            mut body,
        } => {
            if dlp_cfg.rehydrate_responses
                && dlp_cfg.action == DlpAction::Redact
                && !redaction_map.is_empty()
            {
                body = rehydrate_response_body(&body, &redaction_map);
            }
            let total_dlp_hits = pre_dlp_hits.max(meta.dlp_hits);
            let dlp_hits_header = total_dlp_hits.to_string();
            let spend_header = format!("{:.6}", meta.spend_today_usd);
            let downshifted_header = if meta.downshifted { "true" } else { "false" };
            let mut headers = vec![
                ("Content-Type", content_type.as_str()),
                ("X-Mycel-Tier", meta.tier.as_str()),
                ("X-Mycel-Model", meta.model.as_str()),
                ("X-Mycel-Budget-State", meta.budget_state.as_str()),
                ("X-Mycel-Spend-Today-Usd", spend_header.as_str()),
                ("X-Mycel-Downshifted", downshifted_header),
            ];
            if total_dlp_hits > 0 {
                headers.push(("X-Mycel-Dlp-Hits", dlp_hits_header.as_str()));
            }
            write_http_response(
                stream,
                status_code,
                status_reason(status_code),
                &headers,
                &body,
            )
            .await?;
        }
        ProxyExecutionOutcome::Stream {
            meta,
            content_type,
            stream: mut byte_stream,
        } => {
            let total_dlp_hits = pre_dlp_hits.max(meta.dlp_hits);
            let dlp_hits_header = total_dlp_hits.to_string();
            let spend_header = format!("{:.6}", meta.spend_today_usd);
            let downshifted_header = if meta.downshifted { "true" } else { "false" };
            let mut headers = vec![
                ("Content-Type", content_type.as_str()),
                ("Cache-Control", "no-cache"),
                ("X-Mycel-Tier", meta.tier.as_str()),
                ("X-Mycel-Model", meta.model.as_str()),
                ("X-Mycel-Budget-State", meta.budget_state.as_str()),
                ("X-Mycel-Spend-Today-Usd", spend_header.as_str()),
                ("X-Mycel-Downshifted", downshifted_header),
            ];
            if total_dlp_hits > 0 {
                headers.push(("X-Mycel-Dlp-Hits", dlp_hits_header.as_str()));
            }
            write_http_headers(stream, 200, "OK", &headers, None).await?;

            let should_rehydrate = dlp_cfg.rehydrate_responses
                && dlp_cfg.action == DlpAction::Redact
                && !redaction_map.is_empty();

            while let Some(item) = byte_stream.next().await {
                match item {
                    Ok(bytes) if !bytes.is_empty() => {
                        let out = if should_rehydrate {
                            rehydrate_sse_chunk(&bytes, &redaction_map)
                        } else {
                            bytes
                        };
                        stream.write_all(&out).await?;
                        stream.flush().await?;
                    }
                    Ok(_) => {}
                    Err(err) => {
                        let err_chunk = if is_anthropic {
                            serde_json::json!({
                                "type": "error",
                                "error": {
                                    "type": "api_error",
                                    "message": err.to_string(),
                                }
                            })
                        } else {
                            serde_json::json!({
                                "error": {
                                    "message": err.to_string(),
                                    "type": "server_error",
                                    "code": "stream_error"
                                }
                            })
                        };
                        let line = if is_anthropic {
                            format!(
                                "event: error\ndata: {}\n\n",
                                serde_json::to_string(&err_chunk)?
                            )
                        } else {
                            format!(
                                "data: {}\n\ndata: [DONE]\n\n",
                                serde_json::to_string(&err_chunk)?
                            )
                        };
                        let _ = stream.write_all(line.as_bytes()).await;
                        let _ = stream.flush().await;
                        break;
                    }
                }
            }
        }
        ProxyExecutionOutcome::PaymentRequired {
            error_type,
            message,
            approval_id,
            choices,
        } => {
            let approve_command = approval_id
                .as_ref()
                .map(|id| format!("mycel approve-spend {id} bump --usd 5.0"));
            let payload = if is_anthropic {
                serde_json::json!({
                    "type": "error",
                    "error": {
                        "type": error_type,
                        "message": message,
                        "code": "mycel_spend_governed",
                        "approval_id": approval_id,
                        "choices": choices,
                        "approve_command": approve_command,
                    }
                })
            } else {
                serde_json::json!({
                    "error": {
                        "message": message,
                        "type": error_type,
                        "code": "mycel_spend_governed",
                        "approval_id": approval_id,
                        "choices": choices,
                        "approve_command": approve_command,
                    }
                })
            };
            let json_bytes = serde_json::to_vec(&payload)?;
            let dlp_hits_header = pre_dlp_hits.to_string();
            let mut headers = vec![("Content-Type", "application/json")];
            if pre_dlp_hits > 0 {
                headers.push(("X-Mycel-Dlp-Hits", dlp_hits_header.as_str()));
            }
            write_http_response(stream, 402, "Payment Required", &headers, &json_bytes).await?;
        }
        ProxyExecutionOutcome::ServiceError {
            status_code,
            message,
        } => {
            let dlp_hits_header = pre_dlp_hits.to_string();
            let extra: Vec<(&str, &str)> = if pre_dlp_hits > 0 {
                vec![("X-Mycel-Dlp-Hits", dlp_hits_header.as_str())]
            } else {
                Vec::new()
            };
            write_json_error_with_headers(
                stream,
                is_anthropic,
                status_code,
                if status_code == 403 {
                    "permission_error"
                } else {
                    "server_error"
                },
                "proxy_error",
                &message,
                &extra,
            )
            .await?;
        }
    }

    Ok(())
}

fn rehydrate_response_body(body: &[u8], map: &DlpRedactionMap) -> Vec<u8> {
    if let Ok(mut json) = serde_json::from_slice::<serde_json::Value>(body) {
        map.rehydrate_json(&mut json);
        if let Ok(bytes) = serde_json::to_vec(&json) {
            return bytes;
        }
    }
    let text = String::from_utf8_lossy(body);
    map.rehydrate(&text).into_bytes()
}

fn rehydrate_sse_chunk(bytes: &[u8], map: &DlpRedactionMap) -> Vec<u8> {
    let text = String::from_utf8_lossy(bytes);
    if !text.contains("<<MYCEL_SEC_") {
        return bytes.to_vec();
    }
    let mut out = String::with_capacity(text.len());
    for segment in text.split_inclusive('\n') {
        let trimmed = segment.trim_end_matches(['\r', '\n']);
        let line_ending = &segment[trimmed.len()..];
        if let Some(rest) = trimmed.strip_prefix("data:") {
            let leading_ws = rest.len() - rest.trim_start().len();
            let ws = &rest[..leading_ws];
            let payload_str = &rest[leading_ws..];
            if let Ok(mut json) = serde_json::from_str::<serde_json::Value>(payload_str) {
                map.rehydrate_json(&mut json);
                if let Ok(serialized) = serde_json::to_string(&json) {
                    out.push_str("data:");
                    out.push_str(ws);
                    out.push_str(&serialized);
                    out.push_str(line_ending);
                    continue;
                }
            }
        }
        out.push_str(&map.rehydrate(trimmed));
        out.push_str(line_ending);
    }
    out.into_bytes()
}

fn status_reason(status_code: u16) -> &'static str {
    match status_code {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        402 => "Payment Required",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        422 => "Unprocessable Entity",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

async fn write_unauthorized(stream: &mut TcpStream, is_anthropic: bool) -> Result<()> {
    let payload = if is_anthropic {
        serde_json::json!({
            "type": "error",
            "error": {
                "type": "authentication_error",
                "message": "Unauthorized: missing or invalid API key"
            }
        })
    } else {
        serde_json::json!({
            "error": {
                "message": "Unauthorized: missing or invalid bearer token",
                "type": "authentication_error",
                "code": "invalid_api_key"
            }
        })
    };
    let json_bytes = serde_json::to_vec(&payload)?;
    write_http_response(
        stream,
        401,
        "Unauthorized",
        &[
            ("Content-Type", "application/json"),
            ("WWW-Authenticate", "Bearer"),
        ],
        &json_bytes,
    )
    .await
}

async fn write_json_error(
    stream: &mut TcpStream,
    is_anthropic: bool,
    status_code: u16,
    error_type: &str,
    code: &str,
    message: &str,
) -> Result<()> {
    write_json_error_with_headers(
        stream,
        is_anthropic,
        status_code,
        error_type,
        code,
        message,
        &[],
    )
    .await
}

async fn write_json_error_with_headers(
    stream: &mut TcpStream,
    is_anthropic: bool,
    status_code: u16,
    error_type: &str,
    code: &str,
    message: &str,
    extra_headers: &[(&str, &str)],
) -> Result<()> {
    let payload = if is_anthropic {
        serde_json::json!({
            "type": "error",
            "error": {
                "type": error_type,
                "message": message,
                "code": code,
            }
        })
    } else {
        serde_json::json!({
            "error": {
                "message": message,
                "type": error_type,
                "code": code,
            }
        })
    };
    let json_bytes = serde_json::to_vec(&payload)?;
    let mut headers = vec![("Content-Type", "application/json")];
    headers.extend_from_slice(extra_headers);
    write_http_response(
        stream,
        status_code,
        status_reason(status_code),
        &headers,
        &json_bytes,
    )
    .await
}

async fn write_http_headers(
    stream: &mut TcpStream,
    status_code: u16,
    reason: &str,
    headers: &[(&str, &str)],
    content_length: Option<usize>,
) -> Result<()> {
    let mut head = format!("HTTP/1.1 {status_code} {reason}\r\nConnection: close\r\n");
    if let Some(len) = content_length {
        head.push_str(&format!("Content-Length: {len}\r\n"));
    }
    for (name, value) in headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).await?;
    stream.flush().await?;
    Ok(())
}

async fn write_http_response(
    stream: &mut TcpStream,
    status_code: u16,
    reason: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> Result<()> {
    write_http_headers(stream, status_code, reason, headers, Some(body.len())).await?;
    if !body.is_empty() {
        stream.write_all(body).await?;
        stream.flush().await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MycelConfig;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn test_non_loopback_bind_refused_by_default() {
        let mycel_cfg = MycelConfig {
            ollama_url: "http://127.0.0.1:9".to_string(),
            llama_cpp_url: "http://127.0.0.1:9".to_string(),
            ..MycelConfig::default()
        };
        let router = crate::ai::AiRouter::new(&mycel_cfg)
            .await
            .expect("router init");

        let cfg = ProxyConfig {
            enabled: true,
            listen_addr: "0.0.0.0:11435".to_string(),
            allow_non_loopback: false,
            ..ProxyConfig::default()
        };

        let res = ProxyServer::bind(cfg, router).await;
        assert!(res.is_err(), "non-loopback bind should fail by default");
        let err_msg = res.err().map(|e| e.to_string()).unwrap_or_default();
        assert!(
            err_msg.contains("non-loopback"),
            "unexpected error: {err_msg}"
        );
    }

    #[test]
    fn test_constant_time_bearer_and_x_api_key_auth() {
        assert!(constant_time_eq(b"secret-token-123", b"secret-token-123"));
        assert!(!constant_time_eq(b"secret-token-123", b"secret-token-124"));
        assert!(!constant_time_eq(b"short", b"longer-token"));

        // Empty clients list must reject all requests.
        let mut headers = HashMap::new();
        headers.insert("authorization".to_string(), "Bearer tok-1".to_string());
        assert!(authenticate_request(&headers, &[]).is_none());

        let clients = vec![
            ProxyClientConfig {
                name: "claude-code".to_string(),
                key: "tok-1".to_string(),
                key_env: String::new(),
                mode: ClientMode::Interactive,
                hard_ceiling_daily_usd: None,
                ..Default::default()
            },
            ProxyClientConfig {
                name: "cron-bot".to_string(),
                key: String::new(),
                key_env: "MYCEL_TEST_PROXY_KEY_AUTH".to_string(),
                mode: ClientMode::Unattended,
                hard_ceiling_daily_usd: Some(2.0),
                ..Default::default()
            },
        ];

        let matched = authenticate_request(&headers, &clients).expect("direct key matches");
        assert_eq!(matched.name, "claude-code");
        assert_eq!(matched.mode, ClientMode::Interactive);

        // Anthropic SDKs authenticate via x-api-key.
        let mut xapi_headers = HashMap::new();
        xapi_headers.insert("x-api-key".to_string(), "tok-1".to_string());
        let xapi_matched =
            authenticate_request(&xapi_headers, &clients).expect("x-api-key matches");
        assert_eq!(xapi_matched.name, "claude-code");

        std::env::set_var("MYCEL_TEST_PROXY_KEY_AUTH", "env-secret-42");
        let mut env_headers = HashMap::new();
        env_headers.insert(
            "authorization".to_string(),
            "Bearer env-secret-42".to_string(),
        );
        let env_matched = authenticate_request(&env_headers, &clients).expect("env key matches");
        assert_eq!(env_matched.name, "cron-bot");
        assert_eq!(env_matched.mode, ClientMode::Unattended);
        std::env::remove_var("MYCEL_TEST_PROXY_KEY_AUTH");

        let mut bad_headers = HashMap::new();
        bad_headers.insert("authorization".to_string(), "Bearer wrong".to_string());
        assert!(authenticate_request(&bad_headers, &clients).is_none());
    }

    #[test]
    fn test_scoped_client_toml_and_global_token_authentication() {
        let toml_cfg = r#"
[proxy]
enabled = true
token = "global-master-tok"

[proxy.clients.claude-code]
token = "scoped-cc-tok"
dlp_action = "redact"
allowed_tiers = ["local", "cheap", "frontier"]

[proxy.clients.openclaw]
token_env = "MYCEL_TEST_OPENCLAW_TOK"
mode = "unattended"
dlp_action = "block"
allowed_tiers = ["local", "cheap"]
hard_ceiling_daily_usd = 1.5
"#;
        let parsed: MycelConfig = toml::from_str(toml_cfg).expect("parse [proxy.clients.<id>]");
        assert_eq!(parsed.proxy.token, "global-master-tok");
        assert_eq!(parsed.proxy.clients.len(), 2);

        let cc = parsed
            .proxy
            .clients
            .iter()
            .find(|c| c.name == "claude-code")
            .expect("claude-code client");
        assert_eq!(cc.key, "scoped-cc-tok");
        assert_eq!(cc.dlp_action, Some(DlpAction::Redact));
        assert_eq!(
            cc.allowed_tiers.as_deref(),
            Some(
                &[
                    "local".to_string(),
                    "cheap".to_string(),
                    "frontier".to_string()
                ][..]
            )
        );

        let oc = parsed
            .proxy
            .clients
            .iter()
            .find(|c| c.name == "openclaw")
            .expect("openclaw client");
        assert_eq!(oc.key_env, "MYCEL_TEST_OPENCLAW_TOK");
        assert_eq!(oc.mode, ClientMode::Unattended);
        assert_eq!(oc.dlp_action, Some(DlpAction::Block));
        assert_eq!(
            oc.allowed_tiers.as_deref(),
            Some(&["local".to_string(), "cheap".to_string()][..])
        );

        // Scoped client token authenticates with client_id and scoped overrides.
        let mut h_cc = HashMap::new();
        h_cc.insert("x-api-key".to_string(), "scoped-cc-tok".to_string());
        let auth_cc = authenticate_proxy_request(&h_cc, &parsed.proxy).expect("cc auth");
        assert_eq!(auth_cc.client_id, "claude-code");
        assert!(!auth_cc.is_global_token);
        assert_eq!(auth_cc.dlp_action, Some(DlpAction::Redact));

        // Scoped env token authenticates openclaw.
        std::env::set_var("MYCEL_TEST_OPENCLAW_TOK", "oc-env-tok-99");
        let mut h_oc = HashMap::new();
        h_oc.insert(
            "authorization".to_string(),
            "Bearer oc-env-tok-99".to_string(),
        );
        let auth_oc = authenticate_proxy_request(&h_oc, &parsed.proxy).expect("oc auth");
        assert_eq!(auth_oc.client_id, "openclaw");
        assert_eq!(auth_oc.mode, ClientMode::Unattended);
        assert_eq!(auth_oc.dlp_action, Some(DlpAction::Block));
        std::env::remove_var("MYCEL_TEST_OPENCLAW_TOK");

        // Global proxy token authenticates too.
        let mut h_global = HashMap::new();
        h_global.insert(
            "authorization".to_string(),
            "Bearer global-master-tok".to_string(),
        );
        let auth_global =
            authenticate_proxy_request(&h_global, &parsed.proxy).expect("global auth");
        assert_eq!(auth_global.client_id, "global");
        assert!(auth_global.is_global_token);
        assert_eq!(auth_global.dlp_action, None);

        // Wrong token rejected.
        let mut h_bad = HashMap::new();
        h_bad.insert("authorization".to_string(), "Bearer invalid".to_string());
        assert!(authenticate_proxy_request(&h_bad, &parsed.proxy).is_none());
    }

    #[tokio::test]
    async fn test_body_cap_default_16mib_and_configurable_limit() {
        assert_eq!(ProxyConfig::default().max_body_bytes, 16 * 1024 * 1024);

        // > 1 MiB body (2 MiB) must succeed under default 16 MiB cap.
        let two_mib_payload = format!(
            r#"{{"model":"mycel/auto","pad":"{}"}}"#,
            "a".repeat(2 * 1024 * 1024)
        );
        let (mut client_ok, mut server_ok) = tokio::io::duplex(64 * 1024);
        let req_bytes = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{}",
            two_mib_payload.len(),
            two_mib_payload
        )
        .into_bytes();
        let writer = tokio::spawn(async move {
            client_ok.write_all(&req_bytes).await.unwrap();
            client_ok.shutdown().await.unwrap();
        });
        let parsed = read_http_request(&mut server_ok, DEFAULT_MAX_BODY_BYTES)
            .await
            .expect("2 MiB body should succeed under 16 MiB limit");
        assert_eq!(parsed.body.len(), two_mib_payload.len());
        writer.await.unwrap();

        // Exceeding configured max_body_bytes must return PayloadTooLarge (413).
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind test listener");
        let addr = listener.local_addr().expect("local addr");
        let custom_cap = 2 * 1024 * 1024;

        let server_task = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let res = read_http_request(&mut stream, custom_cap).await;
            assert!(matches!(res, Err(ReadRequestError::PayloadTooLarge)));
            write_json_error(
                &mut stream,
                false,
                413,
                "invalid_request_error",
                "payload_too_large",
                "Request body exceeds limit",
            )
            .await
            .expect("write 413");
        });

        let mut client = TcpStream::connect(addr).await.expect("connect");
        let oversized_len = custom_cap + 1;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer test\r\nContent-Length: {oversized_len}\r\n\r\n"
        );
        client.write_all(req.as_bytes()).await.expect("write req");
        client.flush().await.expect("flush");

        let mut resp = Vec::new();
        client.read_to_end(&mut resp).await.expect("read resp");
        let resp_str = String::from_utf8_lossy(&resp);
        assert!(
            resp_str.starts_with("HTTP/1.1 413 Payload Too Large"),
            "expected 413, got: {resp_str}"
        );
        server_task.await.expect("server task");
    }

    #[tokio::test]
    async fn test_chunked_transfer_encoding_decoding_and_limit() {
        let (mut client, mut server) = tokio::io::duplex(4096);
        let chunked_req = concat!(
            "POST /v1/messages HTTP/1.1\r\n",
            "Host: 127.0.0.1\r\n",
            "Transfer-Encoding: chunked\r\n",
            "\r\n",
            "5;ext=1\r\n",
            "hello\r\n",
            "7\r\n",
            " world!\r\n",
            "0\r\n",
            "X-Trailer: done\r\n",
            "\r\n"
        );
        tokio::spawn(async move {
            // Drip-feed in small pieces to exercise incremental chunk boundary parsing.
            for piece in chunked_req.as_bytes().chunks(7) {
                client.write_all(piece).await.unwrap();
                tokio::task::yield_now().await;
            }
            client.shutdown().await.unwrap();
        });

        let parsed = read_http_request(&mut server, DEFAULT_MAX_BODY_BYTES)
            .await
            .expect("chunked request should decode");
        assert_eq!(parsed.method, "POST");
        assert_eq!(parsed.path, "/v1/messages");
        assert_eq!(parsed.body, b"hello world!");

        // Chunked payload exceeding max_body_bytes must fail with PayloadTooLarge.
        let (mut client2, mut server2) = tokio::io::duplex(4096);
        let over_req = "POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\na\r\n0123456789\r\n0\r\n\r\n";
        tokio::spawn(async move {
            client2.write_all(over_req.as_bytes()).await.unwrap();
            client2.shutdown().await.unwrap();
        });
        let err = read_http_request(&mut server2, 5).await.unwrap_err();
        assert!(matches!(err, ReadRequestError::PayloadTooLarge));
    }

    #[test]
    fn test_routing_text_extraction_preserves_multimodal_and_skips_base64() {
        let payload = serde_json::json!({
            "model": "mycel/auto",
            "messages": [
                { "role": "system", "content": "You are concise." },
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": "Inspect this" },
                        { "type": "image_url", "image_url": { "url": "data:image/png;base64,passwordFakeBase64" } },
                        { "type": "text", "text": "screenshot" }
                    ]
                }
            ],
            "tools": [
                { "type": "function", "function": { "name": "read_file", "parameters": { "type": "object" } } }
            ]
        });
        let (query, system, est) =
            protocol::extract_routing_text(ProxyProtocol::OpenAiChat, &payload);
        assert_eq!(system, "You are concise.");
        assert_eq!(query, "Inspect this\nscreenshot");
        assert!(!crate::ai::router::is_sensitive(&query));
        assert!(est > 0);
    }
}
