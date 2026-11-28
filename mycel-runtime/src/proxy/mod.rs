//! Authenticated loopback HTTP/1.1 OpenAI-compatible LLM proxy.
//!
//! Exposes `GET /v1/models` and `POST /v1/chat/completions` on a loopback-enforced
//! TCP listener, authenticating callers with constant-time bearer token checks
//! and delegating routing/spend-governed execution to [`crate::ai::AiRouter`].

use std::collections::HashMap;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Context, Result};
use futures::Stream;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tracing::{debug, info, warn};
use uuid::Uuid;

const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_BODY_BYTES: usize = 1024 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_MAX_TOKENS: u32 = 1024;

/// Execution mode for a configured proxy client.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ClientMode {
    #[default]
    Interactive,
    Unattended,
}

/// Configuration for a single authenticated proxy client.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProxyClientConfig {
    pub name: String,
    #[serde(default)]
    pub key: String,
    #[serde(default)]
    pub key_env: String,
    #[serde(default)]
    pub mode: ClientMode,
    #[serde(default)]
    pub hard_ceiling_daily_usd: Option<f64>,
}

/// Configuration for the loopback HTTP/1.1 LLM proxy server.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProxyConfig {
    pub enabled: bool,
    pub listen_addr: String,
    pub allow_non_loopback: bool,
    pub clients: Vec<ProxyClientConfig>,
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            listen_addr: "127.0.0.1:11435".to_string(),
            allow_non_loopback: false,
            clients: Vec::new(),
        }
    }
}

/// Provider-neutral chat message in the internal proxy IR.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProxyMessage {
    pub role: String,
    pub content: String,
}

/// Provider-neutral request passed from protocol handlers to [`crate::ai::AiRouter`].
#[derive(Debug, Clone)]
pub struct ProxyRequest {
    pub client_name: String,
    pub client_mode: ClientMode,
    pub client_hard_ceiling_usd: Option<f64>,
    pub requested_model: String,
    pub messages: Vec<ProxyMessage>,
    pub max_tokens: u32,
    pub stream: bool,
    pub has_tools: bool,
}

/// Provider-neutral streaming event emitted by [`crate::ai::AiRouter`].
#[derive(Debug, Clone)]
pub enum ProxyStreamEvent {
    Delta(String),
    Done {
        prompt_tokens: u64,
        completion_tokens: u64,
    },
}

/// Metadata attached to successful proxy responses and `X-Mycel-*` headers.
#[derive(Debug, Clone)]
pub struct ProxyMetadata {
    pub tier: String,
    pub model: String,
    pub budget_state: String,
    pub spend_today_usd: f64,
    pub downshifted: bool,
}

/// Outcome returned by [`crate::ai::AiRouter::execute_proxy_request`].
pub enum ProxyExecutionOutcome {
    Complete {
        meta: ProxyMetadata,
        content: String,
        prompt_tokens: u64,
        completion_tokens: u64,
    },
    Stream {
        meta: ProxyMetadata,
        stream: Pin<Box<dyn Stream<Item = Result<ProxyStreamEvent>> + Send>>,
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
        let config = Arc::new(self.config.clone());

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
                            let cfg = Arc::clone(&config);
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
    let req = match read_http_request(&mut stream).await {
        Ok(req) => req,
        Err(ReadRequestError::CleanEof) => return Ok(()),
        Err(ReadRequestError::BadRequest(msg)) => {
            write_json_error(
                &mut stream,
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
                431,
                "invalid_request_error",
                "headers_too_large",
                "Request headers exceed 16 KiB limit",
            )
            .await?;
            return Ok(());
        }
        Err(ReadRequestError::PayloadTooLarge) => {
            write_json_error(
                &mut stream,
                413,
                "invalid_request_error",
                "payload_too_large",
                "Request body exceeds 1 MiB limit",
            )
            .await?;
            return Ok(());
        }
        Err(ReadRequestError::Timeout) => {
            write_json_error(
                &mut stream,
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

    let Some(client) = authenticate_request(&req.headers, &config.clients) else {
        write_unauthorized(&mut stream).await?;
        return Ok(());
    };

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/v1/models") => {
            handle_models(&mut stream, ai_router).await?;
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions(&mut stream, client, &req.body, ai_router).await?;
        }
        (_, "/v1/models") | (_, "/v1/chat/completions") => {
            write_json_error(
                &mut stream,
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

async fn read_http_request(
    stream: &mut TcpStream,
) -> std::result::Result<ParsedHttpRequest, ReadRequestError> {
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

    let path = raw_target
        .split_once('?')
        .map(|(p, _)| p)
        .unwrap_or(raw_target)
        .to_string();

    let mut headers = HashMap::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| ReadRequestError::BadRequest("Malformed header line".to_string()))?;
        headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
    }

    if headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
    {
        return Err(ReadRequestError::BadRequest(
            "Chunked transfer-encoding is not supported; send Content-Length".to_string(),
        ));
    }

    let content_length = match headers.get("content-length") {
        Some(raw_len) => raw_len.parse::<usize>().map_err(|_| {
            ReadRequestError::BadRequest("Invalid Content-Length header".to_string())
        })?,
        None => 0,
    };

    if content_length > MAX_BODY_BYTES {
        return Err(ReadRequestError::PayloadTooLarge);
    }

    let body_start = header_end + 4;
    let mut body = Vec::with_capacity(content_length);
    if buf.len() > body_start {
        let already = &buf[body_start..];
        if already.len() > MAX_BODY_BYTES {
            return Err(ReadRequestError::PayloadTooLarge);
        }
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

    Ok(ParsedHttpRequest {
        method,
        path,
        headers,
        body,
    })
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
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

fn authenticate_request<'a>(
    headers: &HashMap<String, String>,
    clients: &'a [ProxyClientConfig],
) -> Option<&'a ProxyClientConfig> {
    if clients.is_empty() {
        return None;
    }
    let provided = extract_bearer_token(headers)?;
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

#[derive(Debug, Deserialize)]
struct OpenAiChatRequest {
    #[serde(default)]
    model: String,
    messages: Vec<OpenAiMessage>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    max_completion_tokens: Option<u32>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    tools: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct OpenAiMessage {
    role: String,
    #[serde(default)]
    content: OpenAiContent,
}

#[derive(Debug, Default, Deserialize)]
#[serde(untagged)]
enum OpenAiContent {
    #[default]
    Null,
    Text(String),
    Parts(Vec<OpenAiContentPart>),
}

#[derive(Debug, Deserialize)]
struct OpenAiContentPart {
    #[serde(rename = "type")]
    part_type: String,
    #[serde(default)]
    text: Option<String>,
}

fn parse_openai_messages(raw_messages: Vec<OpenAiMessage>) -> Result<Vec<ProxyMessage>> {
    if raw_messages.is_empty() {
        return Err(anyhow!("'messages' must contain at least one message"));
    }

    let mut out = Vec::with_capacity(raw_messages.len());
    for msg in raw_messages {
        let content = match msg.content {
            OpenAiContent::Null => String::new(),
            OpenAiContent::Text(text) => text,
            OpenAiContent::Parts(parts) => {
                let mut texts = Vec::new();
                for part in parts {
                    if part.part_type == "text" {
                        if let Some(text) = part.text {
                            texts.push(text);
                        }
                    }
                }
                texts.join("\n")
            }
        };
        out.push(ProxyMessage {
            role: msg.role,
            content,
        });
    }
    Ok(out)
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

async fn handle_chat_completions(
    stream: &mut TcpStream,
    client: &ProxyClientConfig,
    body: &[u8],
    ai_router: &crate::ai::AiRouter,
) -> Result<()> {
    let parsed: OpenAiChatRequest = match serde_json::from_slice(body) {
        Ok(req) => req,
        Err(err) => {
            write_json_error(
                stream,
                400,
                "invalid_request_error",
                "invalid_json",
                &format!("Invalid OpenAI chat completions payload: {err}"),
            )
            .await?;
            return Ok(());
        }
    };

    let messages = match parse_openai_messages(parsed.messages) {
        Ok(msgs) => msgs,
        Err(err) => {
            write_json_error(
                stream,
                400,
                "invalid_request_error",
                "invalid_messages",
                &err.to_string(),
            )
            .await?;
            return Ok(());
        }
    };

    let requested_model = if parsed.model.trim().is_empty() {
        "mycel/auto".to_string()
    } else {
        parsed.model
    };
    let max_tokens = parsed
        .max_tokens
        .or(parsed.max_completion_tokens)
        .unwrap_or(DEFAULT_MAX_TOKENS);
    let has_tools = parsed.tools.as_ref().is_some_and(|v| match v {
        serde_json::Value::Null => false,
        serde_json::Value::Array(arr) => !arr.is_empty(),
        _ => true,
    });

    let proxy_req = ProxyRequest {
        client_name: client.name.clone(),
        client_mode: client.mode,
        client_hard_ceiling_usd: client.hard_ceiling_daily_usd,
        requested_model,
        messages,
        max_tokens,
        stream: parsed.stream,
        has_tools,
    };

    match ai_router.execute_proxy_request(proxy_req).await {
        ProxyExecutionOutcome::Complete {
            meta,
            content,
            prompt_tokens,
            completion_tokens,
        } => {
            let completion_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
            let created = unix_timestamp_secs();
            let payload = serde_json::json!({
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": meta.model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content,
                    },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens.saturating_add(completion_tokens),
                }
            });
            let json_bytes = serde_json::to_vec(&payload)?;
            let spend_header = format!("{:.6}", meta.spend_today_usd);
            let downshifted_header = if meta.downshifted { "true" } else { "false" };
            let headers = [
                ("Content-Type", "application/json"),
                ("X-Mycel-Tier", meta.tier.as_str()),
                ("X-Mycel-Budget-State", meta.budget_state.as_str()),
                ("X-Mycel-Spend-Today-Usd", spend_header.as_str()),
                ("X-Mycel-Downshifted", downshifted_header),
            ];
            write_http_response(stream, 200, "OK", &headers, &json_bytes).await?;
        }
        ProxyExecutionOutcome::Stream {
            meta,
            stream: mut event_stream,
        } => {
            let spend_header = format!("{:.6}", meta.spend_today_usd);
            let downshifted_header = if meta.downshifted { "true" } else { "false" };
            let headers = [
                ("Content-Type", "text/event-stream"),
                ("Cache-Control", "no-cache"),
                ("X-Mycel-Tier", meta.tier.as_str()),
                ("X-Mycel-Budget-State", meta.budget_state.as_str()),
                ("X-Mycel-Spend-Today-Usd", spend_header.as_str()),
                ("X-Mycel-Downshifted", downshifted_header),
            ];
            write_http_headers(stream, 200, "OK", &headers, None).await?;

            let completion_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
            let created = unix_timestamp_secs();
            let mut sent_done = false;

            while let Some(item) = event_stream.next().await {
                match item {
                    Ok(ProxyStreamEvent::Delta(text)) => {
                        let chunk = serde_json::json!({
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": meta.model,
                            "choices": [{
                                "index": 0,
                                "delta": { "content": text },
                                "finish_reason": null
                            }]
                        });
                        let line = format!("data: {}\n\n", serde_json::to_string(&chunk)?);
                        stream.write_all(line.as_bytes()).await?;
                        stream.flush().await?;
                    }
                    Ok(ProxyStreamEvent::Done {
                        prompt_tokens,
                        completion_tokens,
                    }) => {
                        let final_chunk = serde_json::json!({
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": meta.model,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": "stop"
                            }],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens.saturating_add(completion_tokens),
                            }
                        });
                        let line = format!(
                            "data: {}\n\ndata: [DONE]\n\n",
                            serde_json::to_string(&final_chunk)?
                        );
                        stream.write_all(line.as_bytes()).await?;
                        stream.flush().await?;
                        sent_done = true;
                        break;
                    }
                    Err(err) => {
                        let err_chunk = serde_json::json!({
                            "error": {
                                "message": err.to_string(),
                                "type": "server_error",
                                "code": "stream_error"
                            }
                        });
                        let line = format!(
                            "data: {}\n\ndata: [DONE]\n\n",
                            serde_json::to_string(&err_chunk)?
                        );
                        let _ = stream.write_all(line.as_bytes()).await;
                        let _ = stream.flush().await;
                        sent_done = true;
                        break;
                    }
                }
            }

            if !sent_done {
                let final_chunk = serde_json::json!({
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": meta.model,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop"
                    }]
                });
                let line = format!(
                    "data: {}\n\ndata: [DONE]\n\n",
                    serde_json::to_string(&final_chunk)?
                );
                stream.write_all(line.as_bytes()).await?;
                stream.flush().await?;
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
            let payload = serde_json::json!({
                "error": {
                    "message": message,
                    "type": error_type,
                    "code": "mycel_spend_governed",
                    "approval_id": approval_id,
                    "choices": choices,
                    "approve_command": approve_command,
                }
            });
            let json_bytes = serde_json::to_vec(&payload)?;
            write_http_response(
                stream,
                402,
                "Payment Required",
                &[("Content-Type", "application/json")],
                &json_bytes,
            )
            .await?;
        }
        ProxyExecutionOutcome::ServiceError {
            status_code,
            message,
        } => {
            write_json_error(stream, status_code, "server_error", "proxy_error", &message).await?;
        }
    }

    Ok(())
}

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn status_reason(status_code: u16) -> &'static str {
    match status_code {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        402 => "Payment Required",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

async fn write_unauthorized(stream: &mut TcpStream) -> Result<()> {
    let payload = serde_json::json!({
        "error": {
            "message": "Unauthorized: missing or invalid bearer token",
            "type": "authentication_error",
            "code": "invalid_api_key"
        }
    });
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
    status_code: u16,
    error_type: &str,
    code: &str,
    message: &str,
) -> Result<()> {
    let payload = serde_json::json!({
        "error": {
            "message": message,
            "type": error_type,
            "code": code,
        }
    });
    let json_bytes = serde_json::to_vec(&payload)?;
    write_http_response(
        stream,
        status_code,
        status_reason(status_code),
        &[("Content-Type", "application/json")],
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
            clients: Vec::new(),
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
    fn test_constant_time_bearer_auth() {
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
            },
            ProxyClientConfig {
                name: "cron-bot".to_string(),
                key: String::new(),
                key_env: "MYCEL_TEST_PROXY_KEY_AUTH".to_string(),
                mode: ClientMode::Unattended,
                hard_ceiling_daily_usd: Some(2.0),
            },
        ];

        let matched = authenticate_request(&headers, &clients).expect("direct key matches");
        assert_eq!(matched.name, "claude-code");
        assert_eq!(matched.mode, ClientMode::Interactive);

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

    #[tokio::test]
    async fn test_body_cap_returns_413() {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind test listener");
        let addr = listener.local_addr().expect("local addr");

        let server_task = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let res = read_http_request(&mut stream).await;
            assert!(matches!(res, Err(ReadRequestError::PayloadTooLarge)));
            write_json_error(
                &mut stream,
                413,
                "invalid_request_error",
                "payload_too_large",
                "Request body exceeds 1 MiB limit",
            )
            .await
            .expect("write 413");
        });

        let mut client = TcpStream::connect(addr).await.expect("connect");
        let oversized_len = MAX_BODY_BYTES + 1;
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

    #[test]
    fn test_openai_message_content_parsing() {
        let json = serde_json::json!({
            "model": "mycel/auto",
            "messages": [
                { "role": "system", "content": "You are concise." },
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": "Hello" },
                        { "type": "image_url", "image_url": { "url": "https://example.com/a.png" } },
                        { "type": "text", "text": "World" }
                    ]
                }
            ]
        });
        let req: OpenAiChatRequest = serde_json::from_value(json).expect("deserialize");
        let msgs = parse_openai_messages(req.messages).expect("parse messages");
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[0].content, "You are concise.");
        assert_eq!(msgs[1].role, "user");
        assert_eq!(msgs[1].content, "Hello\nWorld");
    }
}
