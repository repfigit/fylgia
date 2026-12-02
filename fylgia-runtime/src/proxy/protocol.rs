//! Multi-protocol request/response helpers, usage extraction, and
//! cross-protocol translation for the Mycel loopback proxy.
//!
//! Supports lossless passthrough for:
//! - OpenAI Chat Completions (`POST /v1/chat/completions`)
//! - OpenAI Responses (`POST /v1/responses`)
//! - Anthropic Messages (`POST /v1/messages`)
//!
//! And bidirectional translation when a routed upstream tier speaks a different
//! wire protocol (e.g., Claude Code `/v1/messages` routed to `mycel/local` or
//! OpenRouter/Venice, or OpenAI `/v1/chat/completions` routed to Anthropic).

use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use serde_json::{json, Value};
use uuid::Uuid;

use crate::ai::providers::ProviderApi;
use crate::ai::router::estimate_tokens;
use crate::ai::spend::TokenUsage;

/// Wire protocol spoken on the proxy ingress by a coding harness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProxyProtocol {
    #[default]
    OpenAiChat,
    OpenAiResponses,
    AnthropicMessages,
}

impl ProxyProtocol {
    pub fn endpoint_path(&self) -> &'static str {
        match self {
            ProxyProtocol::OpenAiChat => "/v1/chat/completions",
            ProxyProtocol::OpenAiResponses => "/v1/responses",
            ProxyProtocol::AnthropicMessages => "/v1/messages",
        }
    }
}

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Prepare a lossless passthrough JSON body: updates `"model"` to the resolved
/// upstream model and, for streaming OpenAI Chat requests, enables
/// `stream_options.include_usage` if not already set so spend tracking receives
/// final token & cache-token counts.
pub fn prepare_passthrough_body(
    protocol: ProxyProtocol,
    original: &Value,
    resolved_model: &str,
    stream: bool,
) -> Result<Vec<u8>> {
    let mut payload = original.clone();
    if let Some(obj) = payload.as_object_mut() {
        obj.insert(
            "model".to_string(),
            Value::String(resolved_model.to_string()),
        );
        if protocol == ProxyProtocol::OpenAiChat && stream {
            match obj.get_mut("stream_options") {
                Some(Value::Object(so)) => {
                    so.entry("include_usage".to_string())
                        .or_insert(Value::Bool(true));
                }
                None => {
                    obj.insert(
                        "stream_options".to_string(),
                        json!({ "include_usage": true }),
                    );
                }
                _ => {}
            }
        }
    }
    Ok(serde_json::to_vec(&payload)?)
}

/// Extract `(query_text, system_context_text, estimated_prompt_tokens)` from
/// an arbitrary ingress payload without mutating it.
///
/// Base64 data URIs and raw base64 image payloads are skipped from text scanning
/// so binary image data does not false-positive in `is_sensitive()`.
pub fn extract_routing_text(protocol: ProxyProtocol, payload: &Value) -> (String, String, usize) {
    let mut query_parts = Vec::new();
    let mut system_parts = Vec::new();

    match protocol {
        ProxyProtocol::OpenAiChat => {
            if let Some(msgs) = payload.get("messages").and_then(|v| v.as_array()) {
                for msg in msgs {
                    let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
                    let target = if role == "system" || role == "developer" {
                        &mut system_parts
                    } else {
                        &mut query_parts
                    };
                    if let Some(content) = msg.get("content") {
                        collect_content_text(content, target);
                    }
                    if let Some(tool_calls) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                        for tc in tool_calls {
                            if let Some(args) = tc
                                .get("function")
                                .and_then(|f| f.get("arguments"))
                                .and_then(|a| a.as_str())
                            {
                                target.push(args.to_string());
                            }
                        }
                    }
                }
            }
        }
        ProxyProtocol::OpenAiResponses => {
            if let Some(instr) = payload.get("instructions").and_then(|v| v.as_str()) {
                system_parts.push(instr.to_string());
            }
            match payload.get("input") {
                Some(Value::String(s)) => query_parts.push(s.clone()),
                Some(Value::Array(items)) => {
                    for item in items {
                        let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("");
                        let target = if role == "system" || role == "developer" {
                            &mut system_parts
                        } else {
                            &mut query_parts
                        };
                        if let Some(content) = item.get("content") {
                            collect_content_text(content, target);
                        }
                        if let Some(args) = item.get("arguments").and_then(|v| v.as_str()) {
                            target.push(args.to_string());
                        }
                        if let Some(out) = item.get("output") {
                            collect_content_text(out, target);
                        }
                    }
                }
                _ => {}
            }
        }
        ProxyProtocol::AnthropicMessages => {
            if let Some(sys) = payload.get("system") {
                collect_content_text(sys, &mut system_parts);
            }
            if let Some(msgs) = payload.get("messages").and_then(|v| v.as_array()) {
                for msg in msgs {
                    if let Some(content) = msg.get("content") {
                        collect_content_text(content, &mut query_parts);
                    }
                }
            }
        }
    }

    let query_text = query_parts.join("\n");
    let system_text = system_parts.join("\n");
    let tools_est = payload
        .get("tools")
        .filter(|t| !t.is_null())
        .map(|t| estimate_tokens(&t.to_string()))
        .unwrap_or(0);
    let total_est = estimate_tokens(&query_text) + estimate_tokens(&system_text) + tools_est;
    (query_text, system_text, total_est)
}

fn collect_content_text(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(s) => {
            if !s.is_empty() {
                out.push(s.clone());
            }
        }
        Value::Array(arr) => {
            for item in arr {
                match item.get("type").and_then(|t| t.as_str()) {
                    Some("text") | Some("input_text") | Some("output_text") => {
                        if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                            out.push(t.to_string());
                        }
                    }
                    Some("thinking") => {
                        if let Some(t) = item.get("thinking").and_then(|v| v.as_str()) {
                            out.push(t.to_string());
                        }
                    }
                    Some("tool_use") => {
                        if let Some(inp) = item.get("input") {
                            out.push(inp.to_string());
                        }
                    }
                    Some("tool_result") => {
                        if let Some(c) = item.get("content") {
                            collect_content_text(c, out);
                        }
                    }
                    Some("image") | Some("image_url") | Some("input_image") | Some("document") => {
                        // Skip binary/base64 payloads from text sensitivity scanning.
                    }
                    _ => {
                        if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                            out.push(t.to_string());
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

/// Extract normalized [`TokenUsage`] from an OpenAI Chat Completions JSON `usage` object.
///
/// OpenAI `prompt_tokens` includes `cached_tokens`, so uncached `input_tokens`
/// is `prompt_tokens.saturating_sub(cache_read).saturating_sub(cache_creation)`.
pub fn extract_openai_chat_usage(json: &Value) -> Option<TokenUsage> {
    let usage = json.get("usage")?.as_object()?;
    let prompt_tokens = usage
        .get("prompt_tokens")
        .or_else(|| usage.get("input_tokens"))
        .and_then(|v| v.as_u64())?;
    let output_tokens = usage
        .get("completion_tokens")
        .or_else(|| usage.get("output_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    let cache_read = usage
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(|v| v.as_u64())
        .or_else(|| {
            usage
                .get("input_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(|v| v.as_u64())
        })
        .or_else(|| {
            usage
                .get("cache_read_input_tokens")
                .and_then(|v| v.as_u64())
        })
        .or_else(|| {
            usage
                .get("prompt_cache_hit_tokens")
                .and_then(|v| v.as_u64())
        })
        .unwrap_or(0);

    let cache_creation = usage
        .get("cache_creation_input_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    let uncached = prompt_tokens
        .saturating_sub(cache_read)
        .saturating_sub(cache_creation);

    Some(TokenUsage {
        input_tokens: uncached,
        output_tokens,
        cache_read_tokens: cache_read,
        cache_creation_tokens: cache_creation,
    })
}

/// Extract normalized [`TokenUsage`] from an OpenAI Responses JSON object.
pub fn extract_openai_responses_usage(json: &Value) -> Option<TokenUsage> {
    let usage = json
        .get("usage")
        .or_else(|| json.get("response").and_then(|r| r.get("usage")))?
        .as_object()?;

    let input_total = usage
        .get("input_tokens")
        .or_else(|| usage.get("prompt_tokens"))
        .and_then(|v| v.as_u64())?;
    let output_tokens = usage
        .get("output_tokens")
        .or_else(|| usage.get("completion_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    let cache_read = usage
        .get("input_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(|v| v.as_u64())
        .or_else(|| {
            usage
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(|v| v.as_u64())
        })
        .or_else(|| {
            usage
                .get("cache_read_input_tokens")
                .and_then(|v| v.as_u64())
        })
        .unwrap_or(0);

    let uncached = input_total.saturating_sub(cache_read);

    Some(TokenUsage {
        input_tokens: uncached,
        output_tokens,
        cache_read_tokens: cache_read,
        cache_creation_tokens: 0,
    })
}

/// Extract normalized [`TokenUsage`] from an Anthropic Messages JSON object.
///
/// Anthropic `input_tokens` excludes `cache_read_input_tokens` and
/// `cache_creation_input_tokens`.
pub fn extract_anthropic_usage(json: &Value) -> Option<TokenUsage> {
    let usage = json
        .get("usage")
        .or_else(|| json.get("message").and_then(|m| m.get("usage")))?
        .as_object()?;

    let input_tokens = usage
        .get("input_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let output_tokens = usage
        .get("output_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let cache_read = usage
        .get("cache_read_input_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let cache_creation = usage
        .get("cache_creation_input_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    if input_tokens == 0 && output_tokens == 0 && cache_read == 0 && cache_creation == 0 {
        return None;
    }

    Some(TokenUsage {
        input_tokens,
        output_tokens,
        cache_read_tokens: cache_read,
        cache_creation_tokens: cache_creation,
    })
}

/// Update accumulated [`TokenUsage`] from a single SSE `data:` JSON line.
pub fn tap_sse_usage(api: ProviderApi, data: &str, acc: &mut TokenUsage) {
    let trimmed = data.trim();
    if trimmed.is_empty() || trimmed == "[DONE]" {
        return;
    }
    let Ok(json) = serde_json::from_str::<Value>(trimmed) else {
        return;
    };

    match api {
        ProviderApi::OpenAiCompletions => {
            if let Some(u) = extract_openai_chat_usage(&json) {
                *acc = u;
            }
        }
        ProviderApi::OpenAiResponses => {
            if let Some(u) = extract_openai_responses_usage(&json) {
                *acc = u;
            }
        }
        ProviderApi::AnthropicMessages => match json.get("type").and_then(|v| v.as_str()) {
            Some("message_start") => {
                if let Some(u) = extract_anthropic_usage(&json) {
                    acc.input_tokens = u.input_tokens;
                    acc.cache_read_tokens = u.cache_read_tokens;
                    acc.cache_creation_tokens = u.cache_creation_tokens;
                    if u.output_tokens > 0 {
                        acc.output_tokens = u.output_tokens;
                    }
                }
            }
            Some("message_delta") => {
                if let Some(u) = extract_anthropic_usage(&json) {
                    if u.output_tokens > 0 {
                        acc.output_tokens = u.output_tokens;
                    }
                    if u.input_tokens > 0 {
                        acc.input_tokens = u.input_tokens;
                    }
                    if u.cache_read_tokens > 0 {
                        acc.cache_read_tokens = u.cache_read_tokens;
                    }
                    if u.cache_creation_tokens > 0 {
                        acc.cache_creation_tokens = u.cache_creation_tokens;
                    }
                }
            }
            _ => {
                if let Some(u) = extract_anthropic_usage(&json) {
                    *acc = u;
                }
            }
        },
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Cross-protocol request translators
// ---------------------------------------------------------------------------

/// Convert an OpenAI Chat Completions JSON request into an Anthropic Messages JSON request.
pub fn openai_chat_to_anthropic_request(
    original: &Value,
    resolved_model: &str,
    stream: bool,
) -> Value {
    let max_tokens = original
        .get("max_completion_tokens")
        .or_else(|| original.get("max_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(4096);

    let mut system_blocks: Vec<Value> = Vec::new();
    let mut anthropic_messages: Vec<Value> = Vec::new();

    if let Some(msgs) = original.get("messages").and_then(|v| v.as_array()) {
        for msg in msgs {
            let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            match role {
                "system" | "developer" => {
                    if let Some(c) = msg.get("content") {
                        match c {
                            Value::String(s) if !s.is_empty() => {
                                let mut block = json!({ "type": "text", "text": s });
                                if let Some(cc) = msg.get("cache_control") {
                                    block["cache_control"] = cc.clone();
                                }
                                system_blocks.push(block);
                            }
                            Value::Array(arr) => {
                                for part in arr {
                                    if let Some(text) = part.get("text").and_then(|v| v.as_str()) {
                                        let mut block = json!({ "type": "text", "text": text });
                                        if let Some(cc) = part.get("cache_control") {
                                            block["cache_control"] = cc.clone();
                                        }
                                        system_blocks.push(block);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                "tool" => {
                    let tool_use_id = msg
                        .get("tool_call_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("tool_call");
                    let content_val = msg.get("content").cloned().unwrap_or(json!(""));
                    let block = json!({
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": content_val,
                    });
                    push_anthropic_message(&mut anthropic_messages, "user", block);
                }
                "assistant" => {
                    let mut blocks = Vec::new();
                    if let Some(c) = msg.get("content") {
                        collect_openai_to_anthropic_blocks(c, &mut blocks);
                    }
                    if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                        for tc in tcs {
                            let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                            let func = tc.get("function");
                            let name = func
                                .and_then(|f| f.get("name"))
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            let args_str = func
                                .and_then(|f| f.get("arguments"))
                                .and_then(|v| v.as_str())
                                .unwrap_or("{}");
                            let input: Value = serde_json::from_str(args_str)
                                .unwrap_or_else(|_| json!({ "raw": args_str }));
                            blocks.push(json!({
                                "type": "tool_use",
                                "id": id,
                                "name": name,
                                "input": input,
                            }));
                        }
                    }
                    if blocks.is_empty() {
                        blocks.push(json!({ "type": "text", "text": "" }));
                    }
                    for b in blocks {
                        push_anthropic_message(&mut anthropic_messages, "assistant", b);
                    }
                }
                _ => {
                    let mut blocks = Vec::new();
                    if let Some(c) = msg.get("content") {
                        collect_openai_to_anthropic_blocks(c, &mut blocks);
                    }
                    if blocks.is_empty() {
                        blocks.push(json!({ "type": "text", "text": "" }));
                    }
                    for b in blocks {
                        push_anthropic_message(&mut anthropic_messages, "user", b);
                    }
                }
            }
        }
    }

    let mut out = json!({
        "model": resolved_model,
        "max_tokens": max_tokens,
        "messages": anthropic_messages,
        "stream": stream,
    });

    if !system_blocks.is_empty() {
        out["system"] = Value::Array(system_blocks);
    }

    if let Some(tools) = original.get("tools").and_then(|v| v.as_array()) {
        let converted: Vec<Value> = tools
            .iter()
            .filter_map(|t| {
                let func = t.get("function").unwrap_or(t);
                let name = func.get("name")?.as_str()?;
                let mut tool = json!({
                    "name": name,
                    "input_schema": func.get("parameters").cloned().unwrap_or_else(|| json!({"type": "object"})),
                });
                if let Some(desc) = func.get("description") {
                    tool["description"] = desc.clone();
                }
                if let Some(cc) = t.get("cache_control") {
                    tool["cache_control"] = cc.clone();
                }
                Some(tool)
            })
            .collect();
        if !converted.is_empty() {
            out["tools"] = Value::Array(converted);
        }
    }

    if let Some(tc) = original.get("tool_choice") {
        let converted = match tc {
            Value::String(s) => match s.as_str() {
                "auto" => Some(json!({ "type": "auto" })),
                "required" => Some(json!({ "type": "any" })),
                "none" => Some(json!({ "type": "none" })),
                _ => None,
            },
            Value::Object(obj) => obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .map(|name| json!({ "type": "tool", "name": name })),
            _ => None,
        };
        if let Some(c) = converted {
            out["tool_choice"] = c;
        }
    }

    if let Some(temp) = original.get("temperature") {
        out["temperature"] = temp.clone();
    }
    if let Some(top_p) = original.get("top_p") {
        out["top_p"] = top_p.clone();
    }
    if let Some(stop) = original.get("stop") {
        match stop {
            Value::String(s) => out["stop_sequences"] = json!([s]),
            Value::Array(arr) => out["stop_sequences"] = Value::Array(arr.clone()),
            _ => {}
        }
    }

    out
}

fn push_anthropic_message(messages: &mut Vec<Value>, role: &str, block: Value) {
    if let Some(last) = messages.last_mut() {
        if last.get("role").and_then(|r| r.as_str()) == Some(role) {
            if let Some(Value::Array(arr)) = last.get_mut("content") {
                arr.push(block);
                return;
            }
        }
    }
    messages.push(json!({
        "role": role,
        "content": [block],
    }));
}

fn collect_openai_to_anthropic_blocks(content: &Value, blocks: &mut Vec<Value>) {
    match content {
        Value::String(s) => {
            if !s.is_empty() {
                blocks.push(json!({ "type": "text", "text": s }));
            }
        }
        Value::Array(arr) => {
            for part in arr {
                match part.get("type").and_then(|t| t.as_str()) {
                    Some("text") => {
                        if let Some(text) = part.get("text").and_then(|v| v.as_str()) {
                            let mut b = json!({ "type": "text", "text": text });
                            if let Some(cc) = part.get("cache_control") {
                                b["cache_control"] = cc.clone();
                            }
                            blocks.push(b);
                        }
                    }
                    Some("image_url") => {
                        if let Some(url) = part
                            .get("image_url")
                            .and_then(|i| i.get("url"))
                            .and_then(|u| u.as_str())
                        {
                            if let Some(rest) = url.strip_prefix("data:") {
                                if let Some((meta, data)) = rest.split_once(";base64,") {
                                    blocks.push(json!({
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": meta,
                                            "data": data,
                                        }
                                    }));
                                }
                            } else {
                                blocks.push(json!({
                                    "type": "image",
                                    "source": {
                                        "type": "url",
                                        "url": url,
                                    }
                                }));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

/// Convert an Anthropic Messages JSON request into an OpenAI Chat Completions JSON request.
pub fn anthropic_to_openai_chat_request(
    original: &Value,
    resolved_model: &str,
    stream: bool,
) -> Value {
    let mut oai_messages: Vec<Value> = Vec::new();

    if let Some(sys) = original.get("system") {
        let sys_text = flatten_anthropic_content_text(sys);
        if !sys_text.is_empty() {
            oai_messages.push(json!({
                "role": "system",
                "content": sys_text,
            }));
        }
    }

    if let Some(msgs) = original.get("messages").and_then(|v| v.as_array()) {
        for msg in msgs {
            let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            match msg.get("content") {
                Some(Value::String(s)) => {
                    oai_messages.push(json!({ "role": role, "content": s }));
                }
                Some(Value::Array(blocks)) => {
                    if role == "assistant" {
                        let mut text_parts = Vec::new();
                        let mut tool_calls = Vec::new();
                        for b in blocks {
                            match b.get("type").and_then(|v| v.as_str()) {
                                Some("text") => {
                                    if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                        text_parts.push(t.to_string());
                                    }
                                }
                                Some("tool_use") => {
                                    let id = b.get("id").and_then(|v| v.as_str()).unwrap_or("");
                                    let name = b.get("name").and_then(|v| v.as_str()).unwrap_or("");
                                    let input =
                                        b.get("input").cloned().unwrap_or_else(|| json!({}));
                                    tool_calls.push(json!({
                                        "id": id,
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": serde_json::to_string(&input).unwrap_or_else(|_| "{}".to_string()),
                                        }
                                    }));
                                }
                                _ => {}
                            }
                        }
                        let content_val = if text_parts.is_empty() {
                            if tool_calls.is_empty() {
                                Value::String(String::new())
                            } else {
                                Value::Null
                            }
                        } else {
                            Value::String(text_parts.join("\n"))
                        };
                        let mut m = json!({
                            "role": "assistant",
                            "content": content_val,
                        });
                        if !tool_calls.is_empty() {
                            m["tool_calls"] = Value::Array(tool_calls);
                        }
                        oai_messages.push(m);
                    } else {
                        let mut user_parts: Vec<Value> = Vec::new();
                        for b in blocks {
                            match b.get("type").and_then(|v| v.as_str()) {
                                Some("tool_result") => {
                                    let call_id =
                                        b.get("tool_use_id").and_then(|v| v.as_str()).unwrap_or("");
                                    let text = b
                                        .get("content")
                                        .map(flatten_anthropic_content_text)
                                        .unwrap_or_default();
                                    oai_messages.push(json!({
                                        "role": "tool",
                                        "tool_call_id": call_id,
                                        "content": text,
                                    }));
                                }
                                Some("text") => {
                                    if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                        user_parts.push(json!({ "type": "text", "text": t }));
                                    }
                                }
                                Some("image") => {
                                    if let Some(src) = b.get("source") {
                                        let url = match src.get("type").and_then(|v| v.as_str()) {
                                            Some("base64") => {
                                                let mt = src
                                                    .get("media_type")
                                                    .and_then(|v| v.as_str())
                                                    .unwrap_or("image/png");
                                                let data = src
                                                    .get("data")
                                                    .and_then(|v| v.as_str())
                                                    .unwrap_or("");
                                                Some(format!("data:{};base64,{}", mt, data))
                                            }
                                            Some("url") => src
                                                .get("url")
                                                .and_then(|v| v.as_str())
                                                .map(ToString::to_string),
                                            _ => None,
                                        };
                                        if let Some(u) = url {
                                            user_parts.push(json!({
                                                "type": "image_url",
                                                "image_url": { "url": u },
                                            }));
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                        if !user_parts.is_empty() {
                            if user_parts.len() == 1 && user_parts[0]["type"] == "text" {
                                oai_messages.push(json!({
                                    "role": role,
                                    "content": user_parts[0]["text"],
                                }));
                            } else {
                                oai_messages.push(json!({
                                    "role": role,
                                    "content": user_parts,
                                }));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut out = json!({
        "model": resolved_model,
        "messages": oai_messages,
        "stream": stream,
    });

    if stream {
        out["stream_options"] = json!({ "include_usage": true });
    }
    if let Some(mt) = original.get("max_tokens") {
        out["max_tokens"] = mt.clone();
    }
    if let Some(temp) = original.get("temperature") {
        out["temperature"] = temp.clone();
    }
    if let Some(top_p) = original.get("top_p") {
        out["top_p"] = top_p.clone();
    }
    if let Some(stops) = original.get("stop_sequences") {
        out["stop"] = stops.clone();
    }

    if let Some(tools) = original.get("tools").and_then(|v| v.as_array()) {
        let converted: Vec<Value> = tools
            .iter()
            .filter_map(|t| {
                let name = t.get("name")?.as_str()?;
                let mut func = json!({
                    "name": name,
                    "parameters": t.get("input_schema").cloned().unwrap_or_else(|| json!({"type": "object"})),
                });
                if let Some(desc) = t.get("description") {
                    func["description"] = desc.clone();
                }
                Some(json!({
                    "type": "function",
                    "function": func,
                }))
            })
            .collect();
        if !converted.is_empty() {
            out["tools"] = Value::Array(converted);
        }
    }

    if let Some(tc) = original.get("tool_choice") {
        let converted = match tc.get("type").and_then(|v| v.as_str()) {
            Some("auto") => Some(json!("auto")),
            Some("any") => Some(json!("required")),
            Some("none") => Some(json!("none")),
            Some("tool") => tc
                .get("name")
                .and_then(|v| v.as_str())
                .map(|name| json!({ "type": "function", "function": { "name": name } })),
            _ => None,
        };
        if let Some(c) = converted {
            out["tool_choice"] = c;
        }
    }

    out
}

fn flatten_anthropic_content_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Array(arr) => arr
            .iter()
            .filter_map(|b| b.get("text").and_then(|v| v.as_str()))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Convert an OpenAI Responses JSON request into an OpenAI Chat Completions JSON request.
pub fn responses_to_openai_chat_request(
    original: &Value,
    resolved_model: &str,
    stream: bool,
) -> Value {
    let mut messages: Vec<Value> = Vec::new();
    if let Some(instr) = original.get("instructions").and_then(|v| v.as_str()) {
        if !instr.is_empty() {
            messages.push(json!({ "role": "system", "content": instr }));
        }
    }

    match original.get("input") {
        Some(Value::String(s)) => {
            messages.push(json!({ "role": "user", "content": s }));
        }
        Some(Value::Array(items)) => {
            for item in items {
                match item.get("type").and_then(|v| v.as_str()) {
                    Some("function_call") => {
                        let call_id = item.get("call_id").and_then(|v| v.as_str()).unwrap_or("");
                        let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let args = item
                            .get("arguments")
                            .and_then(|v| v.as_str())
                            .unwrap_or("{}");
                        messages.push(json!({
                            "role": "assistant",
                            "content": Value::Null,
                            "tool_calls": [{
                                "id": call_id,
                                "type": "function",
                                "function": { "name": name, "arguments": args }
                            }]
                        }));
                    }
                    Some("function_call_output") => {
                        let call_id = item.get("call_id").and_then(|v| v.as_str()).unwrap_or("");
                        let output = match item.get("output") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => other.to_string(),
                            None => String::new(),
                        };
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": output,
                        }));
                    }
                    _ => {
                        let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("user");
                        let content = match item.get("content") {
                            Some(Value::String(s)) => Value::String(s.clone()),
                            Some(Value::Array(parts)) => {
                                let converted: Vec<Value> = parts
                                    .iter()
                                    .filter_map(|p| match p.get("type").and_then(|v| v.as_str()) {
                                        Some("input_text") | Some("output_text") | Some("text") => {
                                            p.get("text")
                                                .and_then(|v| v.as_str())
                                                .map(|t| json!({ "type": "text", "text": t }))
                                        }
                                        Some("input_image") | Some("image_url") => p
                                            .get("image_url")
                                            .and_then(|v| v.as_str())
                                            .or_else(|| {
                                                p.get("image_url")
                                                    .and_then(|i| i.get("url"))
                                                    .and_then(|v| v.as_str())
                                            })
                                            .map(|u| {
                                                json!({ "type": "image_url", "image_url": { "url": u } })
                                            }),
                                        _ => None,
                                    })
                                    .collect();
                                Value::Array(converted)
                            }
                            _ => Value::String(String::new()),
                        };
                        messages.push(json!({ "role": role, "content": content }));
                    }
                }
            }
        }
        _ => {}
    }

    let mut out = json!({
        "model": resolved_model,
        "messages": messages,
        "stream": stream,
    });
    if stream {
        out["stream_options"] = json!({ "include_usage": true });
    }
    if let Some(mt) = original.get("max_output_tokens") {
        out["max_tokens"] = mt.clone();
    }
    if let Some(temp) = original.get("temperature") {
        out["temperature"] = temp.clone();
    }
    if let Some(top_p) = original.get("top_p") {
        out["top_p"] = top_p.clone();
    }
    if let Some(tools) = original.get("tools").and_then(|v| v.as_array()) {
        let converted: Vec<Value> = tools
            .iter()
            .filter_map(|t| {
                if t.get("function").is_some() {
                    return Some(t.clone());
                }
                let name = t.get("name")?.as_str()?;
                let mut func = json!({
                    "name": name,
                    "parameters": t.get("parameters").cloned().unwrap_or_else(|| json!({"type": "object"})),
                });
                if let Some(desc) = t.get("description") {
                    func["description"] = desc.clone();
                }
                Some(json!({ "type": "function", "function": func }))
            })
            .collect();
        if !converted.is_empty() {
            out["tools"] = Value::Array(converted);
        }
    }
    if let Some(tc) = original.get("tool_choice") {
        out["tool_choice"] = tc.clone();
    }
    out
}

// ---------------------------------------------------------------------------
// Cross-protocol non-streaming response translators
// ---------------------------------------------------------------------------

/// Convert an Anthropic Messages JSON response into an OpenAI Chat Completions JSON response.
pub fn anthropic_to_openai_chat_response(anth_resp: &Value, model: &str) -> Value {
    let id = anth_resp
        .get("id")
        .and_then(|v| v.as_str())
        .map(|s| format!("chatcmpl-{s}"))
        .unwrap_or_else(|| format!("chatcmpl-{}", Uuid::new_v4().simple()));

    let mut texts = Vec::new();
    let mut tool_calls = Vec::new();
    if let Some(blocks) = anth_resp.get("content").and_then(|v| v.as_array()) {
        for b in blocks {
            match b.get("type").and_then(|v| v.as_str()) {
                Some("text") => {
                    if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                        texts.push(t.to_string());
                    }
                }
                Some("tool_use") => {
                    let tc_id = b.get("id").and_then(|v| v.as_str()).unwrap_or("");
                    let name = b.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                    tool_calls.push(json!({
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": serde_json::to_string(&input).unwrap_or_else(|_| "{}".to_string()),
                        }
                    }));
                }
                _ => {}
            }
        }
    }

    let content_val = if texts.is_empty() && !tool_calls.is_empty() {
        Value::Null
    } else {
        Value::String(texts.join(""))
    };
    let finish_reason = match anth_resp.get("stop_reason").and_then(|v| v.as_str()) {
        Some("tool_use") => "tool_calls",
        Some("max_tokens") => "length",
        _ => "stop",
    };

    let mut message = json!({
        "role": "assistant",
        "content": content_val,
    });
    if !tool_calls.is_empty() {
        message["tool_calls"] = Value::Array(tool_calls);
    }

    let usage = extract_anthropic_usage(anth_resp).unwrap_or_default();
    let total_prompt = usage.total_prompt_tokens();

    json!({
        "id": id,
        "object": "chat.completion",
        "created": unix_timestamp_secs(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": total_prompt,
            "completion_tokens": usage.output_tokens,
            "total_tokens": total_prompt.saturating_add(usage.output_tokens),
            "prompt_tokens_details": {
                "cached_tokens": usage.cache_read_tokens,
            }
        }
    })
}

/// Convert an OpenAI Chat Completions JSON response into an Anthropic Messages JSON response.
pub fn openai_chat_to_anthropic_response(oai_resp: &Value, model: &str) -> Value {
    let id = oai_resp
        .get("id")
        .and_then(|v| v.as_str())
        .map(|s| format!("msg_{s}"))
        .unwrap_or_else(|| format!("msg_{}", Uuid::new_v4().simple()));

    let choice = oai_resp.get("choices").and_then(|c| c.get(0));
    let message = choice.and_then(|c| c.get("message"));
    let mut content = Vec::new();

    if let Some(text) = message
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
    {
        if !text.is_empty() {
            content.push(json!({ "type": "text", "text": text }));
        }
    }

    if let Some(tcs) = message
        .and_then(|m| m.get("tool_calls"))
        .and_then(|v| v.as_array())
    {
        for tc in tcs {
            let tc_id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
            let func = tc.get("function");
            let name = func
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let args_str = func
                .and_then(|f| f.get("arguments"))
                .and_then(|v| v.as_str())
                .unwrap_or("{}");
            let input: Value =
                serde_json::from_str(args_str).unwrap_or_else(|_| json!({ "raw": args_str }));
            content.push(json!({
                "type": "tool_use",
                "id": tc_id,
                "name": name,
                "input": input,
            }));
        }
    }

    if content.is_empty() {
        content.push(json!({ "type": "text", "text": "" }));
    }

    let stop_reason = match choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(|v| v.as_str())
    {
        Some("tool_calls") => "tool_use",
        Some("length") => "max_tokens",
        _ => "end_turn",
    };

    let usage = extract_openai_chat_usage(oai_resp).unwrap_or_default();

    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": usage.input_tokens,
            "cache_creation_input_tokens": usage.cache_creation_tokens,
            "cache_read_input_tokens": usage.cache_read_tokens,
            "output_tokens": usage.output_tokens,
        }
    })
}

/// Convert an OpenAI Chat Completions JSON response into an OpenAI Responses JSON response.
pub fn openai_chat_to_responses_response(oai_resp: &Value, model: &str) -> Value {
    let resp_id = format!("resp_{}", Uuid::new_v4().simple());
    let choice = oai_resp.get("choices").and_then(|c| c.get(0));
    let message = choice.and_then(|c| c.get("message"));
    let text = message
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let mut output_items = Vec::new();
    if !text.is_empty()
        || message
            .and_then(|m| m.get("tool_calls"))
            .and_then(|v| v.as_array())
            .is_none_or(|a| a.is_empty())
    {
        output_items.push(json!({
            "type": "message",
            "id": format!("msg_{}", Uuid::new_v4().simple()),
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": text,
                "annotations": []
            }]
        }));
    }

    if let Some(tcs) = message
        .and_then(|m| m.get("tool_calls"))
        .and_then(|v| v.as_array())
    {
        for tc in tcs {
            let call_id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
            let func = tc.get("function");
            let name = func
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let args = func
                .and_then(|f| f.get("arguments"))
                .and_then(|v| v.as_str())
                .unwrap_or("{}");
            output_items.push(json!({
                "type": "function_call",
                "id": format!("fc_{}", Uuid::new_v4().simple()),
                "call_id": call_id,
                "name": name,
                "arguments": args,
                "status": "completed"
            }));
        }
    }

    let usage = extract_openai_chat_usage(oai_resp).unwrap_or_default();
    let total_input = usage.total_prompt_tokens();

    json!({
        "id": resp_id,
        "object": "response",
        "created_at": unix_timestamp_secs(),
        "status": "completed",
        "model": model,
        "output": output_items,
        "output_text": text,
        "usage": {
            "input_tokens": total_input,
            "output_tokens": usage.output_tokens,
            "total_tokens": total_input.saturating_add(usage.output_tokens),
            "input_tokens_details": {
                "cached_tokens": usage.cache_read_tokens,
            }
        }
    })
}

/// Build a non-streaming response in the requested ingress protocol from plain text + usage.
pub fn text_to_protocol_response(
    protocol: ProxyProtocol,
    text: &str,
    model: &str,
    usage: TokenUsage,
) -> Value {
    let total_prompt = usage.total_prompt_tokens();
    match protocol {
        ProxyProtocol::OpenAiChat => json!({
            "id": format!("chatcmpl-{}", Uuid::new_v4().simple()),
            "object": "chat.completion",
            "created": unix_timestamp_secs(),
            "model": model,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": text },
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": total_prompt,
                "completion_tokens": usage.output_tokens,
                "total_tokens": total_prompt.saturating_add(usage.output_tokens),
                "prompt_tokens_details": { "cached_tokens": usage.cache_read_tokens }
            }
        }),
        ProxyProtocol::OpenAiResponses => json!({
            "id": format!("resp_{}", Uuid::new_v4().simple()),
            "object": "response",
            "created_at": unix_timestamp_secs(),
            "status": "completed",
            "model": model,
            "output": [{
                "type": "message",
                "id": format!("msg_{}", Uuid::new_v4().simple()),
                "status": "completed",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": text, "annotations": [] }]
            }],
            "output_text": text,
            "usage": {
                "input_tokens": total_prompt,
                "output_tokens": usage.output_tokens,
                "total_tokens": total_prompt.saturating_add(usage.output_tokens),
                "input_tokens_details": { "cached_tokens": usage.cache_read_tokens }
            }
        }),
        ProxyProtocol::AnthropicMessages => json!({
            "id": format!("msg_{}", Uuid::new_v4().simple()),
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{ "type": "text", "text": text }],
            "stop_reason": "end_turn",
            "stop_sequence": Value::Null,
            "usage": {
                "input_tokens": usage.input_tokens,
                "cache_creation_input_tokens": usage.cache_creation_tokens,
                "cache_read_input_tokens": usage.cache_read_tokens,
                "output_tokens": usage.output_tokens,
            }
        }),
    }
}

// ---------------------------------------------------------------------------
// Cross-protocol SSE stream translators
// ---------------------------------------------------------------------------

/// Translates Anthropic Messages SSE `data:` payloads into OpenAI Chat SSE chunks.
pub struct AnthropicToOpenAiSseTranslator {
    completion_id: String,
    created: u64,
    model: String,
    next_tool_index: usize,
    block_to_tool_index: HashMap<usize, usize>,
    usage: TokenUsage,
    sent_done: bool,
}

impl AnthropicToOpenAiSseTranslator {
    pub fn new(model: String) -> Self {
        Self {
            completion_id: format!("chatcmpl-{}", Uuid::new_v4().simple()),
            created: unix_timestamp_secs(),
            model,
            next_tool_index: 0,
            block_to_tool_index: HashMap::new(),
            usage: TokenUsage::default(),
            sent_done: false,
        }
    }

    pub fn usage(&self) -> TokenUsage {
        self.usage
    }

    pub fn process_data_line(&mut self, data: &str) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        let trimmed = data.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return out;
        }
        let Ok(json) = serde_json::from_str::<Value>(trimmed) else {
            return out;
        };

        match json.get("type").and_then(|v| v.as_str()) {
            Some("message_start") => {
                if let Some(u) = extract_anthropic_usage(&json) {
                    self.usage.input_tokens = u.input_tokens;
                    self.usage.cache_read_tokens = u.cache_read_tokens;
                    self.usage.cache_creation_tokens = u.cache_creation_tokens;
                }
                let chunk = json!({
                    "id": self.completion_id,
                    "object": "chat.completion.chunk",
                    "created": self.created,
                    "model": self.model,
                    "choices": [{
                        "index": 0,
                        "delta": { "role": "assistant", "content": "" },
                        "finish_reason": Value::Null,
                    }]
                });
                out.push(format!("data: {chunk}\n\n").into_bytes());
            }
            Some("content_block_start") => {
                let idx = json.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                if let Some(cb) = json.get("content_block") {
                    if cb.get("type").and_then(|v| v.as_str()) == Some("tool_use") {
                        let tool_idx = self.next_tool_index;
                        self.next_tool_index += 1;
                        self.block_to_tool_index.insert(idx, tool_idx);
                        let tc_id = cb.get("id").and_then(|v| v.as_str()).unwrap_or("");
                        let name = cb.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let chunk = json!({
                            "id": self.completion_id,
                            "object": "chat.completion.chunk",
                            "created": self.created,
                            "model": self.model,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": tool_idx,
                                        "id": tc_id,
                                        "type": "function",
                                        "function": { "name": name, "arguments": "" }
                                    }]
                                },
                                "finish_reason": Value::Null,
                            }]
                        });
                        out.push(format!("data: {chunk}\n\n").into_bytes());
                    }
                }
            }
            Some("content_block_delta") => {
                let idx = json.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                if let Some(delta) = json.get("delta") {
                    match delta.get("type").and_then(|v| v.as_str()) {
                        Some("text_delta") => {
                            if let Some(text) = delta.get("text").and_then(|v| v.as_str()) {
                                let chunk = json!({
                                    "id": self.completion_id,
                                    "object": "chat.completion.chunk",
                                    "created": self.created,
                                    "model": self.model,
                                    "choices": [{
                                        "index": 0,
                                        "delta": { "content": text },
                                        "finish_reason": Value::Null,
                                    }]
                                });
                                out.push(format!("data: {chunk}\n\n").into_bytes());
                            }
                        }
                        Some("input_json_delta") => {
                            if let Some(partial) =
                                delta.get("partial_json").and_then(|v| v.as_str())
                            {
                                let tool_idx =
                                    self.block_to_tool_index.get(&idx).copied().unwrap_or(0);
                                let chunk = json!({
                                    "id": self.completion_id,
                                    "object": "chat.completion.chunk",
                                    "created": self.created,
                                    "model": self.model,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [{
                                                "index": tool_idx,
                                                "function": { "arguments": partial }
                                            }]
                                        },
                                        "finish_reason": Value::Null,
                                    }]
                                });
                                out.push(format!("data: {chunk}\n\n").into_bytes());
                            }
                        }
                        _ => {}
                    }
                }
            }
            Some("message_delta") => {
                if let Some(u) = extract_anthropic_usage(&json) {
                    if u.output_tokens > 0 {
                        self.usage.output_tokens = u.output_tokens;
                    }
                }
                let finish_reason = match json
                    .get("delta")
                    .and_then(|d| d.get("stop_reason"))
                    .and_then(|v| v.as_str())
                {
                    Some("tool_use") => "tool_calls",
                    Some("max_tokens") => "length",
                    _ => "stop",
                };
                let total_prompt = self.usage.total_prompt_tokens();
                let chunk = json!({
                    "id": self.completion_id,
                    "object": "chat.completion.chunk",
                    "created": self.created,
                    "model": self.model,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": finish_reason,
                    }],
                    "usage": {
                        "prompt_tokens": total_prompt,
                        "completion_tokens": self.usage.output_tokens,
                        "total_tokens": total_prompt.saturating_add(self.usage.output_tokens),
                        "prompt_tokens_details": {
                            "cached_tokens": self.usage.cache_read_tokens,
                        }
                    }
                });
                out.push(format!("data: {chunk}\n\n").into_bytes());
            }
            Some("message_stop") if !self.sent_done => {
                self.sent_done = true;
                out.push(b"data: [DONE]\n\n".to_vec());
            }
            _ => {}
        }
        out
    }

    pub fn finish(&mut self) -> Vec<Vec<u8>> {
        if self.sent_done {
            Vec::new()
        } else {
            self.sent_done = true;
            vec![b"data: [DONE]\n\n".to_vec()]
        }
    }
}

/// Translates OpenAI Chat Completions SSE `data:` payloads into Anthropic Messages SSE frames.
pub struct OpenAiToAnthropicSseTranslator {
    msg_id: String,
    model: String,
    started: bool,
    next_block_index: usize,
    text_block_index: Option<usize>,
    tool_index_to_block: HashMap<usize, usize>,
    open_block: Option<usize>,
    stop_reason: &'static str,
    usage: TokenUsage,
    finished: bool,
}

impl OpenAiToAnthropicSseTranslator {
    pub fn new(model: String) -> Self {
        Self {
            msg_id: format!("msg_{}", Uuid::new_v4().simple()),
            model,
            started: false,
            next_block_index: 0,
            text_block_index: None,
            tool_index_to_block: HashMap::new(),
            open_block: None,
            stop_reason: "end_turn",
            usage: TokenUsage::default(),
            finished: false,
        }
    }

    pub fn usage(&self) -> TokenUsage {
        self.usage
    }

    fn ensure_started(&mut self, out: &mut Vec<Vec<u8>>) {
        if self.started {
            return;
        }
        self.started = true;
        let ev = json!({
            "type": "message_start",
            "message": {
                "id": self.msg_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": self.model,
                "stop_reason": Value::Null,
                "stop_sequence": Value::Null,
                "usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                }
            }
        });
        out.push(format!("event: message_start\ndata: {ev}\n\n").into_bytes());
    }

    fn close_open_block(&mut self, out: &mut Vec<Vec<u8>>) {
        if let Some(idx) = self.open_block.take() {
            if self.text_block_index == Some(idx) {
                self.text_block_index = None;
            }
            let ev = json!({
                "type": "content_block_stop",
                "index": idx,
            });
            out.push(format!("event: content_block_stop\ndata: {ev}\n\n").into_bytes());
        }
    }

    pub fn process_data_line(&mut self, data: &str) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        let trimmed = data.trim();
        if trimmed.is_empty() {
            return out;
        }
        if trimmed == "[DONE]" {
            out.extend(self.finish());
            return out;
        }
        let Ok(json) = serde_json::from_str::<Value>(trimmed) else {
            return out;
        };

        if let Some(u) = extract_openai_chat_usage(&json) {
            self.usage = u;
        }

        let Some(choice) = json.get("choices").and_then(|c| c.get(0)) else {
            return out;
        };

        self.ensure_started(&mut out);

        if let Some(delta) = choice.get("delta") {
            if let Some(text) = delta.get("content").and_then(|v| v.as_str()) {
                if !text.is_empty() {
                    let blk_idx = match self.text_block_index {
                        Some(idx) => idx,
                        None => {
                            self.close_open_block(&mut out);
                            let idx = self.next_block_index;
                            self.next_block_index += 1;
                            self.text_block_index = Some(idx);
                            self.open_block = Some(idx);
                            let start_ev = json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": { "type": "text", "text": "" }
                            });
                            out.push(
                                format!("event: content_block_start\ndata: {start_ev}\n\n")
                                    .into_bytes(),
                            );
                            idx
                        }
                    };
                    let delta_ev = json!({
                        "type": "content_block_delta",
                        "index": blk_idx,
                        "delta": { "type": "text_delta", "text": text }
                    });
                    out.push(
                        format!("event: content_block_delta\ndata: {delta_ev}\n\n").into_bytes(),
                    );
                }
            }

            if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    let oai_idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let blk_idx = match self.tool_index_to_block.get(&oai_idx).copied() {
                        Some(idx) => idx,
                        None => {
                            self.close_open_block(&mut out);
                            let idx = self.next_block_index;
                            self.next_block_index += 1;
                            self.tool_index_to_block.insert(oai_idx, idx);
                            self.open_block = Some(idx);
                            let tc_id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                            let name = tc
                                .get("function")
                                .and_then(|f| f.get("name"))
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            let start_ev = json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": tc_id,
                                    "name": name,
                                    "input": {}
                                }
                            });
                            out.push(
                                format!("event: content_block_start\ndata: {start_ev}\n\n")
                                    .into_bytes(),
                            );
                            idx
                        }
                    };
                    if let Some(args) = tc
                        .get("function")
                        .and_then(|f| f.get("arguments"))
                        .and_then(|v| v.as_str())
                    {
                        if !args.is_empty() {
                            let delta_ev = json!({
                                "type": "content_block_delta",
                                "index": blk_idx,
                                "delta": { "type": "input_json_delta", "partial_json": args }
                            });
                            out.push(
                                format!("event: content_block_delta\ndata: {delta_ev}\n\n")
                                    .into_bytes(),
                            );
                        }
                    }
                }
            }
        }

        if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
            self.stop_reason = match fr {
                "tool_calls" => "tool_use",
                "length" => "max_tokens",
                _ => "end_turn",
            };
        }

        out
    }

    pub fn finish(&mut self) -> Vec<Vec<u8>> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;
        let mut out = Vec::new();
        self.ensure_started(&mut out);
        self.close_open_block(&mut out);

        let delta_ev = json!({
            "type": "message_delta",
            "delta": {
                "stop_reason": self.stop_reason,
                "stop_sequence": Value::Null,
            },
            "usage": {
                "input_tokens": self.usage.input_tokens,
                "cache_read_input_tokens": self.usage.cache_read_tokens,
                "output_tokens": self.usage.output_tokens,
            }
        });
        out.push(format!("event: message_delta\ndata: {delta_ev}\n\n").into_bytes());
        out.push(b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n".to_vec());
        out
    }
}

#[derive(Debug, Clone)]
struct ResponsesToolCallState {
    output_index: usize,
    item_id: String,
    call_id: String,
    name: String,
    arguments: String,
}

/// Translates OpenAI Chat Completions SSE `data:` payloads into OpenAI Responses SSE events.
pub struct OpenAiChatToResponsesSseTranslator {
    resp_id: String,
    msg_id: String,
    model: String,
    started: bool,
    next_output_index: usize,
    msg_output_index: Option<usize>,
    accumulated_text: String,
    tool_calls: std::collections::BTreeMap<usize, ResponsesToolCallState>,
    usage: TokenUsage,
    finished: bool,
}

impl OpenAiChatToResponsesSseTranslator {
    pub fn new(model: String) -> Self {
        Self {
            resp_id: format!("resp_{}", Uuid::new_v4().simple()),
            msg_id: format!("msg_{}", Uuid::new_v4().simple()),
            model,
            started: false,
            next_output_index: 0,
            msg_output_index: None,
            accumulated_text: String::new(),
            tool_calls: std::collections::BTreeMap::new(),
            usage: TokenUsage::default(),
            finished: false,
        }
    }

    pub fn usage(&self) -> TokenUsage {
        self.usage
    }

    fn ensure_started(&mut self, out: &mut Vec<Vec<u8>>) {
        if self.started {
            return;
        }
        self.started = true;
        let created = json!({
            "type": "response.created",
            "response": {
                "id": self.resp_id,
                "object": "response",
                "status": "in_progress",
                "model": self.model,
            }
        });
        out.push(format!("event: response.created\ndata: {created}\n\n").into_bytes());
    }

    pub fn process_data_line(&mut self, data: &str) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        let trimmed = data.trim();
        if trimmed.is_empty() {
            return out;
        }
        if trimmed == "[DONE]" {
            out.extend(self.finish());
            return out;
        }
        let Ok(json) = serde_json::from_str::<Value>(trimmed) else {
            return out;
        };
        if let Some(u) = extract_openai_chat_usage(&json) {
            self.usage = u;
        }
        let Some(choice) = json.get("choices").and_then(|c| c.get(0)) else {
            return out;
        };
        self.ensure_started(&mut out);

        if let Some(delta) = choice.get("delta") {
            if let Some(text) = delta.get("content").and_then(|v| v.as_str()) {
                if !text.is_empty() {
                    let out_idx = match self.msg_output_index {
                        Some(idx) => idx,
                        None => {
                            let idx = self.next_output_index;
                            self.next_output_index += 1;
                            self.msg_output_index = Some(idx);
                            let added = json!({
                                "type": "response.output_item.added",
                                "output_index": idx,
                                "item": {
                                    "type": "message",
                                    "id": self.msg_id,
                                    "status": "in_progress",
                                    "role": "assistant",
                                    "content": []
                                }
                            });
                            out.push(
                                format!("event: response.output_item.added\ndata: {added}\n\n")
                                    .into_bytes(),
                            );
                            idx
                        }
                    };
                    self.accumulated_text.push_str(text);
                    let delta_ev = json!({
                        "type": "response.output_text.delta",
                        "item_id": self.msg_id,
                        "output_index": out_idx,
                        "content_index": 0,
                        "delta": text,
                    });
                    out.push(
                        format!("event: response.output_text.delta\ndata: {delta_ev}\n\n")
                            .into_bytes(),
                    );
                }
            }

            if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    let oai_idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let is_new = !self.tool_calls.contains_key(&oai_idx);
                    if is_new {
                        let out_idx = self.next_output_index;
                        self.next_output_index += 1;
                        let item_id = format!("fc_{}", Uuid::new_v4().simple());
                        let call_id = tc
                            .get("id")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("call_{}", Uuid::new_v4().simple()));
                        let name = tc
                            .get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let added = json!({
                            "type": "response.output_item.added",
                            "output_index": out_idx,
                            "item": {
                                "type": "function_call",
                                "id": item_id,
                                "call_id": call_id,
                                "name": name,
                                "arguments": "",
                                "status": "in_progress",
                            }
                        });
                        out.push(
                            format!("event: response.output_item.added\ndata: {added}\n\n")
                                .into_bytes(),
                        );
                        self.tool_calls.insert(
                            oai_idx,
                            ResponsesToolCallState {
                                output_index: out_idx,
                                item_id,
                                call_id,
                                name,
                                arguments: String::new(),
                            },
                        );
                    } else if let Some(st) = self.tool_calls.get_mut(&oai_idx) {
                        if st.name.is_empty() {
                            if let Some(name) = tc
                                .get("function")
                                .and_then(|f| f.get("name"))
                                .and_then(|v| v.as_str())
                                .filter(|s| !s.is_empty())
                            {
                                st.name = name.to_string();
                            }
                        }
                    }

                    if let Some(args) = tc
                        .get("function")
                        .and_then(|f| f.get("arguments"))
                        .and_then(|v| v.as_str())
                    {
                        if !args.is_empty() {
                            if let Some(st) = self.tool_calls.get_mut(&oai_idx) {
                                st.arguments.push_str(args);
                                let delta_ev = json!({
                                    "type": "response.function_call_arguments.delta",
                                    "item_id": st.item_id,
                                    "output_index": st.output_index,
                                    "delta": args,
                                });
                                out.push(
                                    format!(
                                        "event: response.function_call_arguments.delta\ndata: {delta_ev}\n\n"
                                    )
                                    .into_bytes(),
                                );
                            }
                        }
                    }
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<Vec<u8>> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;
        let mut out = Vec::new();
        self.ensure_started(&mut out);

        let mut output_items: Vec<(usize, Value)> = Vec::new();
        if let Some(out_idx) = self.msg_output_index {
            let text_done = json!({
                "type": "response.output_text.done",
                "item_id": self.msg_id,
                "output_index": out_idx,
                "content_index": 0,
                "text": self.accumulated_text,
            });
            out.push(
                format!("event: response.output_text.done\ndata: {text_done}\n\n").into_bytes(),
            );
            let msg_item = json!({
                "type": "message",
                "id": self.msg_id,
                "status": "completed",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": self.accumulated_text,
                    "annotations": []
                }]
            });
            let item_done = json!({
                "type": "response.output_item.done",
                "output_index": out_idx,
                "item": msg_item,
            });
            out.push(
                format!("event: response.output_item.done\ndata: {item_done}\n\n").into_bytes(),
            );
            output_items.push((out_idx, msg_item));
        }

        for st in self.tool_calls.values() {
            let args_done = json!({
                "type": "response.function_call_arguments.done",
                "item_id": st.item_id,
                "output_index": st.output_index,
                "arguments": st.arguments,
            });
            out.push(
                format!("event: response.function_call_arguments.done\ndata: {args_done}\n\n")
                    .into_bytes(),
            );
            let fc_item = json!({
                "type": "function_call",
                "id": st.item_id,
                "call_id": st.call_id,
                "name": st.name,
                "arguments": st.arguments,
                "status": "completed",
            });
            let item_done = json!({
                "type": "response.output_item.done",
                "output_index": st.output_index,
                "item": fc_item,
            });
            out.push(
                format!("event: response.output_item.done\ndata: {item_done}\n\n").into_bytes(),
            );
            output_items.push((st.output_index, fc_item));
        }

        output_items.sort_by_key(|(idx, _)| *idx);
        let output: Vec<Value> = output_items.into_iter().map(|(_, v)| v).collect();

        let total_input = self.usage.total_prompt_tokens();
        let completed = json!({
            "type": "response.completed",
            "response": {
                "id": self.resp_id,
                "object": "response",
                "status": "completed",
                "model": self.model,
                "output": output,
                "output_text": self.accumulated_text,
                "usage": {
                    "input_tokens": total_input,
                    "output_tokens": self.usage.output_tokens,
                    "total_tokens": total_input.saturating_add(self.usage.output_tokens),
                    "input_tokens_details": {
                        "cached_tokens": self.usage.cache_read_tokens,
                    }
                }
            }
        });
        out.push(format!("event: response.completed\ndata: {completed}\n\n").into_bytes());
        out
    }
}

/// Translates Anthropic Messages SSE `data:` payloads directly into OpenAI Responses SSE events.
pub struct AnthropicToResponsesSseTranslator {
    resp_id: String,
    msg_id: String,
    model: String,
    started: bool,
    next_output_index: usize,
    msg_output_index: Option<usize>,
    accumulated_text: String,
    /// Maps Anthropic `content_block` index -> `ResponsesToolCallState`.
    tool_calls: std::collections::BTreeMap<usize, ResponsesToolCallState>,
    usage: TokenUsage,
    finished: bool,
}

impl AnthropicToResponsesSseTranslator {
    pub fn new(model: String) -> Self {
        Self {
            resp_id: format!("resp_{}", Uuid::new_v4().simple()),
            msg_id: format!("msg_{}", Uuid::new_v4().simple()),
            model,
            started: false,
            next_output_index: 0,
            msg_output_index: None,
            accumulated_text: String::new(),
            tool_calls: std::collections::BTreeMap::new(),
            usage: TokenUsage::default(),
            finished: false,
        }
    }

    pub fn usage(&self) -> TokenUsage {
        self.usage
    }

    fn ensure_started(&mut self, out: &mut Vec<Vec<u8>>) {
        if self.started {
            return;
        }
        self.started = true;
        let created = json!({
            "type": "response.created",
            "response": {
                "id": self.resp_id,
                "object": "response",
                "status": "in_progress",
                "model": self.model,
            }
        });
        out.push(format!("event: response.created\ndata: {created}\n\n").into_bytes());
    }

    pub fn process_data_line(&mut self, data: &str) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        let trimmed = data.trim();
        if trimmed.is_empty() {
            return out;
        }
        let Ok(json) = serde_json::from_str::<Value>(trimmed) else {
            return out;
        };
        tap_sse_usage(ProviderApi::AnthropicMessages, trimmed, &mut self.usage);

        let ev_type = json.get("type").and_then(|v| v.as_str()).unwrap_or("");
        match ev_type {
            "message_start" => {
                self.ensure_started(&mut out);
            }
            "content_block_start" => {
                self.ensure_started(&mut out);
                let block_idx = json.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let cb = json.get("content_block");
                let cb_type = cb.and_then(|b| b.get("type")).and_then(|v| v.as_str());
                if cb_type == Some("tool_use") {
                    let out_idx = self.next_output_index;
                    self.next_output_index += 1;
                    let item_id = format!("fc_{}", Uuid::new_v4().simple());
                    let call_id = cb
                        .and_then(|b| b.get("id"))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("call_{}", Uuid::new_v4().simple()));
                    let name = cb
                        .and_then(|b| b.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let added = json!({
                        "type": "response.output_item.added",
                        "output_index": out_idx,
                        "item": {
                            "type": "function_call",
                            "id": item_id,
                            "call_id": call_id,
                            "name": name,
                            "arguments": "",
                            "status": "in_progress",
                        }
                    });
                    out.push(
                        format!("event: response.output_item.added\ndata: {added}\n\n")
                            .into_bytes(),
                    );
                    self.tool_calls.insert(
                        block_idx,
                        ResponsesToolCallState {
                            output_index: out_idx,
                            item_id,
                            call_id,
                            name,
                            arguments: String::new(),
                        },
                    );
                }
            }
            "content_block_delta" => {
                self.ensure_started(&mut out);
                let block_idx = json.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                if let Some(delta) = json.get("delta") {
                    let dtype = delta.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    if dtype == "text_delta" {
                        if let Some(text) = delta.get("text").and_then(|v| v.as_str()) {
                            if !text.is_empty() {
                                let out_idx = match self.msg_output_index {
                                    Some(idx) => idx,
                                    None => {
                                        let idx = self.next_output_index;
                                        self.next_output_index += 1;
                                        self.msg_output_index = Some(idx);
                                        let added = json!({
                                            "type": "response.output_item.added",
                                            "output_index": idx,
                                            "item": {
                                                "type": "message",
                                                "id": self.msg_id,
                                                "status": "in_progress",
                                                "role": "assistant",
                                                "content": []
                                            }
                                        });
                                        out.push(
                                            format!(
                                                "event: response.output_item.added\ndata: {added}\n\n"
                                            )
                                            .into_bytes(),
                                        );
                                        idx
                                    }
                                };
                                self.accumulated_text.push_str(text);
                                let delta_ev = json!({
                                    "type": "response.output_text.delta",
                                    "item_id": self.msg_id,
                                    "output_index": out_idx,
                                    "content_index": 0,
                                    "delta": text,
                                });
                                out.push(
                                    format!(
                                        "event: response.output_text.delta\ndata: {delta_ev}\n\n"
                                    )
                                    .into_bytes(),
                                );
                            }
                        }
                    } else if dtype == "input_json_delta" {
                        if let Some(partial) = delta.get("partial_json").and_then(|v| v.as_str()) {
                            if !partial.is_empty() {
                                if let Some(st) = self.tool_calls.get_mut(&block_idx) {
                                    st.arguments.push_str(partial);
                                    let delta_ev = json!({
                                        "type": "response.function_call_arguments.delta",
                                        "item_id": st.item_id,
                                        "output_index": st.output_index,
                                        "delta": partial,
                                    });
                                    out.push(
                                        format!(
                                            "event: response.function_call_arguments.delta\ndata: {delta_ev}\n\n"
                                        )
                                        .into_bytes(),
                                    );
                                }
                            }
                        }
                    }
                }
            }
            "message_stop" => {
                out.extend(self.finish());
            }
            _ => {}
        }
        out
    }

    pub fn finish(&mut self) -> Vec<Vec<u8>> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;
        let mut out = Vec::new();
        self.ensure_started(&mut out);

        let mut output_items: Vec<(usize, Value)> = Vec::new();
        if let Some(out_idx) = self.msg_output_index {
            let text_done = json!({
                "type": "response.output_text.done",
                "item_id": self.msg_id,
                "output_index": out_idx,
                "content_index": 0,
                "text": self.accumulated_text,
            });
            out.push(
                format!("event: response.output_text.done\ndata: {text_done}\n\n").into_bytes(),
            );
            let msg_item = json!({
                "type": "message",
                "id": self.msg_id,
                "status": "completed",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": self.accumulated_text,
                    "annotations": []
                }]
            });
            let item_done = json!({
                "type": "response.output_item.done",
                "output_index": out_idx,
                "item": msg_item,
            });
            out.push(
                format!("event: response.output_item.done\ndata: {item_done}\n\n").into_bytes(),
            );
            output_items.push((out_idx, msg_item));
        }

        for st in self.tool_calls.values() {
            let args_done = json!({
                "type": "response.function_call_arguments.done",
                "item_id": st.item_id,
                "output_index": st.output_index,
                "arguments": st.arguments,
            });
            out.push(
                format!("event: response.function_call_arguments.done\ndata: {args_done}\n\n")
                    .into_bytes(),
            );
            let fc_item = json!({
                "type": "function_call",
                "id": st.item_id,
                "call_id": st.call_id,
                "name": st.name,
                "arguments": st.arguments,
                "status": "completed",
            });
            let item_done = json!({
                "type": "response.output_item.done",
                "output_index": st.output_index,
                "item": fc_item,
            });
            out.push(
                format!("event: response.output_item.done\ndata: {item_done}\n\n").into_bytes(),
            );
            output_items.push((st.output_index, fc_item));
        }

        output_items.sort_by_key(|(idx, _)| *idx);
        let output: Vec<Value> = output_items.into_iter().map(|(_, v)| v).collect();

        let total_input = self.usage.total_prompt_tokens();
        let completed = json!({
            "type": "response.completed",
            "response": {
                "id": self.resp_id,
                "object": "response",
                "status": "completed",
                "model": self.model,
                "output": output,
                "output_text": self.accumulated_text,
                "usage": {
                    "input_tokens": total_input,
                    "output_tokens": self.usage.output_tokens,
                    "total_tokens": total_input.saturating_add(self.usage.output_tokens),
                    "input_tokens_details": {
                        "cached_tokens": self.usage.cache_read_tokens,
                    }
                }
            }
        });
        out.push(format!("event: response.completed\ndata: {completed}\n\n").into_bytes());
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prepare_passthrough_preserves_openai_tool_calls_and_multimodal() {
        let req = json!({
            "model": "mycel/frontier",
            "messages": [
                { "role": "system", "content": "You are a coding agent." },
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": "Fix this UI" },
                        { "type": "image_url", "image_url": { "url": "https://example.com/ui.png" } }
                    ]
                },
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": { "name": "read_file", "arguments": "{\"path\":\"src/main.rs\"}" }
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": "fn main() {}"
                }
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": { "type": "object", "properties": { "path": { "type": "string" } } }
                }
            }],
            "tool_choice": "auto",
            "response_format": { "type": "json_object" },
            "stream": true
        });

        let bytes = prepare_passthrough_body(ProxyProtocol::OpenAiChat, &req, "gpt-4o", true)
            .expect("prepare passthrough");
        let out: Value = serde_json::from_slice(&bytes).expect("valid json");

        assert_eq!(out["model"], "gpt-4o");
        assert_eq!(out["messages"].as_array().unwrap().len(), 4);
        assert_eq!(out["messages"][1]["content"][1]["type"], "image_url");
        assert_eq!(out["messages"][2]["tool_calls"][0]["id"], "call_1");
        assert_eq!(out["messages"][3]["tool_call_id"], "call_1");
        assert_eq!(out["tools"][0]["function"]["name"], "read_file");
        assert_eq!(out["tool_choice"], "auto");
        assert_eq!(out["response_format"]["type"], "json_object");
        assert_eq!(out["stream_options"]["include_usage"], true);
    }

    #[test]
    fn test_usage_extraction_and_sse_tapping_with_cache_tokens() {
        // OpenAI Chat Completions usage with cached_tokens
        let oai_json = json!({
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 50,
                "prompt_tokens_details": { "cached_tokens": 750 }
            }
        });
        let u1 = extract_openai_chat_usage(&oai_json).unwrap();
        assert_eq!(u1.input_tokens, 250);
        assert_eq!(u1.cache_read_tokens, 750);
        assert_eq!(u1.output_tokens, 50);
        assert_eq!(u1.total_prompt_tokens(), 1000);

        // OpenAI Responses usage with cached_tokens
        let resp_json = json!({
            "usage": {
                "input_tokens": 600,
                "output_tokens": 30,
                "input_tokens_details": { "cached_tokens": 400 }
            }
        });
        let u2 = extract_openai_responses_usage(&resp_json).unwrap();
        assert_eq!(u2.input_tokens, 200);
        assert_eq!(u2.cache_read_tokens, 400);
        assert_eq!(u2.output_tokens, 30);

        // Anthropic SSE tapping across message_start + message_delta
        let mut anth_acc = TokenUsage::default();
        tap_sse_usage(
            ProviderApi::AnthropicMessages,
            r#"{"type":"message_start","message":{"usage":{"input_tokens":120,"cache_read_input_tokens":900,"cache_creation_input_tokens":80}}}"#,
            &mut anth_acc,
        );
        tap_sse_usage(
            ProviderApi::AnthropicMessages,
            r#"{"type":"message_delta","usage":{"output_tokens":45}}"#,
            &mut anth_acc,
        );
        assert_eq!(anth_acc.input_tokens, 120);
        assert_eq!(anth_acc.cache_read_tokens, 900);
        assert_eq!(anth_acc.cache_creation_tokens, 80);
        assert_eq!(anth_acc.output_tokens, 45);
        assert_eq!(anth_acc.total_prompt_tokens(), 1100);
    }

    #[test]
    fn test_anthropic_and_openai_cross_protocol_tool_translation() {
        let anth_req = json!({
            "model": "mycel/cheap",
            "max_tokens": 1024,
            "system": [{ "type": "text", "text": "Be terse", "cache_control": { "type": "ephemeral" } }],
            "tools": [{
                "name": "bash",
                "description": "Run command",
                "input_schema": { "type": "object" },
                "cache_control": { "type": "ephemeral" }
            }],
            "tool_choice": { "type": "any" },
            "messages": [
                { "role": "user", "content": "Check pwd" },
                {
                    "role": "assistant",
                    "content": [
                        { "type": "tool_use", "id": "toolu_1", "name": "bash", "input": { "cmd": "pwd" } }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        { "type": "tool_result", "tool_use_id": "toolu_1", "content": "/home/agent" }
                    ]
                }
            ]
        });

        let oai_req = anthropic_to_openai_chat_request(&anth_req, "gpt-4o-mini", false);
        assert_eq!(oai_req["model"], "gpt-4o-mini");
        assert_eq!(oai_req["messages"][0]["role"], "system");
        assert_eq!(oai_req["messages"][2]["tool_calls"][0]["id"], "toolu_1");
        assert_eq!(oai_req["messages"][3]["role"], "tool");
        assert_eq!(oai_req["messages"][3]["tool_call_id"], "toolu_1");
        assert_eq!(oai_req["tools"][0]["function"]["name"], "bash");
        assert_eq!(oai_req["tool_choice"], "required");

        // Streaming OpenAI tool_calls -> Anthropic SSE events
        let mut t = OpenAiToAnthropicSseTranslator::new("gpt-4o-mini".to_string());
        let ev1 = t.process_data_line(
            r#"{"choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_9","type":"function","function":{"name":"bash","arguments":"{\"cmd\":"}}]}}]}"#,
        );
        let s1 = ev1
            .into_iter()
            .map(|b| String::from_utf8(b).unwrap())
            .collect::<Vec<_>>()
            .join("");
        assert!(s1.contains("event: message_start"));
        assert!(s1.contains("event: content_block_start"));
        assert!(s1.contains("\"type\":\"tool_use\""));
        assert!(s1.contains("\"type\":\"input_json_delta\""));

        let ev2 = t.process_data_line(
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"pwd\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":50,"completion_tokens":12,"prompt_tokens_details":{"cached_tokens":30}}}"#,
        );
        let ev3 = t.process_data_line("[DONE]");
        let tail = [ev2, ev3]
            .concat()
            .into_iter()
            .map(|b| String::from_utf8(b).unwrap())
            .collect::<Vec<_>>()
            .join("");
        assert!(tail.contains("\"stop_reason\":\"tool_use\""));
        assert!(tail.contains("\"cache_read_input_tokens\":30"));
        assert!(tail.contains("event: message_stop"));
    }

    #[test]
    fn test_sprint1_sse_translators_tool_calls_and_block_indexing() {
        // 1. OpenAI Chat -> Responses SSE preserves streaming delta.tool_calls AND response.completed.output
        let mut o2r = OpenAiChatToResponsesSseTranslator::new("gpt-4o".to_string());
        let c1 = o2r
            .process_data_line(r#"{"choices":[{"index":0,"delta":{"content":"Running check."}}]}"#);
        let c2 = o2r.process_data_line(
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"bash","arguments":"{\"cmd\":"}}]}}]}"#,
        );
        let c3 = o2r.process_data_line(
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"cargo test\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":20,"completion_tokens":10}}"#,
        );
        let c4 = o2r.process_data_line("[DONE]");
        let all_o2r = [c1, c2, c3, c4]
            .concat()
            .into_iter()
            .map(|b| String::from_utf8(b).unwrap())
            .collect::<Vec<_>>()
            .join("");
        assert!(all_o2r.contains("event: response.function_call_arguments.delta"));
        assert!(all_o2r.contains("event: response.function_call_arguments.done"));
        assert!(all_o2r.contains("\"type\":\"function_call\""));
        assert!(all_o2r.contains("\"call_id\":\"call_1\""));
        assert!(all_o2r.contains("\"name\":\"bash\""));
        assert!(all_o2r.contains("\"output\":["));

        // 2. Anthropic -> OpenAI Responses SSE translates both text and tool_use blocks
        let mut a2r = AnthropicToResponsesSseTranslator::new("claude-sonnet-4".to_string());
        let a1 = a2r.process_data_line(
            r#"{"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":42}}}"#,
        );
        let a2 = a2r.process_data_line(
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
        );
        let a3 = a2r.process_data_line(
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Checking."}}"#,
        );
        let a4 = a2r.process_data_line(
            r#"{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_9","name":"read_file","input":{}}}"#,
        );
        let a5 = a2r.process_data_line(
            r#"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"path\":\"Cargo.toml\"}"}}"#,
        );
        let a6 = a2r.process_data_line(
            r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":15}}"#,
        );
        let a7 = a2r.process_data_line(r#"{"type":"message_stop"}"#);
        let all_a2r = [a1, a2, a3, a4, a5, a6, a7]
            .concat()
            .into_iter()
            .map(|b| String::from_utf8(b).unwrap())
            .collect::<Vec<_>>()
            .join("");
        assert!(all_a2r.contains("event: response.output_text.delta"));
        assert!(all_a2r.contains("event: response.function_call_arguments.delta"));
        assert!(all_a2r.contains("\"call_id\":\"toolu_9\""));
        assert!(all_a2r.contains("\"name\":\"read_file\""));
        assert!(all_a2r.contains("event: response.completed"));
        assert_eq!(a2r.usage().input_tokens, 42);
        assert_eq!(a2r.usage().output_tokens, 15);

        // 3. OpenAI -> Anthropic SSE opens a fresh content block index if text resumes after tool_use
        let mut o2a = OpenAiToAnthropicSseTranslator::new("gpt-4o".to_string());
        let _ = o2a.process_data_line(r#"{"choices":[{"index":0,"delta":{"content":"first"}}]}"#);
        let _ = o2a.process_data_line(
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"ls","arguments":"{}"}}]}}]}"#,
        );
        let after_tool =
            o2a.process_data_line(r#"{"choices":[{"index":0,"delta":{"content":"after"}}]}"#);
        let after_str = after_tool
            .into_iter()
            .map(|b| String::from_utf8(b).unwrap())
            .collect::<Vec<_>>()
            .join("");
        assert!(
            after_str.contains("\"type\":\"content_block_start\",\"index\":2")
                || (after_str.contains("\"type\":\"content_block_start\"")
                    && after_str.contains("\"index\":2")),
            "expected new text block index 2 after closed tool block, got: {after_str}"
        );
    }
}
