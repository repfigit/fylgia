//! Hardware-aware local LLM server discovery and model recommendation.

use anyhow::{anyhow, Context, Result};
use serde::Deserialize;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const MAX_PROBE_BODY_BYTES: usize = 1024 * 1024;

/// Detected host hardware capabilities relevant to local LLM sizing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareProfile {
    pub total_ram_gib: u64,
    pub gpu_vram_gib: Option<u64>,
    pub unified_memory: bool,
    pub effective_budget_gib: u64,
}

/// Recommended local Ollama model sized for the user's hardware tier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRecommendation {
    pub id: &'static str,
    pub size_label: &'static str,
    pub description: &'static str,
}

/// Supported popular local LLM server types probed during `mycel up`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalServerKind {
    Ollama,
    LmStudio,
    LlamaCpp,
    Omlx,
}

impl LocalServerKind {
    pub fn display_name(self) -> &'static str {
        match self {
            LocalServerKind::Ollama => "Ollama",
            LocalServerKind::LmStudio => "LM Studio",
            LocalServerKind::LlamaCpp => "llama.cpp",
            LocalServerKind::Omlx => "omlx",
        }
    }

    pub fn config_backend(self) -> &'static str {
        match self {
            LocalServerKind::Ollama => "ollama",
            LocalServerKind::LmStudio | LocalServerKind::LlamaCpp | LocalServerKind::Omlx => {
                "llama-cpp"
            }
        }
    }
}

/// A reachable local LLM server and its currently installed/loaded models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredLocalServer {
    pub kind: LocalServerKind,
    pub base_url: String,
    pub models: Vec<String>,
}

/// Host:port endpoints probed by `discover_local_servers`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalServerEndpoints {
    pub ollama_addr: String,
    pub lm_studio_addr: String,
    pub llama_cpp_addr: String,
    pub omlx_addr: String,
}

impl Default for LocalServerEndpoints {
    fn default() -> Self {
        Self {
            ollama_addr: "127.0.0.1:11434".to_string(),
            lm_studio_addr: "127.0.0.1:1234".to_string(),
            llama_cpp_addr: "127.0.0.1:8080".to_string(),
            omlx_addr: "127.0.0.1:8000".to_string(),
        }
    }
}

/// Compute effective model memory budget in GiB.
///
/// Uses discrete GPU VRAM when available; otherwise ~60% of total system RAM.
pub fn compute_effective_budget_gib(total_ram_gib: u64, gpu_vram_gib: Option<u64>) -> u64 {
    if let Some(vram) = gpu_vram_gib.filter(|&v| v > 0) {
        return vram;
    }
    if total_ram_gib == 0 {
        return 0;
    }
    ((total_ram_gib as f64) * 0.60).round().max(1.0) as u64
}

/// Parse `nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits` output (MiB) into GiB.
pub fn parse_nvidia_smi_vram_mib(output: &str) -> Option<u64> {
    let mut total_mib: u64 = 0;
    let mut found = false;
    for line in output.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(mib) = trimmed.parse::<u64>() {
            if mib > 0 {
                total_mib = total_mib.saturating_add(mib);
                found = true;
            }
        }
    }
    if !found || total_mib == 0 {
        return None;
    }
    Some(((total_mib as f64) / 1024.0).round().max(1.0) as u64)
}

fn detect_nvidia_vram_gib() -> Option<u64> {
    let output = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_nvidia_smi_vram_mib(&stdout)
}

fn detect_unified_memory() -> bool {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sysctl")
            .args(["-n", "hw.optional.arm64"])
            .output()
        {
            if out.status.success() && String::from_utf8_lossy(&out.stdout).trim() == "1" {
                return true;
            }
        }
        false
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Detect system RAM, best-effort GPU VRAM (NVIDIA / macOS unified memory), and model budget.
pub fn detect_hardware_profile() -> HardwareProfile {
    use sysinfo::System;

    let mut sys = System::new();
    sys.refresh_memory();
    let total_ram_bytes = sys.total_memory();
    let total_ram_gib = if total_ram_bytes == 0 {
        0
    } else {
        ((total_ram_bytes as f64) / (1024.0 * 1024.0 * 1024.0))
            .round()
            .max(1.0) as u64
    };

    let gpu_vram_gib = detect_nvidia_vram_gib();
    let unified_memory = gpu_vram_gib.is_none() && detect_unified_memory();
    let effective_budget_gib = compute_effective_budget_gib(total_ram_gib, gpu_vram_gib);

    HardwareProfile {
        total_ram_gib,
        gpu_vram_gib,
        unified_memory,
        effective_budget_gib,
    }
}

/// Render a human-readable summary of the detected hardware profile.
pub fn format_hardware_summary(hw: &HardwareProfile) -> String {
    if let Some(vram) = hw.gpu_vram_gib {
        format!(
            "Hardware: {} GiB RAM, {} GiB VRAM (effective budget ~{} GiB)",
            hw.total_ram_gib, vram, hw.effective_budget_gib
        )
    } else if hw.unified_memory {
        format!(
            "Hardware: {} GiB unified memory (effective budget ~{} GiB)",
            hw.total_ram_gib, hw.effective_budget_gib
        )
    } else {
        format!(
            "Hardware: {} GiB RAM (effective budget ~{} GiB)",
            hw.total_ram_gib, hw.effective_budget_gib
        )
    }
}

/// Return 3 well-known local models sized for the detected `effective_budget_gib`.
pub fn recommend_models(hw: &HardwareProfile) -> Vec<ModelRecommendation> {
    match hw.effective_budget_gib {
        0..=6 => vec![
            ModelRecommendation {
                id: "qwen2.5-coder:3b",
                size_label: "~2.0 GB",
                description: "Fast coding & tool-calling for tight memory budgets",
            },
            ModelRecommendation {
                id: "llama3.2:3b",
                size_label: "~2.0 GB",
                description: "Lightweight general-purpose assistant",
            },
            ModelRecommendation {
                id: "gemma3:4b",
                size_label: "~3.3 GB",
                description: "Compact reasoning & everyday tasks",
            },
        ],
        7..=12 => vec![
            ModelRecommendation {
                id: "qwen3:8b",
                size_label: "~5.2 GB",
                description: "Balanced default — strong coding, reasoning & tool-calling",
            },
            ModelRecommendation {
                id: "qwen2.5-coder:7b",
                size_label: "~4.7 GB",
                description: "Dedicated code generation & refactoring",
            },
            ModelRecommendation {
                id: "gemma3:4b",
                size_label: "~3.3 GB",
                description: "Fast, low-memory general assistant",
            },
        ],
        13..=24 => vec![
            ModelRecommendation {
                id: "qwen3:14b",
                size_label: "~9.3 GB",
                description: "High-capability reasoning, coding & tool use",
            },
            ModelRecommendation {
                id: "qwen2.5-coder:14b",
                size_label: "~9.0 GB",
                description: "Strong local coding specialist",
            },
            ModelRecommendation {
                id: "qwen3:8b",
                size_label: "~5.2 GB",
                description: "Faster responses with smaller memory footprint",
            },
        ],
        _ => vec![
            ModelRecommendation {
                id: "qwen3:32b",
                size_label: "~20 GB",
                description: "Frontier-class local reasoning & coding",
            },
            ModelRecommendation {
                id: "qwen2.5-coder:32b",
                size_label: "~20 GB",
                description: "Top-tier local software engineering model",
            },
            ModelRecommendation {
                id: "qwen3:14b",
                size_label: "~9.3 GB",
                description: "Snappy mid-size option with plenty of headroom",
            },
        ],
    }
}

#[derive(Deserialize)]
struct OllamaTagsPayload {
    #[serde(default)]
    models: Vec<OllamaTagModel>,
}

#[derive(Deserialize)]
struct OllamaTagModel {
    #[serde(default)]
    name: String,
}

#[derive(Deserialize)]
struct OpenAiModelsPayload {
    #[serde(default)]
    data: Vec<OpenAiModelEntry>,
}

#[derive(Deserialize)]
struct OpenAiModelEntry {
    #[serde(default)]
    id: String,
}

/// Parse Ollama `/api/tags` JSON (`models[].name`).
pub fn parse_ollama_tags_models(json_str: &str) -> Result<Vec<String>> {
    let payload: OllamaTagsPayload =
        serde_json::from_str(json_str).context("failed to parse Ollama /api/tags JSON")?;
    Ok(payload
        .models
        .into_iter()
        .map(|m| m.name.trim().to_string())
        .filter(|n| !n.is_empty())
        .collect())
}

/// Parse OpenAI-compatible `/v1/models` JSON (`data[].id`).
pub fn parse_openai_models(json_str: &str) -> Result<Vec<String>> {
    let payload: OpenAiModelsPayload =
        serde_json::from_str(json_str).context("failed to parse /v1/models JSON")?;
    Ok(payload
        .data
        .into_iter()
        .map(|m| m.id.trim().to_string())
        .filter(|id| !id.is_empty())
        .collect())
}

fn strip_scheme(addr: &str) -> &str {
    let trimmed = addr.trim().trim_end_matches('/');
    trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .unwrap_or(trimmed)
}

fn decode_chunked_body(raw: &[u8]) -> Option<Vec<u8>> {
    let mut pos = 0;
    let mut out = Vec::new();
    while pos < raw.len() {
        let rel_crlf = raw[pos..].windows(2).position(|w| w == b"\r\n")?;
        let size_line = std::str::from_utf8(&raw[pos..pos + rel_crlf]).ok()?;
        let size_hex = size_line.split(';').next()?.trim();
        let chunk_len = usize::from_str_radix(size_hex, 16).ok()?;
        pos += rel_crlf + 2;
        if chunk_len == 0 {
            return Some(out);
        }
        if pos + chunk_len > raw.len() {
            return None;
        }
        out.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len;
        if raw.get(pos..pos + 2) != Some(b"\r\n") {
            return None;
        }
        pos += 2;
    }
    None
}

async fn http_get_json_body(addr: &str, path: &str, timeout: Duration) -> Option<(u16, String)> {
    let host_port = strip_scheme(addr);
    if host_port.is_empty() {
        return None;
    }

    tokio::time::timeout(timeout, async {
        let mut stream = TcpStream::connect(host_port).await.ok()?;
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {host_port}\r\nAccept: application/json\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(req.as_bytes()).await.ok()?;
        stream.flush().await.ok()?;

        let mut buf = Vec::with_capacity(2048);
        let mut tmp = [0u8; 4096];

        let hdr_end = loop {
            let n = stream.read(&mut tmp).await.ok()?;
            if n == 0 {
                return None;
            }
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos;
            }
            if buf.len() > 64 * 1024 {
                return None;
            }
        };

        let header_str = String::from_utf8_lossy(&buf[..hdr_end]).to_string();
        let status_code = header_str
            .lines()
            .next()?
            .split_whitespace()
            .nth(1)?
            .parse::<u16>()
            .ok()?;

        let body_start = hdr_end + 4;
        let content_length = header_str.lines().find_map(|line| {
            let (k, v) = line.split_once(':')?;
            if k.trim().eq_ignore_ascii_case("content-length") {
                v.trim().parse::<usize>().ok()
            } else {
                None
            }
        });
        let is_chunked = header_str.lines().any(|line| {
            let Some((k, v)) = line.split_once(':') else {
                return false;
            };
            k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
        });

        let body_bytes = if let Some(len) = content_length {
            let capped = len.min(MAX_PROBE_BODY_BYTES);
            while buf.len() < body_start + capped {
                let n = stream.read(&mut tmp).await.ok()?;
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if buf.len() >= body_start + capped {
                    break;
                }
            }
            let available = buf.len().saturating_sub(body_start).min(capped);
            buf[body_start..body_start + available].to_vec()
        } else if is_chunked {
            loop {
                if let Some(decoded) = decode_chunked_body(&buf[body_start..]) {
                    break decoded;
                }
                if buf.len() >= body_start + MAX_PROBE_BODY_BYTES {
                    return None;
                }
                let n = stream.read(&mut tmp).await.ok()?;
                if n == 0 {
                    break decode_chunked_body(&buf[body_start..])?;
                } else {
                    buf.extend_from_slice(&tmp[..n]);
                }
            }
        } else {
            while buf.len() < body_start + MAX_PROBE_BODY_BYTES {
                let n = stream.read(&mut tmp).await.ok()?;
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
            }
            buf[body_start..].to_vec()
        };

        Some((status_code, String::from_utf8_lossy(&body_bytes).to_string()))
    })
    .await
    .ok()
    .flatten()
}

async fn probe_single_server(
    kind: LocalServerKind,
    addr: &str,
    timeout: Duration,
) -> Option<DiscoveredLocalServer> {
    let host_port = strip_scheme(addr);
    if host_port.is_empty() {
        return None;
    }

    let path = match kind {
        LocalServerKind::Ollama => "/api/tags",
        LocalServerKind::LmStudio | LocalServerKind::LlamaCpp | LocalServerKind::Omlx => {
            "/v1/models"
        }
    };

    let (status, body) = http_get_json_body(host_port, path, timeout).await?;
    if !(200..300).contains(&status) {
        return None;
    }

    let models = match kind {
        LocalServerKind::Ollama => parse_ollama_tags_models(&body).unwrap_or_default(),
        LocalServerKind::LmStudio | LocalServerKind::LlamaCpp | LocalServerKind::Omlx => {
            parse_openai_models(&body).unwrap_or_default()
        }
    };

    let base_url = match kind {
        LocalServerKind::Ollama => format!("http://{host_port}"),
        LocalServerKind::LmStudio | LocalServerKind::LlamaCpp | LocalServerKind::Omlx => {
            format!("http://{host_port}/v1")
        }
    };

    Some(DiscoveredLocalServer {
        kind,
        base_url,
        models,
    })
}

/// Concurrently probe Ollama (11434), LM Studio (1234), llama.cpp (8080), and omlx (8000).
pub async fn discover_local_servers(
    endpoints: &LocalServerEndpoints,
    timeout: Duration,
) -> Vec<DiscoveredLocalServer> {
    let (ollama, lm_studio, llama_cpp, omlx) = tokio::join!(
        probe_single_server(LocalServerKind::Ollama, &endpoints.ollama_addr, timeout),
        probe_single_server(
            LocalServerKind::LmStudio,
            &endpoints.lm_studio_addr,
            timeout
        ),
        probe_single_server(
            LocalServerKind::LlamaCpp,
            &endpoints.llama_cpp_addr,
            timeout
        ),
        probe_single_server(LocalServerKind::Omlx, &endpoints.omlx_addr, timeout),
    );

    [ollama, lm_studio, llama_cpp, omlx]
        .into_iter()
        .flatten()
        .collect()
}

/// Execute `ollama pull <model>` interactively in the terminal.
pub fn run_ollama_pull(model: &str) -> Result<()> {
    let status = std::process::Command::new("ollama")
        .args(["pull", model])
        .status()
        .with_context(|| format!("failed to invoke `ollama pull {model}`"))?;
    if !status.success() {
        return Err(anyhow!("`ollama pull {model}` exited with {status}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn test_recommend_models_across_all_4_hardware_tiers() {
        let low = HardwareProfile {
            total_ram_gib: 8,
            gpu_vram_gib: None,
            unified_memory: false,
            effective_budget_gib: compute_effective_budget_gib(8, None),
        };
        assert_eq!(low.effective_budget_gib, 5);
        let low_models: Vec<&str> = recommend_models(&low).into_iter().map(|m| m.id).collect();
        assert_eq!(
            low_models,
            vec!["qwen2.5-coder:3b", "llama3.2:3b", "gemma3:4b"]
        );

        let mid_low = HardwareProfile {
            total_ram_gib: 16,
            gpu_vram_gib: Some(8),
            unified_memory: false,
            effective_budget_gib: compute_effective_budget_gib(16, Some(8)),
        };
        assert_eq!(mid_low.effective_budget_gib, 8);
        let mid_low_models: Vec<&str> = recommend_models(&mid_low)
            .into_iter()
            .map(|m| m.id)
            .collect();
        assert_eq!(
            mid_low_models,
            vec!["qwen3:8b", "qwen2.5-coder:7b", "gemma3:4b"]
        );

        let mid_high = HardwareProfile {
            total_ram_gib: 32,
            gpu_vram_gib: None,
            unified_memory: false,
            effective_budget_gib: compute_effective_budget_gib(32, None),
        };
        assert_eq!(mid_high.effective_budget_gib, 19);
        assert_eq!(
            format_hardware_summary(&mid_high),
            "Hardware: 32 GiB RAM (effective budget ~19 GiB)"
        );
        let mid_high_models: Vec<&str> = recommend_models(&mid_high)
            .into_iter()
            .map(|m| m.id)
            .collect();
        assert_eq!(
            mid_high_models,
            vec!["qwen3:14b", "qwen2.5-coder:14b", "qwen3:8b"]
        );

        let high = HardwareProfile {
            total_ram_gib: 64,
            gpu_vram_gib: Some(48),
            unified_memory: false,
            effective_budget_gib: compute_effective_budget_gib(64, Some(48)),
        };
        assert_eq!(high.effective_budget_gib, 48);
        let high_models: Vec<&str> = recommend_models(&high).into_iter().map(|m| m.id).collect();
        assert_eq!(
            high_models,
            vec!["qwen3:32b", "qwen2.5-coder:32b", "qwen3:14b"]
        );

        // Tier boundary checks: 6, 7, 12, 13, 24, 25
        let at_budget = |b: u64| -> Vec<&'static str> {
            recommend_models(&HardwareProfile {
                total_ram_gib: 64,
                gpu_vram_gib: Some(b),
                unified_memory: false,
                effective_budget_gib: b,
            })
            .into_iter()
            .map(|m| m.id)
            .collect()
        };
        assert_eq!(at_budget(6)[0], "qwen2.5-coder:3b");
        assert_eq!(at_budget(7)[0], "qwen3:8b");
        assert_eq!(at_budget(12)[0], "qwen3:8b");
        assert_eq!(at_budget(13)[0], "qwen3:14b");
        assert_eq!(at_budget(24)[0], "qwen3:14b");
        assert_eq!(at_budget(25)[0], "qwen3:32b");
    }

    #[test]
    fn test_parse_nvidia_smi_vram_mib() {
        assert_eq!(parse_nvidia_smi_vram_mib("24564\n"), Some(24));
        assert_eq!(parse_nvidia_smi_vram_mib("12288\n12288\n"), Some(24));
        assert_eq!(parse_nvidia_smi_vram_mib("[N/A]\n"), None);
        assert_eq!(parse_nvidia_smi_vram_mib(""), None);
    }

    #[test]
    fn test_json_parsing_for_ollama_and_openai_compat_models() {
        let ollama_json = r#"{
            "models": [
                {"name": "qwen3:8b", "size": 5200000000},
                {"name": "llama3.2:3b"},
                {"name": "   "}
            ]
        }"#;
        assert_eq!(
            parse_ollama_tags_models(ollama_json).unwrap(),
            vec!["qwen3:8b", "llama3.2:3b"]
        );
        assert!(parse_ollama_tags_models(r#"{"models":[]}"#)
            .unwrap()
            .is_empty());

        let lms_json = r#"{
            "object": "list",
            "data": [
                {"id": "qwen2.5-coder-7b-instruct", "object": "model"},
                {"id": "gemma-3-4b-it"}
            ]
        }"#;
        assert_eq!(
            parse_openai_models(lms_json).unwrap(),
            vec!["qwen2.5-coder-7b-instruct", "gemma-3-4b-it"]
        );

        let llama_cpp_json = r#"{"data":[{"id":"qwen3-14b-q4_k_m.gguf"}]}"#;
        assert_eq!(
            parse_openai_models(llama_cpp_json).unwrap(),
            vec!["qwen3-14b-q4_k_m.gguf"]
        );

        let omlx_json = r#"{"object":"list","data":[{"id":"mlx-community/Qwen3-32B-4bit"}]}"#;
        assert_eq!(
            parse_openai_models(omlx_json).unwrap(),
            vec!["mlx-community/Qwen3-32B-4bit"]
        );
    }

    async fn spawn_mock_json_server(
        expected_path: &'static str,
        body: &'static str,
    ) -> (String, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let n = stream.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            let first_line = req.lines().next().unwrap_or("");
            if first_line.starts_with(&format!("GET {expected_path} ")) {
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                stream.write_all(resp.as_bytes()).await.unwrap();
            } else {
                stream
                    .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n")
                    .await
                    .unwrap();
            }
            stream.flush().await.unwrap();
        });
        (addr.to_string(), handle)
    }

    #[tokio::test]
    async fn test_discover_all_4_local_server_types_via_mock_tcp() {
        let (ollama_addr, h1) = spawn_mock_json_server(
            "/api/tags",
            r#"{"models":[{"name":"qwen3:8b"},{"name":"nomic-embed-text:latest"}]}"#,
        )
        .await;
        let (lms_addr, h2) = spawn_mock_json_server(
            "/v1/models",
            r#"{"object":"list","data":[{"id":"lmstudio-community/Qwen2.5-Coder-7B"}]}"#,
        )
        .await;
        let (llama_addr, h3) =
            spawn_mock_json_server("/v1/models", r#"{"data":[{"id":"qwen3-14b.gguf"}]}"#).await;
        let (omlx_addr, h4) = spawn_mock_json_server(
            "/v1/models",
            r#"{"data":[{"id":"mlx-community/Qwen3-32B-4bit"}]}"#,
        )
        .await;

        let endpoints = LocalServerEndpoints {
            ollama_addr: ollama_addr.clone(),
            lm_studio_addr: lms_addr.clone(),
            llama_cpp_addr: llama_addr.clone(),
            omlx_addr: omlx_addr.clone(),
        };

        let found = discover_local_servers(&endpoints, Duration::from_millis(300)).await;
        assert_eq!(found.len(), 4);

        assert_eq!(found[0].kind, LocalServerKind::Ollama);
        assert_eq!(found[0].base_url, format!("http://{ollama_addr}"));
        assert_eq!(found[0].models, vec!["qwen3:8b", "nomic-embed-text:latest"]);

        assert_eq!(found[1].kind, LocalServerKind::LmStudio);
        assert_eq!(found[1].base_url, format!("http://{lms_addr}/v1"));
        assert_eq!(found[1].models, vec!["lmstudio-community/Qwen2.5-Coder-7B"]);

        assert_eq!(found[2].kind, LocalServerKind::LlamaCpp);
        assert_eq!(found[2].base_url, format!("http://{llama_addr}/v1"));
        assert_eq!(found[2].models, vec!["qwen3-14b.gguf"]);

        assert_eq!(found[3].kind, LocalServerKind::Omlx);
        assert_eq!(found[3].base_url, format!("http://{omlx_addr}/v1"));
        assert_eq!(found[3].models, vec!["mlx-community/Qwen3-32B-4bit"]);

        h1.await.unwrap();
        h2.await.unwrap();
        h3.await.unwrap();
        h4.await.unwrap();
    }
}
