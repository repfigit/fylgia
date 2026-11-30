//! `fylgia wire` — Auto-survey installed AI coding harnesses and wire them to Fylgia's loopback proxy.

use std::collections::HashSet;
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use clap::Args;
use serde_json::{json, Map, Value};

use super::{prompt_yes_no, write_secret_file_0600, Harness};

/// Harnesses automatically surveyed when `--only` is not specified.
const SURVEY_HARNESSES: [Harness; 9] = [
    Harness::Pi,
    Harness::ClaudeCode,
    Harness::Opencode,
    Harness::Codex,
    Harness::Hermes,
    Harness::Goose,
    Harness::Agy,
    Harness::Grok,
    Harness::CursorAgent,
];

#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct WireArgs {
    /// Preview detected harnesses and config changes without writing files
    #[arg(long)]
    pub dry_run: bool,

    /// Wire all detected harnesses without prompting
    #[arg(short = 'y', long)]
    pub yes: bool,

    /// Loopback proxy listen port [default: 11435]
    #[arg(long, default_value_t = 11435)]
    pub port: u16,

    /// Limit wiring to specific harness(es) (comma-separated or repeated)
    #[arg(long, value_enum, value_delimiter = ',', num_args = 1..)]
    pub only: Vec<Harness>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectedHarness {
    pub harness: Harness,
    pub binary_found: bool,
    pub config_dir_exists: bool,
    pub target_path: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProxyTokenSource {
    Env,
    File(PathBuf),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireOutcome {
    Created,
    Updated { backup_path: PathBuf },
    AlreadyWired,
    DryRunCreate,
    DryRunUpdate { backup_path: PathBuf },
    ManualSnippet { snippet: String },
    Failed { error: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireEntry {
    pub harness: Harness,
    pub target_path: PathBuf,
    pub outcome: WireOutcome,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireReport {
    pub port: u16,
    pub dry_run: bool,
    pub aborted: bool,
    pub entries: Vec<WireEntry>,
    pub mcp_entries: Vec<WireEntry>,
}

struct HarnessSpec {
    binary_name: Option<&'static str>,
    config_dirs: Vec<PathBuf>,
    target_path: PathBuf,
}

fn is_mcp_only_harness(harness: Harness) -> bool {
    matches!(harness, Harness::Agy | Harness::Grok | Harness::CursorAgent)
}

fn agy_mcp_target_path(home_dir: &Path) -> PathBuf {
    let dot_agy_mcp = home_dir.join(".agy/mcp.json");
    let cfg_agy_mcp = home_dir.join(".config/agy/mcp.json");
    if dot_agy_mcp.exists() {
        dot_agy_mcp
    } else if cfg_agy_mcp.exists() {
        cfg_agy_mcp
    } else if home_dir.join(".agy").is_dir() {
        dot_agy_mcp
    } else if home_dir.join(".config/agy").is_dir() {
        cfg_agy_mcp
    } else {
        dot_agy_mcp
    }
}

fn harness_spec(harness: Harness, home_dir: &Path) -> HarnessSpec {
    match harness {
        Harness::Pi => HarnessSpec {
            binary_name: Some("pi"),
            config_dirs: vec![home_dir.join(".pi/agent")],
            target_path: home_dir.join(".pi/agent/models.json"),
        },
        Harness::ClaudeCode => HarnessSpec {
            binary_name: Some("claude"),
            config_dirs: vec![home_dir.join(".claude")],
            target_path: home_dir.join(".claude/settings.json"),
        },
        Harness::Opencode => HarnessSpec {
            binary_name: Some("opencode"),
            config_dirs: vec![home_dir.join(".config/opencode")],
            target_path: home_dir.join(".config/opencode/opencode.json"),
        },
        Harness::Codex => HarnessSpec {
            binary_name: Some("codex"),
            config_dirs: vec![home_dir.join(".codex")],
            target_path: home_dir.join(".codex/config.toml"),
        },
        Harness::Hermes => HarnessSpec {
            binary_name: Some("hermes"),
            config_dirs: vec![home_dir.join(".hermes")],
            target_path: home_dir.join(".hermes/config.yaml"),
        },
        Harness::Goose => HarnessSpec {
            binary_name: Some("goose"),
            config_dirs: vec![home_dir.join(".config/goose")],
            target_path: home_dir.join(".config/goose/config.yaml"),
        },
        Harness::Openclaw => HarnessSpec {
            binary_name: Some("openclaw"),
            config_dirs: vec![home_dir.join(".openclaw")],
            target_path: home_dir.join(".openclaw/openclaw.json"),
        },
        Harness::Cline => HarnessSpec {
            binary_name: None,
            config_dirs: Vec::new(),
            target_path: PathBuf::from("VS Code Cline Provider Settings"),
        },
        Harness::Agy => HarnessSpec {
            binary_name: Some("agy"),
            config_dirs: vec![home_dir.join(".agy"), home_dir.join(".config/agy")],
            target_path: agy_mcp_target_path(home_dir),
        },
        Harness::Grok => HarnessSpec {
            binary_name: Some("grok"),
            config_dirs: vec![home_dir.join(".grok")],
            target_path: home_dir.join(".grok/config.toml"),
        },
        Harness::CursorAgent => HarnessSpec {
            binary_name: Some("cursor-agent"),
            config_dirs: vec![home_dir.join(".cursor")],
            target_path: home_dir.join(".cursor/mcp.json"),
        },
    }
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        (meta.permissions().mode() & 0o111) != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn find_binary_in_path(bin: &str, path_env: Option<&str>) -> bool {
    let Some(raw_path) = path_env else {
        return false;
    };
    for dir in std::env::split_paths(raw_path) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let candidate = dir.join(bin);
        if is_executable_file(&candidate) {
            return true;
        }
        #[cfg(windows)]
        {
            for ext in ["exe", "cmd", "bat"] {
                let with_ext = dir.join(format!("{bin}.{ext}"));
                if is_executable_file(&with_ext) {
                    return true;
                }
            }
        }
    }
    false
}

/// Survey `home_dir` and `path_env` for installed AI coding harnesses.
pub fn detect_installed_harnesses(home_dir: &Path, path_env: Option<&str>) -> Vec<DetectedHarness> {
    SURVEY_HARNESSES
        .iter()
        .filter_map(|&harness| {
            let spec = harness_spec(harness, home_dir);
            let binary_found = spec
                .binary_name
                .is_some_and(|bin| find_binary_in_path(bin, path_env));
            let config_dir_exists = spec.config_dirs.iter().any(|dir| dir.is_dir());
            if binary_found || config_dir_exists {
                Some(DetectedHarness {
                    harness,
                    binary_found,
                    config_dir_exists,
                    target_path: spec.target_path,
                })
            } else {
                None
            }
        })
        .collect()
}

/// Resolve proxy token from `FYLGIA_PROXY_API_KEY` (or legacy `MYCEL_PROXY_API_KEY`),
/// `<home>/.config/fylgia/proxy.token`, or legacy `<home>/.config/mycel/proxy.token`.
pub fn resolve_proxy_token_for_wire<F>(
    home_dir: &Path,
    env: &F,
) -> Result<(String, ProxyTokenSource)>
where
    F: Fn(&str) -> Option<String>,
{
    for env_var in ["FYLGIA_PROXY_API_KEY", "MYCEL_PROXY_API_KEY"] {
        if let Some(tok) = env(env_var)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
        {
            return Ok((tok, ProxyTokenSource::Env));
        }
    }

    let fylgia_dir = home_dir.join(".config/fylgia");
    let primary_path = fylgia_dir.join("proxy.token");
    let legacy_path = home_dir.join(".config/mycel/proxy.token");
    for token_path in [
        Some(primary_path.clone()),
        (!fylgia_dir.exists()).then_some(legacy_path),
    ]
    .into_iter()
    .flatten()
    {
        if token_path.exists() {
            let raw = std::fs::read_to_string(&token_path)
                .with_context(|| format!("failed to read '{}'", token_path.display()))?;
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return Ok((trimmed.to_string(), ProxyTokenSource::File(token_path)));
            }
        }
    }

    bail!(
        "No Fylgia proxy token found (checked FYLGIA_PROXY_API_KEY, MYCEL_PROXY_API_KEY, and {}). Run `fylgia up` first to initialize Fylgia and generate a proxy token.",
        primary_path.display()
    );
}

fn backup_path_for(target: &Path) -> PathBuf {
    let mut os = target.as_os_str().to_os_string();
    os.push(".fylgia.bak");
    PathBuf::from(os)
}

fn write_config_file(path: &Path, content: &str, contains_secret: bool) -> Result<()> {
    if contains_secret {
        return write_secret_file_0600(path, content);
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory '{}'", parent.display()))?;
    }
    std::fs::write(path, content).with_context(|| format!("failed to write '{}'", path.display()))
}

enum PlannedWrite {
    Unchanged,
    Write {
        content: String,
        contains_secret: bool,
    },
    ManualSnippet(String),
}

fn parse_existing_json_object(existing: Option<&str>, path: &Path) -> Result<Map<String, Value>> {
    match existing.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(Map::new()),
        Some(raw) => {
            let val: Value = serde_json::from_str(raw)
                .with_context(|| format!("invalid JSON in '{}'", path.display()))?;
            match val {
                Value::Object(map) => Ok(map),
                _ => bail!("expected top-level JSON object in '{}'", path.display()),
            }
        }
    }
}

fn ensure_nested_object<'a>(
    parent: &'a mut Map<String, Value>,
    key: &str,
    path: &Path,
) -> Result<&'a mut Map<String, Value>> {
    if !parent.contains_key(key) || parent.get(key).is_some_and(Value::is_null) {
        parent.insert(key.to_string(), Value::Object(Map::new()));
    }
    match parent.get_mut(key) {
        Some(Value::Object(map)) => Ok(map),
        _ => bail!(
            "expected '{}' in '{}' to be a JSON object",
            key,
            path.display()
        ),
    }
}

fn plan_pi_json(
    existing: Option<&str>,
    path: &Path,
    port: u16,
    proxy_token: &str,
) -> Result<PlannedWrite> {
    let mut root = parse_existing_json_object(existing, path)?;
    let providers = ensure_nested_object(&mut root, "providers", path)?;

    let desired_fylgia = json!({
        "name": "Fylgia Sidecar",
        "baseUrl": format!("http://127.0.0.1:{port}/v1"),
        "api": "openai-completions",
        "apiKey": proxy_token,
        "models": [
            {
                "id": "auto",
                "name": "Fylgia Auto Router",
                "reasoning": false,
                "input": ["text"],
                "contextWindow": 200000,
                "maxTokens": 8192
            }
        ]
    });

    if providers.get("fylgia") == Some(&desired_fylgia) {
        return Ok(PlannedWrite::Unchanged);
    }

    providers.insert("fylgia".to_string(), desired_fylgia);
    let mut rendered = serde_json::to_string_pretty(&Value::Object(root))?;
    rendered.push('\n');
    Ok(PlannedWrite::Write {
        content: rendered,
        contains_secret: true,
    })
}

fn plan_claude_code_json(
    existing: Option<&str>,
    path: &Path,
    port: u16,
    proxy_token: &str,
) -> Result<PlannedWrite> {
    let mut root = parse_existing_json_object(existing, path)?;
    let env_obj = ensure_nested_object(&mut root, "env", path)?;

    let desired_url = format!("http://127.0.0.1:{port}");
    let url_matches =
        env_obj.get("ANTHROPIC_BASE_URL").and_then(Value::as_str) == Some(&desired_url);
    let key_matches = env_obj.get("ANTHROPIC_API_KEY").and_then(Value::as_str) == Some(proxy_token);

    if url_matches && key_matches {
        return Ok(PlannedWrite::Unchanged);
    }

    env_obj.insert("ANTHROPIC_BASE_URL".to_string(), Value::String(desired_url));
    env_obj.insert(
        "ANTHROPIC_API_KEY".to_string(),
        Value::String(proxy_token.to_string()),
    );

    let mut rendered = serde_json::to_string_pretty(&Value::Object(root))?;
    rendered.push('\n');
    Ok(PlannedWrite::Write {
        content: rendered,
        contains_secret: true,
    })
}

fn mcp_target_path(harness: Harness, home_dir: &Path) -> Option<PathBuf> {
    match harness {
        Harness::Pi => Some(home_dir.join(".pi/agent/mcp.json")),
        Harness::ClaudeCode => Some(home_dir.join(".claude.json")),
        Harness::Opencode => Some(home_dir.join(".config/opencode/opencode.json")),
        Harness::Agy => Some(agy_mcp_target_path(home_dir)),
        Harness::Grok => Some(home_dir.join(".grok/config.toml")),
        Harness::CursorAgent => Some(home_dir.join(".cursor/mcp.json")),
        _ => None,
    }
}

fn mcp_fylgia_toml_block() -> &'static str {
    "[mcp_servers.fylgia]\n\
     command = \"fylgia\"\n\
     args = [\"mcp-server\"]\n"
}

fn plan_mcp_servers_toml(existing: Option<&str>, path: &Path) -> Result<PlannedWrite> {
    let raw = existing.unwrap_or("");
    let mut table: toml::Table = if raw.trim().is_empty() {
        toml::Table::new()
    } else {
        toml::from_str(raw).with_context(|| format!("invalid TOML in '{}'", path.display()))?
    };

    let already_wired = table
        .get("mcp_servers")
        .and_then(|v| v.as_table())
        .and_then(|ms| ms.get("fylgia"))
        .and_then(|v| v.as_table())
        .is_some_and(|fylgia| {
            fylgia.get("command").and_then(|v| v.as_str()) == Some("fylgia")
                && fylgia
                    .get("args")
                    .and_then(|v| v.as_array())
                    .is_some_and(|arr| arr.len() == 1 && arr[0].as_str() == Some("mcp-server"))
        });

    if already_wired {
        return Ok(PlannedWrite::Unchanged);
    }

    let block = mcp_fylgia_toml_block();
    let lines: Vec<&str> = raw.lines().collect();
    let header_idx = lines
        .iter()
        .position(|line| line.trim() == "[mcp_servers.fylgia]");

    let rendered = if let Some(start) = header_idx {
        let mut end = lines.len();
        for (idx, line) in lines.iter().enumerate().skip(start + 1) {
            let trimmed = line.trim();
            if trimmed.starts_with('[') && !trimmed.starts_with("[[") && trimmed.ends_with(']')
                || (trimmed.starts_with("[[") && trimmed.ends_with("]]"))
            {
                end = idx;
                break;
            }
        }
        let mut out = String::new();
        for line in &lines[..start] {
            out.push_str(line);
            out.push('\n');
        }
        out.push_str(block);
        if end < lines.len() {
            out.push('\n');
            for line in &lines[end..] {
                out.push_str(line);
                out.push('\n');
            }
        }
        out
    } else if table
        .get("mcp_servers")
        .and_then(|v| v.as_table())
        .and_then(|ms| ms.get("fylgia"))
        .is_some()
    {
        let ms = table
            .entry("mcp_servers")
            .or_insert_with(|| toml::Value::Table(toml::Table::new()));
        let ms_table = ms.as_table_mut().ok_or_else(|| {
            anyhow!(
                "expected 'mcp_servers' in '{}' to be a table",
                path.display()
            )
        })?;
        let mut fylgia = toml::Table::new();
        fylgia.insert(
            "command".to_string(),
            toml::Value::String("fylgia".to_string()),
        );
        fylgia.insert(
            "args".to_string(),
            toml::Value::Array(vec![toml::Value::String("mcp-server".to_string())]),
        );
        ms_table.insert("fylgia".to_string(), toml::Value::Table(fylgia));
        toml::to_string_pretty(&table)?
    } else if raw.trim().is_empty() {
        block.to_string()
    } else {
        let mut out = raw.trim_end().to_string();
        out.push_str("\n\n");
        out.push_str(block);
        out
    };

    let _: toml::Table = toml::from_str(&rendered).with_context(|| {
        format!(
            "internal error: generated invalid TOML for '{}'",
            path.display()
        )
    })?;

    Ok(PlannedWrite::Write {
        content: rendered,
        contains_secret: false,
    })
}

fn plan_mcp_servers_json(existing: Option<&str>, path: &Path) -> Result<PlannedWrite> {
    let mut root = parse_existing_json_object(existing, path)?;
    let mcp_servers = ensure_nested_object(&mut root, "mcpServers", path)?;

    let desired_fylgia = json!({
        "command": "fylgia",
        "args": ["mcp-server"]
    });

    if mcp_servers.get("fylgia") == Some(&desired_fylgia) {
        return Ok(PlannedWrite::Unchanged);
    }

    mcp_servers.insert("fylgia".to_string(), desired_fylgia);
    let mut rendered = serde_json::to_string_pretty(&Value::Object(root))?;
    rendered.push('\n');
    Ok(PlannedWrite::Write {
        content: rendered,
        contains_secret: false,
    })
}

fn plan_opencode_json(
    existing: Option<&str>,
    path: &Path,
    port: u16,
    proxy_token: &str,
) -> Result<PlannedWrite> {
    let mut root = parse_existing_json_object(existing, path)?;

    let desired_url = format!("http://127.0.0.1:{port}/v1");
    let desired_npm = "@ai-sdk/openai-compatible";
    let desired_auto_model = json!({ "name": "Fylgia Auto Router" });
    let desired_mcp_fylgia = json!({
        "type": "local",
        "command": ["fylgia", "mcp-server"]
    });

    let mcp_matches = root
        .get("mcp")
        .and_then(Value::as_object)
        .is_some_and(|mcp| mcp.get("fylgia") == Some(&desired_mcp_fylgia));

    let provider = ensure_nested_object(&mut root, "provider", path)?;
    let fylgia = ensure_nested_object(provider, "fylgia", path)?;

    let npm_matches = fylgia.get("npm").and_then(Value::as_str) == Some(desired_npm);
    let options_matches = fylgia
        .get("options")
        .and_then(Value::as_object)
        .is_some_and(|opts| {
            opts.get("baseURL").and_then(Value::as_str) == Some(&desired_url)
                && opts.get("apiKey").and_then(Value::as_str) == Some(proxy_token)
        });
    let models_matches = fylgia
        .get("models")
        .and_then(Value::as_object)
        .is_some_and(|models| models.get("auto") == Some(&desired_auto_model));

    if npm_matches && options_matches && models_matches && mcp_matches {
        return Ok(PlannedWrite::Unchanged);
    }

    fylgia.insert("npm".to_string(), Value::String(desired_npm.to_string()));
    fylgia
        .entry("name".to_string())
        .or_insert_with(|| Value::String("Fylgia Sidecar".to_string()));

    let options = ensure_nested_object(fylgia, "options", path)?;
    options.insert("baseURL".to_string(), Value::String(desired_url));
    options.insert("apiKey".to_string(), Value::String(proxy_token.to_string()));

    let models = ensure_nested_object(fylgia, "models", path)?;
    models.insert("auto".to_string(), desired_auto_model);

    let mcp = ensure_nested_object(&mut root, "mcp", path)?;
    mcp.insert("fylgia".to_string(), desired_mcp_fylgia);

    let mut rendered = serde_json::to_string_pretty(&Value::Object(root))?;
    rendered.push('\n');
    Ok(PlannedWrite::Write {
        content: rendered,
        contains_secret: true,
    })
}

fn plan_openclaw_json(
    existing: Option<&str>,
    path: &Path,
    port: u16,
    proxy_token: &str,
) -> Result<PlannedWrite> {
    let mut root = parse_existing_json_object(existing, path)?;
    let models = ensure_nested_object(&mut root, "models", path)?;
    let providers = ensure_nested_object(models, "providers", path)?;

    let desired_fylgia = json!({
        "baseUrl": format!("http://127.0.0.1:{port}/v1"),
        "apiKey": proxy_token,
        "api": "openai-completions"
    });

    if providers.get("fylgia") == Some(&desired_fylgia) {
        return Ok(PlannedWrite::Unchanged);
    }

    providers.insert("fylgia".to_string(), desired_fylgia);
    let mut rendered = serde_json::to_string_pretty(&Value::Object(root))?;
    rendered.push('\n');
    Ok(PlannedWrite::Write {
        content: rendered,
        contains_secret: true,
    })
}

fn codex_fylgia_block(port: u16) -> String {
    format!(
        "[model_providers.fylgia]\n\
         name = \"Fylgia Sidecar\"\n\
         base_url = \"http://127.0.0.1:{port}/v1\"\n\
         env_key = \"FYLGIA_PROXY_API_KEY\"\n\
         wire_api = \"responses\"\n"
    )
}

fn plan_codex_toml(existing: Option<&str>, path: &Path, port: u16) -> Result<PlannedWrite> {
    let raw = existing.unwrap_or("");
    let mut table: toml::Table = if raw.trim().is_empty() {
        toml::Table::new()
    } else {
        toml::from_str(raw).with_context(|| format!("invalid TOML in '{}'", path.display()))?
    };

    let desired_base_url = format!("http://127.0.0.1:{port}/v1");
    let already_wired = table
        .get("model_providers")
        .and_then(|v| v.as_table())
        .and_then(|mp| mp.get("fylgia"))
        .and_then(|v| v.as_table())
        .is_some_and(|fylgia| {
            fylgia.get("base_url").and_then(|v| v.as_str()) == Some(&desired_base_url)
                && fylgia.get("env_key").and_then(|v| v.as_str()) == Some("FYLGIA_PROXY_API_KEY")
        });

    if already_wired {
        return Ok(PlannedWrite::Unchanged);
    }

    let block = codex_fylgia_block(port);
    let lines: Vec<&str> = raw.lines().collect();
    let header_idx = lines
        .iter()
        .position(|line| line.trim() == "[model_providers.fylgia]");

    let rendered = if let Some(start) = header_idx {
        let mut end = lines.len();
        for (idx, line) in lines.iter().enumerate().skip(start + 1) {
            let trimmed = line.trim();
            if trimmed.starts_with('[') && !trimmed.starts_with("[[") && trimmed.ends_with(']')
                || (trimmed.starts_with("[[") && trimmed.ends_with("]]"))
            {
                end = idx;
                break;
            }
        }
        let mut out = String::new();
        for line in &lines[..start] {
            out.push_str(line);
            out.push('\n');
        }
        out.push_str(&block);
        if end < lines.len() {
            out.push('\n');
            for line in &lines[end..] {
                out.push_str(line);
                out.push('\n');
            }
        }
        out
    } else if table
        .get("model_providers")
        .and_then(|v| v.as_table())
        .and_then(|mp| mp.get("fylgia"))
        .is_some()
    {
        // Existing inline/dotted definition without a `[model_providers.fylgia]` header:
        // merge via TOML table.
        let mp = table
            .entry("model_providers")
            .or_insert_with(|| toml::Value::Table(toml::Table::new()));
        let mp_table = mp.as_table_mut().ok_or_else(|| {
            anyhow!(
                "expected 'model_providers' in '{}' to be a table",
                path.display()
            )
        })?;
        let mut fylgia = toml::Table::new();
        fylgia.insert(
            "name".to_string(),
            toml::Value::String("Fylgia Sidecar".to_string()),
        );
        fylgia.insert(
            "base_url".to_string(),
            toml::Value::String(desired_base_url),
        );
        fylgia.insert(
            "env_key".to_string(),
            toml::Value::String("FYLGIA_PROXY_API_KEY".to_string()),
        );
        fylgia.insert(
            "wire_api".to_string(),
            toml::Value::String("responses".to_string()),
        );
        mp_table.insert("fylgia".to_string(), toml::Value::Table(fylgia));
        toml::to_string_pretty(&table)?
    } else if raw.trim().is_empty() {
        block
    } else {
        let mut out = raw.trim_end().to_string();
        out.push_str("\n\n");
        out.push_str(&block);
        out
    };

    // Sanity check that the resulting TOML is strictly valid.
    let _: toml::Table = toml::from_str(&rendered).with_context(|| {
        format!(
            "internal error: generated invalid TOML for '{}'",
            path.display()
        )
    })?;

    Ok(PlannedWrite::Write {
        content: rendered,
        contains_secret: false,
    })
}

fn hermes_yaml_snippet(port: u16) -> String {
    format!(
        "model:\n\
         \x20 provider: custom\n\
         \x20 base_url: \"http://127.0.0.1:{port}/v1\"\n\
         \x20 api_key_env: FYLGIA_PROXY_API_KEY\n\
         \x20 default: auto\n"
    )
}

fn plan_hermes_yaml(existing: Option<&str>, path: &Path, port: u16) -> PlannedWrite {
    let snippet = hermes_yaml_snippet(port);
    let raw = existing.unwrap_or("");
    if raw.trim().is_empty() {
        return PlannedWrite::Write {
            content: snippet,
            contains_secret: false,
        };
    }

    let expected_url = format!("http://127.0.0.1:{port}/v1");
    if raw.contains(&expected_url) && raw.contains("FYLGIA_PROXY_API_KEY") {
        return PlannedWrite::Unchanged;
    }

    let has_top_level_model = raw.lines().any(|line| {
        !line.starts_with(' ')
            && !line.starts_with('\t')
            && !line.trim_start().starts_with('#')
            && (line.trim() == "model:" || line.starts_with("model:"))
    });
    let has_yaml_doc_end = raw.lines().any(|line| line.trim() == "...");

    if has_top_level_model || has_yaml_doc_end {
        return PlannedWrite::ManualSnippet(format!(
            "# Add or update in {}:\n{}",
            path.display(),
            snippet.trim_end()
        ));
    }

    let mut out = raw.trim_end().to_string();
    out.push_str("\n\n");
    out.push_str(&snippet);
    PlannedWrite::Write {
        content: out,
        contains_secret: false,
    }
}

fn escape_yaml_double_quoted(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn goose_yaml_snippet(port: u16, proxy_token: &str) -> String {
    let escaped_tok = escape_yaml_double_quoted(proxy_token);
    format!(
        "GOOSE_PROVIDER: openai\n\
         OPENAI_HOST: \"http://127.0.0.1:{port}/v1\"\n\
         OPENAI_API_KEY: \"{escaped_tok}\"\n\
         GOOSE_MODEL: auto\n"
    )
}

fn strip_yaml_quotes(val: &str) -> &str {
    let trimmed = val.trim();
    if (trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2)
        || (trimmed.starts_with('\'') && trimmed.ends_with('\'') && trimmed.len() >= 2)
    {
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    }
}

fn plan_goose_yaml(
    existing: Option<&str>,
    path: &Path,
    port: u16,
    proxy_token: &str,
) -> PlannedWrite {
    let desired = [
        ("GOOSE_PROVIDER", "openai".to_string()),
        ("OPENAI_HOST", format!("http://127.0.0.1:{port}/v1")),
        ("OPENAI_API_KEY", proxy_token.to_string()),
        ("GOOSE_MODEL", "auto".to_string()),
    ];

    let raw = existing.unwrap_or("");
    if raw.trim().is_empty() {
        return PlannedWrite::Write {
            content: goose_yaml_snippet(port, proxy_token),
            contains_secret: true,
        };
    }

    let manual = || {
        PlannedWrite::ManualSnippet(format!(
            "# Add or update in {} (chmod 0600):\n{}",
            path.display(),
            goose_yaml_snippet(port, proxy_token).trim_end()
        ))
    };

    // Refuse unsafe merge if document looks like a YAML list or multi-document file.
    let first_meaningful = raw
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#'));
    if first_meaningful.is_some_and(|l| l.starts_with("- ") || l == "---")
        || raw.lines().any(|l| l.trim() == "...")
    {
        return manual();
    }

    let lines: Vec<&str> = raw.lines().collect();
    let mut seen_counts: [usize; 4] = [0; 4];
    let mut matched: [bool; 4] = [false; 4];
    let mut new_lines: Vec<String> = Vec::with_capacity(lines.len() + 4);

    for (idx, line) in lines.iter().enumerate() {
        let is_top_level = !line.starts_with(' ')
            && !line.starts_with('\t')
            && !line.trim_start().starts_with('#')
            && !line.trim().is_empty();

        if is_top_level {
            if let Some((key, rest)) = line.split_once(':') {
                let key_trimmed = key.trim();
                if let Some(pos) = desired.iter().position(|(k, _)| *k == key_trimmed) {
                    seen_counts[pos] += 1;
                    if seen_counts[pos] > 1 {
                        return manual();
                    }
                    let rest_no_comment = rest.split('#').next().unwrap_or("").trim();
                    if rest_no_comment.is_empty() {
                        // Block scalar or nested mapping under this key — don't clobber.
                        let next_indented = lines
                            .iter()
                            .skip(idx + 1)
                            .find(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
                            .is_some_and(|l| l.starts_with(' ') || l.starts_with('\t'));
                        if next_indented {
                            return manual();
                        }
                    }
                    let existing_val = strip_yaml_quotes(rest_no_comment);
                    let target_val = &desired[pos].1;
                    if existing_val == target_val {
                        matched[pos] = true;
                        new_lines.push((*line).to_string());
                    } else {
                        let rendered_val = if *key_trimmed == *"GOOSE_PROVIDER"
                            || *key_trimmed == *"GOOSE_MODEL"
                        {
                            target_val.clone()
                        } else {
                            format!("\"{}\"", escape_yaml_double_quoted(target_val))
                        };
                        new_lines.push(format!("{key_trimmed}: {rendered_val}"));
                    }
                    continue;
                }
            }
        }
        new_lines.push((*line).to_string());
    }

    if matched.iter().all(|&m| m) && seen_counts.iter().all(|&c| c == 1) {
        return PlannedWrite::Unchanged;
    }

    for (idx, (key, val)) in desired.iter().enumerate() {
        if seen_counts[idx] == 0 {
            let rendered_val = if *key == "GOOSE_PROVIDER" || *key == "GOOSE_MODEL" {
                val.clone()
            } else {
                format!("\"{}\"", escape_yaml_double_quoted(val))
            };
            new_lines.push(format!("{key}: {rendered_val}"));
        }
    }

    let mut rendered = new_lines.join("\n");
    rendered.push('\n');
    PlannedWrite::Write {
        content: rendered,
        contains_secret: true,
    }
}

fn plan_harness(
    harness: Harness,
    existing: Option<&str>,
    target_path: &Path,
    port: u16,
    proxy_token: &str,
) -> Result<PlannedWrite> {
    match harness {
        Harness::Pi => plan_pi_json(existing, target_path, port, proxy_token),
        Harness::ClaudeCode => plan_claude_code_json(existing, target_path, port, proxy_token),
        Harness::Opencode => plan_opencode_json(existing, target_path, port, proxy_token),
        Harness::Openclaw => plan_openclaw_json(existing, target_path, port, proxy_token),
        Harness::Codex => plan_codex_toml(existing, target_path, port),
        Harness::Hermes => Ok(plan_hermes_yaml(existing, target_path, port)),
        Harness::Goose => Ok(plan_goose_yaml(existing, target_path, port, proxy_token)),
        Harness::Cline => Ok(PlannedWrite::ManualSnippet(format!(
            "# Cline (VS Code Provider Settings):\n\
             API Provider: OpenAI Compatible\n\
             Base URL:     http://127.0.0.1:{port}/v1\n\
             API Key:      {proxy_token}\n\
             Model ID:     auto"
        ))),
        Harness::Agy | Harness::Grok | Harness::CursorAgent => {
            bail!("{} is an MCP-only harness", harness.as_str())
        }
    }
}

fn apply_planned_write(
    target_path: &Path,
    existing_content: Option<&str>,
    exists: bool,
    planned: PlannedWrite,
    dry_run: bool,
) -> WireOutcome {
    match planned {
        PlannedWrite::Unchanged => WireOutcome::AlreadyWired,
        PlannedWrite::ManualSnippet(snippet) => WireOutcome::ManualSnippet { snippet },
        PlannedWrite::Write {
            content,
            contains_secret,
        } => {
            if dry_run {
                if exists {
                    WireOutcome::DryRunUpdate {
                        backup_path: backup_path_for(target_path),
                    }
                } else {
                    WireOutcome::DryRunCreate
                }
            } else if exists {
                let backup_path = backup_path_for(target_path);
                let prev = existing_content.unwrap_or("");
                if let Err(e) = write_secret_file_0600(&backup_path, prev) {
                    WireOutcome::Failed {
                        error: format!("failed to write backup: {e}"),
                    }
                } else if let Err(e) = write_config_file(target_path, &content, contains_secret) {
                    WireOutcome::Failed {
                        error: format!("failed to write config: {e}"),
                    }
                } else {
                    WireOutcome::Updated { backup_path }
                }
            } else if let Err(e) = write_config_file(target_path, &content, contains_secret) {
                WireOutcome::Failed {
                    error: format!("failed to write config: {e}"),
                }
            } else {
                WireOutcome::Created
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn execute_wire_with<F, R, W>(
    args: &WireArgs,
    home_dir: &Path,
    path_env: Option<&str>,
    is_tty: bool,
    env: F,
    reader: &mut R,
    prompt_out: &mut W,
) -> Result<WireReport>
where
    F: Fn(&str) -> Option<String>,
    R: BufRead,
    W: Write,
{
    if args.port == 0 {
        bail!("--port must be between 1 and 65535");
    }

    let targets: Vec<DetectedHarness> = if args.only.is_empty() {
        detect_installed_harnesses(home_dir, path_env)
    } else {
        let mut seen = HashSet::new();
        let mut selected = Vec::new();
        for &h in &args.only {
            if !seen.insert(h) {
                continue;
            }
            let spec = harness_spec(h, home_dir);
            let binary_found = spec
                .binary_name
                .is_some_and(|bin| find_binary_in_path(bin, path_env));
            let config_dir_exists = spec.config_dirs.iter().any(|dir| dir.is_dir());
            selected.push(DetectedHarness {
                harness: h,
                binary_found,
                config_dir_exists,
                target_path: spec.target_path,
            });
        }
        selected
    };

    if targets.is_empty() {
        return Ok(WireReport {
            port: args.port,
            dry_run: args.dry_run,
            aborted: false,
            entries: Vec::new(),
            mcp_entries: Vec::new(),
        });
    }

    let proxy_token = if targets.iter().any(|t| !is_mcp_only_harness(t.harness)) {
        resolve_proxy_token_for_wire(home_dir, &env)?.0
    } else {
        String::new()
    };

    let interactive = is_tty && !args.yes && !args.dry_run;
    if interactive {
        let names: Vec<&str> = targets.iter().map(|t| t.harness.as_str()).collect();
        writeln!(prompt_out, "Detected harnesses:")?;
        for t in &targets {
            writeln!(
                prompt_out,
                "  - {} -> {}",
                t.harness.as_str(),
                t.target_path.display()
            )?;
        }
        let confirmed = prompt_yes_no(
            reader,
            prompt_out,
            &format!("Wire up {}? [Y/n]: ", names.join(", ")),
            true,
        )?;
        if !confirmed {
            return Ok(WireReport {
                port: args.port,
                dry_run: args.dry_run,
                aborted: true,
                entries: Vec::new(),
                mcp_entries: Vec::new(),
            });
        }
    }

    let mut entries = Vec::with_capacity(targets.len());
    let mut mcp_entries = Vec::new();

    for target in targets {
        if is_mcp_only_harness(target.harness) {
            let mcp_path = mcp_target_path(target.harness, home_dir)
                .unwrap_or_else(|| target.target_path.clone());
            let mcp_exists = mcp_path.exists();
            let mcp_existing = if mcp_exists {
                match std::fs::read_to_string(&mcp_path) {
                    Ok(s) => Some(s),
                    Err(e) => {
                        mcp_entries.push(WireEntry {
                            harness: target.harness,
                            target_path: mcp_path,
                            outcome: WireOutcome::Failed {
                                error: format!("failed to read file: {e}"),
                            },
                        });
                        continue;
                    }
                }
            } else {
                None
            };

            let planned_res = match target.harness {
                Harness::Grok => plan_mcp_servers_toml(mcp_existing.as_deref(), &mcp_path),
                _ => plan_mcp_servers_json(mcp_existing.as_deref(), &mcp_path),
            };
            let mcp_outcome = match planned_res {
                Ok(planned) => apply_planned_write(
                    &mcp_path,
                    mcp_existing.as_deref(),
                    mcp_exists,
                    planned,
                    args.dry_run,
                ),
                Err(e) => WireOutcome::Failed {
                    error: e.to_string(),
                },
            };
            mcp_entries.push(WireEntry {
                harness: target.harness,
                target_path: mcp_path,
                outcome: mcp_outcome,
            });
            continue;
        }

        let exists = target.target_path.exists();
        let existing_content = if exists && target.harness != Harness::Cline {
            match std::fs::read_to_string(&target.target_path) {
                Ok(s) => Some(s),
                Err(e) => {
                    entries.push(WireEntry {
                        harness: target.harness,
                        target_path: target.target_path,
                        outcome: WireOutcome::Failed {
                            error: format!("failed to read file: {e}"),
                        },
                    });
                    continue;
                }
            }
        } else {
            None
        };

        let outcome = match plan_harness(
            target.harness,
            existing_content.as_deref(),
            &target.target_path,
            args.port,
            &proxy_token,
        ) {
            Ok(planned) => apply_planned_write(
                &target.target_path,
                existing_content.as_deref(),
                exists,
                planned,
                args.dry_run,
            ),
            Err(e) => WireOutcome::Failed {
                error: e.to_string(),
            },
        };

        if target.harness == Harness::Opencode {
            mcp_entries.push(WireEntry {
                harness: target.harness,
                target_path: target.target_path.clone(),
                outcome: outcome.clone(),
            });
        } else if let Some(mcp_path) = mcp_target_path(target.harness, home_dir) {
            let mcp_exists = mcp_path.exists();
            let mcp_existing = if mcp_exists {
                match std::fs::read_to_string(&mcp_path) {
                    Ok(s) => Some(s),
                    Err(e) => {
                        mcp_entries.push(WireEntry {
                            harness: target.harness,
                            target_path: mcp_path,
                            outcome: WireOutcome::Failed {
                                error: format!("failed to read file: {e}"),
                            },
                        });
                        entries.push(WireEntry {
                            harness: target.harness,
                            target_path: target.target_path,
                            outcome,
                        });
                        continue;
                    }
                }
            } else {
                None
            };

            let mcp_outcome = match plan_mcp_servers_json(mcp_existing.as_deref(), &mcp_path) {
                Ok(planned) => apply_planned_write(
                    &mcp_path,
                    mcp_existing.as_deref(),
                    mcp_exists,
                    planned,
                    args.dry_run,
                ),
                Err(e) => WireOutcome::Failed {
                    error: e.to_string(),
                },
            };
            mcp_entries.push(WireEntry {
                harness: target.harness,
                target_path: mcp_path,
                outcome: mcp_outcome,
            });
        }

        entries.push(WireEntry {
            harness: target.harness,
            target_path: target.target_path,
            outcome,
        });
    }

    Ok(WireReport {
        port: args.port,
        dry_run: args.dry_run,
        aborted: false,
        entries,
        mcp_entries,
    })
}

pub fn format_wire_report(report: &WireReport) -> String {
    use std::fmt::Write as _;

    let mut out = String::new();
    if report.aborted {
        let _ = writeln!(out, "Aborted. No files were modified.");
        return out;
    }
    if report.entries.is_empty() && report.mcp_entries.is_empty() {
        let _ = writeln!(
            out,
            "No supported AI coding harnesses detected (checked pi, claude-code, opencode, codex, hermes, goose, agy, grok, cursor-agent)."
        );
        return out;
    }

    let mut snippets = Vec::new();
    let mut needs_env_note = Vec::new();
    let mut needs_cursor_enable_note = false;

    for entry in &report.entries {
        let name = entry.harness.as_str();
        let target = entry.target_path.display();
        match &entry.outcome {
            WireOutcome::Created => {
                let _ = writeln!(out, "[wired] {name} -> {target}");
                if matches!(entry.harness, Harness::Codex | Harness::Hermes) {
                    needs_env_note.push(name);
                }
            }
            WireOutcome::Updated { backup_path } => {
                let _ = writeln!(
                    out,
                    "[wired] {name} -> {target} (backup: {})",
                    backup_path.display()
                );
                if matches!(entry.harness, Harness::Codex | Harness::Hermes) {
                    needs_env_note.push(name);
                }
            }
            WireOutcome::AlreadyWired => {
                let _ = writeln!(out, "[ok] {name} -> {target} (already wired)");
            }
            WireOutcome::DryRunCreate => {
                let _ = writeln!(out, "[dry-run] {name} -> {target} (would create)");
            }
            WireOutcome::DryRunUpdate { backup_path } => {
                let _ = writeln!(
                    out,
                    "[dry-run] {name} -> {target} (would update, backup: {})",
                    backup_path.display()
                );
            }
            WireOutcome::ManualSnippet { snippet } => {
                let _ = writeln!(
                    out,
                    "[manual] {name} -> {target} (existing config preserved; see snippet below)"
                );
                snippets.push(snippet.as_str());
            }
            WireOutcome::Failed { error } => {
                let _ = writeln!(out, "[error] {name} -> {target} ({error})");
            }
        }
    }

    for entry in &report.mcp_entries {
        let name = entry.harness.as_str();
        let target = entry.target_path.display();
        match &entry.outcome {
            WireOutcome::Created => {
                let _ = writeln!(out, "[mcp] {name} -> {target}");
                if entry.harness == Harness::CursorAgent {
                    needs_cursor_enable_note = true;
                }
            }
            WireOutcome::Updated { backup_path } => {
                let _ = writeln!(
                    out,
                    "[mcp] {name} -> {target} (backup: {})",
                    backup_path.display()
                );
                if entry.harness == Harness::CursorAgent {
                    needs_cursor_enable_note = true;
                }
            }
            WireOutcome::AlreadyWired => {
                let _ = writeln!(out, "[mcp-ok] {name} -> {target} (already wired)");
            }
            WireOutcome::DryRunCreate => {
                let _ = writeln!(out, "[dry-run] {name} (mcp) -> {target} (would create)");
            }
            WireOutcome::DryRunUpdate { backup_path } => {
                let _ = writeln!(
                    out,
                    "[dry-run] {name} (mcp) -> {target} (would update, backup: {})",
                    backup_path.display()
                );
            }
            WireOutcome::ManualSnippet { .. } => {}
            WireOutcome::Failed { error } => {
                let _ = writeln!(out, "[mcp-error] {name} -> {target} ({error})");
            }
        }
    }

    if !needs_env_note.is_empty() {
        let _ = writeln!(
            out,
            "\nNote: {} read FYLGIA_PROXY_API_KEY from your environment (set in ~/.config/fylgia/env or export FYLGIA_PROXY_API_KEY).",
            needs_env_note.join("/")
        );
    }

    if needs_cursor_enable_note {
        let _ = writeln!(
            out,
            "\nNote: run `cursor-agent mcp enable fylgia` to enable the Fylgia MCP server in cursor-agent."
        );
    }

    for snippet in snippets {
        let _ = writeln!(out, "\n{snippet}");
    }

    out
}

pub fn cmd_wire(args: &WireArgs) -> Result<()> {
    let home_dir = dirs::home_dir()
        .ok_or_else(|| anyhow!("Unable to determine user home directory ($HOME is unset)"))?;
    let path_env = std::env::var("PATH").ok();
    let is_tty = std::io::stdin().is_terminal();
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let mut stdout = std::io::stdout();

    let report = execute_wire_with(
        args,
        &home_dir,
        path_env.as_deref(),
        is_tty,
        |k| std::env::var(k).ok(),
        &mut reader,
        &mut stdout,
    )?;

    print!("{}", format_wire_report(&report));

    let failed_count = report
        .entries
        .iter()
        .chain(report.mcp_entries.iter())
        .filter(|e| matches!(e.outcome, WireOutcome::Failed { .. }))
        .count();
    if failed_count > 0 {
        bail!("{failed_count} harness(es) failed to wire");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{Cli, Command};
    use clap::Parser;

    fn make_temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mycel-wire-{label}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn create_mock_bin(bin_dir: &Path, name: &str) {
        std::fs::create_dir_all(bin_dir).unwrap();
        let path = bin_dir.join(name);
        std::fs::write(&path, "#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
    }

    fn seed_proxy_token(home: &Path, token: &str) {
        let tok_path = home.join(".config/fylgia/proxy.token");
        std::fs::create_dir_all(tok_path.parent().unwrap()).unwrap();
        std::fs::write(&tok_path, format!("{token}\n")).unwrap();
    }

    #[cfg(unix)]
    fn assert_mode_0600(path: &Path) {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            mode,
            0o600,
            "expected 0600 permissions on {}, got {mode:04o}",
            path.display()
        );
    }

    #[test]
    fn test_wire_cli_parsing() {
        let default = Cli::try_parse_from(["fylgia", "wire"]).unwrap();
        assert_eq!(
            default.command,
            Some(Command::Wire(WireArgs {
                dry_run: false,
                yes: false,
                port: 11435,
                only: Vec::new(),
            }))
        );

        let full = Cli::try_parse_from([
            "fylgia",
            "wire",
            "--dry-run",
            "--yes",
            "--port",
            "12435",
            "--only",
            "pi,claude-code",
            "opencode",
        ])
        .unwrap();
        assert_eq!(
            full.command,
            Some(Command::Wire(WireArgs {
                dry_run: true,
                yes: true,
                port: 12435,
                only: vec![Harness::Pi, Harness::ClaudeCode, Harness::Opencode],
            }))
        );
    }

    #[test]
    fn test_detect_installed_harnesses_from_path_and_home_dirs() {
        let root = make_temp_dir("detect");
        let home = root.join("home");
        let bin_dir = root.join("bin");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&bin_dir).unwrap();

        // Empty home + empty PATH -> nothing detected
        assert!(detect_installed_harnesses(&home, Some(&bin_dir.to_string_lossy())).is_empty());

        // Create mock `pi` binary on PATH, `~/.claude` config dir, and `codex` binary on PATH
        create_mock_bin(&bin_dir, "pi");
        create_mock_bin(&bin_dir, "codex");
        std::fs::create_dir_all(home.join(".claude")).unwrap();

        // Non-executable file in PATH should NOT count as installed binary
        std::fs::write(bin_dir.join("goose"), "not-executable").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(
                bin_dir.join("goose"),
                std::fs::Permissions::from_mode(0o644),
            )
            .unwrap();
        }

        let detected = detect_installed_harnesses(&home, Some(&bin_dir.to_string_lossy()));
        let ids: Vec<Harness> = detected.iter().map(|d| d.harness).collect();
        assert_eq!(ids, vec![Harness::Pi, Harness::ClaudeCode, Harness::Codex]);

        assert!(detected[0].binary_found);
        assert!(!detected[0].config_dir_exists);
        assert_eq!(detected[0].target_path, home.join(".pi/agent/models.json"));

        assert!(!detected[1].binary_found);
        assert!(detected[1].config_dir_exists);
        assert_eq!(detected[1].target_path, home.join(".claude/settings.json"));

        assert!(detected[2].binary_found);
        assert!(!detected[2].config_dir_exists);
        assert_eq!(detected[2].target_path, home.join(".codex/config.toml"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_wire_missing_proxy_token_hints_fylgia_up() {
        let root = make_temp_dir("notoken");
        let home = root.join("home");
        std::fs::create_dir_all(home.join(".claude")).unwrap();

        let args = WireArgs {
            dry_run: false,
            yes: true,
            port: 11435,
            only: Vec::new(),
        };
        let mut input = std::io::Cursor::new(Vec::<u8>::new());
        let mut out = Vec::new();
        let err = execute_wire_with(&args, &home, None, false, |_| None, &mut input, &mut out)
            .unwrap_err();
        assert!(err.to_string().contains("fylgia up"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_wire_legacy_env_and_token_path_fallback() {
        let root = make_temp_dir("legacy-fallback");
        let home = root.join("home");
        let legacy_tok = home.join(".config/mycel/proxy.token");
        std::fs::create_dir_all(legacy_tok.parent().unwrap()).unwrap();
        std::fs::write(&legacy_tok, "mycel_local_legacytoken\n").unwrap();

        let (tok, src) = resolve_proxy_token_for_wire(&home, &|_| None).unwrap();
        assert_eq!(tok, "mycel_local_legacytoken");
        assert_eq!(src, ProxyTokenSource::File(legacy_tok));

        let (tok_env, src_env) = resolve_proxy_token_for_wire(&home, &|k| {
            (k == "MYCEL_PROXY_API_KEY").then(|| "legacy-env-tok".to_string())
        })
        .unwrap();
        assert_eq!(tok_env, "legacy-env-tok");
        assert_eq!(src_env, ProxyTokenSource::Env);

        let (tok_primary, _) = resolve_proxy_token_for_wire(&home, &|k| match k {
            "FYLGIA_PROXY_API_KEY" => Some("fylgia-env-tok".to_string()),
            "MYCEL_PROXY_API_KEY" => Some("legacy-env-tok".to_string()),
            _ => None,
        })
        .unwrap();
        assert_eq!(tok_primary, "fylgia-env-tok");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_wire_non_destructive_json_merge_pi_claude_opencode_and_backups() {
        let root = make_temp_dir("merge");
        let home = root.join("home");
        let token = "fylgia_local_0123456789abcdef0123456789abcdef";
        seed_proxy_token(&home, token);

        // Seed existing configs with user settings & other providers
        let pi_path = home.join(".pi/agent/models.json");
        std::fs::create_dir_all(pi_path.parent().unwrap()).unwrap();
        let pi_orig = r#"{
  "defaultProvider": "anthropic",
  "providers": {
    "anthropic": {
      "baseUrl": "https://api.anthropic.com",
      "apiKey": "sk-ant-user"
    }
  }
}
"#;
        std::fs::write(&pi_path, pi_orig).unwrap();

        let claude_path = home.join(".claude/settings.json");
        std::fs::create_dir_all(claude_path.parent().unwrap()).unwrap();
        let claude_orig = r#"{
  "model": "sonnet",
  "permissions": { "allow": ["Bash(cargo test)"] },
  "env": {
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"
  }
}
"#;
        std::fs::write(&claude_path, claude_orig).unwrap();

        let opencode_path = home.join(".config/opencode/opencode.json");
        std::fs::create_dir_all(opencode_path.parent().unwrap()).unwrap();
        let opencode_orig = r#"{
  "$schema": "https://opencode.ai/config.json",
  "theme": "catppuccin",
  "provider": {
    "openai": {
      "options": { "apiKey": "{env:OPENAI_API_KEY}" }
    }
  }
}
"#;
        std::fs::write(&opencode_path, opencode_orig).unwrap();

        let args = WireArgs {
            dry_run: false,
            yes: true,
            port: 11435,
            only: Vec::new(),
        };
        let mut input = std::io::Cursor::new(Vec::<u8>::new());
        let mut out = Vec::new();
        let report =
            execute_wire_with(&args, &home, None, false, |_| None, &mut input, &mut out).unwrap();

        assert_eq!(report.entries.len(), 3);
        assert!(report
            .entries
            .iter()
            .all(|e| matches!(e.outcome, WireOutcome::Updated { .. })));

        // Verify pi merge + backup
        let pi_json: Value =
            serde_json::from_str(&std::fs::read_to_string(&pi_path).unwrap()).unwrap();
        assert_eq!(pi_json["defaultProvider"], "anthropic");
        assert_eq!(pi_json["providers"]["anthropic"]["apiKey"], "sk-ant-user");
        assert_eq!(pi_json["providers"]["fylgia"]["api"], "openai-completions");
        assert_eq!(
            pi_json["providers"]["fylgia"]["baseUrl"],
            "http://127.0.0.1:11435/v1"
        );
        assert_eq!(pi_json["providers"]["fylgia"]["apiKey"], token);
        assert_eq!(pi_json["providers"]["fylgia"]["name"], "Fylgia Sidecar");
        assert_eq!(pi_json["providers"]["fylgia"]["models"][0]["id"], "auto");
        assert_eq!(
            pi_json["providers"]["fylgia"]["models"][0]["name"],
            "Fylgia Auto Router"
        );
        let pi_bak = backup_path_for(&pi_path);
        assert!(pi_bak.to_string_lossy().ends_with(".fylgia.bak"));
        assert_eq!(std::fs::read_to_string(&pi_bak).unwrap(), pi_orig);

        // Verify claude-code merge + backup
        let claude_json: Value =
            serde_json::from_str(&std::fs::read_to_string(&claude_path).unwrap()).unwrap();
        assert_eq!(claude_json["model"], "sonnet");
        assert_eq!(claude_json["permissions"]["allow"][0], "Bash(cargo test)");
        assert_eq!(
            claude_json["env"]["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"],
            "1"
        );
        assert_eq!(
            claude_json["env"]["ANTHROPIC_BASE_URL"],
            "http://127.0.0.1:11435"
        );
        assert_eq!(claude_json["env"]["ANTHROPIC_API_KEY"], token);
        let claude_bak = backup_path_for(&claude_path);
        assert_eq!(std::fs::read_to_string(&claude_bak).unwrap(), claude_orig);

        // Verify opencode merge + backup
        let oc_json: Value =
            serde_json::from_str(&std::fs::read_to_string(&opencode_path).unwrap()).unwrap();
        assert_eq!(oc_json["$schema"], "https://opencode.ai/config.json");
        assert_eq!(oc_json["theme"], "catppuccin");
        assert_eq!(
            oc_json["provider"]["openai"]["options"]["apiKey"],
            "{env:OPENAI_API_KEY}"
        );
        assert_eq!(
            oc_json["provider"]["fylgia"]["options"]["baseURL"],
            "http://127.0.0.1:11435/v1"
        );
        assert_eq!(oc_json["provider"]["fylgia"]["options"]["apiKey"], token);
        let oc_bak = backup_path_for(&opencode_path);
        assert_eq!(std::fs::read_to_string(&oc_bak).unwrap(), opencode_orig);

        #[cfg(unix)]
        {
            assert_mode_0600(&pi_path);
            assert_mode_0600(&pi_bak);
            assert_mode_0600(&claude_path);
            assert_mode_0600(&claude_bak);
            assert_mode_0600(&opencode_path);
            assert_mode_0600(&oc_bak);
        }

        let summary = format_wire_report(&report);
        assert!(summary.contains("[wired] pi ->"));
        assert!(summary.contains("[wired] claude-code ->"));
        assert!(summary.contains("[wired] opencode ->"));
        assert!(summary.contains("(backup:"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_wire_idempotent_rerun_does_not_duplicate_or_clobber_backup() {
        let root = make_temp_dir("idempotent");
        let home = root.join("home");
        let token = "mycel_local_fedcba9876543210fedcba9876543210";

        let pi_path = home.join(".pi/agent/models.json");
        std::fs::create_dir_all(pi_path.parent().unwrap()).unwrap();
        std::fs::write(&pi_path, "{\"providers\":{\"other\":{\"apiKey\":\"x\"}}}\n").unwrap();

        let codex_path = home.join(".codex/config.toml");
        std::fs::create_dir_all(codex_path.parent().unwrap()).unwrap();
        std::fs::write(
            &codex_path,
            "model = \"o3\"\n\n[model_providers.openai]\nname = \"OpenAI\"\n",
        )
        .unwrap();

        let args = WireArgs {
            dry_run: false,
            yes: true,
            port: 11435,
            only: Vec::new(),
        };
        let env = |k: &str| (k == "FYLGIA_PROXY_API_KEY").then(|| token.to_string());
        let mut in1 = std::io::Cursor::new(Vec::<u8>::new());
        let mut out1 = Vec::new();
        let first = execute_wire_with(&args, &home, None, false, env, &mut in1, &mut out1).unwrap();
        assert_eq!(first.entries.len(), 2);
        assert!(first
            .entries
            .iter()
            .all(|e| matches!(e.outcome, WireOutcome::Updated { .. })));

        let pi_after_first = std::fs::read_to_string(&pi_path).unwrap();
        let codex_after_first = std::fs::read_to_string(&codex_path).unwrap();
        assert_eq!(
            codex_after_first
                .matches("[model_providers.fylgia]")
                .count(),
            1
        );
        assert!(codex_after_first.contains("model = \"o3\""));
        assert!(codex_after_first.contains("[model_providers.openai]"));

        // Second run must be completely idempotent and leave files & original backups untouched
        let mut in2 = std::io::Cursor::new(Vec::<u8>::new());
        let mut out2 = Vec::new();
        let second =
            execute_wire_with(&args, &home, None, false, env, &mut in2, &mut out2).unwrap();
        assert_eq!(second.entries.len(), 2);
        assert!(second
            .entries
            .iter()
            .all(|e| matches!(e.outcome, WireOutcome::AlreadyWired)));

        assert_eq!(std::fs::read_to_string(&pi_path).unwrap(), pi_after_first);
        assert_eq!(
            std::fs::read_to_string(&codex_path).unwrap(),
            codex_after_first
        );
        assert_eq!(
            std::fs::read_to_string(backup_path_for(&pi_path)).unwrap(),
            "{\"providers\":{\"other\":{\"apiKey\":\"x\"}}}\n"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_wire_dry_run_makes_zero_filesystem_writes() {
        let root = make_temp_dir("dryrun");
        let home = root.join("home");
        let bin_dir = root.join("bin");
        let token = "mycel_local_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        seed_proxy_token(&home, token);
        create_mock_bin(&bin_dir, "pi");
        create_mock_bin(&bin_dir, "claude");

        let claude_path = home.join(".claude/settings.json");
        std::fs::create_dir_all(claude_path.parent().unwrap()).unwrap();
        let claude_orig = "{\"model\":\"opus\"}\n";
        std::fs::write(&claude_path, claude_orig).unwrap();

        let args = WireArgs {
            dry_run: true,
            yes: false,
            port: 11435,
            only: Vec::new(),
        };
        // Even with is_tty=true and stdin containing "n\n", --dry-run must not prompt or write anything
        let mut input = std::io::Cursor::new(b"n\n".to_vec());
        let mut out = Vec::new();
        let report = execute_wire_with(
            &args,
            &home,
            Some(&bin_dir.to_string_lossy()),
            true,
            |_| None,
            &mut input,
            &mut out,
        )
        .unwrap();

        assert_eq!(input.position(), 0);
        assert!(out.is_empty());
        assert!(!report.aborted);
        assert_eq!(report.entries.len(), 2);
        assert!(matches!(
            report.entries[0].outcome,
            WireOutcome::DryRunCreate
        ));
        assert!(matches!(
            report.entries[1].outcome,
            WireOutcome::DryRunUpdate { .. }
        ));

        // Zero filesystem writes occurred
        assert!(!home.join(".pi").exists());
        assert_eq!(std::fs::read_to_string(&claude_path).unwrap(), claude_orig);
        assert!(!backup_path_for(&claude_path).exists());

        let summary = format_wire_report(&report);
        assert!(summary.contains("[dry-run] pi ->"));
        assert!(summary.contains("(would create)"));
        assert!(summary.contains("[dry-run] claude-code ->"));
        assert!(summary.contains("(would update, backup:"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_wire_interactive_prompt_confirmation_and_only_filter() {
        let root = make_temp_dir("interactive");
        let home = root.join("home");
        let token = "mycel_local_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        seed_proxy_token(&home, token);
        std::fs::create_dir_all(home.join(".pi/agent")).unwrap();
        std::fs::create_dir_all(home.join(".claude")).unwrap();

        // 1. Interactive 'n' aborts without writing
        let args_all = WireArgs {
            dry_run: false,
            yes: false,
            port: 11435,
            only: Vec::new(),
        };
        let mut no_in = std::io::Cursor::new(b"n\n".to_vec());
        let mut no_out = Vec::new();
        let aborted = execute_wire_with(
            &args_all,
            &home,
            None,
            true,
            |_| None,
            &mut no_in,
            &mut no_out,
        )
        .unwrap();
        assert!(aborted.aborted);
        let prompt_str = String::from_utf8(no_out).unwrap();
        assert!(prompt_str.contains("Wire up pi, claude-code? [Y/n]: "));
        assert!(!home.join(".pi/agent/models.json").exists());
        assert!(!home.join(".claude/settings.json").exists());

        // 2. Interactive Enter (default Y) + --only pi wires only pi
        let args_only_pi = WireArgs {
            dry_run: false,
            yes: false,
            port: 12435,
            only: vec![Harness::Pi],
        };
        let mut yes_in = std::io::Cursor::new(b"\n".to_vec());
        let mut yes_out = Vec::new();
        let wired = execute_wire_with(
            &args_only_pi,
            &home,
            None,
            true,
            |_| None,
            &mut yes_in,
            &mut yes_out,
        )
        .unwrap();
        assert!(!wired.aborted);
        assert_eq!(wired.entries.len(), 1);
        assert!(matches!(wired.entries[0].outcome, WireOutcome::Created));
        assert!(home.join(".pi/agent/models.json").exists());
        assert!(!home.join(".claude/settings.json").exists());

        let pi_json: Value = serde_json::from_str(
            &std::fs::read_to_string(home.join(".pi/agent/models.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            pi_json["providers"]["fylgia"]["baseUrl"],
            "http://127.0.0.1:12435/v1"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_wire_hermes_and_goose_yaml_merge_and_safe_fallback() {
        let root = make_temp_dir("yaml");
        let home = root.join("home");
        let token = "mycel_local_cccccccccccccccccccccccccccccccc";
        seed_proxy_token(&home, token);

        // Hermes with existing `model:` block falls back to manual snippet without modifying file
        let hermes_path = home.join(".hermes/config.yaml");
        std::fs::create_dir_all(hermes_path.parent().unwrap()).unwrap();
        let hermes_orig = "model:\n  provider: anthropic\n  name: claude-sonnet-4\n";
        std::fs::write(&hermes_path, hermes_orig).unwrap();

        // Goose with simple scalar keys merges cleanly and creates 0600 backup
        let goose_path = home.join(".config/goose/config.yaml");
        std::fs::create_dir_all(goose_path.parent().unwrap()).unwrap();
        let goose_orig = "GOOSE_PROVIDER: anthropic\nGOOSE_MODEL: claude-3-5\n";
        std::fs::write(&goose_path, goose_orig).unwrap();

        let args = WireArgs {
            dry_run: false,
            yes: true,
            port: 11435,
            only: Vec::new(),
        };
        let mut input = std::io::Cursor::new(Vec::<u8>::new());
        let mut out = Vec::new();
        let report =
            execute_wire_with(&args, &home, None, false, |_| None, &mut input, &mut out).unwrap();

        assert_eq!(report.entries.len(), 2);
        assert!(matches!(
            report.entries[0].outcome,
            WireOutcome::ManualSnippet { .. }
        ));
        assert!(matches!(
            report.entries[1].outcome,
            WireOutcome::Updated { .. }
        ));

        // Hermes file untouched
        assert_eq!(std::fs::read_to_string(&hermes_path).unwrap(), hermes_orig);
        assert!(!backup_path_for(&hermes_path).exists());

        // Goose file updated with 0600 + backup
        let goose_updated = std::fs::read_to_string(&goose_path).unwrap();
        assert!(goose_updated.contains("GOOSE_PROVIDER: openai"));
        assert!(goose_updated.contains("OPENAI_HOST: \"http://127.0.0.1:11435/v1\""));
        assert!(goose_updated.contains(&format!("OPENAI_API_KEY: \"{token}\"")));
        assert!(goose_updated.contains("GOOSE_MODEL: auto"));
        assert_eq!(
            std::fs::read_to_string(backup_path_for(&goose_path)).unwrap(),
            goose_orig
        );
        #[cfg(unix)]
        {
            assert_mode_0600(&goose_path);
            assert_mode_0600(&backup_path_for(&goose_path));
        }

        let summary = format_wire_report(&report);
        assert!(summary.contains("[manual] hermes ->"));
        assert!(summary.contains("provider: custom"));
        assert!(summary.contains("api_key_env: FYLGIA_PROXY_API_KEY"));
        assert!(summary.contains("default: auto"));
        assert!(summary.contains("[wired] goose ->"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_wire_dual_mcp_merge_pi_claude_opencode_backups_and_dry_run() {
        let root = make_temp_dir("dual-mcp");
        let home = root.join("home");
        let token = "mycel_local_dddddddddddddddddddddddddddddddd";
        seed_proxy_token(&home, token);

        // Seed existing MCP configs with user-defined MCP servers for pi, claude-code, and opencode
        let pi_mcp_path = home.join(".pi/agent/mcp.json");
        std::fs::create_dir_all(pi_mcp_path.parent().unwrap()).unwrap();
        let pi_mcp_orig = r#"{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
    }
  }
}
"#;
        std::fs::write(&pi_mcp_path, pi_mcp_orig).unwrap();

        let claude_dir = home.join(".claude");
        std::fs::create_dir_all(&claude_dir).unwrap();
        let claude_mcp_path = home.join(".claude.json");
        let claude_mcp_orig = r#"{
  "numStartups": 7,
  "mcpServers": {
    "github": {
      "command": "gh-mcp",
      "args": []
    }
  }
}
"#;
        std::fs::write(&claude_mcp_path, claude_mcp_orig).unwrap();

        let opencode_path = home.join(".config/opencode/opencode.json");
        std::fs::create_dir_all(opencode_path.parent().unwrap()).unwrap();
        let opencode_orig = r#"{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "openai": { "options": { "apiKey": "{env:OPENAI_API_KEY}" } }
  },
  "mcp": {
    "context7": {
      "type": "remote",
      "url": "https://mcp.context7.com/mcp"
    }
  }
}
"#;
        std::fs::write(&opencode_path, opencode_orig).unwrap();

        // 1. Dry run must not modify any existing MCP file or create any .mycel.bak
        let dry_args = WireArgs {
            dry_run: true,
            yes: true,
            port: 11435,
            only: Vec::new(),
        };
        let mut dry_in = std::io::Cursor::new(Vec::<u8>::new());
        let mut dry_out = Vec::new();
        let dry_report = execute_wire_with(
            &dry_args,
            &home,
            None,
            false,
            |_| None,
            &mut dry_in,
            &mut dry_out,
        )
        .unwrap();
        assert_eq!(dry_report.mcp_entries.len(), 3);
        assert!(dry_report
            .mcp_entries
            .iter()
            .all(|e| matches!(e.outcome, WireOutcome::DryRunUpdate { .. })));
        assert_eq!(std::fs::read_to_string(&pi_mcp_path).unwrap(), pi_mcp_orig);
        assert_eq!(
            std::fs::read_to_string(&claude_mcp_path).unwrap(),
            claude_mcp_orig
        );
        assert_eq!(
            std::fs::read_to_string(&opencode_path).unwrap(),
            opencode_orig
        );
        assert!(!backup_path_for(&pi_mcp_path).exists());
        assert!(!backup_path_for(&claude_mcp_path).exists());
        assert!(!backup_path_for(&opencode_path).exists());

        // 2. Real run merges MCP config non-destructively and writes .mycel.bak
        let args = WireArgs {
            dry_run: false,
            yes: true,
            port: 11435,
            only: Vec::new(),
        };
        let mut in1 = std::io::Cursor::new(Vec::<u8>::new());
        let mut out1 = Vec::new();
        let report =
            execute_wire_with(&args, &home, None, false, |_| None, &mut in1, &mut out1).unwrap();
        assert_eq!(report.mcp_entries.len(), 3);
        assert!(report
            .mcp_entries
            .iter()
            .all(|e| matches!(e.outcome, WireOutcome::Updated { .. })));

        // Verify pi ~/.pi/agent/mcp.json
        let pi_mcp: Value =
            serde_json::from_str(&std::fs::read_to_string(&pi_mcp_path).unwrap()).unwrap();
        assert_eq!(pi_mcp["mcpServers"]["filesystem"]["command"], "npx");
        assert_eq!(pi_mcp["mcpServers"]["fylgia"]["command"], "fylgia");
        assert_eq!(
            pi_mcp["mcpServers"]["fylgia"]["args"],
            json!(["mcp-server"])
        );
        assert_eq!(
            std::fs::read_to_string(backup_path_for(&pi_mcp_path)).unwrap(),
            pi_mcp_orig
        );

        // Verify claude-code ~/.claude.json
        let claude_mcp: Value =
            serde_json::from_str(&std::fs::read_to_string(&claude_mcp_path).unwrap()).unwrap();
        assert_eq!(claude_mcp["numStartups"], 7);
        assert_eq!(claude_mcp["mcpServers"]["github"]["command"], "gh-mcp");
        assert_eq!(claude_mcp["mcpServers"]["fylgia"]["command"], "fylgia");
        assert_eq!(
            claude_mcp["mcpServers"]["fylgia"]["args"],
            json!(["mcp-server"])
        );
        assert_eq!(
            std::fs::read_to_string(backup_path_for(&claude_mcp_path)).unwrap(),
            claude_mcp_orig
        );

        // Verify opencode ~/.config/opencode/opencode.json preserves both existing provider & mcp
        // AND keeps the true original backup in opencode.json.fylgia.bak
        let oc_json: Value =
            serde_json::from_str(&std::fs::read_to_string(&opencode_path).unwrap()).unwrap();
        assert_eq!(oc_json["$schema"], "https://opencode.ai/config.json");
        assert_eq!(
            oc_json["provider"]["openai"]["options"]["apiKey"],
            "{env:OPENAI_API_KEY}"
        );
        assert_eq!(
            oc_json["provider"]["fylgia"]["options"]["baseURL"],
            "http://127.0.0.1:11435/v1"
        );
        assert_eq!(
            oc_json["mcp"]["context7"]["url"],
            "https://mcp.context7.com/mcp"
        );
        assert_eq!(oc_json["mcp"]["fylgia"]["type"], "local");
        assert_eq!(
            oc_json["mcp"]["fylgia"]["command"],
            json!(["fylgia", "mcp-server"])
        );
        assert_eq!(
            std::fs::read_to_string(backup_path_for(&opencode_path)).unwrap(),
            opencode_orig
        );

        // 3. Re-run must be idempotent (AlreadyWired) and not overwrite backups
        let mut in2 = std::io::Cursor::new(Vec::<u8>::new());
        let mut out2 = Vec::new();
        let second =
            execute_wire_with(&args, &home, None, false, |_| None, &mut in2, &mut out2).unwrap();
        assert!(second
            .entries
            .iter()
            .all(|e| matches!(e.outcome, WireOutcome::AlreadyWired)));
        assert!(second
            .mcp_entries
            .iter()
            .all(|e| matches!(e.outcome, WireOutcome::AlreadyWired)));

        let summary = format_wire_report(&report);
        assert!(summary.contains("[mcp] pi ->"));
        assert!(summary.contains("[mcp] claude-code ->"));
        assert!(summary.contains("[mcp] opencode ->"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_wire_mcp_only_harnesses_agy_grok_and_cursor_agent() {
        let root = make_temp_dir("mcp-only");
        let home = root.join("home");
        let bin_dir = root.join("bin");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&bin_dir).unwrap();

        // 1. Detection via ~/.config/agy, grok binary on PATH, and ~/.cursor dir
        std::fs::create_dir_all(home.join(".config/agy")).unwrap();
        create_mock_bin(&bin_dir, "grok");
        std::fs::create_dir_all(home.join(".cursor")).unwrap();

        let detected = detect_installed_harnesses(&home, Some(&bin_dir.to_string_lossy()));
        let ids: Vec<Harness> = detected.iter().map(|d| d.harness).collect();
        assert_eq!(ids, vec![Harness::Agy, Harness::Grok, Harness::CursorAgent]);
        assert_eq!(detected[0].target_path, home.join(".config/agy/mcp.json"));
        assert_eq!(detected[1].target_path, home.join(".grok/config.toml"));
        assert_eq!(detected[2].target_path, home.join(".cursor/mcp.json"));

        // Seed existing configs for all three to test non-destructive merging + .fylgia.bak
        let agy_mcp_path = home.join(".config/agy/mcp.json");
        let agy_orig = r#"{
  "mcpServers": {
    "existing": { "command": "npx", "args": ["foo"] }
  }
}
"#;
        std::fs::write(&agy_mcp_path, agy_orig).unwrap();

        let grok_cfg_path = home.join(".grok/config.toml");
        std::fs::create_dir_all(grok_cfg_path.parent().unwrap()).unwrap();
        let grok_orig = "model = \"grok-4\"\n\n[mcp_servers.docs]\ncommand = \"docs-mcp\"\n";
        std::fs::write(&grok_cfg_path, grok_orig).unwrap();

        let cursor_mcp_path = home.join(".cursor/mcp.json");
        let cursor_orig = r#"{
  "mcpServers": {
    "linear": { "command": "linear-mcp", "args": [] }
  }
}
"#;
        std::fs::write(&cursor_mcp_path, cursor_orig).unwrap();

        // MCP-only wiring must succeed even without a proxy token present
        let args = WireArgs {
            dry_run: false,
            yes: true,
            port: 11435,
            only: Vec::new(),
        };
        let mut in1 = std::io::Cursor::new(Vec::<u8>::new());
        let mut out1 = Vec::new();
        let report = execute_wire_with(
            &args,
            &home,
            Some(&bin_dir.to_string_lossy()),
            false,
            |_| None,
            &mut in1,
            &mut out1,
        )
        .unwrap();

        assert!(report.entries.is_empty());
        assert_eq!(report.mcp_entries.len(), 3);
        assert!(report
            .mcp_entries
            .iter()
            .all(|e| matches!(e.outcome, WireOutcome::Updated { .. })));

        // Verify agy merge + backup
        let agy_json: Value =
            serde_json::from_str(&std::fs::read_to_string(&agy_mcp_path).unwrap()).unwrap();
        assert_eq!(agy_json["mcpServers"]["existing"]["command"], "npx");
        assert_eq!(agy_json["mcpServers"]["fylgia"]["command"], "fylgia");
        assert_eq!(
            agy_json["mcpServers"]["fylgia"]["args"],
            json!(["mcp-server"])
        );
        assert_eq!(
            std::fs::read_to_string(backup_path_for(&agy_mcp_path)).unwrap(),
            agy_orig
        );

        // Verify grok TOML merge + backup
        let grok_toml_raw = std::fs::read_to_string(&grok_cfg_path).unwrap();
        let grok_table: toml::Table = toml::from_str(&grok_toml_raw).unwrap();
        assert_eq!(grok_table["model"].as_str(), Some("grok-4"));
        assert_eq!(
            grok_table["mcp_servers"]["docs"]["command"].as_str(),
            Some("docs-mcp")
        );
        assert_eq!(
            grok_table["mcp_servers"]["fylgia"]["command"].as_str(),
            Some("fylgia")
        );
        assert_eq!(
            grok_table["mcp_servers"]["fylgia"]["args"]
                .as_array()
                .unwrap(),
            &vec![toml::Value::String("mcp-server".to_string())]
        );
        assert_eq!(
            std::fs::read_to_string(backup_path_for(&grok_cfg_path)).unwrap(),
            grok_orig
        );

        // Verify cursor-agent merge + backup + note
        let cursor_json: Value =
            serde_json::from_str(&std::fs::read_to_string(&cursor_mcp_path).unwrap()).unwrap();
        assert_eq!(cursor_json["mcpServers"]["linear"]["command"], "linear-mcp");
        assert_eq!(cursor_json["mcpServers"]["fylgia"]["command"], "fylgia");
        assert_eq!(
            cursor_json["mcpServers"]["fylgia"]["args"],
            json!(["mcp-server"])
        );
        assert_eq!(
            std::fs::read_to_string(backup_path_for(&cursor_mcp_path)).unwrap(),
            cursor_orig
        );

        let summary = format_wire_report(&report);
        assert!(summary.contains("[mcp] agy ->"));
        assert!(summary.contains("[mcp] grok ->"));
        assert!(summary.contains("[mcp] cursor-agent ->"));
        assert!(summary.contains("cursor-agent mcp enable fylgia"));

        // Re-run is idempotent
        let mut in2 = std::io::Cursor::new(Vec::<u8>::new());
        let mut out2 = Vec::new();
        let second = execute_wire_with(
            &args,
            &home,
            Some(&bin_dir.to_string_lossy()),
            false,
            |_| None,
            &mut in2,
            &mut out2,
        )
        .unwrap();
        assert!(second.entries.is_empty());
        assert!(second
            .mcp_entries
            .iter()
            .all(|e| matches!(e.outcome, WireOutcome::AlreadyWired)));

        // Also verify `~/.agy` takes precedence when present and `agy` binary detection works standalone
        let home2 = root.join("home2");
        std::fs::create_dir_all(home2.join(".agy")).unwrap();
        create_mock_bin(&bin_dir, "agy");
        create_mock_bin(&bin_dir, "cursor-agent");
        let detected2 = detect_installed_harnesses(&home2, Some(&bin_dir.to_string_lossy()));
        assert_eq!(detected2[0].harness, Harness::Agy);
        assert!(detected2[0].binary_found);
        assert!(detected2[0].config_dir_exists);
        assert_eq!(detected2[0].target_path, home2.join(".agy/mcp.json"));
        assert_eq!(detected2[1].harness, Harness::Grok);
        assert_eq!(detected2[2].harness, Harness::CursorAgent);

        let _ = std::fs::remove_dir_all(&root);
    }
}
