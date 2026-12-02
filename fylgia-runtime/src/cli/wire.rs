//! `fylgia wire` — Auto-survey installed AI coding harnesses and wire them to Fylgia's loopback proxy.

use std::collections::HashSet;
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use clap::Args;
use serde_json::{json, Map, Value};

use super::{prompt_yes_no, write_secret_file_0600, Harness};

/// Harnesses automatically surveyed when `--only` is not specified.
const SURVEY_HARNESSES: [Harness; 26] = [
    Harness::Pi,
    Harness::Omp,
    Harness::ClaudeCode,
    Harness::Opencode,
    Harness::Kilo,
    Harness::Codex,
    Harness::Hermes,
    Harness::Goose,
    Harness::Openclaw,
    Harness::Cline,
    Harness::Agy,
    Harness::Grok,
    Harness::CursorAgent,
    Harness::Gemini,
    Harness::Copilot,
    Harness::Devin,
    Harness::Droid,
    Harness::Kimi,
    Harness::Qodercli,
    Harness::Qwen,
    Harness::Mastracode,
    Harness::Letta,
    Harness::Kiro,
    Harness::Amp,
    Harness::Maki,
    Harness::Muse,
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

    /// Restore `.fylgia.bak` backups and undo Fylgia wiring for detected/selected harnesses
    #[arg(long)]
    pub unwire: bool,

    /// Show a unified before/after diff of planned changes without modifying any files
    #[arg(long)]
    pub diff: bool,

    /// Probe http://127.0.0.1:<port>/v1/models after wiring to verify live proxy auth & reachability
    #[arg(long)]
    pub verify: bool,

    /// Emit `${FYLGIA_PROXY_API_KEY}` references instead of literal proxy tokens in harness configs
    #[arg(long)]
    pub use_env_token: bool,
}

impl Default for WireArgs {
    fn default() -> Self {
        Self {
            dry_run: false,
            yes: false,
            port: 11435,
            only: Vec::new(),
            unwire: false,
            diff: false,
            verify: false,
            use_env_token: false,
        }
    }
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
    Restored { backup_path: PathBuf },
    NoBackup,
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
pub struct WireDiff {
    pub path: PathBuf,
    pub unified_diff: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireReport {
    pub port: u16,
    pub dry_run: bool,
    pub aborted: bool,
    pub entries: Vec<WireEntry>,
    pub mcp_entries: Vec<WireEntry>,
    pub diffs: Vec<WireDiff>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProxyVerifyReport {
    pub addr: String,
    pub models_status: Option<u16>,
    pub discovery_status: Option<u16>,
    pub ok: bool,
    pub detail: String,
}

struct HarnessSpec {
    binary_names: &'static [&'static str],
    config_dirs: Vec<PathBuf>,
    target_path: PathBuf,
}

fn is_mcp_only_harness(harness: Harness) -> bool {
    matches!(
        harness,
        Harness::Agy
            | Harness::Grok
            | Harness::CursorAgent
            | Harness::Gemini
            | Harness::Copilot
            | Harness::Devin
            | Harness::Droid
            | Harness::Kimi
            | Harness::Qodercli
            | Harness::Qwen
            | Harness::Mastracode
            | Harness::Letta
            | Harness::Kiro
            | Harness::Amp
            | Harness::Maki
            | Harness::Muse
    )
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

fn kimi_mcp_target_path(home_dir: &Path) -> PathBuf {
    if !home_dir.join(".kimi-code").exists() && home_dir.join(".kimi").exists() {
        home_dir.join(".kimi/mcp.json")
    } else {
        home_dir.join(".kimi-code/mcp.json")
    }
}

fn kilo_target_path(home_dir: &Path) -> PathBuf {
    let kilo_json = home_dir.join(".config/kilo/kilo.json");
    let opencode_json = home_dir.join(".config/kilo/opencode.json");
    if !kilo_json.exists() && opencode_json.exists() {
        opencode_json
    } else {
        kilo_json
    }
}

fn harness_spec(harness: Harness, home_dir: &Path) -> HarnessSpec {
    match harness {
        Harness::Pi => HarnessSpec {
            binary_names: &["pi"],
            config_dirs: vec![home_dir.join(".pi/agent")],
            target_path: home_dir.join(".pi/agent/models.json"),
        },
        Harness::Omp => HarnessSpec {
            binary_names: &["omp"],
            config_dirs: vec![home_dir.join(".omp/agent")],
            target_path: home_dir.join(".omp/agent/models.json"),
        },
        Harness::ClaudeCode => HarnessSpec {
            binary_names: &["claude"],
            config_dirs: vec![home_dir.join(".claude")],
            target_path: home_dir.join(".claude/settings.json"),
        },
        Harness::Opencode => HarnessSpec {
            binary_names: &["opencode"],
            config_dirs: vec![home_dir.join(".config/opencode")],
            target_path: home_dir.join(".config/opencode/opencode.json"),
        },
        Harness::Kilo => HarnessSpec {
            binary_names: &["kilo"],
            config_dirs: vec![home_dir.join(".config/kilo")],
            target_path: kilo_target_path(home_dir),
        },
        Harness::Codex => HarnessSpec {
            binary_names: &["codex"],
            config_dirs: vec![home_dir.join(".codex")],
            target_path: home_dir.join(".codex/config.toml"),
        },
        Harness::Hermes => HarnessSpec {
            binary_names: &["hermes"],
            config_dirs: vec![home_dir.join(".hermes")],
            target_path: home_dir.join(".hermes/config.yaml"),
        },
        Harness::Goose => HarnessSpec {
            binary_names: &["goose"],
            config_dirs: vec![home_dir.join(".config/goose")],
            target_path: home_dir.join(".config/goose/config.yaml"),
        },
        Harness::Openclaw => HarnessSpec {
            binary_names: &["openclaw"],
            config_dirs: vec![home_dir.join(".openclaw")],
            target_path: home_dir.join(".openclaw/openclaw.json"),
        },
        Harness::Cline => HarnessSpec {
            binary_names: &[],
            config_dirs: vec![home_dir.join(".cline")],
            target_path: PathBuf::from("VS Code Cline Provider Settings"),
        },
        Harness::Agy => HarnessSpec {
            binary_names: &["agy", "antigravity-cli"],
            config_dirs: vec![
                home_dir.join(".agy"),
                home_dir.join(".config/agy"),
                home_dir.join(".gemini/config"),
            ],
            target_path: agy_mcp_target_path(home_dir),
        },
        Harness::Grok => HarnessSpec {
            binary_names: &["grok"],
            config_dirs: vec![home_dir.join(".grok")],
            target_path: home_dir.join(".grok/config.toml"),
        },
        Harness::CursorAgent => HarnessSpec {
            binary_names: &["cursor-agent"],
            config_dirs: vec![home_dir.join(".cursor")],
            target_path: home_dir.join(".cursor/mcp.json"),
        },
        Harness::Gemini => HarnessSpec {
            binary_names: &["gemini"],
            config_dirs: vec![home_dir.join(".gemini")],
            target_path: home_dir.join(".gemini/settings.json"),
        },
        Harness::Copilot => HarnessSpec {
            binary_names: &["copilot"],
            config_dirs: vec![home_dir.join(".copilot")],
            target_path: home_dir.join(".copilot/mcp-config.json"),
        },
        Harness::Devin => HarnessSpec {
            binary_names: &["devin"],
            config_dirs: vec![home_dir.join(".config/devin")],
            target_path: home_dir.join(".config/devin/mcp.json"),
        },
        Harness::Droid => HarnessSpec {
            binary_names: &["droid"],
            config_dirs: vec![home_dir.join(".factory")],
            target_path: home_dir.join(".factory/mcp.json"),
        },
        Harness::Kimi => HarnessSpec {
            binary_names: &["kimi"],
            config_dirs: vec![home_dir.join(".kimi-code"), home_dir.join(".kimi")],
            target_path: kimi_mcp_target_path(home_dir),
        },
        Harness::Qodercli => HarnessSpec {
            binary_names: &["qodercli"],
            config_dirs: vec![home_dir.join(".qoder")],
            target_path: home_dir.join(".qoder/mcp.json"),
        },
        Harness::Qwen => HarnessSpec {
            binary_names: &["qwen"],
            config_dirs: vec![home_dir.join(".qwen")],
            target_path: home_dir.join(".qwen/settings.json"),
        },
        Harness::Mastracode => HarnessSpec {
            binary_names: &["mastracode"],
            config_dirs: vec![home_dir.join(".mastracode")],
            target_path: home_dir.join(".mastracode/mcp.json"),
        },
        Harness::Letta => HarnessSpec {
            binary_names: &["letta"],
            config_dirs: vec![home_dir.join(".letta")],
            target_path: home_dir.join(".letta/settings.json"),
        },
        Harness::Kiro => HarnessSpec {
            binary_names: &["kiro", "kiro-cli"],
            config_dirs: vec![home_dir.join(".kiro")],
            target_path: home_dir.join(".kiro/settings/mcp.json"),
        },
        Harness::Amp => HarnessSpec {
            binary_names: &["amp"],
            config_dirs: vec![home_dir.join(".config/amp")],
            target_path: home_dir.join(".config/amp/settings.json"),
        },
        Harness::Maki => HarnessSpec {
            binary_names: &["maki"],
            config_dirs: vec![home_dir.join(".config/maki")],
            target_path: home_dir.join(".config/maki/mcp.json"),
        },
        Harness::Muse => HarnessSpec {
            binary_names: &["muse"],
            config_dirs: vec![home_dir.join(".config/muse")],
            target_path: home_dir.join(".config/muse/mcp.json"),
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
                .binary_names
                .iter()
                .any(|bin| find_binary_in_path(bin, path_env));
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
        Harness::Omp => Some(home_dir.join(".omp/agent/mcp.json")),
        Harness::ClaudeCode => Some(home_dir.join(".claude.json")),
        Harness::Opencode => Some(home_dir.join(".config/opencode/opencode.json")),
        Harness::Kilo => Some(kilo_target_path(home_dir)),
        Harness::Codex => Some(home_dir.join(".codex/config.toml")),
        Harness::Cline => Some(home_dir.join(".cline/data/settings/cline_mcp_settings.json")),
        Harness::Agy => Some(agy_mcp_target_path(home_dir)),
        Harness::Grok => Some(home_dir.join(".grok/config.toml")),
        Harness::CursorAgent => Some(home_dir.join(".cursor/mcp.json")),
        Harness::Gemini => Some(home_dir.join(".gemini/settings.json")),
        Harness::Copilot => Some(home_dir.join(".copilot/mcp-config.json")),
        Harness::Devin => Some(home_dir.join(".config/devin/mcp.json")),
        Harness::Droid => Some(home_dir.join(".factory/mcp.json")),
        Harness::Kimi => Some(kimi_mcp_target_path(home_dir)),
        Harness::Qodercli => Some(home_dir.join(".qoder/mcp.json")),
        Harness::Qwen => Some(home_dir.join(".qwen/settings.json")),
        Harness::Mastracode => Some(home_dir.join(".mastracode/mcp.json")),
        Harness::Letta => Some(home_dir.join(".letta/settings.json")),
        Harness::Kiro => Some(home_dir.join(".kiro/settings/mcp.json")),
        Harness::Amp => Some(home_dir.join(".config/amp/settings.json")),
        Harness::Maki => Some(home_dir.join(".config/maki/mcp.json")),
        Harness::Muse => Some(home_dir.join(".config/muse/mcp.json")),
        Harness::Hermes | Harness::Goose | Harness::Openclaw => None,
    }
}

fn mcp_fylgia_toml_block() -> &'static str {
    "[mcp_servers.fylgia]\n\
     command = \"fylgia\"\n\
     args = [\"mcp-server\"]\n"
}

fn upsert_toml_section(
    raw: &str,
    path: &Path,
    header: &str,
    block: &str,
    has_inline_section: impl FnOnce(&toml::Table) -> bool,
    mutate_table: impl FnOnce(&mut toml::Table) -> Result<()>,
) -> Result<String> {
    let mut table: toml::Table = if raw.trim().is_empty() {
        toml::Table::new()
    } else {
        toml::from_str(raw).with_context(|| format!("invalid TOML in '{}'", path.display()))?
    };

    let lines: Vec<&str> = raw.lines().collect();
    let header_idx = lines.iter().position(|line| line.trim() == header);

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
    } else if has_inline_section(&table) {
        mutate_table(&mut table)?;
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

    Ok(rendered)
}

fn toml_has_mcp_servers_fylgia(table: &toml::Table) -> bool {
    table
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
        })
}

fn upsert_mcp_servers_toml_section(raw: &str, path: &Path) -> Result<String> {
    upsert_toml_section(
        raw,
        path,
        "[mcp_servers.fylgia]",
        mcp_fylgia_toml_block(),
        |table| {
            table
                .get("mcp_servers")
                .and_then(|v| v.as_table())
                .and_then(|ms| ms.get("fylgia"))
                .is_some()
        },
        |table| {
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
            Ok(())
        },
    )
}

fn plan_mcp_servers_toml(existing: Option<&str>, path: &Path) -> Result<PlannedWrite> {
    let raw = existing.unwrap_or("");
    let table: toml::Table = if raw.trim().is_empty() {
        toml::Table::new()
    } else {
        toml::from_str(raw).with_context(|| format!("invalid TOML in '{}'", path.display()))?
    };

    if toml_has_mcp_servers_fylgia(&table) {
        return Ok(PlannedWrite::Unchanged);
    }

    let rendered = upsert_mcp_servers_toml_section(raw, path)?;

    Ok(PlannedWrite::Write {
        content: rendered,
        contains_secret: false,
    })
}

fn plan_mcp_servers_json_with_key(
    existing: Option<&str>,
    path: &Path,
    servers_key: &str,
) -> Result<PlannedWrite> {
    let mut root = parse_existing_json_object(existing, path)?;
    let mcp_servers = ensure_nested_object(&mut root, servers_key, path)?;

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

fn plan_mcp_servers_json(existing: Option<&str>, path: &Path) -> Result<PlannedWrite> {
    plan_mcp_servers_json_with_key(existing, path, "mcpServers")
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
    let table: toml::Table = if raw.trim().is_empty() {
        toml::Table::new()
    } else {
        toml::from_str(raw).with_context(|| format!("invalid TOML in '{}'", path.display()))?
    };

    let desired_base_url = format!("http://127.0.0.1:{port}/v1");
    let provider_ok = table
        .get("model_providers")
        .and_then(|v| v.as_table())
        .and_then(|mp| mp.get("fylgia"))
        .and_then(|v| v.as_table())
        .is_some_and(|fylgia| {
            fylgia.get("base_url").and_then(|v| v.as_str()) == Some(&desired_base_url)
                && fylgia.get("env_key").and_then(|v| v.as_str()) == Some("FYLGIA_PROXY_API_KEY")
        });
    let mcp_ok = toml_has_mcp_servers_fylgia(&table);

    if provider_ok && mcp_ok {
        return Ok(PlannedWrite::Unchanged);
    }

    let mut rendered = raw.to_string();
    if !provider_ok {
        let block = codex_fylgia_block(port);
        let desired_url_clone = desired_base_url.clone();
        rendered = upsert_toml_section(
            &rendered,
            path,
            "[model_providers.fylgia]",
            &block,
            |t| {
                t.get("model_providers")
                    .and_then(|v| v.as_table())
                    .and_then(|mp| mp.get("fylgia"))
                    .is_some()
            },
            |t| {
                let mp = t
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
                    toml::Value::String(desired_url_clone),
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
                Ok(())
            },
        )?;
    }

    if !mcp_ok {
        rendered = upsert_mcp_servers_toml_section(&rendered, path)?;
    }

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
        Harness::Pi | Harness::Omp => plan_pi_json(existing, target_path, port, proxy_token),
        Harness::ClaudeCode => plan_claude_code_json(existing, target_path, port, proxy_token),
        Harness::Opencode | Harness::Kilo => {
            plan_opencode_json(existing, target_path, port, proxy_token)
        }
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
        h if is_mcp_only_harness(h) => {
            bail!("{} is an MCP-only harness", harness.as_str())
        }
        _ => unreachable!(),
    }
}

fn render_simple_unified_diff(path: &Path, before: &str, after: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let p = path.display();
    let _ = writeln!(out, "--- a/{p}");
    let _ = writeln!(out, "+++ b/{p}");
    let old_lines: Vec<&str> = before.lines().collect();
    let new_lines: Vec<&str> = after.lines().collect();
    let max_len = old_lines.len().max(new_lines.len());
    let mut i = 0;
    while i < max_len {
        let old_l = old_lines.get(i).copied();
        let new_l = new_lines.get(i).copied();
        if old_l == new_l {
            if let Some(l) = old_l {
                let _ = writeln!(out, " {l}");
            }
        } else {
            if let Some(l) = old_l {
                let _ = writeln!(out, "-{l}");
            }
            if let Some(l) = new_l {
                let _ = writeln!(out, "+{l}");
            }
        }
        i += 1;
    }
    out
}

fn probe_http_get_status(
    addr: std::net::SocketAddr,
    path: &str,
    bearer_token: Option<&str>,
) -> Result<u16> {
    use std::io::{Read, Write};
    let timeout = std::time::Duration::from_secs(3);
    let mut stream = std::net::TcpStream::connect_timeout(&addr, timeout)
        .with_context(|| format!("failed to connect to {addr}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let auth_header = bearer_token
        .map(|t| format!("Authorization: Bearer {t}\r\n"))
        .unwrap_or_default();
    let req =
        format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{auth_header}Connection: close\r\n\r\n");
    stream.write_all(req.as_bytes())?;
    let mut buf = [0u8; 512];
    let n = stream.read(&mut buf)?;
    let head = String::from_utf8_lossy(&buf[..n]);
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| anyhow!("invalid HTTP response from {addr}{path}"))?;
    Ok(status)
}

/// Probe `http://127.0.0.1:<port>/v1/models` and `/.well-known/fylgia.json` to verify that
/// the Fylgia loopback proxy is running and accepts the resolved proxy token.
pub fn verify_loopback_proxy(port: u16, token: &str) -> ProxyVerifyReport {
    let addr_str = format!("127.0.0.1:{port}");
    let addr: std::net::SocketAddr = match addr_str.parse() {
        Ok(a) => a,
        Err(e) => {
            return ProxyVerifyReport {
                addr: addr_str,
                models_status: None,
                discovery_status: None,
                ok: false,
                detail: format!("invalid loopback address: {e}"),
            }
        }
    };
    let discovery_status = probe_http_get_status(addr, "/.well-known/fylgia.json", None).ok();
    match probe_http_get_status(addr, "/v1/models", Some(token)) {
        Ok(200) => ProxyVerifyReport {
            addr: addr_str,
            models_status: Some(200),
            discovery_status,
            ok: true,
            detail: "Fylgia loopback proxy is reachable and accepted the proxy token".to_string(),
        },
        Ok(401) => ProxyVerifyReport {
            addr: addr_str,
            models_status: Some(401),
            discovery_status,
            ok: false,
            detail: "Proxy reachable but rejected proxy token (HTTP 401). Check ~/.config/fylgia/proxy.token or FYLGIA_PROXY_API_KEY.".to_string(),
        },
        Ok(code) => ProxyVerifyReport {
            addr: addr_str,
            models_status: Some(code),
            discovery_status,
            ok: false,
            detail: format!("Proxy returned unexpected HTTP {code} for /v1/models"),
        },
        Err(e) => ProxyVerifyReport {
            addr: addr_str,
            models_status: None,
            discovery_status,
            ok: false,
            detail: format!("Could not reach Fylgia proxy ({e}). Is `fylgia serve` running?"),
        },
    }
}

fn restore_from_backup(
    target_path: &Path,
    dry_run: bool,
    collect_diff: bool,
    diffs: &mut Vec<WireDiff>,
) -> WireOutcome {
    let backup_path = backup_path_for(target_path);
    if !backup_path.exists() {
        return WireOutcome::NoBackup;
    }
    let backup_content = match std::fs::read_to_string(&backup_path) {
        Ok(s) => s,
        Err(e) => {
            return WireOutcome::Failed {
                error: format!("failed to read backup '{}': {e}", backup_path.display()),
            };
        }
    };
    if collect_diff {
        let current = std::fs::read_to_string(target_path).unwrap_or_default();
        diffs.push(WireDiff {
            path: target_path.to_path_buf(),
            unified_diff: render_simple_unified_diff(target_path, &current, &backup_content),
        });
    }
    if dry_run {
        return WireOutcome::DryRunUpdate { backup_path };
    }
    let backup_is_secret = {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::metadata(&backup_path)
                .map(|m| (m.permissions().mode() & 0o077) == 0)
                .unwrap_or(true)
        }
        #[cfg(not(unix))]
        {
            true
        }
    };
    if let Err(e) = write_config_file(target_path, &backup_content, backup_is_secret) {
        return WireOutcome::Failed {
            error: format!("failed to restore '{}': {e}", target_path.display()),
        };
    }
    let _ = std::fs::remove_file(&backup_path);
    WireOutcome::Restored { backup_path }
}

fn apply_planned_write(
    target_path: &Path,
    existing_content: Option<&str>,
    exists: bool,
    planned: PlannedWrite,
    dry_run: bool,
    collect_diff: bool,
    diffs: &mut Vec<WireDiff>,
) -> WireOutcome {
    match planned {
        PlannedWrite::Unchanged => WireOutcome::AlreadyWired,
        PlannedWrite::ManualSnippet(snippet) => WireOutcome::ManualSnippet { snippet },
        PlannedWrite::Write {
            content,
            contains_secret,
        } => {
            if collect_diff {
                let before = existing_content.unwrap_or("");
                diffs.push(WireDiff {
                    path: target_path.to_path_buf(),
                    unified_diff: render_simple_unified_diff(target_path, before, &content),
                });
            }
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

    let effective_dry_run = args.dry_run || args.diff;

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
                .binary_names
                .iter()
                .any(|bin| find_binary_in_path(bin, path_env));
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
            dry_run: effective_dry_run,
            aborted: false,
            entries: Vec::new(),
            mcp_entries: Vec::new(),
            diffs: Vec::new(),
        });
    }

    if args.unwire {
        let mut entries = Vec::with_capacity(targets.len());
        let mut mcp_entries = Vec::new();
        let mut diffs = Vec::new();
        let mut restored_paths = HashSet::new();

        for target in targets {
            if is_mcp_only_harness(target.harness) {
                let mcp_path = mcp_target_path(target.harness, home_dir)
                    .unwrap_or_else(|| target.target_path.clone());
                let outcome = if restored_paths.insert(mcp_path.clone()) {
                    restore_from_backup(&mcp_path, effective_dry_run, args.diff, &mut diffs)
                } else {
                    WireOutcome::NoBackup
                };
                mcp_entries.push(WireEntry {
                    harness: target.harness,
                    target_path: mcp_path,
                    outcome,
                });
                continue;
            }
            let outcome = if target.harness == Harness::Cline {
                WireOutcome::NoBackup
            } else if restored_paths.insert(target.target_path.clone()) {
                restore_from_backup(
                    &target.target_path,
                    effective_dry_run,
                    args.diff,
                    &mut diffs,
                )
            } else {
                WireOutcome::NoBackup
            };
            entries.push(WireEntry {
                harness: target.harness,
                target_path: target.target_path.clone(),
                outcome,
            });
            if let Some(mcp_path) = mcp_target_path(target.harness, home_dir) {
                if mcp_path != target.target_path && restored_paths.insert(mcp_path.clone()) {
                    let mcp_outcome =
                        restore_from_backup(&mcp_path, effective_dry_run, args.diff, &mut diffs);
                    mcp_entries.push(WireEntry {
                        harness: target.harness,
                        target_path: mcp_path,
                        outcome: mcp_outcome,
                    });
                }
            }
        }

        return Ok(WireReport {
            port: args.port,
            dry_run: effective_dry_run,
            aborted: false,
            entries,
            mcp_entries,
            diffs,
        });
    }

    let proxy_token = if args.use_env_token {
        "${FYLGIA_PROXY_API_KEY}".to_string()
    } else if targets.iter().any(|t| !is_mcp_only_harness(t.harness)) {
        resolve_proxy_token_for_wire(home_dir, &env)?.0
    } else {
        String::new()
    };

    let interactive = is_tty && !args.yes && !effective_dry_run;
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
                dry_run: effective_dry_run,
                aborted: true,
                entries: Vec::new(),
                mcp_entries: Vec::new(),
                diffs: Vec::new(),
            });
        }
    }

    let mut entries = Vec::with_capacity(targets.len());
    let mut mcp_entries = Vec::new();
    let mut diffs = Vec::new();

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
                Harness::Amp => plan_mcp_servers_json_with_key(
                    mcp_existing.as_deref(),
                    &mcp_path,
                    "amp.mcpServers",
                ),
                _ => plan_mcp_servers_json(mcp_existing.as_deref(), &mcp_path),
            };
            let mcp_outcome = match planned_res {
                Ok(planned) => apply_planned_write(
                    &mcp_path,
                    mcp_existing.as_deref(),
                    mcp_exists,
                    planned,
                    effective_dry_run,
                    args.diff,
                    &mut diffs,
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
            Ok(mut planned) => {
                if args.use_env_token {
                    if let PlannedWrite::Write {
                        ref mut contains_secret,
                        ..
                    } = planned
                    {
                        *contains_secret = false;
                    }
                }
                apply_planned_write(
                    &target.target_path,
                    existing_content.as_deref(),
                    exists,
                    planned,
                    effective_dry_run,
                    args.diff,
                    &mut diffs,
                )
            }
            Err(e) => WireOutcome::Failed {
                error: e.to_string(),
            },
        };

        if matches!(
            target.harness,
            Harness::Opencode | Harness::Kilo | Harness::Codex
        ) {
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
                    effective_dry_run,
                    args.diff,
                    &mut diffs,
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
        dry_run: effective_dry_run,
        aborted: false,
        entries,
        mcp_entries,
        diffs,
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
        let checked: Vec<&str> = SURVEY_HARNESSES.iter().map(Harness::as_str).collect();
        let _ = writeln!(
            out,
            "No supported AI coding harnesses detected (checked {}).",
            checked.join(", ")
        );
        return out;
    }

    let mut snippets = Vec::new();
    let mut needs_env_note = Vec::new();
    let mut needs_cursor_enable_note = false;
    let mut needs_qwen_openai_note = false;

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
            WireOutcome::Restored { backup_path } => {
                let _ = writeln!(
                    out,
                    "[unwired] {name} -> {target} (restored from {})",
                    backup_path.display()
                );
            }
            WireOutcome::NoBackup => {
                let _ = writeln!(
                    out,
                    "[skip] {name} -> {target} (no .fylgia.bak backup found)"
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
                if entry.harness == Harness::Qwen {
                    needs_qwen_openai_note = true;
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
                if entry.harness == Harness::Qwen {
                    needs_qwen_openai_note = true;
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
            WireOutcome::Restored { backup_path } => {
                let _ = writeln!(
                    out,
                    "[unwired] {name} (mcp) -> {target} (restored from {})",
                    backup_path.display()
                );
            }
            WireOutcome::NoBackup => {
                let _ = writeln!(
                    out,
                    "[skip] {name} (mcp) -> {target} (no .fylgia.bak backup found)"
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

    if needs_qwen_openai_note {
        let _ = writeln!(
            out,
            "\nNote: for qwen OpenAI-compatible proxy routing, set OPENAI_BASE_URL=http://127.0.0.1:{}/v1 and OPENAI_API_KEY=$FYLGIA_PROXY_API_KEY.",
            report.port
        );
    }

    for snippet in snippets {
        let _ = writeln!(out, "\n{snippet}");
    }

    for d in &report.diffs {
        let _ = writeln!(out, "\n{}", d.unified_diff.trim_end());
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

    if args.verify {
        let (tok, _) = resolve_proxy_token_for_wire(&home_dir, &|k| std::env::var(k).ok())?;
        let probe = verify_loopback_proxy(args.port, &tok);
        if probe.ok {
            println!(
                "[verify] OK http://{} (/v1/models=200, discovery={})",
                probe.addr,
                probe
                    .discovery_status
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "n/a".to_string())
            );
        } else {
            bail!("[verify] FAILED http://{}: {}", probe.addr, probe.detail);
        }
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
                ..WireArgs::default()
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
                ..WireArgs::default()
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
            ..WireArgs::default()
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
            ..WireArgs::default()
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
            ..WireArgs::default()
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
            ..WireArgs::default()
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
            ..WireArgs::default()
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
            ..WireArgs::default()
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
            ..WireArgs::default()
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
            ..WireArgs::default()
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
            ..WireArgs::default()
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
            ..WireArgs::default()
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

    #[test]
    fn test_wire_cli_parsing_all_aliases_and_roster() {
        let aliased = Cli::try_parse_from([
            "fylgia",
            "wire",
            "--only",
            "claude,cursor,antigravity-cli,kiro-cli",
        ])
        .unwrap();
        assert_eq!(
            aliased.command,
            Some(Command::Wire(WireArgs {
                dry_run: false,
                yes: false,
                port: 11435,
                only: vec![
                    Harness::ClaudeCode,
                    Harness::CursorAgent,
                    Harness::Agy,
                    Harness::Kiro,
                ],
                ..WireArgs::default()
            }))
        );

        let all_names = [
            "pi",
            "omp",
            "claude-code",
            "opencode",
            "kilo",
            "codex",
            "hermes",
            "goose",
            "openclaw",
            "cline",
            "agy",
            "grok",
            "cursor-agent",
            "gemini",
            "copilot",
            "devin",
            "droid",
            "kimi",
            "qodercli",
            "qwen",
            "mastracode",
            "letta",
            "kiro",
            "amp",
            "maki",
            "muse",
        ];
        assert_eq!(all_names.len(), 26);
        for name in all_names {
            let parsed = Cli::try_parse_from(["fylgia", "wire", "--only", name]).unwrap();
            let Some(Command::Wire(w)) = parsed.command else {
                panic!("expected wire command for {name}");
            };
            assert_eq!(w.only.len(), 1);
            assert_eq!(w.only[0].as_str(), name);
        }
    }

    #[test]
    fn test_detect_installed_harnesses_new_herdr_roster_and_ignores_uninstalled() {
        let root = make_temp_dir("detect-herdr");

        // 1. Detect each new harness individually via mock binary in PATH, ensuring uninstalled ones are ignored
        let bin_cases: &[(&str, Harness, &str)] = &[
            ("omp", Harness::Omp, ".omp/agent/models.json"),
            ("gemini", Harness::Gemini, ".gemini/settings.json"),
            ("copilot", Harness::Copilot, ".copilot/mcp-config.json"),
            ("devin", Harness::Devin, ".config/devin/mcp.json"),
            ("droid", Harness::Droid, ".factory/mcp.json"),
            ("kimi", Harness::Kimi, ".kimi-code/mcp.json"),
            ("kilo", Harness::Kilo, ".config/kilo/kilo.json"),
            ("qodercli", Harness::Qodercli, ".qoder/mcp.json"),
            ("qwen", Harness::Qwen, ".qwen/settings.json"),
            ("mastracode", Harness::Mastracode, ".mastracode/mcp.json"),
            ("letta", Harness::Letta, ".letta/settings.json"),
            ("kiro", Harness::Kiro, ".kiro/settings/mcp.json"),
            ("kiro-cli", Harness::Kiro, ".kiro/settings/mcp.json"),
            ("amp", Harness::Amp, ".config/amp/settings.json"),
            ("maki", Harness::Maki, ".config/maki/mcp.json"),
            ("muse", Harness::Muse, ".config/muse/mcp.json"),
            ("antigravity-cli", Harness::Agy, ".agy/mcp.json"),
            ("openclaw", Harness::Openclaw, ".openclaw/openclaw.json"),
        ];

        for (idx, (bin_name, expected_harness, expected_rel_target)) in bin_cases.iter().enumerate()
        {
            let home = root.join(format!("home-bin-{idx}"));
            let bin_dir = root.join(format!("bin-{idx}"));
            std::fs::create_dir_all(&home).unwrap();
            create_mock_bin(&bin_dir, bin_name);

            let detected = detect_installed_harnesses(&home, Some(&bin_dir.to_string_lossy()));
            assert_eq!(
                detected.len(),
                1,
                "expected exactly 1 harness for binary {bin_name}, got {detected:?}"
            );
            assert_eq!(detected[0].harness, *expected_harness);
            assert!(detected[0].binary_found);
            assert!(!detected[0].config_dir_exists);
            assert_eq!(detected[0].target_path, home.join(expected_rel_target));
        }

        // 2. Detect each harness individually via its home config dir, ignoring uninstalled ones
        let dir_cases: &[(&str, Harness, &str)] = &[
            (".omp/agent", Harness::Omp, ".omp/agent/models.json"),
            (".gemini", Harness::Gemini, ".gemini/settings.json"),
            (".copilot", Harness::Copilot, ".copilot/mcp-config.json"),
            (".config/devin", Harness::Devin, ".config/devin/mcp.json"),
            (".factory", Harness::Droid, ".factory/mcp.json"),
            (".kimi-code", Harness::Kimi, ".kimi-code/mcp.json"),
            (".kimi", Harness::Kimi, ".kimi/mcp.json"),
            (".config/kilo", Harness::Kilo, ".config/kilo/kilo.json"),
            (".qoder", Harness::Qodercli, ".qoder/mcp.json"),
            (".qwen", Harness::Qwen, ".qwen/settings.json"),
            (".mastracode", Harness::Mastracode, ".mastracode/mcp.json"),
            (".letta", Harness::Letta, ".letta/settings.json"),
            (".kiro", Harness::Kiro, ".kiro/settings/mcp.json"),
            (".config/amp", Harness::Amp, ".config/amp/settings.json"),
            (".config/maki", Harness::Maki, ".config/maki/mcp.json"),
            (".config/muse", Harness::Muse, ".config/muse/mcp.json"),
            (".openclaw", Harness::Openclaw, ".openclaw/openclaw.json"),
            (".cline", Harness::Cline, "VS Code Cline Provider Settings"),
        ];

        for (idx, (dir_rel, expected_harness, expected_rel_target)) in dir_cases.iter().enumerate()
        {
            let home = root.join(format!("home-dir-{idx}"));
            std::fs::create_dir_all(home.join(dir_rel)).unwrap();

            let detected = detect_installed_harnesses(&home, None);
            assert_eq!(
                detected.len(),
                1,
                "expected exactly 1 harness for dir {dir_rel}, got {detected:?}"
            );
            assert_eq!(detected[0].harness, *expected_harness);
            assert!(!detected[0].binary_found);
            assert!(detected[0].config_dir_exists);
            assert_eq!(
                detected[0].target_path,
                if *expected_harness == Harness::Cline {
                    PathBuf::from(*expected_rel_target)
                } else {
                    home.join(expected_rel_target)
                }
            );
        }

        // 3. Verify ~/.gemini/config detects agy alongside gemini
        let home_gemini_cfg = root.join("home-gemini-cfg");
        std::fs::create_dir_all(home_gemini_cfg.join(".gemini/config")).unwrap();
        let detected_gem = detect_installed_harnesses(&home_gemini_cfg, None);
        let gem_ids: Vec<Harness> = detected_gem.iter().map(|d| d.harness).collect();
        assert_eq!(gem_ids, vec![Harness::Agy, Harness::Gemini]);

        // 4. Verify kilo picks opencode.json when present and kilo.json is absent
        let home_kilo_oc = root.join("home-kilo-oc");
        std::fs::create_dir_all(home_kilo_oc.join(".config/kilo")).unwrap();
        std::fs::write(home_kilo_oc.join(".config/kilo/opencode.json"), "{}\n").unwrap();
        let detected_kilo = detect_installed_harnesses(&home_kilo_oc, None);
        assert_eq!(detected_kilo.len(), 1);
        assert_eq!(detected_kilo[0].harness, Harness::Kilo);
        assert_eq!(
            detected_kilo[0].target_path,
            home_kilo_oc.join(".config/kilo/opencode.json")
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_wire_codex_dual_proxy_and_mcp_idempotent() {
        let root = make_temp_dir("codex-dual");
        let home = root.join("home");
        let token = "fylgia_local_codex0123456789abcdef01234567";
        seed_proxy_token(&home, token);

        // Existing codex config that already has [model_providers.fylgia] (upgrade case) + user config
        let codex_path = home.join(".codex/config.toml");
        std::fs::create_dir_all(codex_path.parent().unwrap()).unwrap();
        let codex_orig = "model = \"o3\"\n\n\
            [model_providers.fylgia]\n\
            name = \"Fylgia Sidecar\"\n\
            base_url = \"http://127.0.0.1:11435/v1\"\n\
            env_key = \"FYLGIA_PROXY_API_KEY\"\n\
            wire_api = \"responses\"\n\n\
            [mcp_servers.docs]\n\
            command = \"docs-mcp\"\n";
        std::fs::write(&codex_path, codex_orig).unwrap();

        let args = WireArgs {
            dry_run: false,
            yes: true,
            port: 11435,
            only: Vec::new(),
            ..WireArgs::default()
        };
        let mut in1 = std::io::Cursor::new(Vec::<u8>::new());
        let mut out1 = Vec::new();
        let first =
            execute_wire_with(&args, &home, None, false, |_| None, &mut in1, &mut out1).unwrap();

        assert_eq!(first.entries.len(), 1);
        assert_eq!(first.mcp_entries.len(), 1);
        assert!(matches!(
            first.entries[0].outcome,
            WireOutcome::Updated { .. }
        ));
        assert!(matches!(
            first.mcp_entries[0].outcome,
            WireOutcome::Updated { .. }
        ));

        let codex_raw = std::fs::read_to_string(&codex_path).unwrap();
        let parsed: toml::Table = toml::from_str(&codex_raw).unwrap();
        assert_eq!(parsed["model"].as_str(), Some("o3"));
        assert_eq!(
            parsed["model_providers"]["fylgia"]["base_url"].as_str(),
            Some("http://127.0.0.1:11435/v1")
        );
        assert_eq!(
            parsed["mcp_servers"]["docs"]["command"].as_str(),
            Some("docs-mcp")
        );
        assert_eq!(
            parsed["mcp_servers"]["fylgia"]["command"].as_str(),
            Some("fylgia")
        );
        assert_eq!(
            parsed["mcp_servers"]["fylgia"]["args"].as_array().unwrap(),
            &vec![toml::Value::String("mcp-server".to_string())]
        );
        assert_eq!(
            std::fs::read_to_string(backup_path_for(&codex_path)).unwrap(),
            codex_orig
        );

        // Second run must be idempotent
        let mut in2 = std::io::Cursor::new(Vec::<u8>::new());
        let mut out2 = Vec::new();
        let second =
            execute_wire_with(&args, &home, None, false, |_| None, &mut in2, &mut out2).unwrap();
        assert!(matches!(
            second.entries[0].outcome,
            WireOutcome::AlreadyWired
        ));
        assert!(matches!(
            second.mcp_entries[0].outcome,
            WireOutcome::AlreadyWired
        ));
        assert_eq!(std::fs::read_to_string(&codex_path).unwrap(), codex_raw);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_wire_new_herdr_harnesses_non_destructive_json_merge() {
        let root = make_temp_dir("herdr-merge");
        let home = root.join("home");
        let token = "fylgia_local_herdr0123456789abcdef01234567";
        seed_proxy_token(&home, token);

        // 1. Seed omp (dual proxy + MCP)
        let omp_models = home.join(".omp/agent/models.json");
        let omp_mcp = home.join(".omp/agent/mcp.json");
        std::fs::create_dir_all(omp_models.parent().unwrap()).unwrap();
        let omp_models_orig = r#"{
  "defaultProvider": "openai",
  "providers": { "openai": { "apiKey": "sk-omp" } }
}
"#;
        let omp_mcp_orig = r#"{
  "mcpServers": { "fs": { "command": "npx", "args": ["fs"] } }
}
"#;
        std::fs::write(&omp_models, omp_models_orig).unwrap();
        std::fs::write(&omp_mcp, omp_mcp_orig).unwrap();

        // 2. Seed kilo (dual OpenCode-compatible proxy + MCP)
        let kilo_path = home.join(".config/kilo/kilo.json");
        std::fs::create_dir_all(kilo_path.parent().unwrap()).unwrap();
        let kilo_orig = r#"{
  "theme": "nord",
  "provider": { "anthropic": { "options": { "apiKey": "sk-kilo" } } },
  "mcp": { "existing": { "type": "local", "command": ["echo"] } }
}
"#;
        std::fs::write(&kilo_path, kilo_orig).unwrap();

        // 3. Seed amp (uses "amp.mcpServers")
        let amp_path = home.join(".config/amp/settings.json");
        std::fs::create_dir_all(amp_path.parent().unwrap()).unwrap();
        let amp_orig = r#"{
  "amp.tab.enabled": true,
  "amp.mcpServers": {
    "playwright": { "command": "npx", "args": ["@playwright/mcp"] }
  }
}
"#;
        std::fs::write(&amp_path, amp_orig).unwrap();

        // 4. Seed all remaining standard mcpServers harnesses
        let standard_mcp_targets: &[(Harness, &str)] = &[
            (Harness::Copilot, ".copilot/mcp-config.json"),
            (Harness::Gemini, ".gemini/settings.json"),
            (Harness::Droid, ".factory/mcp.json"),
            (Harness::Kiro, ".kiro/settings/mcp.json"),
            (Harness::Letta, ".letta/settings.json"),
            (Harness::Qwen, ".qwen/settings.json"),
            (Harness::Kimi, ".kimi-code/mcp.json"),
            (Harness::Devin, ".config/devin/mcp.json"),
            (Harness::Qodercli, ".qoder/mcp.json"),
            (Harness::Mastracode, ".mastracode/mcp.json"),
            (Harness::Maki, ".config/maki/mcp.json"),
            (Harness::Muse, ".config/muse/mcp.json"),
        ];

        let mut orig_contents = Vec::new();
        for (h, rel) in standard_mcp_targets {
            let p = home.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            let orig = format!(
                "{{\n  \"customFlag\": \"{}\",\n  \"mcpServers\": {{\n    \"existing\": {{ \"command\": \"existing-mcp\", \"args\": [] }}\n  }}\n}}\n",
                h.as_str()
            );
            std::fs::write(&p, &orig).unwrap();
            orig_contents.push((*h, p, orig));
        }

        // Dry run first -> zero writes
        let dry_args = WireArgs {
            dry_run: true,
            yes: true,
            port: 12435,
            only: Vec::new(),
            ..WireArgs::default()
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
        assert_eq!(dry_report.entries.len(), 2); // omp, kilo
        assert_eq!(dry_report.mcp_entries.len(), 15); // omp + kilo + amp + 12 standard
        assert!(!backup_path_for(&omp_models).exists());
        assert!(!backup_path_for(&kilo_path).exists());
        assert!(!backup_path_for(&amp_path).exists());
        for (_, p, orig) in &orig_contents {
            assert_eq!(&std::fs::read_to_string(p).unwrap(), orig);
            assert!(!backup_path_for(p).exists());
        }

        // Real run
        let args = WireArgs {
            dry_run: false,
            yes: true,
            port: 12435,
            only: Vec::new(),
            ..WireArgs::default()
        };
        let mut in1 = std::io::Cursor::new(Vec::<u8>::new());
        let mut out1 = Vec::new();
        let report =
            execute_wire_with(&args, &home, None, false, |_| None, &mut in1, &mut out1).unwrap();
        assert_eq!(report.entries.len(), 2);
        assert_eq!(report.mcp_entries.len(), 15);
        assert!(report
            .entries
            .iter()
            .all(|e| matches!(e.outcome, WireOutcome::Updated { .. })));
        assert!(report
            .mcp_entries
            .iter()
            .all(|e| matches!(e.outcome, WireOutcome::Updated { .. })));

        // Verify omp proxy + MCP + 0600 backups
        let omp_m: Value =
            serde_json::from_str(&std::fs::read_to_string(&omp_models).unwrap()).unwrap();
        assert_eq!(omp_m["defaultProvider"], "openai");
        assert_eq!(omp_m["providers"]["openai"]["apiKey"], "sk-omp");
        assert_eq!(
            omp_m["providers"]["fylgia"]["baseUrl"],
            "http://127.0.0.1:12435/v1"
        );
        assert_eq!(omp_m["providers"]["fylgia"]["apiKey"], token);
        let omp_mcp_v: Value =
            serde_json::from_str(&std::fs::read_to_string(&omp_mcp).unwrap()).unwrap();
        assert_eq!(omp_mcp_v["mcpServers"]["fs"]["command"], "npx");
        assert_eq!(omp_mcp_v["mcpServers"]["fylgia"]["command"], "fylgia");
        assert_eq!(
            omp_mcp_v["mcpServers"]["fylgia"]["args"],
            json!(["mcp-server"])
        );
        assert_eq!(
            std::fs::read_to_string(backup_path_for(&omp_models)).unwrap(),
            omp_models_orig
        );
        assert_eq!(
            std::fs::read_to_string(backup_path_for(&omp_mcp)).unwrap(),
            omp_mcp_orig
        );
        #[cfg(unix)]
        {
            assert_mode_0600(&omp_models);
            assert_mode_0600(&backup_path_for(&omp_models));
            assert_mode_0600(&backup_path_for(&omp_mcp));
        }

        // Verify kilo dual OpenCode-compatible merge + 0600
        let kilo_v: Value =
            serde_json::from_str(&std::fs::read_to_string(&kilo_path).unwrap()).unwrap();
        assert_eq!(kilo_v["theme"], "nord");
        assert_eq!(
            kilo_v["provider"]["anthropic"]["options"]["apiKey"],
            "sk-kilo"
        );
        assert_eq!(
            kilo_v["provider"]["fylgia"]["options"]["baseURL"],
            "http://127.0.0.1:12435/v1"
        );
        assert_eq!(kilo_v["provider"]["fylgia"]["options"]["apiKey"], token);
        assert_eq!(kilo_v["mcp"]["existing"]["type"], "local");
        assert_eq!(kilo_v["mcp"]["fylgia"]["type"], "local");
        assert_eq!(
            kilo_v["mcp"]["fylgia"]["command"],
            json!(["fylgia", "mcp-server"])
        );
        assert_eq!(
            std::fs::read_to_string(backup_path_for(&kilo_path)).unwrap(),
            kilo_orig
        );
        #[cfg(unix)]
        {
            assert_mode_0600(&kilo_path);
            assert_mode_0600(&backup_path_for(&kilo_path));
        }

        // Verify amp ("amp.mcpServers")
        let amp_v: Value =
            serde_json::from_str(&std::fs::read_to_string(&amp_path).unwrap()).unwrap();
        assert_eq!(amp_v["amp.tab.enabled"], true);
        assert_eq!(amp_v["amp.mcpServers"]["playwright"]["command"], "npx");
        assert_eq!(amp_v["amp.mcpServers"]["fylgia"]["command"], "fylgia");
        assert_eq!(
            amp_v["amp.mcpServers"]["fylgia"]["args"],
            json!(["mcp-server"])
        );
        assert!(amp_v.get("mcpServers").is_none());
        assert_eq!(
            std::fs::read_to_string(backup_path_for(&amp_path)).unwrap(),
            amp_orig
        );

        // Verify all 12 standard mcpServers harnesses
        for (h, p, orig) in &orig_contents {
            let v: Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
            assert_eq!(v["customFlag"], h.as_str());
            assert_eq!(v["mcpServers"]["existing"]["command"], "existing-mcp");
            assert_eq!(v["mcpServers"]["fylgia"]["command"], "fylgia");
            assert_eq!(v["mcpServers"]["fylgia"]["args"], json!(["mcp-server"]));
            assert_eq!(&std::fs::read_to_string(backup_path_for(p)).unwrap(), orig);
        }

        // Verify qwen note in report
        let summary = format_wire_report(&report);
        assert!(summary.contains("OPENAI_BASE_URL=http://127.0.0.1:12435/v1"));

        // Idempotent rerun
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

        // Also verify kimi fallback (~/.kimi/mcp.json when ~/.kimi exists and ~/.kimi-code does not)
        let home_kimi = root.join("home-kimi");
        let kimi_alt = home_kimi.join(".kimi/mcp.json");
        std::fs::create_dir_all(kimi_alt.parent().unwrap()).unwrap();
        let kimi_alt_orig = "{\"mcpServers\":{\"other\":{\"command\":\"x\"}}}\n";
        std::fs::write(&kimi_alt, kimi_alt_orig).unwrap();
        let mut in_k = std::io::Cursor::new(Vec::<u8>::new());
        let mut out_k = Vec::new();
        let rep_k = execute_wire_with(
            &args,
            &home_kimi,
            None,
            false,
            |_| None,
            &mut in_k,
            &mut out_k,
        )
        .unwrap();
        assert_eq!(rep_k.mcp_entries.len(), 1);
        assert_eq!(rep_k.mcp_entries[0].harness, Harness::Kimi);
        assert_eq!(rep_k.mcp_entries[0].target_path, kimi_alt);
        let kimi_v: Value =
            serde_json::from_str(&std::fs::read_to_string(&kimi_alt).unwrap()).unwrap();
        assert_eq!(kimi_v["mcpServers"]["other"]["command"], "x");
        assert_eq!(kimi_v["mcpServers"]["fylgia"]["command"], "fylgia");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_sprint4_wire_diff_use_env_token_unwire_and_live_verify() {
        let root = make_temp_dir("sprint4-reversible");
        let home = root.join("home");
        let token = "fylgia_local_sprint4_tok_1234567890";
        seed_proxy_token(&home, token);

        // Seed existing Claude settings & MCP files
        let claude_settings = home.join(".claude/settings.json");
        std::fs::create_dir_all(claude_settings.parent().unwrap()).unwrap();
        let orig_settings = "{\"theme\":\"dark\"}\n";
        std::fs::write(&claude_settings, orig_settings).unwrap();

        let claude_mcp = home.join(".claude.json");
        let orig_mcp = "{\"mcpServers\":{\"existing\":{\"command\":\"x\"}}}\n";
        std::fs::write(&claude_mcp, orig_mcp).unwrap();

        // 1. --diff + --use-env-token previews unified diff without modifying files
        let diff_args = WireArgs {
            diff: true,
            use_env_token: true,
            yes: true,
            port: 11435,
            only: vec![Harness::ClaudeCode],
            ..WireArgs::default()
        };
        let mut inp = std::io::Cursor::new(Vec::<u8>::new());
        let mut out = Vec::new();
        let diff_rep =
            execute_wire_with(&diff_args, &home, None, false, |_| None, &mut inp, &mut out)
                .unwrap();
        assert!(diff_rep.dry_run);
        assert!(!diff_rep.diffs.is_empty());
        let diff_text = format_wire_report(&diff_rep);
        assert!(diff_text.contains("--- a/"));
        assert!(diff_text.contains("+++ b/"));
        assert!(diff_text.contains("${FYLGIA_PROXY_API_KEY}"));
        assert!(!diff_text.contains(token));
        // Original files untouched
        assert_eq!(
            std::fs::read_to_string(&claude_settings).unwrap(),
            orig_settings
        );

        // 2. Wire with --use-env-token writes env var reference instead of literal token + creates backups
        let wire_args = WireArgs {
            use_env_token: true,
            yes: true,
            port: 11435,
            only: vec![Harness::ClaudeCode],
            ..WireArgs::default()
        };
        let wired = execute_wire_with(&wire_args, &home, None, false, |_| None, &mut inp, &mut out)
            .unwrap();
        assert!(matches!(
            wired.entries[0].outcome,
            WireOutcome::Updated { .. }
        ));
        let wired_content = std::fs::read_to_string(&claude_settings).unwrap();
        assert!(wired_content.contains("${FYLGIA_PROXY_API_KEY}"));
        assert!(!wired_content.contains(token));
        assert!(backup_path_for(&claude_settings).exists());
        assert!(backup_path_for(&claude_mcp).exists());

        // 3. --unwire restores exact original files and removes .fylgia.bak
        let unwire_args = WireArgs {
            unwire: true,
            yes: true,
            port: 11435,
            only: vec![Harness::ClaudeCode],
            ..WireArgs::default()
        };
        let unwired = execute_wire_with(
            &unwire_args,
            &home,
            None,
            false,
            |_| None,
            &mut inp,
            &mut out,
        )
        .unwrap();
        assert!(matches!(
            unwired.entries[0].outcome,
            WireOutcome::Restored { .. }
        ));
        assert_eq!(
            std::fs::read_to_string(&claude_settings).unwrap(),
            orig_settings
        );
        assert_eq!(std::fs::read_to_string(&claude_mcp).unwrap(), orig_mcp);
        assert!(!backup_path_for(&claude_settings).exists());
        assert!(!backup_path_for(&claude_mcp).exists());

        // 4. verify_loopback_proxy against mock TCP listener validates auth + discovery
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let expected_tok = token.to_string();
        let srv = std::thread::spawn(move || {
            use std::io::{Read, Write};
            for _ in 0..4 {
                let Ok((mut s, _)) = listener.accept() else {
                    break;
                };
                let mut buf = [0u8; 1024];
                let n = s.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let resp = if req.starts_with("GET /.well-known/fylgia.json")
                    || req.contains(&format!("Bearer {expected_tok}"))
                {
                    "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"
                } else {
                    "HTTP/1.1 401 Unauthorized\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"
                };
                let _ = s.write_all(resp.as_bytes());
            }
        });
        let ok_rep = verify_loopback_proxy(port, token);
        assert!(ok_rep.ok, "expected ok probe: {ok_rep:?}");
        assert_eq!(ok_rep.models_status, Some(200));
        assert_eq!(ok_rep.discovery_status, Some(200));

        let bad_rep = verify_loopback_proxy(port, "wrong-token");
        assert!(!bad_rep.ok);
        assert_eq!(bad_rep.models_status, Some(401));
        let _ = srv.join();

        let _ = std::fs::remove_dir_all(&root);
    }
}
