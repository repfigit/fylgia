//! CLI - Unified client and daemon command-line interface for `mycel`
//!
//! Bare `mycel` (with or without daemon flags like `--dev`, `--verbose`, etc.)
//! starts the runtime daemon for 100% backwards compatibility. `mycel serve`
//! is an explicit alias for starting the daemon. Client subcommands talk to
//! a running daemon over its Unix domain socket using token authentication.

use anyhow::{anyhow, bail, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;

use crate::ipc::{token_path_for_socket, IpcRequest, IpcResponse, LlmProvider};
use crate::mcp::McpGateway;
use crate::memory::{MemoryScope, MemoryService};
use crate::policy::SpendApprovalChoice;
use crate::service::{self, format_action_report, format_status_report, ServiceManagerKind};

const DEFAULT_CONFIG_PATH: &str = "/etc/mycel/config.toml";
const DEFAULT_DEV_SOCKET: &str = "/tmp/mycel-dev.sock";
const DEFAULT_PROD_SOCKET: &str = "/run/mycel/runtime.sock";
const IPC_TIMEOUT: Duration = Duration::from_secs(120);

const BANNER: &str = r#"
    ███╗   ███╗██╗   ██╗ ██████╗███████╗██╗
    ████╗ ████║╚██╗ ██╔╝██╔════╝██╔════╝██║
    ██╔████╔██║ ╚████╔╝ ██║     █████╗  ██║
    ██║╚██╔╝██║  ╚██╔╝  ██║     ██╔══╝  ██║
    ██║ ╚═╝ ██║   ██║   ╚██████╗███████╗███████╗
    ╚═╝     ╚═╝   ╚═╝    ╚═════╝╚══════╝╚══════╝

    The intelligent network beneath everything.
"#;

/// Top-level CLI parser for `mycel`.
#[derive(Parser, Debug, PartialEq)]
#[command(name = "mycel")]
#[command(about = "Mycel OS Runtime - The intelligent network beneath everything")]
#[command(version)]
pub struct Cli {
    /// Unix domain socket path override for client subcommands
    #[arg(long, global = true, value_name = "PATH")]
    pub socket: Option<String>,

    #[command(flatten)]
    pub serve: ServeArgs,

    #[command(subcommand)]
    pub command: Option<Command>,
}

/// Daemon startup flags (accepted on bare `mycel` and `mycel serve`).
#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct ServeArgs {
    /// Configuration file path [default: /etc/mycel/config.toml]
    #[arg(short, long, value_name = "PATH")]
    pub config: Option<String>,

    /// Run in development mode (no root required)
    #[arg(long)]
    pub dev: bool,

    /// Verbose logging
    #[arg(short, long)]
    pub verbose: bool,

    /// Skip loading the local LLM (cloud-only mode)
    #[arg(long)]
    pub no_local_llm: bool,

    /// Skip collective network connection (local-only mode)
    #[arg(long)]
    pub no_collective: bool,

    /// Run as daemon (no interactive CLI)
    #[arg(long)]
    pub daemon: bool,
}

/// Resolved daemon configuration flags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DaemonArgs {
    pub config: String,
    pub dev: bool,
    pub verbose: bool,
    pub no_local_llm: bool,
    pub no_collective: bool,
    pub daemon: bool,
}

impl ServeArgs {
    /// Merge top-level and `serve` subcommand flags into concrete daemon arguments.
    pub fn resolve(top: &ServeArgs, sub: Option<&ServeArgs>) -> DaemonArgs {
        let sub_config = sub.and_then(|s| s.config.as_ref());
        let config = sub_config
            .or(top.config.as_ref())
            .cloned()
            .unwrap_or_else(|| DEFAULT_CONFIG_PATH.to_string());

        DaemonArgs {
            config,
            dev: top.dev || sub.is_some_and(|s| s.dev),
            verbose: top.verbose || sub.is_some_and(|s| s.verbose),
            no_local_llm: top.no_local_llm || sub.is_some_and(|s| s.no_local_llm),
            no_collective: top.no_collective || sub.is_some_and(|s| s.no_collective),
            daemon: top.daemon || sub.is_some_and(|s| s.daemon),
        }
    }
}

/// Subcommands supported by `mycel`.
#[derive(Subcommand, Debug, PartialEq)]
pub enum Command {
    /// Start the Mycel runtime daemon (same as bare `mycel`)
    Serve(ServeArgs),
    /// Show runtime status
    Status,
    /// Show spend governance report
    Report,
    /// Approve or deny a pending spend governance request
    ApproveSpend {
        /// Pending approval ID
        id: String,
        /// Approval decision
        #[arg(value_enum)]
        choice: SpendDecision,
        /// USD bump amount when choice is `bump`
        #[arg(long, default_value_t = 5.0)]
        usd: f64,
    },
    /// List available LLM providers
    Providers,
    /// Manage LLM provider selection
    Provider(ProviderArgs),
    /// Mesh network commands
    Mesh {
        #[command(subcommand)]
        action: MeshCommand,
    },
    /// Collective network commands
    Collective {
        #[command(subcommand)]
        action: CollectiveCommand,
    },
    /// Zero-config onboarding: detect API keys and generate ~/.config/mycel/config.toml
    Up(UpArgs),
    /// Print loopback OpenAI-compatible proxy setup snippet for an agent harness
    Init {
        /// Target agent harness
        #[arg(long, value_enum)]
        harness: Harness,
    },
    /// Run a single-shot query against the running daemon
    Run {
        /// Prompt text (prefix with @local or @cloud to force a provider)
        #[arg(required = true, num_args = 1..)]
        prompt: Vec<String>,
    },
    /// Interactive chat REPL connected to the running daemon
    Chat,
    /// Local memory store commands
    Memory(MemoryArgs),
    /// Run the local MCP JSON-RPC 2.0 stdio gateway
    McpServer(McpServerArgs),
    /// Manage native OS service installation (systemd, runit, launchd, Windows)
    Service(ServiceArgs),
    /// Inspect and verify signed organization policy bundles
    Policy(PolicyArgs),
}

#[derive(Args, Debug, PartialEq)]
pub struct UpArgs {
    /// Target configuration file path [default: ~/.config/mycel/config.toml]
    #[arg(short, long, value_name = "PATH")]
    pub config: Option<PathBuf>,

    /// Loopback proxy listen port [default: 11435]
    #[arg(long, default_value_t = 11435)]
    pub port: u16,

    /// Daily soft spend target in USD [default: 5.00]
    #[arg(long, default_value_t = 5.0)]
    pub daily_target: f64,

    /// Preview detected providers and generated config without writing files
    #[arg(long)]
    pub dry_run: bool,
}

#[derive(Args, Debug, PartialEq, Eq)]
pub struct PolicyArgs {
    #[command(subcommand)]
    pub action: PolicyCommand,
}

#[derive(Subcommand, Debug, PartialEq, Eq)]
pub enum PolicyCommand {
    /// Verify and inspect a signed organization policy bundle locally
    Verify {
        /// Path to the signed org policy bundle JSON file
        bundle_path: PathBuf,
        /// Verification key as hex string or path to a key file
        #[arg(long, value_name = "HEX_OR_FILE")]
        key: String,
        /// Emit machine-readable JSON output
        #[arg(long)]
        json: bool,
    },
}

#[derive(Args, Debug, PartialEq, Eq)]
pub struct ServiceArgs {
    /// Target service manager [default: auto]
    #[arg(long, global = true, value_enum, default_value_t = ServiceManagerKind::Auto)]
    pub manager: ServiceManagerKind,

    /// Preview generated service unit/script and actions without modifying the system
    #[arg(long, global = true)]
    pub dry_run: bool,

    #[command(subcommand)]
    pub action: ServiceCommand,
}

#[derive(Subcommand, Debug, PartialEq, Eq)]
pub enum ServiceCommand {
    /// Install native user service for Mycel runtime
    Install,
    /// Uninstall native user service for Mycel runtime
    Uninstall,
    /// Show native user service installation and runtime status
    Status,
}

#[derive(Args, Debug, PartialEq, Eq)]
pub struct McpServerArgs {
    /// Optional path override for the backing memory JSONL store
    #[arg(long, value_name = "PATH")]
    pub store: Option<PathBuf>,
}

#[derive(Args, Debug, PartialEq, Eq)]
pub struct MemoryArgs {
    /// Optional path override for the backing memory JSONL store
    #[arg(long, global = true, value_name = "PATH")]
    pub store: Option<PathBuf>,

    /// Emit machine-readable JSON output
    #[arg(long, global = true)]
    pub json: bool,

    #[command(subcommand)]
    pub action: MemoryCommand,
}

#[derive(Subcommand, Debug, PartialEq, Eq)]
pub enum MemoryCommand {
    /// Search stored memories using BM25 ranking
    Search {
        /// Search query text
        #[arg(required = true, num_args = 1..)]
        query: Vec<String>,
        /// Optional scope filter ('global', 'workspace:<name>', 'project:<name>')
        #[arg(long)]
        scope: Option<String>,
        /// Optional tag filter (comma-separated or repeated)
        #[arg(long, value_delimiter = ',')]
        tags: Vec<String>,
        /// Maximum number of results to return
        #[arg(long, default_value_t = 10)]
        limit: usize,
    },
    /// Add a new memory entry (automatically DLP-redacted on write)
    Add {
        /// Memory content text
        #[arg(required = true, num_args = 1..)]
        content: Vec<String>,
        /// Memory scope ('global', 'workspace:<name>', 'project:<name>')
        #[arg(long, default_value = "global")]
        scope: String,
        /// Optional tags (comma-separated or repeated)
        #[arg(long, value_delimiter = ',')]
        tags: Vec<String>,
        /// Source client identifier
        #[arg(long, default_value = "cli")]
        source: String,
    },
    /// Fetch a single memory entry by UUID
    Get {
        /// Memory UUID
        id: String,
    },
    /// List stored memories (newest first)
    List {
        /// Optional scope filter ('global', 'workspace:<name>', 'project:<name>')
        #[arg(long)]
        scope: Option<String>,
        /// Optional tag filter (comma-separated or repeated)
        #[arg(long, value_delimiter = ',')]
        tags: Vec<String>,
        /// Maximum number of records to return
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    /// Delete a memory entry by UUID
    Forget {
        /// Memory UUID
        id: String,
    },
    /// Show memory store statistics
    Stats,
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpendDecision {
    Bump,
    Cheap,
    Local,
    Deny,
}

#[derive(Args, Debug, PartialEq, Eq)]
#[command(args_conflicts_with_subcommands = true)]
#[command(arg_required_else_help = true)]
pub struct ProviderArgs {
    #[command(subcommand)]
    pub action: Option<ProviderCommand>,

    /// Provider ID (shorthand for `provider set <provider> [model]`)
    pub provider: Option<String>,

    /// Optional model name (used with shorthand)
    pub model: Option<String>,
}

#[derive(Subcommand, Debug, PartialEq, Eq)]
pub enum ProviderCommand {
    /// List configured/available LLM providers
    List,
    /// Switch active LLM provider and optional model
    Set {
        /// Provider ID (or provider/model)
        provider: String,
        /// Optional model name
        model: Option<String>,
    },
}

#[derive(Subcommand, Debug, PartialEq, Eq)]
pub enum MeshCommand {
    /// Show mesh sync status
    Status,
    /// List trusted mesh peers
    Peers,
    /// Generate a pairing code for another device
    AddDevice {
        /// Optional HOST:PORT endpoint to advertise
        #[arg(long)]
        endpoint: Option<String>,
    },
    /// Pair with a peer using a pairing code
    Join {
        /// Pairing code or raw base64 peer ID (prompted if omitted)
        code: Option<String>,
    },
    /// Add a trusted peer directly
    Pair {
        /// Base64 peer public key
        peer_id: String,
        /// Optional peer name
        #[arg(long)]
        name: Option<String>,
        /// Optional HOST:PORT endpoint
        #[arg(long)]
        endpoint: Option<String>,
    },
    /// Trigger mesh sync
    Sync {
        /// Optional peer ID to sync with
        #[arg(long)]
        peer: Option<String>,
    },
}

#[derive(Subcommand, Debug, PartialEq, Eq)]
pub enum CollectiveCommand {
    /// Show collective network status
    Status,
    /// List stored collective patterns
    Patterns,
    /// Share a pattern with the collective
    Share {
        /// Pattern name
        name: String,
        /// Pattern description
        description: String,
        /// Pattern category
        #[arg(long, default_value = "general")]
        category: String,
    },
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum Harness {
    #[value(name = "claude-code")]
    ClaudeCode,
    Codex,
    Opencode,
    Hermes,
    Pi,
    Openclaw,
    Cline,
    Goose,
}

impl Harness {
    pub fn as_str(&self) -> &'static str {
        match self {
            Harness::ClaudeCode => "claude-code",
            Harness::Codex => "codex",
            Harness::Opencode => "opencode",
            Harness::Hermes => "hermes",
            Harness::Pi => "pi",
            Harness::Openclaw => "openclaw",
            Harness::Cline => "cline",
            Harness::Goose => "goose",
        }
    }
}

/// Execution mode parsed from `Cli`.
pub enum CliMode<'a> {
    Daemon(DaemonArgs),
    Client(&'a Command),
}

impl Cli {
    /// Determine whether the invocation should run the daemon or a client command.
    pub fn mode(&self) -> CliMode<'_> {
        match &self.command {
            None => CliMode::Daemon(ServeArgs::resolve(&self.serve, None)),
            Some(Command::Serve(sub)) => {
                CliMode::Daemon(ServeArgs::resolve(&self.serve, Some(sub)))
            }
            Some(cmd) => CliMode::Client(cmd),
        }
    }
}

/// Resolve the Unix socket path from `--socket`, `MYCEL_SOCKET`, or filesystem discovery.
pub fn resolve_socket_path(cli_socket: Option<&str>) -> String {
    let env_socket = std::env::var("MYCEL_SOCKET").ok();
    let default_runtime_sock = crate::config::default_ipc_path();
    let candidates = [
        DEFAULT_DEV_SOCKET,
        default_runtime_sock.as_str(),
        DEFAULT_PROD_SOCKET,
    ];
    resolve_socket_path_with(cli_socket, env_socket.as_deref(), &candidates, |p| {
        Path::new(p).exists()
    })
}

fn resolve_socket_path_with<F>(
    cli_socket: Option<&str>,
    env_socket: Option<&str>,
    candidates: &[&str],
    exists: F,
) -> String
where
    F: Fn(&str) -> bool,
{
    if let Some(s) = cli_socket.map(str::trim).filter(|s| !s.is_empty()) {
        return s.to_string();
    }
    if let Some(s) = env_socket.map(str::trim).filter(|s| !s.is_empty()) {
        return s.to_string();
    }
    for candidate in candidates {
        if !candidate.is_empty() && exists(candidate) {
            return (*candidate).to_string();
        }
    }
    candidates
        .first()
        .copied()
        .unwrap_or(DEFAULT_DEV_SOCKET)
        .to_string()
}

fn resolve_token_path_with(socket_path: &str, env_token_file: Option<&str>) -> PathBuf {
    if let Some(override_path) = env_token_file.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(override_path);
    }
    token_path_for_socket(socket_path)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LoadedToken {
    token: String,
    from_env: bool,
}

fn load_auth_token(socket_path: &str) -> LoadedToken {
    let env_auth_token = std::env::var("MYCEL_AUTH_TOKEN").ok();
    let env_token_file = std::env::var("MYCEL_TOKEN_FILE").ok();
    load_auth_token_with(
        socket_path,
        env_auth_token.as_deref(),
        env_token_file.as_deref(),
    )
}

fn load_auth_token_with(
    socket_path: &str,
    env_auth_token: Option<&str>,
    env_token_file: Option<&str>,
) -> LoadedToken {
    if let Some(tok) = env_auth_token.map(str::trim).filter(|s| !s.is_empty()) {
        return LoadedToken {
            token: tok.to_string(),
            from_env: true,
        };
    }

    let token_path = resolve_token_path_with(socket_path, env_token_file);
    let token = std::fs::read_to_string(&token_path)
        .map(|s| s.trim().to_string())
        .unwrap_or_default();

    LoadedToken {
        token,
        from_env: false,
    }
}

async fn send_once(
    socket_path: &str,
    request: &IpcRequest,
    token: &str,
    session_id: Option<&str>,
) -> Result<IpcResponse> {
    let stream = match UnixStream::connect(socket_path).await {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(IpcResponse::Error {
                message: format!("Mycel runtime not running. Socket not found: {socket_path}"),
            });
        }
        Err(e) => {
            return Ok(IpcResponse::Error {
                message: format!("Failed to connect to {socket_path}: {e}"),
            });
        }
    };

    let (reader, mut writer) = stream.into_split();
    let mut reader = BufReader::new(reader);

    if !token.is_empty() {
        let auth_req = IpcRequest::Authenticate {
            token: token.to_string(),
        };
        let auth_json = serde_json::to_string(&auth_req)? + "\n";
        writer.write_all(auth_json.as_bytes()).await?;
        writer.flush().await?;

        let auth_resp = read_response_line(&mut reader, "authentication").await?;
        if !matches!(auth_resp, IpcResponse::Ok { .. }) {
            return Ok(auth_resp);
        }
    }

    if let Some(sid) = session_id.filter(|s| !s.is_empty()) {
        let sess_req = IpcRequest::SetSession {
            id: sid.to_string(),
        };
        let sess_json = serde_json::to_string(&sess_req)? + "\n";
        writer.write_all(sess_json.as_bytes()).await?;
        writer.flush().await?;

        let sess_resp = read_response_line(&mut reader, "SetSession").await?;
        if !matches!(sess_resp, IpcResponse::Ok { .. }) {
            return Ok(sess_resp);
        }
    }

    let req_json = serde_json::to_string(request)? + "\n";
    writer.write_all(req_json.as_bytes()).await?;
    writer.flush().await?;

    let mut chunks = String::new();
    loop {
        let mut line = String::new();
        let read_res = tokio::time::timeout(IPC_TIMEOUT, reader.read_line(&mut line))
            .await
            .map_err(|_| anyhow!("Request timed out"))?;
        let n = read_res?;
        if n == 0 {
            if !chunks.is_empty() {
                return Ok(IpcResponse::Chat {
                    response: chunks,
                    surface: None,
                });
            }
            return Ok(IpcResponse::Error {
                message: "Connection closed without response".to_string(),
            });
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg: IpcResponse = serde_json::from_str(trimmed)
            .with_context(|| format!("Invalid IPC response: {trimmed}"))?;
        if let IpcResponse::ChatChunk { delta } = msg {
            chunks.push_str(&delta);
            continue;
        }
        return Ok(msg);
    }
}

async fn read_response_line<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
    phase: &str,
) -> Result<IpcResponse> {
    let mut line = String::new();
    let n = tokio::time::timeout(IPC_TIMEOUT, reader.read_line(&mut line))
        .await
        .map_err(|_| anyhow!("Request timed out during {phase}"))??;
    if n == 0 {
        return Ok(IpcResponse::Error {
            message: format!("Connection closed during {phase}"),
        });
    }
    serde_json::from_str(line.trim())
        .with_context(|| format!("Invalid IPC response during {phase}"))
}

/// Send an authenticated IPC request to the running daemon, retrying once if
/// the token file rotated since the first read.
pub async fn send_request(
    socket_path: &str,
    request: &IpcRequest,
    session_id: Option<&str>,
) -> Result<IpcResponse> {
    let loaded = load_auth_token(socket_path);
    let resp = send_once(socket_path, request, &loaded.token, session_id).await?;

    if !loaded.from_env {
        if let IpcResponse::Error { ref message } = resp {
            if message.to_ascii_lowercase().contains("auth") {
                let refreshed = load_auth_token(socket_path);
                if !refreshed.token.is_empty() {
                    return send_once(socket_path, request, &refreshed.token, session_id).await;
                }
            }
        }
    }

    Ok(resp)
}

/// Execute a client CLI subcommand.
pub async fn run_client(command: &Command, cli_socket: Option<&str>) -> Result<()> {
    match command {
        Command::Up(args) => return cmd_up(args),
        Command::Init { harness } => {
            print!("{}", render_init_snippet(*harness));
            return Ok(());
        }
        Command::Memory(args) => return cmd_memory(args).await,
        Command::McpServer(args) => return cmd_mcp_server(args).await,
        Command::Service(args) => return cmd_service(args),
        Command::Policy(args) => return cmd_policy(args),
        _ => {}
    }

    let socket_path = resolve_socket_path(cli_socket);
    match command {
        Command::Serve(_)
        | Command::Up(_)
        | Command::Init { .. }
        | Command::Memory(_)
        | Command::McpServer(_)
        | Command::Service(_)
        | Command::Policy(_) => {
            unreachable!()
        }
        Command::Status => cmd_status(&socket_path).await,
        Command::Report => cmd_report(&socket_path).await,
        Command::ApproveSpend { id, choice, usd } => {
            cmd_approve_spend(&socket_path, id, *choice, *usd).await
        }
        Command::Providers => cmd_providers(&socket_path).await,
        Command::Provider(args) => cmd_provider(&socket_path, args).await,
        Command::Mesh { action } => cmd_mesh(&socket_path, action).await,
        Command::Collective { action } => cmd_collective(&socket_path, action).await,
        Command::Run { prompt } => cmd_run(&socket_path, prompt).await,
        Command::Chat => cmd_chat(&socket_path).await,
    }
}

/// Parse optional `@local ` / `@cloud ` prefix from user input.
pub fn parse_provider_prefix(input: &str) -> (LlmProvider, &str) {
    if let Some(rest) = input.strip_prefix("@local ") {
        (LlmProvider::Local, rest)
    } else if let Some(rest) = input.strip_prefix("@cloud ") {
        (LlmProvider::Cloud, rest)
    } else {
        (LlmProvider::Auto, input)
    }
}

fn cmd_service(args: &ServiceArgs) -> Result<()> {
    match args.action {
        ServiceCommand::Install => {
            let report = service::install(args.manager, args.dry_run)?;
            print!("{}", format_action_report(&report));
            Ok(())
        }
        ServiceCommand::Uninstall => {
            let report = service::uninstall(args.manager, args.dry_run)?;
            print!("{}", format_action_report(&report));
            Ok(())
        }
        ServiceCommand::Status => {
            let report = service::status(args.manager)?;
            print!("{}", format_status_report(&report));
            Ok(())
        }
    }
}

fn cmd_policy(args: &PolicyArgs) -> Result<()> {
    match &args.action {
        PolicyCommand::Verify {
            bundle_path,
            key,
            json,
        } => {
            let out =
                execute_policy_verify(bundle_path, key, *json, chrono::Utc::now().timestamp())?;
            println!("{out}");
            Ok(())
        }
    }
}

fn format_unix_utc(ts: i64) -> String {
    chrono::DateTime::from_timestamp(ts, 0)
        .map(|dt| dt.to_rfc3339())
        .unwrap_or_else(|| ts.to_string())
}

fn execute_policy_verify(
    bundle_path: &Path,
    key: &str,
    json_output: bool,
    now_unix: i64,
) -> Result<String> {
    use std::fmt::Write as _;

    let raw = std::fs::read_to_string(bundle_path).with_context(|| {
        format!(
            "failed to read org policy bundle '{}'",
            bundle_path.display()
        )
    })?;
    let signed: crate::policy::SignedPolicyBundle =
        serde_json::from_str(&raw).with_context(|| {
            format!(
                "failed to parse signed org policy bundle '{}'",
                bundle_path.display()
            )
        })?;
    let key_bytes = crate::policy::resolve_key_bytes(key)?;
    let bundle = crate::policy::verify_bundle(&signed, &key_bytes, now_unix)?;

    if json_output {
        let payload = serde_json::json!({
            "valid": true,
            "key_id": signed.key_id,
            "bundle": bundle,
        });
        return Ok(serde_json::to_string_pretty(&payload)?);
    }

    let mut out = String::new();
    let _ = writeln!(out, "Org Policy Bundle: VALID");
    let _ = writeln!(out, "Key ID:            {}", signed.key_id);
    let _ = writeln!(out, "Org ID:            {}", bundle.org_id);
    let _ = writeln!(out, "Version:           {}", bundle.version);
    let _ = writeln!(
        out,
        "Issued At:         {} ({})",
        bundle.issued_at_unix,
        format_unix_utc(bundle.issued_at_unix)
    );
    match bundle.expires_at_unix {
        Some(exp) => {
            let _ = writeln!(out, "Expires At:        {} ({})", exp, format_unix_utc(exp));
        }
        None => {
            let _ = writeln!(out, "Expires At:        never");
        }
    }
    let _ = writeln!(
        out,
        "Max Daily Budget:  {}",
        bundle
            .max_daily_budget_usd
            .map(|v| format!("${v:.2}"))
            .unwrap_or_else(|| "unlimited".to_string())
    );
    let _ = writeln!(
        out,
        "Max Monthly Budget:{}",
        bundle
            .max_monthly_budget_usd
            .map(|v| format!(" ${v:.2}"))
            .unwrap_or_else(|| " unlimited".to_string())
    );
    let _ = writeln!(
        out,
        "Max Single Call:   {}",
        bundle
            .max_single_call_usd
            .map(|v| format!("${v:.2}"))
            .unwrap_or_else(|| "unlimited".to_string())
    );
    let _ = writeln!(
        out,
        "Min DLP Action:    {}",
        bundle.min_dlp_action.map(|a| a.as_str()).unwrap_or("none")
    );
    let _ = writeln!(
        out,
        "Allowed Providers: {}",
        bundle
            .allowed_providers
            .as_ref()
            .map(|list| if list.is_empty() {
                "(none)".to_string()
            } else {
                list.join(", ")
            })
            .unwrap_or_else(|| "unrestricted".to_string())
    );
    let _ = writeln!(
        out,
        "Denied Models:     {}",
        if bundle.denied_models.is_empty() {
            "none".to_string()
        } else {
            bundle.denied_models.join(", ")
        }
    );
    let _ = write!(
        out,
        "Denied Commands:   {}",
        if bundle.denied_commands.is_empty() {
            "none".to_string()
        } else {
            bundle.denied_commands.join(", ")
        }
    );

    Ok(out)
}

async fn cmd_status(socket_path: &str) -> Result<()> {
    match send_request(socket_path, &IpcRequest::Status, None).await? {
        IpcResponse::Status {
            version,
            sessions,
            llm_model,
            cloud_spend_usd,
            ..
        } => {
            println!("Runtime: Running");
            println!("Version: {version}");
            println!("Sessions: {sessions}");
            println!("LLM Model: {llm_model}");
            println!("Cloud Spend Today: ${cloud_spend_usd:.4}");
            Ok(())
        }
        IpcResponse::Error { message } => {
            println!("Runtime: Not running");
            println!("Error: {message}");
            bail!("{message}");
        }
        other => bail!("Unexpected response: {other:?}"),
    }
}

/// Render the spend governance report for `mycel report`.
pub fn format_spend_report(
    report: &crate::ai::spend::SpendReportData,
    pending_approvals: &[crate::policy::PendingSpendApproval],
) -> String {
    use std::fmt::Write as _;

    let mut out = String::new();
    let _ = writeln!(out, "Spend Governance Report");
    let _ = writeln!(out, "{}", "=".repeat(40));
    let _ = writeln!(out, "Spend today:       ${:.4}", report.spent_today_usd);
    if !report.month.is_empty() || report.spent_month_usd > 0.0 || report.monthly_budget_usd > 0.0 {
        let month_suffix = if report.month.is_empty() {
            String::new()
        } else {
            format!(" [{}]", report.month)
        };
        if report.monthly_budget_usd > 0.0 {
            let _ = writeln!(
                out,
                "Spend month:       ${:.4} / ${:.2}{month_suffix}",
                report.spent_month_usd, report.monthly_budget_usd
            );
        } else {
            let _ = writeln!(
                out,
                "Spend month:       ${:.4} (unlimited){month_suffix}",
                report.spent_month_usd
            );
        }
    }
    let _ = writeln!(out, "In-flight:         ${:.4}", report.in_flight_usd);
    let _ = writeln!(out, "5-min velocity:    ${:.4}", report.velocity_5m_usd);
    let _ = writeln!(out, "Pacing state:      {}", report.budget_state.as_str());
    let _ = writeln!(
        out,
        "Soft target:       ${:.2}",
        report.soft_target_daily_usd
    );
    let _ = writeln!(
        out,
        "Effective target:  ${:.2}",
        report.effective_target_daily_usd
    );
    let _ = writeln!(
        out,
        "Hard ceiling:      ${:.2}",
        report.hard_ceiling_daily_usd
    );
    let _ = writeln!(out, "Active grants:     ${:.2}", report.active_grants_usd);

    let _ = writeln!(out, "\nPer-tier breakdown:");
    for tier_name in ["local", "cheap", "frontier"] {
        let stats = report.tiers.get(tier_name);
        let calls = stats.map_or(0, |s| s.calls);
        let tokens = stats.map_or(0, |s| s.prompt_tokens + s.completion_tokens);
        let cost = stats.map_or(0.0, |s| s.cost_usd);
        let _ = writeln!(
            out,
            "  {tier_name:<10} calls={calls:<6} tokens={tokens:<10} cost=${cost:.4}"
        );
    }

    if !report.by_client.is_empty() {
        let _ = writeln!(out, "\nPer-client breakdown:");
        for (client_id, summary) in &report.by_client {
            let _ = writeln!(
                out,
                "  {client_id:<14} reqs={:<6} in={:<8} cached={:<8} out={:<8} cost=${:.4}",
                summary.requests,
                summary.input_tokens,
                summary.cached_tokens,
                summary.output_tokens,
                summary.cost_usd
            );
        }
    }

    let _ = writeln!(
        out,
        "\nEstimated frontier baseline: ${:.4}",
        report.estimated_frontier_baseline_usd
    );
    let _ = writeln!(
        out,
        "Estimated savings:           ${:.4}",
        report.estimated_savings_usd
    );

    if !pending_approvals.is_empty() {
        let _ = writeln!(out, "\nPending spend approvals:");
        for item in pending_approvals {
            let _ = writeln!(
                out,
                "  - {} [{}] est=${:.4} ({})",
                item.id, item.scope, item.estimated_usd, item.reason
            );
        }
        if let Some(first) = pending_approvals.first() {
            let _ = writeln!(
                out,
                "\nHint: mycel approve-spend {} bump --usd 5.0",
                first.id
            );
        }
    }

    out
}

async fn cmd_report(socket_path: &str) -> Result<()> {
    match send_request(socket_path, &IpcRequest::SpendReport, None).await? {
        IpcResponse::SpendReport {
            report,
            pending_approvals,
        } => {
            print!("{}", format_spend_report(&report, &pending_approvals));
            Ok(())
        }
        IpcResponse::Error { message } => bail!("{message}"),
        other => bail!("Unexpected response: {other:?}"),
    }
}

async fn cmd_approve_spend(
    socket_path: &str,
    id: &str,
    decision: SpendDecision,
    usd: f64,
) -> Result<()> {
    let choice = match decision {
        SpendDecision::Bump => {
            if !usd.is_finite() || usd < 0.0 {
                bail!("--usd must be a non-negative finite number");
            }
            SpendApprovalChoice::ApproveBump { usd }
        }
        SpendDecision::Cheap => SpendApprovalChoice::RunCheap,
        SpendDecision::Local => SpendApprovalChoice::RunLocal,
        SpendDecision::Deny => SpendApprovalChoice::Deny,
    };

    match send_request(
        socket_path,
        &IpcRequest::ApproveSpend {
            id: id.to_string(),
            choice,
        },
        None,
    )
    .await?
    {
        IpcResponse::Ok { message } => {
            println!("{message}");
            Ok(())
        }
        IpcResponse::Error { message } => bail!("{message}"),
        other => bail!("Unexpected response: {other:?}"),
    }
}

async fn cmd_providers(socket_path: &str) -> Result<()> {
    match send_request(socket_path, &IpcRequest::ListProviders, None).await? {
        IpcResponse::Providers {
            active_provider,
            active_model,
            providers,
        } => {
            println!(
                "Active Provider: {}",
                active_provider.as_deref().unwrap_or("none")
            );
            println!(
                "Active Model: {}",
                active_model.as_deref().unwrap_or("none")
            );
            if providers.is_empty() {
                println!("Providers: none");
                return Ok(());
            }
            println!("Providers:");
            for p in providers {
                let mut tags = Vec::new();
                if active_provider.as_deref() == Some(p.id.as_str()) {
                    tags.push("[active]");
                }
                if p.configured {
                    tags.push("[configured]");
                }
                let tag_str = if tags.is_empty() {
                    String::new()
                } else {
                    format!(" {}", tags.join(" "))
                };
                println!(
                    "  - {}{} ({}) env={} default_model={}",
                    p.id, tag_str, p.api, p.env_var, p.default_model
                );
            }
            Ok(())
        }
        IpcResponse::Error { message } => bail!("{message}"),
        other => bail!("Unexpected response: {other:?}"),
    }
}

async fn cmd_provider(socket_path: &str, args: &ProviderArgs) -> Result<()> {
    match &args.action {
        Some(ProviderCommand::List) => cmd_providers(socket_path).await,
        Some(ProviderCommand::Set { provider, model }) => {
            set_provider(socket_path, provider, model.as_deref()).await
        }
        None => {
            let provider = args
                .provider
                .as_deref()
                .ok_or_else(|| anyhow!("Missing provider argument"))?;
            set_provider(socket_path, provider, args.model.as_deref()).await
        }
    }
}

async fn set_provider(socket_path: &str, provider: &str, model: Option<&str>) -> Result<()> {
    match send_request(
        socket_path,
        &IpcRequest::SetProvider {
            provider: provider.to_string(),
            model: model.map(str::to_string),
        },
        None,
    )
    .await?
    {
        IpcResponse::Ok { message } => {
            println!("{message}");
            Ok(())
        }
        IpcResponse::Error { message } => bail!("{message}"),
        other => bail!("Unexpected response: {other:?}"),
    }
}

fn format_peer_status(status: &crate::sync::PeerStatus) -> &'static str {
    match status {
        crate::sync::PeerStatus::Connected => "connected",
        crate::sync::PeerStatus::Disconnected => "disconnected",
        crate::sync::PeerStatus::Pairing => "pairing",
    }
}

fn print_peer_added(peer: &crate::sync::PeerInfo, synced_events: usize) {
    let addrs = if peer.addresses.is_empty() {
        "none".to_string()
    } else {
        peer.addresses.join(", ")
    };
    let name = if peer.name.is_empty() {
        "unnamed"
    } else {
        &peer.name
    };
    println!("Peer added: {name} ({})", peer.id);
    println!("Status: {}", format_peer_status(&peer.status));
    println!("Addresses: {addrs}");
    println!("Synced events: {synced_events}");
}

async fn cmd_mesh(socket_path: &str, action: &MeshCommand) -> Result<()> {
    match action {
        MeshCommand::Status => {
            match send_request(socket_path, &IpcRequest::SyncStatus, None).await? {
                IpcResponse::SyncStatus {
                    enabled,
                    device_id,
                    transport,
                    interface,
                    listen_addr,
                    trusted_peers,
                    connected_peers,
                    event_log_len,
                    peers,
                    public_endpoint,
                    relay_connected,
                } => {
                    println!(
                        "Mesh Sync: {}",
                        if enabled { "enabled" } else { "disabled" }
                    );
                    println!("Device ID: {device_id}");
                    println!("Transport: {transport}");
                    if let Some(iface) = interface {
                        println!("Interface: {iface}");
                    }
                    if let Some(addr) = listen_addr {
                        println!("Listen Addr: {addr}");
                    }
                    if let Some(ep) = public_endpoint {
                        println!("Public Endpoint: {ep}");
                    }
                    println!(
                        "Relay: {}",
                        if relay_connected {
                            "connected"
                        } else {
                            "disconnected"
                        }
                    );
                    println!("Trusted Peers: {trusted_peers}");
                    println!("Connected Peers: {connected_peers}");
                    println!("Event Log Length: {event_log_len}");
                    if !peers.is_empty() {
                        println!("Peers:");
                        for peer in peers {
                            let addrs = if peer.addresses.is_empty() {
                                "none".to_string()
                            } else {
                                peer.addresses.join(", ")
                            };
                            let name = if peer.name.is_empty() {
                                "unnamed"
                            } else {
                                &peer.name
                            };
                            println!(
                                "  - {} ({}) [{}] {}",
                                name,
                                peer.id,
                                format_peer_status(&peer.status),
                                addrs
                            );
                        }
                    }
                    Ok(())
                }
                IpcResponse::Error { message } => bail!("{message}"),
                other => bail!("Unexpected response: {other:?}"),
            }
        }
        MeshCommand::Peers => match send_request(socket_path, &IpcRequest::SyncStatus, None).await?
        {
            IpcResponse::SyncStatus { peers, .. } => {
                if peers.is_empty() {
                    println!("No trusted peers.");
                    return Ok(());
                }
                println!("Peers ({}):", peers.len());
                for peer in peers {
                    let addrs = if peer.addresses.is_empty() {
                        "none".to_string()
                    } else {
                        peer.addresses.join(", ")
                    };
                    let name = if peer.name.is_empty() {
                        "unnamed"
                    } else {
                        &peer.name
                    };
                    println!(
                        "  - {} ({}) [{}] {}",
                        name,
                        peer.id,
                        format_peer_status(&peer.status),
                        addrs
                    );
                }
                Ok(())
            }
            IpcResponse::Error { message } => bail!("{message}"),
            other => bail!("Unexpected response: {other:?}"),
        },
        MeshCommand::AddDevice { endpoint } => {
            match send_request(
                socket_path,
                &IpcRequest::GeneratePairingCode {
                    endpoint: endpoint.clone(),
                },
                None,
            )
            .await?
            {
                IpcResponse::PairingCode {
                    device_id,
                    code,
                    endpoint,
                } => {
                    println!("Device ID: {device_id}");
                    if let Some(ep) = endpoint {
                        println!("Endpoint: {ep}");
                    }
                    println!("Pairing Code: {code}");
                    Ok(())
                }
                IpcResponse::Error { message } => bail!("{message}"),
                other => bail!("Unexpected response: {other:?}"),
            }
        }
        MeshCommand::Join { code } => {
            let resolved_code = match code.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                Some(c) => c.to_string(),
                None => {
                    print!("Enter pairing code: ");
                    std::io::stdout().flush()?;
                    let mut line = String::new();
                    std::io::stdin().lock().read_line(&mut line)?;
                    line.trim().to_string()
                }
            };
            match send_request(
                socket_path,
                &IpcRequest::PairPeer {
                    code: resolved_code,
                },
                None,
            )
            .await?
            {
                IpcResponse::PeerAdded {
                    peer,
                    synced_events,
                } => {
                    print_peer_added(&peer, synced_events);
                    Ok(())
                }
                IpcResponse::Error { message } => bail!("{message}"),
                other => bail!("Unexpected response: {other:?}"),
            }
        }
        MeshCommand::Pair {
            peer_id,
            name,
            endpoint,
        } => match send_request(
            socket_path,
            &IpcRequest::AddTrustedPeer {
                peer_id: peer_id.clone(),
                name: name.clone(),
                endpoint: endpoint.clone(),
            },
            None,
        )
        .await?
        {
            IpcResponse::PeerAdded {
                peer,
                synced_events,
            } => {
                print_peer_added(&peer, synced_events);
                Ok(())
            }
            IpcResponse::Error { message } => bail!("{message}"),
            other => bail!("Unexpected response: {other:?}"),
        },
        MeshCommand::Sync { peer } => match send_request(
            socket_path,
            &IpcRequest::TriggerSync {
                peer_id: peer.clone(),
            },
            None,
        )
        .await?
        {
            IpcResponse::Ok { message } => {
                println!("{message}");
                Ok(())
            }
            IpcResponse::Error { message } => bail!("{message}"),
            other => bail!("Unexpected response: {other:?}"),
        },
    }
}

async fn cmd_collective(socket_path: &str, action: &CollectiveCommand) -> Result<()> {
    match action {
        CollectiveCommand::Status => {
            match send_request(socket_path, &IpcRequest::CollectiveStatus, None).await? {
                IpcResponse::CollectiveStatus {
                    enabled,
                    near_network,
                    near_rpc_url,
                    near_account,
                    near_connected,
                    ipfs_enabled,
                    ipfs_api,
                    bittensor_enabled,
                    local_patterns,
                    patterns_shared,
                    share_patterns_enabled,
                } => {
                    println!(
                        "Collective: {}",
                        if enabled { "enabled" } else { "disabled" }
                    );
                    println!("NEAR Network: {near_network}");
                    println!("NEAR RPC: {near_rpc_url}");
                    println!(
                        "NEAR Account: {}",
                        if near_account.is_empty() {
                            "not configured"
                        } else {
                            &near_account
                        }
                    );
                    println!(
                        "NEAR Connected: {}",
                        if near_connected { "yes" } else { "no" }
                    );
                    println!("IPFS Enabled: {}", if ipfs_enabled { "yes" } else { "no" });
                    println!("IPFS API: {ipfs_api}");
                    println!(
                        "Bittensor Enabled: {}",
                        if bittensor_enabled { "yes" } else { "no" }
                    );
                    println!(
                        "Share Patterns: {}",
                        if share_patterns_enabled { "yes" } else { "no" }
                    );
                    println!("Local Patterns: {local_patterns}");
                    println!("Patterns Shared: {patterns_shared}");
                    Ok(())
                }
                IpcResponse::Error { message } => bail!("{message}"),
                other => bail!("Unexpected response: {other:?}"),
            }
        }
        CollectiveCommand::Patterns => {
            match send_request(socket_path, &IpcRequest::ListPatterns, None).await? {
                #[cfg(feature = "collective")]
                IpcResponse::Patterns { patterns } => {
                    if patterns.is_empty() {
                        println!("No collective patterns stored.");
                        return Ok(());
                    }
                    println!("Collective Patterns ({}):", patterns.len());
                    for p in patterns {
                        let cid_str = p
                            .ipfs_cid
                            .as_deref()
                            .map(|c| format!(" [cid:{c}]"))
                            .unwrap_or_default();
                        println!(
                            "  - {} ({}) [{}]{}: {}",
                            p.name, p.category, p.id, cid_str, p.description
                        );
                    }
                    Ok(())
                }
                IpcResponse::Error { message } => bail!("{message}"),
                other => bail!("Unexpected response: {other:?}"),
            }
        }
        CollectiveCommand::Share {
            name,
            description,
            category,
        } => match send_request(
            socket_path,
            &IpcRequest::SharePattern {
                name: name.clone(),
                description: description.clone(),
                category: category.clone(),
            },
            None,
        )
        .await?
        {
            #[cfg(feature = "collective")]
            IpcResponse::PatternShared { pattern } => {
                println!("Shared pattern: {} ({})", pattern.name, pattern.id);
                if let Some(cid) = pattern.ipfs_cid {
                    println!("IPFS CID: {cid}");
                }
                println!("Description: {}", pattern.description);
                Ok(())
            }
            IpcResponse::Error { message } => bail!("{message}"),
            other => bail!("Unexpected response: {other:?}"),
        },
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectedEnvProvider {
    pub id: String,
    pub name: String,
    pub env_var: String,
    pub default_model: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpWriteStatus {
    Created,
    DryRunNew,
    ExistingPreserved,
    DryRunExisting,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UpReport {
    pub config_path: PathBuf,
    pub status: UpWriteStatus,
    pub port: u16,
    pub daily_target_usd: f64,
    pub detected_providers: Vec<DetectedEnvProvider>,
    pub primary_selection: Option<(String, String)>,
    pub proxy_key_set: bool,
    pub rendered_config: String,
}

pub fn default_up_config_path() -> Result<PathBuf> {
    let home = dirs::home_dir()
        .ok_or_else(|| anyhow!("Unable to determine user home directory; pass --config <PATH>"))?;
    Ok(home.join(".config/mycel/config.toml"))
}

pub fn detect_env_providers_with<F>(env: F) -> (Vec<DetectedEnvProvider>, Option<(String, String)>)
where
    F: Fn(&str) -> Option<String>,
{
    let default_cfg = crate::config::MycelConfig::default();
    let registry = crate::ai::providers::ProviderRegistry::from_config_with_env(&default_cfg, &env);
    let mut detected = Vec::new();
    for summary in registry.list_summaries() {
        if !summary.configured {
            continue;
        }
        // `llama-cpp` defaults to `requires_auth = false` so it always reports configured;
        // only include it in env-detected providers when `LLAMA_CPP_API_KEY` is explicitly set.
        if summary.id == "llama-cpp"
            && env(&summary.env_var)
                .map(|v| v.trim().is_empty())
                .unwrap_or(true)
        {
            continue;
        }
        detected.push(DetectedEnvProvider {
            id: summary.id,
            name: summary.name,
            env_var: summary.env_var,
            default_model: summary.default_model,
        });
    }

    let primary = registry.auto_select().filter(|(id, _)| {
        id != "llama-cpp"
            || env("LLAMA_CPP_API_KEY")
                .map(|v| !v.trim().is_empty())
                .unwrap_or(false)
    });

    (detected, primary)
}

pub fn render_up_config(
    port: u16,
    daily_target_usd: f64,
    detected_providers: &[DetectedEnvProvider],
) -> String {
    use std::fmt::Write as _;

    let mut out = String::new();
    let _ = writeln!(out, "# Mycel configuration generated by `mycel up`");
    if !detected_providers.is_empty() {
        let names: Vec<&str> = detected_providers.iter().map(|p| p.id.as_str()).collect();
        let _ = writeln!(out, "# Detected provider keys: {}", names.join(", "));
    }
    let _ = writeln!(out);
    let _ = writeln!(out, "[ai]");
    let _ = writeln!(out, "cloud_enabled = true");
    let _ = writeln!(out);
    let _ = writeln!(out, "[router]");
    let _ = writeln!(out, "soft_target_daily_usd = {daily_target_usd:.2}");
    let _ = writeln!(out, "conserve_threshold_pct = 75");
    let _ = writeln!(out, "single_call_confirm_usd = 0.75");
    let _ = writeln!(out, "runaway_velocity_usd_5m = 2.50");
    let _ = writeln!(out, "runaway_max_repeat_failures = 4");
    let _ = writeln!(out);
    let _ = writeln!(out, "[dlp]");
    let _ = writeln!(out, "enabled = true");
    let _ = writeln!(out, "action = \"redact\"");
    let _ = writeln!(out);
    let _ = writeln!(out, "[proxy]");
    let _ = writeln!(out, "enabled = true");
    let _ = writeln!(out, "listen_addr = \"127.0.0.1:{port}\"");
    let _ = writeln!(out);
    let _ = writeln!(out, "[[proxy.clients]]");
    let _ = writeln!(out, "name = \"default\"");
    let _ = writeln!(out, "key_env = \"MYCEL_PROXY_API_KEY\"");
    let _ = writeln!(out, "mode = \"interactive\"");
    out
}

pub fn execute_up_with<F>(args: &UpArgs, default_path: PathBuf, env: F) -> Result<UpReport>
where
    F: Fn(&str) -> Option<String>,
{
    if args.port == 0 {
        bail!("--port must be between 1 and 65535");
    }
    if !args.daily_target.is_finite() || args.daily_target < 0.0 {
        bail!("--daily-target must be a non-negative finite number");
    }

    let config_path = args.config.clone().unwrap_or(default_path);
    let (detected_providers, primary_selection) = detect_env_providers_with(&env);
    let proxy_key_set = env("MYCEL_PROXY_API_KEY")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false);
    let rendered_config = render_up_config(args.port, args.daily_target, &detected_providers);

    let exists = config_path.exists();
    let status = if args.dry_run {
        if exists {
            UpWriteStatus::DryRunExisting
        } else {
            UpWriteStatus::DryRunNew
        }
    } else if exists {
        UpWriteStatus::ExistingPreserved
    } else {
        if let Some(parent) = config_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed to create config directory '{}'", parent.display())
            })?;
        }
        std::fs::write(&config_path, &rendered_config)
            .with_context(|| format!("failed to write config '{}'", config_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&config_path, std::fs::Permissions::from_mode(0o600));
        }
        UpWriteStatus::Created
    };

    Ok(UpReport {
        config_path,
        status,
        port: args.port,
        daily_target_usd: args.daily_target,
        detected_providers,
        primary_selection,
        proxy_key_set,
        rendered_config,
    })
}

pub fn format_up_report(report: &UpReport) -> String {
    use std::fmt::Write as _;

    let mut out = String::new();
    let _ = writeln!(out, "Mycel 60-Second Onboarding");
    let _ = writeln!(out, "{}", "=".repeat(40));

    if report.detected_providers.is_empty() {
        let _ = writeln!(
            out,
            "Provider keys: none detected in environment (export e.g. ANTHROPIC_API_KEY, OPENAI_API_KEY, VENICE_API_KEY, GEMINI_API_KEY, DEEPSEEK_API_KEY, OPENROUTER_API_KEY, or GROQ_API_KEY)"
        );
    } else {
        let _ = writeln!(
            out,
            "Detected providers ({}):",
            report.detected_providers.len()
        );
        for p in &report.detected_providers {
            let primary_tag = match &report.primary_selection {
                Some((id, _)) if id == &p.id => " [primary]",
                _ => "",
            };
            let _ = writeln!(
                out,
                "  - {} ({}){primary_tag} default_model={}",
                p.id, p.env_var, p.default_model
            );
        }
    }

    let path_str = report.config_path.display();
    match report.status {
        UpWriteStatus::Created => {
            let _ = writeln!(out, "\nConfig written: {path_str}");
        }
        UpWriteStatus::DryRunNew => {
            let _ = writeln!(out, "\nDry run — would write config: {path_str}");
        }
        UpWriteStatus::ExistingPreserved => {
            let _ = writeln!(
                out,
                "\nExisting config already exists at {path_str} — not overwritten."
            );
            let _ = writeln!(
                out,
                "Pass --config <other-path> or remove the existing file if you want to regenerate it."
            );
        }
        UpWriteStatus::DryRunExisting => {
            let _ = writeln!(
                out,
                "\nDry run — existing config at {path_str} would be preserved (not overwritten)."
            );
        }
    }

    let _ = writeln!(
        out,
        "Settings: proxy=127.0.0.1:{}, soft_target=${:.2}/day, dlp=redact",
        report.port, report.daily_target_usd
    );

    if matches!(
        report.status,
        UpWriteStatus::DryRunNew | UpWriteStatus::DryRunExisting
    ) {
        let _ = writeln!(
            out,
            "\nGenerated config preview:\n{}",
            report.rendered_config.trim_end()
        );
    }

    if !report.proxy_key_set {
        let _ = writeln!(
            out,
            "\nNote: MYCEL_PROXY_API_KEY is not set yet. Export one before starting:"
        );
        let _ = writeln!(out, "  export MYCEL_PROXY_API_KEY=\"pick-a-local-secret\"");
    }

    let _ = writeln!(out, "\nNext steps:");
    let _ = writeln!(out, "  1) mycel serve --daemon --config {path_str}");
    let _ = writeln!(out, "  2) mycel init --harness claude-code|pi|opencode");

    out
}

fn cmd_up(args: &UpArgs) -> Result<()> {
    let default_path = if args.config.is_some() {
        PathBuf::new()
    } else {
        default_up_config_path()?
    };
    let report = execute_up_with(args, default_path, |k| std::env::var(k).ok())?;
    print!("{}", format_up_report(&report));
    Ok(())
}

/// Render the loopback proxy setup snippet for a harness.
pub fn render_init_snippet(harness: Harness) -> String {
    let base_url = match harness {
        Harness::ClaudeCode => "http://127.0.0.1:11435",
        _ => "http://127.0.0.1:11435/v1",
    };
    let (target_path, snippet) = match harness {
        Harness::ClaudeCode => (
            "your shell (or ~/.claude/settings.json env block)",
            "export ANTHROPIC_BASE_URL=http://127.0.0.1:11435\n\
             export ANTHROPIC_API_KEY=$MYCEL_PROXY_API_KEY\n\
             claude"
                .to_string(),
        ),
        Harness::Codex => (
            "your shell (or ~/.codex/config.toml)",
            format!(
                "export OPENAI_BASE_URL={base_url}\n\
                 export OPENAI_API_KEY=$MYCEL_PROXY_API_KEY\n\
                 codex"
            ),
        ),
        Harness::Opencode => (
            "~/.config/opencode/opencode.json",
            format!(
                "{{\n\
                 \x20 \"provider\": {{\n\
                 \x20   \"mycel\": {{\n\
                 \x20     \"npm\": \"@ai-sdk/openai-compatible\",\n\
                 \x20     \"options\": {{\n\
                 \x20       \"baseURL\": \"{base_url}\",\n\
                 \x20       \"apiKey\": \"{{env:MYCEL_PROXY_API_KEY}}\"\n\
                 \x20     }},\n\
                 \x20     \"models\": {{ \"auto\": {{ \"name\": \"Mycel Auto\" }} }}\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 }}"
            ),
        ),
        Harness::Hermes => (
            "~/.hermes/config.yaml",
            format!(
                "model:\n\
                 \x20 provider: openai\n\
                 \x20 base_url: \"{base_url}\"\n\
                 \x20 api_key_env: MYCEL_PROXY_API_KEY\n\
                 \x20 name: auto"
            ),
        ),
        Harness::Pi => (
            "~/.pi/agent/models.json",
            format!(
                "{{\n\
                 \x20 \"providers\": {{\n\
                 \x20   \"mycel\": {{\n\
                 \x20     \"baseUrl\": \"{base_url}\",\n\
                 \x20     \"api\": \"openai-completions\",\n\
                 \x20     \"apiKey\": \"env:MYCEL_PROXY_API_KEY\",\n\
                 \x20     \"models\": [{{ \"id\": \"auto\" }}]\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 }}"
            ),
        ),
        Harness::Openclaw => (
            "~/.openclaw/openclaw.json",
            format!(
                "{{\n\
                 \x20 \"models\": {{\n\
                 \x20   \"providers\": {{\n\
                 \x20     \"mycel\": {{\n\
                 \x20       \"baseUrl\": \"{base_url}\",\n\
                 \x20       \"apiKey\": \"${{MYCEL_PROXY_API_KEY}}\",\n\
                 \x20       \"api\": \"openai-completions\"\n\
                 \x20     }}\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 }}"
            ),
        ),
        Harness::Cline => (
            "Cline Provider Settings (VS Code)",
            format!(
                "API Provider: OpenAI Compatible\n\
                 Base URL:     {base_url}\n\
                 API Key:      $MYCEL_PROXY_API_KEY\n\
                 Model ID:     auto"
            ),
        ),
        Harness::Goose => (
            "~/.config/goose/config.yaml",
            format!(
                "GOOSE_PROVIDER: openai\n\
                 OPENAI_HOST: \"{base_url}\"\n\
                 OPENAI_API_KEY: \"${{MYCEL_PROXY_API_KEY}}\"\n\
                 GOOSE_MODEL: auto"
            ),
        ),
    };

    format!(
        "Mycel Proxy Setup for {}\n\
         ========================================\n\
         Base URL: {base_url}\n\
         Env var:  MYCEL_PROXY_API_KEY\n\
         \n\
         1) Enable proxy in config.toml:\n\
         [proxy]\n\
         enabled = true\n\
         listen_addr = \"127.0.0.1:11435\"\n\
         \n\
         2) Export your proxy key:\n\
         export MYCEL_PROXY_API_KEY=\"<your-mycel-proxy-key>\"\n\
         \n\
         3) Paste into {target_path}:\n\
         {snippet}\n",
        harness.as_str()
    )
}

async fn cmd_run(socket_path: &str, prompt: &[String]) -> Result<()> {
    let joined = prompt.join(" ");
    let (provider, message) = parse_provider_prefix(&joined);

    match send_request(
        socket_path,
        &IpcRequest::Chat {
            message: message.to_string(),
            provider,
        },
        None,
    )
    .await?
    {
        IpcResponse::Error { message } => bail!("{message}"),
        IpcResponse::Chat { response, .. } => {
            println!("{response}");
            Ok(())
        }
        IpcResponse::ConfirmationRequired {
            id,
            action,
            code,
            reason,
        } => {
            println!("Confirmation required (id: {id})");
            if !action.is_empty() {
                println!("Action: {action}");
            }
            if !reason.is_empty() {
                println!("Reason: {reason}");
            }
            if !code.is_empty() {
                println!("Code:\n{code}");
            }
            Ok(())
        }
        other => {
            println!("{}", serde_json::to_string_pretty(&other)?);
            Ok(())
        }
    }
}

async fn cmd_chat(socket_path: &str) -> Result<()> {
    println!("{BANNER}");
    println!("Type 'quit' or 'exit' to leave.");
    println!("Prefix with @local or @cloud to force a provider.\n");

    let session_id = uuid::Uuid::new_v4().to_string();
    let stdin = std::io::stdin();

    loop {
        print!("mycel> ");
        std::io::stdout().flush()?;

        let mut line = String::new();
        let bytes = stdin.lock().read_line(&mut line)?;
        if bytes == 0 {
            println!("\nThe network rests. Goodbye!");
            break;
        }

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.eq_ignore_ascii_case("quit") || trimmed.eq_ignore_ascii_case("exit") {
            println!("The network rests. Goodbye!");
            break;
        }

        let (provider, message) = parse_provider_prefix(trimmed);
        let resp = send_request(
            socket_path,
            &IpcRequest::Chat {
                message: message.to_string(),
                provider,
            },
            Some(&session_id),
        )
        .await?;

        match resp {
            IpcResponse::Error { message } => {
                println!("\nError: {message}\n");
            }
            IpcResponse::Chat { response, .. } => {
                println!("\n{response}\n");
            }
            IpcResponse::CodeResult { output, .. } => {
                println!("\n{output}\n");
            }
            IpcResponse::Ok { message } => {
                println!("\n{message}\n");
            }
            IpcResponse::ConfirmationRequired {
                id,
                action,
                code,
                reason,
            } => {
                println!("\nConfirmation required (id: {id})");
                if !action.is_empty() {
                    println!("Action: {action}");
                }
                if !reason.is_empty() {
                    println!("Reason: {reason}");
                }
                if !code.is_empty() {
                    println!("Code:\n{code}");
                }
                print!("Confirm? [y/N]: ");
                std::io::stdout().flush()?;
                let mut ans = String::new();
                let approved = match stdin.lock().read_line(&mut ans) {
                    Ok(n) if n > 0 => {
                        let a = ans.trim().to_ascii_lowercase();
                        a == "y" || a == "yes"
                    }
                    _ => false,
                };
                let confirm_resp = send_request(
                    socket_path,
                    &IpcRequest::ConfirmAction { id, approved },
                    Some(&session_id),
                )
                .await?;
                match confirm_resp {
                    IpcResponse::Error { message } => println!("\nError: {message}\n"),
                    IpcResponse::Chat { response, .. } => println!("\n{response}\n"),
                    IpcResponse::CodeResult { output, .. } => println!("\n{output}\n"),
                    IpcResponse::Ok { message } => println!("\n{message}\n"),
                    other => println!("\n{other:?}\n"),
                }
            }
            other => {
                println!("\n{other:?}\n");
            }
        }
    }

    Ok(())
}

async fn cmd_mcp_server(args: &McpServerArgs) -> Result<()> {
    let store_path = args
        .store
        .clone()
        .unwrap_or_else(MemoryService::default_store_path);
    let memory = MemoryService::open(store_path).await?;
    let gateway = McpGateway::new(memory);
    gateway.run_stdio().await
}

async fn cmd_memory(args: &MemoryArgs) -> Result<()> {
    let output = execute_memory_command(args).await?;
    println!("{output}");
    Ok(())
}

fn matches_tag_filter(record_tags: &[String], filter_tags: &[String]) -> bool {
    if filter_tags.is_empty() {
        return true;
    }
    filter_tags
        .iter()
        .map(|t| t.trim())
        .filter(|t| !t.is_empty())
        .all(|wanted| record_tags.iter().any(|rt| rt.eq_ignore_ascii_case(wanted)))
}

async fn execute_memory_command(args: &MemoryArgs) -> Result<String> {
    use std::fmt::Write as _;

    let store_path = args
        .store
        .clone()
        .unwrap_or_else(MemoryService::default_store_path);
    let svc = MemoryService::open(store_path).await?;

    match &args.action {
        MemoryCommand::Add {
            content,
            scope,
            tags,
            source,
        } => {
            let parsed_scope = MemoryScope::parse(scope)?;
            let joined = content.join(" ");
            let rec = svc.add(&joined, parsed_scope, tags.clone(), source).await?;
            if args.json {
                return Ok(serde_json::to_string_pretty(&rec)?);
            }
            let mut out = String::new();
            let _ = writeln!(out, "Added memory {} [{}]", rec.id, rec.scope);
            if !rec.tags.is_empty() {
                let _ = writeln!(out, "Tags: {}", rec.tags.join(", "));
            }
            if rec.dlp_redacted_count > 0 {
                let _ = writeln!(out, "DLP Redactions: {}", rec.dlp_redacted_count);
            }
            let _ = write!(out, "Content: {}", rec.content);
            Ok(out)
        }
        MemoryCommand::Search {
            query,
            scope,
            tags,
            limit,
        } => {
            let scope_filter = scope.as_deref().map(MemoryScope::parse).transpose()?;
            let query_str = query.join(" ");
            let fetch_limit = if tags.is_empty() { *limit } else { usize::MAX };
            let mut hits = svc
                .search(&query_str, scope_filter.as_ref(), fetch_limit)
                .await;
            if !tags.is_empty() {
                hits.retain(|h| matches_tag_filter(&h.record.tags, tags));
                hits.truncate(*limit);
            }
            if args.json {
                let payload = serde_json::json!({
                    "query": query_str,
                    "scope": scope_filter.as_ref().map(MemoryScope::as_label),
                    "count": hits.len(),
                    "results": hits,
                });
                return Ok(serde_json::to_string_pretty(&payload)?);
            }
            if hits.is_empty() {
                return Ok("No matching memories found.".to_string());
            }
            let mut out = String::new();
            let _ = writeln!(out, "Matches ({}):", hits.len());
            for hit in hits {
                let tag_str = if hit.record.tags.is_empty() {
                    String::new()
                } else {
                    format!(" tags=[{}]", hit.record.tags.join(","))
                };
                let _ = writeln!(
                    out,
                    "- {} [{}] score={:.3}{}: {}",
                    hit.record.id, hit.record.scope, hit.score, tag_str, hit.record.content
                );
            }
            Ok(out.trim_end().to_string())
        }
        MemoryCommand::Get { id } => {
            let found = svc.get(id).await;
            if args.json {
                let payload = match found {
                    Some(rec) => serde_json::json!({ "found": true, "memory": rec }),
                    None => serde_json::json!({ "found": false, "id": id }),
                };
                return Ok(serde_json::to_string_pretty(&payload)?);
            }
            match found {
                Some(rec) => {
                    let mut out = String::new();
                    let _ = writeln!(out, "ID: {}", rec.id);
                    let _ = writeln!(out, "Scope: {}", rec.scope);
                    let _ = writeln!(out, "Source: {}", rec.source_client);
                    let _ = writeln!(out, "Created: {}", rec.created_at.to_rfc3339());
                    let _ = writeln!(out, "Updated: {}", rec.updated_at.to_rfc3339());
                    if !rec.tags.is_empty() {
                        let _ = writeln!(out, "Tags: {}", rec.tags.join(", "));
                    }
                    if rec.dlp_redacted_count > 0 {
                        let _ = writeln!(out, "DLP Redactions: {}", rec.dlp_redacted_count);
                    }
                    let _ = write!(out, "Content: {}", rec.content);
                    Ok(out)
                }
                None => Ok(format!("Memory not found: {id}")),
            }
        }
        MemoryCommand::List { scope, tags, limit } => {
            let scope_filter = scope.as_deref().map(MemoryScope::parse).transpose()?;
            let fetch_limit = if tags.is_empty() { *limit } else { usize::MAX };
            let mut items = svc.list(scope_filter.as_ref(), fetch_limit).await;
            if !tags.is_empty() {
                items.retain(|r| matches_tag_filter(&r.tags, tags));
                items.truncate(*limit);
            }
            if args.json {
                let payload = serde_json::json!({
                    "scope": scope_filter.as_ref().map(MemoryScope::as_label),
                    "count": items.len(),
                    "memories": items,
                });
                return Ok(serde_json::to_string_pretty(&payload)?);
            }
            if items.is_empty() {
                return Ok("No memories stored.".to_string());
            }
            let mut out = String::new();
            let _ = writeln!(out, "Memories ({}):", items.len());
            for rec in items {
                let tag_str = if rec.tags.is_empty() {
                    String::new()
                } else {
                    format!(" tags=[{}]", rec.tags.join(","))
                };
                let _ = writeln!(
                    out,
                    "- {} [{}]{}: {}",
                    rec.id, rec.scope, tag_str, rec.content
                );
            }
            Ok(out.trim_end().to_string())
        }
        MemoryCommand::Forget { id } => {
            let deleted = svc.forget(id).await?;
            if args.json {
                let payload = serde_json::json!({ "deleted": deleted, "id": id });
                return Ok(serde_json::to_string_pretty(&payload)?);
            }
            if deleted {
                Ok(format!("Forgot memory {id}"))
            } else {
                Ok(format!("Memory not found: {id}"))
            }
        }
        MemoryCommand::Stats => {
            let stats = svc.stats().await;
            if args.json {
                return Ok(serde_json::to_string_pretty(&stats)?);
            }
            let mut out = String::new();
            let _ = writeln!(out, "Memory Store Statistics");
            let _ = writeln!(out, "{}", "=".repeat(32));
            let _ = writeln!(out, "Store path:      {}", stats.store_path);
            let _ = writeln!(out, "Total memories:  {}", stats.total_memories);
            let _ = writeln!(out, "Total tags:      {}", stats.total_tags);
            let _ = writeln!(out, "DLP redactions:  {}", stats.total_dlp_redactions);
            let _ = writeln!(out, "Journal entries: {}", stats.journal_entries);
            let _ = writeln!(out, "Store bytes:     {}", stats.store_bytes);
            let _ = write!(out, "Indexed terms:   {}", stats.indexed_terms);
            if !stats.by_scope.is_empty() {
                let _ = writeln!(out, "\nBy scope:");
                for (scope, count) in stats.by_scope {
                    let _ = writeln!(out, "  {scope}: {count}");
                }
            }
            Ok(out.trim_end().to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Cli {
        Cli::try_parse_from(args).expect("CLI parse should succeed")
    }

    #[test]
    fn test_bare_mycel_starts_daemon_backwards_compat() {
        let cli = parse(&["mycel"]);
        assert!(cli.command.is_none());
        match cli.mode() {
            CliMode::Daemon(d) => {
                assert_eq!(d.config, DEFAULT_CONFIG_PATH);
                assert!(!d.dev);
                assert!(!d.verbose);
                assert!(!d.no_local_llm);
                assert!(!d.no_collective);
                assert!(!d.daemon);
            }
            CliMode::Client(_) => panic!("bare mycel must start daemon"),
        }

        let cli_flags = parse(&[
            "mycel",
            "--dev",
            "--verbose",
            "--no-local-llm",
            "--no-collective",
            "--daemon",
            "-c",
            "/tmp/custom.toml",
        ]);
        match cli_flags.mode() {
            CliMode::Daemon(d) => {
                assert_eq!(d.config, "/tmp/custom.toml");
                assert!(d.dev);
                assert!(d.verbose);
                assert!(d.no_local_llm);
                assert!(d.no_collective);
                assert!(d.daemon);
            }
            CliMode::Client(_) => panic!("mycel with daemon flags must start daemon"),
        }
    }

    #[test]
    fn test_serve_alias_starts_daemon_with_same_flags() {
        let cli = parse(&[
            "mycel",
            "serve",
            "--dev",
            "--verbose",
            "--no-local-llm",
            "--no-collective",
            "--daemon",
            "--config",
            "/tmp/serve.toml",
        ]);
        match cli.mode() {
            CliMode::Daemon(d) => {
                assert_eq!(d.config, "/tmp/serve.toml");
                assert!(d.dev);
                assert!(d.verbose);
                assert!(d.no_local_llm);
                assert!(d.no_collective);
                assert!(d.daemon);
            }
            CliMode::Client(_) => panic!("mycel serve must start daemon"),
        }

        // Flags before `serve` also merge cleanly
        let cli_mixed = parse(&["mycel", "--dev", "serve", "--verbose"]);
        match cli_mixed.mode() {
            CliMode::Daemon(d) => {
                assert_eq!(d.config, DEFAULT_CONFIG_PATH);
                assert!(d.dev);
                assert!(d.verbose);
            }
            CliMode::Client(_) => panic!("mycel --dev serve must start daemon"),
        }
    }

    #[test]
    fn test_client_subcommand_parsing() {
        let status = parse(&["mycel", "--socket", "/tmp/custom.sock", "status"]);
        assert_eq!(status.socket.as_deref(), Some("/tmp/custom.sock"));
        assert!(matches!(status.command, Some(Command::Status)));

        let status_after = parse(&["mycel", "status", "--socket", "/tmp/after.sock"]);
        assert_eq!(status_after.socket.as_deref(), Some("/tmp/after.sock"));
        assert!(matches!(status_after.command, Some(Command::Status)));

        let report = parse(&["mycel", "report"]);
        assert!(matches!(report.command, Some(Command::Report)));

        let approve_bump = parse(&["mycel", "approve-spend", "req-1", "bump", "--usd", "12.5"]);
        assert_eq!(
            approve_bump.command,
            Some(Command::ApproveSpend {
                id: "req-1".to_string(),
                choice: SpendDecision::Bump,
                usd: 12.5,
            })
        );

        let approve_deny = parse(&["mycel", "approve-spend", "req-2", "deny"]);
        assert_eq!(
            approve_deny.command,
            Some(Command::ApproveSpend {
                id: "req-2".to_string(),
                choice: SpendDecision::Deny,
                usd: 5.0,
            })
        );

        let providers = parse(&["mycel", "providers"]);
        assert!(matches!(providers.command, Some(Command::Providers)));

        let provider_list = parse(&["mycel", "provider", "list"]);
        assert_eq!(
            provider_list.command,
            Some(Command::Provider(ProviderArgs {
                action: Some(ProviderCommand::List),
                provider: None,
                model: None,
            }))
        );

        let provider_set = parse(&["mycel", "provider", "set", "venice", "llama-3.3-70b"]);
        assert_eq!(
            provider_set.command,
            Some(Command::Provider(ProviderArgs {
                action: Some(ProviderCommand::Set {
                    provider: "venice".to_string(),
                    model: Some("llama-3.3-70b".to_string()),
                }),
                provider: None,
                model: None,
            }))
        );

        let provider_shorthand = parse(&["mycel", "provider", "openrouter", "gpt-4o"]);
        assert_eq!(
            provider_shorthand.command,
            Some(Command::Provider(ProviderArgs {
                action: None,
                provider: Some("openrouter".to_string()),
                model: Some("gpt-4o".to_string()),
            }))
        );

        let mesh_status = parse(&["mycel", "mesh", "status"]);
        assert_eq!(
            mesh_status.command,
            Some(Command::Mesh {
                action: MeshCommand::Status
            })
        );

        let mesh_peers = parse(&["mycel", "mesh", "peers"]);
        assert_eq!(
            mesh_peers.command,
            Some(Command::Mesh {
                action: MeshCommand::Peers
            })
        );

        let mesh_add = parse(&[
            "mycel",
            "mesh",
            "add-device",
            "--endpoint",
            "10.0.0.1:51821",
        ]);
        assert_eq!(
            mesh_add.command,
            Some(Command::Mesh {
                action: MeshCommand::AddDevice {
                    endpoint: Some("10.0.0.1:51821".to_string())
                }
            })
        );

        let mesh_join = parse(&["mycel", "mesh", "join", "mycel-pair-v1:abc"]);
        assert_eq!(
            mesh_join.command,
            Some(Command::Mesh {
                action: MeshCommand::Join {
                    code: Some("mycel-pair-v1:abc".to_string())
                }
            })
        );

        let mesh_pair = parse(&[
            "mycel",
            "mesh",
            "pair",
            "peer-key",
            "--name",
            "laptop",
            "--endpoint",
            "10.0.0.2:51821",
        ]);
        assert_eq!(
            mesh_pair.command,
            Some(Command::Mesh {
                action: MeshCommand::Pair {
                    peer_id: "peer-key".to_string(),
                    name: Some("laptop".to_string()),
                    endpoint: Some("10.0.0.2:51821".to_string()),
                }
            })
        );

        let mesh_sync = parse(&["mycel", "mesh", "sync", "--peer", "peer-key"]);
        assert_eq!(
            mesh_sync.command,
            Some(Command::Mesh {
                action: MeshCommand::Sync {
                    peer: Some("peer-key".to_string())
                }
            })
        );

        let coll_status = parse(&["mycel", "collective", "status"]);
        assert_eq!(
            coll_status.command,
            Some(Command::Collective {
                action: CollectiveCommand::Status
            })
        );

        let coll_patterns = parse(&["mycel", "collective", "patterns"]);
        assert_eq!(
            coll_patterns.command,
            Some(Command::Collective {
                action: CollectiveCommand::Patterns
            })
        );

        let coll_share = parse(&[
            "mycel",
            "collective",
            "share",
            "net-diag",
            "check dns",
            "--category",
            "network",
        ]);
        assert_eq!(
            coll_share.command,
            Some(Command::Collective {
                action: CollectiveCommand::Share {
                    name: "net-diag".to_string(),
                    description: "check dns".to_string(),
                    category: "network".to_string(),
                }
            })
        );

        let init = parse(&["mycel", "init", "--harness", "opencode"]);
        assert_eq!(
            init.command,
            Some(Command::Init {
                harness: Harness::Opencode
            })
        );
        assert!(Cli::try_parse_from(["mycel", "init", "--harness", "unknown"]).is_err());

        let run = parse(&["mycel", "run", "@cloud", "explain", "rust"]);
        assert_eq!(
            run.command,
            Some(Command::Run {
                prompt: vec![
                    "@cloud".to_string(),
                    "explain".to_string(),
                    "rust".to_string()
                ]
            })
        );
        assert!(Cli::try_parse_from(["mycel", "run"]).is_err());

        let chat = parse(&["mycel", "chat"]);
        assert!(matches!(chat.command, Some(Command::Chat)));
    }

    #[test]
    fn test_socket_and_token_discovery() {
        let candidates = [
            "/tmp/mycel-dev.sock",
            "/run/user/1000/mycel/runtime.sock",
            "/run/mycel/runtime.sock",
        ];

        // 1. --socket wins over MYCEL_SOCKET and filesystem probes
        assert_eq!(
            resolve_socket_path_with(
                Some("/tmp/cli.sock"),
                Some("/tmp/env.sock"),
                &candidates,
                |_| true,
            ),
            "/tmp/cli.sock"
        );

        // 2. MYCEL_SOCKET wins over filesystem probes
        assert_eq!(
            resolve_socket_path_with(None, Some("/tmp/env.sock"), &candidates, |_| true),
            "/tmp/env.sock"
        );

        // 3. Auto-discovery selects the first existing candidate
        assert_eq!(
            resolve_socket_path_with(None, None, &candidates, |p| {
                p == "/run/user/1000/mycel/runtime.sock"
            }),
            "/run/user/1000/mycel/runtime.sock"
        );

        // 4. Falls back to default dev socket when none exist
        assert_eq!(
            resolve_socket_path_with(None, None, &candidates, |_| false),
            "/tmp/mycel-dev.sock"
        );

        // 5. Token path derivation & MYCEL_TOKEN_FILE override
        assert_eq!(
            resolve_token_path_with("/tmp/mycel-dev.sock", None),
            PathBuf::from("/tmp/mycel-dev.token")
        );
        assert_eq!(
            resolve_token_path_with("/tmp/mycel-dev.sock", Some("/tmp/override.token")),
            PathBuf::from("/tmp/override.token")
        );

        // 6. Token loading from file vs MYCEL_AUTH_TOKEN override
        let dir = std::env::temp_dir().join(format!("mycel-cli-tok-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let sock_path = dir.join("runtime.sock");
        let tok_path = dir.join("runtime.token");
        std::fs::write(&tok_path, "  file-secret-token\n").unwrap();

        let from_file = load_auth_token_with(&sock_path.to_string_lossy(), None, None);
        assert_eq!(
            from_file,
            LoadedToken {
                token: "file-secret-token".to_string(),
                from_env: false,
            }
        );

        let from_env =
            load_auth_token_with(&sock_path.to_string_lossy(), Some("env-secret-token"), None);
        assert_eq!(
            from_env,
            LoadedToken {
                token: "env-secret-token".to_string(),
                from_env: true,
            }
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_init_harness_snippets() {
        let cases = [
            (
                Harness::ClaudeCode,
                "http://127.0.0.1:11435",
                "~/.claude/settings.json",
                "ANTHROPIC_BASE_URL=http://127.0.0.1:11435",
            ),
            (
                Harness::Codex,
                "http://127.0.0.1:11435/v1",
                "~/.codex/config.toml",
                "OPENAI_BASE_URL=http://127.0.0.1:11435/v1",
            ),
            (
                Harness::Opencode,
                "http://127.0.0.1:11435/v1",
                "~/.config/opencode/opencode.json",
                "@ai-sdk/openai-compatible",
            ),
            (
                Harness::Hermes,
                "http://127.0.0.1:11435/v1",
                "~/.hermes/config.yaml",
                "api_key_env:",
            ),
            (
                Harness::Pi,
                "http://127.0.0.1:11435/v1",
                "~/.pi/agent/models.json",
                "openai-completions",
            ),
            (
                Harness::Openclaw,
                "http://127.0.0.1:11435/v1",
                "~/.openclaw/openclaw.json",
                "openclaw",
            ),
            (
                Harness::Cline,
                "http://127.0.0.1:11435/v1",
                "Cline Provider Settings",
                "OpenAI Compatible",
            ),
            (
                Harness::Goose,
                "http://127.0.0.1:11435/v1",
                "~/.config/goose/config.yaml",
                "GOOSE_PROVIDER",
            ),
        ];

        for (harness, expected_base_url, expected_path, expected_marker) in cases {
            let out = render_init_snippet(harness);
            assert!(
                out.contains(&format!("Mycel Proxy Setup for {}", harness.as_str())),
                "missing header for {}",
                harness.as_str()
            );
            assert!(
                out.contains(&format!("Base URL: {expected_base_url}")),
                "unexpected Base URL for {}: {out}",
                harness.as_str()
            );
            assert!(out.contains("MYCEL_PROXY_API_KEY"));
            assert!(out.contains("listen_addr = \"127.0.0.1:11435\""));
            assert!(
                out.contains(expected_path),
                "missing target path for {}: {out}",
                harness.as_str()
            );
            assert!(
                out.contains(expected_marker),
                "missing marker for {}: {out}",
                harness.as_str()
            );
        }

        let cc = render_init_snippet(Harness::ClaudeCode);
        assert!(cc.contains("ANTHROPIC_BASE_URL=http://127.0.0.1:11435"));
        assert!(cc.contains("ANTHROPIC_API_KEY=$MYCEL_PROXY_API_KEY"));
        assert!(!cc.contains("ANTHROPIC_BASE_URL=http://127.0.0.1:11435/v1"));

        let codex = render_init_snippet(Harness::Codex);
        assert!(codex.contains("OPENAI_BASE_URL=http://127.0.0.1:11435/v1"));
        assert!(codex.contains("OPENAI_API_KEY=$MYCEL_PROXY_API_KEY"));

        assert_eq!(
            parse(&["mycel", "init", "--harness", "claude-code"]).command,
            Some(Command::Init {
                harness: Harness::ClaudeCode
            })
        );
        assert_eq!(
            parse(&["mycel", "init", "--harness", "codex"]).command,
            Some(Command::Init {
                harness: Harness::Codex
            })
        );
    }

    #[test]
    fn test_up_cli_parsing_and_dry_run_config_generation() {
        let default_up = parse(&["mycel", "up"]);
        assert_eq!(
            default_up.command,
            Some(Command::Up(UpArgs {
                config: None,
                port: 11435,
                daily_target: 5.0,
                dry_run: false,
            }))
        );

        let custom_up = parse(&[
            "mycel",
            "up",
            "--config",
            "/tmp/mycel-up-test.toml",
            "--port",
            "12435",
            "--daily-target",
            "12.5",
            "--dry-run",
        ]);
        assert_eq!(
            custom_up.command,
            Some(Command::Up(UpArgs {
                config: Some(PathBuf::from("/tmp/mycel-up-test.toml")),
                port: 12435,
                daily_target: 12.5,
                dry_run: true,
            }))
        );

        let dir = std::env::temp_dir().join(format!("mycel-cli-up-{}", uuid::Uuid::new_v4()));
        let cfg_path = dir.join("nested/config.toml");

        let env_lookup = |key: &str| -> Option<String> {
            match key {
                "VENICE_API_KEY" => Some("venice-secret".to_string()),
                "ANTHROPIC_API_KEY" => Some("sk-ant-secret".to_string()),
                "OPENAI_API_KEY" => Some("sk-openai-secret".to_string()),
                "GEMINI_API_KEY" => Some("gemini-secret".to_string()),
                "DEEPSEEK_API_KEY" => Some("deepseek-secret".to_string()),
                "OPENROUTER_API_KEY" => Some("sk-or-secret".to_string()),
                "GROQ_API_KEY" => Some("groq-secret".to_string()),
                _ => None,
            }
        };

        let dry_args = UpArgs {
            config: Some(cfg_path.clone()),
            port: 11435,
            daily_target: 5.0,
            dry_run: true,
        };
        let dry_report = execute_up_with(&dry_args, cfg_path.clone(), env_lookup).unwrap();
        assert_eq!(dry_report.status, UpWriteStatus::DryRunNew);
        assert!(!cfg_path.exists(), "dry-run must not write config file");
        for expected_id in [
            "venice",
            "anthropic",
            "openai",
            "google",
            "deepseek",
            "openrouter",
            "groq",
        ] {
            assert!(
                dry_report
                    .detected_providers
                    .iter()
                    .any(|p| p.id == expected_id),
                "expected provider {expected_id} to be detected"
            );
        }

        // Generated TOML must parse cleanly into MycelConfig with proxy, daily target, and DLP redact enabled
        let parsed_cfg: crate::config::MycelConfig =
            toml::from_str(&dry_report.rendered_config).expect("generated config must be valid");
        assert!(parsed_cfg.ai.cloud_enabled);
        assert!(parsed_cfg.proxy.enabled);
        assert_eq!(parsed_cfg.proxy.listen_addr, "127.0.0.1:11435");
        assert_eq!(parsed_cfg.proxy.clients.len(), 1);
        assert_eq!(parsed_cfg.proxy.clients[0].key_env, "MYCEL_PROXY_API_KEY");
        assert!((parsed_cfg.router.soft_target_daily_usd - 5.0).abs() < f64::EPSILON);
        assert!(parsed_cfg.dlp.enabled);
        assert_eq!(parsed_cfg.dlp.action, crate::policy::dlp::DlpAction::Redact);

        let dry_text = format_up_report(&dry_report);
        assert!(!dry_text.contains("venice-secret"));
        assert!(!dry_text.contains("sk-ant-secret"));
        assert!(dry_text.contains("mycel serve --daemon"));
        assert!(dry_text.contains("mycel init --harness claude-code|pi|opencode"));

        // Writing creates the file cleanly
        let write_args = UpArgs {
            config: Some(cfg_path.clone()),
            port: 12435,
            daily_target: 7.5,
            dry_run: false,
        };
        let created_report = execute_up_with(&write_args, cfg_path.clone(), env_lookup).unwrap();
        assert_eq!(created_report.status, UpWriteStatus::Created);
        assert!(cfg_path.exists());
        let written_cfg: crate::config::MycelConfig =
            toml::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert_eq!(written_cfg.proxy.listen_addr, "127.0.0.1:12435");
        assert!((written_cfg.router.soft_target_daily_usd - 7.5).abs() < f64::EPSILON);

        // Existing config is NEVER overwritten and tells the user
        std::fs::write(&cfg_path, "# user-custom-config\n").unwrap();
        let preserve_report = execute_up_with(&write_args, cfg_path.clone(), env_lookup).unwrap();
        assert_eq!(preserve_report.status, UpWriteStatus::ExistingPreserved);
        assert_eq!(
            std::fs::read_to_string(&cfg_path).unwrap(),
            "# user-custom-config\n"
        );
        let preserve_text = format_up_report(&preserve_report);
        assert!(preserve_text.contains("not overwritten"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_parse_provider_prefix() {
        assert_eq!(
            parse_provider_prefix("@local what time is it"),
            (LlmProvider::Local, "what time is it")
        );
        assert_eq!(
            parse_provider_prefix("@cloud explain quantum"),
            (LlmProvider::Cloud, "explain quantum")
        );
        assert_eq!(
            parse_provider_prefix("tell me a joke"),
            (LlmProvider::Auto, "tell me a joke")
        );
    }

    #[tokio::test]
    async fn test_send_once_auth_session_and_streaming_chunks() {
        use tokio::net::UnixListener;

        let dir = std::env::temp_dir().join(format!("mycel-cli-ipc-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let sock_path = dir.join("runtime.sock");
        let tok_path = dir.join("runtime.token");
        std::fs::write(&tok_path, "secret-cli-token\n").unwrap();

        let loaded = load_auth_token_with(&sock_path.to_string_lossy(), None, None);
        assert_eq!(loaded.token, "secret-cli-token");

        let listener = UnixListener::bind(&sock_path).unwrap();
        let server_task = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let (r, mut w) = stream.into_split();
            let mut reader = BufReader::new(r);

            let mut line = String::new();
            reader.read_line(&mut line).await.unwrap();
            let auth: IpcRequest = serde_json::from_str(line.trim()).unwrap();
            assert!(matches!(
                auth,
                IpcRequest::Authenticate { ref token } if token == "secret-cli-token"
            ));
            let ok = serde_json::to_string(&IpcResponse::Ok {
                message: "ok".to_string(),
            })
            .unwrap()
                + "\n";
            w.write_all(ok.as_bytes()).await.unwrap();
            w.flush().await.unwrap();

            line.clear();
            reader.read_line(&mut line).await.unwrap();
            let sess: IpcRequest = serde_json::from_str(line.trim()).unwrap();
            assert!(matches!(sess, IpcRequest::SetSession { ref id } if id == "sess-42"));
            w.write_all(ok.as_bytes()).await.unwrap();
            w.flush().await.unwrap();

            line.clear();
            reader.read_line(&mut line).await.unwrap();
            let chat: IpcRequest = serde_json::from_str(line.trim()).unwrap();
            assert!(matches!(
                chat,
                IpcRequest::Chat {
                    ref message,
                    provider: LlmProvider::Cloud
                } if message == "hi"
            ));

            for chunk in ["hello ", "world"] {
                let c = serde_json::to_string(&IpcResponse::ChatChunk {
                    delta: chunk.to_string(),
                })
                .unwrap()
                    + "\n";
                w.write_all(c.as_bytes()).await.unwrap();
            }
            let final_msg = serde_json::to_string(&IpcResponse::Chat {
                response: "hello world".to_string(),
                surface: None,
            })
            .unwrap()
                + "\n";
            w.write_all(final_msg.as_bytes()).await.unwrap();
            w.flush().await.unwrap();
        });

        let resp = send_once(
            &sock_path.to_string_lossy(),
            &IpcRequest::Chat {
                message: "hi".to_string(),
                provider: LlmProvider::Cloud,
            },
            &loaded.token,
            Some("sess-42"),
        )
        .await
        .unwrap();

        match resp {
            IpcResponse::Chat { response, .. } => assert_eq!(response, "hello world"),
            other => panic!("expected Chat response, got {other:?}"),
        }

        server_task.await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_format_spend_report_monthly_and_per_client() {
        use crate::ai::spend::{BudgetPacingState, ClientSpendSummary, SpendReportData};
        use std::collections::{BTreeMap, HashMap};

        let mut by_client = BTreeMap::new();
        by_client.insert(
            "opencode".to_string(),
            ClientSpendSummary {
                requests: 4,
                input_tokens: 1200,
                cached_tokens: 400,
                output_tokens: 300,
                cost_usd: 0.25,
            },
        );

        let report = SpendReportData {
            date: "2026-04-14".to_string(),
            month: "2026-04".to_string(),
            spent_today_usd: 0.25,
            spent_month_usd: 3.75,
            monthly_budget_usd: 25.0,
            in_flight_usd: 0.0,
            velocity_5m_usd: 0.05,
            budget_state: BudgetPacingState::Normal,
            soft_target_daily_usd: 5.0,
            effective_target_daily_usd: 5.0,
            hard_ceiling_daily_usd: 10.0,
            active_grants_usd: 0.0,
            consecutive_failures: 0,
            tiers: HashMap::new(),
            by_client,
            estimated_frontier_baseline_usd: 0.80,
            estimated_savings_usd: 0.55,
        };

        let rendered = format_spend_report(&report, &[]);
        assert!(rendered.contains("Spend month:       $3.7500 / $25.00 [2026-04]"));
        assert!(rendered.contains("Per-client breakdown:"));
        assert!(rendered.contains("opencode"));
        assert!(rendered.contains("reqs=4"));
        assert!(rendered.contains("cached=400"));
        assert!(rendered.contains("cost=$0.2500"));

        // When monthly_budget_usd is 0 and by_client is empty, renders unlimited and omits client section.
        let mut unlimited_report = report;
        unlimited_report.monthly_budget_usd = 0.0;
        unlimited_report.by_client.clear();
        let rendered_unlimited = format_spend_report(&unlimited_report, &[]);
        assert!(rendered_unlimited.contains("Spend month:       $3.7500 (unlimited) [2026-04]"));
        assert!(!rendered_unlimited.contains("Per-client breakdown:"));
    }

    #[test]
    fn test_memory_and_mcp_server_cli_parsing() {
        let search = parse(&[
            "mycel",
            "memory",
            "search",
            "rust",
            "bm25",
            "--scope",
            "project:mycel",
            "--tags",
            "arch,perf",
            "--limit",
            "5",
            "--json",
        ]);
        assert_eq!(
            search.command,
            Some(Command::Memory(MemoryArgs {
                store: None,
                json: true,
                action: MemoryCommand::Search {
                    query: vec!["rust".to_string(), "bm25".to_string()],
                    scope: Some("project:mycel".to_string()),
                    tags: vec!["arch".to_string(), "perf".to_string()],
                    limit: 5,
                },
            }))
        );

        let add = parse(&[
            "mycel",
            "memory",
            "--store",
            "/tmp/mem.jsonl",
            "add",
            "use",
            "jsonl",
            "--scope",
            "workspace:core",
            "--tags",
            "storage",
            "--tags",
            "musl",
            "--json",
        ]);
        assert_eq!(
            add.command,
            Some(Command::Memory(MemoryArgs {
                store: Some(PathBuf::from("/tmp/mem.jsonl")),
                json: true,
                action: MemoryCommand::Add {
                    content: vec!["use".to_string(), "jsonl".to_string()],
                    scope: "workspace:core".to_string(),
                    tags: vec!["storage".to_string(), "musl".to_string()],
                    source: "cli".to_string(),
                },
            }))
        );

        let get = parse(&["mycel", "memory", "get", "abc-123"]);
        assert_eq!(
            get.command,
            Some(Command::Memory(MemoryArgs {
                store: None,
                json: false,
                action: MemoryCommand::Get {
                    id: "abc-123".to_string(),
                },
            }))
        );

        let list = parse(&[
            "mycel", "memory", "list", "--scope", "global", "--limit", "20",
        ]);
        assert_eq!(
            list.command,
            Some(Command::Memory(MemoryArgs {
                store: None,
                json: false,
                action: MemoryCommand::List {
                    scope: Some("global".to_string()),
                    tags: Vec::new(),
                    limit: 20,
                },
            }))
        );

        let forget = parse(&["mycel", "memory", "forget", "abc-123", "--json"]);
        assert_eq!(
            forget.command,
            Some(Command::Memory(MemoryArgs {
                store: None,
                json: true,
                action: MemoryCommand::Forget {
                    id: "abc-123".to_string(),
                },
            }))
        );

        let stats = parse(&["mycel", "memory", "--json", "stats"]);
        assert_eq!(
            stats.command,
            Some(Command::Memory(MemoryArgs {
                store: None,
                json: true,
                action: MemoryCommand::Stats,
            }))
        );

        let mcp = parse(&["mycel", "mcp-server"]);
        assert_eq!(
            mcp.command,
            Some(Command::McpServer(McpServerArgs { store: None }))
        );

        let mcp_custom = parse(&["mycel", "mcp-server", "--store", "/tmp/gw.jsonl"]);
        assert_eq!(
            mcp_custom.command,
            Some(Command::McpServer(McpServerArgs {
                store: Some(PathBuf::from("/tmp/gw.jsonl")),
            }))
        );
    }

    #[tokio::test]
    async fn test_cli_memory_and_gateway_share_same_store() {
        let dir = std::env::temp_dir().join(format!("mycel-cli-mem-{}", uuid::Uuid::new_v4()));
        let store_path = dir.join("memory.jsonl");

        let add_args = MemoryArgs {
            store: Some(store_path.clone()),
            json: true,
            action: MemoryCommand::Add {
                content: vec!["Shared store entry for MCP and CLI".to_string()],
                scope: "project:mycel".to_string(),
                tags: vec!["parity".to_string()],
                source: "cli".to_string(),
            },
        };
        let out = execute_memory_command(&add_args).await.unwrap();
        let added: crate::memory::MemoryRecord = serde_json::from_str(&out).unwrap();

        // Verify McpGateway over the same store path sees the record immediately.
        let svc = MemoryService::open(&store_path).await.unwrap();
        let gw = McpGateway::new(svc);
        let resp_line = gw
            .handle_line(&format!(
                r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"memory_get","arguments":{{"id":"{}"}}}}}}"#,
                added.id
            ))
            .await
            .unwrap();
        let resp: crate::mcp::protocol::JsonRpcResponse = serde_json::from_str(&resp_line).unwrap();
        let call_res: crate::mcp::protocol::CallToolResult =
            serde_json::from_value(resp.result.unwrap()).unwrap();
        let crate::mcp::protocol::ToolContent::Text { text } = &call_res.content[0] else {
            panic!("expected text tool content");
        };
        let parsed: serde_json::Value = serde_json::from_str(text).unwrap();
        assert_eq!(parsed["found"], true);
        assert_eq!(parsed["memory"]["id"], added.id);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_service_cli_parsing() {
        let install_default = parse(&["mycel", "service", "install"]);
        assert_eq!(
            install_default.command,
            Some(Command::Service(ServiceArgs {
                manager: ServiceManagerKind::Auto,
                dry_run: false,
                action: ServiceCommand::Install,
            }))
        );

        let install_systemd_dry = parse(&[
            "mycel",
            "service",
            "install",
            "--manager",
            "systemd",
            "--dry-run",
        ]);
        assert_eq!(
            install_systemd_dry.command,
            Some(Command::Service(ServiceArgs {
                manager: ServiceManagerKind::SystemdUser,
                dry_run: true,
                action: ServiceCommand::Install,
            }))
        );

        let uninstall_launchd = parse(&[
            "mycel",
            "service",
            "--manager",
            "launchd",
            "--dry-run",
            "uninstall",
        ]);
        assert_eq!(
            uninstall_launchd.command,
            Some(Command::Service(ServiceArgs {
                manager: ServiceManagerKind::Launchd,
                dry_run: true,
                action: ServiceCommand::Uninstall,
            }))
        );

        let status_runit = parse(&["mycel", "service", "status", "--manager", "runit"]);
        assert_eq!(
            status_runit.command,
            Some(Command::Service(ServiceArgs {
                manager: ServiceManagerKind::Runit,
                dry_run: false,
                action: ServiceCommand::Status,
            }))
        );

        let install_windows = parse(&["mycel", "service", "install", "--manager", "windows"]);
        assert_eq!(
            install_windows.command,
            Some(Command::Service(ServiceArgs {
                manager: ServiceManagerKind::WindowsTask,
                dry_run: false,
                action: ServiceCommand::Install,
            }))
        );

        assert!(
            Cli::try_parse_from(["mycel", "service", "install", "--manager", "upstart"]).is_err()
        );
    }

    #[test]
    fn test_policy_verify_cli_parsing_and_execution() {
        let parsed_hex = parse(&[
            "mycel",
            "policy",
            "verify",
            "/etc/mycel/org-policy.json",
            "--key",
            "0011223344556677",
        ]);
        assert_eq!(
            parsed_hex.command,
            Some(Command::Policy(PolicyArgs {
                action: PolicyCommand::Verify {
                    bundle_path: PathBuf::from("/etc/mycel/org-policy.json"),
                    key: "0011223344556677".to_string(),
                    json: false,
                },
            }))
        );

        let parsed_file_json = parse(&[
            "mycel",
            "policy",
            "verify",
            "bundle.json",
            "--key",
            "/etc/mycel/org.key",
            "--json",
        ]);
        assert_eq!(
            parsed_file_json.command,
            Some(Command::Policy(PolicyArgs {
                action: PolicyCommand::Verify {
                    bundle_path: PathBuf::from("bundle.json"),
                    key: "/etc/mycel/org.key".to_string(),
                    json: true,
                },
            }))
        );

        // Missing --key fails CLI parsing
        assert!(Cli::try_parse_from(["mycel", "policy", "verify", "bundle.json"]).is_err());

        // End-to-end verification using a temporary bundle + key file
        let dir = std::env::temp_dir().join(format!("mycel-cli-pol-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let bundle_path = dir.join("org-policy.json");
        let key_path = dir.join("org.key");
        let hex_key = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
        std::fs::write(&key_path, format!("{hex_key}\n")).unwrap();
        let key_bytes = crate::policy::resolve_key_bytes(hex_key).unwrap();

        let bundle = crate::policy::OrgPolicyBundle {
            version: 1,
            org_id: "acme-corp".to_string(),
            issued_at_unix: 1_700_000_000,
            expires_at_unix: Some(1_800_000_000),
            max_daily_budget_usd: Some(25.0),
            max_monthly_budget_usd: Some(250.0),
            max_single_call_usd: Some(1.5),
            min_dlp_action: Some(crate::policy::DlpAction::Block),
            allowed_providers: Some(vec!["anthropic".to_string()]),
            denied_models: vec!["gpt-3.5-turbo".to_string()],
            denied_commands: vec!["rm -rf /".to_string()],
        };
        let signed = crate::policy::sign_bundle(&bundle, &key_bytes, "key-v1").unwrap();
        std::fs::write(&bundle_path, serde_json::to_string_pretty(&signed).unwrap()).unwrap();

        let text_out = execute_policy_verify(
            &bundle_path,
            &key_path.to_string_lossy(),
            false,
            1_750_000_000,
        )
        .unwrap();
        assert!(text_out.contains("Org Policy Bundle: VALID"));
        assert!(text_out.contains("Org ID:            acme-corp"));
        assert!(text_out.contains("Min DLP Action:    block"));

        let json_out = execute_policy_verify(&bundle_path, hex_key, true, 1_750_000_000).unwrap();
        let parsed_json: serde_json::Value = serde_json::from_str(&json_out).unwrap();
        assert_eq!(parsed_json["valid"], true);
        assert_eq!(parsed_json["key_id"], "key-v1");
        assert_eq!(parsed_json["bundle"]["org_id"], "acme-corp");

        // Expired at 1_850_000_000 fails
        assert!(execute_policy_verify(&bundle_path, hex_key, false, 1_850_000_000).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
