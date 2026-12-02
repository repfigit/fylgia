//! CLI - Unified client and daemon command-line interface for `fylgia`
//!
//! Bare `fylgia` (with or without daemon flags like `--dev`, `--verbose`, etc.)
//! starts the runtime daemon for backwards compatibility. `fylgia serve`
//! is an explicit alias for starting the daemon. Client subcommands talk to
//! a running daemon over its Unix domain socket using token authentication.

pub mod local_models;
pub mod wire;

use anyhow::{anyhow, bail, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use std::collections::HashMap;
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpStream, UnixStream};

use crate::ipc::{token_path_for_socket, IpcRequest, IpcResponse, LlmProvider};
use crate::mcp::McpGateway;
use crate::memory::{MemoryScope, MemoryService};
use crate::policy::SpendApprovalChoice;
use crate::service::{self, format_action_report, format_status_report, ServiceManagerKind};

pub(crate) const DEFAULT_CONFIG_PATH: &str = "/etc/fylgia/config.toml";
const DEFAULT_FYLGIA_DEV_SOCKET: &str = "/tmp/fylgia-dev.sock";
const DEFAULT_DEV_SOCKET: &str = "/tmp/mycel-dev.sock";
const DEFAULT_PROD_SOCKET: &str = "/run/fylgia/runtime.sock";
const DEFAULT_LEGACY_PROD_SOCKET: &str = "/run/mycel/runtime.sock";
const IPC_TIMEOUT: Duration = Duration::from_secs(120);

const BANNER: &str = r#"
    ███████╗██╗   ██╗██╗      ██████╗ ██╗ █████╗
    ██╔════╝╚██╗ ██╔╝██║     ██╔════╝ ██║██╔══██╗
    █████╗   ╚████╔╝ ██║     ██║  ███╗██║███████║
    ██╔══╝    ╚██╔╝  ██║     ██║   ██║██║██╔══██║
    ██║        ██║   ███████╗╚██████╔╝██║██║  ██║
    ╚═╝        ╚═╝   ╚══════╝ ╚═════╝ ╚═╝╚═╝  ╚═╝

    AI agent governance, memory, and cost-routing sidecar.
"#;

/// Top-level CLI parser for `fylgia`.
#[derive(Parser, Debug, PartialEq)]
#[command(name = "fylgia")]
#[command(about = "Fylgia — AI agent governance, memory, and cost-routing sidecar")]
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

/// Daemon startup flags (accepted on bare `fylgia` and `fylgia serve`).
#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct ServeArgs {
    /// Configuration file path [default: /etc/fylgia/config.toml]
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

/// Subcommands supported by `fylgia`.
#[derive(Subcommand, Debug, PartialEq)]
pub enum Command {
    /// Start the Fylgia runtime daemon (same as bare `fylgia`)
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
    /// Zero-config onboarding: detect API keys and generate ~/.config/fylgia/config.toml
    Up(UpArgs),
    /// Survey installed AI coding harnesses and wire them to Fylgia's loopback proxy
    Wire(wire::WireArgs),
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
    /// Cross-harness Agent Bus & advisory workspace lock commands
    Bus(BusArgs),
    /// Run the local MCP JSON-RPC 2.0 stdio gateway (memory, bus, introspection, optional upstream federation)
    McpServer(McpServerArgs),
    /// Wrap any external stdio MCP server behind Fylgia's DLP, ToolFirewall, Workspace Lock, and audit ledger
    McpProxy(McpProxyArgs),
    /// Manage native OS service installation (systemd, runit, launchd, Windows)
    Service(ServiceArgs),
    /// Inspect and verify signed organization policy bundles
    Policy(PolicyArgs),
    /// Inspect and cryptographically verify the tamper-evident audit ledger
    Audit(AuditArgs),
    /// Live terminal flight recorder for spend, agents, locks, firewall, and audit events
    Watch(WatchArgs),
    /// Print (or open) the tokenized local Flight Recorder Cockpit URL (`http://127.0.0.1:<port>/ui`)
    Ui(UiArgs),
    /// Zero-downtime hot-reload of config.toml (DLP, ToolFirewall, pricing, and org policy bundle)
    Reload(ReloadArgs),
    /// Run a comprehensive local health and configuration drift check
    Doctor(DoctorArgs),
    /// Export local Fylgia config/memory/spend/audit state into an encrypted archive
    Export(ExportArgs),
    /// Restore an encrypted sovereign archive produced by `fylgia export`
    Import(ImportArgs),
    /// Securely wipe and delete local keys, tokens, memory, spend, and peer state
    Nuke(NukeArgs),
}

#[derive(Args, Debug, PartialEq, Eq)]
pub struct AuditArgs {
    #[command(subcommand)]
    pub action: AuditCommand,
}

#[derive(Args, Debug, PartialEq, Eq)]
pub struct WatchArgs {
    /// Print a single snapshot and exit immediately (CI / non-interactive mode)
    #[arg(long)]
    pub once: bool,
    /// Output machine-readable JSON
    #[arg(long)]
    pub json: bool,
    /// Polling refresh interval in milliseconds for live mode [default: 2000]
    #[arg(long, default_value_t = 2000)]
    pub interval_ms: u64,
    /// Number of recent audit events to include [default: 10]
    #[arg(long, default_value_t = 10)]
    pub limit: usize,
    /// Optional explicit path to audit.jsonl
    #[arg(long, value_name = "PATH")]
    pub audit_log: Option<PathBuf>,
}

#[derive(Args, Debug, PartialEq, Eq)]
pub struct UiArgs {
    /// Loopback proxy port [default: 11435]
    #[arg(long, default_value_t = 11435)]
    pub port: u16,
    /// Open the Cockpit URL in the default local browser
    #[arg(long)]
    pub open: bool,
}

#[derive(Args, Debug, PartialEq, Eq)]
pub struct ReloadArgs {
    /// Optional explicit config.toml path to reload
    #[arg(long, value_name = "PATH")]
    pub config: Option<PathBuf>,
}

#[derive(Args, Debug, PartialEq, Eq)]
pub struct DoctorArgs {
    /// Output machine-readable JSON
    #[arg(long)]
    pub json: bool,
    /// Optional explicit config.toml path to inspect
    #[arg(long, value_name = "PATH")]
    pub config: Option<PathBuf>,
    /// Optional explicit audit.jsonl path to verify
    #[arg(long, value_name = "PATH")]
    pub audit_log: Option<PathBuf>,
}

#[derive(Subcommand, Debug, PartialEq, Eq)]
pub enum AuditCommand {
    /// Verify the SHA-256 hash chain integrity of audit.jsonl
    Verify {
        /// Optional path to audit.jsonl [default: local Fylgia/Mycel data dir]
        #[arg(long, value_name = "PATH")]
        path: Option<PathBuf>,
        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Show the most recent governance audit events
    Tail {
        /// Number of recent entries to display [default: 20]
        #[arg(short = 'n', long, default_value_t = 20)]
        lines: usize,
        /// Optional path to audit.jsonl [default: local Fylgia/Mycel data dir]
        #[arg(long, value_name = "PATH")]
        path: Option<PathBuf>,
        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Replay historical audit.jsonl events against a candidate config.toml policy
    Replay {
        /// Optional path to audit.jsonl [default: local Fylgia/Mycel data dir]
        #[arg(long, value_name = "PATH")]
        path: Option<PathBuf>,
        /// Candidate config.toml path to evaluate against historical events
        #[arg(long, value_name = "PATH")]
        config: Option<PathBuf>,
        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Args, Debug, PartialEq, Eq)]
pub struct ExportArgs {
    /// Destination path for the encrypted sovereign archive
    pub output_path: PathBuf,

    /// Environment variable containing the archive encryption passphrase
    #[arg(long, value_name = "VAR")]
    pub passphrase_env: Option<String>,

    /// Optional data directory override to export [default: local Fylgia/Mycel data dirs]
    #[arg(long, value_name = "PATH")]
    pub data_dir: Option<PathBuf>,

    /// Optional config directory override to export [default: ~/.config/fylgia]
    #[arg(long, value_name = "PATH")]
    pub config_dir: Option<PathBuf>,
}

#[derive(Args, Debug, PartialEq, Eq)]
pub struct ImportArgs {
    /// Source path of the encrypted sovereign archive
    pub archive_path: PathBuf,

    /// Environment variable containing the archive decryption passphrase
    #[arg(long, value_name = "VAR")]
    pub passphrase_env: Option<String>,

    /// Destination data directory [default: ~/.local/share/fylgia]
    #[arg(long, value_name = "PATH")]
    pub data_dir: Option<PathBuf>,

    /// Destination config directory for `config/*` archive entries [default: ~/.config/fylgia]
    #[arg(long, value_name = "PATH")]
    pub config_dir: Option<PathBuf>,

    /// Overwrite existing files at the destination
    #[arg(long)]
    pub force: bool,
}

#[derive(Args, Debug, PartialEq, Eq)]
pub struct NukeArgs {
    /// Required explicit confirmation to wipe and delete local state
    #[arg(long)]
    pub confirm: bool,

    /// Preview target files and byte counts without modifying or deleting anything
    #[arg(long)]
    pub dry_run: bool,

    /// Optional data directory override
    #[arg(long, value_name = "PATH")]
    pub data_dir: Option<PathBuf>,

    /// Optional config directory override
    #[arg(long, value_name = "PATH")]
    pub config_dir: Option<PathBuf>,
}

#[derive(Args, Debug, PartialEq)]
pub struct UpArgs {
    /// Target configuration file path [default: ~/.config/fylgia/config.toml]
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

    /// Accept defaults without prompting
    #[arg(short = 'y', long)]
    pub yes: bool,

    /// Never read from stdin
    #[arg(long)]
    pub non_interactive: bool,

    /// Install and enable the native user service
    #[arg(long)]
    pub install_service: bool,

    /// Print a tailored proxy setup snippet for the specified harness
    #[arg(long, value_enum)]
    pub harness: Option<Harness>,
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
    /// Generate an asymmetric Ed25519 org policy signing keypair (0600 private key + hex public key)
    Keygen {
        /// Output path for the PKCS#8 private signing key (0600)
        #[arg(long, value_name = "PATH")]
        out_private: PathBuf,
        /// Output path for the 32-byte hex public verification key
        #[arg(long, value_name = "PATH")]
        out_public: PathBuf,
    },
    /// Sign an unsigned OrgPolicyBundle JSON file using an Ed25519 PKCS#8 private key
    Sign {
        /// Input unsigned OrgPolicyBundle JSON file
        #[arg(long, value_name = "PATH")]
        input: PathBuf,
        /// Path to the Ed25519 PKCS#8 private key file (hex or raw)
        #[arg(long, value_name = "PATH")]
        key: String,
        /// Key identifier embedded in the signed bundle (e.g. org-ed25519-2026)
        #[arg(long, default_value = "org-ed25519-v1")]
        key_id: String,
        /// Destination path for the signed bundle JSON
        #[arg(long, value_name = "PATH")]
        out: PathBuf,
    },
    /// Deterministic dry-run Policy Lab: test DLP & ToolFirewall against a sample text or tool call
    Test {
        /// Optional candidate config.toml path
        #[arg(long, value_name = "PATH")]
        config: Option<PathBuf>,
        /// Optional sample text to run through DlpScanner
        #[arg(long)]
        text: Option<String>,
        /// Optional tool name to run through ToolFirewall
        #[arg(long)]
        tool: Option<String>,
        /// Optional tool arguments JSON string for ToolFirewall evaluation
        #[arg(long, default_value = "{}")]
        args: String,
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
    /// Install native user service for Fylgia sidecar
    Install,
    /// Uninstall native user service for Fylgia sidecar
    Uninstall,
    /// Show native user service installation and runtime status
    Status,
}

#[derive(Args, Debug, PartialEq, Eq)]
pub struct McpServerArgs {
    /// Optional path override for the backing memory JSONL store
    #[arg(long, value_name = "PATH")]
    pub store: Option<PathBuf>,
    /// Federate upstream MCP servers from `[mcp.servers]` under `<server>__<tool>` governance
    #[arg(long)]
    pub federate: bool,
    /// Optional config.toml path override (used for DLP/ToolFirewall/upstream MCP servers)
    #[arg(long, value_name = "PATH")]
    pub config: Option<PathBuf>,
    /// Caller agent ID recorded in audit logs and checked against workspace locks
    #[arg(long, default_value = "mcp")]
    pub agent_id: String,
    /// Opt-in: expose the governed sandboxed `fylgia_exec` MCP execution tool
    #[arg(long)]
    pub enable_exec: bool,
}

#[derive(Args, Debug, PartialEq, Eq)]
pub struct McpProxyArgs {
    /// Logical name for the wrapped upstream MCP server (used in audit logs & optional prefix)
    #[arg(long, default_value = "upstream")]
    pub name: String,
    /// Prefix upstream tool names as `<name>__<tool>` instead of keeping original tool names
    #[arg(long)]
    pub prefix: bool,
    /// Optional config.toml path override (used for DLP/ToolFirewall/audit settings)
    #[arg(long, value_name = "PATH")]
    pub config: Option<PathBuf>,
    /// Caller agent ID recorded in audit logs and checked against workspace locks
    #[arg(long, default_value = "mcp-proxy")]
    pub agent_id: String,
    /// Upstream MCP server command and arguments (after `--`)
    #[arg(required = true, last = true)]
    pub command: Vec<String>,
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
    /// Update an existing memory entry (re-running DLP redaction)
    Update {
        /// Memory UUID
        id: String,
        /// Updated content text
        #[arg(long)]
        content: Option<String>,
        /// Updated scope ('global', 'workspace:<name>', 'project:<name>')
        #[arg(long)]
        scope: Option<String>,
        /// Updated tags (comma-separated or repeated)
        #[arg(long, value_delimiter = ',')]
        tags: Option<Vec<String>>,
    },
    /// Toggle a memory's sovereign sync policy ('device_local' or 'synced')
    SyncPolicy {
        /// Memory UUID
        id: String,
        /// Target policy ('local'/'device_local' or 'synced')
        policy: String,
    },
    /// Delete a memory entry by UUID
    Forget {
        /// Memory UUID
        id: String,
    },
    /// Show memory store statistics
    /// Show memory store statistics
    Stats,
    /// Compact memory.jsonl (remove superseded updates and expired tombstones)
    Compact,
}

#[derive(Args, Debug, PartialEq)]
pub struct BusArgs {
    /// Emit machine-readable JSON output
    #[arg(long, global = true)]
    pub json: bool,

    #[command(subcommand)]
    pub action: BusCommand,
}

#[derive(Subcommand, Debug, PartialEq)]
pub enum BusCommand {
    /// List active agents registered on the live Agent Bus (optionally discovering sibling Herdr panes)
    Agents {
        /// Also probe sibling Herdr workspace panes when `HERDR_ENV=1`
        #[arg(long)]
        discover: bool,
    },
    /// Register an agent on the Agent Bus
    Register {
        /// Agent ID
        agent_id: String,
        /// Harness label (e.g. claude-code, codex, pi, cli)
        #[arg(long, default_value = "cli")]
        harness: String,
        /// Optional workspace path
        #[arg(long)]
        workspace: Option<String>,
    },
    /// Send a DLP-redacted direct or broadcast message
    Send {
        /// Sender agent ID
        #[arg(long, default_value = "cli")]
        from: String,
        /// Optional target agent ID (omit to broadcast)
        #[arg(long)]
        to: Option<String>,
        /// Optional topic
        #[arg(long)]
        topic: Option<String>,
        /// Message body
        #[arg(required = true, num_args = 1..)]
        message: Vec<String>,
    },
    /// Read (or peek) an agent's inbox
    Inbox {
        /// Agent ID
        agent_id: String,
        /// Maximum messages to fetch
        #[arg(long, default_value_t = 20)]
        limit: usize,
        /// Peek without draining inbox
        #[arg(long)]
        peek: bool,
    },
    /// Acquire or renew an advisory workspace lock
    Lock {
        /// Resource or file path
        resource: String,
        /// Owner agent ID
        #[arg(long, default_value = "cli")]
        owner: String,
        /// TTL in seconds [default: 120]
        #[arg(long, default_value_t = 120)]
        ttl: u64,
    },
    /// Release an advisory workspace lock
    Unlock {
        /// Resource or file path
        resource: String,
        /// Owner agent ID
        #[arg(long, default_value = "cli")]
        owner: String,
    },
    /// List active advisory workspace locks
    Locks,
    /// Manage DLP-redacted shared Blackboard key-value entries
    Blackboard {
        #[command(subcommand)]
        action: BlackboardCommand,
    },
    /// Delegate a bounded subtask to another registered agent via ACP
    Delegate {
        /// Delegating agent ID
        #[arg(long, default_value = "cli")]
        from: String,
        /// Target agent ID
        #[arg(long)]
        to: String,
        /// Optional spend cap for this subtask in USD
        #[arg(long)]
        max_cost_usd: Option<f64>,
        /// Optional workspace path to lock for target agent
        #[arg(long)]
        lock: Option<String>,
        /// Subtask description
        #[arg(required = true, num_args = 1..)]
        task: Vec<String>,
    },
    /// List active and historical ACP subtask delegations
    Delegations,
    /// Compact agent_bus.jsonl to live state only
    Compact,
}

#[derive(Subcommand, Debug, PartialEq, Eq)]
pub enum BlackboardCommand {
    /// Write a key-value entry on the shared Blackboard (JSON or string value)
    Set {
        key: String,
        value: String,
        #[arg(long, default_value = "cli")]
        author: String,
    },
    /// Read a Blackboard entry by key
    Get { key: String },
    /// List Blackboard entries, optionally filtered by key prefix
    List {
        #[arg(long)]
        prefix: Option<String>,
    },
    /// Delete a Blackboard entry by key
    Delete { key: String },
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpendDecision {
    Bump,
    #[value(name = "approve-once", alias = "approve_once", alias = "once")]
    ApproveOnce,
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
    /// Revoke a lost or compromised device from trusted_peers.json and record in revoked_peers.json
    Revoke {
        /// Base64 device ID to revoke
        device_id: String,
        /// Optional path to trusted_peers.json (offline revocation)
        #[arg(long, value_name = "PATH")]
        trusted_peers: Option<PathBuf>,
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

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Harness {
    #[value(name = "claude-code", alias = "claude")]
    ClaudeCode,
    Codex,
    Opencode,
    Hermes,
    Pi,
    Openclaw,
    Cline,
    Goose,
    #[value(name = "agy", alias = "antigravity-cli")]
    Agy,
    Grok,
    #[value(name = "cursor-agent", alias = "cursor")]
    CursorAgent,
    Omp,
    Gemini,
    Copilot,
    Devin,
    Droid,
    Kimi,
    Kilo,
    #[value(name = "qodercli")]
    Qodercli,
    Qwen,
    #[value(name = "mastracode")]
    Mastracode,
    Letta,
    #[value(name = "kiro", alias = "kiro-cli")]
    Kiro,
    Amp,
    Maki,
    Muse,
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
            Harness::Agy => "agy",
            Harness::Grok => "grok",
            Harness::CursorAgent => "cursor-agent",
            Harness::Omp => "omp",
            Harness::Gemini => "gemini",
            Harness::Copilot => "copilot",
            Harness::Devin => "devin",
            Harness::Droid => "droid",
            Harness::Kimi => "kimi",
            Harness::Kilo => "kilo",
            Harness::Qodercli => "qodercli",
            Harness::Qwen => "qwen",
            Harness::Mastracode => "mastracode",
            Harness::Letta => "letta",
            Harness::Kiro => "kiro",
            Harness::Amp => "amp",
            Harness::Maki => "maki",
            Harness::Muse => "muse",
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

/// Resolve the Unix socket path from `--socket`, `FYLGIA_SOCKET` (or `MYCEL_SOCKET`), or filesystem discovery.
pub fn resolve_socket_path(cli_socket: Option<&str>) -> String {
    let env_socket = std::env::var("FYLGIA_SOCKET")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var("MYCEL_SOCKET").ok());
    let fylgia_xdg_sock = std::env::var("XDG_RUNTIME_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(|xdg| {
            PathBuf::from(xdg)
                .join("fylgia")
                .join("runtime.sock")
                .to_string_lossy()
                .to_string()
        })
        .unwrap_or_default();
    let default_runtime_sock = crate::config::default_ipc_path();
    let candidates = [
        DEFAULT_FYLGIA_DEV_SOCKET,
        DEFAULT_DEV_SOCKET,
        fylgia_xdg_sock.as_str(),
        default_runtime_sock.as_str(),
        DEFAULT_PROD_SOCKET,
        DEFAULT_LEGACY_PROD_SOCKET,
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
    let env_auth_token = std::env::var("FYLGIA_AUTH_TOKEN")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var("MYCEL_AUTH_TOKEN").ok());
    let env_token_file = std::env::var("FYLGIA_TOKEN_FILE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var("MYCEL_TOKEN_FILE").ok());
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
                message: format!("Fylgia runtime not running. Socket not found: {socket_path}"),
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
        Command::Up(args) => return cmd_up(args).await,
        Command::Wire(args) => return wire::cmd_wire(args),
        Command::Init { harness } => {
            print!("{}", render_init_snippet(*harness));
            return Ok(());
        }
        Command::Memory(args) => return cmd_memory(args).await,
        Command::McpServer(args) => return cmd_mcp_server(args, cli_socket).await,
        Command::McpProxy(args) => return cmd_mcp_proxy(args, cli_socket).await,
        Command::Service(args) => return cmd_service(args),
        Command::Policy(args) => return cmd_policy(args),
        Command::Audit(args) => return cmd_audit(args),
        Command::Ui(args) => return cmd_ui(args),
        Command::Export(args) => return cmd_export(args),
        Command::Import(args) => return cmd_import(args),
        Command::Nuke(args) => return cmd_nuke(args),
        _ => {}
    }

    let socket_path = resolve_socket_path(cli_socket);
    match command {
        Command::Serve(_)
        | Command::Up(_)
        | Command::Wire(_)
        | Command::Init { .. }
        | Command::Memory(_)
        | Command::McpServer(_)
        | Command::McpProxy(_)
        | Command::Service(_)
        | Command::Policy(_)
        | Command::Audit(_)
        | Command::Ui(_)
        | Command::Export(_)
        | Command::Import(_)
        | Command::Nuke(_) => {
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
        Command::Bus(args) => cmd_bus(&socket_path, args).await,
        Command::Watch(args) => cmd_watch(&socket_path, args).await,
        Command::Reload(args) => cmd_reload(&socket_path, args).await,
        Command::Doctor(args) => cmd_doctor(&socket_path, args).await,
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
        PolicyCommand::Keygen {
            out_private,
            out_public,
        } => {
            let (priv_pkcs8, pub_bytes) = crate::policy::generate_ed25519_keypair()?;
            let priv_hex = crate::policy::bundle_to_hex(&priv_pkcs8);
            let pub_hex = crate::policy::bundle_to_hex(&pub_bytes);
            write_secret_file_0600(out_private, &format!("{priv_hex}\n"))?;
            if let Some(parent) = out_public.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            std::fs::write(out_public, format!("{pub_hex}\n"))?;
            println!("Generated Ed25519 org policy signing keypair:");
            println!(
                "  Private key (0600, keep secret): {}",
                out_private.display()
            );
            println!(
                "  Public key  (distribute):        {}",
                out_public.display()
            );
            Ok(())
        }
        PolicyCommand::Sign {
            input,
            key,
            key_id,
            out,
        } => {
            let raw = std::fs::read_to_string(input)
                .with_context(|| format!("failed to read bundle JSON '{}'", input.display()))?;
            let bundle: crate::policy::OrgPolicyBundle =
                serde_json::from_str(&raw).with_context(|| {
                    format!("invalid OrgPolicyBundle JSON in '{}'", input.display())
                })?;
            let priv_bytes = crate::policy::resolve_key_bytes(key)?;
            let signed = crate::policy::sign_bundle_ed25519(&bundle, &priv_bytes, key_id)?;
            if let Some(parent) = out.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            std::fs::write(out, serde_json::to_string_pretty(&signed)?)?;
            println!(
                "Signed org policy bundle '{}' (alg={}, key_id={}) -> {}",
                bundle.org_id,
                signed.algorithm,
                signed.key_id,
                out.display()
            );
            Ok(())
        }
        PolicyCommand::Test {
            config,
            text,
            tool,
            args: tool_args,
            json,
        } => {
            let cfg = load_mcp_governance_config(config.as_deref());
            let dlp = crate::policy::DlpScanner::new(cfg.effective_dlp_config());
            let fw = crate::policy::ToolFirewall::new(
                cfg.proxy.tool_firewall.clone(),
                cfg.policy.denied_commands.clone(),
            );

            let dlp_result = text.as_deref().map(|t| {
                let scan = dlp.scan_str(t);
                serde_json::json!({
                    "enabled": dlp.config().enabled,
                    "action": dlp.config().action.as_str(),
                    "hit_count": scan.hits.len(),
                    "hits": scan.hits.iter().map(|h| h.kind.as_str()).collect::<Vec<_>>(),
                    "redacted_preview": scan.redacted_text,
                })
            });

            let fw_result = tool.as_deref().map(|tname| {
                let call = crate::policy::ExtractedToolCall {
                    id: "dry-run".to_string(),
                    name: tname.to_string(),
                    arguments: tool_args.clone(),
                };
                let verdict = fw.evaluate(&[call]);
                serde_json::json!({
                    "enabled": fw.is_enabled(),
                    "action": verdict.action.as_str(),
                    "blocking": verdict.is_blocking(),
                    "summary": verdict.summary(),
                    "hits": verdict.hits,
                })
            });

            let report = serde_json::json!({
                "dlp": dlp_result,
                "tool_firewall": fw_result,
            });
            if *json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("Fylgia Policy Lab Dry-Run");
                println!("{}", "=".repeat(32));
                if let Some(d) = &report["dlp"].as_object() {
                    println!(
                        "DLP:           action={} hits={} preview={}",
                        d["action"].as_str().unwrap_or("-"),
                        d["hit_count"],
                        d["redacted_preview"].as_str().unwrap_or("")
                    );
                }
                if let Some(f) = &report["tool_firewall"].as_object() {
                    println!(
                        "ToolFirewall:  action={} blocking={} summary={}",
                        f["action"].as_str().unwrap_or("-"),
                        f["blocking"],
                        f["summary"].as_str().unwrap_or("")
                    );
                }
            }
            Ok(())
        }
    }
}

fn cmd_ui(args: &UiArgs) -> Result<()> {
    let token = std::env::var("FYLGIA_PROXY_API_KEY")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            crate::proxy::default_proxy_token_path()
                .and_then(|p| std::fs::read_to_string(p).ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        });
    let url = match token {
        Some(tok) => format!("http://127.0.0.1:{}/ui#token={tok}", args.port),
        None => format!("http://127.0.0.1:{}/ui", args.port),
    };
    println!("Fylgia Local Flight Recorder Cockpit:");
    println!("  {url}");
    if args.open {
        #[cfg(target_os = "macos")]
        let opener = "open";
        #[cfg(not(target_os = "macos"))]
        let opener = "xdg-open";
        let _ = std::process::Command::new(opener).arg(&url).spawn();
    }
    Ok(())
}

async fn cmd_reload(socket_path: &str, args: &ReloadArgs) -> Result<()> {
    let cfg_path = args
        .config
        .as_ref()
        .map(|p| p.to_string_lossy().to_string());
    match send_request(
        socket_path,
        &IpcRequest::ReloadConfig {
            config_path: cfg_path,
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

fn format_unix_utc(ts: i64) -> String {
    chrono::DateTime::from_timestamp(ts, 0)
        .map(|dt| dt.to_rfc3339())
        .unwrap_or_else(|| ts.to_string())
}

fn default_sovereign_data_dir() -> PathBuf {
    let dev_dir = PathBuf::from("./mycel-data");
    if dev_dir.exists() {
        return dev_dir;
    }
    if let Some(data_dir) = dirs::data_dir() {
        let primary = data_dir.join("fylgia");
        if primary.exists() {
            return primary;
        }
        let legacy = data_dir.join("mycel");
        if legacy.exists() {
            return legacy;
        }
        return primary;
    }
    PathBuf::from("/var/lib/mycel")
}

fn default_sovereign_config_dir() -> PathBuf {
    if let Some(home) = dirs::home_dir() {
        let primary = home.join(".config/fylgia");
        if primary.exists() {
            return primary;
        }
        let legacy = home.join(".config/mycel");
        if legacy.exists() {
            return legacy;
        }
        return primary;
    }
    PathBuf::from("/etc/fylgia")
}

fn resolve_export_passphrase<F, R, W>(
    passphrase_env: Option<&str>,
    is_tty: bool,
    env: &F,
    reader: &mut R,
    writer: &mut W,
) -> Result<String>
where
    F: Fn(&str) -> Option<String>,
    R: BufRead,
    W: Write,
{
    if let Some(var_name) = passphrase_env.map(str::trim).filter(|s| !s.is_empty()) {
        let val = env(var_name).filter(|v| !v.is_empty()).ok_or_else(|| {
            anyhow!("Passphrase environment variable '{var_name}' is not set or empty")
        })?;
        return Ok(val);
    }

    if let Some(val) = env("FYLGIA_EXPORT_PASSPHRASE").filter(|v| !v.is_empty()) {
        return Ok(val);
    }

    if !is_tty {
        bail!("Passphrase required: pass --passphrase-env <VAR> or set FYLGIA_EXPORT_PASSPHRASE");
    }

    let first = prompt_line(reader, writer, "Enter archive passphrase: ")?;
    if first.is_empty() {
        bail!("Archive passphrase cannot be empty");
    }
    let second = prompt_line(reader, writer, "Confirm archive passphrase: ")?;
    if first != second {
        bail!("Archive passphrases do not match");
    }
    Ok(first)
}

fn all_default_sovereign_data_dirs() -> Vec<PathBuf> {
    let mut dirs_out = Vec::new();
    let dev_dir = PathBuf::from("./mycel-data");
    if dev_dir.exists() {
        dirs_out.push(dev_dir);
    }
    if let Some(base) = dirs::data_dir() {
        let primary = base.join("fylgia");
        let legacy = base.join("mycel");
        if primary.exists() {
            dirs_out.push(primary);
        }
        if legacy.exists() {
            dirs_out.push(legacy);
        }
    }
    if dirs_out.is_empty() {
        dirs_out.push(default_sovereign_data_dir());
    }
    dirs_out
}

fn default_audit_log_path() -> PathBuf {
    for dir in all_default_sovereign_data_dirs() {
        let cand = dir.join("audit.jsonl");
        if cand.exists() {
            return cand;
        }
    }
    default_sovereign_data_dir().join("audit.jsonl")
}

fn cmd_audit(args: &AuditArgs) -> Result<()> {
    match &args.action {
        AuditCommand::Verify { path, json } => {
            let log_path = path.clone().unwrap_or_else(default_audit_log_path);
            let report = crate::audit::verify_audit_log(&log_path)?;
            if *json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else if report.valid {
                println!(
                    "OK: {} verified ({} total, {} chained, {} legacy unchained)",
                    report.path.display(),
                    report.total_entries,
                    report.chained_entries,
                    report.legacy_unchained_entries
                );
                if let Some(ref head) = report.head_hash {
                    println!("Head SHA-256: {head}");
                }
            } else {
                println!(
                    "TAMPERING DETECTED in {}: {}",
                    report.path.display(),
                    report.first_error.as_deref().unwrap_or("unknown error")
                );
            }
            if !report.valid {
                bail!(
                    "Audit log integrity check failed: {}",
                    report.first_error.unwrap_or_else(|| "invalid chain".into())
                );
            }
            Ok(())
        }
        AuditCommand::Tail { lines, path, json } => {
            let log_path = path.clone().unwrap_or_else(default_audit_log_path);
            let events = crate::audit::tail_audit_log(&log_path, *lines)?;
            if *json {
                println!("{}", serde_json::to_string_pretty(&events)?);
                return Ok(());
            }
            if events.is_empty() {
                println!("No audit events recorded at {}", log_path.display());
                return Ok(());
            }
            for ev in events {
                let detail = ev
                    .detail
                    .as_deref()
                    .map(|d| format!(" | {d}"))
                    .unwrap_or_default();
                println!(
                    "[#{}] {} {:<22} {:<10} client={} model={} cost=${:.5}{}",
                    ev.seq.unwrap_or(0),
                    ev.timestamp_utc,
                    ev.event_type,
                    ev.outcome,
                    ev.client_id,
                    if ev.model.is_empty() { "-" } else { &ev.model },
                    ev.cost_usd,
                    detail,
                );
            }
            Ok(())
        }
        AuditCommand::Replay { path, config, json } => {
            let log_path = path.clone().unwrap_or_else(default_audit_log_path);
            let cfg = load_mcp_governance_config(config.as_deref());
            let events = crate::audit::tail_audit_log(&log_path, 10_000)?;
            let denied_models: Vec<String> = cfg
                .policy
                .denied_models
                .iter()
                .map(|m| m.trim().to_ascii_lowercase())
                .filter(|m| !m.is_empty())
                .collect();
            let allowed_providers: Option<Vec<String>> = cfg
                .policy
                .allowed_providers
                .as_ref()
                .map(|v| v.iter().map(|p| p.trim().to_ascii_lowercase()).collect());

            let mut total = 0usize;
            let mut newly_blocked = 0usize;
            let mut already_blocked = 0usize;
            let mut allowed = 0usize;
            let mut newly_blocked_samples: Vec<serde_json::Value> = Vec::new();

            for ev in &events {
                total += 1;
                let was_blocked = ev.outcome == "blocked";
                let model_lower = ev.model.trim().to_ascii_lowercase();
                let bare_model = model_lower
                    .split_once('/')
                    .map(|(_, r)| r)
                    .unwrap_or(model_lower.as_str());
                let model_hit = !model_lower.is_empty()
                    && denied_models
                        .iter()
                        .any(|d| d == &model_lower || d == bare_model);
                let prov_lower = ev.provider.trim().to_ascii_lowercase();
                let prov_hit = !prov_lower.is_empty()
                    && !prov_lower.starts_with("mcp:")
                    && !matches!(prov_lower.as_str(), "local" | "peer_local")
                    && allowed_providers
                        .as_ref()
                        .is_some_and(|al| !al.iter().any(|p| p == &prov_lower));

                if was_blocked {
                    already_blocked += 1;
                } else if model_hit || prov_hit {
                    newly_blocked += 1;
                    if newly_blocked_samples.len() < 20 {
                        newly_blocked_samples.push(serde_json::json!({
                            "seq": ev.seq,
                            "client_id": ev.client_id,
                            "provider": ev.provider,
                            "model": ev.model,
                            "reason": if model_hit { "denied_model" } else { "disallowed_provider" },
                        }));
                    }
                } else {
                    allowed += 1;
                }
            }

            let summary = serde_json::json!({
                "audit_log": log_path.to_string_lossy(),
                "total_replayed": total,
                "already_blocked": already_blocked,
                "newly_blocked": newly_blocked,
                "allowed": allowed,
                "samples": newly_blocked_samples,
            });
            if *json {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                println!("Fylgia Audit Policy Replay ({})", log_path.display());
                println!("  Total replayed:  {total}");
                println!("  Already blocked: {already_blocked}");
                println!("  Newly blocked:   {newly_blocked}");
                println!("  Allowed:         {allowed}");
            }
            Ok(())
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DoctorCheck {
    pub name: String,
    /// `"ok"`, `"warn"`, or `"fail"`
    pub status: String,
    pub detail: String,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DoctorReport {
    pub ok: bool,
    pub checks: Vec<DoctorCheck>,
}

/// Run a non-mutating health & configuration drift check (`fylgia doctor`).
pub async fn run_doctor(args: &DoctorArgs, socket_path: &str) -> DoctorReport {
    let mut checks = Vec::new();

    // 1. Config file resolution & strict TOML parsing
    let cfg_path = args.config.clone().unwrap_or_else(|| {
        let primary = default_sovereign_config_dir().join("config.toml");
        if primary.exists() {
            return primary;
        }
        if let Some(base) = dirs::config_dir() {
            let legacy = base.join("mycel").join("config.toml");
            if legacy.exists() {
                return legacy;
            }
        }
        primary
    });
    let loaded_cfg = if cfg_path.exists() {
        match crate::config::MycelConfig::load(&cfg_path.to_string_lossy(), false) {
            Ok(cfg) => {
                checks.push(DoctorCheck {
                    name: "config".to_string(),
                    status: "ok".to_string(),
                    detail: format!("Valid config at {}", cfg_path.display()),
                });
                cfg
            }
            Err(e) => {
                checks.push(DoctorCheck {
                    name: "config".to_string(),
                    status: "fail".to_string(),
                    detail: format!("Invalid config at {}: {e}", cfg_path.display()),
                });
                crate::config::MycelConfig::default()
            }
        }
    } else {
        checks.push(DoctorCheck {
            name: "config".to_string(),
            status: "warn".to_string(),
            detail: format!(
                "No config file at {} (using defaults; run `fylgia up`)",
                cfg_path.display()
            ),
        });
        crate::config::MycelConfig::default()
    };

    // 2. Data directories hygiene
    let dirs_found = all_default_sovereign_data_dirs();
    let has_legacy = dirs_found.iter().any(|p| p.ends_with("mycel"));
    let has_canonical = dirs_found.iter().any(|p| p.ends_with("fylgia"));
    let dir_list: Vec<String> = dirs_found.iter().map(|p| p.display().to_string()).collect();
    checks.push(DoctorCheck {
        name: "data_dirs".to_string(),
        status: if has_legacy && has_canonical {
            "warn".to_string()
        } else {
            "ok".to_string()
        },
        detail: if has_legacy && has_canonical {
            format!(
                "Both canonical and legacy data dirs exist: {}",
                dir_list.join(", ")
            )
        } else {
            format!("Active data dir(s): {}", dir_list.join(", "))
        },
    });

    // 3. Daemon IPC liveness & uptime
    match tokio::time::timeout(
        std::time::Duration::from_millis(800),
        send_request(socket_path, &IpcRequest::Status, None),
    )
    .await
    {
        Ok(Ok(IpcResponse::Status {
            version,
            uptime,
            sessions,
            llm_model,
            cloud_spend_usd,
        })) => {
            checks.push(DoctorCheck {
                name: "daemon_ipc".to_string(),
                status: "ok".to_string(),
                detail: format!(
                    "Running v{version} on {socket_path} (uptime={uptime}s, sessions={sessions}, model={llm_model}, spend=${cloud_spend_usd:.4})"
                ),
            });
        }
        _ => {
            checks.push(DoctorCheck {
                name: "daemon_ipc".to_string(),
                status: "warn".to_string(),
                detail: format!("Daemon not reachable at {socket_path}"),
            });
        }
    }

    // 4. Proxy token file permissions (must be 0600 on Unix)
    if let Some(tok_raw) = crate::proxy::default_proxy_token_path() {
        let tok_path = PathBuf::from(tok_raw);
        if tok_path.exists() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = std::fs::metadata(&tok_path)
                    .map(|m| m.permissions().mode() & 0o777)
                    .unwrap_or(0);
                if mode & 0o077 != 0 {
                    checks.push(DoctorCheck {
                        name: "proxy_token".to_string(),
                        status: "fail".to_string(),
                        detail: format!(
                            "{} has overly broad permissions {:o} (expected 0600)",
                            tok_path.display(),
                            mode
                        ),
                    });
                } else {
                    checks.push(DoctorCheck {
                        name: "proxy_token".to_string(),
                        status: "ok".to_string(),
                        detail: format!("{} present (mode {:04o})", tok_path.display(), mode),
                    });
                }
            }
            #[cfg(not(unix))]
            checks.push(DoctorCheck {
                name: "proxy_token".to_string(),
                status: "ok".to_string(),
                detail: format!("{} present", tok_path.display()),
            });
        } else {
            checks.push(DoctorCheck {
                name: "proxy_token".to_string(),
                status: "warn".to_string(),
                detail: format!("Proxy token not yet created at {}", tok_path.display()),
            });
        }
    }

    // 5. Sandbox backend
    let backend = crate::executor::resolve_backend(loaded_cfg.sandbox.backend);
    checks.push(DoctorCheck {
        name: "sandbox_backend".to_string(),
        status: if backend.as_str() == "bwrap" {
            "ok".to_string()
        } else {
            "warn".to_string()
        },
        detail: format!("Resolved sandbox backend: {}", backend.as_str()),
    });

    // 6. Local LLM reachability (non-blocking 1s probe)
    let probe_url = match loaded_cfg.local_backend {
        crate::config::LocalBackend::Ollama | crate::config::LocalBackend::Auto => {
            format!("{}/api/tags", loaded_cfg.ollama_url.trim_end_matches('/'))
        }
        crate::config::LocalBackend::LlamaCpp => {
            format!(
                "{}/v1/models",
                loaded_cfg.llama_cpp_url.trim_end_matches('/')
            )
        }
    };
    let probe_ok = match reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(1))
        .build()
    {
        Ok(c) => c
            .get(&probe_url)
            .send()
            .await
            .is_ok_and(|r| r.status().is_success()),
        Err(_) => false,
    };
    checks.push(DoctorCheck {
        name: "local_llm".to_string(),
        status: if probe_ok {
            "ok".to_string()
        } else {
            "warn".to_string()
        },
        detail: if probe_ok {
            format!(
                "Reachable at {probe_url} (model={})",
                loaded_cfg.local_model
            )
        } else {
            format!("Not reachable at {probe_url}")
        },
    });

    // 7. Tamper-evident audit chain verification
    let audit_path = args
        .audit_log
        .clone()
        .unwrap_or_else(default_audit_log_path);
    if audit_path.exists() {
        match crate::audit::verify_audit_log(&audit_path) {
            Ok(rep) if rep.valid => {
                checks.push(DoctorCheck {
                    name: "audit_chain".to_string(),
                    status: "ok".to_string(),
                    detail: format!(
                        "{} verified ({} total, {} chained)",
                        audit_path.display(),
                        rep.total_entries,
                        rep.chained_entries
                    ),
                });
            }
            Ok(rep) => {
                checks.push(DoctorCheck {
                    name: "audit_chain".to_string(),
                    status: "fail".to_string(),
                    detail: format!(
                        "TAMPERING DETECTED in {}: {}",
                        audit_path.display(),
                        rep.first_error.unwrap_or_else(|| "chain mismatch".into())
                    ),
                });
            }
            Err(e) => {
                checks.push(DoctorCheck {
                    name: "audit_chain".to_string(),
                    status: "fail".to_string(),
                    detail: format!("Failed to read {}: {e}", audit_path.display()),
                });
            }
        }
    } else {
        checks.push(DoctorCheck {
            name: "audit_chain".to_string(),
            status: "ok".to_string(),
            detail: format!("No audit log yet at {}", audit_path.display()),
        });
    }

    // 8. Detected coding harnesses
    let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
    let path_env = std::env::var("PATH").ok();
    let harnesses = wire::detect_installed_harnesses(&home, path_env.as_deref());
    let detected_names: Vec<String> = harnesses
        .iter()
        .filter(|h| h.binary_found || h.config_dir_exists)
        .map(|h| h.harness.as_str().to_string())
        .collect();
    checks.push(DoctorCheck {
        name: "harnesses".to_string(),
        status: "ok".to_string(),
        detail: if detected_names.is_empty() {
            "No external coding harnesses detected".to_string()
        } else {
            format!("Detected: {}", detected_names.join(", "))
        },
    });

    // 9. Sovereign sync & telemetry posture
    checks.push(DoctorCheck {
        name: "sovereignty".to_string(),
        status: "ok".to_string(),
        detail: format!(
            "mesh={}, nostr_relays={}, otlp={}, upstream_gateway={}",
            loaded_cfg.mesh.enabled,
            loaded_cfg.mesh.nostr.relays.len(),
            loaded_cfg.otlp.enabled,
            loaded_cfg.gateway.enabled
        ),
    });

    let ok = checks.iter().all(|c| c.status != "fail");
    DoctorReport { ok, checks }
}

async fn cmd_doctor(socket_path: &str, args: &DoctorArgs) -> Result<()> {
    let report = run_doctor(args, socket_path).await;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("Fylgia Doctor");
        println!("─────────────");
        for check in &report.checks {
            let badge = match check.status.as_str() {
                "ok" => "[OK]  ",
                "warn" => "[WARN]",
                _ => "[FAIL]",
            };
            println!("{badge} {:<18} {}", check.name, check.detail);
        }
        println!(
            "\nOverall: {}",
            if report.ok {
                "HEALTHY"
            } else {
                "ISSUES DETECTED"
            }
        );
    }
    if !report.ok {
        bail!("fylgia doctor detected one or more critical failures");
    }
    Ok(())
}

/// Build a single flight-recorder snapshot for `fylgia watch` (daemon + spend + bus + audit).
pub async fn build_watch_snapshot(
    socket_path: &str,
    audit_log: Option<&Path>,
    limit: usize,
) -> serde_json::Value {
    let ipc_timeout = std::time::Duration::from_millis(800);

    let daemon = match tokio::time::timeout(
        ipc_timeout,
        send_request(socket_path, &IpcRequest::Status, None),
    )
    .await
    {
        Ok(Ok(IpcResponse::Status {
            version,
            uptime,
            sessions,
            llm_model,
            cloud_spend_usd,
        })) => serde_json::json!({
            "running": true,
            "version": version,
            "uptime_secs": uptime,
            "sessions": sessions,
            "llm_model": llm_model,
            "cloud_spend_usd": cloud_spend_usd,
        }),
        _ => serde_json::json!({
            "running": false,
            "socket": socket_path,
        }),
    };

    let spend = match tokio::time::timeout(
        ipc_timeout,
        send_request(socket_path, &IpcRequest::SpendReport, None),
    )
    .await
    {
        Ok(Ok(IpcResponse::SpendReport { report, .. })) => {
            serde_json::to_value(report).unwrap_or(serde_json::Value::Null)
        }
        _ => serde_json::Value::Null,
    };

    let agents = match tokio::time::timeout(
        ipc_timeout,
        send_request(socket_path, &IpcRequest::AgentList, None),
    )
    .await
    {
        Ok(Ok(IpcResponse::AgentList { agents })) => agents,
        _ => Vec::new(),
    };

    let locks = match tokio::time::timeout(
        ipc_timeout,
        send_request(socket_path, &IpcRequest::WorkspaceLockList, None),
    )
    .await
    {
        Ok(Ok(IpcResponse::WorkspaceLocks { locks })) => locks,
        _ => Vec::new(),
    };

    let log_path = audit_log
        .map(PathBuf::from)
        .unwrap_or_else(default_audit_log_path);
    let recent_audit = if log_path.exists() {
        crate::audit::tail_audit_log(&log_path, limit).unwrap_or_default()
    } else {
        Vec::new()
    };

    serde_json::json!({
        "timestamp_utc": chrono::Utc::now().to_rfc3339(),
        "daemon": daemon,
        "spend": spend,
        "agents": agents,
        "locks": locks,
        "recent_audit": recent_audit,
    })
}

fn render_watch_snapshot_text(snap: &serde_json::Value) -> String {
    let mut out = String::new();
    let ts = snap["timestamp_utc"].as_str().unwrap_or("-");
    out.push_str(&format!("=== Fylgia Watch ({ts}) ===\n"));
    if snap["daemon"]["running"].as_bool() == Some(true) {
        out.push_str(&format!(
            "Daemon: RUNNING v{} | uptime={}s | model={} | spend_today=${:.4}\n",
            snap["daemon"]["version"].as_str().unwrap_or("?"),
            snap["daemon"]["uptime_secs"].as_u64().unwrap_or(0),
            snap["daemon"]["llm_model"].as_str().unwrap_or("?"),
            snap["daemon"]["cloud_spend_usd"].as_f64().unwrap_or(0.0),
        ));
    } else {
        out.push_str("Daemon: OFFLINE\n");
    }

    if snap["spend"].is_object() {
        out.push_str(&format!(
            "Budget: state={} | daily=${:.4} / soft=${:.2} / hard=${:.2}\n",
            snap["spend"]["budget_state"].as_str().unwrap_or("unknown"),
            snap["spend"]["spent_today_usd"].as_f64().unwrap_or(0.0),
            snap["spend"]["soft_target_daily_usd"]
                .as_f64()
                .unwrap_or(0.0),
            snap["spend"]["hard_ceiling_daily_usd"]
                .as_f64()
                .unwrap_or(0.0),
        ));
    }

    let agent_count = snap["agents"].as_array().map(|a| a.len()).unwrap_or(0);
    let lock_count = snap["locks"].as_array().map(|a| a.len()).unwrap_or(0);
    out.push_str(&format!(
        "Agent Bus: {agent_count} active agent(s) | {lock_count} active workspace lock(s)\n"
    ));

    if let Some(events) = snap["recent_audit"].as_array() {
        out.push_str(&format!("Recent Audit ({}):\n", events.len()));
        for ev in events {
            out.push_str(&format!(
                "  [#{}] {} {:<20} {:<10} client={} model={} cost=${:.5}\n",
                ev["seq"].as_u64().unwrap_or(0),
                ev["timestamp_utc"].as_str().unwrap_or("-"),
                ev["event_type"].as_str().unwrap_or("-"),
                ev["outcome"].as_str().unwrap_or("-"),
                ev["client_id"].as_str().unwrap_or("-"),
                ev["model"].as_str().unwrap_or("-"),
                ev["cost_usd"].as_f64().unwrap_or(0.0),
            ));
        }
    }
    out
}

async fn cmd_watch(socket_path: &str, args: &WatchArgs) -> Result<()> {
    let snap = build_watch_snapshot(socket_path, args.audit_log.as_deref(), args.limit).await;
    if args.once {
        if args.json {
            println!("{}", serde_json::to_string_pretty(&snap)?);
        } else {
            print!("{}", render_watch_snapshot_text(&snap));
        }
        return Ok(());
    }

    if !args.json {
        print!("{}", render_watch_snapshot_text(&snap));
        println!("Streaming live events (Ctrl+C to exit)...");
    } else {
        println!("{}", serde_json::to_string(&snap)?);
    }

    // Best-effort live IPC event subscription stream alongside periodic refresh.
    // Authenticates with the daemon IPC token first so `Subscribe` is accepted.
    let sock_clone = socket_path.to_string();
    let json_mode = args.json;
    let sub_task = tokio::spawn(async move {
        if let Ok(stream) = tokio::net::UnixStream::connect(&sock_clone).await {
            let (read_half, mut write_half) = stream.into_split();
            let mut lines = tokio::io::BufReader::new(read_half).lines();
            let loaded = load_auth_token(&sock_clone);
            if !loaded.token.is_empty() {
                let auth_req = IpcRequest::Authenticate {
                    token: loaded.token,
                };
                if let Ok(mut auth_line) = serde_json::to_string(&auth_req) {
                    auth_line.push('\n');
                    if write_half.write_all(auth_line.as_bytes()).await.is_err()
                        || write_half.flush().await.is_err()
                    {
                        return;
                    }
                    // Consume auth acknowledgement line before subscribing.
                    let _ = lines.next_line().await;
                }
            }
            let req = IpcRequest::Subscribe { events: None };
            if let Ok(mut line) = serde_json::to_string(&req) {
                line.push('\n');
                if write_half.write_all(line.as_bytes()).await.is_ok()
                    && write_half.flush().await.is_ok()
                {
                    while let Ok(Some(raw)) = lines.next_line().await {
                        if json_mode {
                            println!("{raw}");
                        } else if let Ok(IpcResponse::Event { event }) =
                            serde_json::from_str::<IpcResponse>(&raw)
                        {
                            match event {
                                crate::events::SystemEvent::SpendApprovalRequired {
                                    id,
                                    scope,
                                    reason,
                                    ..
                                } => {
                                    println!(
                                        "[APPROVAL REQUIRED] id={id} scope={scope} reason={reason}\n  -> Run: fylgia approve-spend {id} approve-once|bump|cheap|local|deny"
                                    );
                                }
                                other => {
                                    println!("[EVENT] {other:?}");
                                }
                            }
                        }
                    }
                }
            }
        }
    });

    let mut ticker =
        tokio::time::interval(std::time::Duration::from_millis(args.interval_ms.max(250)));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    ticker.tick().await;

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                break;
            }
            _ = ticker.tick() => {
                let s = build_watch_snapshot(socket_path, args.audit_log.as_deref(), args.limit).await;
                if args.json {
                    println!("{}", serde_json::to_string(&s)?);
                } else {
                    print!("\n{}", render_watch_snapshot_text(&s));
                }
            }
        }
    }

    sub_task.abort();
    Ok(())
}

fn cmd_export(args: &ExportArgs) -> Result<()> {
    let data_dirs: Vec<PathBuf> = match &args.data_dir {
        Some(d) => vec![d.clone()],
        None => all_default_sovereign_data_dirs(),
    };
    let config_dir = args.config_dir.clone().or_else(|| {
        let d = default_sovereign_config_dir();
        d.exists().then_some(d)
    });
    let is_tty = std::io::stdin().is_terminal();
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let mut stdout = std::io::stdout();

    let passphrase = resolve_export_passphrase(
        args.passphrase_env.as_deref(),
        is_tty,
        &|k| std::env::var(k).ok(),
        &mut reader,
        &mut stdout,
    )?;

    let data_dir_refs: Vec<&Path> = data_dirs.iter().map(PathBuf::as_path).collect();
    let report = crate::sync::sovereignty::export_sovereign_archive_with_config(
        &data_dir_refs,
        config_dir.as_deref(),
        &args.output_path,
        &passphrase,
    )?;
    println!(
        "Exported sovereign archive: {}",
        report.output_path.display()
    );
    println!("Files exported: {}", report.files_exported);
    println!("Plaintext bytes: {}", report.total_plaintext_bytes);
    println!("Archive bytes: {} (0600)", report.archive_bytes);
    Ok(())
}

fn cmd_import(args: &ImportArgs) -> Result<()> {
    let data_dir = args
        .data_dir
        .clone()
        .unwrap_or_else(default_sovereign_data_dir);
    let config_dir = args
        .config_dir
        .clone()
        .unwrap_or_else(default_sovereign_config_dir);
    let is_tty = std::io::stdin().is_terminal();
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let mut stdout = std::io::stdout();

    let passphrase = resolve_export_passphrase(
        args.passphrase_env.as_deref(),
        is_tty,
        &|k| std::env::var(k).ok(),
        &mut reader,
        &mut stdout,
    )?;

    let report = crate::sync::sovereignty::import_sovereign_archive(
        &args.archive_path,
        &data_dir,
        Some(&config_dir),
        &passphrase,
        args.force,
    )?;
    println!(
        "Imported sovereign archive: {}",
        report.archive_path.display()
    );
    println!(
        "Files restored: {} ({} bytes)",
        report.files_restored, report.total_bytes_restored
    );
    if report.files_skipped > 0 {
        println!(
            "Files skipped (already exist; pass --force to overwrite): {}",
            report.files_skipped
        );
    }
    Ok(())
}

fn execute_nuke(args: &NukeArgs) -> Result<crate::sync::sovereignty::NukeReport> {
    if !args.confirm && !args.dry_run {
        bail!("Refusing to nuke local state without --confirm (pass --dry-run to preview)");
    }
    let data_dir = args
        .data_dir
        .clone()
        .unwrap_or_else(default_sovereign_data_dir);
    let config_dir = args
        .config_dir
        .clone()
        .unwrap_or_else(default_sovereign_config_dir);
    let mut paths = crate::sync::sovereignty::NukePaths::from_dirs(&data_dir, &config_dir);
    if args.data_dir.is_none() {
        let mem_store = MemoryService::default_store_path();
        if Some(&mem_store) != paths.memory_journal.as_ref() {
            paths.extra_files.push(mem_store);
        }
        // Cover both canonical `~/.local/share/fylgia` and legacy `~/.local/share/mycel`
        // so split-directory upgrades never leave residual ledgers or keys behind.
        for other_dir in all_default_sovereign_data_dirs() {
            if other_dir != data_dir {
                for fname in [
                    "device_key",
                    "memory.jsonl",
                    "cloud_spend.json",
                    "spend.json",
                    "audit.jsonl",
                    "saar_bandit.json",
                    "trusted_peers.json",
                    "revoked_peers.json",
                    "sync_log.jsonl",
                ] {
                    paths.extra_files.push(other_dir.join(fname));
                }
            }
        }
    }
    if args.config_dir.is_none() {
        if let Some(home) = dirs::home_dir() {
            for other_cfg in [home.join(".config/fylgia"), home.join(".config/mycel")] {
                if other_cfg != config_dir {
                    for fname in ["proxy.token", "env", "config.toml"] {
                        paths.extra_files.push(other_cfg.join(fname));
                    }
                }
            }
        }
    }
    crate::sync::sovereignty::nuke_local_state(&paths, args.dry_run)
}

fn cmd_nuke(args: &NukeArgs) -> Result<()> {
    let report = execute_nuke(args)?;
    if report.dry_run {
        println!(
            "Dry run — would wipe {} bytes across existing target(s):",
            report.total_bytes_wiped
        );
    } else {
        println!(
            "Nuked {} target(s) ({} bytes overwritten and deleted):",
            report.wiped_count, report.total_bytes_wiped
        );
    }
    for target in &report.targets {
        if target.existed {
            let status = if report.dry_run {
                "would wipe"
            } else if target.deleted {
                "wiped & deleted"
            } else {
                "untouched"
            };
            println!(
                "  - {} ({} bytes) [{}]",
                target.path.display(),
                target.bytes_wiped,
                status
            );
        }
    }
    Ok(())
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
            uptime,
            sessions,
            llm_model,
            cloud_spend_usd,
        } => {
            println!("Runtime: Running");
            println!("Version: {version}");
            println!("Uptime: {uptime}s");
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

    if !report.by_model.is_empty() {
        let _ = writeln!(out, "\nPer-model breakdown (today):");
        for (model_id, summary) in &report.by_model {
            let _ = writeln!(
                out,
                "  {model_id:<28} reqs={:<6} in={:<8} cached={:<8} out={:<8} cost=${:.4}",
                summary.requests,
                summary.input_tokens,
                summary.cached_tokens,
                summary.output_tokens,
                summary.cost_usd
            );
        }
    }

    if !report.by_repo.is_empty() {
        let _ = writeln!(out, "\nPer-repo breakdown (today):");
        for (repo_id, summary) in &report.by_repo {
            let _ = writeln!(
                out,
                "  {repo_id:<24} reqs={:<6} in={:<8} cached={:<8} out={:<8} cost=${:.4}",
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
                "\nHint: fylgia approve-spend {} bump --usd 5.0",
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
        SpendDecision::ApproveOnce => SpendApprovalChoice::ApproveOnce,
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
        MeshCommand::Revoke {
            device_id,
            trusted_peers,
        } => {
            if let Some(path) = trusted_peers {
                let report = crate::sync::sovereignty::revoke_peer(path, device_id)?;
                print_revoke_report(&report);
                return Ok(());
            }
            if Path::new(socket_path).exists() {
                match send_request(
                    socket_path,
                    &IpcRequest::RevokePeer {
                        device_id: device_id.clone(),
                    },
                    None,
                )
                .await?
                {
                    IpcResponse::PeerRevoked { report } => {
                        print_revoke_report(&report);
                        return Ok(());
                    }
                    IpcResponse::Error { message } => bail!("{message}"),
                    other => bail!("Unexpected response: {other:?}"),
                }
            }
            let fallback_path = default_sovereign_data_dir().join("trusted_peers.json");
            let report = crate::sync::sovereignty::revoke_peer(&fallback_path, device_id)?;
            print_revoke_report(&report);
            Ok(())
        }
    }
}

fn print_revoke_report(report: &crate::sync::sovereignty::RevokeReport) {
    println!("Revoked peer: {}", report.device_id);
    println!(
        "Removed from trusted_peers.json: {}",
        report.removed_from_trusted
    );
    println!("Already revoked: {}", report.already_revoked);
    println!("Revoked list: {}", report.revoked_peers_path.display());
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

#[cfg(test)]
const DEFAULT_OLLAMA_PROBE_ADDR: &str = "127.0.0.1:11434";
#[cfg(test)]
const DEFAULT_LLAMA_SERVER_PROBE_ADDR: &str = "127.0.0.1:8080";
const LOCAL_BACKEND_PROBE_TIMEOUT: Duration = Duration::from_millis(300);
const PROXY_HEALTH_TIMEOUT: Duration = Duration::from_millis(500);

const ONBOARDING_CLOUD_PROVIDERS: &[(&str, &str, &str)] = &[
    ("anthropic", "Anthropic", "ANTHROPIC_API_KEY"),
    ("openai", "OpenAI", "OPENAI_API_KEY"),
    ("venice", "Venice", "VENICE_API_KEY"),
    ("google", "Google Gemini", "GEMINI_API_KEY"),
    ("deepseek", "DeepSeek", "DEEPSEEK_API_KEY"),
    ("openrouter", "OpenRouter", "OPENROUTER_API_KEY"),
    ("groq", "Groq", "GROQ_API_KEY"),
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectedEnvProvider {
    pub id: String,
    pub name: String,
    pub env_var: String,
    pub default_model: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProxyTokenStatus {
    FromEnv,
    ReusedFile,
    CreatedFile,
    DryRunWouldCreate,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LocalBackendsDetected {
    pub ollama_running: bool,
    pub llama_server_running: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProxyHealthStatus {
    Live,
    Unauthorized,
    NotRunning,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpWriteStatus {
    Created,
    Overwritten,
    DryRunNew,
    ExistingPreserved,
    DryRunExisting,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpPaths {
    pub config_path: PathBuf,
    pub proxy_token_path: PathBuf,
    pub env_file_path: PathBuf,
}

impl UpPaths {
    pub fn from_env(config_override: Option<&PathBuf>) -> Result<Self> {
        if let Some(home) = dirs::home_dir() {
            let fylgia_dir = home.join(".config/fylgia");
            return Ok(Self {
                config_path: config_override
                    .cloned()
                    .unwrap_or_else(|| fylgia_dir.join("config.toml")),
                proxy_token_path: fylgia_dir.join("proxy.token"),
                env_file_path: fylgia_dir.join("env"),
            });
        }
        let cfg = config_override.cloned().ok_or_else(|| {
            anyhow!("Unable to determine user home directory; pass --config <PATH>")
        })?;
        let base_dir = cfg
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        Ok(Self {
            config_path: cfg,
            proxy_token_path: base_dir.join("proxy.token"),
            env_file_path: base_dir.join("env"),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectedLocalConfig {
    pub kind: local_models::LocalServerKind,
    pub base_url: String,
    pub model: String,
}

#[derive(Debug, Clone)]
pub struct UpReport {
    pub config_path: PathBuf,
    pub proxy_token_path: PathBuf,
    pub env_file_path: PathBuf,
    pub env_file_written: bool,
    pub env_file_exists: bool,
    pub imported_pi_providers: Vec<(String, String)>,
    pub status: UpWriteStatus,
    pub port: u16,
    pub daily_target_usd: f64,
    pub detected_providers: Vec<DetectedEnvProvider>,
    pub primary_selection: Option<(String, String)>,
    pub discovered_servers: Vec<local_models::DiscoveredLocalServer>,
    pub selected_local: Option<SelectedLocalConfig>,
    pub proxy_token: String,
    pub proxy_token_status: ProxyTokenStatus,
    pub proxy_health: ProxyHealthStatus,
    pub service_report: Option<service::ServiceActionReport>,
    pub service_error: Option<String>,
    pub harness: Option<Harness>,
    pub rendered_config: String,
}

pub fn generate_local_proxy_token() -> String {
    use rand::RngCore;
    use std::fmt::Write as _;

    let mut bytes = [0u8; 16];
    rand::rngs::OsRng.fill_bytes(&mut bytes);
    let mut hex = String::with_capacity(32);
    for b in bytes {
        let _ = write!(hex, "{b:02x}");
    }
    format!("fylgia_local_{hex}")
}

pub(crate) fn write_secret_file_0600(path: &Path, content: &str) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory '{}'", parent.display()))?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(path)
            .with_context(|| format!("failed to open '{}' for writing", path.display()))?;
        file.write_all(content.as_bytes())
            .with_context(|| format!("failed to write '{}'", path.display()))?;
        file.flush()?;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
            .with_context(|| format!("failed to set 0600 permissions on '{}'", path.display()))?;
    }
    #[cfg(not(unix))]
    {
        std::fs::write(path, content)
            .with_context(|| format!("failed to write '{}'", path.display()))?;
    }
    Ok(())
}

fn legacy_mycel_fallback_path(primary_path: &Path, file_name: &str) -> Option<PathBuf> {
    let parent = primary_path.parent()?;
    if parent.exists() {
        return None;
    }
    let is_fylgia_dir = parent.file_name().and_then(|n| n.to_str()) == Some("fylgia")
        && parent
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            == Some(".config");
    if !is_fylgia_dir {
        return None;
    }
    let config_root = parent.parent()?;
    let legacy = config_root.join("mycel").join(file_name);
    legacy.exists().then_some(legacy)
}

pub fn resolve_or_create_proxy_token<F>(
    proxy_token_path: &Path,
    dry_run: bool,
    env: &F,
) -> Result<(String, ProxyTokenStatus)>
where
    F: Fn(&str) -> Option<String>,
{
    for env_var in ["FYLGIA_PROXY_API_KEY", "MYCEL_PROXY_API_KEY"] {
        if let Some(tok) = env(env_var)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
        {
            return Ok((tok, ProxyTokenStatus::FromEnv));
        }
    }

    if proxy_token_path.exists() {
        let existing = std::fs::read_to_string(proxy_token_path)
            .with_context(|| format!("failed to read '{}'", proxy_token_path.display()))?;
        let trimmed = existing.trim();
        if !trimmed.is_empty() {
            return Ok((trimmed.to_string(), ProxyTokenStatus::ReusedFile));
        }
    }

    if let Some(legacy_token_path) = legacy_mycel_fallback_path(proxy_token_path, "proxy.token") {
        let existing = std::fs::read_to_string(&legacy_token_path)
            .with_context(|| format!("failed to read '{}'", legacy_token_path.display()))?;
        let trimmed = existing.trim();
        if !trimmed.is_empty() {
            return Ok((trimmed.to_string(), ProxyTokenStatus::ReusedFile));
        }
    }

    let generated = generate_local_proxy_token();
    if dry_run {
        return Ok((generated, ProxyTokenStatus::DryRunWouldCreate));
    }

    write_secret_file_0600(proxy_token_path, &format!("{generated}\n"))?;
    Ok((generated, ProxyTokenStatus::CreatedFile))
}

fn read_env_file_map(path: &Path) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Ok(raw) = std::fs::read_to_string(path) else {
        return map;
    };
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let body = trimmed.strip_prefix("export ").unwrap_or(trimmed).trim();
        let Some((k, v)) = body.split_once('=') else {
            continue;
        };
        let key = k.trim();
        if key.is_empty() {
            continue;
        }
        let mut val = v.trim();
        if (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
            || (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
        {
            val = &val[1..val.len() - 1];
        }
        let unescaped = val.replace("'\"'\"'", "'");
        if !unescaped.is_empty() {
            map.insert(key.to_string(), unescaped);
        }
    }
    map
}

fn save_env_key_0600(path: &Path, env_var: &str, value: &str) -> Result<()> {
    let mut lines: Vec<String> = if path.exists() {
        std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .map(|l| l.to_string())
            .collect()
    } else {
        vec![
            "# Fylgia provider API keys (generated by `fylgia up`)".to_string(),
            "# Load in shell: . ~/.config/fylgia/env".to_string(),
        ]
    };

    lines.retain(|l| {
        let trimmed = l.trim();
        let body = trimmed.strip_prefix("export ").unwrap_or(trimmed).trim();
        match body.split_once('=') {
            Some((k, _)) => k.trim() != env_var,
            None => true,
        }
    });

    let quoted = format!("'{}'", value.replace('\'', "'\"'\"'"));
    lines.push(format!("{env_var}={quoted}"));
    let mut content = lines.join("\n");
    content.push('\n');
    write_secret_file_0600(path, &content)
}

/// Discovered upstream API key from `~/.pi/agent/auth.json`.
#[derive(Clone, PartialEq, Eq)]
pub struct DiscoveredPiAuthKey {
    pub provider_id: String,
    pub env_var: String,
    pub api_key: String,
}

impl std::fmt::Debug for DiscoveredPiAuthKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscoveredPiAuthKey")
            .field("provider_id", &self.provider_id)
            .field("env_var", &self.env_var)
            .field("api_key", &"[REDACTED]")
            .finish()
    }
}

/// Discover static API keys from a Pi `auth.json` file (`~/.pi/agent/auth.json`).
///
/// Supports `{"<provider>": {"type": "api_key", "key": "..."}}`, `apiKey` /
/// `api_key` fields, or bare string values. Skips OAuth entries, env-var
/// placeholders, and local proxy entries (`fylgia` / `mycel`).
pub fn discover_pi_auth_keys(auth_json_path: &Path) -> Vec<DiscoveredPiAuthKey> {
    let Ok(raw) = std::fs::read_to_string(auth_json_path) else {
        return Vec::new();
    };
    let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return Vec::new();
    };

    let registry = crate::ai::providers::ProviderRegistry::from_config_with_env(
        &crate::config::MycelConfig::default(),
        |_| None,
    );
    let mut provider_env: HashMap<String, String> = HashMap::new();
    for summary in registry.list_summaries() {
        if summary.id != "llama-cpp" && !summary.env_var.is_empty() {
            provider_env.insert(summary.id, summary.env_var);
        }
    }

    let mut by_env: HashMap<String, DiscoveredPiAuthKey> = HashMap::new();
    for (raw_provider, entry) in map {
        let trimmed_raw = raw_provider.trim().to_ascii_lowercase();
        if trimmed_raw.is_empty() || trimmed_raw == "fylgia" || trimmed_raw == "mycel" {
            continue;
        }
        let provider_id = match trimmed_raw.as_str() {
            "gemini" | "google-gemini" => "google",
            "z-ai" => "zai",
            "moonshot" => "moonshotai",
            other => other,
        };
        let Some(env_var) = provider_env.get(provider_id) else {
            continue;
        };

        let raw_key = match entry {
            serde_json::Value::String(s) => Some(s),
            serde_json::Value::Object(obj) => {
                if obj
                    .get("type")
                    .and_then(|v| v.as_str())
                    .is_some_and(|t| t.eq_ignore_ascii_case("oauth"))
                {
                    None
                } else {
                    obj.get("key")
                        .or_else(|| obj.get("apiKey"))
                        .or_else(|| obj.get("api_key"))
                        .and_then(|v| v.as_str())
                        .map(ToString::to_string)
                }
            }
            _ => None,
        };

        let Some(secret) = raw_key
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        else {
            continue;
        };

        if secret.starts_with("env:") || secret.starts_with('$') || secret.starts_with('!') {
            continue;
        }

        let replace = match by_env.get(env_var) {
            None => true,
            Some(existing) => existing.provider_id != trimmed_raw && provider_id == trimmed_raw,
        };
        if replace {
            by_env.insert(
                env_var.clone(),
                DiscoveredPiAuthKey {
                    provider_id: provider_id.to_string(),
                    env_var: env_var.clone(),
                    api_key: secret,
                },
            );
        }
    }

    let mut out: Vec<DiscoveredPiAuthKey> = by_env.into_values().collect();
    out.sort_by(|a, b| a.provider_id.cmp(&b.provider_id));
    out
}

fn default_pi_auth_path() -> Option<PathBuf> {
    dirs::home_dir().map(|h| h.join(".pi/agent/auth.json"))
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

async fn probe_http_status(
    addr: &str,
    path: &str,
    bearer_token: Option<&str>,
    timeout: Duration,
) -> Option<u16> {
    tokio::time::timeout(timeout, async {
        let mut stream = TcpStream::connect(addr).await.ok()?;
        let mut req = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
        if let Some(tok) = bearer_token.map(str::trim).filter(|t| !t.is_empty()) {
            use std::fmt::Write as _;
            let _ = write!(req, "Authorization: Bearer {tok}\r\n");
        }
        req.push_str("\r\n");
        stream.write_all(req.as_bytes()).await.ok()?;
        stream.flush().await.ok()?;

        let mut buf = [0u8; 256];
        let n = stream.read(&mut buf).await.ok()?;
        if n == 0 {
            return None;
        }
        let header_head = String::from_utf8_lossy(&buf[..n]);
        let status_line = header_head.lines().next()?;
        status_line.split_whitespace().nth(1)?.parse::<u16>().ok()
    })
    .await
    .ok()
    .flatten()
}

#[cfg(test)]
pub async fn probe_local_backends_at(
    ollama_addr: &str,
    llama_server_addr: &str,
    timeout: Duration,
) -> LocalBackendsDetected {
    let ollama_fut = async {
        probe_http_status(ollama_addr, "/api/tags", None, timeout)
            .await
            .is_some_and(|code| (200..300).contains(&code))
    };

    let llama_fut = tokio::time::timeout(timeout, async {
        if probe_http_status(llama_server_addr, "/health", None, timeout)
            .await
            .is_some_and(|code| (200..300).contains(&code))
        {
            return true;
        }
        probe_http_status(llama_server_addr, "/v1/models", None, timeout)
            .await
            .is_some_and(|code| (200..300).contains(&code))
    });

    let (ollama_running, llama_res) = tokio::join!(ollama_fut, llama_fut);
    LocalBackendsDetected {
        ollama_running,
        llama_server_running: llama_res.unwrap_or(false),
    }
}

pub async fn probe_proxy_health_addr(
    addr: &str,
    token: &str,
    timeout: Duration,
) -> ProxyHealthStatus {
    match probe_http_status(addr, "/v1/models", Some(token), timeout).await {
        Some(code) if (200..300).contains(&code) => ProxyHealthStatus::Live,
        Some(401 | 403) => ProxyHealthStatus::Unauthorized,
        _ => ProxyHealthStatus::NotRunning,
    }
}

pub async fn probe_proxy_health(port: u16, token: &str, timeout: Duration) -> ProxyHealthStatus {
    probe_proxy_health_addr(&format!("127.0.0.1:{port}"), token, timeout).await
}

fn escape_toml_basic_string(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

pub fn render_up_config(
    port: u16,
    daily_target_usd: f64,
    detected_providers: &[DetectedEnvProvider],
    local_selection: Option<&SelectedLocalConfig>,
    proxy_token: Option<&str>,
    token_from_env: bool,
) -> String {
    use std::fmt::Write as _;

    let mut out = String::new();
    let _ = writeln!(out, "# Fylgia configuration generated by `fylgia up`");
    if !detected_providers.is_empty() {
        let names: Vec<&str> = detected_providers.iter().map(|p| p.id.as_str()).collect();
        let _ = writeln!(out, "# Detected provider keys: {}", names.join(", "));
    }
    let _ = writeln!(out);
    let _ = writeln!(out, "[ai]");
    if let Some(local) = local_selection {
        let _ = writeln!(out, "local_enabled = true");
        let _ = writeln!(out, "local_backend = \"{}\"", local.kind.config_backend());
        match local.kind {
            local_models::LocalServerKind::Ollama => {
                let _ = writeln!(
                    out,
                    "local_url = \"{}\"",
                    escape_toml_basic_string(&local.base_url)
                );
            }
            local_models::LocalServerKind::LmStudio
            | local_models::LocalServerKind::LlamaCpp
            | local_models::LocalServerKind::Omlx => {
                let _ = writeln!(
                    out,
                    "llama_cpp_url = \"{}\"",
                    escape_toml_basic_string(&local.base_url)
                );
            }
        }
        let _ = writeln!(
            out,
            "local_model = \"{}\"",
            escape_toml_basic_string(&local.model)
        );
    } else {
        let _ = writeln!(out, "local_enabled = false");
    }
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
    match proxy_token.filter(|t| !t.trim().is_empty()) {
        Some(tok) if !token_from_env => {
            let escaped = escape_toml_basic_string(tok.trim());
            let _ = writeln!(out, "key = \"{escaped}\"");
        }
        _ => {
            let _ = writeln!(out, "key_env = \"FYLGIA_PROXY_API_KEY\"");
        }
    }
    let _ = writeln!(out, "mode = \"interactive\"");
    out
}

fn prompt_line<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    prompt: &str,
) -> Result<String> {
    write!(writer, "{prompt}")?;
    writer.flush()?;
    let mut line = String::new();
    let n = reader.read_line(&mut line)?;
    if n == 0 {
        return Ok(String::new());
    }
    Ok(line.trim().to_string())
}

fn prompt_yes_no<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    prompt: &str,
    default_yes: bool,
) -> Result<bool> {
    let answer = prompt_line(reader, writer, prompt)?;
    let lower = answer.to_ascii_lowercase();
    if lower.is_empty() {
        return Ok(default_yes);
    }
    Ok(matches!(lower.as_str(), "y" | "yes"))
}

fn prompt_local_model_selection<R: BufRead, W: Write>(
    servers: &[local_models::DiscoveredLocalServer],
    reader: &mut R,
    writer: &mut W,
) -> Result<Option<SelectedLocalConfig>> {
    let mut options: Vec<(&local_models::DiscoveredLocalServer, &str)> = Vec::new();
    for server in servers {
        for model in &server.models {
            options.push((server, model.as_str()));
        }
    }
    if options.is_empty() {
        return Ok(None);
    }

    writeln!(writer, "\nDetected local LLM models:")?;
    for (idx, (server, model)) in options.iter().enumerate() {
        writeln!(
            writer,
            "  {}) {} ({} @ {})",
            idx + 1,
            model,
            server.kind.display_name(),
            server.base_url
        )?;
    }
    let skip_idx = options.len() + 1;
    writeln!(writer, "  {skip_idx}) Skip local LLM (cloud-only)")?;

    let choice = prompt_line(
        reader,
        writer,
        &format!("Select local model [1-{skip_idx}, default 1]: "),
    )?;
    if choice.is_empty() {
        let (server, model) = options[0];
        return Ok(Some(SelectedLocalConfig {
            kind: server.kind,
            base_url: server.base_url.clone(),
            model: model.to_string(),
        }));
    }
    let Ok(num) = choice.parse::<usize>() else {
        return Ok(None);
    };
    if num == 0 || num >= skip_idx {
        return Ok(None);
    }
    let (server, model) = options[num - 1];
    Ok(Some(SelectedLocalConfig {
        kind: server.kind,
        base_url: server.base_url.clone(),
        model: model.to_string(),
    }))
}

fn prompt_ollama_pull_onboarding<R: BufRead, W: Write, P>(
    ollama_server: &local_models::DiscoveredLocalServer,
    hw: &local_models::HardwareProfile,
    reader: &mut R,
    writer: &mut W,
    mut pull_model_fn: P,
) -> Result<Option<SelectedLocalConfig>>
where
    P: FnMut(&str) -> Result<()>,
{
    let recs = local_models::recommend_models(hw);
    writeln!(writer, "\nOllama is running with no models installed.")?;
    writeln!(writer, "{}", local_models::format_hardware_summary(hw))?;
    writeln!(writer, "Recommended models to pull:")?;
    for (idx, rec) in recs.iter().enumerate() {
        writeln!(
            writer,
            "  {}) {} ({}) — {}",
            idx + 1,
            rec.id,
            rec.size_label,
            rec.description
        )?;
    }
    let skip_idx = recs.len() + 1;
    writeln!(writer, "  {skip_idx}) Skip (cloud-only)")?;

    let choice = prompt_line(
        reader,
        writer,
        &format!("Select a model to pull with `ollama pull` [1-{skip_idx}, default {skip_idx}]: "),
    )?;
    if choice.is_empty() {
        return Ok(None);
    }
    let Ok(num) = choice.parse::<usize>() else {
        return Ok(None);
    };
    if num == 0 || num >= skip_idx {
        return Ok(None);
    }
    let chosen = &recs[num - 1];
    writeln!(writer, "Running `ollama pull {}`...", chosen.id)?;
    match pull_model_fn(chosen.id) {
        Ok(()) => Ok(Some(SelectedLocalConfig {
            kind: local_models::LocalServerKind::Ollama,
            base_url: ollama_server.base_url.clone(),
            model: chosen.id.to_string(),
        })),
        Err(err) => {
            writeln!(
                writer,
                "Warning: `ollama pull {}` failed ({err}); continuing without local model.",
                chosen.id
            )?;
            Ok(None)
        }
    }
}

fn prompt_provider_key<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
) -> Result<Option<(String, String)>> {
    writeln!(
        writer,
        "\nNo cloud provider API keys detected in environment."
    )?;
    writeln!(
        writer,
        "Choose a cloud provider to configure (or continue local-only):"
    )?;
    for (idx, (_id, display, env_var)) in ONBOARDING_CLOUD_PROVIDERS.iter().enumerate() {
        writeln!(writer, "  {}) {} ({})", idx + 1, display, env_var)?;
    }
    let local_idx = ONBOARDING_CLOUD_PROVIDERS.len() + 1;
    writeln!(writer, "  {local_idx}) Continue local-only (no cloud key)")?;

    let choice = prompt_line(
        reader,
        writer,
        &format!("Select [1-{local_idx}, default {local_idx}]: "),
    )?;
    if choice.is_empty() {
        return Ok(None);
    }
    let Ok(num) = choice.parse::<usize>() else {
        return Ok(None);
    };
    if num == 0 || num >= local_idx {
        return Ok(None);
    }
    let (_id, display, env_var) = ONBOARDING_CLOUD_PROVIDERS[num - 1];
    let key = prompt_line(
        reader,
        writer,
        &format!("Paste {display} key ({env_var}, leave empty to skip): "),
    )?;
    if key.is_empty() {
        return Ok(None);
    }
    Ok(Some((env_var.to_string(), key)))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub async fn execute_up_with_full_options<F, R, W, S, H, P>(
    args: &UpArgs,
    paths: UpPaths,
    is_tty: bool,
    env: F,
    reader: &mut R,
    prompt_out: &mut W,
    endpoints: &local_models::LocalServerEndpoints,
    proxy_probe_port: u16,
    install_service_fn: S,
    detect_hw_fn: H,
    pull_model_fn: P,
) -> Result<UpReport>
where
    F: Fn(&str) -> Option<String>,
    R: BufRead,
    W: Write,
    S: FnOnce(bool) -> Result<service::ServiceActionReport>,
    H: FnOnce() -> local_models::HardwareProfile,
    P: FnMut(&str) -> Result<()>,
{
    execute_up_with_pi_auth(
        args,
        paths,
        None,
        is_tty,
        env,
        reader,
        prompt_out,
        endpoints,
        proxy_probe_port,
        install_service_fn,
        detect_hw_fn,
        pull_model_fn,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn execute_up_with_pi_auth<F, R, W, S, H, P>(
    args: &UpArgs,
    paths: UpPaths,
    pi_auth_path: Option<&Path>,
    is_tty: bool,
    env: F,
    reader: &mut R,
    prompt_out: &mut W,
    endpoints: &local_models::LocalServerEndpoints,
    proxy_probe_port: u16,
    install_service_fn: S,
    detect_hw_fn: H,
    pull_model_fn: P,
) -> Result<UpReport>
where
    F: Fn(&str) -> Option<String>,
    R: BufRead,
    W: Write,
    S: FnOnce(bool) -> Result<service::ServiceActionReport>,
    H: FnOnce() -> local_models::HardwareProfile,
    P: FnMut(&str) -> Result<()>,
{
    if args.port == 0 {
        bail!("--port must be between 1 and 65535");
    }
    if !args.daily_target.is_finite() || args.daily_target < 0.0 {
        bail!("--daily-target must be a non-negative finite number");
    }

    let interactive = is_tty && !args.non_interactive && !args.yes && !args.dry_run;

    // Step 1 — Auto-generate or load local proxy token
    let (proxy_token, proxy_token_status) =
        resolve_or_create_proxy_token(&paths.proxy_token_path, args.dry_run, &env)?;
    let proxy_key_set = matches!(proxy_token_status, ProxyTokenStatus::FromEnv);

    // Step 2 — Auto-detect cloud env vars, saved env file, Pi auth.json, & local LLM servers
    let mut env_file_map = if paths.env_file_path.exists() {
        read_env_file_map(&paths.env_file_path)
    } else if let Some(legacy_env) = legacy_mycel_fallback_path(&paths.env_file_path, "env") {
        read_env_file_map(&legacy_env)
    } else {
        HashMap::new()
    };
    let mut env_file_written = false;
    if !args.dry_run
        && !proxy_token.is_empty()
        && env_file_map.get("FYLGIA_PROXY_API_KEY").map(String::as_str)
            != Some(proxy_token.as_str())
    {
        save_env_key_0600(&paths.env_file_path, "FYLGIA_PROXY_API_KEY", &proxy_token)?;
        env_file_map.insert("FYLGIA_PROXY_API_KEY".to_string(), proxy_token.clone());
        env_file_written = true;
    }
    let mut imported_pi_providers: Vec<(String, String)> = Vec::new();

    if let Some(auth_path) = pi_auth_path {
        let importable: Vec<DiscoveredPiAuthKey> = discover_pi_auth_keys(auth_path)
            .into_iter()
            .filter(|k| {
                !env_file_map.contains_key(&k.env_var)
                    && env(&k.env_var).map(|v| v.trim().is_empty()).unwrap_or(true)
            })
            .collect();

        if !importable.is_empty() {
            let should_import = if interactive {
                writeln!(
                    prompt_out,
                    "\nDetected existing API keys in {}:",
                    auth_path.display()
                )?;
                for item in &importable {
                    writeln!(prompt_out, "  - {} ({})", item.provider_id, item.env_var)?;
                }
                prompt_yes_no(
                    reader,
                    prompt_out,
                    &format!(
                        "Import these {} key(s) into {} (0600)? [Y/n]: ",
                        importable.len(),
                        paths.env_file_path.display()
                    ),
                    true,
                )?
            } else {
                args.yes && !args.dry_run
            };

            if should_import {
                for item in importable {
                    save_env_key_0600(&paths.env_file_path, &item.env_var, &item.api_key)?;
                    env_file_map.insert(item.env_var.clone(), item.api_key);
                    imported_pi_providers.push((item.provider_id, item.env_var));
                    env_file_written = true;
                }
            }
        }
    }

    let (mut detected_providers, mut primary_selection) =
        detect_env_providers_with(|k| env(k).or_else(|| env_file_map.get(k).cloned()));

    let discovered_servers =
        local_models::discover_local_servers(endpoints, LOCAL_BACKEND_PROBE_TIMEOUT).await;

    // Step 2b — Local model selection / interactive `ollama pull` onboarding
    let first_with_model = discovered_servers.iter().find_map(|s| {
        s.models.first().map(|m| SelectedLocalConfig {
            kind: s.kind,
            base_url: s.base_url.clone(),
            model: m.clone(),
        })
    });

    let selected_local = if first_with_model.is_some() {
        if interactive {
            prompt_local_model_selection(&discovered_servers, reader, prompt_out)?
        } else {
            first_with_model
        }
    } else if interactive {
        if let Some(ollama_srv) = discovered_servers
            .iter()
            .find(|s| s.kind == local_models::LocalServerKind::Ollama && s.models.is_empty())
        {
            let hw = detect_hw_fn();
            prompt_ollama_pull_onboarding(ollama_srv, &hw, reader, prompt_out, pull_model_fn)?
        } else {
            None
        }
    } else {
        None
    };

    if interactive && detected_providers.is_empty() {
        if let Some((env_var, secret_key)) = prompt_provider_key(reader, prompt_out)? {
            save_env_key_0600(&paths.env_file_path, &env_var, &secret_key)?;
            env_file_map.insert(env_var, secret_key);
            env_file_written = true;
            let refreshed =
                detect_env_providers_with(|k| env(k).or_else(|| env_file_map.get(k).cloned()));
            detected_providers = refreshed.0;
            primary_selection = refreshed.1;
        }
    }

    // Step 3 — Render and write config.toml without clobbering existing config
    let rendered_config = render_up_config(
        args.port,
        args.daily_target,
        &detected_providers,
        selected_local.as_ref(),
        Some(&proxy_token),
        proxy_key_set,
    );

    let exists = paths.config_path.exists();
    let status = if args.dry_run {
        if exists {
            UpWriteStatus::DryRunExisting
        } else {
            UpWriteStatus::DryRunNew
        }
    } else if exists {
        let should_overwrite = if interactive {
            prompt_yes_no(
                reader,
                prompt_out,
                &format!(
                    "\nConfig already exists at {}. Overwrite? [y/N]: ",
                    paths.config_path.display()
                ),
                false,
            )?
        } else {
            false
        };
        if should_overwrite {
            write_secret_file_0600(&paths.config_path, &rendered_config)?;
            UpWriteStatus::Overwritten
        } else {
            UpWriteStatus::ExistingPreserved
        }
    } else {
        write_secret_file_0600(&paths.config_path, &rendered_config)?;
        UpWriteStatus::Created
    };

    // Step 4 — Optional native user service installation
    let should_install_service = if args.install_service {
        true
    } else if interactive {
        prompt_yes_no(
            reader,
            prompt_out,
            "\nInstall native user background service? [y/N]: ",
            false,
        )?
    } else {
        false
    };

    let (service_report, service_error) = if should_install_service {
        match install_service_fn(args.dry_run) {
            Ok(rep) => (Some(rep), None),
            Err(err) => (None, Some(err.to_string())),
        }
    } else {
        (None, None)
    };

    // Step 5 — Live health check against proxy /v1/models
    // If we just installed/started the background service, give it up to ~2s to bind.
    let mut proxy_health =
        probe_proxy_health(proxy_probe_port, &proxy_token, PROXY_HEALTH_TIMEOUT).await;
    if service_report.is_some()
        && !args.dry_run
        && matches!(proxy_health, ProxyHealthStatus::NotRunning)
    {
        for _ in 0..10 {
            tokio::time::sleep(Duration::from_millis(200)).await;
            proxy_health =
                probe_proxy_health(proxy_probe_port, &proxy_token, PROXY_HEALTH_TIMEOUT).await;
            if !matches!(proxy_health, ProxyHealthStatus::NotRunning) {
                break;
            }
        }
    }
    let env_file_exists = env_file_written || paths.env_file_path.exists();

    Ok(UpReport {
        config_path: paths.config_path,
        proxy_token_path: paths.proxy_token_path,
        env_file_path: paths.env_file_path,
        env_file_written,
        env_file_exists,
        imported_pi_providers,
        status,
        port: args.port,
        daily_target_usd: args.daily_target,
        detected_providers,
        primary_selection,
        discovered_servers,
        selected_local,
        proxy_token,
        proxy_token_status,
        proxy_health,
        service_report,
        service_error,
        harness: args.harness,
        rendered_config,
    })
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub async fn execute_up_with_options<F, R, W, S>(
    args: &UpArgs,
    paths: UpPaths,
    is_tty: bool,
    env: F,
    reader: &mut R,
    prompt_out: &mut W,
    ollama_addr: &str,
    llama_server_addr: &str,
    proxy_probe_port: u16,
    install_service_fn: S,
) -> Result<UpReport>
where
    F: Fn(&str) -> Option<String>,
    R: BufRead,
    W: Write,
    S: FnOnce(bool) -> Result<service::ServiceActionReport>,
{
    let endpoints = local_models::LocalServerEndpoints {
        ollama_addr: ollama_addr.to_string(),
        lm_studio_addr: String::new(),
        llama_cpp_addr: llama_server_addr.to_string(),
        omlx_addr: String::new(),
    };
    execute_up_with_full_options(
        args,
        paths,
        is_tty,
        env,
        reader,
        prompt_out,
        &endpoints,
        proxy_probe_port,
        install_service_fn,
        local_models::detect_hardware_profile,
        local_models::run_ollama_pull,
    )
    .await
}

#[cfg(test)]
pub fn execute_up_with<F>(args: &UpArgs, default_path: PathBuf, env: F) -> Result<UpReport>
where
    F: Fn(&str) -> Option<String>,
{
    let config_path = args.config.clone().unwrap_or(default_path);
    let base_dir = config_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let paths = UpPaths {
        config_path,
        proxy_token_path: base_dir.join("proxy.token"),
        env_file_path: base_dir.join("env"),
    };
    let mut empty_in = std::io::Cursor::new(Vec::<u8>::new());
    let mut sink = Vec::<u8>::new();

    let fut = execute_up_with_options(
        args,
        paths,
        false,
        env,
        &mut empty_in,
        &mut sink,
        DEFAULT_OLLAMA_PROBE_ADDR,
        DEFAULT_LLAMA_SERVER_PROBE_ADDR,
        args.port,
        |dry| service::install(ServiceManagerKind::Auto, dry),
    );

    match tokio::runtime::Handle::try_current() {
        Ok(handle) => tokio::task::block_in_place(|| handle.block_on(fut)),
        Err(_) => tokio::runtime::Runtime::new()?.block_on(fut),
    }
}

fn standard_mcp_json_snippet() -> String {
    "{\n\
     \x20 \"mcpServers\": {\n\
     \x20   \"fylgia\": {\n\
     \x20     \"command\": \"fylgia\",\n\
     \x20     \"args\": [\"mcp-server\"]\n\
     \x20   }\n\
     \x20 }\n\
     }"
    .to_string()
}

pub fn render_up_harness_snippet(harness: Harness, port: u16, proxy_token: &str) -> String {
    let base_url = match harness {
        Harness::ClaudeCode => format!("http://127.0.0.1:{port}"),
        _ => format!("http://127.0.0.1:{port}/v1"),
    };
    let token_quoted = format!("'{}'", proxy_token.replace('\'', "'\"'\"'"));
    let (target_path, snippet) = match harness {
        Harness::ClaudeCode => (
            "your shell (or ~/.claude/settings.json env block)",
            format!(
                "export FYLGIA_PROXY_API_KEY={token_quoted}\n\
                 export ANTHROPIC_BASE_URL={base_url}\n\
                 export ANTHROPIC_API_KEY=\"$FYLGIA_PROXY_API_KEY\"\n\
                 claude"
            ),
        ),
        Harness::Codex => (
            "your shell (or ~/.codex/config.toml)",
            format!(
                "export FYLGIA_PROXY_API_KEY={token_quoted}\n\
                 export OPENAI_BASE_URL={base_url}\n\
                 export OPENAI_API_KEY=\"$FYLGIA_PROXY_API_KEY\"\n\
                 codex"
            ),
        ),
        Harness::Opencode => (
            "~/.config/opencode/opencode.json",
            format!(
                "export FYLGIA_PROXY_API_KEY={token_quoted}\n\
                 \n\
                 # ~/.config/opencode/opencode.json:\n\
                 {{\n\
                 \x20 \"provider\": {{\n\
                 \x20   \"fylgia\": {{\n\
                 \x20     \"npm\": \"@ai-sdk/openai-compatible\",\n\
                 \x20     \"options\": {{\n\
                 \x20       \"baseURL\": \"{base_url}\",\n\
                 \x20       \"apiKey\": \"{{env:FYLGIA_PROXY_API_KEY}}\"\n\
                 \x20     }},\n\
                 \x20     \"models\": {{ \"auto\": {{ \"name\": \"Fylgia Auto\" }} }}\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 }}"
            ),
        ),
        Harness::Kilo => (
            "~/.config/kilo/kilo.json",
            format!(
                "export FYLGIA_PROXY_API_KEY={token_quoted}\n\
                 \n\
                 # ~/.config/kilo/kilo.json:\n\
                 {{\n\
                 \x20 \"provider\": {{\n\
                 \x20   \"fylgia\": {{\n\
                 \x20     \"npm\": \"@ai-sdk/openai-compatible\",\n\
                 \x20     \"options\": {{\n\
                 \x20       \"baseURL\": \"{base_url}\",\n\
                 \x20       \"apiKey\": \"{{env:FYLGIA_PROXY_API_KEY}}\"\n\
                 \x20     }},\n\
                 \x20     \"models\": {{ \"auto\": {{ \"name\": \"Fylgia Auto\" }} }}\n\
                 \x20   }}\n\
                 \x20 }},\n\
                 \x20 \"mcp\": {{\n\
                 \x20   \"fylgia\": {{\n\
                 \x20     \"type\": \"local\",\n\
                 \x20     \"command\": [\"fylgia\", \"mcp-server\"]\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 }}"
            ),
        ),
        Harness::Hermes => (
            "~/.hermes/config.yaml",
            format!(
                "export FYLGIA_PROXY_API_KEY={token_quoted}\n\
                 \n\
                 # ~/.hermes/config.yaml:\n\
                 model:\n\
                 \x20 provider: custom\n\
                 \x20 base_url: \"{base_url}\"\n\
                 \x20 api_key_env: FYLGIA_PROXY_API_KEY\n\
                 \x20 default: auto"
            ),
        ),
        Harness::Pi => (
            "~/.pi/agent/models.json",
            format!(
                "export FYLGIA_PROXY_API_KEY={token_quoted}\n\
                 \n\
                 # ~/.pi/agent/models.json:\n\
                 {{\n\
                 \x20 \"providers\": {{\n\
                 \x20   \"fylgia\": {{\n\
                 \x20     \"baseUrl\": \"{base_url}\",\n\
                 \x20     \"api\": \"openai-completions\",\n\
                 \x20     \"apiKey\": \"env:FYLGIA_PROXY_API_KEY\",\n\
                 \x20     \"models\": [{{ \"id\": \"auto\" }}]\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 }}"
            ),
        ),
        Harness::Omp => (
            "~/.omp/agent/models.json",
            format!(
                "export FYLGIA_PROXY_API_KEY={token_quoted}\n\
                 \n\
                 # ~/.omp/agent/models.json:\n\
                 {{\n\
                 \x20 \"providers\": {{\n\
                 \x20   \"fylgia\": {{\n\
                 \x20     \"baseUrl\": \"{base_url}\",\n\
                 \x20     \"api\": \"openai-completions\",\n\
                 \x20     \"apiKey\": \"env:FYLGIA_PROXY_API_KEY\",\n\
                 \x20     \"models\": [{{ \"id\": \"auto\" }}]\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 }}"
            ),
        ),
        Harness::Openclaw => (
            "~/.openclaw/openclaw.json",
            format!(
                "export FYLGIA_PROXY_API_KEY={token_quoted}\n\
                 \n\
                 # ~/.openclaw/openclaw.json:\n\
                 {{\n\
                 \x20 \"models\": {{\n\
                 \x20   \"providers\": {{\n\
                 \x20     \"fylgia\": {{\n\
                 \x20       \"baseUrl\": \"{base_url}\",\n\
                 \x20       \"apiKey\": \"${{FYLGIA_PROXY_API_KEY}}\",\n\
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
                "export FYLGIA_PROXY_API_KEY={token_quoted}\n\
                 \n\
                 API Provider: OpenAI Compatible\n\
                 Base URL:     {base_url}\n\
                 API Key:      $FYLGIA_PROXY_API_KEY\n\
                 Model ID:     auto"
            ),
        ),
        Harness::Goose => (
            "~/.config/goose/config.yaml",
            format!(
                "export FYLGIA_PROXY_API_KEY={token_quoted}\n\
                 \n\
                 GOOSE_PROVIDER: openai\n\
                 OPENAI_HOST: \"{base_url}\"\n\
                 OPENAI_API_KEY: \"${{FYLGIA_PROXY_API_KEY}}\"\n\
                 GOOSE_MODEL: auto"
            ),
        ),
        Harness::Agy => (
            "~/.agy/mcp.json (or ~/.config/agy/mcp.json)",
            standard_mcp_json_snippet(),
        ),
        Harness::Grok => (
            "~/.grok/config.toml",
            "[mcp_servers.fylgia]\n\
             command = \"fylgia\"\n\
             args = [\"mcp-server\"]"
                .to_string(),
        ),
        Harness::CursorAgent => (
            "~/.cursor/mcp.json",
            format!(
                "{}\n\
                 \n\
                 # Then enable the MCP server:\n\
                 cursor-agent mcp enable fylgia",
                standard_mcp_json_snippet()
            ),
        ),
        Harness::Gemini => ("~/.gemini/settings.json", standard_mcp_json_snippet()),
        Harness::Copilot => ("~/.copilot/mcp-config.json", standard_mcp_json_snippet()),
        Harness::Devin => ("~/.config/devin/mcp.json", standard_mcp_json_snippet()),
        Harness::Droid => ("~/.factory/mcp.json", standard_mcp_json_snippet()),
        Harness::Kimi => (
            "~/.kimi-code/mcp.json (or ~/.kimi/mcp.json)",
            standard_mcp_json_snippet(),
        ),
        Harness::Qodercli => ("~/.qoder/mcp.json", standard_mcp_json_snippet()),
        Harness::Qwen => (
            "~/.qwen/settings.json",
            format!(
                "{}\n\
                 \n\
                 # Or use OpenAI-compatible env:\n\
                 export FYLGIA_PROXY_API_KEY={token_quoted}\n\
                 export OPENAI_BASE_URL={base_url}\n\
                 export OPENAI_API_KEY=\"$FYLGIA_PROXY_API_KEY\"",
                standard_mcp_json_snippet()
            ),
        ),
        Harness::Mastracode => ("~/.mastracode/mcp.json", standard_mcp_json_snippet()),
        Harness::Letta => ("~/.letta/settings.json", standard_mcp_json_snippet()),
        Harness::Kiro => ("~/.kiro/settings/mcp.json", standard_mcp_json_snippet()),
        Harness::Amp => (
            "~/.config/amp/settings.json",
            "{\n\
             \x20 \"amp.mcpServers\": {\n\
             \x20   \"fylgia\": {\n\
             \x20     \"command\": \"fylgia\",\n\
             \x20     \"args\": [\"mcp-server\"]\n\
             \x20   }\n\
             \x20 }\n\
             }"
            .to_string(),
        ),
        Harness::Maki => ("~/.config/maki/mcp.json", standard_mcp_json_snippet()),
        Harness::Muse => ("~/.config/muse/mcp.json", standard_mcp_json_snippet()),
    };

    format!(
        "Harness snippet ({} -> {target_path}):\n{snippet}\n",
        harness.as_str()
    )
}

pub fn format_up_report(report: &UpReport) -> String {
    use std::fmt::Write as _;

    let mut out = String::new();
    let _ = writeln!(out, "Fylgia Onboarding");
    let _ = writeln!(out, "{}", "=".repeat(40));

    let tok_path_str = report.proxy_token_path.display();
    match report.proxy_token_status {
        ProxyTokenStatus::FromEnv => {
            let _ = writeln!(
                out,
                "Proxy token: using FYLGIA_PROXY_API_KEY from environment"
            );
        }
        ProxyTokenStatus::ReusedFile => {
            let _ = writeln!(out, "Proxy token: reusing {tok_path_str}");
        }
        ProxyTokenStatus::CreatedFile => {
            let _ = writeln!(out, "Proxy token: generated {tok_path_str} (0600)");
        }
        ProxyTokenStatus::DryRunWouldCreate => {
            let _ = writeln!(
                out,
                "Proxy token: dry run — would generate {tok_path_str} (0600)"
            );
        }
    }

    if report.discovered_servers.is_empty() {
        let _ = writeln!(
            out,
            "Local servers: none detected (probed ollama:11434, lm-studio:1234, llama.cpp:8080, omlx:8000)"
        );
    } else {
        let _ = writeln!(out, "Local servers ({}):", report.discovered_servers.len());
        for srv in &report.discovered_servers {
            if srv.models.is_empty() {
                let _ = writeln!(
                    out,
                    "  - {} ({}): 0 models installed",
                    srv.kind.display_name(),
                    srv.base_url
                );
            } else {
                let _ = writeln!(
                    out,
                    "  - {} ({}): {}",
                    srv.kind.display_name(),
                    srv.base_url,
                    srv.models.join(", ")
                );
            }
        }
    }

    match &report.selected_local {
        Some(sel) => {
            let _ = writeln!(
                out,
                "Local model: {} via {} ({})",
                sel.model,
                sel.kind.display_name(),
                sel.base_url
            );
        }
        None => {
            let _ = writeln!(out, "Local model: disabled (cloud-only routing)");
        }
    }

    if report.detected_providers.is_empty() {
        let _ = writeln!(
            out,
            "Cloud providers: none detected (local-only mode; export e.g. ANTHROPIC_API_KEY, OPENAI_API_KEY, VENICE_API_KEY, GEMINI_API_KEY, DEEPSEEK_API_KEY, OPENROUTER_API_KEY, or GROQ_API_KEY)"
        );
    } else {
        let _ = writeln!(
            out,
            "Cloud providers ({}):",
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

    if report.env_file_written {
        if !report.imported_pi_providers.is_empty() {
            let names: Vec<String> = report
                .imported_pi_providers
                .iter()
                .map(|(p, e)| format!("{p} ({e})"))
                .collect();
            let _ = writeln!(
                out,
                "Imported Pi auth keys into {} (0600): {}",
                report.env_file_path.display(),
                names.join(", ")
            );
        } else {
            let _ = writeln!(
                out,
                "Saved provider key to {} (0600)",
                report.env_file_path.display()
            );
        }
    }

    let path_str = report.config_path.display();
    match report.status {
        UpWriteStatus::Created => {
            let _ = writeln!(out, "\nConfig written: {path_str}");
        }
        UpWriteStatus::Overwritten => {
            let _ = writeln!(out, "\nConfig overwritten: {path_str}");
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

    if let Some(svc) = &report.service_report {
        if svc.dry_run {
            let _ = writeln!(out, "\n{}", format_action_report(svc).trim_end());
        } else {
            let _ = writeln!(
                out,
                "Service: installed ({}) -> {}",
                svc.manager.as_str(),
                svc.target_path.display()
            );
        }
    }
    if let Some(err) = &report.service_error {
        let _ = writeln!(out, "\nService install warning: {err}");
    }

    let start_cmd = if report.env_file_exists {
        format!(
            ". {} && fylgia serve --daemon --config {path_str}",
            report.env_file_path.display()
        )
    } else {
        format!("fylgia serve --daemon --config {path_str}")
    };

    match report.proxy_health {
        ProxyHealthStatus::Live => {
            let _ = writeln!(
                out,
                "\n[OK] Proxy live at http://127.0.0.1:{}/v1",
                report.port
            );
        }
        ProxyHealthStatus::Unauthorized => {
            let _ = writeln!(
                out,
                "\n[WARN] Proxy listening on 127.0.0.1:{} but rejected the current token (401). Restart with:\n  {start_cmd}",
                report.port
            );
        }
        ProxyHealthStatus::NotRunning => {
            let _ = writeln!(out, "\nProxy not running yet. Start with:\n  {start_cmd}");
        }
    }

    let _ = writeln!(out);
    if let Some(harness) = report.harness {
        let _ = write!(
            out,
            "{}",
            render_up_harness_snippet(harness, report.port, &report.proxy_token)
        );
    } else {
        let port_flag = if report.port == 11435 {
            String::new()
        } else {
            format!(" --port {}", report.port)
        };
        let _ = writeln!(
            out,
            "Next: run `fylgia wire{port_flag}` to auto-configure installed coding harnesses."
        );
    }

    out
}

async fn cmd_up(args: &UpArgs) -> Result<()> {
    let paths = UpPaths::from_env(args.config.as_ref())?;
    let is_tty = std::io::stdin().is_terminal();
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let mut stdout = std::io::stdout();

    let endpoints = local_models::LocalServerEndpoints::default();
    let pi_auth = default_pi_auth_path();
    let report = execute_up_with_pi_auth(
        args,
        paths,
        pi_auth.as_deref(),
        is_tty,
        |k| std::env::var(k).ok(),
        &mut reader,
        &mut stdout,
        &endpoints,
        args.port,
        |dry| service::install(ServiceManagerKind::Auto, dry),
        local_models::detect_hardware_profile,
        local_models::run_ollama_pull,
    )
    .await?;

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
             export ANTHROPIC_API_KEY=$FYLGIA_PROXY_API_KEY\n\
             claude"
                .to_string(),
        ),
        Harness::Codex => (
            "your shell (or ~/.codex/config.toml)",
            format!(
                "export OPENAI_BASE_URL={base_url}\n\
                 export OPENAI_API_KEY=$FYLGIA_PROXY_API_KEY\n\
                 codex"
            ),
        ),
        Harness::Opencode => (
            "~/.config/opencode/opencode.json",
            format!(
                "{{\n\
                 \x20 \"provider\": {{\n\
                 \x20   \"fylgia\": {{\n\
                 \x20     \"npm\": \"@ai-sdk/openai-compatible\",\n\
                 \x20     \"options\": {{\n\
                 \x20       \"baseURL\": \"{base_url}\",\n\
                 \x20       \"apiKey\": \"{{env:FYLGIA_PROXY_API_KEY}}\"\n\
                 \x20     }},\n\
                 \x20     \"models\": {{ \"auto\": {{ \"name\": \"Fylgia Auto\" }} }}\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 }}"
            ),
        ),
        Harness::Kilo => (
            "~/.config/kilo/kilo.json",
            format!(
                "{{\n\
                 \x20 \"provider\": {{\n\
                 \x20   \"fylgia\": {{\n\
                 \x20     \"npm\": \"@ai-sdk/openai-compatible\",\n\
                 \x20     \"options\": {{\n\
                 \x20       \"baseURL\": \"{base_url}\",\n\
                 \x20       \"apiKey\": \"{{env:FYLGIA_PROXY_API_KEY}}\"\n\
                 \x20     }},\n\
                 \x20     \"models\": {{ \"auto\": {{ \"name\": \"Fylgia Auto\" }} }}\n\
                 \x20   }}\n\
                 \x20 }},\n\
                 \x20 \"mcp\": {{\n\
                 \x20   \"fylgia\": {{\n\
                 \x20     \"type\": \"local\",\n\
                 \x20     \"command\": [\"fylgia\", \"mcp-server\"]\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 }}"
            ),
        ),
        Harness::Hermes => (
            "~/.hermes/config.yaml",
            format!(
                "model:\n\
                 \x20 provider: custom\n\
                 \x20 base_url: \"{base_url}\"\n\
                 \x20 api_key_env: FYLGIA_PROXY_API_KEY\n\
                 \x20 default: auto"
            ),
        ),
        Harness::Pi => (
            "~/.pi/agent/models.json",
            format!(
                "{{\n\
                 \x20 \"providers\": {{\n\
                 \x20   \"fylgia\": {{\n\
                 \x20     \"baseUrl\": \"{base_url}\",\n\
                 \x20     \"api\": \"openai-completions\",\n\
                 \x20     \"apiKey\": \"env:FYLGIA_PROXY_API_KEY\",\n\
                 \x20     \"models\": [{{ \"id\": \"auto\" }}]\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 }}"
            ),
        ),
        Harness::Omp => (
            "~/.omp/agent/models.json",
            format!(
                "{{\n\
                 \x20 \"providers\": {{\n\
                 \x20   \"fylgia\": {{\n\
                 \x20     \"baseUrl\": \"{base_url}\",\n\
                 \x20     \"api\": \"openai-completions\",\n\
                 \x20     \"apiKey\": \"env:FYLGIA_PROXY_API_KEY\",\n\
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
                 \x20     \"fylgia\": {{\n\
                 \x20       \"baseUrl\": \"{base_url}\",\n\
                 \x20       \"apiKey\": \"${{FYLGIA_PROXY_API_KEY}}\",\n\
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
                 API Key:      $FYLGIA_PROXY_API_KEY\n\
                 Model ID:     auto"
            ),
        ),
        Harness::Goose => (
            "~/.config/goose/config.yaml",
            format!(
                "GOOSE_PROVIDER: openai\n\
                 OPENAI_HOST: \"{base_url}\"\n\
                 OPENAI_API_KEY: \"${{FYLGIA_PROXY_API_KEY}}\"\n\
                 GOOSE_MODEL: auto"
            ),
        ),
        Harness::Agy => (
            "~/.agy/mcp.json (or ~/.config/agy/mcp.json)",
            standard_mcp_json_snippet(),
        ),
        Harness::Grok => (
            "~/.grok/config.toml",
            "[mcp_servers.fylgia]\n\
             command = \"fylgia\"\n\
             args = [\"mcp-server\"]"
                .to_string(),
        ),
        Harness::CursorAgent => (
            "~/.cursor/mcp.json",
            format!(
                "{}\n\
                 \n\
                 # Then enable the MCP server:\n\
                 cursor-agent mcp enable fylgia",
                standard_mcp_json_snippet()
            ),
        ),
        Harness::Gemini => ("~/.gemini/settings.json", standard_mcp_json_snippet()),
        Harness::Copilot => ("~/.copilot/mcp-config.json", standard_mcp_json_snippet()),
        Harness::Devin => ("~/.config/devin/mcp.json", standard_mcp_json_snippet()),
        Harness::Droid => ("~/.factory/mcp.json", standard_mcp_json_snippet()),
        Harness::Kimi => (
            "~/.kimi-code/mcp.json (or ~/.kimi/mcp.json)",
            standard_mcp_json_snippet(),
        ),
        Harness::Qodercli => ("~/.qoder/mcp.json", standard_mcp_json_snippet()),
        Harness::Qwen => (
            "~/.qwen/settings.json",
            format!(
                "{}\n\
                 \n\
                 # Or use OpenAI-compatible env:\n\
                 export OPENAI_BASE_URL={base_url}\n\
                 export OPENAI_API_KEY=$FYLGIA_PROXY_API_KEY",
                standard_mcp_json_snippet()
            ),
        ),
        Harness::Mastracode => ("~/.mastracode/mcp.json", standard_mcp_json_snippet()),
        Harness::Letta => ("~/.letta/settings.json", standard_mcp_json_snippet()),
        Harness::Kiro => ("~/.kiro/settings/mcp.json", standard_mcp_json_snippet()),
        Harness::Amp => (
            "~/.config/amp/settings.json",
            "{\n\
             \x20 \"amp.mcpServers\": {\n\
             \x20   \"fylgia\": {\n\
             \x20     \"command\": \"fylgia\",\n\
             \x20     \"args\": [\"mcp-server\"]\n\
             \x20   }\n\
             \x20 }\n\
             }"
            .to_string(),
        ),
        Harness::Maki => ("~/.config/maki/mcp.json", standard_mcp_json_snippet()),
        Harness::Muse => ("~/.config/muse/mcp.json", standard_mcp_json_snippet()),
    };

    format!(
        "Fylgia Proxy Setup for {}\n\
         ========================================\n\
         Base URL: {base_url}\n\
         Env var:  FYLGIA_PROXY_API_KEY\n\
         \n\
         1) Enable proxy in config.toml:\n\
         [proxy]\n\
         enabled = true\n\
         listen_addr = \"127.0.0.1:11435\"\n\
         \n\
         2) Export your proxy key:\n\
         export FYLGIA_PROXY_API_KEY=\"<your-fylgia-proxy-key>\"\n\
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
        print!("fylgia> ");
        std::io::stdout().flush()?;

        let mut line = String::new();
        let bytes = stdin.lock().read_line(&mut line)?;
        if bytes == 0 {
            println!("\nFylgia stopped. Goodbye!");
            break;
        }

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.eq_ignore_ascii_case("quit") || trimmed.eq_ignore_ascii_case("exit") {
            println!("Fylgia stopped. Goodbye!");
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

fn load_mcp_governance_config(explicit_cfg: Option<&Path>) -> crate::config::MycelConfig {
    let candidate = explicit_cfg.map(PathBuf::from).or_else(|| {
        dirs::home_dir().and_then(|h| {
            let primary = h.join(".config/fylgia/config.toml");
            if primary.exists() {
                Some(primary)
            } else {
                let legacy = h.join(".config/mycel/config.toml");
                legacy.exists().then_some(legacy)
            }
        })
    });
    if let Some(path) = candidate {
        if let Ok(cfg) = crate::config::MycelConfig::load(&path.to_string_lossy(), false) {
            return cfg;
        }
    }
    crate::config::MycelConfig::default()
}

async fn cmd_mcp_server(args: &McpServerArgs, cli_socket: Option<&str>) -> Result<()> {
    let cfg = load_mcp_governance_config(args.config.as_deref());
    let store_path = args
        .store
        .clone()
        .unwrap_or_else(MemoryService::default_store_path);
    let data_dir = store_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(&cfg.context_path));
    let dlp = crate::policy::DlpScanner::new(cfg.effective_dlp_config());
    let memory = MemoryService::open_with_scanner(store_path, dlp.clone()).await?;
    let audit_logger = crate::audit::AuditLogger::new(data_dir.join("audit.jsonl"))
        .ok()
        .map(std::sync::Arc::new);
    let bus_path = data_dir.join("agent_bus.jsonl");
    let mut bus = crate::agent_bus::AgentBus::with_persistence(&bus_path)
        .unwrap_or_else(|_| crate::agent_bus::AgentBus::new())
        .with_dlp_config(cfg.effective_dlp_config());
    if let Some(ref al) = audit_logger {
        bus = bus.with_audit_logger((**al).clone());
    }
    let firewall = std::sync::Arc::new(crate::policy::ToolFirewall::new(
        cfg.proxy.tool_firewall.clone(),
        cfg.policy.denied_commands.clone(),
    ));

    let mut gateway = McpGateway::new(memory)
        .with_agent_bus(bus)
        .with_governance(dlp, firewall, audit_logger, &args.agent_id)
        .with_daemon_delegation(args.store.is_none());
    if let Some(sock) = cli_socket {
        gateway = gateway.with_socket_path(sock);
    }
    if args.enable_exec {
        let exec = crate::executor::CodeExecutor::new(&cfg)?;
        gateway = gateway.with_sandbox_executor(std::sync::Arc::new(exec));
    }

    if args.federate {
        for srv_cfg in &cfg.mcp.servers {
            let mut server = crate::mcp::client::McpServer::new(
                srv_cfg.name.clone(),
                srv_cfg.command.clone(),
                srv_cfg.args.clone(),
                srv_cfg.env.clone(),
                srv_cfg.requires_confirmation.clone(),
            );
            match server.start().await {
                Ok(()) => {
                    gateway = gateway.with_upstream_server(
                        srv_cfg.name.clone(),
                        std::sync::Arc::new(server),
                        true,
                    );
                }
                Err(err) => {
                    eprintln!(
                        "Warning: failed to start federated MCP server '{}': {err}",
                        srv_cfg.name
                    );
                }
            }
        }
    }

    gateway.run_stdio().await
}

async fn cmd_mcp_proxy(args: &McpProxyArgs, cli_socket: Option<&str>) -> Result<()> {
    let Some((cmd, cmd_args)) = args.command.split_first() else {
        bail!("mcp-proxy requires an upstream command after `--`");
    };
    let cfg = load_mcp_governance_config(args.config.as_deref());
    let data_dir = dirs::home_dir()
        .map(|h| h.join(".local/share/fylgia"))
        .unwrap_or_else(|| PathBuf::from(&cfg.context_path));
    let dlp = crate::policy::DlpScanner::new(cfg.effective_dlp_config());
    let audit_logger = crate::audit::AuditLogger::new(data_dir.join("audit.jsonl"))
        .ok()
        .map(std::sync::Arc::new);
    let bus = crate::agent_bus::AgentBus::with_persistence(data_dir.join("agent_bus.jsonl"))
        .unwrap_or_else(|_| crate::agent_bus::AgentBus::new())
        .with_dlp_config(cfg.effective_dlp_config());
    let firewall = std::sync::Arc::new(crate::policy::ToolFirewall::new(
        cfg.proxy.tool_firewall.clone(),
        cfg.policy.denied_commands.clone(),
    ));

    let mut server = crate::mcp::client::McpServer::new(
        args.name.clone(),
        cmd.clone(),
        cmd_args.to_vec(),
        HashMap::new(),
        Vec::new(),
    );
    server.start().await.with_context(|| {
        format!(
            "Failed to start upstream MCP server '{}' ({cmd})",
            args.name
        )
    })?;

    let memory =
        MemoryService::open_with_scanner(data_dir.join("memory.jsonl"), dlp.clone()).await?;
    let mut gateway = McpGateway::new(memory)
        .with_agent_bus(bus)
        .with_governance(dlp, firewall, audit_logger, &args.agent_id)
        .with_upstream_server(args.name.clone(), std::sync::Arc::new(server), args.prefix)
        .with_proxy_only(true)
        .with_daemon_delegation(true);
    if let Some(sock) = cli_socket {
        gateway = gateway.with_socket_path(sock);
    }

    gateway.run_stdio().await
}

async fn cmd_bus(socket_path: &str, args: &BusArgs) -> Result<()> {
    match &args.action {
        BusCommand::Agents { discover } => {
            match send_request(socket_path, &IpcRequest::AgentList, None).await? {
                IpcResponse::Error { message } => bail!("{message}"),
                IpcResponse::AgentList { agents } => {
                    let discovered_panes = if *discover {
                        crate::agent_bus::herdr::discover_sibling_panes_if_available().await
                    } else {
                        Vec::new()
                    };
                    if args.json {
                        if *discover {
                            println!(
                                "{}",
                                serde_json::to_string_pretty(&serde_json::json!({
                                    "agents": agents,
                                    "herdr_panes": discovered_panes,
                                }))?
                            );
                        } else {
                            println!("{}", serde_json::to_string_pretty(&agents)?);
                        }
                    } else {
                        if agents.is_empty() {
                            println!("No agents registered on the live Agent Bus.");
                        } else {
                            for a in agents {
                                println!(
                                    "- {} (harness={}, workspace={})",
                                    a.agent_id,
                                    a.harness,
                                    a.workspace.as_deref().unwrap_or("-")
                                );
                            }
                        }
                        if *discover {
                            if discovered_panes.is_empty() {
                                println!("No sibling Herdr panes discovered (set HERDR_ENV=1 inside a Herdr workspace).");
                            } else {
                                println!("Discovered Herdr workspace panes:");
                                for pane in discovered_panes {
                                    println!(
                                        "  - pane={} title={} cwd={}",
                                        pane.pane_id,
                                        pane.title,
                                        pane.cwd.as_deref().unwrap_or("-")
                                    );
                                }
                            }
                        }
                    }
                    Ok(())
                }
                other => bail!("Unexpected response: {other:?}"),
            }
        }
        BusCommand::Register {
            agent_id,
            harness,
            workspace,
        } => {
            let mut reg = crate::agent_bus::AgentRegistration::new(agent_id, harness);
            reg.workspace = workspace.clone();
            match send_request(
                socket_path,
                &IpcRequest::AgentRegister { registration: reg },
                None,
            )
            .await?
            {
                IpcResponse::Error { message } => bail!("{message}"),
                IpcResponse::AgentRegistered { registration } => {
                    if args.json {
                        println!("{}", serde_json::to_string_pretty(&registration)?);
                    } else {
                        println!(
                            "Registered agent '{}' (harness={})",
                            registration.agent_id, registration.harness
                        );
                    }
                    Ok(())
                }
                other => bail!("Unexpected response: {other:?}"),
            }
        }
        BusCommand::Send {
            from,
            to,
            topic,
            message,
        } => {
            let msg = crate::agent_bus::AgentMessage {
                message_id: String::new(),
                from_agent_id: from.clone(),
                to_agent_id: to.clone(),
                topic: topic.clone(),
                content: message.join(" "),
                metadata: serde_json::Value::Null,
                created_at_utc: String::new(),
                dlp_redacted: false,
            };
            match send_request(socket_path, &IpcRequest::AgentSend { message: msg }, None).await? {
                IpcResponse::Error { message } => bail!("{message}"),
                IpcResponse::AgentMessageSent { receipt } => {
                    if args.json {
                        println!("{}", serde_json::to_string_pretty(&receipt)?);
                    } else {
                        println!(
                            "Sent message {} to [{}] (dlp_hits={})",
                            receipt.message_id,
                            receipt.delivered_to.join(", "),
                            receipt.dlp_hits.len()
                        );
                    }
                    Ok(())
                }
                other => bail!("Unexpected response: {other:?}"),
            }
        }
        BusCommand::Inbox {
            agent_id,
            limit,
            peek,
        } => match send_request(
            socket_path,
            &IpcRequest::AgentReadInbox {
                agent_id: agent_id.clone(),
                limit: *limit,
                peek: *peek,
            },
            None,
        )
        .await?
        {
            IpcResponse::Error { message } => bail!("{message}"),
            IpcResponse::AgentInbox { messages } => {
                if args.json {
                    println!("{}", serde_json::to_string_pretty(&messages)?);
                } else if messages.is_empty() {
                    println!("Inbox for '{agent_id}' is empty.");
                } else {
                    for m in messages {
                        println!(
                            "[{}] from={} topic={}: {}",
                            m.created_at_utc,
                            m.from_agent_id,
                            m.topic.as_deref().unwrap_or("-"),
                            m.content
                        );
                    }
                }
                Ok(())
            }
            other => bail!("Unexpected response: {other:?}"),
        },
        BusCommand::Lock {
            resource,
            owner,
            ttl,
        } => match send_request(
            socket_path,
            &IpcRequest::WorkspaceLockAcquire {
                resource: resource.clone(),
                owner_agent_id: owner.clone(),
                ttl_secs: *ttl,
            },
            None,
        )
        .await?
        {
            IpcResponse::Error { message } => bail!("{message}"),
            IpcResponse::WorkspaceLock { lock } => {
                if args.json {
                    println!("{}", serde_json::to_string_pretty(&lock)?);
                } else {
                    println!(
                        "Locked '{}' for '{}' until {}",
                        lock.resource, lock.owner_agent_id, lock.expires_at_utc
                    );
                }
                Ok(())
            }
            other => bail!("Unexpected response: {other:?}"),
        },
        BusCommand::Unlock { resource, owner } => match send_request(
            socket_path,
            &IpcRequest::WorkspaceLockRelease {
                resource: resource.clone(),
                owner_agent_id: owner.clone(),
            },
            None,
        )
        .await?
        {
            IpcResponse::Error { message } => bail!("{message}"),
            IpcResponse::WorkspaceLockReleased { released } => {
                if args.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(
                            &serde_json::json!({ "released": released, "resource": resource })
                        )?
                    );
                } else if released {
                    println!("Released lock on '{resource}'");
                } else {
                    println!("No active lock on '{resource}'");
                }
                Ok(())
            }
            other => bail!("Unexpected response: {other:?}"),
        },
        BusCommand::Locks => {
            match send_request(socket_path, &IpcRequest::WorkspaceLockList, None).await? {
                IpcResponse::Error { message } => bail!("{message}"),
                IpcResponse::WorkspaceLocks { locks } => {
                    if args.json {
                        println!("{}", serde_json::to_string_pretty(&locks)?);
                    } else if locks.is_empty() {
                        println!("No active workspace locks.");
                    } else {
                        for l in locks {
                            println!(
                                "- {} owner={} expires={}",
                                l.resource, l.owner_agent_id, l.expires_at_utc
                            );
                        }
                    }
                    Ok(())
                }
                other => bail!("Unexpected response: {other:?}"),
            }
        }
        BusCommand::Blackboard { action } => match action {
            BlackboardCommand::Set { key, value, author } => {
                let parsed_val: serde_json::Value = serde_json::from_str(value)
                    .unwrap_or_else(|_| serde_json::Value::String(value.clone()));
                match send_request(
                    socket_path,
                    &IpcRequest::BlackboardSet {
                        key: key.clone(),
                        value: parsed_val,
                        author_agent_id: author.clone(),
                    },
                    None,
                )
                .await?
                {
                    IpcResponse::Error { message } => bail!("{message}"),
                    IpcResponse::BlackboardEntry { entry } => {
                        if args.json {
                            println!("{}", serde_json::to_string_pretty(&entry)?);
                        } else if let Some(e) = entry {
                            println!(
                                "Set blackboard '{}' (author={}, dlp_hits={})",
                                e.key,
                                e.author_agent_id,
                                e.dlp_hits.len()
                            );
                        }
                        Ok(())
                    }
                    other => bail!("Unexpected response: {other:?}"),
                }
            }
            BlackboardCommand::Get { key } => match send_request(
                socket_path,
                &IpcRequest::BlackboardGet { key: key.clone() },
                None,
            )
            .await?
            {
                IpcResponse::Error { message } => bail!("{message}"),
                IpcResponse::BlackboardEntry { entry } => {
                    if args.json {
                        println!("{}", serde_json::to_string_pretty(&entry)?);
                    } else if let Some(e) = entry {
                        println!("{} = {} (by {})", e.key, e.value, e.author_agent_id);
                    } else {
                        println!("Blackboard key '{key}' not found.");
                    }
                    Ok(())
                }
                other => bail!("Unexpected response: {other:?}"),
            },
            BlackboardCommand::List { prefix } => match send_request(
                socket_path,
                &IpcRequest::BlackboardList {
                    prefix: prefix.clone(),
                },
                None,
            )
            .await?
            {
                IpcResponse::Error { message } => bail!("{message}"),
                IpcResponse::BlackboardEntries { entries } => {
                    if args.json {
                        println!("{}", serde_json::to_string_pretty(&entries)?);
                    } else if entries.is_empty() {
                        println!("Blackboard is empty.");
                    } else {
                        for e in entries {
                            println!("- {} = {} (by {})", e.key, e.value, e.author_agent_id);
                        }
                    }
                    Ok(())
                }
                other => bail!("Unexpected response: {other:?}"),
            },
            BlackboardCommand::Delete { key } => match send_request(
                socket_path,
                &IpcRequest::BlackboardDelete { key: key.clone() },
                None,
            )
            .await?
            {
                IpcResponse::Error { message } => bail!("{message}"),
                IpcResponse::BlackboardDeleted { removed } => {
                    if args.json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(
                                &serde_json::json!({ "removed": removed, "key": key })
                            )?
                        );
                    } else if removed {
                        println!("Deleted blackboard key '{key}'.");
                    } else {
                        println!("Blackboard key '{key}' not found.");
                    }
                    Ok(())
                }
                other => bail!("Unexpected response: {other:?}"),
            },
        },
        BusCommand::Delegate {
            from,
            to,
            max_cost_usd,
            lock,
            task,
        } => {
            let params = crate::agent_bus::acp::AcpDelegateParams {
                from_agent_id: from.clone(),
                target_agent_id: to.clone(),
                task_prompt: task.join(" "),
                max_cost_usd: *max_cost_usd,
                timeout_secs: None,
                workspace_lock_resource: lock.clone(),
                context: serde_json::Value::Null,
            };
            match send_request(socket_path, &IpcRequest::AcpDelegate { params }, None).await? {
                IpcResponse::Error { message } => bail!("{message}"),
                IpcResponse::AcpDelegated { result } => {
                    if args.json {
                        println!("{}", serde_json::to_string_pretty(&result)?);
                    } else {
                        println!(
                            "Delegated {} -> {} (id={}, status={:?})",
                            from, to, result.delegation_id, result.status
                        );
                    }
                    Ok(())
                }
                other => bail!("Unexpected response: {other:?}"),
            }
        }
        BusCommand::Delegations => {
            match send_request(socket_path, &IpcRequest::AcpDelegations, None).await? {
                IpcResponse::Error { message } => bail!("{message}"),
                IpcResponse::AcpDelegations { delegations } => {
                    if args.json {
                        println!("{}", serde_json::to_string_pretty(&delegations)?);
                    } else if delegations.is_empty() {
                        println!("No ACP delegations recorded.");
                    } else {
                        for d in delegations {
                            println!(
                                "- {} {} -> {} [{:?}] {}",
                                d.delegation_id,
                                d.from_agent_id,
                                d.target_agent_id,
                                d.status,
                                d.redacted_prompt
                            );
                        }
                    }
                    Ok(())
                }
                other => bail!("Unexpected response: {other:?}"),
            }
        }
        BusCommand::Compact => {
            match send_request(socket_path, &IpcRequest::BusCompact, None).await? {
                IpcResponse::Error { message } => bail!("{message}"),
                IpcResponse::Ok { message } => {
                    println!("{message}");
                    Ok(())
                }
                other => bail!("Unexpected response: {other:?}"),
            }
        }
    }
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
        MemoryCommand::Update {
            id,
            content,
            scope,
            tags,
        } => {
            let parsed_scope = scope.as_deref().map(MemoryScope::parse).transpose()?;
            let updated = svc
                .update(id, content.as_deref(), parsed_scope, tags.clone(), None)
                .await?;
            if args.json {
                let payload = serde_json::json!({
                    "updated": updated.is_some(),
                    "memory": updated,
                });
                return Ok(serde_json::to_string_pretty(&payload)?);
            }
            match updated {
                Some(rec) => Ok(format!(
                    "Updated memory {} [{}]: {}",
                    rec.id, rec.scope, rec.content
                )),
                None => Ok(format!("Memory not found: {id}")),
            }
        }
        MemoryCommand::SyncPolicy { id, policy } => {
            let sync_policy = match policy.trim().to_ascii_lowercase().as_str() {
                "synced" | "sync" => crate::memory::SyncPolicy::Synced,
                "local" | "device_local" | "device-local" => crate::memory::SyncPolicy::DeviceLocal,
                other => bail!("Invalid sync policy '{other}': expected 'synced' or 'local'"),
            };
            let updated = svc.set_sync_policy(id, sync_policy).await?;
            if args.json {
                let payload = serde_json::json!({
                    "updated": updated.is_some(),
                    "memory": updated,
                });
                return Ok(serde_json::to_string_pretty(&payload)?);
            }
            match updated {
                Some(rec) => Ok(format!(
                    "Set memory {} sync_policy={:?}",
                    rec.id, rec.sync_policy
                )),
                None => Ok(format!("Memory not found: {id}")),
            }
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
        MemoryCommand::Compact => {
            svc.compact().await?;
            let stats = svc.stats().await;
            if args.json {
                return Ok(serde_json::to_string_pretty(&stats)?);
            }
            Ok(format!(
                "Compacted {} ({} live memories, {} bytes)",
                stats.store_path, stats.total_memories, stats.store_bytes
            ))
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
                "provider: custom",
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
            (
                Harness::Agy,
                "http://127.0.0.1:11435/v1",
                "~/.agy/mcp.json",
                "mcpServers",
            ),
            (
                Harness::Grok,
                "http://127.0.0.1:11435/v1",
                "~/.grok/config.toml",
                "[mcp_servers.fylgia]",
            ),
            (
                Harness::CursorAgent,
                "http://127.0.0.1:11435/v1",
                "~/.cursor/mcp.json",
                "cursor-agent mcp enable fylgia",
            ),
            (
                Harness::Omp,
                "http://127.0.0.1:11435/v1",
                "~/.omp/agent/models.json",
                "openai-completions",
            ),
            (
                Harness::Gemini,
                "http://127.0.0.1:11435/v1",
                "~/.gemini/settings.json",
                "mcpServers",
            ),
            (
                Harness::Copilot,
                "http://127.0.0.1:11435/v1",
                "~/.copilot/mcp-config.json",
                "mcpServers",
            ),
            (
                Harness::Devin,
                "http://127.0.0.1:11435/v1",
                "~/.config/devin/mcp.json",
                "mcpServers",
            ),
            (
                Harness::Droid,
                "http://127.0.0.1:11435/v1",
                "~/.factory/mcp.json",
                "mcpServers",
            ),
            (
                Harness::Kimi,
                "http://127.0.0.1:11435/v1",
                "~/.kimi-code/mcp.json",
                "mcpServers",
            ),
            (
                Harness::Kilo,
                "http://127.0.0.1:11435/v1",
                "~/.config/kilo/kilo.json",
                "@ai-sdk/openai-compatible",
            ),
            (
                Harness::Qodercli,
                "http://127.0.0.1:11435/v1",
                "~/.qoder/mcp.json",
                "mcpServers",
            ),
            (
                Harness::Qwen,
                "http://127.0.0.1:11435/v1",
                "~/.qwen/settings.json",
                "OPENAI_BASE_URL=http://127.0.0.1:11435/v1",
            ),
            (
                Harness::Mastracode,
                "http://127.0.0.1:11435/v1",
                "~/.mastracode/mcp.json",
                "mcpServers",
            ),
            (
                Harness::Letta,
                "http://127.0.0.1:11435/v1",
                "~/.letta/settings.json",
                "mcpServers",
            ),
            (
                Harness::Kiro,
                "http://127.0.0.1:11435/v1",
                "~/.kiro/settings/mcp.json",
                "mcpServers",
            ),
            (
                Harness::Amp,
                "http://127.0.0.1:11435/v1",
                "~/.config/amp/settings.json",
                "amp.mcpServers",
            ),
            (
                Harness::Maki,
                "http://127.0.0.1:11435/v1",
                "~/.config/maki/mcp.json",
                "mcpServers",
            ),
            (
                Harness::Muse,
                "http://127.0.0.1:11435/v1",
                "~/.config/muse/mcp.json",
                "mcpServers",
            ),
        ];

        assert_eq!(cases.len(), 26);

        for (harness, expected_base_url, expected_path, expected_marker) in cases {
            let parsed = parse(&["fylgia", "init", "--harness", harness.as_str()]);
            assert_eq!(parsed.command, Some(Command::Init { harness }));

            let out = render_init_snippet(harness);
            assert!(
                out.contains(&format!("Fylgia Proxy Setup for {}", harness.as_str())),
                "missing header for {}",
                harness.as_str()
            );
            assert!(
                out.contains(&format!("Base URL: {expected_base_url}")),
                "unexpected Base URL for {}: {out}",
                harness.as_str()
            );
            assert!(out.contains("FYLGIA_PROXY_API_KEY"));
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

            let up_out = render_up_harness_snippet(harness, 12435, "fylgia_local_test");
            assert!(up_out.contains(&format!("Harness snippet ({} ->", harness.as_str())));
        }

        // Clap value aliases
        assert_eq!(
            parse(&["fylgia", "init", "--harness", "claude"]).command,
            Some(Command::Init {
                harness: Harness::ClaudeCode
            })
        );
        assert_eq!(
            parse(&["fylgia", "init", "--harness", "cursor"]).command,
            Some(Command::Init {
                harness: Harness::CursorAgent
            })
        );
        assert_eq!(
            parse(&["fylgia", "init", "--harness", "antigravity-cli"]).command,
            Some(Command::Init {
                harness: Harness::Agy
            })
        );
        assert_eq!(
            parse(&["fylgia", "init", "--harness", "kiro-cli"]).command,
            Some(Command::Init {
                harness: Harness::Kiro
            })
        );

        let hermes = render_init_snippet(Harness::Hermes);
        assert!(hermes.contains("provider: custom"));
        assert!(hermes.contains("default: auto"));
        assert!(hermes.contains("api_key_env: FYLGIA_PROXY_API_KEY"));

        let cc = render_init_snippet(Harness::ClaudeCode);
        assert!(cc.contains("ANTHROPIC_BASE_URL=http://127.0.0.1:11435"));
        assert!(cc.contains("ANTHROPIC_API_KEY=$FYLGIA_PROXY_API_KEY"));
        assert!(!cc.contains("ANTHROPIC_BASE_URL=http://127.0.0.1:11435/v1"));

        let codex = render_init_snippet(Harness::Codex);
        assert!(codex.contains("OPENAI_BASE_URL=http://127.0.0.1:11435/v1"));
        assert!(codex.contains("OPENAI_API_KEY=$FYLGIA_PROXY_API_KEY"));

        assert_eq!(
            parse(&["fylgia", "init", "--harness", "claude-code"]).command,
            Some(Command::Init {
                harness: Harness::ClaudeCode
            })
        );
        assert_eq!(
            parse(&["fylgia", "init", "--harness", "codex"]).command,
            Some(Command::Init {
                harness: Harness::Codex
            })
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_up_cli_parsing_and_dry_run_config_generation() {
        let default_up = parse(&["mycel", "up"]);
        assert_eq!(
            default_up.command,
            Some(Command::Up(UpArgs {
                config: None,
                port: 11435,
                daily_target: 5.0,
                dry_run: false,
                yes: false,
                non_interactive: false,
                install_service: false,
                harness: None,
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
            "-y",
            "--non-interactive",
            "--install-service",
            "--harness",
            "claude-code",
        ]);
        assert_eq!(
            custom_up.command,
            Some(Command::Up(UpArgs {
                config: Some(PathBuf::from("/tmp/mycel-up-test.toml")),
                port: 12435,
                daily_target: 12.5,
                dry_run: true,
                yes: true,
                non_interactive: true,
                install_service: true,
                harness: Some(Harness::ClaudeCode),
            }))
        );

        let yes_long = parse(&["mycel", "up", "--yes", "--harness", "pi"]);
        assert_eq!(
            yes_long.command,
            Some(Command::Up(UpArgs {
                config: None,
                port: 11435,
                daily_target: 5.0,
                dry_run: false,
                yes: true,
                non_interactive: false,
                install_service: false,
                harness: Some(Harness::Pi),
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
            yes: false,
            non_interactive: true,
            install_service: false,
            harness: None,
        };
        let dry_report = execute_up_with(&dry_args, cfg_path.clone(), env_lookup).unwrap();
        assert_eq!(dry_report.status, UpWriteStatus::DryRunNew);
        assert_eq!(
            dry_report.proxy_token_status,
            ProxyTokenStatus::DryRunWouldCreate
        );
        assert!(dry_report.proxy_token.starts_with("fylgia_local_"));
        assert!(!cfg_path.exists(), "dry-run must not write config file");
        assert!(
            !dir.join("nested/proxy.token").exists(),
            "dry-run must not write proxy.token"
        );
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
        assert_eq!(parsed_cfg.proxy.clients[0].key, dry_report.proxy_token);
        assert!((parsed_cfg.router.soft_target_daily_usd - 5.0).abs() < f64::EPSILON);
        assert!(parsed_cfg.dlp.enabled);
        assert_eq!(parsed_cfg.dlp.action, crate::policy::dlp::DlpAction::Redact);

        let dry_text = format_up_report(&dry_report);
        assert!(!dry_text.contains("venice-secret"));
        assert!(!dry_text.contains("sk-ant-secret"));
        assert!(dry_text.contains("fylgia serve --daemon"));
        assert!(dry_text.contains("fylgia wire"));
        assert!(!dry_text.contains("Ready-to-copy harness exports"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_up_dry_run_non_interactive_never_reads_stdin_or_writes() {
        let dir = std::env::temp_dir().join(format!("mycel-up-dryni-{}", uuid::Uuid::new_v4()));
        let paths = UpPaths {
            config_path: dir.join("config.toml"),
            proxy_token_path: dir.join("proxy.token"),
            env_file_path: dir.join("env"),
        };
        let args = UpArgs {
            config: Some(paths.config_path.clone()),
            port: 11436,
            daily_target: 8.0,
            dry_run: true,
            yes: false,
            non_interactive: true,
            install_service: false,
            harness: Some(Harness::Codex),
        };

        // Even if is_tty=true and stdin would provide destructive answers, --dry-run --non-interactive never reads stdin or writes files
        let mut fake_in = std::io::Cursor::new(b"1\nfake-key\ny\ny\n".to_vec());
        let mut fake_out = Vec::new();
        let report = execute_up_with_options(
            &args,
            paths.clone(),
            true,
            |_| None,
            &mut fake_in,
            &mut fake_out,
            "127.0.0.1:1",
            "127.0.0.1:1",
            1,
            |_| panic!("service install should not be called without --install-service"),
        )
        .await
        .unwrap();

        assert_eq!(fake_in.position(), 0, "stdin must not be read");
        assert!(fake_out.is_empty(), "prompts must not be printed");
        assert_eq!(report.status, UpWriteStatus::DryRunNew);
        assert_eq!(
            report.proxy_token_status,
            ProxyTokenStatus::DryRunWouldCreate
        );
        assert!(!paths.config_path.exists());
        assert!(!paths.proxy_token_path.exists());
        assert!(!paths.env_file_path.exists());

        let text = format_up_report(&report);
        assert!(text.contains("codex"));
        assert!(text.contains("http://127.0.0.1:11436/v1"));
        assert!(text.contains(&report.proxy_token));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_up_proxy_token_0600_creation_and_idempotent_reuse() {
        let dir = std::env::temp_dir().join(format!("mycel-up-tok-{}", uuid::Uuid::new_v4()));
        let paths = UpPaths {
            config_path: dir.join("config.toml"),
            proxy_token_path: dir.join("proxy.token"),
            env_file_path: dir.join("env"),
        };
        let args = UpArgs {
            config: Some(paths.config_path.clone()),
            port: 11435,
            daily_target: 5.0,
            dry_run: false,
            yes: true,
            non_interactive: true,
            install_service: false,
            harness: None,
        };

        let mut in1 = std::io::Cursor::new(Vec::<u8>::new());
        let mut out1 = Vec::new();
        let first = execute_up_with_options(
            &args,
            paths.clone(),
            false,
            |_| None,
            &mut in1,
            &mut out1,
            "127.0.0.1:1",
            "127.0.0.1:1",
            1,
            |_| unreachable!(),
        )
        .await
        .unwrap();

        assert_eq!(first.proxy_token_status, ProxyTokenStatus::CreatedFile);
        assert_eq!(first.status, UpWriteStatus::Created);
        assert!(paths.proxy_token_path.exists());
        assert!(paths.config_path.exists());

        let suffix = first
            .proxy_token
            .strip_prefix("fylgia_local_")
            .expect("token must start with fylgia_local_");
        assert_eq!(suffix.len(), 32);
        assert!(suffix
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));

        let disk_token = std::fs::read_to_string(&paths.proxy_token_path).unwrap();
        assert_eq!(disk_token.trim(), first.proxy_token);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let tok_mode = std::fs::metadata(&paths.proxy_token_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(tok_mode, 0o600, "proxy.token must have 0600 permissions");
            let cfg_mode = std::fs::metadata(&paths.config_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(cfg_mode, 0o600, "config.toml must have 0600 permissions");
        }

        // Second run must idempotently reuse proxy.token without overwriting it
        let mut in2 = std::io::Cursor::new(Vec::<u8>::new());
        let mut out2 = Vec::new();
        let second = execute_up_with_options(
            &args,
            paths.clone(),
            false,
            |_| None,
            &mut in2,
            &mut out2,
            "127.0.0.1:1",
            "127.0.0.1:1",
            1,
            |_| unreachable!(),
        )
        .await
        .unwrap();

        assert_eq!(second.proxy_token_status, ProxyTokenStatus::ReusedFile);
        assert_eq!(second.proxy_token, first.proxy_token);
        assert_eq!(
            std::fs::read_to_string(&paths.proxy_token_path)
                .unwrap()
                .trim(),
            first.proxy_token
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_up_never_clobbers_existing_config_without_confirmation() {
        let dir = std::env::temp_dir().join(format!("mycel-up-noclub-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let paths = UpPaths {
            config_path: dir.join("config.toml"),
            proxy_token_path: dir.join("proxy.token"),
            env_file_path: dir.join("env"),
        };
        let original = "# user-custom-config\n[ai]\ncloud_enabled = false\n";
        std::fs::write(&paths.config_path, original).unwrap();

        // 1. --yes / --non-interactive preserves existing config
        let ni_args = UpArgs {
            config: Some(paths.config_path.clone()),
            port: 11435,
            daily_target: 5.0,
            dry_run: false,
            yes: true,
            non_interactive: true,
            install_service: false,
            harness: None,
        };
        let mut empty_in = std::io::Cursor::new(Vec::<u8>::new());
        let mut out = Vec::new();
        let ni_res = execute_up_with_options(
            &ni_args,
            paths.clone(),
            false,
            |_| Some("sk-test".to_string()),
            &mut empty_in,
            &mut out,
            "127.0.0.1:1",
            "127.0.0.1:1",
            1,
            |_| unreachable!(),
        )
        .await
        .unwrap();
        assert_eq!(ni_res.status, UpWriteStatus::ExistingPreserved);
        assert_eq!(
            std::fs::read_to_string(&paths.config_path).unwrap(),
            original
        );
        assert!(format_up_report(&ni_res).contains("not overwritten"));

        // 2. Interactive TTY answering 'n' (or pressing Enter) preserves existing config
        let int_args = UpArgs {
            config: Some(paths.config_path.clone()),
            port: 11435,
            daily_target: 9.0,
            dry_run: false,
            yes: false,
            non_interactive: false,
            install_service: false,
            harness: None,
        };
        // Provider key exists via env lookup so prompt 1 is overwrite?, prompt 2 is service?
        let mut no_in = std::io::Cursor::new(b"n\nn\n".to_vec());
        let mut no_out = Vec::new();
        let no_res = execute_up_with_options(
            &int_args,
            paths.clone(),
            true,
            |k| (k == "ANTHROPIC_API_KEY").then(|| "sk-ant-test".to_string()),
            &mut no_in,
            &mut no_out,
            "127.0.0.1:1",
            "127.0.0.1:1",
            1,
            |_| unreachable!(),
        )
        .await
        .unwrap();
        assert_eq!(no_res.status, UpWriteStatus::ExistingPreserved);
        assert_eq!(
            std::fs::read_to_string(&paths.config_path).unwrap(),
            original
        );

        // 3. Interactive TTY explicitly confirming 'y' overwrites config
        let mut yes_in = std::io::Cursor::new(b"y\nn\n".to_vec());
        let mut yes_out = Vec::new();
        let yes_res = execute_up_with_options(
            &int_args,
            paths.clone(),
            true,
            |k| (k == "ANTHROPIC_API_KEY").then(|| "sk-ant-test".to_string()),
            &mut yes_in,
            &mut yes_out,
            "127.0.0.1:1",
            "127.0.0.1:1",
            1,
            |_| unreachable!(),
        )
        .await
        .unwrap();
        assert_eq!(yes_res.status, UpWriteStatus::Overwritten);
        let updated: crate::config::MycelConfig =
            toml::from_str(&std::fs::read_to_string(&paths.config_path).unwrap()).unwrap();
        assert!((updated.router.soft_target_daily_usd - 9.0).abs() < f64::EPSILON);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_up_health_check_and_local_backend_probes_against_mock_listeners() {
        use tokio::net::TcpListener;

        // 1. Live proxy mock responding 200 OK when Bearer token matches, 401 otherwise
        let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();
        let expected_token = "mycel_local_0123456789abcdef0123456789abcdef".to_string();
        let tok_clone = expected_token.clone();

        let proxy_task = tokio::spawn(async move {
            for _ in 0..2 {
                let (mut stream, _) = proxy_listener.accept().await.unwrap();
                let mut buf = [0u8; 2048];
                let n = stream.read(&mut buf).await.unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                assert!(req.starts_with("GET /v1/models HTTP/1.1\r\n"));
                let expected_hdr = format!("Authorization: Bearer {tok_clone}");
                let resp = if req.contains(&expected_hdr) {
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 27\r\n\r\n{\"object\":\"list\",\"data\":[]}"
                } else {
                    "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n"
                };
                stream.write_all(resp.as_bytes()).await.unwrap();
                stream.flush().await.unwrap();
            }
        });

        let live_status = probe_proxy_health_addr(
            &proxy_addr.to_string(),
            &expected_token,
            Duration::from_millis(500),
        )
        .await;
        assert_eq!(live_status, ProxyHealthStatus::Live);

        let unauth_status = probe_proxy_health_addr(
            &proxy_addr.to_string(),
            "wrong-token",
            Duration::from_millis(500),
        )
        .await;
        assert_eq!(unauth_status, ProxyHealthStatus::Unauthorized);

        proxy_task.await.unwrap();

        // 2. Closed port returns NotRunning
        let closed_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_addr = closed_listener.local_addr().unwrap();
        drop(closed_listener);
        let down_status = probe_proxy_health_addr(
            &closed_addr.to_string(),
            &expected_token,
            Duration::from_millis(500),
        )
        .await;
        assert_eq!(down_status, ProxyHealthStatus::NotRunning);

        // 3. Mock Ollama (/api/tags) and llama-server (/health) local backend probes
        let ollama_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let ollama_addr = ollama_listener.local_addr().unwrap();
        let llama_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let llama_addr = llama_listener.local_addr().unwrap();

        let ollama_task = tokio::spawn(async move {
            let (mut s, _) = ollama_listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let n = s.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            assert!(req.starts_with("GET /api/tags HTTP/1.1\r\n"));
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 13\r\n\r\n{\"models\":[]}")
                .await
                .unwrap();
        });
        let llama_task = tokio::spawn(async move {
            let (mut s, _) = llama_listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let n = s.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            assert!(req.starts_with("GET /health HTTP/1.1\r\n"));
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 15\r\n\r\n{\"status\":\"ok\"}")
                .await
                .unwrap();
        });

        let detected = probe_local_backends_at(
            &ollama_addr.to_string(),
            &llama_addr.to_string(),
            Duration::from_millis(300),
        )
        .await;
        assert!(detected.ollama_running);
        assert!(detected.llama_server_running);
        ollama_task.await.unwrap();
        llama_task.await.unwrap();
    }

    #[tokio::test]
    async fn test_up_interactive_provider_env_0600_and_live_report() {
        use tokio::net::TcpListener;

        let dir = std::env::temp_dir().join(format!("mycel-up-int-{}", uuid::Uuid::new_v4()));
        let paths = UpPaths {
            config_path: dir.join("config.toml"),
            proxy_token_path: dir.join("proxy.token"),
            env_file_path: dir.join("env"),
        };

        // Pre-seed proxy.token and run mock proxy on an ephemeral port
        let token = "fylgia_local_fedcba9876543210fedcba9876543210".to_string();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&paths.proxy_token_path, format!("{token}\n")).unwrap();

        let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();
        let tok_clone = token.clone();
        let proxy_task = tokio::spawn(async move {
            let (mut s, _) = proxy_listener.accept().await.unwrap();
            let mut buf = [0u8; 2048];
            let n = s.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            assert!(req.contains(&format!("Authorization: Bearer {tok_clone}")));
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
                .await
                .unwrap();
        });

        let args = UpArgs {
            config: Some(paths.config_path.clone()),
            port: proxy_addr.port(),
            daily_target: 6.0,
            dry_run: false,
            yes: false,
            non_interactive: false,
            install_service: true,
            harness: Some(Harness::ClaudeCode),
        };

        // Choose provider 1 (Anthropic), paste key, decline service prompt (since --install-service=true bypasses prompt)
        let mut fake_in = std::io::Cursor::new(b"1\nsk-ant-interactive-secret\n".to_vec());
        let mut fake_out = Vec::new();
        let mut svc_called = false;
        let report = execute_up_with_options(
            &args,
            paths.clone(),
            true,
            |_| None,
            &mut fake_in,
            &mut fake_out,
            "127.0.0.1:1",
            "127.0.0.1:1",
            proxy_addr.port(),
            |dry| {
                svc_called = true;
                assert!(!dry);
                Ok(service::ServiceActionReport {
                    action: "install",
                    manager: ServiceManagerKind::SystemdUser,
                    dry_run: false,
                    target_path: dir.join("fylgia.service"),
                    content: String::new(),
                    commands: vec!["systemctl --user enable --now fylgia.service".to_string()],
                    activated: true,
                    notes: Vec::new(),
                })
            },
        )
        .await
        .unwrap();

        proxy_task.await.unwrap();

        assert!(svc_called);
        assert!(report.env_file_written);
        assert!(paths.env_file_path.exists());
        assert_eq!(report.proxy_health, ProxyHealthStatus::Live);
        assert!(report
            .detected_providers
            .iter()
            .any(|p| p.id == "anthropic"));

        let env_contents = std::fs::read_to_string(&paths.env_file_path).unwrap();
        assert!(env_contents.contains("ANTHROPIC_API_KEY='sk-ant-interactive-secret'"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&paths.env_file_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600, "env file must have 0600 permissions");
        }

        let report_text = format_up_report(&report);
        assert!(report_text.contains("[OK] Proxy live"));
        assert!(!report_text.contains("sk-ant-interactive-secret"));
        assert!(report_text.contains("ANTHROPIC_BASE_URL=http://127.0.0.1:"));
        assert!(report_text.contains(&format!("export FYLGIA_PROXY_API_KEY='{token}'")));

        // Verify MYCEL_PROXY_API_KEY fallback still works when FYLGIA_PROXY_API_KEY is unset
        let (fallback_tok, fallback_status) =
            resolve_or_create_proxy_token(&dir.join("missing.token"), true, &|k| {
                (k == "MYCEL_PROXY_API_KEY").then(|| "legacy-key".to_string())
            })
            .unwrap();
        assert_eq!(fallback_tok, "legacy-key");
        assert_eq!(fallback_status, ProxyTokenStatus::FromEnv);

        // Verify ~/.config/mycel/proxy.token fallback when ~/.config/fylgia/ does not exist yet
        let cfg_root = dir.join("fake-home/.config");
        let legacy_dir = cfg_root.join("mycel");
        std::fs::create_dir_all(&legacy_dir).unwrap();
        std::fs::write(legacy_dir.join("proxy.token"), "legacy-file-token\n").unwrap();
        let (legacy_file_tok, legacy_file_status) =
            resolve_or_create_proxy_token(&cfg_root.join("fylgia/proxy.token"), true, &|_| None)
                .unwrap();
        assert_eq!(legacy_file_tok, "legacy-file-token");
        assert_eq!(legacy_file_status, ProxyTokenStatus::ReusedFile);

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
            fleet_spent_today_usd: 0.25,
            fleet_spent_month_usd: 3.75,
            by_device: BTreeMap::new(),
            by_model: BTreeMap::new(),
            by_repo: BTreeMap::new(),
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
            Some(Command::McpServer(McpServerArgs {
                store: None,
                federate: false,
                config: None,
                agent_id: "mcp".to_string(),
                enable_exec: false,
            }))
        );

        let mcp_custom = parse(&["mycel", "mcp-server", "--store", "/tmp/gw.jsonl"]);
        assert_eq!(
            mcp_custom.command,
            Some(Command::McpServer(McpServerArgs {
                store: Some(PathBuf::from("/tmp/gw.jsonl")),
                federate: false,
                config: None,
                agent_id: "mcp".to_string(),
                enable_exec: false,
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
            forbid_non_loopback: false,
            forbid_dlp_rehydrate: false,
            min_tool_firewall_action: None,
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

    #[test]
    fn test_up_config_generation_discovered_local_vs_cloud_only() {
        // 1. Cloud-only (no local model) -> local_enabled = false
        let cloud_only_toml =
            render_up_config(11435, 5.0, &[], None, Some("mycel_local_abc"), false);
        assert!(cloud_only_toml.contains("local_enabled = false"));
        let cloud_cfg: crate::config::MycelConfig = toml::from_str(&cloud_only_toml).unwrap();
        assert!(!cloud_cfg.ai.local_enabled);
        assert!(cloud_cfg.ai.cloud_enabled);

        // 2. Discovered Ollama model
        let ollama_sel = SelectedLocalConfig {
            kind: local_models::LocalServerKind::Ollama,
            base_url: "http://127.0.0.1:11434".to_string(),
            model: "qwen3:8b".to_string(),
        };
        let ollama_toml = render_up_config(
            11435,
            5.0,
            &[],
            Some(&ollama_sel),
            Some("mycel_local_abc"),
            false,
        );
        let ollama_cfg: crate::config::MycelConfig = toml::from_str(&ollama_toml).unwrap();
        assert!(ollama_cfg.ai.local_enabled);
        assert_eq!(
            ollama_cfg.local_backend,
            crate::config::LocalBackend::Ollama
        );
        assert_eq!(ollama_cfg.ollama_url, "http://127.0.0.1:11434");
        assert_eq!(ollama_cfg.local_model, "qwen3:8b");

        // 3. Discovered OpenAI-compatible server (LM Studio / llama.cpp / omlx)
        let lms_sel = SelectedLocalConfig {
            kind: local_models::LocalServerKind::LmStudio,
            base_url: "http://127.0.0.1:1234/v1".to_string(),
            model: "qwen2.5-coder-7b".to_string(),
        };
        let lms_toml = render_up_config(
            11435,
            5.0,
            &[],
            Some(&lms_sel),
            Some("mycel_local_abc"),
            false,
        );
        let lms_cfg: crate::config::MycelConfig = toml::from_str(&lms_toml).unwrap();
        assert!(lms_cfg.ai.local_enabled);
        assert_eq!(lms_cfg.local_backend, crate::config::LocalBackend::LlamaCpp);
        assert_eq!(lms_cfg.llama_cpp_url, "http://127.0.0.1:1234/v1");
        assert_eq!(lms_cfg.local_model, "qwen2.5-coder-7b");
    }

    async fn spawn_mock_local_probe_server(
        expected_path: &'static str,
        body: &'static str,
    ) -> (String, tokio::task::JoinHandle<()>) {
        use tokio::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let (mut s, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let n = s.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            assert!(
                req.starts_with(&format!("GET {expected_path} HTTP/1.1\r\n")),
                "unexpected probe request: {req}"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            s.write_all(resp.as_bytes()).await.unwrap();
            s.flush().await.unwrap();
        });
        (addr.to_string(), handle)
    }

    #[tokio::test]
    async fn test_up_discovers_local_servers_auto_selects_and_falls_back_when_empty() {
        let dir = std::env::temp_dir().join(format!("mycel-up-local-{}", uuid::Uuid::new_v4()));

        // 1. LM Studio running with a model -> non-interactive auto-selects it
        let (lms_addr, lms_handle) = spawn_mock_local_probe_server(
            "/v1/models",
            r#"{"object":"list","data":[{"id":"qwen2.5-coder-7b-instruct"}]}"#,
        )
        .await;
        let paths1 = UpPaths {
            config_path: dir.join("c1/config.toml"),
            proxy_token_path: dir.join("c1/proxy.token"),
            env_file_path: dir.join("c1/env"),
        };
        let args1 = UpArgs {
            config: Some(paths1.config_path.clone()),
            port: 11435,
            daily_target: 5.0,
            dry_run: true,
            yes: true,
            non_interactive: true,
            install_service: false,
            harness: None,
        };
        let endpoints1 = local_models::LocalServerEndpoints {
            ollama_addr: String::new(),
            lm_studio_addr: lms_addr.clone(),
            llama_cpp_addr: String::new(),
            omlx_addr: String::new(),
        };
        let mut empty_in = std::io::Cursor::new(Vec::<u8>::new());
        let mut out = Vec::new();
        let report1 = execute_up_with_full_options(
            &args1,
            paths1,
            false,
            |_| None,
            &mut empty_in,
            &mut out,
            &endpoints1,
            1,
            |_| unreachable!(),
            local_models::detect_hardware_profile,
            |_| unreachable!(),
        )
        .await
        .unwrap();
        lms_handle.await.unwrap();

        let parsed1: crate::config::MycelConfig = toml::from_str(&report1.rendered_config).unwrap();
        assert!(parsed1.ai.local_enabled);
        assert_eq!(parsed1.local_backend, crate::config::LocalBackend::LlamaCpp);
        assert_eq!(parsed1.llama_cpp_url, format!("http://{lms_addr}/v1"));
        assert_eq!(parsed1.local_model, "qwen2.5-coder-7b-instruct");

        // 2. Ollama running with 0 models in non-interactive mode -> local_enabled = false
        let (ollama_addr, ollama_handle) =
            spawn_mock_local_probe_server("/api/tags", r#"{"models":[]}"#).await;
        let paths2 = UpPaths {
            config_path: dir.join("c2/config.toml"),
            proxy_token_path: dir.join("c2/proxy.token"),
            env_file_path: dir.join("c2/env"),
        };
        let endpoints2 = local_models::LocalServerEndpoints {
            ollama_addr,
            lm_studio_addr: String::new(),
            llama_cpp_addr: String::new(),
            omlx_addr: String::new(),
        };
        let report2 = execute_up_with_full_options(
            &args1,
            paths2,
            false,
            |_| None,
            &mut empty_in,
            &mut out,
            &endpoints2,
            1,
            |_| unreachable!(),
            local_models::detect_hardware_profile,
            |_| unreachable!(),
        )
        .await
        .unwrap();
        ollama_handle.await.unwrap();

        let parsed2: crate::config::MycelConfig = toml::from_str(&report2.rendered_config).unwrap();
        assert!(!parsed2.ai.local_enabled);
        assert!(report2.selected_local.is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_up_interactive_ollama_zero_models_pull_onboarding() {
        let dir = std::env::temp_dir().join(format!("mycel-up-pull-{}", uuid::Uuid::new_v4()));

        // 1. Interactive user picks recommended model #1 -> invokes pull and writes local_model
        let (ollama_addr1, h1) =
            spawn_mock_local_probe_server("/api/tags", r#"{"models":[]}"#).await;
        let paths1 = UpPaths {
            config_path: dir.join("p1/config.toml"),
            proxy_token_path: dir.join("p1/proxy.token"),
            env_file_path: dir.join("p1/env"),
        };
        let args = UpArgs {
            config: Some(paths1.config_path.clone()),
            port: 11435,
            daily_target: 5.0,
            dry_run: false,
            yes: false,
            non_interactive: false,
            install_service: false,
            harness: None,
        };
        let endpoints1 = local_models::LocalServerEndpoints {
            ollama_addr: ollama_addr1.clone(),
            lm_studio_addr: String::new(),
            llama_cpp_addr: String::new(),
            omlx_addr: String::new(),
        };
        let fake_hw = || local_models::HardwareProfile {
            total_ram_gib: 32,
            gpu_vram_gib: None,
            unified_memory: false,
            effective_budget_gib: 19,
        };
        // Answer 1 (pull qwen3:14b), then 'n' (do not install service); ANTHROPIC_API_KEY present so no cloud prompt
        let mut in1 = std::io::Cursor::new(b"1\nn\n".to_vec());
        let mut out1 = Vec::new();
        let mut pulled_models = Vec::new();
        let report1 = execute_up_with_full_options(
            &args,
            paths1.clone(),
            true,
            |k| (k == "ANTHROPIC_API_KEY").then(|| "sk-ant-test".to_string()),
            &mut in1,
            &mut out1,
            &endpoints1,
            1,
            |_| unreachable!(),
            fake_hw,
            |model| {
                pulled_models.push(model.to_string());
                Ok(())
            },
        )
        .await
        .unwrap();
        h1.await.unwrap();

        let prompt_text = String::from_utf8_lossy(&out1);
        assert!(prompt_text.contains("Hardware: 32 GiB RAM (effective budget ~19 GiB)"));
        assert!(prompt_text.contains("qwen3:14b"));
        assert!(prompt_text.contains("Skip (cloud-only)"));
        assert_eq!(pulled_models, vec!["qwen3:14b"]);

        let disk_cfg1: crate::config::MycelConfig =
            toml::from_str(&std::fs::read_to_string(&paths1.config_path).unwrap()).unwrap();
        assert!(disk_cfg1.ai.local_enabled);
        assert_eq!(disk_cfg1.local_backend, crate::config::LocalBackend::Ollama);
        assert_eq!(disk_cfg1.ollama_url, format!("http://{ollama_addr1}"));
        assert_eq!(disk_cfg1.local_model, "qwen3:14b");
        assert!(report1.selected_local.is_some());

        // 2. Interactive user picks #4 (Skip) -> no pull, local_enabled = false
        let (ollama_addr2, h2) =
            spawn_mock_local_probe_server("/api/tags", r#"{"models":[]}"#).await;
        let paths2 = UpPaths {
            config_path: dir.join("p2/config.toml"),
            proxy_token_path: dir.join("p2/proxy.token"),
            env_file_path: dir.join("p2/env"),
        };
        let endpoints2 = local_models::LocalServerEndpoints {
            ollama_addr: ollama_addr2,
            lm_studio_addr: String::new(),
            llama_cpp_addr: String::new(),
            omlx_addr: String::new(),
        };
        let mut in2 = std::io::Cursor::new(b"4\nn\n".to_vec());
        let mut out2 = Vec::new();
        let mut pulled_models2 = Vec::new();
        let report2 = execute_up_with_full_options(
            &args,
            paths2.clone(),
            true,
            |k| (k == "ANTHROPIC_API_KEY").then(|| "sk-ant-test".to_string()),
            &mut in2,
            &mut out2,
            &endpoints2,
            1,
            |_| unreachable!(),
            fake_hw,
            |model| {
                pulled_models2.push(model.to_string());
                Ok(())
            },
        )
        .await
        .unwrap();
        h2.await.unwrap();

        assert!(pulled_models2.is_empty());
        assert!(report2.selected_local.is_none());
        let disk_cfg2: crate::config::MycelConfig =
            toml::from_str(&std::fs::read_to_string(&paths2.config_path).unwrap()).unwrap();
        assert!(!disk_cfg2.ai.local_enabled);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_up_discovers_and_imports_pi_auth_json_keys_0600() {
        let dir = std::env::temp_dir().join(format!("fylgia-pi-auth-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let auth_path = dir.join("auth.json");

        let auth_json = serde_json::json!({
            "google": { "type": "api_key", "key": "goog-secret-value-1" },
            "openrouter": { "type": "api_key", "key": "or-secret-value-2" },
            "venice": { "type": "api_key", "key": "venice-secret-value-3" },
            "anthropic": { "type": "api_key", "key": "anth-secret-value-4" },
            "openai": { "type": "api_key", "key": "oai-secret-value-5" },
            "deepseek": { "type": "api_key", "key": "ds-secret-value-6" },
            "groq": { "type": "api_key", "key": "groq-secret-value-7" },
            "openai-codex": { "type": "oauth", "access": "oauth-should-skip" },
            "fylgia": { "type": "api_key", "key": "fylgia_local_proxy_skip" },
            "xai": { "type": "api_key", "key": "env:XAI_API_KEY" }
        });
        std::fs::write(
            &auth_path,
            serde_json::to_string_pretty(&auth_json).unwrap(),
        )
        .unwrap();

        let discovered = discover_pi_auth_keys(&auth_path);
        assert_eq!(discovered.len(), 7);
        for (pid, env_var) in [
            ("anthropic", "ANTHROPIC_API_KEY"),
            ("deepseek", "DEEPSEEK_API_KEY"),
            ("google", "GEMINI_API_KEY"),
            ("groq", "GROQ_API_KEY"),
            ("openai", "OPENAI_API_KEY"),
            ("openrouter", "OPENROUTER_API_KEY"),
            ("venice", "VENICE_API_KEY"),
        ] {
            assert!(
                discovered
                    .iter()
                    .any(|k| k.provider_id == pid && k.env_var == env_var),
                "missing discovered key for {pid}/{env_var}: {discovered:?}"
            );
        }
        // Debug impl must never leak raw secrets
        let dbg = format!("{discovered:?}");
        assert!(!dbg.contains("goog-secret-value-1"));
        assert!(!dbg.contains("or-secret-value-2"));

        // 1. Interactive `fylgia up` offers import (Y) and writes 0600 env file without printing secrets
        let paths1 = UpPaths {
            config_path: dir.join("cfg1/config.toml"),
            proxy_token_path: dir.join("cfg1/proxy.token"),
            env_file_path: dir.join("cfg1/env"),
        };
        let args1 = UpArgs {
            config: Some(paths1.config_path.clone()),
            port: 11435,
            daily_target: 5.0,
            dry_run: false,
            yes: false,
            non_interactive: false,
            install_service: false,
            harness: None,
        };
        let endpoints = local_models::LocalServerEndpoints {
            ollama_addr: "127.0.0.1:1".to_string(),
            lm_studio_addr: String::new(),
            llama_cpp_addr: "127.0.0.1:1".to_string(),
            omlx_addr: String::new(),
        };
        let mut in1 = std::io::Cursor::new(b"y\nn\n".to_vec());
        let mut out1 = Vec::new();
        let report1 = execute_up_with_pi_auth(
            &args1,
            paths1.clone(),
            Some(&auth_path),
            true,
            |_| None,
            &mut in1,
            &mut out1,
            &endpoints,
            1,
            |_| unreachable!(),
            local_models::detect_hardware_profile,
            local_models::run_ollama_pull,
        )
        .await
        .unwrap();

        assert!(report1.env_file_written);
        assert_eq!(report1.imported_pi_providers.len(), 7);
        for pid in [
            "anthropic",
            "deepseek",
            "google",
            "groq",
            "openai",
            "openrouter",
            "venice",
        ] {
            assert!(
                report1.detected_providers.iter().any(|p| p.id == pid),
                "expected detected provider {pid}"
            );
        }
        assert!(paths1.env_file_path.exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&paths1.env_file_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600, "env file must have 0600 permissions");
        }

        let env_disk = std::fs::read_to_string(&paths1.env_file_path).unwrap();
        assert!(env_disk.contains("GEMINI_API_KEY='goog-secret-value-1'"));
        assert!(env_disk.contains("OPENROUTER_API_KEY='or-secret-value-2'"));
        assert!(env_disk.contains("VENICE_API_KEY='venice-secret-value-3'"));

        let prompt_str = String::from_utf8_lossy(&out1);
        let report_str = format_up_report(&report1);
        for raw_secret in [
            "goog-secret-value-1",
            "or-secret-value-2",
            "venice-secret-value-3",
            "anth-secret-value-4",
            "oai-secret-value-5",
            "ds-secret-value-6",
            "groq-secret-value-7",
        ] {
            assert!(
                !prompt_str.contains(raw_secret),
                "raw secret leaked in prompt output"
            );
            assert!(
                !report_str.contains(raw_secret),
                "raw secret leaked in report output"
            );
        }
        assert!(prompt_str.contains("OPENROUTER_API_KEY"));
        assert!(report_str.contains("Imported Pi auth keys"));

        // 2. Interactive user declining ('n') skips importing Pi keys
        let paths2 = UpPaths {
            config_path: dir.join("cfg2/config.toml"),
            proxy_token_path: dir.join("cfg2/proxy.token"),
            env_file_path: dir.join("cfg2/env"),
        };
        let mut in2 = std::io::Cursor::new(b"n\n\nn\n".to_vec());
        let mut out2 = Vec::new();
        let report2 = execute_up_with_pi_auth(
            &args1,
            paths2.clone(),
            Some(&auth_path),
            true,
            |_| None,
            &mut in2,
            &mut out2,
            &endpoints,
            1,
            |_| unreachable!(),
            local_models::detect_hardware_profile,
            local_models::run_ollama_pull,
        )
        .await
        .unwrap();
        assert!(report2.imported_pi_providers.is_empty());
        let env2_contents = std::fs::read_to_string(&paths2.env_file_path).unwrap();
        assert!(
            env2_contents.contains("FYLGIA_PROXY_API_KEY="),
            "fylgia up should persist FYLGIA_PROXY_API_KEY for wired harnesses"
        );
        assert!(
            !env2_contents.contains("OPENROUTER_API_KEY="),
            "declined Pi provider keys must not be imported into env"
        );

        // 3. `--yes` imports automatically without prompting
        let paths3 = UpPaths {
            config_path: dir.join("cfg3/config.toml"),
            proxy_token_path: dir.join("cfg3/proxy.token"),
            env_file_path: dir.join("cfg3/env"),
        };
        let args_yes = UpArgs {
            config: Some(paths3.config_path.clone()),
            port: 11435,
            daily_target: 5.0,
            dry_run: false,
            yes: true,
            non_interactive: false,
            install_service: false,
            harness: None,
        };
        let mut empty_in = std::io::Cursor::new(Vec::<u8>::new());
        let mut out3 = Vec::new();
        let report3 = execute_up_with_pi_auth(
            &args_yes,
            paths3.clone(),
            Some(&auth_path),
            false,
            |_| None,
            &mut empty_in,
            &mut out3,
            &endpoints,
            1,
            |_| unreachable!(),
            local_models::detect_hardware_profile,
            local_models::run_ollama_pull,
        )
        .await
        .unwrap();
        assert!(report3.env_file_written);
        assert_eq!(report3.imported_pi_providers.len(), 7);
        assert!(paths3.env_file_path.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_phase6_sovereignty_cli_parsing_and_execution() {
        // 1. `fylgia mesh revoke <device_id>`
        let revoke = parse(&["fylgia", "mesh", "revoke", "peer-xyz-123"]);
        assert_eq!(
            revoke.command,
            Some(Command::Mesh {
                action: MeshCommand::Revoke {
                    device_id: "peer-xyz-123".to_string(),
                    trusted_peers: None,
                }
            })
        );

        let revoke_offline = parse(&[
            "fylgia",
            "mesh",
            "revoke",
            "peer-xyz-123",
            "--trusted-peers",
            "/tmp/trusted_peers.json",
        ]);
        assert_eq!(
            revoke_offline.command,
            Some(Command::Mesh {
                action: MeshCommand::Revoke {
                    device_id: "peer-xyz-123".to_string(),
                    trusted_peers: Some(PathBuf::from("/tmp/trusted_peers.json")),
                }
            })
        );

        // 2. `fylgia export <output_path> [--passphrase-env <VAR>]`
        let export_default = parse(&["fylgia", "export", "/tmp/sovereign.enc"]);
        assert_eq!(
            export_default.command,
            Some(Command::Export(ExportArgs {
                output_path: PathBuf::from("/tmp/sovereign.enc"),
                passphrase_env: None,
                data_dir: None,
                config_dir: None,
            }))
        );

        let export_env = parse(&[
            "fylgia",
            "export",
            "/tmp/sovereign.enc",
            "--passphrase-env",
            "MY_BACKUP_PASS",
        ]);
        assert_eq!(
            export_env.command,
            Some(Command::Export(ExportArgs {
                output_path: PathBuf::from("/tmp/sovereign.enc"),
                passphrase_env: Some("MY_BACKUP_PASS".to_string()),
                data_dir: None,
                config_dir: None,
            }))
        );

        let import_cmd = parse(&[
            "fylgia",
            "import",
            "/tmp/sovereign.enc",
            "--passphrase-env",
            "MY_BACKUP_PASS",
            "--force",
        ]);
        assert_eq!(
            import_cmd.command,
            Some(Command::Import(ImportArgs {
                archive_path: PathBuf::from("/tmp/sovereign.enc"),
                passphrase_env: Some("MY_BACKUP_PASS".to_string()),
                data_dir: None,
                config_dir: None,
                force: true,
            }))
        );

        let audit_verify = parse(&["fylgia", "audit", "verify", "--json"]);
        assert_eq!(
            audit_verify.command,
            Some(Command::Audit(AuditArgs {
                action: AuditCommand::Verify {
                    path: None,
                    json: true,
                }
            }))
        );

        let audit_tail = parse(&["fylgia", "audit", "tail", "-n", "10"]);
        assert_eq!(
            audit_tail.command,
            Some(Command::Audit(AuditArgs {
                action: AuditCommand::Tail {
                    lines: 10,
                    path: None,
                    json: false,
                }
            }))
        );

        // Passphrase resolution rejects missing env var and succeeds when provided
        let mut empty_in = std::io::Cursor::new(Vec::<u8>::new());
        let mut sink = Vec::<u8>::new();
        assert!(resolve_export_passphrase(
            Some("MISSING_VAR"),
            false,
            &|_| None,
            &mut empty_in,
            &mut sink
        )
        .is_err());
        let pass = resolve_export_passphrase(
            Some("MY_BACKUP_PASS"),
            false,
            &|k| (k == "MY_BACKUP_PASS").then(|| "hunter2-sovereign".to_string()),
            &mut empty_in,
            &mut sink,
        )
        .unwrap();
        assert_eq!(pass, "hunter2-sovereign");

        // 3. `fylgia nuke --confirm [--dry-run]`
        let nuke_confirm = parse(&["fylgia", "nuke", "--confirm"]);
        assert_eq!(
            nuke_confirm.command,
            Some(Command::Nuke(NukeArgs {
                confirm: true,
                dry_run: false,
                data_dir: None,
                config_dir: None,
            }))
        );

        let nuke_dry = parse(&["fylgia", "nuke", "--confirm", "--dry-run"]);
        assert_eq!(
            nuke_dry.command,
            Some(Command::Nuke(NukeArgs {
                confirm: true,
                dry_run: true,
                data_dir: None,
                config_dir: None,
            }))
        );

        // Executing nuke without --confirm and without --dry-run is refused
        let dir = std::env::temp_dir().join(format!("fylgia-cli-nuke-{}", uuid::Uuid::new_v4()));
        let data_dir = dir.join("data");
        let cfg_dir = dir.join("cfg");
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::create_dir_all(&cfg_dir).unwrap();
        std::fs::write(data_dir.join("device_key"), [0x11; 32]).unwrap();
        std::fs::write(cfg_dir.join("proxy.token"), "tok").unwrap();

        let unconfirmed = NukeArgs {
            confirm: false,
            dry_run: false,
            data_dir: Some(data_dir.clone()),
            config_dir: Some(cfg_dir.clone()),
        };
        assert!(execute_nuke(&unconfirmed).is_err());
        assert!(data_dir.join("device_key").exists());

        let dry_run_args = NukeArgs {
            confirm: true,
            dry_run: true,
            data_dir: Some(data_dir.clone()),
            config_dir: Some(cfg_dir.clone()),
        };
        let dry_rep = execute_nuke(&dry_run_args).unwrap();
        assert!(dry_rep.dry_run);
        assert!(data_dir.join("device_key").exists());

        let confirmed_args = NukeArgs {
            confirm: true,
            dry_run: false,
            data_dir: Some(data_dir.clone()),
            config_dir: Some(cfg_dir.clone()),
        };
        let real_rep = execute_nuke(&confirmed_args).unwrap();
        assert!(!real_rep.dry_run);
        assert_eq!(real_rep.wiped_count, 2);
        assert!(!data_dir.join("device_key").exists());
        assert!(!cfg_dir.join("proxy.token").exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_sprint3_memory_and_bus_cli_parsing() {
        let mem_update = parse(&[
            "fylgia",
            "memory",
            "update",
            "rec-123",
            "--content",
            "updated note",
            "--scope",
            "project:fylgia",
            "--tags",
            "a,b",
        ]);
        assert_eq!(
            mem_update.command,
            Some(Command::Memory(MemoryArgs {
                json: false,
                store: None,
                action: MemoryCommand::Update {
                    id: "rec-123".to_string(),
                    content: Some("updated note".to_string()),
                    scope: Some("project:fylgia".to_string()),
                    tags: Some(vec!["a".to_string(), "b".to_string()]),
                },
            }))
        );

        let mem_policy = parse(&["fylgia", "memory", "sync-policy", "rec-123", "synced"]);
        assert_eq!(
            mem_policy.command,
            Some(Command::Memory(MemoryArgs {
                json: false,
                store: None,
                action: MemoryCommand::SyncPolicy {
                    id: "rec-123".to_string(),
                    policy: "synced".to_string(),
                },
            }))
        );

        let bus_reg = parse(&[
            "fylgia",
            "bus",
            "--json",
            "register",
            "agent-1",
            "--harness",
            "codex",
            "--workspace",
            "/tmp/repo",
        ]);
        assert_eq!(
            bus_reg.command,
            Some(Command::Bus(BusArgs {
                json: true,
                action: BusCommand::Register {
                    agent_id: "agent-1".to_string(),
                    harness: "codex".to_string(),
                    workspace: Some("/tmp/repo".to_string()),
                },
            }))
        );

        let bus_send = parse(&[
            "fylgia", "bus", "send", "--from", "a", "--to", "b", "--topic", "sync", "hello",
            "world",
        ]);
        assert_eq!(
            bus_send.command,
            Some(Command::Bus(BusArgs {
                json: false,
                action: BusCommand::Send {
                    from: "a".to_string(),
                    to: Some("b".to_string()),
                    topic: Some("sync".to_string()),
                    message: vec!["hello".to_string(), "world".to_string()],
                },
            }))
        );

        let bus_inbox = parse(&["fylgia", "bus", "inbox", "b", "--peek", "--limit", "5"]);
        assert_eq!(
            bus_inbox.command,
            Some(Command::Bus(BusArgs {
                json: false,
                action: BusCommand::Inbox {
                    agent_id: "b".to_string(),
                    limit: 5,
                    peek: true,
                },
            }))
        );

        let bus_lock = parse(&[
            "fylgia",
            "bus",
            "lock",
            "src/lib.rs",
            "--owner",
            "a",
            "--ttl",
            "60",
        ]);
        assert_eq!(
            bus_lock.command,
            Some(Command::Bus(BusArgs {
                json: false,
                action: BusCommand::Lock {
                    resource: "src/lib.rs".to_string(),
                    owner: "a".to_string(),
                    ttl: 60,
                },
            }))
        );

        let bus_unlock = parse(&["fylgia", "bus", "unlock", "src/lib.rs", "--owner", "a"]);
        assert_eq!(
            bus_unlock.command,
            Some(Command::Bus(BusArgs {
                json: false,
                action: BusCommand::Unlock {
                    resource: "src/lib.rs".to_string(),
                    owner: "a".to_string(),
                },
            }))
        );

        assert_eq!(
            parse(&["fylgia", "bus", "agents"]).command,
            Some(Command::Bus(BusArgs {
                json: false,
                action: BusCommand::Agents { discover: false },
            }))
        );
        assert_eq!(
            parse(&["fylgia", "bus", "locks"]).command,
            Some(Command::Bus(BusArgs {
                json: false,
                action: BusCommand::Locks,
            }))
        );
    }

    #[tokio::test]
    async fn test_sprint4_doctor_watch_and_ipc_uptime() {
        // 1. CLI parsing for `watch` and `doctor`
        assert_eq!(
            parse(&["fylgia", "watch", "--once", "--json", "--limit", "5"]).command,
            Some(Command::Watch(WatchArgs {
                once: true,
                json: true,
                interval_ms: 2000,
                limit: 5,
                audit_log: None,
            }))
        );
        assert_eq!(
            parse(&["fylgia", "doctor", "--json"]).command,
            Some(Command::Doctor(DoctorArgs {
                json: true,
                config: None,
                audit_log: None,
            }))
        );

        // 2. Spin up a live daemon with backdated started_at so uptime >= 5s.
        let dir = std::env::temp_dir().join(format!("fylgia-s4-cli-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let sock_path = dir.join("runtime.sock");
        let cfg_path = dir.join("config.toml");
        let audit_path = dir.join("audit.jsonl");

        std::fs::write(&cfg_path, "local_model = \"qwen3:8b\"\n").unwrap();

        let mut cfg = crate::config::MycelConfig {
            context_path: dir.to_string_lossy().to_string(),
            ollama_url: "http://127.0.0.1:9".to_string(),
            llama_cpp_url: "http://127.0.0.1:9".to_string(),
            local_model: "qwen3:8b".to_string(),
            ipc_socket_path: sock_path.to_string_lossy().to_string(),
            ..Default::default()
        };
        cfg.mcp.enabled = false;
        cfg.sandbox.mode = crate::config::SandboxMode::Host;

        let context_manager = crate::context::ContextManager::new(&cfg).await.unwrap();
        let ai_router = crate::ai::AiRouter::cloud_only(&cfg).await.unwrap();
        let executor = crate::executor::CodeExecutor::new(&cfg).unwrap();
        let policy_evaluator = crate::policy::PolicyEvaluator::with_defaults();
        let confirmations = crate::policy::ConfirmationStore::new();
        let (event_bus, _) = tokio::sync::broadcast::channel(16);
        let mcp_manager = crate::mcp::McpManager::new(&cfg.mcp, ".", event_bus.clone())
            .await
            .unwrap();
        let sync_service = crate::sync::SyncService::new(&cfg, None, event_bus.clone())
            .await
            .unwrap();
        let selfdev =
            crate::selfdev::SelfDevService::new(cfg.selfdev.clone(), dir.join("selfdev.json"))
                .await;
        let command_registry =
            crate::commands::CommandRegistry::load(dir.join("commands.json")).await;
        let audit_logger =
            std::sync::Arc::new(crate::audit::AuditLogger::new(audit_path.clone()).unwrap());
        audit_logger
            .log(crate::audit::AuditEvent::new("inference", "allowed"))
            .unwrap();
        let memory_service = crate::memory::MemoryService::open(dir.join("memory.jsonl"))
            .await
            .unwrap();
        let agent_bus =
            crate::agent_bus::AgentBus::with_persistence(dir.join("agent_bus.jsonl")).unwrap();
        let acp_router = crate::agent_bus::acp::AcpRouter::new(agent_bus.clone());
        #[cfg(feature = "collective")]
        let collective_service = crate::collective::CollectiveService::new(&cfg, false)
            .await
            .unwrap();

        let runtime = crate::MycelRuntime {
            config: cfg.clone(),
            context_manager,
            ai_router,
            executor,
            policy_evaluator,
            confirmations,
            sync_service,
            mcp_manager,
            selfdev,
            command_registry,
            audit_logger,
            memory_service,
            agent_bus,
            acp_router,
            #[cfg(feature = "collective")]
            collective_service,
            event_bus,
            started_at: std::time::Instant::now()
                .checked_sub(std::time::Duration::from_secs(7))
                .unwrap_or_else(std::time::Instant::now),
        };

        let ipc_server = std::sync::Arc::new(crate::ipc::IpcServer::new(&runtime).await.unwrap());
        let ipc_task = {
            let s = std::sync::Arc::clone(&ipc_server);
            tokio::spawn(async move {
                let _ = s.run().await;
            })
        };
        tokio::task::yield_now().await;

        let sock_str = sock_path.to_string_lossy().to_string();

        // 3. Watch snapshot reports live daemon, uptime >= 5, and recent audit entry.
        let snap = build_watch_snapshot(&sock_str, Some(&audit_path), 10).await;
        assert_eq!(snap["daemon"]["running"], true);
        assert!(
            snap["daemon"]["uptime_secs"].as_u64().unwrap_or(0) >= 5,
            "IPC uptime must be tracked, got: {snap}"
        );
        assert_eq!(snap["recent_audit"].as_array().unwrap().len(), 1);
        let rendered = render_watch_snapshot_text(&snap);
        assert!(rendered.contains("RUNNING"));

        // 4. Doctor passes with valid config + valid hash-chained audit log.
        let doc_args = DoctorArgs {
            json: true,
            config: Some(cfg_path.clone()),
            audit_log: Some(audit_path.clone()),
        };
        let doc = run_doctor(&doc_args, &sock_str).await;
        let ipc_check = doc.checks.iter().find(|c| c.name == "daemon_ipc").unwrap();
        assert_eq!(ipc_check.status, "ok");
        assert!(ipc_check.detail.contains("uptime="));
        let audit_check = doc.checks.iter().find(|c| c.name == "audit_chain").unwrap();
        assert_eq!(audit_check.status, "ok");

        // 5. Tampering with audit.jsonl causes doctor to report `ok == false` and `audit_chain == fail`.
        let tampered = std::fs::read_to_string(&audit_path)
            .unwrap()
            .replace("\"allowed\"", "\"tampered\"");
        std::fs::write(&audit_path, tampered).unwrap();
        let doc_tampered = run_doctor(&doc_args, &sock_str).await;
        assert!(!doc_tampered.ok);
        let audit_bad = doc_tampered
            .checks
            .iter()
            .find(|c| c.name == "audit_chain")
            .unwrap();
        assert_eq!(audit_bad.status, "fail");

        ipc_task.abort();
        drop(ipc_server);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
