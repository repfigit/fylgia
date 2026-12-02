//! Configuration for Mycel Runtime

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

/// Configuration for a custom or overridden AI inference provider.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct CustomProviderConfig {
    #[serde(default)]
    pub api: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default)]
    pub default_model: Option<String>,
    #[serde(default)]
    pub headers: HashMap<String, String>,
    #[serde(default)]
    pub requires_auth: Option<bool>,
}

/// Which local inference backend to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum LocalBackend {
    /// Probe llama-cpp first, then fall back to Ollama.
    #[default]
    Auto,
    /// Use Ollama (`/api/generate`).
    Ollama,
    /// Use llama.cpp OpenAI-compatible server (`/v1/chat/completions`).
    #[serde(alias = "llamacpp", alias = "llama_cpp")]
    LlamaCpp,
}

impl LocalBackend {
    /// Stable kebab-case name used in logs and diagnostics.
    pub fn as_str(&self) -> &'static str {
        match self {
            LocalBackend::Auto => "auto",
            LocalBackend::Ollama => "ollama",
            LocalBackend::LlamaCpp => "llama-cpp",
        }
    }

    /// Parse a backend name case-insensitively, accepting common aliases.
    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(LocalBackend::Auto),
            "ollama" => Some(LocalBackend::Ollama),
            "llama-cpp" | "llamacpp" | "llama_cpp" => Some(LocalBackend::LlamaCpp),
            _ => None,
        }
    }
}

/// System identity and directory paths (`[system]` section).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SystemConfig {
    #[serde(default = "default_hostname")]
    pub hostname: String,
    #[serde(default = "default_node_name")]
    pub node_name: String,
    #[serde(default = "default_data_dir")]
    pub data_dir: String,
    #[serde(default = "default_cache_dir")]
    pub cache_dir: String,
    #[serde(default = "default_config_dir")]
    pub config_dir: String,
}

impl Default for SystemConfig {
    fn default() -> Self {
        Self {
            hostname: default_hostname(),
            node_name: default_node_name(),
            data_dir: default_data_dir(),
            cache_dir: default_cache_dir(),
            config_dir: default_config_dir(),
        }
    }
}

fn default_hostname() -> String {
    "mycel".to_string()
}
fn default_node_name() -> String {
    "default".to_string()
}
fn default_data_dir() -> String {
    "/var/lib/mycel".to_string()
}
fn default_cache_dir() -> String {
    "/var/cache/mycel".to_string()
}
fn default_config_dir() -> String {
    "/etc/mycel".to_string()
}

/// `[ai]` section in `config.toml`. Values set here sync into `MycelConfig`'s
/// top-level fields while remaining backwards-compatible with top-level keys.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AiConfig {
    #[serde(default)]
    pub local_backend: Option<LocalBackend>,
    #[serde(default = "default_true")]
    pub local_enabled: bool,
    #[serde(default)]
    pub local_model: Option<String>,
    #[serde(default)]
    pub local_url: Option<String>,
    #[serde(default)]
    pub llama_cpp_url: Option<String>,
    #[serde(default = "default_local_timeout_secs")]
    pub local_timeout_secs: u64,
    #[serde(default)]
    pub cloud_enabled: bool,
    #[serde(default)]
    pub cloud_provider: Option<String>,
    #[serde(default)]
    pub cloud_api_key: Option<String>,
    #[serde(default)]
    pub cloud_model: Option<String>,
    #[serde(default = "default_cloud_timeout_secs")]
    pub cloud_timeout_secs: u64,
    #[serde(default)]
    pub prefer_local: Option<bool>,
    #[serde(default = "default_escalate_threshold")]
    pub escalate_threshold: f32,
}

impl Default for AiConfig {
    fn default() -> Self {
        Self {
            local_backend: None,
            local_enabled: true,
            local_model: None,
            local_url: None,
            llama_cpp_url: None,
            local_timeout_secs: default_local_timeout_secs(),
            cloud_enabled: false,
            cloud_provider: None,
            cloud_api_key: None,
            cloud_model: None,
            cloud_timeout_secs: default_cloud_timeout_secs(),
            prefer_local: None,
            escalate_threshold: default_escalate_threshold(),
        }
    }
}

fn default_local_timeout_secs() -> u64 {
    120
}
fn default_cloud_timeout_secs() -> u64 {
    60
}
fn default_escalate_threshold() -> f32 {
    0.7
}

/// `[ui]` section in `config.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UiConfig {
    #[serde(default = "default_layout")]
    pub default_layout: String,
    #[serde(default = "default_theme")]
    pub theme: String,
    #[serde(default = "default_font_family")]
    pub font_family: String,
    #[serde(default = "default_true")]
    pub learn_from_usage: bool,
    #[serde(default)]
    pub adopt_collective_patterns: bool,
}

impl Default for UiConfig {
    fn default() -> Self {
        Self {
            default_layout: default_layout(),
            theme: default_theme(),
            font_family: default_font_family(),
            learn_from_usage: true,
            adopt_collective_patterns: false,
        }
    }
}

fn default_layout() -> String {
    "conversation".to_string()
}
fn default_theme() -> String {
    "dark".to_string()
}
fn default_font_family() -> String {
    "monospace".to_string()
}

/// `[logging]` section in `config.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoggingConfig {
    #[serde(default = "default_log_level")]
    pub level: String,
    #[serde(default = "default_log_file")]
    pub file: String,
    #[serde(default = "default_log_max_size_mb")]
    pub max_size_mb: u32,
    #[serde(default = "default_log_max_files")]
    pub max_files: u32,
}

impl Default for LoggingConfig {
    fn default() -> Self {
        Self {
            level: default_log_level(),
            file: default_log_file(),
            max_size_mb: default_log_max_size_mb(),
            max_files: default_log_max_files(),
        }
    }
}

fn default_log_level() -> String {
    "info".to_string()
}
fn default_log_file() -> String {
    "/var/log/mycel/runtime.log".to_string()
}
fn default_log_max_size_mb() -> u32 {
    100
}
fn default_log_max_files() -> u32 {
    5
}

/// Governance and organization policy floor configuration (`[policy]` section).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct OrgPolicyConfig {
    /// Optional path to a signed org policy bundle JSON file.
    pub bundle_path: Option<String>,
    /// Optional hex key or path to key file for verifying the org policy bundle.
    pub key_path: Option<String>,
    /// Monthly cloud spend ceiling in USD (0.0 = unlimited).
    pub monthly_budget_usd: f64,
    /// Single-call cloud spend ceiling in USD (0.0 = unlimited).
    pub max_single_call_usd: f64,
    /// Optional allowlist of cloud provider IDs (`None` = unrestricted).
    pub allowed_providers: Option<Vec<String>>,
    /// Model IDs explicitly denied by local or organization policy.
    pub denied_models: Vec<String>,
    /// Commands explicitly denied by local or organization policy.
    pub denied_commands: Vec<String>,
    /// Organization ID of the applied org policy bundle, if any.
    pub active_org_id: Option<String>,
}

impl Default for OrgPolicyConfig {
    fn default() -> Self {
        Self {
            bundle_path: None,
            key_path: None,
            monthly_budget_usd: 0.0,
            max_single_call_usd: 0.0,
            allowed_providers: None,
            denied_models: Vec::new(),
            denied_commands: Vec::new(),
            active_org_id: None,
        }
    }
}

/// Lightweight placeholder for `[collective]` when compiled without the `collective` feature.
#[cfg(not(feature = "collective"))]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CollectiveConfig {
    pub enabled: bool,
    pub near_network: String,
    pub near_rpc_url: String,
    pub near_account: String,
    pub near_contract: String,
    pub ipfs_enabled: bool,
    pub ipfs_api: String,
    pub bittensor_enabled: bool,
    pub bittensor_api_url: Option<String>,
    pub bittensor_network: String,
    pub bittensor_subnet: u16,
    pub share_patterns: bool,
    pub differential_privacy_epsilon: f64,
}

#[cfg(not(feature = "collective"))]
impl Default for CollectiveConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            near_network: "testnet".to_string(),
            near_rpc_url: String::new(),
            near_account: String::new(),
            near_contract: "patterns.mycel.testnet".to_string(),
            ipfs_enabled: false,
            ipfs_api: "http://127.0.0.1:5001".to_string(),
            bittensor_enabled: false,
            bittensor_api_url: None,
            bittensor_network: "finney".to_string(),
            bittensor_subnet: 0,
            share_patterns: false,
            differential_privacy_epsilon: 1.0,
        }
    }
}

/// Main configuration struct
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(from = "MycelConfigRaw")]
pub struct MycelConfig {
    /// Local inference backend selection (auto, ollama, llama-cpp)
    #[serde(default)]
    pub local_backend: LocalBackend,

    /// URL for local Ollama instance
    #[serde(default = "default_ollama_url")]
    pub ollama_url: String,

    /// URL for local llama.cpp OpenAI-compatible server
    #[serde(default = "default_llama_cpp_url")]
    pub llama_cpp_url: String,

    /// Local model to use (Ollama model name)
    #[serde(default = "default_local_model")]
    pub local_model: String,

    /// Cloud provider ID (empty = auto-detect from configured keys)
    #[serde(default)]
    pub cloud_provider: String,

    /// Cloud model to use (OpenRouter model name, e.g. "anthropic/claude-sonnet-4")
    #[serde(default = "default_cloud_model")]
    pub cloud_model: String,

    /// OpenRouter API key (get one at https://openrouter.ai/keys)
    #[serde(default)]
    pub openrouter_api_key: String,

    /// Custom or overridden AI provider definitions
    #[serde(default)]
    pub providers: HashMap<String, CustomProviderConfig>,

    /// Prefer cloud over local LLM (useful in low-resource environments)
    #[serde(default)]
    pub prefer_cloud: bool,

    /// Path to store context and state
    #[serde(default = "default_context_path")]
    pub context_path: String,

    /// Path to store generated code
    #[serde(default = "default_code_path")]
    pub code_path: String,

    /// IPC socket path
    #[serde(default = "default_ipc_path")]
    pub ipc_socket_path: String,

    /// Maximum tokens for local model
    #[serde(default = "default_max_tokens")]
    pub local_max_tokens: u32,

    /// Force cloud for complex tasks (default: false - local LLM is primary)
    #[serde(default = "default_false")]
    pub force_cloud_for_complex: bool,

    /// Execution timeout in seconds (default: 30)
    #[serde(default = "default_execution_timeout")]
    pub execution_timeout_secs: u64,

    /// Memory limit for code execution in MB (default: 512)
    #[serde(default = "default_execution_memory")]
    pub execution_memory_mb: u32,

    /// Blockchain synchronization settings
    #[serde(default)]
    pub blockchain_sync: bool,

    /// NEAR account for identity and global mesh
    #[serde(default)]
    pub near_account: Option<String>,

    /// Auto-router configuration (local-vs-cloud decision list)
    #[serde(default)]
    pub router: crate::ai::router::RouterConfig,

    /// Self-development loop (auto-filing GitHub issues for limitations)
    #[serde(default)]
    pub selfdev: crate::selfdev::SelfDevConfig,

    /// MCP (Model Context Protocol) configuration
    #[serde(default)]
    pub mcp: McpConfig,

    /// Personal device mesh (sync between the user's own devices)
    #[serde(default)]
    pub mesh: MeshConfig,

    /// Isolation for AI-generated code execution
    #[serde(default)]
    pub sandbox: SandboxConfig,

    /// Execution-recovery policy for failed sandboxed runs
    #[serde(default)]
    pub recovery: crate::recovery::RecoveryConfig,

    /// Collective intelligence network (NEAR, IPFS, Bittensor)
    #[cfg(feature = "collective")]
    #[serde(default)]
    pub collective: crate::collective::CollectiveConfig,

    /// Collective intelligence network (placeholder when `collective` feature is disabled)
    #[cfg(not(feature = "collective"))]
    #[serde(default)]
    pub collective: CollectiveConfig,

    /// System identity and directory paths (`[system]` section)
    #[serde(default)]
    pub system: SystemConfig,

    /// `[ai]` section (values sync into top-level AI fields)
    #[serde(default)]
    pub ai: AiConfig,

    /// `[ui]` section
    #[serde(default)]
    pub ui: UiConfig,

    /// `[logging]` section
    #[serde(default)]
    pub logging: LoggingConfig,

    /// `[proxy]` section (loopback OpenAI-compatible AI governance proxy)
    #[serde(default)]
    pub proxy: crate::proxy::ProxyConfig,

    /// `[dlp]` section (structured outbound Data Loss Prevention)
    #[serde(default)]
    pub dlp: crate::policy::dlp::DlpConfig,

    /// `[policy]` section (organization policy bundle and monotonic floors)
    #[serde(default)]
    pub policy: OrgPolicyConfig,

    /// `[otlp]` section (optional, disabled-by-default OTLP/HTTP JSON telemetry exporter)
    #[serde(default)]
    pub otlp: crate::audit::OtlpConfig,

    /// `[gateway]` section (optional, disabled-by-default upstream enterprise gateway sidecar client)
    #[serde(default)]
    pub gateway: crate::proxy::gateway::UpstreamGatewayConfig,

    /// `[pricing]` section (optional per-model USD/1M token pricing overrides)
    #[serde(default)]
    pub pricing: crate::ai::spend::PricingConfig,
}

/// Raw deserialization target for `MycelConfig` with `deny_unknown_fields`
/// so unknown TOML keys are rejected rather than silently dropped.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct MycelConfigRaw {
    #[serde(default)]
    local_backend: LocalBackend,
    #[serde(default = "default_ollama_url")]
    ollama_url: String,
    #[serde(default = "default_llama_cpp_url")]
    llama_cpp_url: String,
    #[serde(default = "default_local_model")]
    local_model: String,
    #[serde(default)]
    cloud_provider: String,
    #[serde(default = "default_cloud_model")]
    cloud_model: String,
    #[serde(default)]
    openrouter_api_key: String,
    #[serde(default)]
    providers: HashMap<String, CustomProviderConfig>,
    #[serde(default)]
    prefer_cloud: bool,
    #[serde(default = "default_context_path")]
    context_path: String,
    #[serde(default = "default_code_path")]
    code_path: String,
    #[serde(default = "default_ipc_path")]
    ipc_socket_path: String,
    #[serde(default = "default_max_tokens")]
    local_max_tokens: u32,
    #[serde(default = "default_false")]
    force_cloud_for_complex: bool,
    #[serde(default = "default_execution_timeout")]
    execution_timeout_secs: u64,
    #[serde(default = "default_execution_memory")]
    execution_memory_mb: u32,
    #[serde(default)]
    blockchain_sync: bool,
    #[serde(default)]
    near_account: Option<String>,
    #[serde(default)]
    router: crate::ai::router::RouterConfig,
    #[serde(default)]
    selfdev: crate::selfdev::SelfDevConfig,
    #[serde(default)]
    mcp: McpConfig,
    #[serde(default)]
    mesh: MeshConfig,
    #[serde(default)]
    sandbox: SandboxConfig,
    #[serde(default)]
    recovery: crate::recovery::RecoveryConfig,
    #[cfg(feature = "collective")]
    #[serde(default)]
    collective: crate::collective::CollectiveConfig,
    #[cfg(not(feature = "collective"))]
    #[serde(default)]
    collective: CollectiveConfig,
    #[serde(default)]
    system: SystemConfig,
    #[serde(default)]
    ai: AiConfig,
    #[serde(default)]
    ui: UiConfig,
    #[serde(default)]
    logging: LoggingConfig,
    #[serde(default)]
    proxy: crate::proxy::ProxyConfig,
    #[serde(default)]
    dlp: crate::policy::dlp::DlpConfig,
    #[serde(default)]
    policy: OrgPolicyConfig,
    #[serde(default)]
    otlp: crate::audit::OtlpConfig,
    #[serde(default)]
    gateway: crate::proxy::gateway::UpstreamGatewayConfig,
    #[serde(default)]
    pricing: crate::ai::spend::PricingConfig,
}

impl From<MycelConfigRaw> for MycelConfig {
    fn from(raw: MycelConfigRaw) -> Self {
        let mut cfg = Self {
            local_backend: raw.local_backend,
            ollama_url: raw.ollama_url,
            llama_cpp_url: raw.llama_cpp_url,
            local_model: raw.local_model,
            cloud_provider: raw.cloud_provider,
            cloud_model: raw.cloud_model,
            openrouter_api_key: raw.openrouter_api_key,
            providers: raw.providers,
            prefer_cloud: raw.prefer_cloud,
            context_path: raw.context_path,
            code_path: raw.code_path,
            ipc_socket_path: raw.ipc_socket_path,
            local_max_tokens: raw.local_max_tokens,
            force_cloud_for_complex: raw.force_cloud_for_complex,
            execution_timeout_secs: raw.execution_timeout_secs,
            execution_memory_mb: raw.execution_memory_mb,
            blockchain_sync: raw.blockchain_sync,
            near_account: raw.near_account,
            router: raw.router,
            selfdev: raw.selfdev,
            mcp: raw.mcp,
            mesh: raw.mesh,
            sandbox: raw.sandbox,
            recovery: raw.recovery,
            collective: raw.collective,
            system: raw.system,
            ai: raw.ai,
            ui: raw.ui,
            logging: raw.logging,
            proxy: raw.proxy,
            dlp: raw.dlp,
            policy: raw.policy,
            otlp: raw.otlp,
            gateway: raw.gateway,
            pricing: raw.pricing,
        };
        cfg.sync_ai_section();
        cfg
    }
}

impl MycelConfig {
    /// Resolve the effective DLP configuration, preferring explicit `[dlp]` overrides
    /// over `[router.dlp]`.
    pub fn effective_dlp_config(&self) -> crate::policy::dlp::DlpConfig {
        let default_dlp = crate::policy::dlp::DlpConfig::default();
        if self.dlp != default_dlp {
            self.dlp.clone()
        } else {
            self.router.dlp.clone()
        }
    }

    /// Sync `[ai]` section values into top-level `MycelConfig` fields when set.
    fn sync_ai_section(&mut self) {
        if let Some(backend) = self.ai.local_backend {
            self.local_backend = backend;
        }
        if let Some(ref model) = self.ai.local_model {
            if !model.is_empty() {
                self.local_model = model.clone();
            }
        }
        if let Some(ref url) = self.ai.local_url {
            if !url.is_empty() {
                self.ollama_url = url.clone();
            }
        }
        if let Some(ref url) = self.ai.llama_cpp_url {
            if !url.is_empty() {
                self.llama_cpp_url = url.clone();
            }
        }
        if let Some(ref provider) = self.ai.cloud_provider {
            if !provider.is_empty() {
                self.cloud_provider = provider.clone();
            }
        }
        if let Some(ref model) = self.ai.cloud_model {
            if !model.is_empty() {
                self.cloud_model = model.clone();
            }
        }
        if let Some(ref key) = self.ai.cloud_api_key {
            if !key.is_empty() && self.openrouter_api_key.is_empty() {
                self.openrouter_api_key = key.clone();
            }
        }
        if let Some(prefer_local) = self.ai.prefer_local {
            if !prefer_local && !self.prefer_cloud {
                self.prefer_cloud = true;
            }
        }
    }
}

/// How AI-generated code is isolated from the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum SandboxMode {
    /// Run under bubblewrap: no network, read-only filesystem, secrets
    /// masked, empty environment. Refuse to run if bwrap is unavailable.
    #[default]
    Bwrap,
    /// Run directly on the host with the daemon's privileges. Resource
    /// limits still apply. Opt-in only.
    Host,
}

impl SandboxMode {
    /// Stable lowercase name used in events and diagnostics.
    pub fn as_str(&self) -> &'static str {
        match self {
            SandboxMode::Bwrap => "bwrap",
            SandboxMode::Host => "host",
        }
    }
}

/// Sandbox configuration for the code executor. Secure by default.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SandboxConfig {
    #[serde(default)]
    pub mode: SandboxMode,

    /// Sandboxing backend implementation (`auto`, `bwrap`, `seatbelt`, `podman`, `docker`).
    #[serde(default)]
    pub backend: crate::executor::SandboxBackendKind,

    /// Optional container image used when `backend` resolves to `podman` or `docker`.
    #[serde(default)]
    pub container_image: Option<String>,

    /// Path to the bubblewrap binary
    #[serde(default = "default_bwrap_path")]
    pub bwrap_path: String,

    /// Allow network access from sandboxed code (default: no network)
    #[serde(default)]
    pub allow_network: bool,

    /// Directories the sandboxed code may write to (bind-mounted read-write).
    /// Everything else is read-only.
    #[serde(default)]
    pub writable_paths: Vec<String>,

    /// Extra paths hidden from sandboxed code (in addition to the built-in
    /// list of credential locations). `~` expands to the user's home.
    #[serde(default)]
    pub hidden_paths: Vec<String>,

    /// Size of the private /tmp inside the sandbox, in MB
    #[serde(default = "default_sandbox_tmp_mb")]
    pub tmp_size_mb: u32,

    /// Maximum number of tasks the sandboxed code may have running
    /// (`RLIMIT_NPROC`), which stops fork bombs. The limit counts every task
    /// (thread) of the sandbox's real user across the host, so it must sit
    /// above the usual desktop task count; root bypasses it entirely.
    #[serde(default = "default_max_processes")]
    pub max_processes: u32,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            mode: SandboxMode::Bwrap,
            backend: crate::executor::SandboxBackendKind::Auto,
            container_image: None,
            bwrap_path: default_bwrap_path(),
            allow_network: false,
            writable_paths: Vec::new(),
            hidden_paths: Vec::new(),
            tmp_size_mb: default_sandbox_tmp_mb(),
            max_processes: default_max_processes(),
        }
    }
}

fn default_bwrap_path() -> String {
    "bwrap".to_string()
}

fn default_sandbox_tmp_mb() -> u32 {
    64
}

fn default_max_processes() -> u32 {
    4096
}

/// Transport mode for the personal device mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum MeshTransportMode {
    #[default]
    Auto,
    WireGuard,
    Direct,
}

/// Personal device mesh configuration.
///
/// Secure by default: the mesh is off, and when on, only explicitly trusted
/// device keys can exchange events with this node.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshConfig {
    /// Enable the mesh (UDP listener, discovery, event exchange)
    #[serde(default)]
    pub enabled: bool,

    /// UDP port for mesh traffic (0 = OS-assigned)
    #[serde(default = "default_mesh_port")]
    pub listen_port: u16,

    /// Advertise and discover devices via mDNS on the local network
    #[serde(default = "default_true")]
    pub mdns_enabled: bool,

    /// Mycel IDs (base64 x25519 public keys) of the user's own devices.
    /// Only these peers can send or receive mesh events.
    #[serde(default)]
    pub trusted_peers: Vec<String>,

    /// Replicate conversation history to trusted peers (opt-in)
    #[serde(default)]
    pub sync_ai_context: bool,

    /// Replicate user-defined commands to trusted peers
    #[serde(default = "default_true")]
    pub sync_commands: bool,

    /// Kernel WireGuard interface name
    #[serde(default = "default_mesh_interface")]
    pub interface: String,

    /// Mesh transport mode (auto, wireguard, direct)
    #[serde(default)]
    pub transport: MeshTransportMode,

    /// TCP/UDP port for sync protocol traffic inside the mesh
    #[serde(default = "default_sync_port")]
    pub sync_port: u16,

    /// Optional explicit WireGuard IPv4 address (derived from public key if None)
    #[serde(default)]
    pub wg_address: Option<String>,

    /// Static peer endpoints keyed by Mycel ID (base64 public key) -> "ip:port"
    #[serde(default)]
    pub peer_endpoints: HashMap<String, String>,

    /// STUN servers (host:port) for best-effort public endpoint discovery
    #[serde(default)]
    pub stun_servers: Vec<String>,

    /// WireGuard PersistentKeepalive interval in seconds (0 disables keepalive)
    #[serde(default = "default_persistent_keepalive_secs")]
    pub persistent_keepalive_secs: u16,

    /// Connect to a zero-knowledge relay server when direct peer connections fail
    #[serde(default)]
    pub relay_enabled: bool,

    /// Relay server address ("host:port") used when `relay_enabled = true`
    #[serde(default)]
    pub relay_addr: Option<String>,

    /// Run an embedded zero-knowledge relay server on this node
    #[serde(default)]
    pub relay_server_enabled: bool,

    /// Listen address ("ip:port") for the embedded relay server
    #[serde(default)]
    pub relay_listen_addr: Option<String>,

    /// Strictly opt-in Nostr identity and encrypted relay mailbox config
    #[serde(default)]
    pub nostr: crate::sync::nostr::NostrSyncConfig,

    /// Opt-in: advertise this host's local GPU inference server to trusted mesh peers via signed `InferenceLease` heartbeats
    #[serde(default)]
    pub share_local_inference: bool,

    /// Optional explicit port (>= 1024) advertised in `InferenceLease` heartbeats (defaults to local Ollama/llama.cpp port)
    #[serde(default)]
    pub inference_lease_port: Option<u16>,

    /// Optional explicit model IDs advertised in `InferenceLease` heartbeats (defaults to `[local_model]`)
    #[serde(default)]
    pub inference_lease_models: Vec<String>,

    /// Context window advertised in `InferenceLease` heartbeats
    #[serde(default = "default_inference_lease_ctx")]
    pub inference_lease_context_window: u32,
}

fn default_inference_lease_ctx() -> u32 {
    32768
}

impl Default for MeshConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            listen_port: default_mesh_port(),
            mdns_enabled: true,
            trusted_peers: Vec::new(),
            sync_ai_context: false,
            sync_commands: true,
            interface: default_mesh_interface(),
            transport: MeshTransportMode::Auto,
            sync_port: default_sync_port(),
            wg_address: None,
            peer_endpoints: HashMap::new(),
            stun_servers: Vec::new(),
            persistent_keepalive_secs: default_persistent_keepalive_secs(),
            relay_enabled: false,
            relay_addr: None,
            relay_server_enabled: false,
            relay_listen_addr: None,
            nostr: crate::sync::nostr::NostrSyncConfig::default(),
            share_local_inference: false,
            inference_lease_port: None,
            inference_lease_models: Vec::new(),
            inference_lease_context_window: default_inference_lease_ctx(),
        }
    }
}

fn default_mesh_port() -> u16 {
    51820
}

fn default_mesh_interface() -> String {
    "mycel0".to_string()
}

fn default_sync_port() -> u16 {
    51821
}

fn default_persistent_keepalive_secs() -> u16 {
    25
}

/// MCP (Model Context Protocol) configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpConfig {
    /// Enable MCP server integration
    #[serde(default = "default_true")]
    pub enabled: bool,

    /// Allow MCP self-evolution (dynamic server/tool registration). Off by default.
    #[serde(default)]
    pub allow_evolution: bool,

    /// List of MCP servers to connect to
    #[serde(default)]
    pub servers: Vec<McpServerConfig>,
}

impl Default for McpConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            allow_evolution: false,
            servers: Vec::new(),
        }
    }
}

/// Configuration for a single MCP server
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpServerConfig {
    /// Server name (used for identification)
    pub name: String,

    /// Command to run the server
    pub command: String,

    /// Arguments for the command
    #[serde(default)]
    pub args: Vec<String>,

    /// Environment variables
    #[serde(default)]
    pub env: HashMap<String, String>,

    /// Tools that require user confirmation before execution
    #[serde(default)]
    pub requires_confirmation: Vec<String>,
}

fn default_true() -> bool {
    true
}

fn default_ollama_url() -> String {
    "http://localhost:11434".to_string()
}

fn default_llama_cpp_url() -> String {
    "http://127.0.0.1:8080/v1".to_string()
}

fn default_local_model() -> String {
    // qwen3:8b - best balance for Mycel's core loop: native tool-calling
    // (required by MCP), strong code generation, 40K context, runs on CPU
    // in a pinch. Safety is enforced by the policy evaluator, not the model.
    "qwen3:8b".to_string()
}

fn default_cloud_model() -> String {
    "anthropic/claude-sonnet-4".to_string() // OpenRouter model format
}

fn has_legacy_runtime_state(dir: &std::path::Path) -> bool {
    const MARKERS: &[&str] = &[
        "cloud_spend.json",
        "audit.jsonl",
        "device_key",
        "trusted_peers.json",
        "sync_log.jsonl",
        "memory.jsonl",
    ];
    MARKERS.iter().any(|m| dir.join(m).exists())
}

fn default_context_path() -> String {
    if let Some(base) = dirs::data_dir() {
        let primary = base.join("fylgia");
        let legacy = base.join("mycel");
        // Canonicalize on `~/.local/share/fylgia` for fresh installs, while preserving
        // existing `~/.local/share/mycel` runtime state on upgrade when `fylgia/` has
        // no runtime ledger files yet.
        if !has_legacy_runtime_state(&primary) && has_legacy_runtime_state(&legacy) {
            return legacy.to_string_lossy().to_string();
        }
        return primary.to_string_lossy().to_string();
    }
    "/var/lib/fylgia".to_string()
}

fn default_code_path() -> String {
    if let Some(base) = dirs::cache_dir() {
        let primary = base.join("fylgia/code");
        let legacy = base.join("mycel/code");
        if !primary.exists() && legacy.exists() {
            return legacy.to_string_lossy().to_string();
        }
        return primary.to_string_lossy().to_string();
    }
    "/tmp/fylgia/code".to_string()
}

pub fn default_ipc_path() -> String {
    if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join("mycel")
                .join("runtime.sock")
                .to_string_lossy()
                .to_string();
        }
    }
    let uid = nix::unistd::getuid().as_raw();
    format!("/tmp/mycel-{}/runtime.sock", uid)
}

fn default_false() -> bool {
    false
}

fn default_max_tokens() -> u32 {
    2048
}

fn default_execution_timeout() -> u64 {
    30
}

fn default_execution_memory() -> u32 {
    512
}

impl Default for MycelConfig {
    fn default() -> Self {
        Self {
            local_backend: LocalBackend::default(),
            ollama_url: default_ollama_url(),
            llama_cpp_url: default_llama_cpp_url(),
            local_model: default_local_model(),
            cloud_provider: String::new(),
            cloud_model: default_cloud_model(),
            openrouter_api_key: String::new(),
            providers: HashMap::new(),
            prefer_cloud: false,
            context_path: default_context_path(),
            code_path: default_code_path(),
            ipc_socket_path: default_ipc_path(),
            local_max_tokens: 2048,
            force_cloud_for_complex: false, // Local LLM is the primary brain
            execution_timeout_secs: default_execution_timeout(),
            execution_memory_mb: default_execution_memory(),
            blockchain_sync: false,
            near_account: None,
            router: crate::ai::router::RouterConfig::default(),
            selfdev: crate::selfdev::SelfDevConfig::default(),
            mcp: McpConfig::default(),
            mesh: MeshConfig::default(),
            sandbox: SandboxConfig::default(),
            recovery: crate::recovery::RecoveryConfig::default(),
            #[cfg(feature = "collective")]
            collective: crate::collective::CollectiveConfig::default(),
            #[cfg(not(feature = "collective"))]
            collective: CollectiveConfig::default(),
            system: SystemConfig::default(),
            ai: AiConfig::default(),
            ui: UiConfig::default(),
            logging: LoggingConfig::default(),
            proxy: crate::proxy::ProxyConfig::default(),
            dlp: crate::policy::dlp::DlpConfig::default(),
            policy: OrgPolicyConfig::default(),
            otlp: crate::audit::OtlpConfig::default(),
            gateway: crate::proxy::gateway::UpstreamGatewayConfig::default(),
            pricing: crate::ai::spend::PricingConfig::default(),
        }
    }
}

impl MycelConfig {
    /// Load configuration from file, with environment variable overrides
    pub fn load(path: &str, dev_mode: bool) -> Result<Self> {
        let mut config = if std::path::Path::new(path).exists() {
            let content = std::fs::read_to_string(path)?;
            toml::from_str(&content)?
        } else {
            Self::default()
        };

        // Environment variable overrides
        if let Ok(key) = std::env::var("OPENROUTER_API_KEY") {
            config.openrouter_api_key = key;
        }
        if let Ok(url) = std::env::var("OLLAMA_URL") {
            config.ollama_url = url;
        }
        if let Ok(backend) =
            std::env::var("FYLGIA_LOCAL_BACKEND").or_else(|_| std::env::var("MYCEL_LOCAL_BACKEND"))
        {
            match LocalBackend::from_str_loose(&backend) {
                Some(parsed) => config.local_backend = parsed,
                None => tracing::warn!(
                    "Ignoring invalid FYLGIA_LOCAL_BACKEND/MYCEL_LOCAL_BACKEND value '{}'; expected auto, ollama, or llama-cpp",
                    backend
                ),
            }
        }
        if let Ok(url) =
            std::env::var("FYLGIA_LLAMA_CPP_URL").or_else(|_| std::env::var("MYCEL_LLAMA_CPP_URL"))
        {
            config.llama_cpp_url = url;
        }
        if let Ok(model) =
            std::env::var("FYLGIA_LOCAL_MODEL").or_else(|_| std::env::var("MYCEL_LOCAL_MODEL"))
        {
            config.local_model = model;
        }
        if let Ok(provider) = std::env::var("FYLGIA_CLOUD_PROVIDER")
            .or_else(|_| std::env::var("MYCEL_CLOUD_PROVIDER"))
        {
            config.cloud_provider = provider;
        }
        if let Ok(model) =
            std::env::var("FYLGIA_CLOUD_MODEL").or_else(|_| std::env::var("MYCEL_CLOUD_MODEL"))
        {
            config.cloud_model = model;
        }
        if let Ok(val) =
            std::env::var("FYLGIA_PREFER_CLOUD").or_else(|_| std::env::var("MYCEL_PREFER_CLOUD"))
        {
            let v = val.trim().to_ascii_lowercase();
            if matches!(v.as_str(), "1" | "true" | "yes") {
                config.prefer_cloud = true;
            } else if matches!(v.as_str(), "0" | "false" | "no") {
                config.prefer_cloud = false;
            }
        }
        if !dev_mode {
            if let Ok(sock) =
                std::env::var("FYLGIA_SOCKET").or_else(|_| std::env::var("MYCEL_SOCKET"))
            {
                let trimmed = sock.trim();
                if !trimmed.is_empty() {
                    config.ipc_socket_path = trimmed.to_string();
                }
            }
        }

        // Dev mode adjustments
        if dev_mode {
            config.context_path = "./mycel-data".to_string();
            config.code_path = "./mycel-code".to_string();
            config.ipc_socket_path = "/tmp/mycel-dev.sock".to_string();
            config.mesh.transport = MeshTransportMode::Direct;
        }

        // Enforce signed org policy bundle if configured
        if let Some(bundle_path) = config
            .policy
            .bundle_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
        {
            let key_arg = config
                .policy
                .key_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .ok_or_else(|| {
                    anyhow::anyhow!("policy.bundle_path is configured without policy.key_path")
                })?;
            let (_, report) = crate::policy::load_and_apply_org_policy(
                &mut config,
                std::path::Path::new(&bundle_path),
                &key_arg,
                chrono::Utc::now().timestamp(),
            )?;
            if report.has_clamps() {
                tracing::info!(
                    org_id = %report.org_id,
                    clamped = report.clamped_fields.len(),
                    "Applied org policy bundle floor clamps"
                );
            }
        }

        crate::ai::spend::set_pricing_overrides(&config.pricing);
        Ok(config)
    }

    /// Save configuration to file
    pub fn save(&self, path: &str) -> Result<()> {
        let content = toml::to_string_pretty(self)?;
        std::fs::write(path, content)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = MycelConfig::default();
        assert_eq!(config.local_model, "qwen3:8b");
        assert_eq!(config.ollama_url, "http://localhost:11434");
        assert!(!config.force_cloud_for_complex);
        assert!(!config.mesh.enabled);
        assert_eq!(config.mesh.interface, "mycel0");
        assert_eq!(config.mesh.transport, MeshTransportMode::Auto);
        assert_eq!(config.mesh.sync_port, 51821);
        assert_eq!(config.mesh.wg_address, None);
        assert!(config.mesh.peer_endpoints.is_empty());
        assert!(config.mesh.stun_servers.is_empty());
        assert_eq!(config.mesh.persistent_keepalive_secs, 25);
        assert!(!config.mesh.relay_enabled);
        assert_eq!(config.mesh.relay_addr, None);
        assert!(!config.mesh.relay_server_enabled);
        assert_eq!(config.mesh.relay_listen_addr, None);
    }

    #[test]
    fn test_dev_mode_adjustments() {
        // We can't easily test file loading without creating a file,
        // but we can test the load function with a non-existent file
        let config = MycelConfig::load("non_existent_config.toml", true).unwrap();
        assert_eq!(config.context_path, "./mycel-data");
        assert_eq!(config.ipc_socket_path, "/tmp/mycel-dev.sock");
        assert_eq!(config.mesh.transport, MeshTransportMode::Direct);
    }

    #[test]
    fn test_mesh_config_backward_compatible_toml() {
        let legacy_toml = r#"
[mesh]
enabled = true
listen_port = 55555
mdns_enabled = false
trusted_peers = ["peerA"]
sync_ai_context = true
"#;
        let parsed: MycelConfig = toml::from_str(legacy_toml).unwrap();
        assert!(parsed.mesh.enabled);
        assert_eq!(parsed.mesh.listen_port, 55555);
        assert!(!parsed.mesh.mdns_enabled);
        assert_eq!(parsed.mesh.trusted_peers, vec!["peerA"]);
        assert!(parsed.mesh.sync_ai_context);
        assert_eq!(parsed.mesh.interface, "mycel0");
        assert_eq!(parsed.mesh.transport, MeshTransportMode::Auto);
        assert_eq!(parsed.mesh.sync_port, 51821);
        assert_eq!(parsed.mesh.wg_address, None);
        assert!(parsed.mesh.peer_endpoints.is_empty());
        assert!(parsed.mesh.stun_servers.is_empty());
        assert_eq!(parsed.mesh.persistent_keepalive_secs, 25);
        assert!(!parsed.mesh.relay_enabled);
        assert_eq!(parsed.mesh.relay_addr, None);
        assert!(!parsed.mesh.relay_server_enabled);
        assert_eq!(parsed.mesh.relay_listen_addr, None);
    }

    #[test]
    fn test_mesh_config_nat_and_relay_toml() {
        let nat_relay_toml = r#"
[mesh]
enabled = true
stun_servers = ["stun.l.google.com:19302", "stun1.l.google.com:19302"]
persistent_keepalive_secs = 15
relay_enabled = true
relay_addr = "relay.example.com:51822"
relay_server_enabled = true
relay_listen_addr = "0.0.0.0:51822"
"#;
        let parsed: MycelConfig = toml::from_str(nat_relay_toml).unwrap();
        assert!(parsed.mesh.enabled);
        assert_eq!(
            parsed.mesh.stun_servers,
            vec![
                "stun.l.google.com:19302".to_string(),
                "stun1.l.google.com:19302".to_string()
            ]
        );
        assert_eq!(parsed.mesh.persistent_keepalive_secs, 15);
        assert!(parsed.mesh.relay_enabled);
        assert_eq!(
            parsed.mesh.relay_addr.as_deref(),
            Some("relay.example.com:51822")
        );
        assert!(parsed.mesh.relay_server_enabled);
        assert_eq!(
            parsed.mesh.relay_listen_addr.as_deref(),
            Some("0.0.0.0:51822")
        );
    }

    #[test]
    fn test_mesh_config_full_toml_and_dev_override() {
        let full_toml = r#"
[mesh]
enabled = true
interface = "wg-mycel"
transport = "wireguard"
sync_port = 52000
wg_address = "10.100.1.2"

[mesh.peer_endpoints]
"peerA" = "203.0.113.5:51820"
"#;
        let parsed: MycelConfig = toml::from_str(full_toml).unwrap();
        assert_eq!(parsed.mesh.interface, "wg-mycel");
        assert_eq!(parsed.mesh.transport, MeshTransportMode::WireGuard);
        assert_eq!(parsed.mesh.sync_port, 52000);
        assert_eq!(parsed.mesh.wg_address.as_deref(), Some("10.100.1.2"));
        assert_eq!(
            parsed.mesh.peer_endpoints.get("peerA").map(String::as_str),
            Some("203.0.113.5:51820")
        );
    }

    #[test]
    fn test_providers_config_backward_compatible_and_custom() {
        let legacy: MycelConfig = toml::from_str("").unwrap();
        assert_eq!(legacy.cloud_provider, "");
        assert!(legacy.providers.is_empty());

        let custom_toml = r#"
cloud_provider = "venice"
cloud_model = "llama-3.3-70b"

[providers.my-vllm]
api = "openai-completions"
base_url = "http://localhost:8000/v1"
default_model = "Qwen/Qwen2.5-72B-Instruct"
requires_auth = false

[providers.my-vllm.headers]
X-Custom = "val"
"#;
        let parsed: MycelConfig = toml::from_str(custom_toml).unwrap();
        assert_eq!(parsed.cloud_provider, "venice");
        assert_eq!(parsed.cloud_model, "llama-3.3-70b");
        let p = parsed.providers.get("my-vllm").unwrap();
        assert_eq!(p.api.as_deref(), Some("openai-completions"));
        assert_eq!(p.base_url.as_deref(), Some("http://localhost:8000/v1"));
        assert_eq!(
            p.default_model.as_deref(),
            Some("Qwen/Qwen2.5-72B-Instruct")
        );
        assert_eq!(p.requires_auth, Some(false));
        assert_eq!(p.headers.get("X-Custom").map(String::as_str), Some("val"));
    }

    #[test]
    fn test_local_backend_defaults_and_legacy_toml() {
        let config = MycelConfig::default();
        assert_eq!(config.local_backend, LocalBackend::Auto);
        assert_eq!(config.llama_cpp_url, "http://127.0.0.1:8080/v1");
        assert_eq!(LocalBackend::Auto.as_str(), "auto");
        assert_eq!(LocalBackend::Ollama.as_str(), "ollama");
        assert_eq!(LocalBackend::LlamaCpp.as_str(), "llama-cpp");

        // Existing configs without local_backend or llama_cpp_url must still parse.
        let legacy_toml = r#"
ollama_url = "http://127.0.0.1:11434"
local_model = "qwen3:8b"
"#;
        let parsed: MycelConfig = toml::from_str(legacy_toml).unwrap();
        assert_eq!(parsed.local_backend, LocalBackend::Auto);
        assert_eq!(parsed.ollama_url, "http://127.0.0.1:11434");
        assert_eq!(parsed.llama_cpp_url, "http://127.0.0.1:8080/v1");
    }

    #[test]
    fn test_local_backend_explicit_toml_and_from_str_loose() {
        for (raw, expected) in [
            ("llama-cpp", LocalBackend::LlamaCpp),
            ("llamacpp", LocalBackend::LlamaCpp),
            ("llama_cpp", LocalBackend::LlamaCpp),
            ("ollama", LocalBackend::Ollama),
            ("auto", LocalBackend::Auto),
        ] {
            let toml_str = format!(
                "local_backend = \"{}\"\nllama_cpp_url = \"http://127.0.0.1:9090/v1\"\n",
                raw
            );
            let parsed: MycelConfig = toml::from_str(&toml_str).unwrap();
            assert_eq!(parsed.local_backend, expected);
            assert_eq!(parsed.llama_cpp_url, "http://127.0.0.1:9090/v1");
        }

        assert_eq!(
            LocalBackend::from_str_loose("auto"),
            Some(LocalBackend::Auto)
        );
        assert_eq!(
            LocalBackend::from_str_loose(" OLLAMA "),
            Some(LocalBackend::Ollama)
        );
        assert_eq!(
            LocalBackend::from_str_loose("llama-cpp"),
            Some(LocalBackend::LlamaCpp)
        );
        assert_eq!(
            LocalBackend::from_str_loose("LlamaCpp"),
            Some(LocalBackend::LlamaCpp)
        );
        assert_eq!(
            LocalBackend::from_str_loose("LLAMA_CPP"),
            Some(LocalBackend::LlamaCpp)
        );
        assert_eq!(LocalBackend::from_str_loose("vllm"), None);
    }

    #[test]
    fn test_collective_and_wine_defaults() {
        let config = MycelConfig::default();
        assert!(!config.collective.enabled);
        assert!(!config.collective.share_patterns);
        assert!(!config.collective.ipfs_enabled);
        assert!(!config.collective.bittensor_enabled);
        assert_eq!(config.collective.ipfs_api, "http://127.0.0.1:5001");
    }

    #[test]
    fn test_collective_toml_parsing() {
        let empty: MycelConfig = toml::from_str("").unwrap();
        assert!(!empty.collective.enabled);

        let full_toml = r#"
[collective]
enabled = true
near_network = "mainnet"
near_rpc_url = "https://rpc.mainnet.near.org"
near_account = "alice.near"
near_contract = "patterns.mycel.near"
ipfs_enabled = true
ipfs_api = "http://127.0.0.1:5002"
bittensor_enabled = true
bittensor_api_url = "http://127.0.0.1:8090"
bittensor_network = "test"
bittensor_subnet = 42
share_patterns = true
differential_privacy_epsilon = 0.5
"#;
        let parsed: MycelConfig = toml::from_str(full_toml).unwrap();
        assert!(parsed.collective.enabled);
        assert_eq!(parsed.collective.near_network, "mainnet");
        assert_eq!(
            parsed.collective.near_rpc_url,
            "https://rpc.mainnet.near.org"
        );
        assert_eq!(parsed.collective.near_account, "alice.near");
        assert_eq!(parsed.collective.near_contract, "patterns.mycel.near");
        assert!(parsed.collective.ipfs_enabled);
        assert_eq!(parsed.collective.ipfs_api, "http://127.0.0.1:5002");
        assert!(parsed.collective.bittensor_enabled);
        assert_eq!(
            parsed.collective.bittensor_api_url.as_deref(),
            Some("http://127.0.0.1:8090")
        );
        assert_eq!(parsed.collective.bittensor_network, "test");
        assert_eq!(parsed.collective.bittensor_subnet, 42);
        assert!(parsed.collective.share_patterns);
        assert_eq!(parsed.collective.differential_privacy_epsilon, 0.5);
    }

    #[test]
    fn test_shipped_config_toml_parses_cleanly() {
        let shipped = include_str!("../../../config/config.toml");
        let parsed: MycelConfig = toml::from_str(shipped)
            .expect("shipped config/config.toml must parse cleanly with deny_unknown_fields");
        assert!(!parsed.ai.cloud_enabled);
        assert!(!parsed.mesh.enabled);
        assert!(parsed.mesh.sync_commands);
        assert!(!parsed.mcp.allow_evolution);
        assert!(!parsed.collective.enabled);
        assert_eq!(parsed.local_model, "qwen3:8b");
        assert_eq!(parsed.ollama_url, "http://localhost:11434");

        // [router] spend-governance defaults
        assert!((parsed.router.soft_target_daily_usd - 5.0).abs() < f64::EPSILON);
        assert_eq!(parsed.router.conserve_threshold_pct, 75);
        assert!((parsed.router.single_call_confirm_usd - 0.75).abs() < f64::EPSILON);
        assert!((parsed.router.runaway_velocity_usd_5m - 2.50).abs() < f64::EPSILON);
        assert_eq!(parsed.router.runaway_max_repeat_failures, 4);
        assert!(parsed.router.cheap_provider.is_empty());
        assert!(parsed.router.cheap_model.is_empty());
        assert!(parsed.router.frontier_provider.is_empty());
        assert!(parsed.router.frontier_model.is_empty());

        // [proxy] defaults
        assert!(!parsed.proxy.enabled);
        assert_eq!(parsed.proxy.listen_addr, "127.0.0.1:11435");
        assert!(!parsed.proxy.allow_non_loopback);
        assert_eq!(parsed.proxy.max_body_bytes, 16 * 1024 * 1024);
        assert!(parsed.proxy.clients.is_empty());

        // Custom [proxy] max_body_bytes parses cleanly
        let custom_proxy = r#"
[proxy]
enabled = true
max_body_bytes = 33554432
"#;
        let parsed_custom: MycelConfig = toml::from_str(custom_proxy).unwrap();
        assert!(parsed_custom.proxy.enabled);
        assert_eq!(parsed_custom.proxy.max_body_bytes, 32 * 1024 * 1024);

        // Unknown keys must be rejected rather than silently dropped.
        let bad = "unknown_top_level_key = true\n";
        assert!(toml::from_str::<MycelConfig>(bad).is_err());
    }

    #[test]
    fn test_dlp_config_defaults_and_toml_parsing() {
        let def = MycelConfig::default();
        assert!(def.dlp.enabled);
        assert_eq!(def.dlp.action, crate::policy::dlp::DlpAction::Redact);
        assert!(!def.dlp.redact_emails);
        assert!(!def.dlp.rehydrate_responses);
        assert!((def.dlp.min_entropy - 3.5).abs() < f64::EPSILON);

        let custom_toml = r#"
[dlp]
enabled = true
action = "local_only"
min_entropy = 3.8
redact_emails = true
rehydrate_responses = true
custom_patterns = ["CUSTOM_[A-Z0-9]{12}"]
"#;
        let parsed: MycelConfig = toml::from_str(custom_toml).unwrap();
        let eff = parsed.effective_dlp_config();
        assert!(eff.enabled);
        assert_eq!(eff.action, crate::policy::dlp::DlpAction::LocalOnly);
        assert!((eff.min_entropy - 3.8).abs() < f64::EPSILON);
        assert!(eff.redact_emails);
        assert!(eff.rehydrate_responses);
        assert_eq!(eff.custom_patterns, vec!["CUSTOM_[A-Z0-9]{12}".to_string()]);
    }

    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn test_openrouter_key_does_not_force_prefer_cloud_and_ipc_path_fallback() {
        let _guard = ENV_LOCK.lock().unwrap();

        let prev_or = std::env::var("OPENROUTER_API_KEY").ok();
        let prev_pc = std::env::var("MYCEL_PREFER_CLOUD").ok();
        let prev_xdg = std::env::var("XDG_RUNTIME_DIR").ok();

        std::env::set_var("OPENROUTER_API_KEY", "sk-or-test-key");
        std::env::remove_var("MYCEL_PREFER_CLOUD");
        let cfg = MycelConfig::load("non_existent_config.toml", false).unwrap();
        assert_eq!(cfg.openrouter_api_key, "sk-or-test-key");
        assert!(
            !cfg.prefer_cloud,
            "OPENROUTER_API_KEY must not silently set prefer_cloud = true"
        );

        std::env::set_var("MYCEL_PREFER_CLOUD", "true");
        let cfg_explicit = MycelConfig::load("non_existent_config.toml", false).unwrap();
        assert!(cfg_explicit.prefer_cloud);

        std::env::set_var("XDG_RUNTIME_DIR", "/run/user/1234");
        assert_eq!(default_ipc_path(), "/run/user/1234/mycel/runtime.sock");

        std::env::remove_var("XDG_RUNTIME_DIR");
        let uid = nix::unistd::getuid().as_raw();
        assert_eq!(
            default_ipc_path(),
            format!("/tmp/mycel-{}/runtime.sock", uid)
        );

        match prev_or {
            Some(v) => std::env::set_var("OPENROUTER_API_KEY", v),
            None => std::env::remove_var("OPENROUTER_API_KEY"),
        }
        match prev_pc {
            Some(v) => std::env::set_var("MYCEL_PREFER_CLOUD", v),
            None => std::env::remove_var("MYCEL_PREFER_CLOUD"),
        }
        match prev_xdg {
            Some(v) => std::env::set_var("XDG_RUNTIME_DIR", v),
            None => std::env::remove_var("XDG_RUNTIME_DIR"),
        }
    }

    #[test]
    fn test_sandbox_backend_toml_parsing_and_backwards_compat() {
        use crate::executor::SandboxBackendKind;

        let def = SandboxConfig::default();
        assert_eq!(def.backend, SandboxBackendKind::Auto);
        assert_eq!(def.container_image, None);

        // Legacy [sandbox] without `backend` or `container_image` must still parse cleanly.
        let legacy = r#"
[sandbox]
mode = "bwrap"
bwrap_path = "/usr/bin/bwrap"
allow_network = false
"#;
        let parsed_legacy: MycelConfig = toml::from_str(legacy).unwrap();
        assert_eq!(parsed_legacy.sandbox.backend, SandboxBackendKind::Auto);
        assert_eq!(parsed_legacy.sandbox.container_image, None);

        for (raw, expected) in [
            ("auto", SandboxBackendKind::Auto),
            ("bwrap", SandboxBackendKind::Bwrap),
            ("seatbelt", SandboxBackendKind::Seatbelt),
            ("podman", SandboxBackendKind::Podman),
            ("docker", SandboxBackendKind::Docker),
        ] {
            let toml_str =
                format!("[sandbox]\nbackend = \"{raw}\"\ncontainer_image = \"python:3.12-slim\"\n");
            let parsed: MycelConfig = toml::from_str(&toml_str).unwrap();
            assert_eq!(parsed.sandbox.backend, expected);
            assert_eq!(
                parsed.sandbox.container_image.as_deref(),
                Some("python:3.12-slim")
            );
        }

        // Invalid backend value is rejected.
        let bad = "[sandbox]\nbackend = \"firecracker\"\n";
        assert!(toml::from_str::<MycelConfig>(bad).is_err());
    }

    #[test]
    fn test_org_policy_section_and_load_enforces_floor() {
        let dir = std::env::temp_dir().join(format!("mycel-cfg-pol-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let bundle_path = dir.join("org-policy.json");
        let key_path = dir.join("org.key");
        let cfg_path = dir.join("config.toml");

        let hex_key = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
        std::fs::write(&key_path, hex_key).unwrap();
        let key_bytes = crate::policy::resolve_key_bytes(hex_key).unwrap();

        let now = chrono::Utc::now().timestamp();
        let bundle = crate::policy::OrgPolicyBundle {
            version: 1,
            org_id: "acme-corp".to_string(),
            issued_at_unix: now - 60,
            expires_at_unix: Some(now + 3600),
            max_daily_budget_usd: Some(15.0),
            max_monthly_budget_usd: Some(120.0),
            max_single_call_usd: Some(0.50),
            min_dlp_action: Some(crate::policy::DlpAction::Block),
            allowed_providers: Some(vec!["anthropic".to_string()]),
            denied_models: vec!["gpt-3.5-turbo".to_string()],
            denied_commands: vec!["rm -rf /".to_string()],
            forbid_non_loopback: false,
            forbid_dlp_rehydrate: false,
            min_tool_firewall_action: None,
        };
        let signed = crate::policy::sign_bundle(&bundle, &key_bytes, "org-k1").unwrap();
        std::fs::write(&bundle_path, serde_json::to_string(&signed).unwrap()).unwrap();

        let toml_cfg = format!(
            r#"
[router]
cloud_budget_daily_usd = 100.0
single_call_confirm_usd = 5.0

[dlp]
enabled = false
action = "redact"

[policy]
bundle_path = "{}"
key_path = "{}"
monthly_budget_usd = 500.0
"#,
            bundle_path.to_string_lossy().replace('\\', "\\\\"),
            key_path.to_string_lossy().replace('\\', "\\\\")
        );
        std::fs::write(&cfg_path, toml_cfg).unwrap();

        let loaded = MycelConfig::load(&cfg_path.to_string_lossy(), false).unwrap();
        assert_eq!(loaded.router.cloud_budget_daily_usd, 15.0);
        assert_eq!(loaded.router.single_call_confirm_usd, 0.50);
        assert_eq!(loaded.policy.monthly_budget_usd, 120.0);
        assert!(loaded.dlp.enabled);
        assert_eq!(loaded.dlp.action, crate::policy::DlpAction::Block);
        assert_eq!(loaded.policy.active_org_id.as_deref(), Some("acme-corp"));

        // Tampered bundle causes MycelConfig::load to fail closed
        let mut tampered = signed;
        tampered.payload_json = tampered.payload_json.replace("15.0", "9999.0");
        std::fs::write(&bundle_path, serde_json::to_string(&tampered).unwrap()).unwrap();
        assert!(MycelConfig::load(&cfg_path.to_string_lossy(), false).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
