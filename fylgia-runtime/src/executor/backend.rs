//! Pluggable sandbox backends for executing untrusted AI-generated code.
//!
//! Supported backends:
//! - [`SandboxBackendKind::Auto`]: resolves to `Bwrap` on Linux, `Seatbelt` on
//!   macOS, and `Podman` on other platforms.
//! - [`SandboxBackendKind::Bwrap`]: Linux bubblewrap (fail-closed, read-only
//!   host, no network, credential masks, empty environment).
//! - [`SandboxBackendKind::Seatbelt`]: macOS `sandbox-exec -p <profile>`
//!   (deny network by default, read-only root, writable tmp/workspace, hide
//!   `~/.ssh`, `~/.aws`, `~/.gnupg` and runtime secrets).
//! - [`SandboxBackendKind::Podman`] / [`SandboxBackendKind::Docker`]: thin
//!   opt-in rootless container exec-driver (`--rm --network=none --read-only
//!   --cap-drop=ALL --security-opt=no-new-privileges --pids-limit=64
//!   --memory=...`, never mounting `/var/run/docker.sock`).

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Stdio;

use crate::config::SandboxConfig;

/// Default container image used when `SandboxConfig::container_image` is unset.
pub const DEFAULT_CONTAINER_IMAGE: &str = "debian:bookworm-slim";

/// Where the program file is mounted inside container/bwrap sandboxes.
pub(crate) const SANDBOX_CODE_DIR: &str = "/run/mycel-exec";

/// Credential and session locations hidden from sandboxed code. Directories
/// are replaced by an empty tmpfs (bwrap) or denied (seatbelt). Relative to `$HOME`.
pub(crate) const HIDDEN_HOME_PATHS: &[&str] = &[
    ".ssh",
    ".gnupg",
    ".aws",
    ".azure",
    ".kube",
    ".docker",
    ".password-store",
    ".config/gh",
    ".config/gcloud",
    ".config/mycel",
    ".config/fylgia",
    ".local/share/keyrings",
    ".local/share/mycel",
    ".local/share/fylgia",
    ".mozilla",
    ".config/google-chrome",
    ".config/chromium",
    ".netrc",
    ".git-credentials",
    ".pgpass",
    ".npmrc",
    ".pypirc",
    ".bash_history",
    ".zsh_history",
    ".python_history",
];

/// Absolute system paths hidden from sandboxed code. `/sys/class/net` is the
/// host's sysfs view (not namespaced) and would list host interface names.
pub(crate) const HIDDEN_SYSTEM_PATHS: &[&str] = &[
    "/etc/mycel",
    "/etc/fylgia",
    "/var/lib/mycel",
    "/var/lib/fylgia",
    "/root",
    "/sys/class/net",
];

/// Selectable isolation backend for [`crate::executor::CodeExecutor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum SandboxBackendKind {
    /// Resolve automatically for the current OS (`bwrap` on Linux,
    /// `seatbelt` on macOS, `podman` fallback elsewhere).
    #[default]
    Auto,
    /// Linux bubblewrap (`bwrap`).
    Bwrap,
    /// macOS Seatbelt (`sandbox-exec`).
    Seatbelt,
    /// Rootless Podman container exec-driver.
    Podman,
    /// Rootless Docker container exec-driver.
    Docker,
}

impl SandboxBackendKind {
    /// Stable kebab-case name used in logs and diagnostics.
    pub fn as_str(&self) -> &'static str {
        match self {
            SandboxBackendKind::Auto => "auto",
            SandboxBackendKind::Bwrap => "bwrap",
            SandboxBackendKind::Seatbelt => "seatbelt",
            SandboxBackendKind::Podman => "podman",
            SandboxBackendKind::Docker => "docker",
        }
    }
}

/// Resolve `kind` for the current host OS.
pub fn resolve_backend(kind: SandboxBackendKind) -> SandboxBackendKind {
    resolve_backend_for_os(kind, std::env::consts::OS)
}

/// Resolve `kind` for an explicit `os` name (`std::env::consts::OS` format).
pub fn resolve_backend_for_os(kind: SandboxBackendKind, os: &str) -> SandboxBackendKind {
    match kind {
        SandboxBackendKind::Auto => match os {
            "linux" => SandboxBackendKind::Bwrap,
            "macos" => SandboxBackendKind::Seatbelt,
            _ => SandboxBackendKind::Podman,
        },
        explicit => explicit,
    }
}

/// A ready-to-spawn sandboxed command specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxCommand {
    pub program: String,
    pub args: Vec<String>,
}

/// Inputs passed to a [`SandboxBackend`] command builder.
#[derive(Debug, Clone)]
pub struct SandboxContext<'a> {
    pub config: &'a SandboxConfig,
    pub inner_argv: &'a [String],
    pub script_path: &'a Path,
    pub home_dir: &'a Option<PathBuf>,
    pub extra_hidden: &'a [PathBuf],
    pub memory_mb: u32,
}

/// Pluggable isolation backend for executing untrusted generated code.
pub trait SandboxBackend: Send + Sync {
    fn kind(&self) -> SandboxBackendKind;
    fn is_available(&self, cfg: &SandboxConfig) -> bool;
    fn build_command(&self, ctx: &SandboxContext<'_>) -> SandboxCommand;
}

/// Return the [`SandboxBackend`] implementation for `kind` (resolving `Auto`).
pub fn backend_for(kind: SandboxBackendKind) -> Box<dyn SandboxBackend> {
    match resolve_backend(kind) {
        SandboxBackendKind::Auto => unreachable!("resolve_backend never returns Auto"),
        SandboxBackendKind::Bwrap => Box::new(BwrapBackend),
        SandboxBackendKind::Seatbelt => Box::new(SeatbeltBackend),
        SandboxBackendKind::Podman => Box::new(ContainerBackend::podman()),
        SandboxBackendKind::Docker => Box::new(ContainerBackend::docker()),
    }
}

/// Bubblewrap sandbox backend (Linux default).
#[derive(Debug, Clone, Copy, Default)]
pub struct BwrapBackend;

impl SandboxBackend for BwrapBackend {
    fn kind(&self) -> SandboxBackendKind {
        SandboxBackendKind::Bwrap
    }

    fn is_available(&self, cfg: &SandboxConfig) -> bool {
        bwrap_available(&cfg.bwrap_path)
    }

    fn build_command(&self, ctx: &SandboxContext<'_>) -> SandboxCommand {
        SandboxCommand {
            program: ctx.config.bwrap_path.clone(),
            args: bwrap_args(
                ctx.config,
                ctx.inner_argv,
                ctx.script_path,
                ctx.home_dir,
                ctx.extra_hidden,
            ),
        }
    }
}

/// macOS Seatbelt (`sandbox-exec -p <profile>`) sandbox backend.
#[derive(Debug, Clone, Copy, Default)]
pub struct SeatbeltBackend;

impl SandboxBackend for SeatbeltBackend {
    fn kind(&self) -> SandboxBackendKind {
        SandboxBackendKind::Seatbelt
    }

    fn is_available(&self, _cfg: &SandboxConfig) -> bool {
        seatbelt_available()
    }

    fn build_command(&self, ctx: &SandboxContext<'_>) -> SandboxCommand {
        SandboxCommand {
            program: "sandbox-exec".to_string(),
            args: seatbelt_args(
                ctx.config,
                ctx.inner_argv,
                ctx.script_path,
                ctx.home_dir,
                ctx.extra_hidden,
            ),
        }
    }
}

/// Hardened rootless container exec-driver (`podman` or `docker`).
#[derive(Debug, Clone, Copy)]
pub struct ContainerBackend {
    kind: SandboxBackendKind,
}

impl ContainerBackend {
    pub const fn podman() -> Self {
        Self {
            kind: SandboxBackendKind::Podman,
        }
    }

    pub const fn docker() -> Self {
        Self {
            kind: SandboxBackendKind::Docker,
        }
    }

    fn binary_name(&self) -> &'static str {
        match self.kind {
            SandboxBackendKind::Docker => "docker",
            _ => "podman",
        }
    }
}

impl SandboxBackend for ContainerBackend {
    fn kind(&self) -> SandboxBackendKind {
        self.kind
    }

    fn is_available(&self, _cfg: &SandboxConfig) -> bool {
        container_runtime_available(self.binary_name())
    }

    fn build_command(&self, ctx: &SandboxContext<'_>) -> SandboxCommand {
        SandboxCommand {
            program: self.binary_name().to_string(),
            args: container_args(
                self.kind,
                ctx.config,
                ctx.inner_argv,
                ctx.script_path,
                ctx.memory_mb,
                ctx.home_dir,
                ctx.extra_hidden,
            ),
        }
    }
}

/// Whether `bwrap` can be executed.
pub fn bwrap_available(path: &str) -> bool {
    std::process::Command::new(path)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Whether macOS `sandbox-exec` can be executed.
pub fn seatbelt_available() -> bool {
    if cfg!(not(target_os = "macos")) {
        return false;
    }
    std::process::Command::new("sandbox-exec")
        .args(["-p", "(version 1)(allow default)", "/usr/bin/true"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Whether a container runtime binary (`podman` or `docker`) is available.
pub fn container_runtime_available(binary: &str) -> bool {
    std::process::Command::new(binary)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Expand a leading `~` against `home`.
pub(crate) fn expand_home(p: &str, home: &Option<PathBuf>) -> Option<PathBuf> {
    if let Some(rest) = p.strip_prefix("~/") {
        home.as_ref().map(|h| h.join(rest))
    } else if p == "~" {
        home.clone()
    } else {
        Some(PathBuf::from(p))
    }
}

/// Build the bwrap argument list. `inner` is the command run inside the
/// sandbox; the script path inside the sandbox is appended to it. Hidden
/// paths are resolved through symlinks and skipped if they don't exist.
pub fn bwrap_args(
    cfg: &SandboxConfig,
    inner: &[String],
    script: &Path,
    home: &Option<PathBuf>,
    extra_hidden: &[PathBuf],
) -> Vec<String> {
    let mut a: Vec<String> = Vec::new();
    fn push(a: &mut Vec<String>, items: &[&str]) {
        a.extend(items.iter().map(|s| s.to_string()));
    }

    // Read-only view of the host, fresh /dev and /proc, private /run and /tmp.
    push(
        &mut a,
        &["--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"],
    );
    push(&mut a, &["--tmpfs", "/run"]);
    let tmp_bytes = u64::from(cfg.tmp_size_mb) * 1024 * 1024;
    a.extend([
        "--size".to_string(),
        tmp_bytes.to_string(),
        "--tmpfs".to_string(),
        "/tmp".to_string(),
    ]);

    // Explicitly writable directories (applied before hidden-path masks so
    // masks like ~/.ssh and runtime state always win even if ~ is writable).
    for w in cfg
        .writable_paths
        .iter()
        .filter_map(|p| expand_home(p, home))
    {
        if let Ok(real) = std::fs::canonicalize(&w) {
            if real.is_dir() {
                let s = real.to_string_lossy().to_string();
                a.extend(["--bind".to_string(), s.clone(), s]);
            }
        }
    }

    // Hide credential and runtime-state locations.
    let mut hidden: Vec<PathBuf> = HIDDEN_SYSTEM_PATHS.iter().map(PathBuf::from).collect();
    if let Some(h) = home {
        hidden.extend(HIDDEN_HOME_PATHS.iter().map(|p| h.join(p)));
    }
    hidden.extend(cfg.hidden_paths.iter().filter_map(|p| expand_home(p, home)));
    hidden.extend(extra_hidden.iter().cloned());
    let mut seen = HashSet::new();
    for p in hidden {
        // Resolve symlinks so the mount lands on the real location.
        let Ok(real) = std::fs::canonicalize(&p) else {
            continue; // doesn't exist: nothing to hide
        };
        if real == Path::new("/") || !seen.insert(real.clone()) {
            continue;
        }
        let s = real.to_string_lossy().to_string();
        if real.is_dir() {
            a.extend(["--tmpfs".to_string(), s]);
        } else {
            a.extend(["--ro-bind".to_string(), "/dev/null".to_string(), s]);
        }
    }

    // The program, read-only, under the private /run.
    let inside = format!(
        "{}/{}",
        SANDBOX_CODE_DIR,
        script
            .file_name()
            .map(|f| f.to_string_lossy().to_string())
            .unwrap_or_else(|| "program".to_string())
    );
    a.extend([
        "--ro-bind".to_string(),
        script.to_string_lossy().to_string(),
        inside.clone(),
    ]);

    // Namespaces: everything (network only if explicitly allowed). No
    // capabilities, no nested user namespaces, no controlling terminal.
    push(
        &mut a,
        &["--unshare-all", "--unshare-user", "--disable-userns"],
    );
    if cfg.allow_network {
        push(&mut a, &["--share-net"]);
    }
    push(
        &mut a,
        &["--cap-drop", "ALL", "--die-with-parent", "--new-session"],
    );

    // Minimal environment.
    push(
        &mut a,
        &[
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/local/bin:/usr/bin:/bin",
        ],
    );
    push(
        &mut a,
        &["--setenv", "LANG", "C.UTF-8", "--setenv", "TMPDIR", "/tmp"],
    );
    let home_s = home
        .as_ref()
        .map(|h| h.to_string_lossy().to_string())
        .unwrap_or_else(|| "/tmp".to_string());
    a.extend(["--setenv".to_string(), "HOME".to_string(), home_s]);
    push(&mut a, &["--chdir", "/tmp"]);

    a.push("--".to_string());
    a.extend(inner.iter().cloned());
    a.push(inside);
    a
}

fn escape_sbpl_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            c => out.push(c),
        }
    }
    out
}

/// Generate a strict macOS Seatbelt SBPL profile string.
///
/// Security properties:
/// - `(deny default)` baseline
/// - Network denied by default (`(deny network*)` unless `cfg.allow_network`)
/// - Read-only root filesystem (`(allow file-read*)`, writes restricted to
///   `/tmp`, `/private/tmp`, `/var/tmp`, `/private/var/folders`, `/dev/null`,
///   and configured `writable_paths`)
/// - Hides `~/.ssh`, `~/.aws`, `~/.gnupg` and all built-in + configured secret
///   paths via explicit `(deny file-read* file-write* ...)` rules placed after
///   allow rules so masks always win even if `~` is writable.
pub fn seatbelt_profile(
    cfg: &SandboxConfig,
    script: &Path,
    home: &Option<PathBuf>,
    extra_hidden: &[PathBuf],
) -> String {
    let mut lines = vec![
        "(version 1)".to_string(),
        "(deny default)".to_string(),
        "(allow process-exec process-fork)".to_string(),
        "(allow signal (target self))".to_string(),
        "(allow sysctl-read)".to_string(),
        "(allow mach-lookup)".to_string(),
        // Read-only view of root filesystem; writes are denied except explicit tmp/workspaces.
        "(allow file-read*)".to_string(),
    ];

    if cfg.allow_network {
        lines.push("(allow network*)".to_string());
    } else {
        lines.push("(deny network*)".to_string());
    }

    // Writable scratch & device nodes.
    lines.push(
        "(allow file-write* \
         (subpath \"/tmp\") \
         (subpath \"/private/tmp\") \
         (subpath \"/var/tmp\") \
         (subpath \"/private/var/folders\") \
         (literal \"/dev/null\") \
         (literal \"/dev/zero\") \
         (literal \"/dev/dtracehelper\"))"
            .to_string(),
    );

    // Configured writable workspace paths.
    for w in cfg
        .writable_paths
        .iter()
        .filter_map(|p| expand_home(p, home))
    {
        let resolved = std::fs::canonicalize(&w).unwrap_or(w);
        if resolved != Path::new("/") {
            let s = escape_sbpl_string(&resolved.to_string_lossy());
            lines.push(format!("(allow file-write* (subpath \"{s}\"))"));
        }
    }

    // Explicitly permit reading the generated script.
    let script_resolved = std::fs::canonicalize(script).unwrap_or_else(|_| script.to_path_buf());
    lines.push(format!(
        "(allow file-read* (literal \"{}\"))",
        escape_sbpl_string(&script_resolved.to_string_lossy())
    ));

    // Hide credential and runtime-state paths (never conditioned on host existence
    // so the generated profile always denies ~/.ssh, ~/.aws, ~/.gnupg, etc.).
    let mut hidden: Vec<PathBuf> = HIDDEN_SYSTEM_PATHS.iter().map(PathBuf::from).collect();
    if let Some(h) = home {
        hidden.extend(HIDDEN_HOME_PATHS.iter().map(|p| h.join(p)));
    }
    hidden.extend(cfg.hidden_paths.iter().filter_map(|p| expand_home(p, home)));
    hidden.extend(extra_hidden.iter().cloned());

    let mut seen = HashSet::new();
    for p in hidden {
        if p == Path::new("/") {
            continue;
        }
        // Include both the logical path and canonicalized target (if resolvable)
        // so symlinked home directories cannot bypass the deny rule.
        if seen.insert(p.clone()) {
            let s = escape_sbpl_string(&p.to_string_lossy());
            lines.push(format!("(deny file-read* file-write* (subpath \"{s}\"))"));
        }
        if let Ok(real) = std::fs::canonicalize(&p) {
            if real != Path::new("/") && seen.insert(real.clone()) {
                let s = escape_sbpl_string(&real.to_string_lossy());
                lines.push(format!("(deny file-read* file-write* (subpath \"{s}\"))"));
            }
        }
    }

    if home.is_none() {
        // Fallback regex protection for core credential dirs when $HOME is unknown.
        lines.push("(deny file-read* file-write* (regex #\"/\\.ssh(/|$)\"))".to_string());
        lines.push("(deny file-read* file-write* (regex #\"/\\.aws(/|$)\"))".to_string());
        lines.push("(deny file-read* file-write* (regex #\"/\\.gnupg(/|$)\"))".to_string());
    }

    lines.join("\n")
}

/// Build arguments for `sandbox-exec -p <profile> ...`.
pub fn seatbelt_args(
    cfg: &SandboxConfig,
    inner: &[String],
    script: &Path,
    home: &Option<PathBuf>,
    extra_hidden: &[PathBuf],
) -> Vec<String> {
    let profile = seatbelt_profile(cfg, script, home, extra_hidden);
    let mut args = vec!["-p".to_string(), profile];
    args.extend(inner.iter().cloned());
    args.push(script.to_string_lossy().to_string());
    args
}

/// Returns true if a path must never be bind-mounted into a container sandbox
/// (e.g. Docker/Podman sockets, root `/`, or credential/runtime-state paths).
fn is_forbidden_container_mount(
    path: &Path,
    cfg: &SandboxConfig,
    home: &Option<PathBuf>,
    extra_hidden: &[PathBuf],
) -> bool {
    if path == Path::new("/") {
        return true;
    }

    let s = path.to_string_lossy();
    if s.contains("docker.sock") || s.contains("podman.sock") {
        return true;
    }
    if matches!(
        s.as_ref(),
        "/var/run" | "/run" | "/var/run/docker.sock" | "/run/docker.sock" | "/etc"
    ) {
        return true;
    }

    for sys in HIDDEN_SYSTEM_PATHS {
        let sys_p = Path::new(sys);
        if path == sys_p || path.starts_with(sys_p) {
            return true;
        }
    }
    if let Some(h) = home {
        for rel in HIDDEN_HOME_PATHS {
            let hp = h.join(rel);
            if path == hp || path.starts_with(&hp) {
                return true;
            }
        }
    }
    for extra in cfg
        .hidden_paths
        .iter()
        .filter_map(|p| expand_home(p, home))
        .chain(extra_hidden.iter().cloned())
    {
        if path == extra || path.starts_with(&extra) {
            return true;
        }
    }
    false
}

/// Build hardened `podman run` / `docker run` arguments.
///
/// Security invariants:
/// - Always passes `--rm`, `--read-only`, `--cap-drop=ALL`,
///   `--security-opt=no-new-privileges`, `--pids-limit=64`, `--memory=<N>m`.
/// - Passes `--network=none` unless `cfg.allow_network` is explicitly true.
/// - Never mounts `/var/run/docker.sock` or any credential/socket path.
pub fn container_args(
    _runtime: SandboxBackendKind,
    cfg: &SandboxConfig,
    inner: &[String],
    script: &Path,
    memory_mb: u32,
    home: &Option<PathBuf>,
    extra_hidden: &[PathBuf],
) -> Vec<String> {
    let mut a = vec!["run".to_string(), "--rm".to_string()];

    if !cfg.allow_network {
        a.push("--network=none".to_string());
    }

    a.push("--read-only".to_string());
    a.push("--cap-drop=ALL".to_string());
    a.push("--security-opt=no-new-privileges".to_string());
    a.push("--pids-limit=64".to_string());
    a.push(format!("--memory={}m", memory_mb.max(16)));

    let tmp_mb = cfg.tmp_size_mb.max(1);
    a.push(format!("--tmpfs=/tmp:rw,noexec,nosuid,size={tmp_mb}m"));
    a.push("--tmpfs=/run:rw,noexec,nosuid,size=16m".to_string());

    for w in cfg
        .writable_paths
        .iter()
        .filter_map(|p| expand_home(p, home))
    {
        if is_forbidden_container_mount(&w, cfg, home, extra_hidden) {
            continue;
        }
        if let Ok(real) = std::fs::canonicalize(&w) {
            if real.is_dir() && !is_forbidden_container_mount(&real, cfg, home, extra_hidden) {
                let s = real.to_string_lossy();
                a.push("-v".to_string());
                a.push(format!("{s}:{s}:rw"));
            }
        }
    }

    let inside = format!(
        "{}/{}",
        SANDBOX_CODE_DIR,
        script
            .file_name()
            .map(|f| f.to_string_lossy().to_string())
            .unwrap_or_else(|| "program".to_string())
    );
    a.push("-v".to_string());
    a.push(format!("{}:{}:ro", script.to_string_lossy(), inside));

    a.extend([
        "-e".to_string(),
        "PATH=/usr/local/bin:/usr/bin:/bin".to_string(),
        "-e".to_string(),
        "LANG=C.UTF-8".to_string(),
        "-e".to_string(),
        "TMPDIR=/tmp".to_string(),
        "-e".to_string(),
        "HOME=/tmp".to_string(),
        "-w".to_string(),
        "/tmp".to_string(),
    ]);

    let image = cfg
        .container_image
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_CONTAINER_IMAGE);
    a.push(image.to_string());

    a.extend(inner.iter().cloned());
    a.push(inside);
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sandbox_backend_kind_serde_and_default() {
        assert_eq!(SandboxBackendKind::default(), SandboxBackendKind::Auto);
        assert_eq!(SandboxBackendKind::Auto.as_str(), "auto");
        assert_eq!(SandboxBackendKind::Bwrap.as_str(), "bwrap");
        assert_eq!(SandboxBackendKind::Seatbelt.as_str(), "seatbelt");
        assert_eq!(SandboxBackendKind::Podman.as_str(), "podman");
        assert_eq!(SandboxBackendKind::Docker.as_str(), "docker");

        for (raw, expected) in [
            ("auto", SandboxBackendKind::Auto),
            ("bwrap", SandboxBackendKind::Bwrap),
            ("seatbelt", SandboxBackendKind::Seatbelt),
            ("podman", SandboxBackendKind::Podman),
            ("docker", SandboxBackendKind::Docker),
        ] {
            let quoted = format!("\"{raw}\"");
            let parsed: SandboxBackendKind = serde_json::from_str(&quoted).unwrap();
            assert_eq!(parsed, expected);
            assert_eq!(serde_json::to_string(&expected).unwrap(), quoted);
        }
    }

    #[test]
    fn test_resolve_backend_for_os() {
        assert_eq!(
            resolve_backend_for_os(SandboxBackendKind::Auto, "linux"),
            SandboxBackendKind::Bwrap
        );
        assert_eq!(
            resolve_backend_for_os(SandboxBackendKind::Auto, "macos"),
            SandboxBackendKind::Seatbelt
        );
        assert_eq!(
            resolve_backend_for_os(SandboxBackendKind::Auto, "windows"),
            SandboxBackendKind::Podman
        );
        assert_eq!(
            resolve_backend_for_os(SandboxBackendKind::Auto, "freebsd"),
            SandboxBackendKind::Podman
        );

        // Explicit selections are preserved across OSes.
        assert_eq!(
            resolve_backend_for_os(SandboxBackendKind::Docker, "linux"),
            SandboxBackendKind::Docker
        );
        assert_eq!(
            resolve_backend_for_os(SandboxBackendKind::Podman, "macos"),
            SandboxBackendKind::Podman
        );
        assert_eq!(
            resolve_backend_for_os(SandboxBackendKind::Seatbelt, "linux"),
            SandboxBackendKind::Seatbelt
        );
        assert_eq!(
            resolve_backend_for_os(SandboxBackendKind::Bwrap, "macos"),
            SandboxBackendKind::Bwrap
        );
    }

    #[test]
    fn test_seatbelt_profile_default_security_and_hides_credentials() {
        let cfg = SandboxConfig::default();
        let home = Some(PathBuf::from("/Users/tester"));
        let script = Path::new("/tmp/mycel-code/test.py");

        let profile = seatbelt_profile(&cfg, script, &home, &[]);
        assert!(profile.contains("(version 1)"));
        assert!(profile.contains("(deny default)"));
        assert!(profile.contains("(deny network*)"));
        assert!(!profile.contains("(allow network*)"));
        assert!(profile.contains("(allow file-read*)"));
        assert!(profile.contains("(subpath \"/tmp\")"));
        assert!(profile.contains("(subpath \"/private/tmp\")"));
        assert!(profile.contains("(deny file-read* file-write* (subpath \"/Users/tester/.ssh\"))"));
        assert!(profile.contains("(deny file-read* file-write* (subpath \"/Users/tester/.aws\"))"));
        assert!(
            profile.contains("(deny file-read* file-write* (subpath \"/Users/tester/.gnupg\"))")
        );

        let args = seatbelt_args(&cfg, &["python3".to_string()], script, &home, &[]);
        assert_eq!(args[0], "-p");
        assert_eq!(args[1], profile);
        assert_eq!(args[2], "python3");
        assert_eq!(args[3], "/tmp/mycel-code/test.py");
    }

    #[test]
    fn test_seatbelt_profile_network_opt_in_and_writable_workspace() {
        let cfg = SandboxConfig {
            allow_network: true,
            writable_paths: vec!["~/workspace".to_string()],
            ..Default::default()
        };
        let home = Some(PathBuf::from("/Users/tester"));
        let profile = seatbelt_profile(&cfg, Path::new("/tmp/test.sh"), &home, &[]);

        assert!(profile.contains("(allow network*)"));
        assert!(!profile.contains("(deny network*)"));

        let allow_ws_idx = profile
            .find("(allow file-write* (subpath \"/Users/tester/workspace\"))")
            .expect("workspace allow rule missing");
        let deny_ssh_idx = profile
            .find("(deny file-read* file-write* (subpath \"/Users/tester/.ssh\"))")
            .expect(".ssh deny rule missing");
        assert!(
            allow_ws_idx < deny_ssh_idx,
            "deny rules must follow writable allow rules"
        );
    }

    #[test]
    fn test_seatbelt_profile_without_home_still_protects_credentials() {
        let cfg = SandboxConfig::default();
        let profile = seatbelt_profile(&cfg, Path::new("/tmp/test.sh"), &None, &[]);
        assert!(profile.contains("/\\.ssh"));
        assert!(profile.contains("/\\.aws"));
        assert!(profile.contains("/\\.gnupg"));
    }

    #[test]
    fn test_container_args_podman_and_docker_hardening() {
        let tmp = std::env::temp_dir().join(format!("mycel-ctr-test-{}", uuid::Uuid::new_v4()));
        let workspace = tmp.join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let workspace_real = std::fs::canonicalize(&workspace).unwrap();

        let cfg = SandboxConfig {
            backend: SandboxBackendKind::Podman,
            container_image: Some("python:3.12-slim".to_string()),
            writable_paths: vec![
                workspace.to_string_lossy().to_string(),
                "/var/run/docker.sock".to_string(),
                "/run/docker.sock".to_string(),
                "/var/run".to_string(),
            ],
            ..Default::default()
        };

        let podman_cmd = ContainerBackend::podman().build_command(&SandboxContext {
            config: &cfg,
            inner_argv: &["python3".to_string()],
            script_path: Path::new("/tmp/code/prog.py"),
            home_dir: &None,
            extra_hidden: &[],
            memory_mb: 512,
        });
        assert_eq!(podman_cmd.program, "podman");
        let joined = podman_cmd.args.join(" ");

        for required in [
            "run",
            "--rm",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=64",
            "--memory=512m",
            "python:3.12-slim",
        ] {
            assert!(
                podman_cmd.args.iter().any(|a| a == required),
                "missing flag '{required}' in: {joined}"
            );
        }

        // Never mount docker.sock or /var/run even if requested in writable_paths.
        assert!(
            !joined.contains("docker.sock"),
            "docker.sock must never be mounted: {joined}"
        );
        assert!(
            !joined.contains("/var/run:/var/run"),
            "/var/run must never be mounted: {joined}"
        );

        // Safe writable workspace is mounted rw, script is mounted ro.
        assert!(joined.contains(&format!(
            "{}:{}:rw",
            workspace_real.display(),
            workspace_real.display()
        )));
        assert!(joined.contains("/tmp/code/prog.py:/run/mycel-exec/prog.py:ro"));
        assert!(joined.ends_with("python:3.12-slim python3 /run/mycel-exec/prog.py"));

        // Docker backend uses `docker` binary with identical hardening and default image fallback.
        let default_img_cfg = SandboxConfig {
            backend: SandboxBackendKind::Docker,
            allow_network: true,
            ..Default::default()
        };
        let docker_cmd = ContainerBackend::docker().build_command(&SandboxContext {
            config: &default_img_cfg,
            inner_argv: &["bash".to_string()],
            script_path: Path::new("/tmp/code/prog.sh"),
            home_dir: &None,
            extra_hidden: &[],
            memory_mb: 256,
        });
        assert_eq!(docker_cmd.program, "docker");
        assert!(!docker_cmd.args.iter().any(|a| a == "--network=none"));
        assert!(docker_cmd.args.iter().any(|a| a == "--read-only"));
        assert!(docker_cmd.args.iter().any(|a| a == "--cap-drop=ALL"));
        assert!(docker_cmd
            .args
            .iter()
            .any(|a| a == "--security-opt=no-new-privileges"));
        assert!(docker_cmd.args.iter().any(|a| a == "--pids-limit=64"));
        assert!(docker_cmd.args.iter().any(|a| a == "--memory=256m"));
        assert!(docker_cmd.args.iter().any(|a| a == DEFAULT_CONTAINER_IMAGE));
        assert!(!docker_cmd.args.join(" ").contains("docker.sock"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
