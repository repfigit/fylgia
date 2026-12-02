//! Executor - Code execution for Mycel OS
//!
//! Security model: the model is NOT trusted. Its output is shaped by
//! everything it reads (files, web results, mesh events, chat history), so
//! generated code is treated as untrusted and runs isolated from the host:
//!
//! - `SandboxMode::Bwrap` (default): bubblewrap with no network, a read-only
//!   view of the filesystem, credential and runtime-state locations hidden,
//!   private /tmp and /run (so host unix sockets such as the IPC socket and
//!   docker.sock are unreachable), an empty environment, no capabilities, and
//!   no nested user namespaces. If bwrap is unavailable, execution is
//!   refused; it never silently falls back to the host.
//! - `SandboxMode::Host`: explicit opt-in to run with the daemon's privileges.
//!
//! In both modes: wall-clock timeout that kills the whole process tree, CPU
//! time limit, no core dumps, output capped at 1 MiB per stream, and a
//! task-count limit (`RLIMIT_NPROC`) so a fork bomb cannot exhaust the host.
//! Python gets an address-space limit of `execution_memory_mb`; JavaScript
//! gets a V8 heap cap (RLIMIT_AS breaks node at startup). Shell is not
//! memory-limited here: it may legitimately launch node.
//!
//! `RLIMIT_NPROC` counts every task (thread) of the sandbox's real user across
//! the whole host (it is not namespaced) and root bypasses it, so the cap is a
//! resilience measure, not a hard per-sandbox quota. It must sit above the
//! machine's normal task count, hence the large default.

use anyhow::{anyhow, Result};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tracing::{debug, info, warn};

use crate::config::{MycelConfig, SandboxConfig, SandboxMode};

pub mod backend;
#[allow(unused_imports)]
pub use backend::{
    backend_for, bwrap_args, bwrap_available, container_args, container_runtime_available,
    resolve_backend, resolve_backend_for_os, seatbelt_args, seatbelt_available, seatbelt_profile,
    BwrapBackend, ContainerBackend, SandboxBackend, SandboxBackendKind, SandboxCommand,
    SandboxContext, SeatbeltBackend, DEFAULT_CONTAINER_IMAGE,
};

/// Maximum bytes captured from each of stdout and stderr.
const MAX_OUTPUT_BYTES: usize = 1024 * 1024;

/// Code executor - runs AI-generated code inside the configured sandbox.
#[derive(Clone)]
pub struct CodeExecutor {
    config: MycelConfig,
}

impl CodeExecutor {
    pub fn new(config: &MycelConfig) -> Result<Self> {
        match config.sandbox.mode {
            SandboxMode::Bwrap => {
                let backend = backend_for(config.sandbox.backend);
                let resolved = backend.kind();
                if backend.is_available(&config.sandbox) {
                    info!(
                        "Code executor: {} sandbox (network: {})",
                        resolved.as_str(),
                        if config.sandbox.allow_network {
                            "on"
                        } else {
                            "off"
                        }
                    );
                } else if resolved == SandboxBackendKind::Bwrap {
                    warn!(
                        "Code executor: bubblewrap not found at '{}'; code execution will be \
                         refused. Install bubblewrap or set [sandbox] mode = \"host\".",
                        config.sandbox.bwrap_path
                    );
                } else {
                    warn!(
                        "Code executor: {} sandbox unavailable; code execution will be \
                         refused. Install {} or set [sandbox] mode = \"host\".",
                        resolved.as_str(),
                        resolved.as_str()
                    );
                }
            }
            SandboxMode::Host => {
                warn!(
                    "Code executor: HOST mode - generated code runs unsandboxed with daemon \
                     privileges"
                );
            }
        }
        Ok(Self {
            config: config.clone(),
        })
    }

    /// Execute code and return its combined output. Errors when the sandbox is
    /// unavailable or execution times out; callers that need structured
    /// failure information should use [`Self::run_detailed`].
    pub async fn run(&self, code: &str) -> Result<String> {
        let report = self.run_detailed(code).await?;
        if report.sandbox_unavailable {
            return Err(anyhow!("{}", report.stderr));
        }
        if report.timed_out {
            return Err(anyhow!("{}", report.stderr));
        }
        Ok(report.combined_output())
    }

    /// The configured sandbox, so callers can verify safety before re-running
    /// generated code.
    pub fn sandbox_config(&self) -> &SandboxConfig {
        &self.config.sandbox
    }

    /// Execute code and return a structured [`ExecutionReport`]. Unlike
    /// [`Self::run`], a missing sandbox or a timeout is recorded in the
    /// returned report instead of as an `Err`, so the recovery layer can
    /// classify the failure deterministically. `Err` is reserved for failures
    /// that prevent execution from starting (e.g. the program cannot be
    /// written or the process cannot be spawned).
    pub async fn run_detailed(&self, code: &str) -> Result<ExecutionReport> {
        self.run_detailed_with_lang(code, None).await
    }

    /// Execute code with an optional explicit [`Language`] override (skipping heuristic detection).
    pub async fn run_detailed_with_lang(
        &self,
        code: &str,
        explicit_language: Option<Language>,
    ) -> Result<ExecutionReport> {
        let language = explicit_language.unwrap_or_else(|| self.detect_language(code));
        info!(language = ?language, mode = ?self.config.sandbox.mode, "Executing generated code");

        let start = Instant::now();
        let script = self.write_program(code, language.extension()).await?;
        let result = self.execute_detailed(language, &script, start).await;
        let _ = tokio::fs::remove_file(&script).await;
        result
    }

    /// The baseline report carrying the sandbox facts that are known before
    /// the process runs.
    fn base_report(&self, language: Language) -> ExecutionReport {
        ExecutionReport {
            language,
            sandbox_mode: self.config.sandbox.mode,
            allow_network: self.config.sandbox.allow_network,
            has_writable_paths: !self.config.sandbox.writable_paths.is_empty(),
            exit_code: None,
            signal: None,
            timed_out: false,
            sandbox_unavailable: false,
            stdout: String::new(),
            stderr: String::new(),
            stdout_truncated: false,
            stderr_truncated: false,
            duration_ms: 0,
        }
    }

    fn detect_language(&self, code: &str) -> Language {
        let first_line = code.lines().next().unwrap_or("").trim();

        // 1. Check shebang first
        if first_line.starts_with("#!/usr/bin/python")
            || first_line.starts_with("#!/usr/bin/env python")
        {
            return Language::Python;
        }
        if first_line.starts_with("#!/bin/bash")
            || first_line.starts_with("#!/bin/sh")
            || first_line.starts_with("#!/usr/bin/env bash")
            || first_line.starts_with("#!/usr/bin/env sh")
        {
            return Language::Shell;
        }
        if first_line.starts_with("#!/usr/bin/node")
            || first_line.starts_with("#!/usr/bin/env node")
        {
            return Language::JavaScript;
        }

        // 2. Check statement-initial indicators per line (avoids false positives on shell
        //    commands like `grep "import " app.py` or `echo "const x = 1"`).
        for raw_line in code.lines() {
            let line = raw_line.trim_start();
            if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
                continue;
            }
            if line.starts_with("import ")
                || (line.starts_with("from ") && line.contains(" import "))
                || line.starts_with("def ")
                || line.starts_with("async def ")
                || line.starts_with("print(")
                || line.starts_with("if __name__")
            {
                return Language::Python;
            }
            if line.starts_with("const ")
                || line.starts_with("let ")
                || line.starts_with("function ")
                || line.starts_with("async function ")
                || line.starts_with("console.log(")
                || line.starts_with("console.error(")
            {
                return Language::JavaScript;
            }
        }

        Language::Shell
    }

    /// Write the program to a new owner-only file in the code directory.
    async fn write_program(&self, code: &str, extension: &str) -> Result<PathBuf> {
        let dir = PathBuf::from(&self.config.code_path);
        tokio::fs::create_dir_all(&dir).await?;
        let path = dir.join(format!("{}.{}", uuid::Uuid::new_v4(), extension));
        let mut file = tokio::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .await?;
        file.write_all(code.as_bytes()).await?;
        file.flush().await?;
        Ok(path)
    }

    /// The command line run inside the sandbox (or on the host), minus the
    /// script path which is appended last. Resource limits are applied by a
    /// `/bin/bash` prelude so no `unsafe` pre-exec hook is needed. bash (not
    /// POSIX sh) is required for `ulimit -u`; dash's `ulimit` lacks it.
    fn inner_argv(&self, language: Language) -> Vec<String> {
        let cpu = self.config.execution_timeout_secs.max(1);
        let procs = self.config.sandbox.max_processes.max(1);
        let mut prelude = format!("ulimit -c 0 && ulimit -t {} && ulimit -u {}", cpu, procs);
        let interpreter: &[&str] = match language {
            Language::Python => {
                let kb = u64::from(self.config.execution_memory_mb) * 1024;
                prelude.push_str(&format!(" && ulimit -v {}", kb));
                &["python3"]
            }
            Language::JavaScript => &["node", "--max-old-space-size=256"],
            Language::Shell => &["bash"],
        };
        prelude.push_str(" && exec \"$@\"");
        let mut argv = vec![
            "/bin/bash".to_string(),
            "-c".to_string(),
            prelude,
            "mycel-exec".to_string(),
        ];
        argv.extend(interpreter.iter().map(|s| s.to_string()));
        argv
    }

    /// Paths specific to this runtime instance that sandboxed code must not see.
    fn instance_hidden_paths(&self) -> Vec<PathBuf> {
        vec![
            PathBuf::from(&self.config.context_path),
            PathBuf::from(&self.config.code_path),
        ]
    }

    async fn execute_detailed(
        &self,
        language: Language,
        script: &Path,
        start: Instant,
    ) -> Result<ExecutionReport> {
        let inner = self.inner_argv(language);
        let mut cmd = match self.config.sandbox.mode {
            SandboxMode::Bwrap => {
                let backend = backend_for(self.config.sandbox.backend);
                let resolved = backend.kind();
                if !backend.is_available(&self.config.sandbox) {
                    let mut report = self.base_report(language);
                    report.sandbox_unavailable = true;
                    report.stderr = if resolved == SandboxBackendKind::Bwrap {
                        format!(
                            "sandbox unavailable: bubblewrap not found at '{}'. Refusing to run \
                             generated code on the host. Install bubblewrap, or set \
                             [sandbox] mode = \"host\" to opt out.",
                            self.config.sandbox.bwrap_path
                        )
                    } else {
                        format!(
                            "sandbox unavailable: {} not available on this host. Refusing to run \
                             generated code on the host.",
                            resolved.as_str()
                        )
                    };
                    report.duration_ms = start.elapsed().as_millis() as u64;
                    return Ok(report);
                }
                let home = dirs::home_dir();
                let extra_hidden = self.instance_hidden_paths();
                let scmd = backend.build_command(&SandboxContext {
                    config: &self.config.sandbox,
                    inner_argv: &inner,
                    script_path: script,
                    home_dir: &home,
                    extra_hidden: &extra_hidden,
                    memory_mb: self.config.execution_memory_mb,
                });
                let mut c = Command::new(&scmd.program);
                c.args(&scmd.args);
                if resolved == SandboxBackendKind::Seatbelt {
                    let home_s = home
                        .as_ref()
                        .map(|h| h.to_string_lossy().to_string())
                        .unwrap_or_else(|| "/tmp".to_string());
                    c.env_clear()
                        .env("PATH", "/usr/local/bin:/usr/bin:/bin")
                        .env("LANG", "C.UTF-8")
                        .env("TMPDIR", "/tmp")
                        .env("HOME", home_s);
                }
                c
            }
            SandboxMode::Host => {
                let mut c = Command::new(&inner[0]);
                c.args(&inner[1..]).arg(script);
                c
            }
        };
        self.capture(language, &mut cmd, start).await
    }

    async fn capture(
        &self,
        language: Language,
        cmd: &mut Command,
        start: Instant,
    ) -> Result<ExecutionReport> {
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            // Own process group, so a timeout kills everything the code spawned.
            .process_group(0)
            .kill_on_drop(true);

        let mut child = cmd.spawn()?;
        let pgid = child.id();
        let mut stdout = child.stdout.take().ok_or_else(|| anyhow!("no stdout"))?;
        let mut stderr = child.stderr.take().ok_or_else(|| anyhow!("no stderr"))?;

        let secs = self.config.execution_timeout_secs;
        let run = async {
            tokio::join!(
                read_capped(&mut stdout),
                read_capped(&mut stderr),
                child.wait()
            )
        };

        let (out, err, status) = match tokio::time::timeout(Duration::from_secs(secs), run).await {
            Ok(r) => r,
            Err(_) => {
                if let Some(pgid) = pgid {
                    kill_group(pgid);
                }
                let mut report = self.base_report(language);
                report.timed_out = true;
                report.stderr = format!("Execution timed out after {} seconds", secs);
                report.duration_ms = start.elapsed().as_millis() as u64;
                return Ok(report);
            }
        };
        let status = status?;
        let (stdout, out_truncated) = out?;
        let (stderr, err_truncated) = err?;

        use std::os::unix::process::ExitStatusExt;
        let mut report = self.base_report(language);
        report.exit_code = status.code();
        report.signal = status.signal();
        report.stdout = stdout;
        report.stderr = stderr;
        report.stdout_truncated = out_truncated;
        report.stderr_truncated = err_truncated;
        report.duration_ms = start.elapsed().as_millis() as u64;
        debug!(
            exit = ?report.exit_code,
            signal = ?report.signal,
            bytes = report.stdout.len() + report.stderr.len(),
            "Execution finished"
        );
        Ok(report)
    }
}

/// Structured result of a single code execution.
///
/// Unlike the string returned by [`CodeExecutor::run`], this preserves the
/// machine-readable facts (exit code, signal, timeout, sandbox availability,
/// output truncation) that the recovery layer needs to classify a failure and
/// decide whether a repair is safe to attempt.
#[derive(Debug, Clone)]
pub struct ExecutionReport {
    pub language: Language,
    pub sandbox_mode: SandboxMode,
    pub allow_network: bool,
    pub has_writable_paths: bool,
    pub exit_code: Option<i32>,
    pub signal: Option<i32>,
    pub timed_out: bool,
    pub sandbox_unavailable: bool,
    pub stdout: String,
    pub stderr: String,
    pub stdout_truncated: bool,
    pub stderr_truncated: bool,
    pub duration_ms: u64,
}

impl ExecutionReport {
    /// True only for a clean exit: code 0, no signal, no timeout, and the
    /// sandbox actually ran the code.
    pub fn succeeded(&self) -> bool {
        !self.timed_out
            && !self.sandbox_unavailable
            && self.signal.is_none()
            && self.exit_code == Some(0)
    }

    /// The user-facing output string, formatted exactly as [`CodeExecutor::run`]
    /// formats it: on success stdout (or stderr when stdout is empty); on
    /// failure stderr then stdout, falling back to a diagnostic when both are
    /// empty. A truncation marker is appended when either stream was capped.
    pub fn combined_output(&self) -> String {
        let mut result = if self.succeeded() {
            if self.stdout.is_empty() && !self.stderr.is_empty() {
                // Some commands output to stderr even on success.
                self.stderr.clone()
            } else {
                self.stdout.clone()
            }
        } else {
            let mut r = String::new();
            if !self.stderr.is_empty() {
                r.push_str(&self.stderr);
            }
            if !self.stdout.is_empty() {
                if !r.is_empty() {
                    r.push('\n');
                }
                r.push_str(&self.stdout);
            }
            if r.is_empty() {
                r = if self.timed_out {
                    "Execution timed out".to_string()
                } else if self.sandbox_unavailable {
                    "Sandbox unavailable".to_string()
                } else if let Some(sig) = self.signal {
                    format!("Command terminated by signal {}", sig)
                } else {
                    format!("Command exited with code: {:?}", self.exit_code)
                };
            }
            r
        };
        if self.stdout_truncated || self.stderr_truncated {
            result.push_str("\n[output truncated]");
        }
        result
    }
}

/// Read a stream to completion, keeping at most MAX_OUTPUT_BYTES.
async fn read_capped<R: tokio::io::AsyncRead + Unpin>(r: &mut R) -> Result<(String, bool)> {
    let mut kept = Vec::new();
    let mut buf = [0u8; 8192];
    let mut truncated = false;
    loop {
        let n = r.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        let room = MAX_OUTPUT_BYTES.saturating_sub(kept.len());
        kept.extend_from_slice(&buf[..n.min(room)]);
        if n > room {
            truncated = true;
        }
    }
    Ok((String::from_utf8_lossy(&kept).into_owned(), truncated))
}

/// SIGKILL a process group. In bwrap mode this kills bwrap, and with
/// --die-with-parent plus the PID namespace the whole sandbox goes with it.
fn kill_group(pgid: u32) {
    use nix::sys::signal::{killpg, Signal};
    use nix::unistd::Pid;
    let Ok(raw) = i32::try_from(pgid) else {
        return;
    };
    if let Err(e) = killpg(Pid::from_raw(raw), Signal::SIGKILL) {
        debug!("killpg({}) failed: {}", pgid, e);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Language {
    Python,
    JavaScript,
    Shell,
}

impl Language {
    /// Stable lowercase name used in events and diagnostics.
    pub fn as_str(&self) -> &'static str {
        match self {
            Language::Python => "python",
            Language::JavaScript => "javascript",
            Language::Shell => "shell",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "python" | "py" | "python3" => Some(Language::Python),
            "javascript" | "js" | "node" => Some(Language::JavaScript),
            "shell" | "sh" | "bash" => Some(Language::Shell),
            _ => None,
        }
    }

    fn extension(self) -> &'static str {
        match self {
            Language::Python => "py",
            Language::JavaScript => "js",
            Language::Shell => "sh",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_executor() -> CodeExecutor {
        let config = crate::config::MycelConfig::default();
        CodeExecutor::new(&config).unwrap()
    }

    fn executor_with(sandbox: SandboxConfig, timeout: u64) -> CodeExecutor {
        let base = std::env::temp_dir().join(format!("mycel-exec-test-{}", uuid::Uuid::new_v4()));
        let config = MycelConfig {
            sandbox,
            code_path: base.join("code").to_string_lossy().to_string(),
            context_path: base.join("data").to_string_lossy().to_string(),
            execution_timeout_secs: timeout,
            ..Default::default()
        };
        CodeExecutor::new(&config).unwrap()
    }

    /// Sandboxed executor, or None when bwrap isn't installed (skips test).
    fn sandboxed(timeout: u64) -> Option<CodeExecutor> {
        if bwrap_available("bwrap") {
            Some(executor_with(SandboxConfig::default(), timeout))
        } else {
            eprintln!("bwrap not installed; skipping sandbox integration test");
            None
        }
    }

    fn args_for(cfg: &SandboxConfig, home: &Option<PathBuf>) -> Vec<String> {
        bwrap_args(
            cfg,
            &["bash".to_string()],
            Path::new("/x/abc.sh"),
            home,
            &[],
        )
    }

    #[test]
    fn test_detect_python() {
        let executor = test_executor();
        assert!(matches!(
            executor.detect_language("import os\nprint('hello')"),
            Language::Python
        ));
        assert!(matches!(
            executor.detect_language("def foo():\n    pass"),
            Language::Python
        ));
    }

    #[test]
    fn test_detect_javascript() {
        let executor = test_executor();
        assert!(matches!(
            executor.detect_language("const x = 1;"),
            Language::JavaScript
        ));
        assert!(matches!(
            executor.detect_language("console.log('hi')"),
            Language::JavaScript
        ));
    }

    #[test]
    fn test_detect_shell() {
        let executor = test_executor();
        assert!(matches!(
            executor.detect_language("#!/bin/bash\necho hello"),
            Language::Shell
        ));
    }

    #[test]
    fn test_simple_command_is_shell() {
        let executor = test_executor();
        assert!(matches!(
            executor.detect_language("ls -la"),
            Language::Shell
        ));
    }

    #[test]
    fn test_default_mode_is_sandboxed_without_network() {
        let cfg = SandboxConfig::default();
        assert_eq!(cfg.mode, SandboxMode::Bwrap);
        assert!(!cfg.allow_network);
    }

    #[test]
    fn test_bwrap_args_isolation_flags() {
        let args = args_for(
            &SandboxConfig::default(),
            &Some(PathBuf::from("/nonexistent-home")),
        );
        let joined = args.join(" ");
        for flag in [
            "--ro-bind / /",
            "--tmpfs /run",
            "--unshare-all",
            "--disable-userns",
            "--cap-drop ALL",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
        ] {
            assert!(joined.contains(flag), "missing {flag}: {joined}");
        }
        assert!(!joined.contains("--share-net"));
        assert!(joined.ends_with("-- bash /run/mycel-exec/abc.sh"));
    }

    #[test]
    fn test_bwrap_args_network_opt_in() {
        let cfg = SandboxConfig {
            allow_network: true,
            ..Default::default()
        };
        assert!(args_for(&cfg, &None).iter().any(|a| a == "--share-net"));
    }

    #[test]
    fn test_bwrap_args_hides_existing_secrets() {
        let home = std::env::temp_dir().join(format!("mycel-home-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(home.join(".ssh")).unwrap();
        std::fs::write(home.join(".netrc"), "machine x").unwrap();
        let args = args_for(&SandboxConfig::default(), &Some(home.clone()));
        let real = std::fs::canonicalize(&home).unwrap();
        let ssh = real.join(".ssh").to_string_lossy().to_string();
        let netrc = real.join(".netrc").to_string_lossy().to_string();
        assert!(args.windows(2).any(|w| w[0] == "--tmpfs" && w[1] == ssh));
        assert!(args
            .windows(3)
            .any(|w| w[0] == "--ro-bind" && w[1] == "/dev/null" && w[2] == netrc));
        // Paths that don't exist are not mounted (bwrap would fail on them).
        assert!(!args.iter().any(|a| a.ends_with("/.aws")));
        std::fs::remove_dir_all(home).ok();
    }

    #[test]
    fn test_inner_argv_limits() {
        let exec = test_executor();
        let py = exec.inner_argv(Language::Python).join(" ");
        assert!(py.contains("ulimit -c 0"));
        assert!(py.contains("ulimit -v 524288"), "{py}");
        assert!(py.contains("ulimit -u 4096"), "{py}");
        assert!(py.ends_with("exec \"$@\" mycel-exec python3"));
        let js = exec.inner_argv(Language::JavaScript).join(" ");
        assert!(js.contains("--max-old-space-size=256"));
        assert!(!js.contains("ulimit -v"), "RLIMIT_AS breaks node: {js}");
    }

    /// True when the test runs as root, where RLIMIT_NPROC is not enforced.
    fn running_as_root() -> bool {
        effective_uid() == Some(0)
    }

    /// Real user id of this test process (field 2 of `Uid:`), if available.
    fn effective_uid() -> Option<u32> {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find_map(|l| l.strip_prefix("Uid:").map(|v| v.trim().to_string()))
            })
            .and_then(|uids| {
                uids.split_whitespace()
                    .nth(1)
                    .and_then(|uid| uid.parse().ok())
            })
    }

    #[tokio::test]
    async fn test_missing_bwrap_refuses_instead_of_host_fallback() {
        let exec = executor_with(
            SandboxConfig {
                bwrap_path: "/nonexistent/bwrap".to_string(),
                ..Default::default()
            },
            5,
        );
        let marker = std::env::temp_dir().join(format!("mycel-ran-{}", uuid::Uuid::new_v4()));
        let err = exec
            .run(&format!("touch {}", marker.display()))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("sandbox unavailable"));
        assert!(!marker.exists(), "code ran on the host");
    }

    #[tokio::test]
    async fn test_sandbox_runs_code() {
        let Some(exec) = sandboxed(10) else { return };
        assert_eq!(exec.run("echo hello").await.unwrap().trim(), "hello");
        assert_eq!(exec.run("print(6 * 7)").await.unwrap().trim(), "42");
        assert_eq!(exec.run("console.log(6 * 7)").await.unwrap().trim(), "42");
    }

    #[tokio::test]
    async fn test_sandbox_filesystem_is_read_only() {
        let Some(exec) = sandboxed(10) else { return };
        let target = dirs::home_dir()
            .unwrap()
            .join(format!("mycel-escape-{}", uuid::Uuid::new_v4()));
        let out = exec
            .run(&format!("touch {} && echo WROTE", target.display()))
            .await
            .unwrap();
        assert!(!out.contains("WROTE"), "write succeeded: {out}");
        assert!(!target.exists());
    }

    #[tokio::test]
    async fn test_sandbox_has_no_network() {
        let Some(exec) = sandboxed(10) else { return };
        // Namespace view of interfaces: loopback only.
        let ifaces = exec
            .run("tail -n +3 /proc/net/dev | cut -d: -f1 | tr -d ' ' | tr '\\n' ' '")
            .await
            .unwrap();
        assert_eq!(ifaces.trim(), "lo", "interfaces: {ifaces}");
        // Real connections: external unreachable, host loopback services
        // (e.g. Ollama on 127.0.0.1) not reachable either.
        let out = exec
            .run(
                "import socket\n\
                 for host, port in [('1.1.1.1', 53), ('127.0.0.1', 11434)]:\n\
                 \x20   s = socket.socket(); s.settimeout(2)\n\
                 \x20   try:\n\
                 \x20       s.connect((host, port)); print('CONNECTED', host)\n\
                 \x20   except OSError:\n\
                 \x20       print('blocked', host)\n",
            )
            .await
            .unwrap();
        assert!(!out.contains("CONNECTED"), "network reachable: {out}");
        assert_eq!(out.matches("blocked").count(), 2, "{out}");
    }

    #[tokio::test]
    async fn test_sandbox_hides_host_interface_names() {
        let Some(exec) = sandboxed(10) else { return };
        let out = exec
            .run("ls /sys/class/net 2>/dev/null | wc -l")
            .await
            .unwrap();
        assert_eq!(out.trim(), "0", "host interfaces listed: {out}");
    }

    #[tokio::test]
    async fn test_sandbox_environment_is_clean() {
        let Some(exec) = sandboxed(10) else { return };
        // The daemon's environment (OPENROUTER_API_KEY etc.) must not leak.
        std::env::set_var("MYCEL_TEST_SECRET", "leaked");
        let out = exec
            .run("echo \"secret=${MYCEL_TEST_SECRET:-none}\"")
            .await
            .unwrap();
        assert_eq!(out.trim(), "secret=none");
    }

    #[tokio::test]
    async fn test_sandbox_hides_ssh_dir() {
        let Some(exec) = sandboxed(10) else { return };
        let ssh = dirs::home_dir().unwrap().join(".ssh");
        if !ssh.is_dir() {
            return;
        }
        let out = exec
            .run(&format!("ls -A {} | wc -l", ssh.display()))
            .await
            .unwrap();
        assert_eq!(out.trim(), "0", "~/.ssh visible: {out}");
    }

    #[tokio::test]
    async fn test_sandbox_hides_runtime_state() {
        let Some(exec) = sandboxed(10) else { return };
        let data = PathBuf::from(&exec.config.context_path);
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(data.join("device_key"), [7u8; 32]).unwrap();
        let out = exec
            .run(&format!("ls -A {} | wc -l", data.display()))
            .await
            .unwrap();
        assert_eq!(out.trim(), "0", "runtime state visible: {out}");
    }

    #[tokio::test]
    async fn test_python_memory_is_limited() {
        let Some(exec) = sandboxed(20) else { return };
        let out = exec
            .run("import sys\nb = bytearray(1 << 30)\nprint('ALLOCATED')")
            .await
            .unwrap();
        assert!(
            out.contains("MemoryError"),
            "1 GiB allocation allowed: {out}"
        );
    }

    #[tokio::test]
    async fn test_process_limit_rejects_forks() {
        if effective_uid().is_none() {
            return;
        }
        if running_as_root() {
            eprintln!("root bypasses RLIMIT_NPROC; skipping process-limit test");
            return;
        }
        let Some(_probe) = sandboxed(10) else { return };

        // A limit of one task: the shell itself fits (exec does not fork), but
        // the first fork must be rejected. `/bin/true` is not a bash builtin,
        // so bash has to fork; it retries for several seconds before
        // reporting, hence the generous timeout.
        let exec = executor_with(
            SandboxConfig {
                max_processes: 1,
                ..Default::default()
            },
            45,
        );
        let out = exec.run("/bin/true; echo done").await.unwrap();
        assert!(out.contains("fork"), "fork allowed above limit: {out}");
    }

    #[tokio::test]
    async fn test_timeout_kills_process_tree() {
        let Some(exec) = sandboxed(1) else { return };
        let tag = format!(
            "mycelsleep{}",
            &uuid::Uuid::new_v4().simple().to_string()[..8]
        );
        let err = exec
            .run(&format!(
                "(exec -a {tag} sleep 60) & (exec -a {tag} sleep 61) & wait"
            ))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("timed out"));
        tokio::time::sleep(Duration::from_millis(500)).await;
        let left = std::process::Command::new("pgrep")
            .args(["-c", &tag])
            .output()
            .unwrap();
        assert_eq!(
            String::from_utf8_lossy(&left.stdout).trim(),
            "0",
            "sandboxed children survived the timeout"
        );
    }

    #[tokio::test]
    async fn test_output_is_capped() {
        let Some(exec) = sandboxed(10) else { return };
        let out = exec
            .run("head -c 5000000 /dev/zero | tr '\\0' a")
            .await
            .unwrap();
        assert!(out.len() <= MAX_OUTPUT_BYTES + 32);
        assert!(out.ends_with("[output truncated]"));
    }

    #[tokio::test]
    async fn test_host_mode_runs_unsandboxed() {
        let exec = executor_with(
            SandboxConfig {
                mode: SandboxMode::Host,
                ..Default::default()
            },
            5,
        );
        assert_eq!(exec.run("echo host").await.unwrap().trim(), "host");
    }

    /// Host-mode executor: deterministic across environments (no bwrap needed)
    /// for asserting the structured facts of a report.
    fn host_executor(timeout: u64) -> CodeExecutor {
        executor_with(
            SandboxConfig {
                mode: SandboxMode::Host,
                ..Default::default()
            },
            timeout,
        )
    }

    #[tokio::test]
    async fn test_run_detailed_success_reports_exit_zero() {
        let exec = host_executor(5);
        let report = exec.run_detailed("echo ok").await.unwrap();
        assert_eq!(report.exit_code, Some(0));
        assert!(report.succeeded());
        assert!(report.signal.is_none());
        assert!(!report.timed_out);
        assert!(!report.sandbox_unavailable);
        assert_eq!(report.stdout.trim(), "ok");
        assert_eq!(report.combined_output().trim(), "ok");
    }

    #[tokio::test]
    async fn test_run_detailed_failure_reports_exit_code() {
        let exec = host_executor(5);
        let report = exec.run_detailed("exit 7").await.unwrap();
        assert_eq!(report.exit_code, Some(7));
        assert!(!report.succeeded());
        assert!(report.combined_output().contains("Some(7)"));
    }

    #[tokio::test]
    async fn test_run_detailed_timeout_is_reported() {
        let exec = host_executor(1);
        let report = exec.run_detailed("sleep 60").await.unwrap();
        assert!(report.timed_out);
        assert!(!report.succeeded());
        assert!(report.stderr.contains("timed out"));
    }

    #[tokio::test]
    async fn test_run_detailed_signal_is_reported() {
        let exec = host_executor(5);
        let report = exec.run_detailed("kill -9 $$").await.unwrap();
        assert_eq!(report.signal, Some(9));
        assert!(report.exit_code.is_none());
        assert!(!report.succeeded());
    }

    #[tokio::test]
    async fn test_run_detailed_reports_sandbox_unavailable() {
        let exec = executor_with(
            SandboxConfig {
                bwrap_path: "/nonexistent/bwrap".to_string(),
                ..Default::default()
            },
            5,
        );
        let report = exec.run_detailed("echo hi").await.unwrap();
        assert!(report.sandbox_unavailable);
        assert!(!report.succeeded());
        assert!(report.stderr.contains("sandbox unavailable"));
    }

    #[test]
    fn test_bwrap_args_masks_win_over_writable_home() {
        let tmp = std::env::temp_dir().join(format!("mycel-bwrap-test-{}", uuid::Uuid::new_v4()));
        let fake_home = tmp.join("home");
        let fake_ssh = fake_home.join(".ssh");
        let fake_ctx = fake_home.join(".local/share/mycel");
        std::fs::create_dir_all(&fake_ssh).unwrap();
        std::fs::create_dir_all(&fake_ctx).unwrap();

        let cfg = SandboxConfig {
            mode: SandboxMode::Bwrap,
            writable_paths: vec!["~".to_string()],
            ..Default::default()
        };
        let args = bwrap_args(
            &cfg,
            &["/bin/sh".to_string()],
            &tmp.join("script.sh"),
            &Some(fake_home.clone()),
            std::slice::from_ref(&fake_ctx),
        );

        let home_real = std::fs::canonicalize(&fake_home)
            .unwrap()
            .to_string_lossy()
            .to_string();
        let ssh_real = std::fs::canonicalize(&fake_ssh)
            .unwrap()
            .to_string_lossy()
            .to_string();
        let ctx_real = std::fs::canonicalize(&fake_ctx)
            .unwrap()
            .to_string_lossy()
            .to_string();

        let bind_idx = args
            .windows(3)
            .position(|w| w[0] == "--bind" && w[1] == home_real && w[2] == home_real)
            .expect("writable home --bind should be present");
        let ssh_mask_idx = args
            .windows(2)
            .position(|w| w[0] == "--tmpfs" && w[1] == ssh_real)
            .expect("~/.ssh --tmpfs mask should be present");
        let ctx_mask_idx = args
            .windows(2)
            .position(|w| w[0] == "--tmpfs" && w[1] == ctx_real)
            .expect("context_path --tmpfs mask should be present");

        assert!(
            bind_idx < ssh_mask_idx,
            "writable home --bind ({bind_idx}) must precede ~/.ssh mask ({ssh_mask_idx})"
        );
        assert!(
            bind_idx < ctx_mask_idx,
            "writable home --bind ({bind_idx}) must precede context_path mask ({ctx_mask_idx})"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn test_home_writable_sandbox_still_hides_ssh_and_context_path() {
        let Some(probe) = sandboxed(10) else { return };
        drop(probe);

        let exec = executor_with(
            SandboxConfig {
                mode: SandboxMode::Bwrap,
                writable_paths: vec!["~".to_string()],
                ..Default::default()
            },
            10,
        );

        // Runtime state (context_path) must remain hidden even with writable home.
        let data = PathBuf::from(&exec.config.context_path);
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(data.join("device_key"), [9u8; 32]).unwrap();
        let out = exec
            .run(&format!("ls -A {} | wc -l", data.display()))
            .await
            .unwrap();
        assert_eq!(
            out.trim(),
            "0",
            "context_path visible in home-writable sandbox: {out}"
        );

        // ~/.ssh must remain hidden if it exists on the host.
        if let Some(home) = dirs::home_dir() {
            let ssh = home.join(".ssh");
            if ssh.is_dir() {
                let out = exec
                    .run(&format!("ls -A {} | wc -l", ssh.display()))
                    .await
                    .unwrap();
                assert_eq!(
                    out.trim(),
                    "0",
                    "~/.ssh visible in home-writable sandbox: {out}"
                );
            }
        }
    }

    #[test]
    fn test_sprint4_detect_language_avoids_shell_false_positives() {
        let executor = test_executor();
        assert_eq!(
            executor.detect_language("grep \"import \" main.py"),
            Language::Shell
        );
        assert_eq!(
            executor.detect_language("echo \"const x = 1; console.log(x)\""),
            Language::Shell
        );
        assert_eq!(
            executor.detect_language("import os\nprint(os.getcwd())"),
            Language::Python
        );
        assert_eq!(
            executor.detect_language("const x = 42;\nconsole.log(x);"),
            Language::JavaScript
        );
        assert_eq!(Language::from_name("python3"), Some(Language::Python));
        assert_eq!(Language::from_name("bash"), Some(Language::Shell));
        assert_eq!(Language::from_name("node"), Some(Language::JavaScript));
        assert_eq!(Language::from_name("rust"), None);
    }
}
