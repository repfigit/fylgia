//! Native Service Manager - cross-OS user-level daemon installation & status
//!
//! Generates and manages native user service manifests for:
//! - Linux systemd user units (`~/.config/systemd/user/fylgia.service`)
//! - Linux runit user services (`~/service/fylgia/run`)
//! - macOS launchd agents (`~/Library/LaunchAgents/dev.fylgia.runtime.plist`)
//! - Windows Task Scheduler PowerShell/schtasks scripts
//!
//! All path and manifest generators are pure functions so they can be
//! verified deterministically in unit tests on any host OS.

use anyhow::{anyhow, Context, Result};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const SERVICE_LABEL: &str = "dev.fylgia.runtime";
const WINDOWS_TASK_NAME: &str = "FylgiaRuntime";

/// Supported native service managers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum ServiceManagerKind {
    /// Detect the native service manager for the current OS.
    #[default]
    #[value(name = "auto")]
    Auto,
    /// systemd user service (`~/.config/systemd/user/fylgia.service`).
    #[value(name = "systemd")]
    SystemdUser,
    /// runit user service (`~/service/fylgia/run`).
    #[value(name = "runit")]
    Runit,
    /// macOS launchd LaunchAgent (`~/Library/LaunchAgents/dev.fylgia.runtime.plist`).
    #[value(name = "launchd")]
    Launchd,
    /// Windows Task Scheduler registration script (`schtasks`).
    #[value(name = "windows")]
    WindowsTask,
}

impl ServiceManagerKind {
    /// Stable lowercase identifier used in CLI output and logs.
    pub fn as_str(&self) -> &'static str {
        match self {
            ServiceManagerKind::Auto => "auto",
            ServiceManagerKind::SystemdUser => "systemd",
            ServiceManagerKind::Runit => "runit",
            ServiceManagerKind::Launchd => "launchd",
            ServiceManagerKind::WindowsTask => "windows",
        }
    }
}

/// Concrete inputs used to render a service unit/manifest/script.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServiceSpec {
    pub manager: ServiceManagerKind,
    pub binary_path: PathBuf,
    pub config_path: PathBuf,
    pub home_dir: PathBuf,
}

impl ServiceSpec {
    /// Build a [`ServiceSpec`] from the current environment and resolved executable.
    pub fn from_env(manager: ServiceManagerKind) -> Result<Self> {
        let resolved_manager = resolve_manager(manager);
        let home_dir =
            dirs::home_dir().ok_or_else(|| anyhow!("Unable to determine user home directory"))?;
        let binary_path =
            std::env::current_exe().unwrap_or_else(|_| PathBuf::from("/usr/local/bin/fylgia"));
        let user_cfg = home_dir.join(".config/fylgia/config.toml");
        let legacy_user_cfg = home_dir.join(".config/mycel/config.toml");
        let config_path = if user_cfg.exists() {
            user_cfg
        } else if legacy_user_cfg.exists() {
            legacy_user_cfg
        } else if Path::new("/etc/fylgia/config.toml").exists() {
            PathBuf::from("/etc/fylgia/config.toml")
        } else if Path::new("/etc/mycel/config.toml").exists() {
            PathBuf::from("/etc/mycel/config.toml")
        } else {
            user_cfg
        };
        Ok(Self {
            manager: resolved_manager,
            binary_path,
            config_path,
            home_dir,
        })
    }
}

/// Resolve [`ServiceManagerKind::Auto`] for the current host OS.
pub fn resolve_manager(kind: ServiceManagerKind) -> ServiceManagerKind {
    let has_systemd = Path::new("/run/systemd/system").exists() || command_exists("systemctl");
    let has_runit = Path::new("/etc/runit").exists()
        || Path::new("/var/service").exists()
        || command_exists("sv");
    resolve_manager_for(kind, std::env::consts::OS, has_systemd, has_runit)
}

/// Pure, OS-independent resolution helper for [`ServiceManagerKind`].
pub fn resolve_manager_for(
    kind: ServiceManagerKind,
    os: &str,
    has_systemd: bool,
    has_runit: bool,
) -> ServiceManagerKind {
    match kind {
        ServiceManagerKind::Auto => match os {
            "macos" => ServiceManagerKind::Launchd,
            "windows" => ServiceManagerKind::WindowsTask,
            "linux" => {
                if has_systemd {
                    ServiceManagerKind::SystemdUser
                } else if has_runit {
                    ServiceManagerKind::Runit
                } else {
                    ServiceManagerKind::SystemdUser
                }
            }
            _ => ServiceManagerKind::SystemdUser,
        },
        explicit => explicit,
    }
}

fn command_exists(name: &str) -> bool {
    Command::new(name)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
}

/// Target file path where the unit/plist/script is written for `spec`.
pub fn unit_path(spec: &ServiceSpec) -> PathBuf {
    let manager = match spec.manager {
        ServiceManagerKind::Auto => resolve_manager(ServiceManagerKind::Auto),
        other => other,
    };
    match manager {
        ServiceManagerKind::Auto => unreachable!("resolved above"),
        ServiceManagerKind::SystemdUser => {
            spec.home_dir.join(".config/systemd/user/fylgia.service")
        }
        ServiceManagerKind::Launchd => spec
            .home_dir
            .join(format!("Library/LaunchAgents/{SERVICE_LABEL}.plist")),
        ServiceManagerKind::Runit => spec.home_dir.join("service/fylgia/run"),
        ServiceManagerKind::WindowsTask => {
            spec.home_dir.join(".config/fylgia/install-fylgia-task.ps1")
        }
    }
}

/// Generate the native service unit, launchd plist, runit script, or Windows task script.
pub fn render_unit(spec: &ServiceSpec) -> String {
    let manager = match spec.manager {
        ServiceManagerKind::Auto => resolve_manager(ServiceManagerKind::Auto),
        other => other,
    };
    match manager {
        ServiceManagerKind::Auto => unreachable!("resolved above"),
        ServiceManagerKind::SystemdUser => render_systemd_unit(spec),
        ServiceManagerKind::Launchd => render_launchd_plist(spec),
        ServiceManagerKind::Runit => render_runit_script(spec),
        ServiceManagerKind::WindowsTask => render_windows_task_script(spec),
    }
}

/// Render a systemd `--user` unit file (`~/.config/systemd/user/fylgia.service`).
pub fn render_systemd_unit(spec: &ServiceSpec) -> String {
    format!(
        "[Unit]\n\
         Description=Fylgia Sidecar Daemon\n\
         After=network-online.target\n\
         Wants=network-online.target\n\
         \n\
         [Service]\n\
         Type=simple\n\
         ExecStart={} serve --daemon --config {}\n\
         Environment=FYLGIA_SOCKET=%t/fylgia/runtime.sock\n\
         EnvironmentFile=-%h/.config/fylgia/env\n\
         Restart=on-failure\n\
         RestartSec=3\n\
         \n\
         # Hardening (non-root user service)\n\
         NoNewPrivileges=yes\n\
         PrivateTmp=yes\n\
         ProtectSystem=strict\n\
         ReadWritePaths=-%h/.local/share/fylgia -%h/.cache/fylgia -%t/fylgia -%h/.local/share/mycel -%h/.cache/mycel -%t/mycel\n\
         \n\
         [Install]\n\
         WantedBy=default.target\n",
        spec.binary_path.display(),
        spec.config_path.display(),
    )
}

/// Render a macOS `launchd` LaunchAgent property list (`dev.fylgia.runtime.plist`).
pub fn render_launchd_plist(spec: &ServiceSpec) -> String {
    let bin = html_escape::encode_text(&spec.binary_path.to_string_lossy()).into_owned();
    let cfg = html_escape::encode_text(&spec.config_path.to_string_lossy()).into_owned();
    let stdout_log = html_escape::encode_text(
        &spec
            .home_dir
            .join("Library/Logs/fylgia.stdout.log")
            .to_string_lossy(),
    )
    .into_owned();
    let stderr_log = html_escape::encode_text(
        &spec
            .home_dir
            .join("Library/Logs/fylgia.stderr.log")
            .to_string_lossy(),
    )
    .into_owned();

    let env_file =
        html_escape::encode_text(&spec.home_dir.join(".config/fylgia/env").to_string_lossy())
            .into_owned();
    let sock_path = html_escape::encode_text(
        &spec
            .home_dir
            .join(".local/share/fylgia/runtime.sock")
            .to_string_lossy(),
    )
    .into_owned();

    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\">\n\
         <dict>\n\
           <key>Label</key>\n\
           <string>{SERVICE_LABEL}</string>\n\
           <key>ProgramArguments</key>\n\
           <array>\n\
             <string>{bin}</string>\n\
             <string>serve</string>\n\
             <string>--daemon</string>\n\
             <string>--config</string>\n\
             <string>{cfg}</string>\n\
           </array>\n\
           <key>EnvironmentVariables</key>\n\
           <dict>\n\
             <key>FYLGIA_ENV_FILE</key>\n\
             <string>{env_file}</string>\n\
             <key>FYLGIA_SOCKET</key>\n\
             <string>{sock_path}</string>\n\
           </dict>\n\
           <key>RunAtLoad</key>\n\
           <true/>\n\
           <key>KeepAlive</key>\n\
           <dict>\n\
             <key>SuccessfulExit</key>\n\
             <false/>\n\
           </dict>\n\
           <key>StandardOutPath</key>\n\
           <string>{stdout_log}</string>\n\
           <key>StandardErrorPath</key>\n\
           <string>{stderr_log}</string>\n\
         </dict>\n\
         </plist>\n"
    )
}

fn sh_quote(p: &Path) -> String {
    let s = p.to_string_lossy();
    format!("'{}'", s.replace('\'', "'\"'\"'"))
}

/// Render a user runit `run` script (`~/service/fylgia/run`).
pub fn render_runit_script(spec: &ServiceSpec) -> String {
    format!(
        "#!/bin/sh\n\
         exec 2>&1\n\
         mkdir -p \"${{HOME}}/.local/share/fylgia\" \"${{HOME}}/.cache/fylgia/code\"\n\
         if [ -f \"${{HOME}}/.config/fylgia/env\" ]; then set -a; . \"${{HOME}}/.config/fylgia/env\"; set +a; fi\n\
         export FYLGIA_SOCKET=\"${{XDG_RUNTIME_DIR:-/tmp}}/fylgia/runtime.sock\"\n\
         exec {} serve --daemon --config {}\n",
        sh_quote(&spec.binary_path),
        sh_quote(&spec.config_path),
    )
}

/// Render a Windows PowerShell / `schtasks` registration script.
pub fn render_windows_task_script(spec: &ServiceSpec) -> String {
    let bin = spec.binary_path.to_string_lossy().replace('"', "`\"");
    let cfg = spec.config_path.to_string_lossy().replace('"', "`\"");
    format!(
        "# Fylgia Sidecar - Windows User Scheduled Task Installer\n\
         $ErrorActionPreference = \"Stop\"\n\
         $TaskName = \"{WINDOWS_TASK_NAME}\"\n\
         $TaskRun = \"\\\"{bin}\\\" serve --daemon --config \\\"{cfg}\\\"\"\n\
         schtasks /Create /TN $TaskName /TR $TaskRun /SC ONLOGON /RL LIMITED /F\n"
    )
}

/// Activation commands executed after writing the manifest for `manager`.
pub fn activation_commands(manager: ServiceManagerKind, target_path: &Path) -> Vec<Vec<String>> {
    match manager {
        ServiceManagerKind::Auto => {
            activation_commands(resolve_manager(ServiceManagerKind::Auto), target_path)
        }
        ServiceManagerKind::SystemdUser => vec![
            vec![
                "systemctl".to_string(),
                "--user".to_string(),
                "daemon-reload".to_string(),
            ],
            vec![
                "systemctl".to_string(),
                "--user".to_string(),
                "enable".to_string(),
                "--now".to_string(),
                "fylgia.service".to_string(),
            ],
        ],
        ServiceManagerKind::Launchd => vec![vec![
            "launchctl".to_string(),
            "load".to_string(),
            "-w".to_string(),
            target_path.to_string_lossy().to_string(),
        ]],
        ServiceManagerKind::Runit => {
            let service_dir = target_path
                .parent()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|| "service/fylgia".to_string());
            vec![vec!["sv".to_string(), "up".to_string(), service_dir]]
        }
        ServiceManagerKind::WindowsTask => vec![vec![
            "powershell".to_string(),
            "-NoProfile".to_string(),
            "-ExecutionPolicy".to_string(),
            "Bypass".to_string(),
            "-File".to_string(),
            target_path.to_string_lossy().to_string(),
        ]],
    }
}

/// Deactivation commands executed before removing the manifest for `manager`.
pub fn deactivation_commands(manager: ServiceManagerKind, target_path: &Path) -> Vec<Vec<String>> {
    match manager {
        ServiceManagerKind::Auto => {
            deactivation_commands(resolve_manager(ServiceManagerKind::Auto), target_path)
        }
        ServiceManagerKind::SystemdUser => vec![
            vec![
                "systemctl".to_string(),
                "--user".to_string(),
                "disable".to_string(),
                "--now".to_string(),
                "fylgia.service".to_string(),
            ],
            vec![
                "systemctl".to_string(),
                "--user".to_string(),
                "daemon-reload".to_string(),
            ],
        ],
        ServiceManagerKind::Launchd => vec![vec![
            "launchctl".to_string(),
            "unload".to_string(),
            "-w".to_string(),
            target_path.to_string_lossy().to_string(),
        ]],
        ServiceManagerKind::Runit => {
            let service_dir = target_path
                .parent()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|| "service/fylgia".to_string());
            vec![vec!["sv".to_string(), "down".to_string(), service_dir]]
        }
        ServiceManagerKind::WindowsTask => vec![vec![
            "schtasks".to_string(),
            "/Delete".to_string(),
            "/TN".to_string(),
            WINDOWS_TASK_NAME.to_string(),
            "/F".to_string(),
        ]],
    }
}

/// Status query command for `manager`.
pub fn status_command(manager: ServiceManagerKind, target_path: &Path) -> Vec<String> {
    match manager {
        ServiceManagerKind::Auto => {
            status_command(resolve_manager(ServiceManagerKind::Auto), target_path)
        }
        ServiceManagerKind::SystemdUser => vec![
            "systemctl".to_string(),
            "--user".to_string(),
            "is-active".to_string(),
            "fylgia.service".to_string(),
        ],
        ServiceManagerKind::Launchd => vec![
            "launchctl".to_string(),
            "list".to_string(),
            SERVICE_LABEL.to_string(),
        ],
        ServiceManagerKind::Runit => {
            let service_dir = target_path
                .parent()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|| "service/fylgia".to_string());
            vec!["sv".to_string(), "status".to_string(), service_dir]
        }
        ServiceManagerKind::WindowsTask => vec![
            "schtasks".to_string(),
            "/Query".to_string(),
            "/TN".to_string(),
            WINDOWS_TASK_NAME.to_string(),
        ],
    }
}

/// Outcome of an `install` or `uninstall` operation.
#[derive(Debug, Clone)]
pub struct ServiceActionReport {
    pub action: &'static str,
    pub manager: ServiceManagerKind,
    pub dry_run: bool,
    pub target_path: PathBuf,
    pub content: String,
    pub commands: Vec<String>,
    pub activated: bool,
    pub notes: Vec<String>,
}

/// Outcome of a `status` query.
#[derive(Debug, Clone)]
pub struct ServiceStatusReport {
    pub manager: ServiceManagerKind,
    pub target_path: PathBuf,
    pub installed: bool,
    pub running: Option<bool>,
    pub detail: String,
}

fn format_cmd(args: &[String]) -> String {
    args.join(" ")
}

fn run_command_best_effort(args: &[String]) -> std::result::Result<String, String> {
    let Some((prog, rest)) = args.split_first() else {
        return Err("empty command".to_string());
    };
    match Command::new(prog).args(rest).output() {
        Ok(out) => {
            let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            if out.status.success() {
                Ok(if stdout.is_empty() { stderr } else { stdout })
            } else {
                Err(if stderr.is_empty() { stdout } else { stderr })
            }
        }
        Err(e) => Err(e.to_string()),
    }
}

/// Install the native user service for `manager`.
pub fn install(manager: ServiceManagerKind, dry_run: bool) -> Result<ServiceActionReport> {
    let spec = ServiceSpec::from_env(manager)?;
    install_with_spec(&spec, dry_run)
}

/// Install using an explicit [`ServiceSpec`] (deterministic and unit-testable).
pub fn install_with_spec(spec: &ServiceSpec, dry_run: bool) -> Result<ServiceActionReport> {
    let target_path = unit_path(spec);
    let content = render_unit(spec);
    let cmds = activation_commands(spec.manager, &target_path);
    let cmd_strings: Vec<String> = cmds.iter().map(|c| format_cmd(c)).collect();

    if dry_run {
        return Ok(ServiceActionReport {
            action: "install",
            manager: spec.manager,
            dry_run: true,
            target_path,
            content,
            commands: cmd_strings,
            activated: false,
            notes: vec!["Dry run: no files written and no service commands executed.".to_string()],
        });
    }

    if let Some(parent) = target_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create directory {}", parent.display()))?;
    }
    std::fs::write(&target_path, &content)
        .with_context(|| format!("Failed to write service file {}", target_path.display()))?;

    #[cfg(unix)]
    if spec.manager == ServiceManagerKind::Runit {
        use std::os::unix::fs::PermissionsExt;
        let perms = std::fs::Permissions::from_mode(0o755);
        std::fs::set_permissions(&target_path, perms).with_context(|| {
            format!(
                "Failed to mark runit script executable at {}",
                target_path.display()
            )
        })?;
    }

    let mut notes = Vec::new();
    let mut all_ok = true;
    for cmd in &cmds {
        match run_command_best_effort(cmd) {
            Ok(msg) if !msg.is_empty() => notes.push(msg),
            Ok(_) => {}
            Err(err) => {
                all_ok = false;
                notes.push(format!("`{}`: {err}", format_cmd(cmd)));
            }
        }
    }

    if spec.manager == ServiceManagerKind::Runit && !all_ok {
        notes.push(format!(
            "Ensure user runsvdir supervises `{}` (e.g. `runsvdir {}/service`).",
            target_path
                .parent()
                .and_then(|p| p.parent())
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "~/service".to_string()),
            spec.home_dir.display()
        ));
    }

    Ok(ServiceActionReport {
        action: "install",
        manager: spec.manager,
        dry_run: false,
        target_path,
        content,
        commands: cmd_strings,
        activated: all_ok,
        notes,
    })
}

/// Uninstall the native user service for `manager`.
pub fn uninstall(manager: ServiceManagerKind, dry_run: bool) -> Result<ServiceActionReport> {
    let spec = ServiceSpec::from_env(manager)?;
    uninstall_with_spec(&spec, dry_run)
}

/// Uninstall using an explicit [`ServiceSpec`] (deterministic and unit-testable).
pub fn uninstall_with_spec(spec: &ServiceSpec, dry_run: bool) -> Result<ServiceActionReport> {
    let target_path = unit_path(spec);
    let cmds = deactivation_commands(spec.manager, &target_path);
    let cmd_strings: Vec<String> = cmds.iter().map(|c| format_cmd(c)).collect();

    if dry_run {
        return Ok(ServiceActionReport {
            action: "uninstall",
            manager: spec.manager,
            dry_run: true,
            target_path,
            content: String::new(),
            commands: cmd_strings,
            activated: false,
            notes: vec!["Dry run: no files removed and no service commands executed.".to_string()],
        });
    }

    let mut notes = Vec::new();
    for cmd in &cmds {
        if let Err(err) = run_command_best_effort(cmd) {
            notes.push(format!("`{}`: {err}", format_cmd(cmd)));
        }
    }

    if target_path.exists() {
        std::fs::remove_file(&target_path)
            .with_context(|| format!("Failed to remove {}", target_path.display()))?;
        notes.push(format!("Removed {}", target_path.display()));
        if spec.manager == ServiceManagerKind::Runit {
            if let Some(svc_dir) = target_path.parent() {
                let _ = std::fs::remove_dir(svc_dir);
            }
        }
    } else {
        notes.push(format!(
            "Service file did not exist at {}",
            target_path.display()
        ));
    }

    Ok(ServiceActionReport {
        action: "uninstall",
        manager: spec.manager,
        dry_run: false,
        target_path,
        content: String::new(),
        commands: cmd_strings,
        activated: true,
        notes,
    })
}

/// Query native service installation and runtime status for `manager`.
pub fn status(manager: ServiceManagerKind) -> Result<ServiceStatusReport> {
    let spec = ServiceSpec::from_env(manager)?;
    status_with_spec(&spec)
}

/// Query status using an explicit [`ServiceSpec`] (deterministic and unit-testable).
pub fn status_with_spec(spec: &ServiceSpec) -> Result<ServiceStatusReport> {
    let target_path = unit_path(spec);
    let installed = target_path.exists();
    let cmd = status_command(spec.manager, &target_path);
    let (running, detail) = match run_command_best_effort(&cmd) {
        Ok(out) => (Some(true), out),
        Err(err) => (Some(false), err),
    };

    Ok(ServiceStatusReport {
        manager: spec.manager,
        target_path,
        installed,
        running,
        detail,
    })
}

/// Render a human-readable summary for `install` / `uninstall`.
pub fn format_action_report(report: &ServiceActionReport) -> String {
    let mut out = String::new();
    let mode_tag = if report.dry_run { " (dry-run)" } else { "" };
    let _ = writeln!(
        out,
        "Service {}{mode_tag}: manager={}",
        report.action,
        report.manager.as_str()
    );
    let _ = writeln!(out, "Target path: {}", report.target_path.display());

    if !report.content.is_empty() {
        let _ = writeln!(
            out,
            "\n--- Generated manifest ---\n{}\n---",
            report.content.trim_end()
        );
    }

    if !report.commands.is_empty() {
        let _ = writeln!(
            out,
            "\n{} commands:",
            if report.dry_run {
                "Planned"
            } else {
                "Executed"
            }
        );
        for c in &report.commands {
            let _ = writeln!(out, "  $ {c}");
        }
    }

    if !report.dry_run {
        let _ = writeln!(
            out,
            "\nService manager activation: {}",
            if report.activated {
                "ok"
            } else {
                "warning (manual activation may be required)"
            }
        );
    }

    for note in &report.notes {
        let _ = writeln!(out, "Note: {note}");
    }

    out
}

/// Render a human-readable summary for `status`.
pub fn format_status_report(report: &ServiceStatusReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Service Manager: {}", report.manager.as_str());
    let _ = writeln!(out, "Unit Path:       {}", report.target_path.display());
    let _ = writeln!(
        out,
        "Installed:       {}",
        if report.installed { "yes" } else { "no" }
    );
    let state = match report.running {
        Some(true) => "active",
        Some(false) => "inactive",
        None => "unknown",
    };
    let _ = writeln!(out, "State:           {state}");
    if !report.detail.is_empty() {
        let _ = writeln!(out, "Detail:          {}", report.detail);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_spec(manager: ServiceManagerKind) -> ServiceSpec {
        ServiceSpec {
            manager,
            binary_path: PathBuf::from("/usr/local/bin/fylgia"),
            config_path: PathBuf::from("/home/alice/.config/fylgia/config.toml"),
            home_dir: PathBuf::from("/home/alice"),
        }
    }

    #[test]
    fn test_resolve_manager_for_oses() {
        assert_eq!(
            resolve_manager_for(ServiceManagerKind::Auto, "linux", true, false),
            ServiceManagerKind::SystemdUser
        );
        assert_eq!(
            resolve_manager_for(ServiceManagerKind::Auto, "linux", false, true),
            ServiceManagerKind::Runit
        );
        assert_eq!(
            resolve_manager_for(ServiceManagerKind::Auto, "linux", false, false),
            ServiceManagerKind::SystemdUser
        );
        assert_eq!(
            resolve_manager_for(ServiceManagerKind::Auto, "macos", true, false),
            ServiceManagerKind::Launchd
        );
        assert_eq!(
            resolve_manager_for(ServiceManagerKind::Auto, "windows", false, false),
            ServiceManagerKind::WindowsTask
        );
        assert_eq!(
            resolve_manager_for(ServiceManagerKind::Runit, "linux", true, false),
            ServiceManagerKind::Runit
        );
    }

    #[test]
    fn test_unit_paths_for_all_managers() {
        assert_eq!(
            unit_path(&sample_spec(ServiceManagerKind::SystemdUser)),
            PathBuf::from("/home/alice/.config/systemd/user/fylgia.service")
        );
        assert_eq!(
            unit_path(&sample_spec(ServiceManagerKind::Launchd)),
            PathBuf::from("/home/alice/Library/LaunchAgents/dev.fylgia.runtime.plist")
        );
        assert_eq!(
            unit_path(&sample_spec(ServiceManagerKind::Runit)),
            PathBuf::from("/home/alice/service/fylgia/run")
        );
        assert_eq!(
            unit_path(&sample_spec(ServiceManagerKind::WindowsTask)),
            PathBuf::from("/home/alice/.config/fylgia/install-fylgia-task.ps1")
        );
    }

    #[test]
    fn test_render_systemd_unit() {
        let spec = sample_spec(ServiceManagerKind::SystemdUser);
        let unit = render_unit(&spec);
        assert!(unit.contains("[Unit]"));
        assert!(unit.contains("Description=Fylgia Sidecar Daemon"));
        assert!(unit.contains("[Service]"));
        assert!(unit.contains(
            "ExecStart=/usr/local/bin/fylgia serve --daemon --config /home/alice/.config/fylgia/config.toml"
        ));
        assert!(unit.contains("Environment=FYLGIA_SOCKET=%t/fylgia/runtime.sock"));
        assert!(unit.contains("EnvironmentFile=-%h/.config/fylgia/env"));
        assert!(unit.contains(
            "ReadWritePaths=-%h/.local/share/fylgia -%h/.cache/fylgia -%t/fylgia -%h/.local/share/mycel -%h/.cache/mycel -%t/mycel"
        ));
        assert!(unit.contains("NoNewPrivileges=yes"));
        assert!(unit.contains("ProtectSystem=strict"));
        assert!(unit.contains("[Install]"));
        assert!(unit.contains("WantedBy=default.target"));
    }

    #[test]
    fn test_render_launchd_plist() {
        let spec = ServiceSpec {
            manager: ServiceManagerKind::Launchd,
            binary_path: PathBuf::from("/opt/homebrew/bin/fylgia"),
            config_path: PathBuf::from("/Users/alice/.config/fylgia/config.toml"),
            home_dir: PathBuf::from("/Users/alice"),
        };
        let plist = render_unit(&spec);
        assert!(plist.contains("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"));
        assert!(plist.contains("<key>Label</key>"));
        assert!(plist.contains("<string>dev.fylgia.runtime</string>"));
        assert!(plist.contains("<string>/opt/homebrew/bin/fylgia</string>"));
        assert!(plist.contains("<string>serve</string>"));
        assert!(plist.contains("<string>--daemon</string>"));
        assert!(plist.contains("<string>/Users/alice/.config/fylgia/config.toml</string>"));
        assert!(plist.contains("<key>RunAtLoad</key>"));
        assert!(plist.contains("<true/>"));
    }

    #[test]
    fn test_render_runit_script() {
        let spec = sample_spec(ServiceManagerKind::Runit);
        let script = render_unit(&spec);
        assert!(script.starts_with("#!/bin/sh\n"));
        assert!(script.contains("exec 2>&1"));
        assert!(script.contains(
            "exec '/usr/local/bin/fylgia' serve --daemon --config '/home/alice/.config/fylgia/config.toml'"
        ));
    }

    #[test]
    fn test_render_windows_task_script() {
        let spec = ServiceSpec {
            manager: ServiceManagerKind::WindowsTask,
            binary_path: PathBuf::from("C:\\Program Files\\Fylgia\\fylgia.exe"),
            config_path: PathBuf::from("C:\\Users\\alice\\.config\\fylgia\\config.toml"),
            home_dir: PathBuf::from("C:\\Users\\alice"),
        };
        let ps1 = render_unit(&spec);
        assert!(
            ps1.contains("schtasks /Create /TN $TaskName /TR $TaskRun /SC ONLOGON /RL LIMITED /F")
        );
        assert!(ps1.contains("$TaskName = \"FylgiaRuntime\""));
        assert!(ps1.contains("fylgia.exe"));
        assert!(ps1.contains("serve --daemon --config"));
    }

    #[test]
    fn test_install_dry_run_and_uninstall_in_temp_home() {
        let home = std::env::temp_dir().join(format!("fylgia-svc-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&home).unwrap();

        let spec = ServiceSpec {
            manager: ServiceManagerKind::Runit,
            binary_path: PathBuf::from("/usr/local/bin/fylgia"),
            config_path: home.join(".config/fylgia/config.toml"),
            home_dir: home.clone(),
        };

        // Dry run creates nothing.
        let dry = install_with_spec(&spec, true).unwrap();
        assert!(dry.dry_run);
        assert!(!dry.target_path.exists());
        assert!(dry.content.contains("#!/bin/sh"));

        // Real install writes the runit script with 0755 permissions.
        let installed = install_with_spec(&spec, false).unwrap();
        assert!(!installed.dry_run);
        assert!(installed.target_path.exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&installed.target_path)
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o755);
        }

        // Status detects installed file.
        let st = status_with_spec(&spec).unwrap();
        assert!(st.installed);

        // Uninstall dry run leaves file intact.
        let dry_rm = uninstall_with_spec(&spec, true).unwrap();
        assert!(dry_rm.dry_run);
        assert!(installed.target_path.exists());

        // Real uninstall removes the file.
        let rm = uninstall_with_spec(&spec, false).unwrap();
        assert!(!rm.dry_run);
        assert!(!installed.target_path.exists());

        let _ = std::fs::remove_dir_all(&home);
    }
}
