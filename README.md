# Mycel

**The single-binary Rust sidecar that stops coding agents from burning $100 in a runaway loop or leaking `.env` secrets — in 60 seconds, with zero infra.**

Mycel (`mycel`, also aliased as `mycel-runtime`) sits on loopback (`127.0.0.1:11435`) between your coding agents (**Claude Code, Codex, OpenCode, Hermes Agent, Pi, OpenClaw, Cline, Goose**, and custom clients) and upstream providers—delivering **3-layer spend governance** (daily/monthly/per-client ceilings + runaway breakers), **multi-protocol loopback proxy** (OpenAI `/v1/chat/completions`, `/v1/responses`, and native Anthropic `/v1/messages`), **structured outbound DLP & credential brokering**, **local-first MCP memory + Agent Bus**, **pluggable cross-OS sandboxing** (`bwrap`, macOS Seatbelt, opt-in rootless Podman/Docker), and **signed corporate policy bundles**.

---

## Core Capabilities

- **Full-Fidelity Multi-Protocol Loopback Proxy (`127.0.0.1:11435`):**
  - Exposes `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/responses`, and native Anthropic `POST /v1/messages` (JSON + SSE streaming, `Transfer-Encoding: chunked`, configurable `max_body_bytes` default 16 MiB).
  - Lossless passthrough for `tools`, `tool_calls`, `tool_call_id`, multimodal payloads, and provider prompt-cache headers (`cache_control`, `cache_read_input_tokens`), with bidirectional cross-protocol SSE translation when routed tiers differ.
  - Transparent governance headers (`X-Mycel-Tier`, `X-Mycel-Budget-State`, `X-Mycel-Spend-Today-Usd`, `X-Mycel-Downshifted`, `X-Mycel-Dlp-Hits`) and fail-fast **HTTP `402`** (never `429`) on runaway/approval pauses.
- **3-Layer Spend Governance, Monthly/Per-Client Ceilings & Audit:**
  1. **Runaway / Loop Breaker:** Rolling 5-minute burn velocity (`runaway_velocity_usd_5m`) and repeated identical-failure breaker (`runaway_max_repeat_failures`).
  2. **Soft Daily Pacing & Monthly Ceilings:** Gently tightens Frontier eligibility at `75–100%` (`Conserve`), prompts above daily target, and fails closed to local-only on monthly (`monthly_budget_usd`) or per-client hard ceilings.
  3. **Durable Audit & Telemetry:** Append-only `0600` redacted JSONL audit log, Prometheus text exposition (`render_prometheus`), and optional disabled-by-default OTLP/HTTP JSON export.
- **Structured Outbound DLP & Credential Brokering:**
  - Regex + Shannon entropy secret detectors (provider keys, PEM blocks, JWTs, high-entropy `.env` assignments) with zero false positives on ordinary coding prose.
  - Configurable per-client `DlpAction`: `redact` (reversible per-request in-memory `<<MYCEL_SEC_N>>` placeholders), `local_only`, or `block`.
  - Host-side scoped client tokens (`[proxy.clients.<id>]` or `[[proxy.clients]]`) so harnesses never hold raw upstream provider API keys.
- **45+ Providers + Local GPU Priority Queue + Optional `PeerLocal` Tier:**
  - Built-in support for **Venice.ai**, **OpenRouter**, **Anthropic**, **OpenAI**, **Google Gemini / Vertex**, **Amazon Bedrock**, **Azure**, **DeepSeek**, **Groq**, **Cerebras**, **xAI**, **Mistral**, **Fireworks**, **Together**, **NVIDIA NIM**, **Cloudflare**, **MiniMax**, **Moonshot/Kimi**, local **Ollama** / **`llama-server`**, and optional **`PeerLocal`** (`mesh-llm` / trusted Tailscale/WG GPU host).
  - `LocalGpuQueue` (`Interactive > Normal > Background`) ensures interactive harness sessions preempt unattended background/cron jobs.
- **Local-First MCP Memory Gateway & Cross-Agent Bus:**
  - Pure-Rust `MemoryService` (`0600` JSONL + Okapi BM25 search, project/workspace/global scoping, automatic DLP redaction on write) exposed via both `mycel mcp-server` (local stdio MCP) and `mycel memory` CLI parity.
  - Local `AgentBus` + Blackboard (`register`, `send` with DLP, `read_inbox`, TTL advisory `workspace_lock`), lightweight ACP JSON-RPC delegation router, and optional Herdr adapter (`HERDR_ENV=1`).
- **Pluggable Cross-OS Sandboxing & Native Service Installer:**
  - `SandboxBackend`: Linux `bwrap` (fail-closed default), macOS `sandbox-exec` Seatbelt, and opt-in rootless `podman`/`docker` exec-driver (never mounting `docker.sock`).
  - `mycel service install|uninstall|status` for `systemd --user`, `runit`, `launchd`, and Windows Task Scheduler, plus optional `docker/Dockerfile.sidecar`.
- **Corporate / Team Control Plane Primitives:**
  - Signed org policy bundles (`mycel policy verify`) with monotonic floor enforcement (local users can tighten limits, never loosen org ceilings or DLP).
  - Optional central upstream Mycel Gateway client (`OidcTokenFile` live reload, org/team/user headers, non-blocking redacted `AuditShipper`).

---

## 60-Second Quick Start

### 1. Install or Build
- **Prebuilt binaries:** Download the tarball for Linux (`x86_64` / `aarch64` static `musl`) or macOS (`aarch64` / `x86_64`) from GitHub Releases (contains both `mycel` and the backwards-compatible `mycel-runtime` binary).
- **Or build from source:** Requires the Rust toolchain (and `bubblewrap` on Linux for sandboxed execution: `sudo apt install bubblewrap` or `sudo xbps-install bubblewrap`). Optional local inference: **Ollama** (`ollama pull qwen3:8b`) or **`llama-server`** on `127.0.0.1:8080`.

```bash
git clone https://github.com/repfigit/mycel-os.git
cd mycel-os/mycel-runtime

# Build both `mycel` and `mycel-runtime` (zero Python/Node runtime required)
cargo build --release --bin mycel --bin mycel-runtime
export PATH="$PWD/target/release:$PATH"
```

### 2. Zero-Config Onboarding (`mycel up`)

Export whichever provider key(s) you already have and a local proxy key, then run `mycel up`:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."         # or VENICE_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, DEEPSEEK_API_KEY, OPENROUTER_API_KEY, GROQ_API_KEY, ...
export MYCEL_PROXY_API_KEY="pick-a-local-secret"

# Scans your env for provider keys and generates ~/.config/mycel/config.toml
# with loopback proxy (127.0.0.1:11435), $5.00/day soft target, and DLP redact enabled:
mycel up
```

Preview without writing anything using `mycel up --dry-run` (or customize with `--port`, `--daily-target`, `--config`). Existing configs are never overwritten.

### 3. Start the Sidecar & Connect Your Coding Agent

```bash
# 1) Start the daemon
mycel serve --daemon --config ~/.config/mycel/config.toml

# 2) Print ready-to-paste setup for your coding agent:
mycel init --harness claude-code   # also: codex, pi, opencode, hermes, openclaw, cline, goose
```

For example:
- **Claude Code:** `mycel init --harness claude-code` exports `ANTHROPIC_BASE_URL=http://127.0.0.1:11435` and `ANTHROPIC_API_KEY=$MYCEL_PROXY_API_KEY`.
- **Codex:** `mycel init --harness codex` exports `OPENAI_BASE_URL=http://127.0.0.1:11435/v1` and `OPENAI_API_KEY=$MYCEL_PROXY_API_KEY`.
- **Pi / OpenCode / Hermes / OpenClaw / Cline / Goose:** `mycel init --harness pi|opencode|...` prints the exact drop-in config block.

### 4. Monitor Spend, Handle Approvals & Use Local Memory

```bash
# Runtime status, configured providers, and spend report
mycel status
mycel providers
mycel report

# When a soft target or runaway breaker pauses a request (HTTP 402 with approval_id):
mycel approve-spend <approval-id> bump --usd 5.0
mycel approve-spend <approval-id> cheap
mycel approve-spend <approval-id> local
mycel approve-spend <approval-id> deny

# Local-first MCP memory & native service installer
mycel memory add "Use bwrap on Linux" --scope global --tags sandbox
mycel memory search "bwrap"
mycel mcp-server                              # local stdio MCP memory gateway
mycel service install --dry-run
mycel chat
```

*(Need per-client hard ceilings or unattended cron keys? Add `[[proxy.clients]]` entries with `mode = "unattended"` and `hard_ceiling_daily_usd = 2.0` in `~/.config/mycel/config.toml`.)*

### 5. Deploy as a Non-Root Service

- **Desktop / Workstation (`systemd --user`):** Copy `deploy/mycel-runtime.service` to `~/.config/systemd/user/`, place your config at `~/.config/mycel/config.toml`, and run `systemctl --user enable --now mycel-runtime.service`.
- **Debian / Ubuntu VPS (`cloud-init`):** Use `deploy/cloud-init.yaml` (installs `bubblewrap`, creates a non-root `mycel` system user, verifies the static musl binary SHA-256 checksum, and starts `mycel-runtime.service`).

---

## Optional & Experimental Components

Not required for the Linux sidecar; disabled or feature-gated by default:

- **Standalone GUI Shell (`mycel-shell/`):** Pure-Rust `iced` (`tiny-skia`) Wayland/X11 client with chat streaming, live recovery banners, interactive confirmation cards, and Providers/Mesh drawers.
- **Wayland Kiosk Compositor (`mycel-compositor/`):** Thin Smithay `0.7` DRM/Pixman compositor (`--headless` or `--features drm`).
- **Void Linux (`x86_64-musl`) Reference ISOs:** Headless offline (`smoke`, with static `llama-server`) and `desktop` ISOs via `./scripts/build-iso.sh [smoke|desktop]`.
- **Collective Intelligence (`--features collective`):** Opt-in NEAR JSON-RPC / IPFS / Bittensor pattern client (off by default; strict no-coin / no-token-speculation posture).

---

## Documentation

| Document | Description |
|----------|-------------|
| [Getting Started](docs/GETTING_STARTED.md) | Step-by-step setup: sidecar, proxy, harness onboarding, spend approvals, mesh, and deployment |
| [Quick Reference](docs/QUICK_REFERENCE.md) | CLI commands, proxy headers/errors, config keys, environment variables, and build/test commands |
| [90-Day Roadmap](docs/ROADMAP_90_DAY.md) | Locked 90-day Development + GTM plan & milestones |
| [Threat Model](docs/THREAT_MODEL.md) | Trust boundaries, `bwrap` isolation, and threat mitigations |
| [Decisions (ADRs)](DECISIONS.md) | Architecture Decision Records & amendments |
| [Architecture](docs/ARCHITECTURE.md) | Overall system design |

## License

MIT — see [LICENSE](LICENSE).
