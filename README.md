# Mycel

**A cross-OS AI agent governance, memory, and cost-routing sidecar.**

Mycel (`mycel-runtime`) is a single-binary Rust daemon + CLI that sits between your AI agent harnesses (**OpenCode, Hermes Agent, Pi, OpenClaw, Cline, Goose, Claude Code**, and custom clients) and your host—providing **3-layer spend governance** (daily, monthly, per-client, runaway breakers), **multi-protocol loopback proxy** (OpenAI `/v1/chat/completions`, `/v1/responses`, and Anthropic `/v1/messages`), **structured outbound DLP & credential brokering**, **local-first MCP memory + Agent Bus**, **pluggable cross-OS sandboxing** (`bwrap`, macOS Seatbelt, opt-in rootless Podman/Docker), and **signed corporate policy bundles**.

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

## Quick Start

### 1. Prerequisites
- Linux with `bubblewrap` (`sudo apt install bubblewrap` or `sudo xbps-install bubblewrap`)
- Rust toolchain (to build from source) and Python 3.10+ (for `tools/mycel-cli.py`)
- Optional local model server: **Ollama** (`ollama pull qwen3:8b`) or **`llama-server`** on `127.0.0.1:8080`

### 2. Build & Run

```bash
git clone https://github.com/repfigit/mycel-os.git
cd mycel-os/mycel-runtime

# Build the slim sidecar (default excludes experimental collective)
cargo build --release

# Run tests (353 default / 368 with --all-features)
cargo test

# Start in development daemon mode (socket: /tmp/mycel-dev.sock, token: /tmp/mycel-dev.token)
./target/release/mycel-runtime serve --dev --daemon --config ../config/config.toml
```

In a second terminal, use the built-in Rust CLI (zero Python dependency; auto-reads `/tmp/mycel-dev.token`):

```bash
./target/release/mycel-runtime status
./target/release/mycel-runtime providers
./target/release/mycel-runtime report
./target/release/mycel-runtime memory add "Use bwrap on Linux" --scope global --tags sandbox
./target/release/mycel-runtime memory search "bwrap"
./target/release/mycel-runtime mcp-server       # local stdio MCP memory gateway
./target/release/mycel-runtime service install --dry-run
./target/release/mycel-runtime chat
```

### 3. Connect Your Agent Harness to the Loopback Proxy

Add a proxy client to your `config.toml`:

```toml
[ai]
cloud_enabled = true

[router]
soft_target_daily_usd = 5.0
conserve_threshold_pct = 75
single_call_confirm_usd = 0.75
runaway_velocity_usd_5m = 2.50
runaway_max_repeat_failures = 4

[proxy]
enabled = true
listen_addr = "127.0.0.1:11435"

[[proxy.clients]]
name = "laptop-coding"
key_env = "MYCEL_PROXY_API_KEY"
mode = "interactive"

[[proxy.clients]]
name = "nightly-cron"
key_env = "MYCEL_CRON_PROXY_KEY"
mode = "unattended"
hard_ceiling_daily_usd = 2.0
```

Export your provider key(s) and proxy key, then print the exact harness config snippet:

```bash
export VENICE_API_KEY="your-venice-key"       # or DEEPSEEK_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY, ...
export MYCEL_PROXY_API_KEY="pick-a-local-secret"

# Print ready-to-paste config for your harness:
python3 tools/mycel-cli.py init --harness opencode   # also: hermes, pi, openclaw, cline, goose
```

### 4. Monitor Spend & Handle Approvals

```bash
# View today's spend, per-tier breakdown, estimated savings, and pending approvals
python3 tools/mycel-cli.py report

# When a soft target or runaway breaker pauses a request (HTTP 402 with approval_id):
python3 tools/mycel-cli.py approve-spend <approval-id> bump --usd 5.0
python3 tools/mycel-cli.py approve-spend <approval-id> cheap
python3 tools/mycel-cli.py approve-spend <approval-id> local
python3 tools/mycel-cli.py approve-spend <approval-id> deny
```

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
