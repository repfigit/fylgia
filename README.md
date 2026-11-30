# Fylgia

**The single-binary Rust sidecar that stops coding agents from burning $100 in a runaway loop or leaking `.env` secrets — in 60 seconds, with zero infra.** ([fylgia.dev](https://fylgia.dev))

Fylgia (`fylgia`, also built with backwards-compatible `mycel` / `mycel-runtime` aliases) sits on loopback (`127.0.0.1:11435`) between your coding agents (**Pi, Claude Code, OpenCode, Codex, Hermes, Agy, Grok, Cursor Agent**, and 18+ more harnesses) and upstream providers—delivering **SAAR session-aware auto-routing**, **3-layer spend governance** (daily/monthly/per-client ceilings + runaway breakers), **multi-protocol loopback proxy** (OpenAI `/v1/chat/completions`, `/v1/responses`, and native Anthropic `/v1/messages`), **structured outbound DLP & credential brokering**, **local-first MCP memory (`fylgia-mcp`) + Agent Bus**, **sovereign multi-device CRDT sync**, **pluggable cross-OS sandboxing** (`bwrap`, macOS Seatbelt, opt-in rootless Podman/Docker), and **signed corporate policy bundles**.

> **Why "Fylgia"?** From Old Norse *fylgja* (`/ˈfɪl.ɡjɑ/`, "the follower") — the unseen companion double that watches your threshold, carries your memory, and steps in when something is about to go wrong. Quiet in the background — routing requests, capping spend, and catching leaked secrets before they leave your machine. ([fylgia.dev](https://fylgia.dev/#lore))

---

## Core Capabilities

- **Full-Fidelity Multi-Protocol Loopback Proxy (`127.0.0.1:11435`):**
  - Exposes `GET /.well-known/fylgia.json` (plus legacy `/.well-known/mycel.json`), `GET /v1/models`, `GET /metrics`, `POST /v1/chat/completions`, `POST /v1/responses`, and native Anthropic `POST /v1/messages` (JSON + SSE streaming, `Transfer-Encoding: chunked`, configurable `max_body_bytes` default 16 MiB).
  - Supports virtual model aliases `auto` / `fylgia/auto`, `fylgia/local`, `fylgia/peer-local`, `fylgia/cheap`, and `fylgia/frontier` (plus legacy `mycel/*` aliases).
  - Lossless passthrough for `tools`, `tool_calls`, `tool_call_id`, multimodal payloads, and provider prompt-cache headers (`cache_control`, `cache_read_input_tokens`), with bidirectional cross-protocol SSE translation when routed tiers differ.
  - Transparent governance & routing headers (`X-Mycel-Tier`, `X-Mycel-Budget-State`, `X-Mycel-Spend-Today-Usd`, `X-Mycel-Downshifted`, `X-Mycel-Dlp-Hits`, `X-Fylgia-Phase`, `X-Fylgia-Continuity-Lock`, `X-Fylgia-Escalated`) and fail-fast **HTTP `402`** (never `429`) on runaway/approval pauses.
- **5-Layer SAAR Auto-Router & Automatic Failover (`src/ai/saar.rs`):**
  - Hard continuity locks across active tool-call loops and non-portable provider state (`thinking`, `reasoning_content`, `previous_response_id`), `<3ms` coding-phase detection (`plan`, `debug`, `implement`, `test`, `refactor`, `document`, `small_edit`), prefix-cache-aware switch pricing, verification-driven tier escalation on failing tool outputs, local sovereign EWMA bandit scoring (zero cloud telemetry), and automatic cross-provider failover on `404`/`429`/`5xx` with zero-cost rollback on failed calls.
- **3-Layer Spend Governance, Monthly/Per-Client Ceilings & Audit:**
  1. **Runaway / Loop Breaker:** Rolling 5-minute burn velocity (`runaway_velocity_usd_5m`) and repeated identical-failure breaker (`runaway_max_repeat_failures`).
  2. **Soft Daily Pacing & Monthly Ceilings:** Gently tightens Frontier eligibility at `75–100%` (`Conserve`), prompts above daily target, and fails closed to local-only on monthly (`monthly_budget_usd`) or per-client hard ceilings.
  3. **Durable Audit & Telemetry:** Append-only `0600` redacted JSONL audit log, Prometheus text exposition (`GET /metrics`), and optional disabled-by-default OTLP/HTTP JSON export.
- **Structured Outbound DLP & Credential Brokering:**
  - Regex + Shannon entropy secret detectors (provider keys, PEM blocks, JWTs, high-entropy `.env` assignments) with zero false positives on ordinary coding prose.
  - Configurable per-client `DlpAction`: `redact` (reversible per-request in-memory placeholders), `local_only`, or `block`.
  - Host-side scoped client tokens (`[proxy.clients.<id>]` or `[[proxy.clients]]`) so harnesses never hold raw upstream provider API keys.
- **45+ Providers + Local GPU Priority Queue + Optional `PeerLocal` Tier:**
  - Built-in support for **Venice.ai**, **OpenRouter**, **Anthropic**, **OpenAI**, **Google Gemini / Vertex**, **Amazon Bedrock**, **Azure**, **DeepSeek**, **Groq**, **Cerebras**, **xAI**, **Mistral**, **Fireworks**, **Together**, **NVIDIA NIM**, **Cloudflare**, **MiniMax**, **Moonshot/Kimi**, local **Ollama** / **LM Studio** / **`llama-server`** / **omlx**, and optional **`PeerLocal`** (`mesh-llm` / trusted Tailscale/WG GPU host).
  - `LocalGpuQueue` (`Interactive > Normal > Background`) ensures interactive harness sessions preempt unattended background/cron jobs.
- **Local-First MCP Memory Gateway (`fylgia-mcp`) & Cross-Agent Bus:**
  - Pure-Rust `MemoryService` (`0600` JSONL + Okapi BM25 search, project/workspace/global scoping, automatic DLP redaction on write) exposed via both `fylgia mcp-server` (local stdio MCP with `fylgia_*` introspection tools) and `fylgia memory` CLI parity.
  - Local `AgentBus` + Blackboard (`register`, `send` with DLP, `read_inbox`, TTL advisory `workspace_lock`), lightweight ACP JSON-RPC delegation router, and optional Herdr adapter (`HERDR_ENV=1`).
- **Pluggable Cross-OS Sandboxing & Native Service Installer:**
  - `SandboxBackend`: Linux `bwrap` (fail-closed default), macOS `sandbox-exec` Seatbelt, and opt-in rootless `podman`/`docker` exec-driver (never mounting `docker.sock`).
  - `fylgia service install|uninstall|status` for `systemd --user` (`fylgia.service`), `runit`, `launchd` (`dev.fylgia.runtime.plist`), and Windows Task Scheduler, plus optional `docker/Dockerfile.sidecar`.
- **Sovereign Same-User Multi-Device Coordination (Personal Data Sovereignty):**
  - Zero mandatory cloud; E2E-encrypted (`x25519` + `ChaCha20-Poly1305` with XEd25519 origin signatures and AEAD AAD binding) CRDT fleet spend G-Counters, `DeviceLocal`-by-default `MemoryService` LWW replication with persistent tombstones and send+receive DLP, SSRF-proof authenticated `InferenceLease` (`PeerLocal`), opt-in Nostr identity & encrypted mailbox (`relays = []` by default), plus `fylgia mesh revoke`, `fylgia export`, and `fylgia nuke`.
- **Corporate / Team Control Plane Primitives:**
  - Signed org policy bundles (`fylgia policy verify`) with monotonic floor enforcement (local users can tighten limits, never loosen org ceilings or DLP).
  - Optional central upstream Fylgia Gateway client (`OidcTokenFile` live reload, org/team/user headers, non-blocking redacted `AuditShipper`).

---

## 60-Second Quick Start

### 1. Install or Build

#### One-Line Install (Linux & macOS)

```sh
curl -fsSL https://fylgia.dev/install.sh | sh
```

- Verifies the release tarball SHA-256 checksum before installing to `~/.local/bin/fylgia` (override with `FYLGIA_INSTALL_DIR` or `FYLGIA_VERSION`; preview with `--dry-run`).
- Prebuilt tarballs are also on [GitHub Releases](https://github.com/repfigit/fylgia/releases) (`x86_64`/`aarch64` static `musl` for Linux, `aarch64`/`x86_64` for macOS) and [fylgia.dev](https://fylgia.dev).

#### Build from Source

Requires the Rust toolchain (and `bubblewrap` on Linux for sandboxed execution: `sudo apt install bubblewrap` or `sudo xbps-install bubblewrap`). Optional local inference: **Ollama** (`ollama pull qwen3:8b`) or **`llama-server`** on `127.0.0.1:8080`.

```bash
git clone https://github.com/repfigit/fylgia.git
cd fylgia/fylgia-runtime

# Build `fylgia` (zero Python/Node runtime required)
cargo build --release --bin fylgia
export PATH="$PWD/target/release:$PATH"
```

### 2. Zero-Config Onboarding (`fylgia up` & `fylgia wire`)

Export whichever provider key(s) you already have (or let `fylgia up` detect local Ollama/LM Studio/llama.cpp models and prompt interactively), then run `fylgia up` and `fylgia wire`:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."         # or VENICE_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, DEEPSEEK_API_KEY, OPENROUTER_API_KEY, GROQ_API_KEY, ...
export FYLGIA_PROXY_API_KEY="pick-a-local-secret"

# 1) Scans env + local LLM servers and generates ~/.config/fylgia/config.toml & proxy.token (0600)
#    with loopback proxy (127.0.0.1:11435), $5.00/day soft target, and DLP redact enabled:
fylgia up

# 2) Auto-survey all 26 supported coding harnesses (pi, claude-code, opencode, codex, hermes, agy, grok, cursor-agent, omp, kilo, gemini, copilot, devin, droid, kimi, qwen, kiro, amp, goose, cline, ...)
#    and wire both their LLM provider and `fylgia mcp-server` (with .fylgia.bak backups):
fylgia wire
```

Preview without writing anything using `fylgia up --dry-run` and `fylgia wire --dry-run` (or customize with `--port`, `--daily-target`, `--config`, `--install-service`). Existing configs are never overwritten without confirmation.

### 3. Start the Sidecar & Connect Manually (`fylgia init`)

```bash
# 1) Start the daemon
fylgia serve --daemon --config ~/.config/fylgia/config.toml

# 2) Or print ready-to-paste setup for a specific coding agent:
fylgia init --harness claude-code   # also: codex, pi, opencode, hermes, openclaw, cline, goose
```

For example:
- **Claude Code:** `fylgia init --harness claude-code` exports `ANTHROPIC_BASE_URL=http://127.0.0.1:11435` and `ANTHROPIC_API_KEY=$FYLGIA_PROXY_API_KEY`.
- **Codex:** `fylgia init --harness codex` exports `OPENAI_BASE_URL=http://127.0.0.1:11435/v1` and `OPENAI_API_KEY=$FYLGIA_PROXY_API_KEY`.
- **Pi / OpenCode / Hermes / OpenClaw / Cline / Goose:** `fylgia init --harness pi|opencode|...` prints the exact drop-in config block.

### 4. Monitor Spend, Handle Approvals & Use Local Memory

```bash
# Runtime status, configured providers, and spend report
fylgia status
fylgia providers
fylgia report

# When a soft target or runaway breaker pauses a request (HTTP 402 with approval_id):
fylgia approve-spend <approval-id> bump --usd 5.0
fylgia approve-spend <approval-id> cheap
fylgia approve-spend <approval-id> local
fylgia approve-spend <approval-id> deny

# Local-first MCP memory & native service installer
fylgia memory add "Use bwrap on Linux" --scope global --tags sandbox
fylgia memory search "bwrap"
fylgia mcp-server                              # local stdio MCP gateway (`fylgia-mcp`)
fylgia service install --dry-run
fylgia chat
```

*(Need per-client hard ceilings or unattended cron keys? Add `[[proxy.clients]]` entries with `mode = "unattended"` and `hard_ceiling_daily_usd = 2.0` in `~/.config/fylgia/config.toml`.)*

### 5. Deploy as a Non-Root Service

- **Desktop / Workstation (`systemd --user` or `launchd`):** Run `fylgia service install` to generate and enable `~/.config/systemd/user/fylgia.service` (or `~/Library/LaunchAgents/dev.fylgia.runtime.plist` on macOS).
- **Debian / Ubuntu VPS (`cloud-init`):** Use `deploy/cloud-init.yaml` (installs `bubblewrap`, creates a non-root system user, verifies the static musl binary SHA-256 checksum, and starts the sidecar service).

---

## Optional & Experimental Components

Not required for the Linux sidecar; disabled or feature-gated by default:

- **Standalone GUI Shell (`fylgia-shell/`):** Pure-Rust `iced` (`tiny-skia`) Wayland/X11 client with chat streaming, live recovery banners, interactive confirmation cards, and Providers/Mesh drawers.
- **Wayland Kiosk Compositor (`fylgia-compositor/`):** Thin Smithay `0.7` DRM/Pixman compositor (`--headless` or `--features drm`).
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
