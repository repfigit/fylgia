# Mycel

**A distro-agnostic Linux AI agent governance & cost-routing sidecar.**

Mycel (`mycel-runtime`) is a single-binary Rust daemon that sits between your AI agent harnesses (**OpenCode, Hermes Agent, Pi, OpenClaw, Cline, Goose**, and custom clients) and your Linux host—providing **3-layer spend governance**, **3-tier routing** (`Local -> Cheap -> Frontier`) across **45+ inference providers**, **fail-closed `bubblewrap` sandboxing**, and **structured approvals** over an authenticated local Unix socket.

---

## Core Capabilities

- **3-Layer Spend Governance & Runaway Protection:**
  1. **Runaway / Loop Breaker:** Rolling 5-minute burn velocity limit (`runaway_velocity_usd_5m`) and repeated identical-failure breaker (`runaway_max_repeat_failures`) stop stuck agent loops automatically.
  2. **Soft Daily Pacing (Interactive Default):** Gently tightens Frontier eligibility at `75–100%` of your daily target (`Conserve` mode) and prompts for a typed session bump or tier downshift above target—without bricking a live coding session.
  3. **Hard Ceiling (Unattended Clients):** Per-client proxy keys declared `mode = "unattended"` enforce a strict fail-closed daily USD ceiling with pre-flight atomic reservation across streaming and concurrent calls.
- **Authenticated Loopback OpenAI Proxy (`127.0.0.1:11435/v1`):**
  - Exposes `GET /v1/models` and `POST /v1/chat/completions` (JSON + SSE streaming) with transparent `X-Mycel-Tier`, `X-Mycel-Budget-State`, `X-Mycel-Spend-Today-Usd`, and `X-Mycel-Downshifted` headers.
  - Fails fast with **HTTP `402`** (never `429`, preventing SDK auto-retry storms) when runaway protection or approval triggers.
- **45+ Providers + Offline Local Inference:**
  - Built-in support for **Venice.ai**, **OpenRouter**, **Anthropic**, **OpenAI**, **Google Gemini / Vertex**, **Amazon Bedrock**, **Azure**, **DeepSeek**, **Groq**, **Cerebras**, **xAI**, **Mistral**, **Fireworks**, **Together**, **NVIDIA NIM**, **Cloudflare**, **MiniMax**, **Moonshot/Kimi**, plus local **Ollama** and native **`llama-server` (`llama-cpp`)**.
  - Sensitive prompts stay strictly **`LocalOnly`** (zero off-host spillover).
- **Fail-Closed `bubblewrap` Sandbox & Verified Recovery:**
  - Generated code executes inside isolated Linux namespaces (`--ro-bind / /`, `--unshare-all`, `--disable-userns`, `--cap-drop ALL`, masked credential dirs, `RLIMIT_NPROC`, memory/CPU/wall-clock limits). If `bwrap` is missing, execution is refused.
  - Pure-Rust failure classifier + opt-in 3-tier verified repair (`[recovery] auto_repair = false` by default).
- **Authenticated Local IPC & Device Sync:**
  - Unix socket (`$XDG_RUNTIME_DIR/mycel/runtime.sock`, `0700` dir, `0600` socket) with atomic `0600` `<socket_stem>.token` auto-discovery, push `Subscribe` event streaming, and separate `ConfirmationStore` (execution) vs. `SpendApprovalStore` (budget) approvals.
  - Transport-agnostic personal device sync (Tailscale/LAN direct TCP; opt-in kernel WireGuard `mycel0` + STUN + authenticated zero-knowledge relay).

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

# Build the slim sidecar (default excludes experimental wine/collective)
cargo build --release

# Run tests (261 default / 286 with --all-features)
cargo test

# Start in development daemon mode (socket: /tmp/mycel-dev.sock, token: /tmp/mycel-dev.token)
./target/release/mycel-runtime --dev --daemon --config ../config/config.toml
```

In a second terminal, use the CLI (auto-reads `/tmp/mycel-dev.token`):

```bash
python3 tools/mycel-cli.py status
python3 tools/mycel-cli.py providers
python3 tools/mycel-cli.py report
python3 tools/mycel-cli.py chat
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
- **Wine Integration (`--features wine`):** Sandboxed per-app `WINEPREFIX` runner (off by default).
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
