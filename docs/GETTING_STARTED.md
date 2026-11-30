# Getting Started with Fylgia

> Site: [fylgia.dev](https://fylgia.dev) · GitHub Releases: [v0.1.0](https://github.com/repfigit/fylgia/releases)

This guide covers installing `fylgia` (`fylgia-runtime`), configuring local and cloud inference providers, auto-wiring AI coding harnesses to the loopback governance proxy + MCP gateway, handling spend and execution approvals, syncing across devices, and deploying as a non-root service.

---

## 1. Prerequisites & Fast Install

### One-Line Install (Linux & macOS — zero Rust or Python required)

```sh
curl -fsSL https://fylgia.dev/install.sh | sh
fylgia up
fylgia wire
```

### Optional Host Dependencies
- **`bubblewrap` (`bwrap`)** on Linux — required for sandboxed code execution:
  ```bash
  sudo apt-get install -y bubblewrap   # Debian / Ubuntu
  # sudo xbps-install -y bubblewrap    # Void Linux
  ```
- **Rust toolchain** — only needed if building from source
- **Optional local LLM server:** **Ollama** (`ollama pull qwen3:8b`), **LM Studio**, **`llama-server`**, or **`omlx`** (auto-discovered by `fylgia up`)

---

## 2. Build & Verify

```bash
git clone https://github.com/repfigit/fylgia.git
cd fylgia/fylgia-runtime

# Build the default slim sidecar (excludes experimental collective feature)
cargo build --release --bin fylgia

# Verify unit & sandbox tests
cargo test --bin fylgia
```

*(To also compile optional experimental features: `cargo build --release --all-features`.)*

---

## 3. Configure Providers & Spend Governance

Copy `config/config.toml` to `~/.config/fylgia/config.toml` (or run `fylgia up` to generate one automatically). `MycelConfig` validates unknown keys strictly so typos are caught immediately.

### Local Inference (`auto`, `llama-cpp`, or `ollama`)

```toml
[ai]
local_backend = "auto"                    # probes llama-cpp first, then Ollama
local_enabled = true
local_model = "qwen3:8b"
local_url = "http://localhost:11434"
llama_cpp_url = "http://127.0.0.1:8080/v1"
```

### Cloud Providers (45+ Built-in + Custom Endpoints)

Set `cloud_enabled = true` and export the API key for whichever provider(s) you use. Mycel auto-detects configured providers or lets you pin one via `cloud_provider` / `MYCEL_CLOUD_PROVIDER`:

```bash
export VENICE_API_KEY="..."        # Venice.ai (https://api.venice.ai/api/v1)
export DEEPSEEK_API_KEY="..."      # DeepSeek
export GROQ_API_KEY="..."          # Groq
export ANTHROPIC_API_KEY="..."     # Anthropic
export OPENAI_API_KEY="..."        # OpenAI
export GEMINI_API_KEY="..."        # Google Gemini
export OPENROUTER_API_KEY="..."    # OpenRouter
# Also supports: AWS Bedrock (AWS_BEARER_TOKEN_BEDROCK or SigV4), Azure, Vertex AI,
# Cerebras, xAI, Mistral, Fireworks, Together, NVIDIA NIM, Cloudflare, MiniMax, Moonshot/Kimi, etc.
```

You can also add any OpenAI/Anthropic/Google-compatible server (vLLM, LM Studio, SGLang, remote GPU box) in `config.toml`:

```toml
[providers.my-gpu-box]
api = "openai-completions"
base_url = "http://10.0.0.5:8000/v1"
default_model = "Qwen/Qwen2.5-72B-Instruct"
requires_auth = false
```

### 3-Tier Routing & 3-Layer Spend Governance

```toml
[router]
local_ctx_safe_tokens = 3000
soft_target_daily_usd = 5.0          # interactive pacing target (0.0 disables)
conserve_threshold_pct = 75          # silently tighten Frontier at 75–100%
single_call_confirm_usd = 0.75       # prompt before an unusually expensive single call
runaway_velocity_usd_5m = 2.50       # 5-minute burn-rate circuit breaker
runaway_max_repeat_failures = 4      # consecutive identical-failure loop breaker
cloud_budget_daily_usd = 0.0         # optional global hard ceiling (0.0 = unlimited)
cheap_provider = "deepseek"          # optional tier overrides (empty = auto)
cheap_model = "deepseek-chat"
frontier_provider = "venice"
frontier_model = "claude-sonnet-5-5"
```

Sensitive prompts (private keys, API tokens, passwords, PII, `~/.ssh`, `.env`) always stay strictly **`LocalOnly`**—if no local backend is available, Mycel refuses the request rather than leaking it to the cloud.

---

## 4. Start the Daemon & Use the CLI

### Development Mode

```bash
# Terminal 1 — daemon mode (writes /tmp/mycel-dev.sock and 0600 /tmp/mycel-dev.token)
./fylgia-runtime/target/release/fylgia serve --dev --daemon --config config/config.toml
```

```bash
# Terminal 2 — CLI automatically reads /tmp/mycel-dev.token (no manual token copy needed)
./fylgia-runtime/target/release/fylgia status
./fylgia-runtime/target/release/fylgia providers
./fylgia-runtime/target/release/fylgia provider venice llama-3.3-70b
./fylgia-runtime/target/release/fylgia chat
```

For an interactive local prompt without daemon mode:

```bash
./fylgia-runtime/target/release/fylgia serve --dev --verbose
```

---

## 5. Connect Agent Harnesses via the Loopback Proxy

Mycel includes an authenticated loopback (`127.0.0.1`) OpenAI-compatible HTTP proxy so existing coding and always-on agent harnesses get 3-tier routing, runaway-loop protection, and spend tracking without modifying the harness.

### 1. Enable `[proxy]` in `config.toml`

Define separate client keys for **interactive** sessions (soft pacing + approval overrides) and **unattended** cron/background bots (strict fail-closed daily ceiling):

```toml
[proxy]
enabled = true
listen_addr = "127.0.0.1:11435"
allow_non_loopback = false

[[proxy.clients]]
name = "opencode-laptop"
key_env = "MYCEL_PROXY_API_KEY"
mode = "interactive"

[[proxy.clients]]
name = "hermes-cron"
key_env = "MYCEL_CRON_PROXY_KEY"
mode = "unattended"
hard_ceiling_daily_usd = 2.0
```

### 2. Generate Your Harness Config Snippet

```bash
export MYCEL_PROXY_API_KEY="choose-a-strong-local-secret"

python3 tools/mycel-cli.py init --harness opencode
python3 tools/mycel-cli.py init --harness hermes
python3 tools/mycel-cli.py init --harness pi
python3 tools/mycel-cli.py init --harness openclaw
python3 tools/mycel-cli.py init --harness cline
python3 tools/mycel-cli.py init --harness goose
```

Virtual model names exposed on `GET http://127.0.0.1:11435/v1/models`:
- `mycel/auto` (or `auto`) — automatic 3-tier routing
- `mycel/local` — force local inference only
- `mycel/cheap` — force cheap tier
- `mycel/frontier` — request frontier tier (subject to pacing/runaway rules)

Every admitted response includes transparent headers:
- `X-Mycel-Tier` (`local`, `cheap`, `frontier`)
- `X-Mycel-Budget-State` (`normal`, `conserve`, `over_target`)
- `X-Mycel-Spend-Today-Usd`
- `X-Mycel-Downshifted` (`true` / `false`)

### 3. Handling Runaway Breakers & Spend Approvals

When a runaway velocity/loop breaker trips or an interactive session crosses its soft target on a Frontier call, the proxy **fails fast with HTTP `402 Payment Required`** (not `429`, so harness SDKs do not amplify retry loops) and returns an `approval_id`:

```bash
# Inspect today's spend, tier savings, velocity, and pending approvals
python3 tools/mycel-cli.py report

# Approve a session-scoped +$5 bump, downshift, or deny:
python3 tools/mycel-cli.py approve-spend <approval_id> bump --usd 5.0
python3 tools/mycel-cli.py approve-spend <approval_id> cheap
python3 tools/mycel-cli.py approve-spend <approval_id> local
python3 tools/mycel-cli.py approve-spend <approval_id> deny
```

Then retry the prompt in your harness. Spend grants are strictly typed and isolated from code-execution confirmations.

---

## 6. Sandboxed Code Execution & Recovery

Generated shell/Python/JavaScript code runs inside `bubblewrap` (`[sandbox] mode = "bwrap"`):
- Read-only root filesystem, private `/tmp` and `/run`, no network (`allow_network = false`), credential directories (`~/.ssh`, `~/.aws`, `~/.config/gh`, etc.) masked, dropped capabilities, and CPU/memory/process/timeout limits.
- Risky patterns require explicit single-use confirmation (`ConfirmationRequired` / `ConfirmAction`).
- `[recovery]` deterministically classifies failures (`timeout`, `signaled`, `missing_command`, `exit_non_zero`, `sandbox_unavailable`) and aborts on hazards; opt-in verified repair (`auto_repair = false` default) only runs inside a networkless, read-only `bwrap` sandbox.

---

## 7. Personal Device Mesh Sync (Optional)

Enable `[mesh] enabled = true` to sync user-defined commands (and optionally conversation history via `sync_ai_context = true`) across your own devices over Tailscale/LAN direct TCP, or opt-in kernel WireGuard (`mycel0`) with STUN + authenticated zero-knowledge relay:

```bash
python3 tools/mycel-cli.py mesh status
python3 tools/mycel-cli.py mesh add-device       # prints mycel-pair-v1:... pairing code
python3 tools/mycel-cli.py mesh join             # pair on the second device
python3 tools/mycel-cli.py mesh sync             # trigger catch-up sync
```

---

## 8. Production Deployment

### Workstation (`systemd --user`, Non-Root)

```bash
sudo install -m 0755 fylgia-runtime/target/release/fylgia /usr/local/bin/fylgia
mkdir -p ~/.config/fylgia ~/.config/systemd/user
cp config/config.toml ~/.config/fylgia/config.toml
fylgia service install
```

The user unit places the socket at `$XDG_RUNTIME_DIR/fylgia/runtime.sock` (fallback: `$XDG_RUNTIME_DIR/mycel/runtime.sock`).

### Debian / Ubuntu VPS (`cloud-init`)

Pass `deploy/cloud-init.yaml` as user-data when creating a Debian/Ubuntu VM on Hetzner, DigitalOcean, Vultr, or Proxmox. It installs `bubblewrap`, creates a dedicated non-root `fylgia` system user, verifies the static musl release binary via `sha256sum -c`, enables the loopback proxy on `127.0.0.1:11435`, and starts `fylgia.service`.

---

## 9. Optional & Experimental Features

- **GUI Shell (`fylgia-shell/`):**
  ```bash
  cd fylgia-shell && cargo run -- --socket /tmp/mycel-dev.sock
  ```
- **Void Linux (`x86_64-musl`) Reference ISOs:**
  ```bash
  ./scripts/build-iso.sh smoke     # headless musl ISO with static llama-server
  ./scripts/build-iso.sh desktop   # adds Smithay fylgia-compositor + fylgia-shell
  python3 scripts/smoke-test-iso.py
  ```
- **Collective (`--all-features`):** Compile with `cargo build --release --all-features` and explicitly enable `[collective] enabled = true` in `config.toml`.
