# Fylgia Quick Reference

> Site: [fylgia.dev](https://fylgia.dev) · Primary binary: `fylgia` (legacy aliases: `mycel`, `mycel-runtime`)

## Run the Sidecar (TL;DR)

```bash
# 1. One-line install (Linux x86_64/aarch64 musl & macOS arm64/x86_64, SHA-256 verified)
curl -fsSL https://fylgia.dev/install.sh | sh

# 2. Zero-config onboarding & 26-harness auto-wiring
fylgia up
fylgia wire

# 3. Talk to it via the built-in Rust CLI (token is auto-discovered, zero Python required)
fylgia status
fylgia providers
fylgia report
fylgia memory search "query"
fylgia chat
```

---

## Runtime CLI Flags (`fylgia`)

| Flag | Effect |
|------|--------|
| `--config <path>` | Config TOML path (default: `/etc/fylgia/config.toml`, falling back to `~/.config/fylgia/config.toml` / `/etc/mycel/config.toml`) |
| `--dev` | Unprivileged dev paths, socket at `/tmp/mycel-dev.sock` |
| `--daemon` | Background daemon mode (no interactive stdin prompt) |
| `--verbose` | Enable debug logging (`tracing`) |
| `--no-local-llm` | Skip local LLM probe (cloud-only mode) |
| `--no-collective` | Disable collective subsystem even if compiled with `--features collective` |

---

## Config, Sockets, Endpoints & Auth

| Surface | Default Location | Authentication |
|---------|------------------|----------------|
| User config & secrets | `~/.config/fylgia/{config.toml,proxy.token,env}` (fallback: `~/.config/mycel/`) | `0600` file permissions |
| Discovery manifest | `GET http://127.0.0.1:11435/.well-known/fylgia.json` (alias: `/.well-known/mycel.json`) | Loopback-only, no secrets |
| IPC socket (dev) | `/tmp/mycel-dev.sock` | Auto-read from `/tmp/mycel-dev.token` (`0600`) |
| IPC socket (user service) | `$XDG_RUNTIME_DIR/fylgia/runtime.sock` (fallback: `$XDG_RUNTIME_DIR/mycel/runtime.sock`) | Auto-read from `<socket_stem>.token` (`0600`) |
| IPC socket (system/ISO) | `/run/fylgia/runtime.sock` (legacy: `/run/mycel/runtime.sock`) | Auto-read from `<socket_stem>.token` (`0600`) |
| Loopback LLM Proxy | `http://127.0.0.1:11435/v1` | `Authorization: Bearer <client-key>` (`[[proxy.clients]]`) |
| Local `llama-server` | `http://127.0.0.1:8080/v1` | Localhost only |
| Local Ollama | `http://localhost:11434` | Localhost only |

---

## `fylgia` CLI Commands

### Onboarding, Harness Wiring & Core
```bash
fylgia up [--port 11435] [--daily-target 5.0] [--install-service] [--dry-run]
fylgia wire [--only pi,claude-code,opencode,codex,hermes,agy,grok,cursor-agent,...] [--dry-run] [-y]
fylgia chat                        # interactive chat (streaming)
fylgia run "list files in /tmp"    # single query
fylgia run "@local hello"          # force local tier
fylgia run "@cloud summarize this" # force cloud tier
fylgia status                      # runtime status, model, spend
```

### Providers & Models
```bash
fylgia providers                        # list all 45+ providers & config state
fylgia provider venice llama-3.3-70b    # switch active cloud provider/model
fylgia provider anthropic claude-sonnet-4-6
```

### Spend Governance & Harness Proxy Setup
```bash
fylgia report                                      # daily/monthly spend, tier breakdown, savings, pending approvals
fylgia approve-spend <id> bump --usd 5.0           # grant session-scoped +$5 allowance
fylgia approve-spend <id> cheap                    # run on cheap tier
fylgia approve-spend <id> local                    # run locally
fylgia approve-spend <id> deny                     # deny pending spend request
fylgia init --harness opencode                     # print proxy setup (claude-code|codex|opencode|hermes|pi|openclaw|cline|goose)
```

### Sovereign Mesh Sync, Revocation, Export & Nuke
```bash
fylgia mesh status             # device ID, transport, peers, public endpoint, relay state
fylgia mesh add-device         # generate pairing code
fylgia mesh join               # pair using a pairing code
fylgia mesh pair <id>          # add a trusted peer directly
fylgia mesh sync               # trigger catch-up sync
fylgia mesh revoke <device_id> # revoke lost/compromised peer (persisted to 0600 revoked_peers.json)
fylgia export <path>           # ChaCha20-Poly1305 encrypted sovereign backup archive (0600)
fylgia nuke --confirm [--dry-run] # overwrite & wipe local keys, journals, spend, and peer state
```

### Memory Gateway (`fylgia-mcp`), Service & Policy CLI
```bash
fylgia memory add "note" --scope project:fylgia --tags arch
fylgia memory search "note" [--scope ...] [--limit 5] [--json]
fylgia memory list|get <id>|forget <id>|stats [--json]
fylgia mcp-server [--store <path>]                              # local stdio MCP gateway (`fylgia-mcp`)
fylgia service install|uninstall|status [--manager auto|systemd|runit|launchd|windows] [--dry-run]
fylgia policy verify <bundle.json> --key <hex_or_file> [--json] # verify signed org policy bundle
```

### Optional Features (`--all-features`)
```bash
fylgia collective status|patterns|share
```

---

## Loopback Proxy HTTP Reference (`127.0.0.1:11435`)

- **Endpoints:** `GET /.well-known/fylgia.json` (alias `/.well-known/mycel.json`), `GET /v1/models`, `GET /metrics`, `POST /v1/chat/completions`, `POST /v1/responses`, `POST /v1/messages` (Anthropic) — JSON and SSE streaming, `Transfer-Encoding: chunked`, configurable `max_body_bytes` (default 16 MiB)
- **Virtual model aliases:** `auto` / `fylgia/auto`, `fylgia/local`, `fylgia/peer-local`, `fylgia/cheap`, `fylgia/frontier` (plus legacy `mycel/*` aliases)
- **Response headers:**
  - `X-Mycel-Tier`: `local` | `peer_local` | `cheap` | `frontier`
  - `X-Mycel-Budget-State`: `normal` | `conserve` | `over_target`
  - `X-Mycel-Spend-Today-Usd`: settled + in-flight USD today
  - `X-Mycel-Downshifted`: `true` | `false`
  - `X-Mycel-Dlp-Hits`: count of structured DLP detections/redactions (when > 0)
  - `X-Fylgia-Phase`: detected coding phase (`plan` | `debug` | `implement` | `test` | `refactor` | `document` | `small_edit` | `general`)
  - `X-Fylgia-Continuity-Lock`: active SAAR lock (`none` | `active_tool_loop` | `non_portable_provider_state` | `warm_cache_hysteresis`)
  - `X-Fylgia-Escalated`: `true` | `false` (verification-driven tier escalation on tool failure)
- **Governance status codes (fail-fast, never `429`):**
  - `401` — missing/invalid proxy client bearer key
  - `402` — `approval_required`, `runaway_paused`, or `budget_exceeded` (includes `approval_id` and `fylgia approve-spend <id>`)

---

## Key Environment Variables

| Variable | Purpose |
|----------|---------|
| `FYLGIA_PROXY_API_KEY` | Primary bearer token for proxy clients (fallback: `MYCEL_PROXY_API_KEY`) |
| `FYLGIA_SOCKET` | Override IPC Unix socket path (fallback: `MYCEL_SOCKET`) |
| `FYLGIA_TOKEN_FILE` | Override IPC token file path (fallback: `MYCEL_TOKEN_FILE`) |
| `FYLGIA_AUTH_TOKEN` | Explicit IPC bearer token override (fallback: `MYCEL_AUTH_TOKEN`) |
| `FYLGIA_MEMORY_PATH` | Override memory JSONL store path (fallback: `MYCEL_MEMORY_PATH`) |
| `FYLGIA_CONFIG` | Override config TOML path for MCP introspection (fallback: `MYCEL_CONFIG`) |
| `FYLGIA_LOCAL_BACKEND` | `auto`, `ollama`, or `llama-cpp` (fallback: `MYCEL_LOCAL_BACKEND`) |
| `FYLGIA_LOCAL_MODEL` | Override local model name (fallback: `MYCEL_LOCAL_MODEL`) |
| `OLLAMA_URL` / `FYLGIA_LLAMA_CPP_URL` | Override local server URLs (fallback: `MYCEL_LLAMA_CPP_URL`) |
| `FYLGIA_CLOUD_PROVIDER` / `FYLGIA_CLOUD_MODEL` | Pin active cloud provider & model (fallback: `MYCEL_CLOUD_*`) |
| `FYLGIA_PREFER_CLOUD` | Set to `1` to prefer cloud when enabled (fallback: `MYCEL_PREFER_CLOUD`) |
| `VENICE_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, ... | Provider credentials (45+ built-in providers) |

---

## Build, Lint & Test Commands

```bash
# fylgia-runtime (builds `fylgia` + legacy `mycel` / `mycel-runtime`)
cd fylgia-runtime
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo clippy --all-features --all-targets -- -D warnings
cargo test --bin fylgia
cargo test --bin fylgia --all-features

# fylgia-shell (standalone GUI client)
cd ../fylgia-shell
cargo fmt --all -- --check && cargo clippy --all-targets -- -D warnings && cargo test

# fylgia-compositor (Smithay 0.7 kiosk compositor)
cd ../fylgia-compositor
cargo fmt --all -- --check && cargo clippy --all-targets -- -D warnings && cargo clippy --features drm --all-targets -- -D warnings && cargo test
```

## Optional ISO & QEMU Verification Scripts

```bash
./scripts/build-iso.sh smoke                # headless Void x86_64-musl ISO + static llama-server
./scripts/build-iso.sh desktop              # adds fylgia-compositor (drm) + fylgia-shell
python3 scripts/smoke-test-iso.py           # QEMU+KVM smoke test
python3 scripts/test-offline-llm-iso.py     # QEMU+KVM offline (-nic none) llama-cpp test
python3 scripts/smoke-test-desktop-iso.py   # QEMU+KVM graphical desktop + screenshot test
python3 scripts/test-mesh-vms.py            # 2-VM live kernel WireGuard (mycel0) sync test
```
