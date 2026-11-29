# Mycel Quick Reference

## Run the Sidecar (TL;DR)

```bash
# 1. Build (from mycel-runtime/)
cd mycel-runtime && cargo build --release && cd ..

# 2. Run in dev daemon mode (auto-creates /tmp/mycel-dev.sock + 0600 /tmp/mycel-dev.token)
./mycel-runtime/target/release/mycel-runtime serve --dev --daemon --config config/config.toml

# 3. Talk to it via the built-in Rust CLI (token is auto-discovered, zero Python required)
./mycel-runtime/target/release/mycel-runtime status
./mycel-runtime/target/release/mycel-runtime providers
./mycel-runtime/target/release/mycel-runtime report
./mycel-runtime/target/release/mycel-runtime memory search "query"
./mycel-runtime/target/release/mycel-runtime chat
```

---

## Runtime CLI Flags (`mycel-runtime`)

| Flag | Effect |
|------|--------|
| `--config <path>` | Config TOML path (default: `/etc/mycel/config.toml`) |
| `--dev` | Unprivileged dev paths, socket at `/tmp/mycel-dev.sock` |
| `--daemon` | Background daemon mode (no interactive stdin prompt) |
| `--verbose` | Enable debug logging (`tracing`) |
| `--no-local-llm` | Skip local LLM probe (cloud-only mode) |
| `--no-collective` | Disable collective subsystem even if compiled with `--features collective` |

---

## Sockets, Endpoints & Auth

| Surface | Default Location | Authentication |
|---------|------------------|----------------|
| IPC socket (dev) | `/tmp/mycel-dev.sock` | Auto-read from `/tmp/mycel-dev.token` (`0600`) |
| IPC socket (user service) | `$XDG_RUNTIME_DIR/mycel/runtime.sock` | Auto-read from `$XDG_RUNTIME_DIR/mycel/runtime.token` (`0600`) |
| IPC socket (system/ISO) | `/run/mycel/runtime.sock` | Auto-read from `/run/mycel/runtime.token` (`0600`) |
| Loopback LLM Proxy | `http://127.0.0.1:11435/v1` | `Authorization: Bearer <client-key>` (`[[proxy.clients]]`) |
| Local `llama-server` | `http://127.0.0.1:8080/v1` | Localhost only |
| Local Ollama | `http://localhost:11434` | Localhost only |

---

## `tools/mycel-cli.py` Commands

### Core & Chat
```bash
python3 tools/mycel-cli.py chat                        # interactive chat (streaming)
python3 tools/mycel-cli.py run "list files in /tmp"    # single query
python3 tools/mycel-cli.py run "@local hello"          # force local tier
python3 tools/mycel-cli.py run "@cloud summarize this" # force cloud tier
python3 tools/mycel-cli.py status                      # runtime status, model, spend
```

### Providers & Models
```bash
python3 tools/mycel-cli.py providers                        # list all 45+ providers & config state
python3 tools/mycel-cli.py provider venice llama-3.3-70b    # switch active cloud provider/model
python3 tools/mycel-cli.py provider anthropic claude-sonnet-4-6
```

### Spend Governance & Harness Proxy Setup
```bash
python3 tools/mycel-cli.py report                                      # daily spend, tier breakdown, savings, pending approvals
python3 tools/mycel-cli.py approve-spend <id> bump --usd 5.0           # grant session-scoped +$5 allowance
python3 tools/mycel-cli.py approve-spend <id> cheap                    # run on cheap tier
python3 tools/mycel-cli.py approve-spend <id> local                    # run locally
python3 tools/mycel-cli.py approve-spend <id> deny                     # deny pending spend request
python3 tools/mycel-cli.py init --harness opencode                     # print proxy setup (opencode|hermes|pi|openclaw|cline|goose)
```

### Personal Mesh Sync
```bash
python3 tools/mycel-cli.py mesh status       # device ID, transport, peers, public endpoint, relay state
python3 tools/mycel-cli.py mesh add-device   # generate mycel-pair-v1:... pairing code
python3 tools/mycel-cli.py mesh join         # pair using a pairing code
python3 tools/mycel-cli.py mesh pair <id>    # add a trusted peer directly
python3 tools/mycel-cli.py mesh sync         # trigger catch-up sync
```

### Memory Gateway, Service & Policy CLI (`mycel-runtime`)
```bash
mycel-runtime memory add "note" --scope project:mycel-os --tags arch
mycel-runtime memory search "note" [--scope ...] [--limit 5] [--json]
mycel-runtime memory list|get <id>|forget <id>|stats [--json]
mycel-runtime mcp-server [--store <path>]                              # local stdio MCP memory gateway
mycel-runtime service install|uninstall|status [--manager auto|systemd|runit|launchd|windows] [--dry-run]
mycel-runtime policy verify <bundle.json> --key <hex_or_file> [--json] # verify signed org policy bundle
```

### Optional Features (`--all-features`)
```bash
mycel-runtime collective status|patterns|share
```

---

## Loopback Proxy HTTP Reference (`127.0.0.1:11435`)

- **Endpoints:** `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/responses`, `POST /v1/messages` (Anthropic) — JSON and SSE streaming, `Transfer-Encoding: chunked`, configurable `max_body_bytes` (default 16 MiB)
- **Virtual model aliases:** `auto` / `mycel/auto`, `mycel/local`, `mycel/cheap`, `mycel/frontier`
- **Response headers:**
  - `X-Mycel-Tier`: `local` | `peer_local` | `cheap` | `frontier`
  - `X-Mycel-Budget-State`: `normal` | `conserve` | `over_target`
  - `X-Mycel-Spend-Today-Usd`: settled + in-flight USD today
  - `X-Mycel-Downshifted`: `true` | `false`
  - `X-Mycel-Dlp-Hits`: count of structured DLP detections/redactions (when > 0)
- **Governance status codes (fail-fast, never `429`):**
  - `401` — missing/invalid proxy client bearer key
  - `402` — `approval_required`, `runaway_paused`, or `budget_exceeded` (includes `approval_id` and `mycel approve-spend <id>`)

---

## Key Environment Variables

| Variable | Purpose |
|----------|---------|
| `MYCEL_SOCKET` | Override IPC Unix socket path |
| `MYCEL_TOKEN_FILE` | Override IPC token file path (default: `<socket_stem>.token`) |
| `MYCEL_AUTH_TOKEN` | Explicit IPC bearer token override |
| `MYCEL_LOCAL_BACKEND` | `auto`, `ollama`, or `llama-cpp` |
| `MYCEL_LOCAL_MODEL` | Override local model name |
| `OLLAMA_URL` / `MYCEL_LLAMA_CPP_URL` | Override local server URLs |
| `MYCEL_CLOUD_PROVIDER` / `MYCEL_CLOUD_MODEL` | Pin active cloud provider & model |
| `MYCEL_PREFER_CLOUD` | Set to `1` to prefer cloud when enabled |
| `MYCEL_PROXY_API_KEY` | Bearer token for `[[proxy.clients]]` (`key_env`) |
| `VENICE_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, ... | Provider credentials (45+ built-in providers) |

---

## Build, Lint & Test Commands

```bash
# mycel-runtime (slim sidecar + full features)
cd mycel-runtime
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo clippy --all-features --all-targets -- -D warnings
cargo test                    # 353 tests (default slim build)
cargo test --all-features     # 368 tests (includes collective)

# mycel-shell (standalone GUI client)
cd ../mycel-shell
cargo fmt --all -- --check && cargo clippy --all-targets -- -D warnings && cargo test

# mycel-compositor (Smithay 0.7 kiosk compositor)
cd ../mycel-compositor
cargo fmt --all -- --check && cargo clippy --all-targets -- -D warnings && cargo clippy --features drm --all-targets -- -D warnings && cargo test
```

## Optional ISO & QEMU Verification Scripts

```bash
./scripts/build-iso.sh smoke                # headless Void x86_64-musl ISO + static llama-server
./scripts/build-iso.sh desktop              # adds mycel-compositor (drm) + mycel-shell
python3 scripts/smoke-test-iso.py           # QEMU+KVM smoke test
python3 scripts/test-offline-llm-iso.py     # QEMU+KVM offline (-nic none) llama-cpp test
python3 scripts/smoke-test-desktop-iso.py   # QEMU+KVM graphical desktop + screenshot test
python3 scripts/test-mesh-vms.py            # 2-VM live kernel WireGuard (mycel0) sync test
```
