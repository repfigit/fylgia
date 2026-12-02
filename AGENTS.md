# Fylgia — Agent Instructions

This document provides essential instructions for AI agents operating in the Fylgia repository.

## 1. Project Context
**Fylgia** (`fylgia-runtime`, primary binary `fylgia`, legacy aliases `mycel` / `mycel-runtime`) is a single-binary, local-first AI agent governance, memory, and cost-routing sidecar written in Rust.
- **Core Capabilities**:
  - Loopback OpenAI Chat (`/v1/chat/completions`), OpenAI Responses (`/v1/responses`), and Anthropic Messages (`/v1/messages`) governance proxy with HTTP/1.1 keep-alive, streaming protocol translation, and embedded loopback-only Flight Recorder Cockpit (`/ui`, `fylgia ui`).
  - Session-Aware Adaptive Auto-Router (`SAAR`) with delayed Turn-N+1 credit assignment & UCB1 exploration, local Ollama / llama.cpp + `PeerLocal` GPU lease routing + multi-provider cloud routing with crash-durable pre-flight spend ceilings, `[pricing.models]` overrides, `by_model`/`by_repo` attribution, velocity guard, and 402 approval workflows (`ApproveBump`, `ApproveOnce`, `RunCheap`, `RunLocal`, `Deny`).
  - Outbound DLP secret redaction & streaming cross-chunk rehydration, Tool-Call Firewall (JSON + selective-buffering SSE with single-use `Confirm` grants + advisory `WorkspaceLock` enforcement), semantic loop breaker, asymmetric Ed25519 signed org policy bundles (`fylgia policy keygen|sign|verify|test`), zero-downtime hot-reload (`SIGHUP`, `fylgia reload`, `POST /api/v1/reload`), and cross-process `flock`-synchronized SHA-256 hash-chained `audit.jsonl` (`fylgia audit verify|tail|replay`).
  - Local-first `flock`-safe hybrid BM25 + character-trigram LWW CRDT memory store (`~/.local/share/fylgia/memory.jsonl`), daemon-owned Cross-Agent Bus (`agent_bus.jsonl`) with Blackboard, ACP delegation, and advisory workspace locks, plus governed stdio MCP gateway (`fylgia mcp-server [--federate] [--enable-exec]`) and external MCP wrapper (`fylgia mcp-proxy -- <cmd>`).
  - Sovereign multi-device mesh sync (X25519 + ChaCha20-Poly1305 over WireGuard/TCP, G-Counter spend gossip, `SyncPolicy::Synced`-only memory CRDT, SSRF-proof `InferenceLease` heartbeats, and strictly opt-in Nostr WebSocket mailbox sync).
  - Strictly opt-in sidecar client hooks for OTLP/HTTP JSON (`[otlp]`) and upstream enterprise gateway forwarding (`[gateway]`).
- **Boundaries**: Honor [DECISIONS.md](DECISIONS.md) and [docs/COMMERCIAL_BOUNDARY.md](docs/COMMERCIAL_BOUNDARY.md). Keep individual developer sovereignty and sidecar client hooks MIT; never add multi-user SaaS/VPC gateway servers or enterprise admin planes to this public repo.

## 2. Build & Test Commands

All Rust commands must be run from the `fylgia-runtime/` directory. The crate exposes a shared library (`src/lib.rs`) with thin binary shims in `src/bin/{fylgia,mycel,mycel-runtime}.rs`.

### Build & Check
- **Check (Fast)**: `cargo check --all-targets`
- **Build**: `cargo build`
- **Release Build**: `cargo build --release`

### Run
- **Dev Mode (Required for agents)**: `cargo run --bin fylgia -- --dev --verbose`
  - `--dev`: Runs without root privileges using local paths (`./mycel-data`, `/tmp/mycel-dev.sock`).
  - `--verbose`: Enables debug logging.

### Test & Lint
- **Run Library Tests (Fast, Default Features)**: `cargo test --lib`
- **Run Library Tests (All Features)**: `cargo test --lib --all-features`
- **Run Single Test**: `cargo test --lib <module_name> -- <test_name>`
- **Lint (CI Gate)**:
  - `cargo clippy --all-targets -- -D warnings`
  - `cargo clippy --all-features --all-targets -- -D warnings`
- **Format**: `cargo fmt --all` (`cargo fmt --all -- --check` in CI)

## 3. Code Style & Conventions

### General Rust
- **Formatting**: Strictly follow `cargo fmt --all`.
- **Linting**: Ensure `cargo clippy --all-targets -- -D warnings` passes for both default features and `--all-features`.
- **Async**: Use `tokio` runtime. Keep I/O-bound operations `async`; use `spawn_blocking` for blocking filesystem/flock calls.
- **Paths**: Use `std::path::PathBuf` / `Path`. Canonical user paths are `~/.config/fylgia/` and `~/.local/share/fylgia/` (with legacy `~/.config/mycel/` and `~/.local/share/mycel/` fallback on upgrade).

### Architecture & Patterns
- **Error Handling**:
  - Application logic: `anyhow::Result`.
  - Structured/module errors: typed enums (or `thiserror`).
  - Never use `.unwrap()` in production code; use `?` or contextual error handling.
- **Logging**: Use `tracing` (`info!`, `debug!`, `warn!`, `error!`). Never use `println!` for daemon logging (CLI user output in `src/cli/` is fine).
- **Configuration**: Strict TOML structs in `src/config/mod.rs` using `#[serde(deny_unknown_fields)]` on `MycelConfigRaw`.
- **Security**:
  - Persist secrets, keys, tokens, audit logs, and memory stores with `0600` permissions on Unix.
  - Never weaken SSRF defenses (`InferenceLease`, `UpstreamGatewayClient`), DLP sanitization, or hash-chain verification.

## 4. Key Modules (`fylgia-runtime/src/`)
- `lib.rs` — Core `MycelRuntime`, daemon startup, and `run_cli()`.
- `bin/{fylgia,mycel,mycel-runtime}.rs` — Thin 4-line binary entry points.
- `ai/` — `AiRouter`, `SaarRouter`, `SpendTracker` (G-Counter, ceilings, velocity, approvals), provider registry, local GPU queue.
- `proxy/` — Loopback HTTP/1.1 keep-alive OpenAI/Anthropic proxy, embedded `/ui` Flight Recorder Cockpit (`cockpit.rs`/`cockpit.html`), protocol translators, streaming DLP rehydrator, `SseToolFirewall`, `UpstreamGatewayClient` + `AuditShipper`.
- `policy/` — `PolicyEvaluator`, `DlpScanner`, `ToolFirewall` (+ single-use `Confirm` grants & `WorkspaceLock` guard), `SemanticLoopTracker`, Ed25519/HMAC signed org policy bundles.
- `audit/` — Cross-process `flock`-safe SHA-256 hash-chained `AuditLogger` with debounced `sync_data()`, `verify_audit_log`, `tail_audit_log`, Prometheus metrics, `OtlpExporter`.
- `memory/` — `flock`-safe hybrid BM25 + trigram fuzzy LWW CRDT JSONL memory service (`SyncPolicy::DeviceLocal` default).
- `agent_bus/` — Persistent `flock`-safe cross-harness Agent Bus, Blackboard, DLP-redacted messaging, advisory workspace locks, `herdr` notifications, budget-checked ACP delegation.
- `mcp/` — Governed stdio MCP JSON-RPC 2.0 gateway (`mcp-server`, `--federate`, opt-in `--enable-exec`, standalone `mcp-proxy`) and upstream MCP client.
- `sync/` — WireGuard/TCP encrypted mesh sync, `FleetSpendDigest` gossip, `MemoryService` CRDT sync, `InferenceLeaseRegistry`, opt-in Nostr WebSocket mailbox client.
- `cli/` — `up`, `wire` (`--diff`/`--unwire`/`--verify`/`--use-env-token`), `ui`, `reload`, `watch`, `doctor`, `status`, `report`, `approve-spend`, `memory`, `bus`, `mcp-server`, `mcp-proxy`, `audit`, `policy`, `service`, `export`, `import`, `nuke`.
- `ipc/` — Unix domain socket JSON IPC server & live `SystemEvent` subscriptions.
- `executor/` — Sandboxed code execution (`bwrap` / host fallback).

## 5. Workflow Rules for Agents
1. **Verification**: Run `cargo check --all-targets` after every edit, and run `cargo fmt --all -- --check`, both `clippy` gates, and `cargo test --lib` (+ `--all-features`) before finishing.
2. **Safety**: Never run the daemon without `--dev` or an isolated temporary `HOME`/socket/data dir.
3. **Context**: Read `CLAUDE.md`, `DECISIONS.md`, and `docs/COMMERCIAL_BOUNDARY.md` when making architectural changes.
4. **Dependencies**: Check `fylgia-runtime/Cargo.toml` before adding crates; prefer existing dependencies.
