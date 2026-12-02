# Fylgia — Architecture & Developer Guide (`CLAUDE.md`)

> **Local-first AI agent governance, memory, and cost-routing sidecar.**

This guide gives Claude Code and other AI agents an accurate map of the Fylgia codebase, architecture, invariants, and verification workflow.

---

## 1. Project Overview

**Fylgia** is a single-binary Rust sidecar (`fylgia`, with legacy aliases `mycel` and `mycel-runtime`) that sits between AI coding harnesses (Claude Code, Codex, Pi, OpenCode, Cursor, Goose, Aider, etc.) and local/cloud LLM providers.

It provides:
1. **Loopback Governance Proxy (`src/proxy/`)** — OpenAI Chat Completions (`/v1/chat/completions`), OpenAI Responses (`/v1/responses`), and Anthropic Messages (`/v1/messages`) with full streaming protocol translation, per-client scoped tokens, and automatic discovery (`discovery.json`).
2. **Cost & Adaptive Routing (`src/ai/`)** — Session-Aware Adaptive Auto-Router (`SAAR`) with persistent Thompson-sampling bandit (`saar_bandit.json`), Local Ollama/llama.cpp + `PeerLocal` GPU lease routing + multi-provider cloud failover, atomic pre-flight spend reservation, crash-durable velocity/failure circuit breakers, and `HTTP 402` human approval flows (`fylgia approve-spend`).
3. **Defense-in-Depth Governance (`src/policy/`, `src/audit/`)** — Outbound DLP secret redaction & cross-chunk SSE rehydration, Tool-Call Firewall (JSON + selective-buffering SSE across all 3 protocols), semantic loop breaker, signed organization policy bundles, and SHA-256 hash-chained `audit.jsonl` (`fylgia audit verify|tail`).
4. **Shared Local Memory & Multi-Agent Bus (`src/memory/`, `src/agent_bus/`, `src/mcp/`)** — `flock`-safe BM25 + LWW CRDT JSONL memory store (`SyncPolicy::DeviceLocal` default), daemon-owned Agent Bus (`agent_bus.jsonl`) with DLP-redacted messaging and advisory workspace locks, exposed via IPC, `fylgia bus` / `fylgia memory` CLI, and `fylgia mcp-server`.
5. **Sovereign Multi-Device Mesh Sync (`src/sync/`)** — X25519 + ChaCha20-Poly1305 encrypted WireGuard/TCP sync for commands, G-Counter fleet spend digests, `SyncPolicy::Synced`-only memory deltas (send+receive DLP), SSRF-proof `InferenceLease` heartbeats, and strictly opt-in Nostr WebSocket mailbox sync (`enabled = false`, `relays = []` by default).
6. **Optional Sidecar Client Hooks (`[otlp]`, `[gateway]`)** — Disabled-by-default OTLP/HTTP JSON telemetry exporter (`OtlpExporter`) and upstream enterprise gateway client + non-blocking `AuditShipper`. See [docs/COMMERCIAL_BOUNDARY.md](docs/COMMERCIAL_BOUNDARY.md) for strict open-source scope boundaries.

---

## 2. Repository Layout

```text
fylgia/
├── fylgia-runtime/              # Core Rust sidecar crate (library + 3 thin bin shims)
│   ├── Cargo.toml
│   └── src/
│       ├── lib.rs               # MycelRuntime, daemon startup, run_cli()
│       ├── bin/                 # Thin entry points: fylgia.rs, mycel.rs, mycel-runtime.rs
│       ├── ai/                  # AiRouter, SAAR, SpendTracker, providers, local GPU queue
│       ├── proxy/               # Loopback HTTP/SSE proxy, protocol translators, gateway client
│       ├── policy/              # PolicyEvaluator, DlpScanner, ToolFirewall, policy bundles
│       ├── audit/               # Hash-chained audit.jsonl, Prometheus, OtlpExporter
│       ├── memory/              # flock-safe BM25 + LWW CRDT memory store
│       ├── agent_bus/           # Cross-harness Agent Bus, workspace locks, herdr/ACP hooks
│       ├── mcp/                 # Stdio MCP gateway (daemon IPC delegation) + upstream client
│       ├── sync/                # WireGuard/TCP mesh, inference leases, Nostr WS mailbox
│       ├── ipc/                 # Unix socket JSON IPC server + SystemEvent push stream
│       ├── cli/                 # CLI commands: up, wire, watch, doctor, audit, bus, memory, ...
│       ├── config/              # Strict TOML config (deny_unknown_fields) + env overrides
│       ├── executor/            # Sandboxed execution (bwrap / host)
│       ├── service/             # Native OS service units (systemd, launchd, runit, Windows)
│       └── collective/          # Optional (--features collective) NEAR/Bittensor modules
├── fylgia-shell/                # Optional Iced desktop shell client (IPC consumer)
├── fylgia-compositor/           # Optional Wayland compositor prototype
├── docs/                        # Architecture, security, and commercial boundary docs
├── DECISIONS.md                 # Locked architectural decisions and non-goals
├── AGENTS.md                    # Concise rules for AI coding agents
└── README.md                    # User-facing quickstart and overview
```

---

## 3. Build, Test, and CI Gates

Always run Cargo commands from `fylgia-runtime/`:

```bash
cd fylgia-runtime

# Fast compile check
cargo check --all-targets

# Formatting gate
cargo fmt --all -- --check

# Clippy gates (zero warnings required)
cargo clippy --all-targets -- -D warnings
cargo clippy --all-features --all-targets -- -D warnings

# Unit & integration tests (single library compilation — fast!)
cargo test --lib
cargo test --lib --all-features

# Single targeted test
cargo test --lib proxy -- test_sprint2
```

### Running Locally in Dev Mode
```bash
cd fylgia-runtime
cargo run --bin fylgia -- --dev --verbose
```

---

## 4. CLI Quick Reference

| Command | Purpose |
| --- | --- |
| `fylgia up` | Bootstrap config, proxy token, local/cloud providers, harness wiring, and daemon |
| `fylgia wire [--diff] [--unwire] [--verify] [--use-env-token]` | Survey, preview diff, verify, reversibly wire, or unwire installed AI coding harnesses |
| `fylgia ui` | Print/open tokenized loopback Flight Recorder Cockpit (`http://127.0.0.1:<port>/ui`) |
| `fylgia reload` | Zero-downtime hot-reload of `config.toml` (DLP, ToolFirewall, pricing, org policy bundle) |
| `fylgia watch [--once] [--json]` | Live flight recorder (daemon status, spend, Agent Bus, locks, audit stream) |
| `fylgia doctor [--json]` | Comprehensive health & drift check (config, IPC, token perms, bwrap, audit chain, harnesses) |
| `fylgia status` / `fylgia report` | Live daemon status (with uptime) and daily/monthly/model/repo spend pacing report |
| `fylgia approve-spend <id> bump\|once\|cheap\|local\|deny` | Resolve an HTTP 402 spend ceiling or tool-firewall confirmation pause |
| `fylgia policy keygen\|sign\|verify\|test` | Manage Ed25519 org policy bundles and dry-run DLP/ToolFirewall rules |
| `fylgia audit verify\|tail\|replay` | Cryptographically verify SHA-256 hash chain, tail events, or replay against candidate policy |
| `fylgia memory search\|add\|get\|list\|update\|sync-policy\|forget\|compact\|stats` | Manage local-first DLP-redacted hybrid BM25 + trigram memory records |
| `fylgia bus agents\|register\|send\|inbox\|lock\|unlock\|locks\|blackboard\|delegate\|delegations\|compact` | Cross-harness agent coordination, Blackboard, ACP delegation & advisory workspace locks |
| `fylgia mcp-server [--federate] [--enable-exec]` | Run stdio MCP JSON-RPC 2.0 gateway (memory, bus, optional upstream federation & opt-in `fylgia_exec`) |
| `fylgia mcp-proxy --name <id> -- <cmd>` | Wrap any external stdio MCP server behind DLP, ToolFirewall, Workspace Locks, and audit ledger |
| `fylgia export` / `fylgia import` / `fylgia nuke` | Encrypted sovereign backup/restore and secure local state wipe |

---

## 5. Non-Negotiable Architectural Invariants

1. **Zero-Bypass Policy & Spend Enforcement**: `policy.allowed_providers`, `policy.denied_models`, `policy.monthly_budget_usd`, per-client ceilings, `max_single_call_usd`, and `ClientMode::Unattended` fail-closed checks are enforced on every request path.
2. **Sovereign-by-Default Data**: Memory records default to `SyncPolicy::DeviceLocal`; Nostr (`relays = []`), OTLP (`enabled = false`), and upstream gateway (`enabled = false`) perform zero network I/O unless explicitly opted in.
3. **Defense-in-Depth DLP**: Secrets are redacted before cloud egress, before persistence in `memory.jsonl`, `agent_bus.jsonl`, and `audit.jsonl`, and re-scanned on receive from mesh peers. Request headers may never escalate DLP rehydration above config.
4. **SSRF-Proof `PeerLocal` Leases**: Peer GPU endpoints are synthesized solely from verified transport IPs and ports `>= 1024`, rejecting loopback, link-local, metadata (`169.254.169.254`), and untrusted peers.
5. **File Security**: All secrets, keys, tokens, audit logs, and memory stores are written atomically with `0600` permissions on Unix and protected by `flock` where multi-process access occurs.
6. **Public MIT Boundary**: Never introduce commercial multi-user SaaS control planes or VPC gateway server code into this repository (see [docs/COMMERCIAL_BOUNDARY.md](docs/COMMERCIAL_BOUNDARY.md)).
