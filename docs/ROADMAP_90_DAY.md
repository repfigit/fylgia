# Fylgia Sidecar — Development Plan & Roadmap

This roadmap captures the locked engineering and go-to-market plan for **Fylgia** ([fylgia.dev](https://fylgia.dev)) as a **distro-agnostic AI agent governance, memory, and cost-routing sidecar** (`fylgia`, internal crate `mycel-runtime`).

## 3-Layer Spend Governance Model

Fylgia enforces deterministic cost control before any cloud or paid LLM request leaves the host:

1. **Per-Request Cap**: Hard maximum spend allowed on a single inference request; requests exceeding the cap trigger confirmation or downgrade to a cheaper/local tier.
2. **Daily Soft & Hard Budget**:
   - **Soft Budget**: Emits structured warnings and prefers local/cheap tiers (`Local -> Cheap -> Frontier`).
   - **Hard Budget**: Blocks further paid cloud calls for the remainder of the UTC day unless explicitly overridden.
3. **Monthly Ceiling**: Absolute monthly spend limit across all configured providers; once reached, Fylgia fails closed to local inference only.

---

## Phased Execution Roadmap

### Phase 1 — Agent-Grade Proxy Fidelity & Single-Binary CLI (Weeks 1–3, P0 Gate)
*Goal: Any major coding harness (Pi, Claude Code, OpenCode, Cline, Goose, Hermes) can route real multi-turn agentic sessions through a single `fylgia` binary with zero Python dependency.*

- **1.1 Full-Fidelity Multi-Protocol Proxy (`mycel-runtime/src/proxy/`)**
  - Lossless OpenAI `/v1/chat/completions` & `/v1/responses` passthrough (`tools`, `tool_calls`, `tool_call_id`, multimodal parts, streaming tool deltas).
  - Native Anthropic `/v1/messages` ingress (for Claude Code & Anthropic SDKs).
  - Chunked transfer-encoding support and configurable body cap (raised from 1 MiB to 16–32 MiB).
  - Preserve upstream provider prompt-cache headers/fields (`cache_control`) and account for `cache_read_input_tokens` in spend tracking.
- **1.2 Single-Binary Rust CLI**
  - Fold `tools/mycel-cli.py` subcommands into `fylgia` (`up`, `wire`, `serve`, `status`, `report`, `approve-spend`, `providers`, `mesh`, `init --harness <name>`, `chat`).
  - Eliminate the Python 3.10+ runtime prerequisite.
- **CI Gate**: `cargo clippy --all-targets -- -D warnings`, `cargo clippy --all-features --all-targets -- -D warnings`, `cargo test --bin fylgia`, `cargo test --bin fylgia --all-features`.

### Phase 2 — Outbound DLP, Credential Brokering & Durable Audit (Weeks 4–6)
*Goal: Turn Fylgia from a cost router into a production trust boundary.*

- **2.1 Structured Outbound DLP**: Replace binary `is_sensitive()` substring matching with regex + entropy secret detectors (API keys, PEM blocks, JWTs, `.env` values) and per-client policy (`redact` with reversible per-request placeholders `<<MYCEL_SEC_N>>`, `local_only`, or `block`).
- **2.2 Host-Side Credential Brokering**: Harnesses authenticate with a local scoped bearer token (`FYLGIA_PROXY_API_KEY`); Fylgia injects real provider API keys at the proxy edge so agents and sandboxes never hold raw secrets.
- **2.3 Durable Audit Ledger, Monthly Ceilings & Telemetry**: Monthly + per-client spend ceilings in `SpendTracker`, append-only redacted JSONL audit log, and optional OpenTelemetry (OTLP) / Prometheus export.

### Phase 3 — Governed Local MCP Gateway & Memory Service (Weeks 7–9)
*Goal: One shared, governed memory + sandboxed execution layer across all harnesses.*

- **3.1 Local-First `MemoryService`**: JSONL + BM25 search, scoped by project/workspace/global, with DLP secret redaction on write and E2E-encrypted device sync via `sync/`.
- **3.2 Local MCP Server (`fylgia-mcp`) + CLI Parity**: Expose `MemoryService`, `fylgia_*` introspection tools, and governed execution over local MCP (`fylgia mcp-server`), paired with matching `fylgia memory search|add|get|list|forget|stats [--json]` CLI subcommands. Strictly explicit/MCP-driven (never silently mutate proxied prompts).
- **3.3 Cross-Agent Communication Layering (Agent Bus + Optional ACP & Herdr Adapters)**:
  - **Core primitive (MCP/IPC):** Lightweight local **Agent Bus & Blackboard** (`agent_register`, `agent_list`, `agent_send`, `agent_read`, advisory `workspace_lock`) with automatic DLP redaction, spend attribution, and audit logging.
  - **Optional ACP adapter:** Local Agent Client Protocol (JSON-RPC) router so one harness can delegate bounded subtasks to another ACP-capable agent under Fylgia's spend and policy guardrails.
  - **Optional Herdr adapter (`HERDR_ENV=1`):** Discover sibling workspace panes/agents via `HERDR_SOCKET_PATH` and push native Herdr notifications for spend/execution approvals without duplicating terminal management.

### Phase 4 — Cross-OS Native Distribution & Pluggable Sandboxes (Weeks 10–12)
*Goal: Native-speed, one-command install on Linux, macOS, and Windows.*

- **4.1 Pluggable `SandboxBackend` Trait**: Linux `bwrap` (default), macOS Seatbelt (`sandbox-exec`), Windows Restricted Token + Job Objects (or WSL2 `bwrap`), plus optional rootless Podman/Docker exec-driver hook.
- **4.2 Native Service Management & Packaging**: `fylgia service install|uninstall|status` (`systemd --user` `fylgia.service` / `runit`, `launchd` `dev.fylgia.runtime.plist`, Windows User Service) and automated CI releases (static musl tarballs for `fylgia` on Linux and macOS, optional Docker image).
- **4.3 Multi-Harness Coordination & Optional Peer-GPU Tier**: Local-GPU priority queue + advisory workspace locks, and optional `PeerLocal` tier routing to trusted Tailscale/WireGuard GPU hosts or `mesh-llm` (`localhost:9337/v1`).

### Phase 5 — Corporate / Team Control Plane (Post-v1.0)
*Goal: Central governance for multi-user organizations without sacrificing local speed.*

- **Signed Policy Bundles**: Org-wide floors (approved models, DLP rules, spend ceilings) pushed/pulled via MDM/GitOps/control plane; local users can tighten limits, never loosen org ceilings (`fylgia policy verify`).
- **Central Upstream Fylgia Gateway**: Per-user sidecars authenticate via OIDC/mTLS to a VPC gateway holding enterprise API keys, aggregating team billing and SIEM/OTel audit trails.

### Phase 6 — Sovereign Same-User Multi-Device Coordination (CRDTs + Optional Nostr)
*Goal: Coordinate spend, memory, fleet GPU inference, and agent messages across all of a user's personal machines under strict Personal Data Sovereignty — zero mandatory cloud, zero central server, user-owned keys.*

- **6.1 Signed Origin Events, AEAD AAD Binding & Device Revocation (`src/sync/`)**: Populate `SyncEvent.signature` for safe transitive store-and-forward gossip, bind sender metadata in AEAD AAD, and ship `fylgia mesh revoke <id>`, `fylgia export`, and `fylgia nuke`.
- **6.2 Unified Fleet Spend G-Counter CRDT (`src/ai/spend.rs`)**: Per-device integer micro-USD slots merged via component-wise `max` (idempotent, zero double-counting, immune to `EVENT_LOG_CAP=512`); keep `in_flight` and 5m velocity strictly host-local so offline devices are never falsely locked out.
- **6.3 Sovereign `MemoryService` CRDT Replication (`src/memory/mod.rs`)**: `SyncPolicy::{ DeviceLocal, Synced }` (default `DeviceLocal`), HLC LWW-Element-Set with tombstone-wins semantics surviving compaction, digest/delta anti-entropy, and defense-in-depth `DlpScanner` on both send and receive.
- **6.4 Authenticated `InferenceLease` (`PeerLocal`)**: Signed ephemeral heartbeats (30–120s TTL) synthesizing targets strictly from the peer's verified transport IP + port `>= 1024` + `/v1` (eliminating SSRF/spoofing). Keep `WorkspaceLock` strictly host-local.
- **6.5 Optional Nostr Identity & Relay Fallback (`src/sync/nostr.rs`)**: Standard Nostr root identity (`npub`/device certs) and strictly opt-in (`relays = []` default) encrypted store-and-forward mailbox over user-chosen Nostr relays for off-LAN/off-Tailscale catch-up.

---

## Explicit Non-Goals

- Embedded GGUF / distributed layer-split inference engine (leave to Ollama / `llama-server` / `mesh-llm`).
- Silent proxy-level prompt injection / RAG (breaks provider prompt caching).
- Approximate semantic response caching (causes stale code edits).
- Raw `/var/run/docker.sock` access or another agent loop/orchestrator inside `mycel-runtime`.
- Windows `.exe` / Wine compatibility (removed) and speculative blockchain/tokenomics expansion (`collective` remains quarantined).
