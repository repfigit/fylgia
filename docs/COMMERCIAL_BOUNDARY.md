# Fylgia Open-Core Commercial Boundary

This document defines the strict boundary between **Fylgia Open Source (MIT)** and **Fylgia Commercial (`Team` & `Enterprise`)**.

## Core Principle

**Individual developer sovereignty stays free and MIT-licensed forever.**
**Multi-user organizational governance, central key brokering, and compliance control planes are commercial.**

Never ship the commercial control-plane server or enterprise admin plane under the MIT license in the public repository.

---

## MIT Open Source (`fylgia-runtime` — Single Developer)

Included in the public repository under `LICENSE` (MIT):

- Single-binary Rust loopback proxy (`127.0.0.1:11435`: OpenAI `/v1/chat/completions`, `/v1/responses`, native Anthropic `/v1/messages`)
- 5-layer SAAR auto-router and cross-provider failover
- 3-layer local spend governance (per-request, daily soft/hard, monthly ceiling, HTTP 402 runaway breakers)
- Structured outbound DLP (regex + Shannon entropy secret redaction) and local scoped client tokens
- 26-harness auto-wiring (`fylgia wire`), local MCP server (`fylgia mcp-server`), and local BM25 `MemoryService`
- Cross-OS sandboxing (`bwrap`, macOS Seatbelt, opt-in rootless Podman/Docker)
- Phase 6 personal multi-device sovereign CRDT sync (`x25519` + `ChaCha20-Poly1305`, `PeerLocal` inference lease, opt-in Nostr mailbox)
- Sidecar-side verification hooks (`fylgia policy verify`, `OidcTokenFile` client hook, redacted `AuditShipper` client) — client interfaces may stay open while the control plane and gateway server remain commercial.

---

## Commercial (`fylgia-enterprise` — Private Repo / Commercial License)

Kept in a separate private repository and licensed per-seat (`Team: $39/dev/mo`) or annual contract (`Enterprise: from $30k/yr`):

1. **Central VPC Fylgia Gateway (`fylgia-gateway`):**
   - Multi-tenant upstream proxy deployed inside customer VPC holding all raw Anthropic/OpenAI/Vertex/Bedrock API keys (zero raw provider keys on developer laptops).
   - OIDC / SAML / mTLS developer identity mapping, short-lived token minting, and instant offboarding revocation.
2. **Policy Control Plane & Signed Bundle Issuer:**
   - Web dashboard + GitOps/MDM publisher that signs org-wide policy bundles (approved model allowlists, mandatory DLP rules, non-bypassable team/user spend ceilings).
   - Fleet compliance attestation (which laptops are running current signed policy versions).
3. **FinOps & SIEM Aggregation Plane:**
   - Org/team/cost-center spend rollups, anomaly paging (Slack/PagerDuty), and budget chargeback exports.
   - Central redacted SIEM ingestion connectors (Datadog, Splunk, Chronicle, S3/Parquet archival) with retention and SOC 2 audit reports.
4. **Enterprise DLP Detector Packs & Custom Rules:**
   - Managed secret/PII/IP detector bundles (internal customer IDs, proprietary source markers, HIPAA/PCI presets).
