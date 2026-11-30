//! Structured Outbound Data Loss Prevention (DLP) scanner and per-request redaction map.
//!
//! Replaces naive substring matching with structured secret detectors (provider API
//! keys, PEM private key blocks, JWTs, high-entropy `.env`-style assignments, and
//! bearer tokens) so ordinary coding prose mentioning words like `"secret"`,
//! `"password"`, or `".env"` is not false-positived.

use std::collections::{HashMap, HashSet};
use std::fmt;

use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::warn;

/// Placeholder prefix/suffix used for reversible per-request redaction.
const PLACEHOLDER_PREFIX: &str = "<<MYCEL_SEC_";
const PLACEHOLDER_SUFFIX: &str = ">>";

/// Default minimum Shannon entropy (bits/char) for heuristic `.env` and bearer secrets.
pub const DEFAULT_MIN_ENTROPY: f64 = 3.5;

/// Policy action taken when the DLP scanner detects one or more secrets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DlpAction {
    /// Scrub detected secrets with `<<MYCEL_SEC_N>>` placeholders and forward.
    #[default]
    Redact,
    /// Never send the unredacted prompt to cloud; force local tier (403 if local unavailable).
    #[serde(alias = "local-only")]
    LocalOnly,
    /// Refuse the request outright (403 Forbidden) without calling local or cloud.
    Block,
}

impl DlpAction {
    pub fn as_str(self) -> &'static str {
        match self {
            DlpAction::Redact => "redact",
            DlpAction::LocalOnly => "local_only",
            DlpAction::Block => "block",
        }
    }

    /// Monotonic strictness rank where `Block > LocalOnly > Redact`.
    pub fn strictness_rank(self) -> u8 {
        match self {
            DlpAction::Redact => 1,
            DlpAction::LocalOnly => 2,
            DlpAction::Block => 3,
        }
    }
}

/// Configuration for outbound DLP scanning (`[dlp]` section).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DlpConfig {
    pub enabled: bool,
    pub action: DlpAction,
    pub min_entropy: f64,
    pub redact_emails: bool,
    pub rehydrate_responses: bool,
    #[serde(default)]
    pub custom_patterns: Vec<String>,
}

impl Default for DlpConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            action: DlpAction::Redact,
            min_entropy: DEFAULT_MIN_ENTROPY,
            redact_emails: false,
            rehydrate_responses: false,
            custom_patterns: Vec::new(),
        }
    }
}

/// Category of secret detected by [`DlpScanner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SecretKind {
    OpenAiKey,
    AnthropicKey,
    OpenRouterKey,
    GoogleKey,
    GitHubToken,
    AwsAccessKey,
    SlackToken,
    StripeKey,
    VeniceKey,
    BearerToken,
    PemPrivateKey,
    Jwt,
    EnvSecret,
    Email,
    Custom,
}

impl SecretKind {
    pub fn as_str(self) -> &'static str {
        match self {
            SecretKind::OpenAiKey => "openai_key",
            SecretKind::AnthropicKey => "anthropic_key",
            SecretKind::OpenRouterKey => "openrouter_key",
            SecretKind::GoogleKey => "google_key",
            SecretKind::GitHubToken => "github_token",
            SecretKind::AwsAccessKey => "aws_access_key",
            SecretKind::SlackToken => "slack_token",
            SecretKind::StripeKey => "stripe_key",
            SecretKind::VeniceKey => "venice_key",
            SecretKind::BearerToken => "bearer_token",
            SecretKind::PemPrivateKey => "pem_private_key",
            SecretKind::Jwt => "jwt",
            SecretKind::EnvSecret => "env_secret",
            SecretKind::Email => "email",
            SecretKind::Custom => "custom",
        }
    }
}

impl fmt::Display for SecretKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Metadata for a single DLP detection. Intentionally omits the raw secret value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DlpHit {
    pub kind: SecretKind,
    pub start: usize,
    pub end: usize,
    pub placeholder: String,
}

/// Strictly per-request, in-memory mapping between `<<MYCEL_SEC_N>>` placeholders
/// and their original secret values. Never derives `Serialize` or `Deserialize`
/// and redacts secret material in `Debug`.
#[derive(Clone, Default)]
pub struct DlpRedactionMap {
    entries: Vec<(String, String)>,
    secret_to_placeholder: HashMap<String, String>,
    placeholder_to_secret: HashMap<String, String>,
}

impl fmt::Debug for DlpRedactionMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DlpRedactionMap")
            .field("count", &self.entries.len())
            .finish()
    }
}

impl DlpRedactionMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Assign or reuse a `<<MYCEL_SEC_N>>` placeholder for `secret`.
    pub fn insert_secret(&mut self, secret: &str) -> String {
        if let Some(existing) = self.secret_to_placeholder.get(secret) {
            return existing.clone();
        }
        let idx = self.entries.len() + 1;
        let placeholder = format!("{PLACEHOLDER_PREFIX}{idx}{PLACEHOLDER_SUFFIX}");
        let owned_secret = secret.to_string();
        self.entries
            .push((placeholder.clone(), owned_secret.clone()));
        self.secret_to_placeholder
            .insert(owned_secret.clone(), placeholder.clone());
        self.placeholder_to_secret
            .insert(placeholder.clone(), owned_secret);
        placeholder
    }

    /// Look up the original secret for a placeholder (for in-memory rehydration only).
    pub fn get_secret(&self, placeholder: &str) -> Option<&str> {
        self.placeholder_to_secret
            .get(placeholder)
            .map(String::as_str)
    }

    /// Replace `<<MYCEL_SEC_N>>` placeholders in `text` with their original values
    /// in a single non-recursive pass.
    pub fn rehydrate(&self, text: &str) -> String {
        if self.is_empty() || !text.contains(PLACEHOLDER_PREFIX) {
            return text.to_string();
        }
        let mut out = String::with_capacity(text.len());
        let mut last = 0usize;
        for m in PLACEHOLDER_RE.find_iter(text) {
            out.push_str(&text[last..m.start()]);
            let token = m.as_str();
            if let Some(secret) = self.placeholder_to_secret.get(token) {
                out.push_str(secret);
            } else {
                out.push_str(token);
            }
            last = m.end();
        }
        out.push_str(&text[last..]);
        out
    }

    /// Recursively rehydrate placeholders in JSON string values without breaking JSON escaping.
    pub fn rehydrate_json(&self, value: &mut Value) {
        if self.is_empty() {
            return;
        }
        match value {
            Value::String(s) => {
                if s.contains(PLACEHOLDER_PREFIX) {
                    *s = self.rehydrate(s);
                }
            }
            Value::Array(arr) => {
                for item in arr {
                    self.rehydrate_json(item);
                }
            }
            Value::Object(map) => {
                for val in map.values_mut() {
                    self.rehydrate_json(val);
                }
            }
            _ => {}
        }
    }
}

/// Output of scanning text with [`DlpScanner`].
#[derive(Debug, Clone)]
pub struct DlpScanResult {
    pub hits: Vec<DlpHit>,
    pub redacted_text: String,
    pub map: DlpRedactionMap,
}

impl DlpScanResult {
    pub fn has_hits(&self) -> bool {
        !self.hits.is_empty()
    }

    pub fn hit_count(&self) -> usize {
        self.hits.len()
    }
}

/// Compute Shannon entropy in bits per byte for `text`.
pub fn shannon_entropy(text: &str) -> f64 {
    if text.is_empty() {
        return 0.0;
    }
    let bytes = text.as_bytes();
    let mut counts = [0usize; 256];
    for &b in bytes {
        counts[b as usize] += 1;
    }
    let len = bytes.len() as f64;
    let mut entropy = 0.0;
    for &c in &counts {
        if c > 0 {
            let p = (c as f64) / len;
            entropy -= p * p.log2();
        }
    }
    entropy
}

static PLACEHOLDER_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"<<MYCEL_SEC_\d+>>").expect("valid placeholder regex"));

static PEM_FULL_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----[\s\S]*?-----END (?:[A-Z0-9]+ )?PRIVATE KEY-----",
    )
    .expect("valid pem full regex")
});

static PEM_TRUNCATED_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----(?:\r?\n|\s)+[A-Za-z0-9+/=]{16,}[A-Za-z0-9+/=\r\n\s]*",
    )
    .expect("valid pem truncated regex")
});

static JWT_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")
        .expect("valid jwt regex")
});

static ANTHROPIC_KEY_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"sk-ant-(?:api\d+-|admin\d+-)?[A-Za-z0-9_-]{16,}")
        .expect("valid anthropic key regex")
});

static OPENROUTER_KEY_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"sk-or-(?:v1-)?[A-Za-z0-9_-]{16,}").expect("valid openrouter regex"));

static STRIPE_KEY_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?:sk|rk)_live_[0-9A-Za-z]{16,}").expect("valid stripe key regex"));

static OPENAI_KEY_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"sk-(?:proj-|svcacct-|None-|T3BlbkFJ)?[A-Za-z0-9_-]{20,}")
        .expect("valid openai key regex")
});

static GOOGLE_KEY_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"AIza[0-9A-Za-z_-]{20,}").expect("valid google key regex"));

static GITHUB_CLASSIC_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}").expect("valid github token regex")
});

static GITHUB_PAT_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"github_pat_[A-Za-z0-9_]{20,}").expect("valid github pat regex"));

static AWS_KEY_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?:AKIA|ASIA)[0-9A-Z]{16}").expect("valid aws key regex"));

static SLACK_TOKEN_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"xox[bpars]-[0-9A-Za-z-]{16,}").expect("valid slack token regex"));

static VENICE_KEY_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?:VENICE_INFERENCE_KEY_|venice_)[A-Za-z0-9_-]{16,}")
        .expect("valid venice key regex")
});

static BEARER_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)\bBearer\s+([A-Za-z0-9._~+/=-]{16,})").expect("valid bearer regex")
});

static ENV_ASSIGN_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?im)(?:^|[\s;'"`{,])(?:export\s+)?([A-Za-z0-9_]*(?:API_KEY|APIKEY|SECRET_KEY|SECRET|PASSWORD|PASSWD|TOKEN|AUTH_TOKEN|ACCESS_KEY|PRIVATE_KEY|CLIENT_SECRET|SIGNING_KEY))\s*[:=]\s*(?:"([^"\r\n]{16,})"|'([^'\r\n]{16,})'|([^\s"'#;,\r\n`}]{16,}))"#,
    )
    .expect("valid env assignment regex")
});

static EMAIL_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}").expect("valid email regex")
});

#[derive(Debug, Clone, Copy)]
struct CandidateSpan {
    kind: SecretKind,
    start: usize,
    end: usize,
}

/// Structured DLP scanner configured via [`DlpConfig`].
#[derive(Debug, Clone)]
pub struct DlpScanner {
    config: DlpConfig,
    custom_regexes: Vec<Regex>,
}

impl Default for DlpScanner {
    fn default() -> Self {
        Self::new(DlpConfig::default())
    }
}

impl DlpScanner {
    pub fn new(config: DlpConfig) -> Self {
        let mut custom_regexes = Vec::new();
        for pat in &config.custom_patterns {
            let trimmed = pat.trim();
            if trimmed.is_empty() {
                continue;
            }
            match Regex::new(trimmed) {
                Ok(re) => custom_regexes.push(re),
                Err(err) => {
                    warn!(pattern = %trimmed, error = %err, "Ignoring invalid custom DLP regex");
                }
            }
        }
        Self {
            config,
            custom_regexes,
        }
    }

    pub fn config(&self) -> &DlpConfig {
        &self.config
    }

    /// Scan `text` and return hits, redacted text, and a fresh per-request [`DlpRedactionMap`].
    pub fn scan_str(&self, text: &str) -> DlpScanResult {
        let mut map = DlpRedactionMap::new();
        let (hits, redacted_text) = self.scan_with_map(text, &mut map);
        DlpScanResult {
            hits,
            redacted_text,
            map,
        }
    }

    /// Scan `text` using an existing per-request `map`, preserving placeholder numbering
    /// across multiple fields of the same request.
    pub fn scan_with_map(&self, text: &str, map: &mut DlpRedactionMap) -> (Vec<DlpHit>, String) {
        if !self.config.enabled || text.is_empty() {
            return (Vec::new(), text.to_string());
        }

        let spans = self.collect_spans(text);
        if spans.is_empty() {
            return (Vec::new(), text.to_string());
        }

        let mut hits = Vec::with_capacity(spans.len());
        let mut redacted = String::with_capacity(text.len());
        let mut cursor = 0usize;

        for span in spans {
            let raw = &text[span.start..span.end];
            let placeholder = map.insert_secret(raw);
            redacted.push_str(&text[cursor..span.start]);
            redacted.push_str(&placeholder);
            cursor = span.end;
            hits.push(DlpHit {
                kind: span.kind,
                start: span.start,
                end: span.end,
                placeholder,
            });
        }
        redacted.push_str(&text[cursor..]);

        (hits, redacted)
    }

    /// Scan and redact all string fields in a JSON payload in-place, skipping
    /// binary/base64 image payloads so image data does not false-positive.
    pub fn scan_and_redact_json(&self, value: &mut Value) -> (Vec<DlpHit>, DlpRedactionMap) {
        let mut map = DlpRedactionMap::new();
        let mut hits = Vec::new();
        if self.config.enabled {
            self.walk_json(value, &mut hits, &mut map, false);
        }
        (hits, map)
    }

    fn walk_json(
        &self,
        value: &mut Value,
        hits: &mut Vec<DlpHit>,
        map: &mut DlpRedactionMap,
        skip_binary_field: bool,
    ) {
        match value {
            Value::String(s) => {
                if skip_binary_field || s.starts_with("data:") && s.contains(";base64,") {
                    return;
                }
                let (mut local_hits, redacted) = self.scan_with_map(s, map);
                if !local_hits.is_empty() {
                    *s = redacted;
                    hits.append(&mut local_hits);
                }
            }
            Value::Array(arr) => {
                for item in arr {
                    self.walk_json(item, hits, map, skip_binary_field);
                }
            }
            Value::Object(obj) => {
                let is_binary_block = obj
                    .get("type")
                    .and_then(|v| v.as_str())
                    .is_some_and(|t| matches!(t, "image" | "image_url" | "input_image"));
                for (k, v) in obj.iter_mut() {
                    let skip_child = is_binary_block && (k == "data" || k == "source");
                    self.walk_json(v, hits, map, skip_binary_field || skip_child);
                }
            }
            _ => {}
        }
    }

    fn collect_spans(&self, text: &str) -> Vec<CandidateSpan> {
        // Pre-record existing placeholders so already-redacted regions are never re-flagged.
        let existing_placeholders: Vec<(usize, usize)> = PLACEHOLDER_RE
            .find_iter(text)
            .map(|m| (m.start(), m.end()))
            .collect();

        let mut accepted: Vec<CandidateSpan> = Vec::new();

        let try_push =
            |accepted: &mut Vec<CandidateSpan>, kind: SecretKind, start: usize, end: usize| {
                if start >= end {
                    return;
                }
                if existing_placeholders
                    .iter()
                    .any(|&(ps, pe)| start < pe && end > ps)
                {
                    return;
                }
                if accepted.iter().any(|s| start < s.end && end > s.start) {
                    return;
                }
                accepted.push(CandidateSpan { kind, start, end });
            };

        // 1. PEM private key blocks (highest priority, multi-line)
        for m in PEM_FULL_RE.find_iter(text) {
            try_push(&mut accepted, SecretKind::PemPrivateKey, m.start(), m.end());
        }
        for m in PEM_TRUNCATED_RE.find_iter(text) {
            try_push(&mut accepted, SecretKind::PemPrivateKey, m.start(), m.end());
        }

        // 2. JWTs
        for m in JWT_RE.find_iter(text) {
            if is_boundary_before(text, m.start()) && is_boundary_after(text, m.end()) {
                try_push(&mut accepted, SecretKind::Jwt, m.start(), m.end());
            }
        }

        // 3. Specific provider/API key prefixes (most specific prefixes first)
        for m in ANTHROPIC_KEY_RE.find_iter(text) {
            if is_boundary_before(text, m.start()) {
                try_push(&mut accepted, SecretKind::AnthropicKey, m.start(), m.end());
            }
        }
        for m in OPENROUTER_KEY_RE.find_iter(text) {
            if is_boundary_before(text, m.start()) {
                try_push(&mut accepted, SecretKind::OpenRouterKey, m.start(), m.end());
            }
        }
        for m in STRIPE_KEY_RE.find_iter(text) {
            if is_boundary_before(text, m.start()) {
                try_push(&mut accepted, SecretKind::StripeKey, m.start(), m.end());
            }
        }
        for m in OPENAI_KEY_RE.find_iter(text) {
            let s = m.as_str();
            if !is_boundary_before(text, m.start()) {
                continue;
            }
            if s.starts_with("sk-ant-") || s.starts_with("sk-or-") {
                continue;
            }
            if looks_like_openai_key(s) {
                try_push(&mut accepted, SecretKind::OpenAiKey, m.start(), m.end());
            }
        }
        for m in GOOGLE_KEY_RE.find_iter(text) {
            if is_boundary_before(text, m.start()) {
                try_push(&mut accepted, SecretKind::GoogleKey, m.start(), m.end());
            }
        }
        for m in GITHUB_CLASSIC_RE.find_iter(text) {
            if is_boundary_before(text, m.start()) {
                try_push(&mut accepted, SecretKind::GitHubToken, m.start(), m.end());
            }
        }
        for m in GITHUB_PAT_RE.find_iter(text) {
            if is_boundary_before(text, m.start()) {
                try_push(&mut accepted, SecretKind::GitHubToken, m.start(), m.end());
            }
        }
        for m in AWS_KEY_RE.find_iter(text) {
            if is_boundary_before(text, m.start()) && is_boundary_after(text, m.end()) {
                try_push(&mut accepted, SecretKind::AwsAccessKey, m.start(), m.end());
            }
        }
        for m in SLACK_TOKEN_RE.find_iter(text) {
            if is_boundary_before(text, m.start()) {
                try_push(&mut accepted, SecretKind::SlackToken, m.start(), m.end());
            }
        }
        for m in VENICE_KEY_RE.find_iter(text) {
            let matched = m.as_str();
            let looks_like_key = if matched.starts_with("VENICE_INFERENCE_KEY_") {
                true
            } else {
                // Avoid false-positives on lowercase snake_case tool names like
                // `venice_background_remove` or `venice_image_multi_edit`.
                let suffix = &matched["venice_".len()..];
                suffix
                    .bytes()
                    .any(|b| b.is_ascii_digit() || b.is_ascii_uppercase())
            };
            if looks_like_key && is_boundary_before(text, m.start()) {
                try_push(&mut accepted, SecretKind::VeniceKey, m.start(), m.end());
            }
        }

        // 4. Bearer tokens (only high-entropy / non-placeholder values)
        for caps in BEARER_RE.captures_iter(text) {
            if let Some(tok) = caps.get(1) {
                let val = tok.as_str();
                if !is_placeholder_or_code_expr(val)
                    && shannon_entropy(val) >= self.config.min_entropy
                {
                    try_push(
                        &mut accepted,
                        SecretKind::BearerToken,
                        tok.start(),
                        tok.end(),
                    );
                }
            }
        }

        // 5. High-entropy .env-style secret assignments (len >= 16 and high entropy)
        for caps in ENV_ASSIGN_RE.captures_iter(text) {
            let key_name = caps.get(1).map(|m| m.as_str()).unwrap_or("");
            let val_match = caps.get(2).or_else(|| caps.get(3)).or_else(|| caps.get(4));
            if let Some(m) = val_match {
                let val = m.as_str();
                if val.len() >= 16
                    && !key_name.eq_ignore_ascii_case(val)
                    && !is_placeholder_or_code_expr(val)
                    && !looks_like_prose_sentence(val)
                    && shannon_entropy(val) >= self.config.min_entropy
                {
                    try_push(&mut accepted, SecretKind::EnvSecret, m.start(), m.end());
                }
            }
        }

        // 6. Optional email detection
        if self.config.redact_emails {
            for m in EMAIL_RE.find_iter(text) {
                if is_boundary_before(text, m.start()) {
                    try_push(&mut accepted, SecretKind::Email, m.start(), m.end());
                }
            }
        }

        // 7. Custom user-configured regexes
        for re in &self.custom_regexes {
            for m in re.find_iter(text) {
                try_push(&mut accepted, SecretKind::Custom, m.start(), m.end());
            }
        }

        accepted.sort_by_key(|s| s.start);
        accepted
    }
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_boundary_before(text: &str, start: usize) -> bool {
    if start == 0 {
        return true;
    }
    !is_ident_byte(text.as_bytes()[start - 1])
}

fn is_boundary_after(text: &str, end: usize) -> bool {
    if end >= text.len() {
        return true;
    }
    !is_ident_byte(text.as_bytes()[end])
}

fn looks_like_openai_key(s: &str) -> bool {
    if s.starts_with("sk-proj-")
        || s.starts_with("sk-svcacct-")
        || s.starts_with(concat!("sk-", "T3BlbkFJ"))
    {
        return true;
    }
    let rest = &s[3..];
    let has_digit_or_upper = rest
        .bytes()
        .any(|b| b.is_ascii_digit() || b.is_ascii_uppercase());
    if has_digit_or_upper {
        return true;
    }
    !rest.contains('-') && shannon_entropy(rest) >= 3.4
}

fn is_all_caps_env_var_ref(val: &str) -> bool {
    if !val.contains('_')
        || !val
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
    {
        return false;
    }
    if !val.bytes().any(|b| b.is_ascii_digit()) {
        return true;
    }
    const ENV_SUFFIXES: &[&str] = &[
        "_API_KEY",
        "_APIKEY",
        "_SECRET_KEY",
        "_ACCESS_KEY",
        "_PRIVATE_KEY",
        "_SIGNING_KEY",
        "_CLIENT_SECRET",
        "_AUTH_TOKEN",
        "_SECRET",
        "_PASSWORD",
        "_PASSWD",
        "_TOKEN",
        "_KEY",
        "_ENV",
        "_VAR",
        "_ID",
        "_URL",
        "_URI",
        "_PATH",
    ];
    ENV_SUFFIXES.iter().any(|suffix| val.ends_with(suffix))
}

fn is_placeholder_or_code_expr(val: &str) -> bool {
    if val.starts_with(PLACEHOLDER_PREFIX) {
        return true;
    }
    if val.starts_with('/') || val.starts_with('~') {
        return true;
    }
    if val.contains('(')
        || val.contains(')')
        || val.contains("${")
        || val.contains("{{")
        || val.contains("process.env")
        || val.contains("os.environ")
        || val.contains("std::env")
    {
        return true;
    }
    if (val.starts_with('<') && val.ends_with('>')) || (val.starts_with('[') && val.ends_with(']'))
    {
        return true;
    }
    let lower = val.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return true;
    }
    if is_all_caps_env_var_ref(val) {
        return true;
    }
    if val
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b == b'-' || b == b'_')
    {
        return true;
    }
    const PLACEHOLDER_HINTS: &[&str] = &[
        "your_",
        "your-",
        "replace_",
        "replace-",
        "placeholder",
        "changeme",
        "example",
        "dummy",
        "redacted",
        "not_a_secret",
        "fake_secret",
    ];
    if PLACEHOLDER_HINTS.iter().any(|h| lower.contains(h)) {
        return true;
    }
    let unique_chars: HashSet<u8> = val.bytes().collect();
    unique_chars.len() <= 2
}

fn looks_like_prose_sentence(val: &str) -> bool {
    val.matches(' ').count() >= 2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_provider_and_structured_detectors() {
        let scanner = DlpScanner::default();

        let openai = concat!("sk-", "proj-AbCdEf1234567890GhIjKlMnOpQrStUvWx");
        let anthropic = concat!("sk-", "ant-api03-AbCdEf1234567890GhIjKlMnOpQr");
        let google = concat!("AIza", "SyDaGmWKa4JsXZ-HjGw7ISLn_3namWE");
        let github_ghp = concat!("ghp_", "1234567890abcdefABCDEF1234567890abcd");
        let github_gho = concat!("gho_", "1234567890abcdefABCDEF1234567890abcd");
        let github_pat = concat!("github_pat_", "11ABCDEFG0123456789_abcdefghijklmnop");
        let aws = concat!("AKIA", "IOSFODNN7EXAMPLE");
        let slack_bot = concat!("xoxb-", "123456789012-1234567890123-abcdef1234567890");
        let slack_user = concat!("xoxp-", "123456789012-1234567890123-abcdef1234567890");
        let stripe_sk = concat!("sk_", "live_51AbCdEfGhIjKlMnOpQrStUvWx");
        let stripe_rk = concat!("rk_", "live_51AbCdEfGhIjKlMnOpQrStUvWx");
        let venice = "venice_9f8e7d6c5b4a3210fedcba98";
        let bearer = "Authorization: Bearer 9kP2xQ8vL4nR7wT5yZ1cB6mN3hJ";
        let jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c";
        let pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA7V5f9kLm3nQp2rSt\n-----END RSA PRIVATE KEY-----";
        let env_api_key = "MY_SERVICE_API_KEY=9f8e7d6c5b4a3210fedcba9876543210";
        let env_secret = "APP_SECRET=\"K9#mP2!xQ8vL4nR7wT5\"";
        let env_password = "DB_PASSWORD='P9$vL4nR7wT5yZ1cB6mN3'";
        let env_token = "SERVICE_TOKEN=Q8vL4nR7wT5yZ1cB6mN3hJ9kP2x";

        let cases = vec![
            (openai, SecretKind::OpenAiKey),
            (anthropic, SecretKind::AnthropicKey),
            (google, SecretKind::GoogleKey),
            (github_ghp, SecretKind::GitHubToken),
            (github_gho, SecretKind::GitHubToken),
            (github_pat, SecretKind::GitHubToken),
            (aws, SecretKind::AwsAccessKey),
            (slack_bot, SecretKind::SlackToken),
            (slack_user, SecretKind::SlackToken),
            (stripe_sk, SecretKind::StripeKey),
            (stripe_rk, SecretKind::StripeKey),
            (venice, SecretKind::VeniceKey),
            (bearer, SecretKind::BearerToken),
            (jwt, SecretKind::Jwt),
            (pem, SecretKind::PemPrivateKey),
            (env_api_key, SecretKind::EnvSecret),
            (env_secret, SecretKind::EnvSecret),
            (env_password, SecretKind::EnvSecret),
            (env_token, SecretKind::EnvSecret),
        ];

        for (sample, expected_kind) in cases {
            let res = scanner.scan_str(sample);
            assert_eq!(
                res.hits.len(),
                1,
                "expected 1 hit for sample `{sample}`, got {:?}",
                res.hits
            );
            assert_eq!(res.hits[0].kind, expected_kind, "sample `{sample}`");
            assert!(
                res.redacted_text.contains("<<MYCEL_SEC_1>>"),
                "expected placeholder in `{}`",
                res.redacted_text
            );
            assert_eq!(res.map.rehydrate(&res.redacted_text), sample);
        }
    }

    #[test]
    fn test_zero_false_positives_on_ordinary_coding_prose() {
        let scanner = DlpScanner::default();
        let benign_prompts = [
            "How do I load a .env file in Rust using dotenvy?",
            "Remember never to commit your secret or password to git.",
            "Edit /home/dev/project/src/main.rs to read std::env::var(\"API_KEY\")",
            "const API_KEY = process.env.API_KEY;",
            "let password = read_password_from_tty()?; // handle secret safely",
            "Check ~/.ssh/config for host aliases and .env.example template",
            "API_KEY=your_api_key_here_placeholder",
            "PASSWORD=aaaaaaaaaaaaaaaaaaaa",
            "SECRET=changeme_dummy_value",
            "Bearer <your-token-here>",
            "Use scikit-learn-classification for tabular data",
            "Send email to dev@example.com for support",
        ];

        for prompt in benign_prompts {
            let res = scanner.scan_str(prompt);
            assert!(
                res.hits.is_empty(),
                "false positive on `{prompt}`: {:?}",
                res.hits
            );
            assert_eq!(res.redacted_text, prompt);
        }
    }

    #[test]
    fn test_email_redaction_only_when_enabled() {
        let prompt = "Contact alice@example.com for details.";
        let default_scanner = DlpScanner::default();
        assert!(default_scanner.scan_str(prompt).hits.is_empty());

        let email_scanner = DlpScanner::new(DlpConfig {
            redact_emails: true,
            ..Default::default()
        });
        let res = email_scanner.scan_str(prompt);
        assert_eq!(res.hits.len(), 1);
        assert_eq!(res.hits[0].kind, SecretKind::Email);
        assert_eq!(res.redacted_text, "Contact <<MYCEL_SEC_1>> for details.");
        assert_eq!(res.map.rehydrate(&res.redacted_text), prompt);
    }

    #[test]
    fn test_reversible_multi_secret_redaction_and_rehydration() {
        let scanner = DlpScanner::default();
        let input = "Primary: sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWx, \
                     backup: ghp_1234567890abcdefABCDEF1234567890abcd, \
                     repeat: sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWx";

        let res = scanner.scan_str(input);
        assert_eq!(res.hits.len(), 3);
        assert_eq!(res.map.len(), 2);
        assert_eq!(
            res.redacted_text,
            "Primary: <<MYCEL_SEC_1>>, backup: <<MYCEL_SEC_2>>, repeat: <<MYCEL_SEC_1>>"
        );
        assert!(!res.redacted_text.contains("sk-proj-"));
        assert!(!res.redacted_text.contains("ghp_"));

        // DlpHit and Debug output of DlpRedactionMap must never contain raw secret values.
        let hit_json = serde_json::to_string(&res.hits).unwrap();
        assert!(!hit_json.contains("AbCdEf1234567890"));
        assert!(!hit_json.contains("1234567890abcdef"));
        let map_dbg = format!("{:?}", res.map);
        assert!(!map_dbg.contains("AbCdEf1234567890"));

        // Rehydration restores original secrets cleanly.
        let model_reply = "Both <<MYCEL_SEC_1>> and <<MYCEL_SEC_2>> look valid.";
        assert_eq!(
            res.map.rehydrate(model_reply),
            "Both sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWx and ghp_1234567890abcdefABCDEF1234567890abcd look valid."
        );

        // Re-scanning already-redacted text produces 0 hits.
        assert!(scanner.scan_str(&res.redacted_text).hits.is_empty());
    }

    #[test]
    fn test_json_scan_skips_base64_images_and_rehydrates_safely() {
        let scanner = DlpScanner::default();
        let mut payload = serde_json::json!({
            "model": "gpt-4o",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": "Use key AKIAIOSFODNN7EXAMPLE" },
                        { "type": "image_url", "image_url": { "url": "data:image/png;base64,AKIAIOSFODNN7EXAMPLE" } }
                    ]
                }
            ]
        });

        let (hits, map) = scanner.scan_and_redact_json(&mut payload);
        assert_eq!(hits.len(), 1);
        assert_eq!(
            payload["messages"][0]["content"][0]["text"],
            "Use key <<MYCEL_SEC_1>>"
        );
        assert_eq!(
            payload["messages"][0]["content"][1]["image_url"]["url"],
            "data:image/png;base64,AKIAIOSFODNN7EXAMPLE"
        );

        let mut reply = serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "Rotated <<MYCEL_SEC_1>>."
                }
            }]
        });
        map.rehydrate_json(&mut reply);
        assert_eq!(
            reply["choices"][0]["message"]["content"],
            "Rotated AKIAIOSFODNN7EXAMPLE."
        );
    }

    #[test]
    fn test_env_secret_no_false_positives_on_paths_urls_env_refs_or_lowercase_words() {
        let scanner = DlpScanner::default();

        let benign_system_prompt_snippets = [
            "TOKEN=/var/run/secrets/kubernetes.io/serviceaccount/token",
            "PRIVATE_KEY=~/.ssh/id_ed25519_key",
            "AUTH_TOKEN=\"/Users/dev/.config/fylgia/proxy.token\"",
            "API_KEY=ANTHROPIC_API_KEY",
            "FOO_API_KEY=FOO_API_KEY",
            "ACCESS_TOKEN=OAUTH2_ACCESS_TOKEN",
            "CLIENT_SECRET=GITHUB_OAUTH_CLIENT_SECRET",
            "TOKEN=https://console.anthropic.com/settings/keys",
            "API_KEY=\"http://127.0.0.1:11435/v1/chat/completions\"",
            "SECRET=my-secret-token-name",
            "AUTH_TOKEN=fylgia_local_proxy_token_name",
        ];

        for sample in benign_system_prompt_snippets {
            let res = scanner.scan_str(sample);
            assert!(
                res.hits.is_empty(),
                "unexpected DLP false positive on `{sample}`: {:?}",
                res.hits
            );
        }

        // Real high-entropy .env secrets must still be detected
        let real_secrets = [
            "MY_SERVICE_API_KEY=9f8e7d6c5b4a3210fedcba9876543210",
            "APP_SECRET=\"K9#mP2!xQ8vL4nR7wT5\"",
            "SERVICE_TOKEN=Q8vL4nR7wT5yZ1cB6mN3hJ9kP2x",
        ];
        for secret in real_secrets {
            let res = scanner.scan_str(secret);
            assert_eq!(
                res.hits.len(),
                1,
                "expected 1 EnvSecret hit for `{secret}`, got {:?}",
                res.hits
            );
            assert_eq!(res.hits[0].kind, SecretKind::EnvSecret);
        }
    }
}
