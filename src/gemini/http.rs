use std::collections::BTreeMap;
use std::fmt;
use std::pin::Pin;
use std::sync::{Arc, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use futures_core::Stream;
use futures_util::StreamExt;
use http::HeaderMap;
use reqwest::header::{HeaderName, HeaderValue, ACCEPT_ENCODING, COOKIE, LOCATION, SET_COOKIE, USER_AGENT};
use reqwest::{Method, Url};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

pub const DEFAULT_USER_AGENT: &str =
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

const SENSITIVE_HEADER_NAMES: &[&str] = &[
    "cookie",
    "set-cookie",
    "authorization",
    "proxy-authorization",
    "x-client-data",
];

const SENSITIVE_COOKIE_NAMES: &[&str] = &[
    "__Secure-1PSIDTS",
    "__Secure-1PSIDCC",
    "__Secure-1PAPISID",
    "__Secure-1PSID",
    "__Secure-3PSIDTS",
    "__Secure-3PSIDCC",
    "__Secure-3PAPISID",
    "__Secure-3PSID",
    "SIDCC",
    "SAPISID",
    "APISID",
    "HSID",
    "SSID",
    "SID",
    "NID",
    "AEC",
    "COMPASS",
];

const SENSITIVE_WIZ_KEYS: &[&str] = &["SNlM0e", "FdrFJe", "oPEP7c", "S06Grb"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeminiErrorCode {
    AuthMissing,
    AuthExpired,
    RateLimit,
    UpstreamError,
    ProtocolError,
    NetworkError,
    Aborted,
}

impl GeminiErrorCode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::AuthMissing => "auth_missing",
            Self::AuthExpired => "auth_expired",
            Self::RateLimit => "rate_limit",
            Self::UpstreamError => "upstream_error",
            Self::ProtocolError => "protocol_error",
            Self::NetworkError => "network_error",
            Self::Aborted => "aborted",
        }
    }

    pub fn default_status(&self) -> u16 {
        match self {
            Self::AuthMissing | Self::AuthExpired => 401,
            Self::RateLimit => 429,
            Self::UpstreamError | Self::ProtocolError | Self::NetworkError => 502,
            Self::Aborted => 499,
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct GeminiError {
    pub message: String,
    pub code: GeminiErrorCode,
    pub status: u16,
    pub upstream_status: Option<u16>,
}

impl GeminiError {
    pub fn new(code: GeminiErrorCode, message: impl Into<String>) -> Self {
        let safe_message = redact_secrets(&message.into());
        Self {
            message: safe_message,
            code,
            status: code.default_status(),
            upstream_status: None,
        }
    }

    pub fn with_status(mut self, status: u16) -> Self {
        self.status = status;
        self
    }

    pub fn with_upstream_status(mut self, upstream_status: u16) -> Self {
        self.upstream_status = Some(upstream_status);
        self
    }
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn is_cookie_value_terminator(b: u8) -> bool {
    b.is_ascii_whitespace() || matches!(b, b';' | b'"' | b'\'' | b'&' | b',' | b')')
}

fn is_param_value_terminator(b: u8) -> bool {
    b.is_ascii_whitespace() || matches!(b, b'&' | b'"' | b'\'' | b';' | b')' | b',')
}

fn is_email_local_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'%' | b'+' | b'-')
}

fn is_email_domain_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-')
}

fn redact_header_lines(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut start = 0;
    let bytes = input.as_bytes();
    while start < bytes.len() {
        let mut end = start;
        while end < bytes.len() && bytes[end] != b'\n' {
            end += 1;
        }
        let has_nl = end < bytes.len() && bytes[end] == b'\n';
        let line = &input[start..end];
        let trimmed = line.trim_start();
        let leading_ws = line.len() - trimmed.len();

        let mut redacted_line = false;
        if let Some(colon_rel) = trimmed.find(':') {
            let name = trimmed[..colon_rel].trim();
            if SENSITIVE_HEADER_NAMES
                .iter()
                .any(|h| name.eq_ignore_ascii_case(h))
            {
                let prefix_end = leading_ws + colon_rel + 1;
                out.push_str(&line[..prefix_end]);
                out.push_str(" <REDACTED>");
                if line.ends_with('\r') {
                    out.push('\r');
                }
                redacted_line = true;
            }
        }
        if !redacted_line {
            out.push_str(line);
        }
        if has_nl {
            out.push('\n');
            start = end + 1;
        } else {
            break;
        }
    }
    out
}

fn redact_named_assignments(input: &str, names: &[&str], query_boundary: bool) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let mut matched_len = None;
        for &name in names {
            let nlen = name.len();
            if i + nlen < bytes.len()
                && bytes[i + nlen] == b'='
                && input
                    .get(i..i + nlen)
                    .is_some_and(|s| s.eq_ignore_ascii_case(name))
            {
                let boundary_ok = if i == 0 {
                    true
                } else if query_boundary {
                    matches!(bytes[i - 1], b'?' | b'&' | b' ' | b'\t' | b'\n' | b'\r' | b'"' | b'\'')
                } else {
                    !is_word_byte(bytes[i - 1])
                };

                if boundary_ok {
                    matched_len = Some(nlen);
                    break;
                }
            }
        }

        if let Some(nlen) = matched_len {
            out.push_str(&input[i..i + nlen + 1]);
            out.push_str("<REDACTED>");
            let mut j = i + nlen + 1;
            let stop_fn = if query_boundary {
                is_param_value_terminator
            } else {
                is_cookie_value_terminator
            };
            while j < bytes.len() && !stop_fn(bytes[j]) {
                j += 1;
            }
            i = j;
        } else {
            let ch = input[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn redact_wiz_json_fields(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let mut handled = false;
        if bytes[i] == b'"' {
            for &key in SENSITIVE_WIZ_KEYS {
                let pat = format!("\"{key}\"");
                if input[i..].starts_with(&pat) {
                    let mut j = i + pat.len();
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j] == b':' {
                        j += 1;
                        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                            j += 1;
                        }
                        if j < bytes.len() && bytes[j] == b'"' {
                            out.push_str(&input[i..=j]);
                            out.push_str("<REDACTED>\"");
                            j += 1;
                            let mut escaped = false;
                            while j < bytes.len() {
                                if escaped {
                                    escaped = false;
                                } else if bytes[j] == b'\\' {
                                    escaped = true;
                                } else if bytes[j] == b'"' {
                                    j += 1;
                                    break;
                                }
                                j += 1;
                            }
                            i = j;
                            handled = true;
                            break;
                        }
                    }
                }
            }
        }
        if !handled {
            let ch = input[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn redact_sapisidhash(input: &str) -> String {
    let prefixes = ["SAPISID1PHASH", "SAPISID3PHASH", "SAPISIDHASH"];
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let mut matched = None;
        for &p in &prefixes {
            if i + p.len() < bytes.len()
                && input
                    .get(i..i + p.len())
                    .is_some_and(|s| s.eq_ignore_ascii_case(p))
                && (i == 0 || !is_word_byte(bytes[i - 1]))
                && bytes[i + p.len()].is_ascii_whitespace()
            {
                matched = Some(p.len());
                break;
            }
        }

        if let Some(plen) = matched {
            out.push_str("SAPISIDHASH <REDACTED>");
            let mut j = i + plen;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            while j < bytes.len() && !is_cookie_value_terminator(bytes[j]) {
                j += 1;
            }
            i = j;
        } else {
            let ch = input[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn redact_bang_tokens(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'!' {
            let mut j = i + 1;
            while j < bytes.len() && is_word_byte(bytes[j]) {
                j += 1;
            }
            if j - (i + 1) >= 40 {
                out.push_str("<REDACTED_TOKEN>");
                i = j;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_emails(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'@' && i > 0 && i + 1 < bytes.len() {
            let mut start = i;
            while start > 0 && is_email_local_byte(bytes[start - 1]) {
                start -= 1;
            }
            let mut end = i + 1;
            while end < bytes.len() && is_email_domain_byte(bytes[end]) {
                end += 1;
            }
            let local = &input[start..i];
            let domain = &input[i + 1..end];
            if !local.is_empty() && domain.contains('.') {
                if let Some((_, tld)) = domain.rsplit_once('.') {
                    if tld.len() >= 2 && tld.bytes().all(|b| b.is_ascii_alphabetic()) {
                        spans.push((start, end));
                        i = end;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }

    if spans.is_empty() {
        return input.to_string();
    }

    let mut out = String::with_capacity(input.len());
    let mut last = 0;
    for (s, e) in spans {
        if s >= last {
            out.push_str(&input[last..s]);
            out.push_str("<REDACTED_EMAIL>");
            last = e;
        }
    }
    out.push_str(&input[last..]);
    out
}

/// Redacts cookies, SNlM0e/at tokens, f.sid values, auth headers, BotGuard tokens, and emails.
pub fn redact_secrets(input: &str) -> String {
    if input.is_empty() {
        return String::new();
    }
    let s = redact_header_lines(input);
    let s = redact_named_assignments(&s, SENSITIVE_COOKIE_NAMES, false);
    let s = redact_named_assignments(&s, &["at", "f.sid", "auth"], true);
    let s = redact_wiz_json_fields(&s);
    let s = redact_sapisidhash(&s);
    let s = redact_bang_tokens(&s);
    redact_emails(&s)
}

/// Returns a safe copy of a headers map with sensitive header values masked.
pub fn redact_headers(headers: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    headers
        .iter()
        .map(|(k, v)| {
            if SENSITIVE_HEADER_NAMES
                .iter()
                .any(|s| k.eq_ignore_ascii_case(s))
            {
                (k.clone(), "<REDACTED>".to_string())
            } else {
                (k.clone(), redact_secrets(v))
            }
        })
        .collect()
}

/// Parses an IMF-fixdate / RFC 1123 HTTP date (e.g. `Thu, 01 Jan 1970 00:00:00 GMT`) into Unix epoch seconds.
fn parse_http_date_epoch(raw: &str) -> Option<i64> {
    let s = raw.trim();
    let after_comma = s.split_once(',').map(|(_, rest)| rest.trim()).unwrap_or(s);
    let parts: Vec<&str> = after_comma
        .split(|c: char| c.is_ascii_whitespace() || c == '-')
        .filter(|p| !p.is_empty())
        .collect();
    if parts.len() < 4 {
        return None;
    }

    let day: i64 = parts[0].parse().ok()?;
    let month: i64 = match parts[1].to_ascii_lowercase().as_str() {
        "jan" => 1,
        "feb" => 2,
        "mar" => 3,
        "apr" => 4,
        "may" => 5,
        "jun" => 6,
        "jul" => 7,
        "aug" => 8,
        "sep" => 9,
        "oct" => 10,
        "nov" => 11,
        "dec" => 12,
        _ => return None,
    };
    let mut year: i64 = parts[2].parse().ok()?;
    if year < 100 {
        year += if year >= 70 { 1900 } else { 2000 };
    }
    let time_parts: Vec<&str> = parts[3].split(':').collect();
    if time_parts.len() != 3 {
        return None;
    }
    let hour: i64 = time_parts[0].parse().ok()?;
    let minute: i64 = time_parts[1].parse().ok()?;
    let second: i64 = time_parts[2].parse().ok()?;

    // Howard Hinnant civil-to-days algorithm (days since 1970-01-01)
    let y = year - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;

    Some(days * 86400 + hour * 3600 + minute * 60 + second)
}

/// Thread-safe in-memory cookie jar. `Debug` intentionally redacts cookie values.
pub struct CookieJar {
    cookies: RwLock<BTreeMap<String, String>>,
}

impl fmt::Debug for CookieJar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CookieJar")
            .field("names", &self.cookie_names())
            .finish()
    }
}

impl Default for CookieJar {
    fn default() -> Self {
        Self::new(None)
    }
}

impl CookieJar {
    pub fn new(initial_cookie_header: Option<&str>) -> Self {
        let jar = Self {
            cookies: RwLock::new(BTreeMap::new()),
        };
        if let Some(header) = initial_cookie_header {
            jar.set_from_header(header);
        }
        jar
    }

    pub fn len(&self) -> usize {
        self.cookies.read().map(|g| g.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn has(&self, name: &str) -> bool {
        self.cookies
            .read()
            .map(|g| g.contains_key(name))
            .unwrap_or(false)
    }

    pub fn get(&self, name: &str) -> Option<String> {
        self.cookies.read().ok()?.get(name).cloned()
    }

    pub fn set(&self, name: impl Into<String>, value: impl Into<String>) {
        let key = name.into().trim().to_string();
        if key.is_empty() {
            return;
        }
        if let Ok(mut guard) = self.cookies.write() {
            guard.insert(key, value.into());
        }
    }

    pub fn delete(&self, name: &str) {
        if let Ok(mut guard) = self.cookies.write() {
            guard.remove(name);
        }
    }

    pub fn cookie_names(&self) -> Vec<String> {
        self.cookies
            .read()
            .map(|g| g.keys().cloned().collect())
            .unwrap_or_default()
    }

    pub fn snapshot(&self) -> BTreeMap<String, String> {
        self.cookies
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn set_from_header(&self, cookie_header: &str) {
        if let Ok(mut guard) = self.cookies.write() {
            for part in cookie_header.split(';') {
                let trimmed = part.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Some((raw_name, raw_val)) = trimmed.split_once('=') {
                    let name = raw_name.trim();
                    let val = raw_val.trim();
                    if !name.is_empty() {
                        guard.insert(name.to_string(), val.to_string());
                    }
                }
            }
        }
    }

    pub fn merge_set_cookie(&self, set_cookie_headers: &[&str]) {
        let now_epoch = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        if let Ok(mut guard) = self.cookies.write() {
            for raw in set_cookie_headers {
                let mut segments = raw.split(';');
                let Some(first) = segments.next() else {
                    continue;
                };
                let pair = first.trim();
                let Some((raw_name, raw_val)) = pair.split_once('=') else {
                    continue;
                };
                let name = raw_name.trim();
                let value = raw_val.trim();
                if name.is_empty() {
                    continue;
                }

                let mut expired = false;
                for attr in segments {
                    let attr = attr.trim();
                    let (a_name, a_val) = match attr.split_once('=') {
                        Some((k, v)) => (k.trim(), v.trim()),
                        None => (attr, ""),
                    };
                    if a_name.eq_ignore_ascii_case("max-age") {
                        if let Ok(secs) = a_val.parse::<i64>() {
                            if secs <= 0 {
                                expired = true;
                            }
                        }
                    } else if a_name.eq_ignore_ascii_case("expires") {
                        if let Some(exp) = parse_http_date_epoch(a_val) {
                            if exp <= now_epoch {
                                expired = true;
                            }
                        }
                    }
                }

                if expired {
                    guard.remove(name);
                } else {
                    guard.insert(name.to_string(), value.to_string());
                }
            }
        }
    }

    pub fn to_header(&self) -> Option<String> {
        let guard = self.cookies.read().ok()?;
        if guard.is_empty() {
            return None;
        }
        let joined = guard
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join("; ");
        Some(joined)
    }
}

fn is_login_redirect_url(url: &Url) -> bool {
    let host = url.host_str().unwrap_or("").to_ascii_lowercase();
    if host == "accounts.google.com" || host == "accounts.youtube.com" {
        return true;
    }
    if host.ends_with(".google.com") {
        let path = url.path().to_ascii_lowercase();
        if path.contains("/servicelogin")
            || path.contains("/accountchooser")
            || path.contains("/interactivelogin")
        {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone)]
pub struct HttpRequestOptions {
    pub method: Method,
    pub headers: BTreeMap<String, String>,
    pub body: Option<Bytes>,
    pub timeout_ms: Option<u64>,
    pub cancel: Option<CancellationToken>,
    pub follow_redirects: bool,
    pub max_redirects: usize,
}

impl Default for HttpRequestOptions {
    fn default() -> Self {
        Self {
            method: Method::GET,
            headers: BTreeMap::new(),
            body: None,
            timeout_ms: None,
            cancel: None,
            follow_redirects: true,
            max_redirects: 5,
        }
    }
}

pub type ByteStream = Pin<Box<dyn Stream<Item = Result<Bytes, GeminiError>> + Send>>;

pub struct HttpStreamResponse {
    pub status: u16,
    pub headers: HeaderMap,
    pub url: String,
    pub stream: ByteStream,
}

pub struct HttpTextResponse {
    pub status: u16,
    pub headers: HeaderMap,
    pub url: String,
    pub text: String,
}

impl fmt::Debug for HttpTextResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpTextResponse")
            .field("status", &self.status)
            .field("url", &redact_secrets(&self.url))
            .field("text_len", &self.text.len())
            .finish()
    }
}

#[derive(Debug, Clone)]
pub struct GeminiHttpClient {
    client: reqwest::Client,
    cookie_jar: Arc<CookieJar>,
    max_header_size: usize,
    default_timeout_ms: u64,
}

impl GeminiHttpClient {
    pub fn new(
        cookie_header: Option<&str>,
        max_header_size: usize,
        default_timeout_ms: u64,
    ) -> Result<Self, GeminiError> {
        let h2_max_headers = max_header_size.clamp(65_536, u32::MAX as usize) as u32;
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .http2_adaptive_window(true)
            .http2_max_header_list_size(h2_max_headers)
            .build()
            .map_err(|err| {
                GeminiError::new(
                    GeminiErrorCode::NetworkError,
                    format!("Failed to initialize HTTP client: {err}"),
                )
            })?;

        Ok(Self {
            client,
            cookie_jar: Arc::new(CookieJar::new(cookie_header)),
            max_header_size,
            default_timeout_ms,
        })
    }

    pub fn has_cookies(&self) -> bool {
        !self.cookie_jar.is_empty()
    }

    pub fn cookie_jar(&self) -> &Arc<CookieJar> {
        &self.cookie_jar
    }

    pub fn max_header_size(&self) -> usize {
        self.max_header_size
    }

    pub async fn request_stream(
        &self,
        raw_url: &str,
        opts: HttpRequestOptions,
    ) -> Result<HttpStreamResponse, GeminiError> {
        let mut current_url = Url::parse(raw_url).map_err(|err| {
            GeminiError::new(
                GeminiErrorCode::NetworkError,
                format!("Invalid request URL: {err}"),
            )
        })?;
        let mut current_method = opts.method;
        let mut current_body = opts.body;
        let timeout_ms = opts.timeout_ms.unwrap_or(self.default_timeout_ms);
        let deadline = if timeout_ms > 0 {
            Some(Instant::now() + Duration::from_millis(timeout_ms))
        } else {
            None
        };
        let cancel = opts.cancel;
        let mut redirects = 0usize;

        loop {
            if cancel.as_ref().is_some_and(CancellationToken::is_cancelled) {
                return Err(GeminiError::new(
                    GeminiErrorCode::Aborted,
                    "Request aborted by client.",
                ));
            }

            let mut req_headers = HeaderMap::new();
            let mut has_ua = false;
            let mut has_ae = false;
            let mut has_cookie = false;

            for (k, v) in &opts.headers {
                if k.eq_ignore_ascii_case("user-agent") {
                    has_ua = true;
                } else if k.eq_ignore_ascii_case("accept-encoding") {
                    has_ae = true;
                } else if k.eq_ignore_ascii_case("cookie") {
                    has_cookie = true;
                }
                let name = HeaderName::from_bytes(k.as_bytes()).map_err(|err| {
                    GeminiError::new(
                        GeminiErrorCode::ProtocolError,
                        format!("Invalid request header name: {err}"),
                    )
                })?;
                let val = HeaderValue::from_str(v).map_err(|err| {
                    GeminiError::new(
                        GeminiErrorCode::ProtocolError,
                        format!("Invalid request header value: {err}"),
                    )
                })?;
                req_headers.insert(name, val);
            }

            if !has_ua {
                req_headers.insert(USER_AGENT, HeaderValue::from_static(DEFAULT_USER_AGENT));
            }
            if !has_ae {
                req_headers.insert(ACCEPT_ENCODING, HeaderValue::from_static("br, gzip, deflate"));
            }
            if !has_cookie {
                if let Some(cookie_str) = self.cookie_jar.to_header() {
                    if let Ok(val) = HeaderValue::from_str(&cookie_str) {
                        req_headers.insert(COOKIE, val);
                    }
                }
            }

            let mut builder = self
                .client
                .request(current_method.clone(), current_url.clone())
                .headers(req_headers);
            if let Some(ref body_bytes) = current_body {
                builder = builder.body(body_bytes.clone());
            }

            let send_fut = builder.send();
            let resp = self
                .await_with_timeout_and_cancel(send_fut, deadline, cancel.as_ref(), timeout_ms)
                .await?;

            // Merge Set-Cookie headers on every hop
            let set_cookies: Vec<String> = resp
                .headers()
                .get_all(SET_COOKIE)
                .iter()
                .filter_map(|v| v.to_str().ok().map(str::to_string))
                .collect();
            if !set_cookies.is_empty() {
                let refs: Vec<&str> = set_cookies.iter().map(String::as_str).collect();
                self.cookie_jar.merge_set_cookie(&refs);
            }

            let status = resp.status().as_u16();
            let is_redirect = matches!(status, 301 | 302 | 303 | 307 | 308);

            if is_redirect {
                if let Some(loc_val) = resp.headers().get(LOCATION).and_then(|v| v.to_str().ok()) {
                    let next_url = current_url.join(loc_val).map_err(|err| {
                        GeminiError::new(
                            GeminiErrorCode::UpstreamError,
                            format!("Invalid redirect location from Gemini upstream: {err}"),
                        )
                        .with_upstream_status(status)
                    })?;

                    if is_login_redirect_url(&next_url) {
                        return Err(GeminiError::new(
                            GeminiErrorCode::AuthExpired,
                            "Gemini redirected to Google sign-in (accounts.google.com); session cookies are missing or expired.",
                        )
                        .with_upstream_status(status));
                    }

                    if !opts.follow_redirects {
                        return Err(GeminiError::new(
                            GeminiErrorCode::UpstreamError,
                            format!("Unexpected HTTP {status} redirect from Gemini upstream."),
                        )
                        .with_upstream_status(status));
                    }

                    redirects += 1;
                    if redirects > opts.max_redirects {
                        return Err(GeminiError::new(
                            GeminiErrorCode::UpstreamError,
                            format!("Too many redirects ({}) from Gemini upstream.", opts.max_redirects),
                        )
                        .with_upstream_status(status));
                    }

                    if status == 303 || ((status == 301 || status == 302) && current_method == Method::POST) {
                        current_method = Method::GET;
                        current_body = None;
                    }
                    current_url = next_url;
                    continue;
                }
            }

            let headers = resp.headers().clone();
            let final_url = resp.url().to_string();
            let raw_stream = resp.bytes_stream();

            let cancel_clone = cancel.clone();
            let stream = futures_util::stream::unfold(
                (raw_stream, cancel_clone, deadline, timeout_ms, false),
                |(mut inner, cancel, deadline, timeout_ms, done)| async move {
                    if done {
                        return None;
                    }
                    if cancel.as_ref().is_some_and(CancellationToken::is_cancelled) {
                        return Some((
                            Err(GeminiError::new(
                                GeminiErrorCode::Aborted,
                                "Request aborted by client.",
                            )),
                            (inner, cancel, deadline, timeout_ms, true),
                        ));
                    }

                    let next_item = match (&cancel, deadline) {
                        (Some(tok), Some(dl)) => {
                            tokio::select! {
                                biased;
                                _ = tok.cancelled() => {
                                    return Some((
                                        Err(GeminiError::new(GeminiErrorCode::Aborted, "Request aborted by client.")),
                                        (inner, cancel, deadline, timeout_ms, true),
                                    ));
                                }
                                res = tokio::time::timeout_at(dl, inner.next()) => {
                                    match res {
                                        Ok(item) => item,
                                        Err(_) => {
                                            return Some((
                                                Err(GeminiError::new(
                                                    GeminiErrorCode::NetworkError,
                                                    format!("Upstream stream timed out after {timeout_ms}ms."),
                                                )),
                                                (inner, cancel, deadline, timeout_ms, true),
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                        (Some(tok), None) => {
                            tokio::select! {
                                biased;
                                _ = tok.cancelled() => {
                                    return Some((
                                        Err(GeminiError::new(GeminiErrorCode::Aborted, "Request aborted by client.")),
                                        (inner, cancel, deadline, timeout_ms, true),
                                    ));
                                }
                                item = inner.next() => item,
                            }
                        }
                        (None, Some(dl)) => match tokio::time::timeout_at(dl, inner.next()).await {
                            Ok(item) => item,
                            Err(_) => {
                                return Some((
                                    Err(GeminiError::new(
                                        GeminiErrorCode::NetworkError,
                                        format!("Upstream stream timed out after {timeout_ms}ms."),
                                    )),
                                    (inner, cancel, deadline, timeout_ms, true),
                                ));
                            }
                        },
                        (None, None) => inner.next().await,
                    };

                    match next_item {
                        Some(Ok(bytes)) => {
                            Some((Ok(bytes), (inner, cancel, deadline, timeout_ms, false)))
                        }
                        Some(Err(err)) => {
                            let gerr = GeminiError::new(
                                GeminiErrorCode::NetworkError,
                                format!("Failed to read Gemini response stream: {err}"),
                            );
                            Some((Err(gerr), (inner, cancel, deadline, timeout_ms, true)))
                        }
                        None => None,
                    }
                },
            );

            return Ok(HttpStreamResponse {
                status,
                headers,
                url: final_url,
                stream: Box::pin(stream),
            });
        }
    }

    pub async fn request_text(
        &self,
        raw_url: &str,
        opts: HttpRequestOptions,
    ) -> Result<HttpTextResponse, GeminiError> {
        let mut resp = self.request_stream(raw_url, opts).await?;
        let mut buf = Vec::new();
        while let Some(chunk) = resp.stream.next().await {
            buf.extend_from_slice(&chunk?);
        }
        let text = String::from_utf8(buf).map_err(|err| {
            GeminiError::new(
                GeminiErrorCode::ProtocolError,
                format!("Invalid UTF-8 in Gemini response body: {err}"),
            )
        })?;
        Ok(HttpTextResponse {
            status: resp.status,
            headers: resp.headers,
            url: resp.url,
            text,
        })
    }

    async fn await_with_timeout_and_cancel<F>(
        &self,
        fut: F,
        deadline: Option<Instant>,
        cancel: Option<&CancellationToken>,
        timeout_ms: u64,
    ) -> Result<reqwest::Response, GeminiError>
    where
        F: std::future::Future<Output = Result<reqwest::Response, reqwest::Error>>,
    {
        let res = match (cancel, deadline) {
            (Some(tok), Some(dl)) => {
                tokio::select! {
                    biased;
                    _ = tok.cancelled() => {
                        return Err(GeminiError::new(GeminiErrorCode::Aborted, "Request aborted by client."));
                    }
                    r = tokio::time::timeout_at(dl, fut) => {
                        r.map_err(|_| GeminiError::new(
                            GeminiErrorCode::NetworkError,
                            format!("Upstream request timed out after {timeout_ms}ms."),
                        ))?
                    }
                }
            }
            (Some(tok), None) => {
                tokio::select! {
                    biased;
                    _ = tok.cancelled() => {
                        return Err(GeminiError::new(GeminiErrorCode::Aborted, "Request aborted by client."));
                    }
                    r = fut => r,
                }
            }
            (None, Some(dl)) => tokio::time::timeout_at(dl, fut).await.map_err(|_| {
                GeminiError::new(
                    GeminiErrorCode::NetworkError,
                    format!("Upstream request timed out after {timeout_ms}ms."),
                )
            })?,
            (None, None) => fut.await,
        };

        res.map_err(|err| {
            if err.is_timeout() {
                GeminiError::new(
                    GeminiErrorCode::NetworkError,
                    format!("Upstream request timed out after {timeout_ms}ms."),
                )
            } else {
                let mut detail = format!("{err}");
                let mut src = std::error::Error::source(&err);
                while let Some(cause) = src {
                    detail.push_str(": ");
                    detail.push_str(&cause.to_string());
                    src = cause.source();
                }
                GeminiError::new(
                    GeminiErrorCode::NetworkError,
                    format!("Upstream network request failed: {detail}"),
                )
            }
        })
    }
}
