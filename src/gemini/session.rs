use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;

use reqwest::{Method, Url};
use serde_json::Value;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use super::framing::parse_gemini_response_sync;
use super::http::{
    CookieJar, GeminiError, GeminiErrorCode, GeminiHttpClient, HttpRequestOptions,
    DEFAULT_USER_AGENT,
};

pub const DEFAULT_BL: &str = "boq_gemini-web-uiserver_20261218.08_p0";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HarMessage {
    pub prompt: String,
    pub model_id: Option<String>,
    pub authuser: Option<u32>,
    pub conversation_id: Option<String>,
    pub response_text: Option<String>,
    pub timestamp: Option<String>,
}

#[derive(Clone, PartialEq, Eq)]
pub struct HarSession {
    pub cookie_header: Option<String>,
    pub cookies: BTreeMap<String, String>,
    pub authuser: Option<u32>,
    pub detected_sanitized: bool,
    pub messages: Vec<HarMessage>,
}

impl fmt::Debug for HarSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cookie_names: Vec<&String> = self.cookies.keys().collect();
        f.debug_struct("HarSession")
            .field("has_cookie_header", &self.cookie_header.is_some())
            .field("cookie_names", &cookie_names)
            .field("authuser", &self.authuser)
            .field("detected_sanitized", &self.detected_sanitized)
            .field("messages", &self.messages)
            .finish()
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct WizGlobalData {
    pub snlm0e: Option<String>,
    pub bl: Option<String>,
    pub f_sid: Option<String>,
    pub base_path: Option<String>,
    pub logged_in: bool,
}

impl fmt::Debug for WizGlobalData {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WizGlobalData")
            .field("has_snlm0e", &self.snlm0e.is_some())
            .field("bl", &self.bl)
            .field("has_f_sid", &self.f_sid.is_some())
            .field("base_path", &self.base_path)
            .field("logged_in", &self.logged_in)
            .finish()
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct SessionTokens {
    pub snlm0e: String,
    pub bl: String,
    pub f_sid: String,
    pub base_path: String,
}

impl fmt::Debug for SessionTokens {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionTokens")
            .field("snlm0e", &"<REDACTED>")
            .field("bl", &self.bl)
            .field("f_sid", &"<REDACTED>")
            .field("base_path", &self.base_path)
            .finish()
    }
}

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;

    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\r' | b'\n' | b' ' | b'\t' => continue,
            _ => return None,
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}

fn extract_authuser_from_url(url: &Url) -> Option<u32> {
    let path = url.path();
    if let Some(rest) = path.strip_prefix("/u/") {
        let seg = rest.split('/').next().unwrap_or("");
        if !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(n) = seg.parse::<u32>() {
                return Some(n);
            }
        }
    }
    for (k, v) in url.query_pairs() {
        if k == "authuser" && !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(n) = v.parse::<u32>() {
                return Some(n);
            }
        }
    }
    None
}

fn get_har_header<'a>(headers: Option<&'a [Value]>, target_lower: &str) -> Option<&'a str> {
    let list = headers?;
    for h in list {
        let name = h.get("name").and_then(Value::as_str)?;
        if name.eq_ignore_ascii_case(target_lower) {
            return h.get("value").and_then(Value::as_str);
        }
    }
    None
}

fn extract_model_id_from_har_headers(headers: Option<&[Value]>) -> Option<String> {
    let raw = get_har_header(headers, "x-goog-ext-525001261-jspb")?;
    let val: Value = serde_json::from_str(raw).ok()?;
    let id = val.as_array()?.get(4)?.as_str()?;
    (!id.is_empty()).then(|| id.to_string())
}

fn decode_har_response_text(content: Option<&Value>) -> String {
    let Some(obj) = content else {
        return String::new();
    };
    let Some(text) = obj.get("text").and_then(Value::as_str) else {
        return String::new();
    };
    if obj.get("encoding").and_then(Value::as_str) == Some("base64") {
        if let Some(bytes) = decode_base64(text) {
            return String::from_utf8_lossy(&bytes).into_owned();
        }
    }
    text.to_string()
}

fn parse_iso8601_millis(s: &str) -> Option<i64> {
    // Handles YYYY-MM-DDTHH:MM:SS[.sss][Z|+HH:MM|-HH:MM]
    let bytes = s.as_bytes();
    if bytes.len() < 19 || bytes[4] != b'-' || bytes[7] != b'-' {
        return None;
    }
    let year: i64 = s.get(0..4)?.parse().ok()?;
    let month: i64 = s.get(5..7)?.parse().ok()?;
    let day: i64 = s.get(8..10)?.parse().ok()?;
    let hour: i64 = s.get(11..13)?.parse().ok()?;
    let minute: i64 = s.get(14..16)?.parse().ok()?;
    let second: i64 = s.get(17..19)?.parse().ok()?;

    let mut rest = s.get(19..)?;
    let mut millis: i64 = 0;
    if let Some(after_dot) = rest.strip_prefix('.') {
        let frac_len = after_dot
            .bytes()
            .take_while(|b| b.is_ascii_digit())
            .count();
        let frac = after_dot.get(..frac_len)?;
        if !frac.is_empty() {
            let mut padded = frac.chars().take(3).collect::<String>();
            while padded.len() < 3 {
                padded.push('0');
            }
            millis = padded.parse().unwrap_or(0);
        }
        rest = after_dot.get(frac_len..)?;
    }

    let mut tz_offset_secs: i64 = 0;
    if let Some(sign_byte) = rest.as_bytes().first().copied() {
        if sign_byte == b'+' || sign_byte == b'-' {
            let sign = if sign_byte == b'+' { 1 } else { -1 };
            let tz = rest.get(1..)?;
            if tz.as_bytes().get(2) == Some(&b':') {
                let th: i64 = tz.get(0..2)?.parse().ok()?;
                let tm: i64 = tz.get(3..5)?.parse().ok()?;
                tz_offset_secs = sign * (th * 3600 + tm * 60);
            }
        }
    }

    let y = year - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    let epoch_secs = days * 86400 + hour * 3600 + minute * 60 + second - tz_offset_secs;
    Some(epoch_secs * 1000 + millis)
}

/// Parses a Chrome WebInspector HAR file and extracts:
///  - Gemini cookies (from `request.headers['cookie']` and `request.cookies` on `gemini.google.com` entries)
///  - Multi-account `authuser` slot (`/u/<N>/`)
///  - `detected_sanitized` flag (`true` when 0 cookies exist in the HAR)
///  - Chronological list of all `StreamGenerate` user messages and responses
pub fn extract_session_from_har(path: &Path) -> Result<HarSession, GeminiError> {
    let raw_text = fs::read_to_string(path).map_err(|err| {
        GeminiError::new(
            GeminiErrorCode::ProtocolError,
            format!("Unable to read HAR file: {err}"),
        )
        .with_status(500)
    })?;

    let har: Value = serde_json::from_str(&raw_text).map_err(|err| {
        GeminiError::new(
            GeminiErrorCode::ProtocolError,
            format!("Invalid HAR JSON: {err}"),
        )
        .with_status(500)
    })?;

    let entries = har
        .get("log")
        .and_then(|l| l.get("entries"))
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let mut indexed: Vec<(usize, Option<i64>, &Value)> = entries
        .iter()
        .enumerate()
        .map(|(idx, e)| {
            let ts = e
                .get("startedDateTime")
                .and_then(Value::as_str)
                .and_then(parse_iso8601_millis);
            (idx, ts, e)
        })
        .collect();

    indexed.sort_by(|a, b| match (a.1, b.1) {
        (Some(ta), Some(tb)) if ta != tb => ta.cmp(&tb),
        _ => a.0.cmp(&b.0),
    });

    let jar = CookieJar::new(None);
    let mut saw_gemini_entry = false;
    let mut detected_authuser: Option<u32> = None;
    let mut messages = Vec::new();

    for (_, _, entry) in indexed {
        let Some(req) = entry.get("request") else {
            continue;
        };
        let Some(url_str) = req.get("url").and_then(Value::as_str) else {
            continue;
        };
        let Ok(url) = Url::parse(url_str) else {
            continue;
        };
        if !url
            .host_str()
            .is_some_and(|h| h.eq_ignore_ascii_case("gemini.google.com"))
        {
            continue;
        }
        saw_gemini_entry = true;

        let entry_authuser = extract_authuser_from_url(&url);
        if entry_authuser.is_some() && detected_authuser.is_none() {
            detected_authuser = entry_authuser;
        }

        let headers_slice = req.get("headers").and_then(Value::as_array).map(Vec::as_slice);
        if let Some(cookie_hdr) = get_har_header(headers_slice, "cookie") {
            jar.set_from_header(cookie_hdr);
        }
        if let Some(cookie_arr) = req.get("cookies").and_then(Value::as_array) {
            for c in cookie_arr {
                if let Some(name) = c.get("name").and_then(Value::as_str) {
                    if !name.trim().is_empty() {
                        let val = c.get("value").and_then(Value::as_str).unwrap_or("");
                        jar.set(name, val);
                    }
                }
            }
        }

        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        let is_stream_generate = method.eq_ignore_ascii_case("POST")
            && url
                .path()
                .contains("assistant.lamda.BardFrontendService/StreamGenerate");
        if !is_stream_generate {
            continue;
        }

        let Some(post_text) = req
            .get("postData")
            .and_then(|pd| pd.get("text"))
            .and_then(Value::as_str)
        else {
            continue;
        };
        if post_text.is_empty() {
            continue;
        }

        let mut prompt: Option<String> = None;
        for (k, v) in url::form_urlencoded::parse(post_text.as_bytes()) {
            if k == "f.req" {
                if let Ok(outer) = serde_json::from_str::<Value>(&v) {
                    let inner_opt = outer.as_array().and_then(|a| a.get(1)).and_then(|v1| {
                        if let Some(s) = v1.as_str() {
                            serde_json::from_str::<Value>(s).ok()
                        } else {
                            Some(v1.clone())
                        }
                    });
                    if let Some(p) = inner_opt
                        .as_ref()
                        .and_then(Value::as_array)
                        .and_then(|a| a.first())
                        .and_then(Value::as_array)
                        .and_then(|a| a.first())
                        .and_then(Value::as_str)
                    {
                        prompt = Some(p.to_string());
                    }
                }
                break;
            }
        }

        let Some(prompt) = prompt else {
            continue;
        };

        let mut model_id = extract_model_id_from_har_headers(headers_slice);
        let mut conversation_id = None;
        let mut response_text = None;

        let res_text = decode_har_response_text(entry.get("response").and_then(|r| r.get("content")));
        if !res_text.is_empty() {
            if let Ok(parsed) = parse_gemini_response_sync(&res_text) {
                conversation_id = parsed.conversation_id;
                response_text = parsed.content;
                if model_id.is_none() {
                    model_id = parsed.model_id;
                }
            }
        }

        let timestamp = entry
            .get("startedDateTime")
            .and_then(Value::as_str)
            .map(str::to_string);

        messages.push(HarMessage {
            prompt,
            model_id,
            authuser: Some(entry_authuser.or(detected_authuser).unwrap_or(0)),
            conversation_id,
            response_text,
            timestamp,
        });
    }

    let cookies = jar.snapshot();
    let cookie_header = jar.to_header();
    let detected_sanitized = jar.is_empty();
    let authuser = detected_authuser.or_else(|| saw_gemini_entry.then_some(0));

    Ok(HarSession {
        cookie_header,
        cookies,
        authuser,
        detected_sanitized,
        messages,
    })
}

fn extract_wiz_string(html: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let bytes = html.as_bytes();
    let mut search_from = 0usize;

    while let Some(rel) = html[search_from..].find(&needle) {
        let after_key = search_from + rel + needle.len();
        let mut i = after_key;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b':' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'"' {
                let start_quote = i;
                i += 1;
                let mut escaped = false;
                while i < bytes.len() {
                    if escaped {
                        escaped = false;
                    } else if bytes[i] == b'\\' {
                        escaped = true;
                    } else if bytes[i] == b'"' {
                        let json_str = &html[start_quote..=i];
                        if let Ok(decoded) = serde_json::from_str::<String>(json_str) {
                            if !decoded.is_empty() {
                                return Some(decoded);
                            }
                        }
                        break;
                    }
                    i += 1;
                }
            }
        }
        search_from = after_key;
    }
    None
}

fn extract_wiz_number_or_string(html: &str, key: &str) -> Option<String> {
    if let Some(s) = extract_wiz_string(html, key) {
        return Some(s);
    }
    let needle = format!("\"{key}\"");
    let bytes = html.as_bytes();
    let mut search_from = 0usize;

    while let Some(rel) = html[search_from..].find(&needle) {
        let after_key = search_from + rel + needle.len();
        let mut i = after_key;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b':' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && (bytes[i] == b'-' || bytes[i].is_ascii_digit()) {
                let start = i;
                if bytes[i] == b'-' {
                    i += 1;
                }
                let digits_start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i > digits_start {
                    return Some(html[start..i].to_string());
                }
            }
        }
        search_from = after_key;
    }
    None
}

/// Extracts dynamic session bootstrap fields from Gemini Web's HTML page (`window.WIZ_global_data`).
pub fn parse_wiz_global_data(html: &str) -> WizGlobalData {
    if html.is_empty() {
        return WizGlobalData {
            snlm0e: None,
            bl: None,
            f_sid: None,
            base_path: None,
            logged_in: false,
        };
    }

    let snlm0e = extract_wiz_string(html, "SNlM0e");
    let bl = extract_wiz_string(html, "cfb2h");
    let f_sid = extract_wiz_number_or_string(html, "FdrFJe");
    let raw_base = extract_wiz_string(html, "eptZe").or_else(|| extract_wiz_string(html, "Im6cmf"));
    let base_path = raw_base.map(|p| p.trim_end_matches('/').to_string());
    let logged_in = snlm0e.is_some();

    WizGlobalData {
        snlm0e,
        bl,
        f_sid,
        base_path,
        logged_in,
    }
}

fn resolve_base_path(wiz_base_path: Option<&str>, authuser: u32) -> String {
    let user_prefix = if authuser > 0 {
        format!("/u/{authuser}")
    } else {
        String::new()
    };

    let Some(raw) = wiz_base_path else {
        return format!("{user_prefix}/_/BardChatUi");
    };

    let trimmed = raw.trim_end_matches('/');
    let normalized = if trimmed.starts_with('/') {
        trimmed.to_string()
    } else {
        format!("/{trimmed}")
    };

    if authuser > 0 {
        let expected_prefix = format!("/u/{authuser}/");
        if !normalized.starts_with(&expected_prefix) {
            return format!("/u/{authuser}{normalized}");
        }
    }
    normalized
}

/// Manages Gemini Web session bootstrap (`GET /app` or `/u/<authuser>/app`),
/// `WIZ_global_data` token caching, and single-flight refresh.
pub struct GeminiSessionManager {
    http_client: GeminiHttpClient,
    gemini_base_url: String,
    authuser: u32,
    locale: String,
    request_timeout_ms: u64,
    cached: Mutex<Option<SessionTokens>>,
}

impl GeminiSessionManager {
    pub fn new(
        http_client: GeminiHttpClient,
        gemini_base_url: impl Into<String>,
        authuser: u32,
        locale: impl Into<String>,
        request_timeout_ms: u64,
    ) -> Self {
        let base = gemini_base_url.into().trim_end_matches('/').to_string();
        let loc = locale.into();
        Self {
            http_client,
            gemini_base_url: base,
            authuser,
            locale: if loc.is_empty() { "en".to_string() } else { loc },
            request_timeout_ms,
            cached: Mutex::new(None),
        }
    }

    pub fn has_credentials(&self) -> bool {
        self.http_client.has_cookies()
    }

    pub fn get_app_url(&self) -> String {
        if self.authuser > 0 {
            format!("{}/u/{}/app", self.gemini_base_url, self.authuser)
        } else {
            format!("{}/app", self.gemini_base_url)
        }
    }

    pub async fn invalidate(&self) {
        let mut guard = self.cached.lock().await;
        *guard = None;
    }

    /// Bootstraps or returns cached Gemini Web tokens (`snlm0e`, `bl`, `f_sid`, `base_path`).
    /// Concurrent callers coalesce onto the single-flight async mutex.
    pub async fn bootstrap(
        &self,
        force: bool,
        cancel: Option<&CancellationToken>,
    ) -> Result<SessionTokens, GeminiError> {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(GeminiError::new(
                GeminiErrorCode::Aborted,
                "Request aborted by client.",
            ));
        }

        if !self.has_credentials() {
            return Err(GeminiError::new(
                GeminiErrorCode::AuthMissing,
                "Gemini session cookies are missing. Run with --auth to save your cookie to .env, or configure GEMINI_COOKIE, GEMINI_COOKIE_FILE, GEMINI_SECURE_1PSID, or an unsanitized HAR.",
            ));
        }

        let mut guard = match cancel {
            Some(tok) => {
                tokio::select! {
                    biased;
                    _ = tok.cancelled() => {
                        return Err(GeminiError::new(GeminiErrorCode::Aborted, "Request aborted by client."));
                    }
                    g = self.cached.lock() => g,
                }
            }
            None => self.cached.lock().await,
        };

        if !force {
            if let Some(ref tokens) = *guard {
                return Ok(tokens.clone());
            }
        } else {
            *guard = None;
        }

        let tokens = self.fetch_session(cancel).await?;
        *guard = Some(tokens.clone());
        Ok(tokens)
    }

    async fn fetch_session(
        &self,
        cancel: Option<&CancellationToken>,
    ) -> Result<SessionTokens, GeminiError> {
        let app_url = self.get_app_url();
        let mut headers = BTreeMap::new();
        headers.insert(
            "accept".to_string(),
            "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8".to_string(),
        );
        headers.insert(
            "accept-language".to_string(),
            format!("{}-US,{};q=0.9", self.locale, self.locale),
        );
        headers.insert("user-agent".to_string(), DEFAULT_USER_AGENT.to_string());

        let res = self
            .http_client
            .request_text(
                &app_url,
                HttpRequestOptions {
                    method: Method::GET,
                    headers,
                    body: None,
                    timeout_ms: Some(self.request_timeout_ms),
                    cancel: cancel.cloned(),
                    follow_redirects: true,
                    max_redirects: 5,
                },
            )
            .await?;

        if res.status == 401 || res.status == 403 {
            return Err(GeminiError::new(
                GeminiErrorCode::AuthExpired,
                format!(
                    "Gemini session bootstrap rejected with HTTP {}; cookies may be expired.",
                    res.status
                ),
            )
            .with_upstream_status(res.status));
        }

        if res.status == 429 {
            return Err(GeminiError::new(
                GeminiErrorCode::RateLimit,
                "Gemini rate limit exceeded during session bootstrap.",
            )
            .with_upstream_status(res.status));
        }

        if !(200..300).contains(&res.status) {
            return Err(GeminiError::new(
                GeminiErrorCode::UpstreamError,
                format!("Gemini session bootstrap failed with HTTP {}.", res.status),
            )
            .with_upstream_status(res.status));
        }

        let wiz = parse_wiz_global_data(&res.text);
        let Some(snlm0e) = wiz.snlm0e else {
            return Err(GeminiError::new(
                GeminiErrorCode::AuthExpired,
                "Gemini session is unauthenticated or expired (SNlM0e token missing from app page).",
            )
            .with_upstream_status(res.status));
        };

        Ok(SessionTokens {
            snlm0e,
            bl: wiz.bl.unwrap_or_else(|| DEFAULT_BL.to_string()),
            f_sid: wiz.f_sid.unwrap_or_default(),
            base_path: resolve_base_path(wiz.base_path.as_deref(), self.authuser),
        })
    }
}
