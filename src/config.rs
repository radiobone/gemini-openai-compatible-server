use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use http::HeaderValue;
use serde_json::Value;

use crate::gemini::extract_session_from_har;
use crate::openai::mapper::{default_model_aliases, DEFAULT_MODEL_ID};

#[derive(Debug, Clone)]
pub struct Config {
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
    pub gemini_base_url: String,
    pub authuser: u32,
    pub authuser_explicit: bool,
    pub locale: String,
    pub cookie_header: Option<String>,
    pub cookie_source: Option<String>,
    pub har_path: Option<PathBuf>,
    pub har_sanitized: bool,
    pub default_model: String,
    pub strict_models: bool,
    pub model_aliases: BTreeMap<String, Option<String>>,
    pub max_header_size: usize,
    pub request_timeout_ms: u64,
    pub log_level: String,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 3000,
            api_key: None,
            gemini_base_url: "https://gemini.google.com".to_string(),
            authuser: 0,
            authuser_explicit: false,
            locale: "en".to_string(),
            cookie_header: None,
            cookie_source: None,
            har_path: None,
            har_sanitized: false,
            default_model: DEFAULT_MODEL_ID.to_string(),
            strict_models: false,
            model_aliases: default_model_aliases(),
            max_header_size: 65_536,
            request_timeout_ms: 120_000,
            log_level: "info".to_string(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct LoadConfigOverrides {
    pub host: Option<String>,
    pub port: Option<u16>,
    pub cookie: Option<String>,
    pub har_path: Option<PathBuf>,
    pub authuser: Option<u32>,
    pub env_file: Option<PathBuf>,
    pub gemini_base_url: Option<String>,
}

#[derive(Clone, PartialEq, Eq)]
pub struct ParsedCookieInput {
    pub cookie_header: String,
    pub cookie_count: usize,
    pub has_secure_1psid: bool,
    pub wrapped_bare_value: bool,
}

impl fmt::Debug for ParsedCookieInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParsedCookieInput")
            .field("cookie_header", &"<REDACTED>")
            .field("cookie_count", &self.cookie_count)
            .field("has_secure_1psid", &self.has_secure_1psid)
            .field("wrapped_bare_value", &self.wrapped_bare_value)
            .finish()
    }
}

fn is_valid_env_key(key: &str) -> bool {
    let mut bytes = key.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

pub fn parse_dot_env(text: &str) -> BTreeMap<String, String> {
    let mut result = BTreeMap::new();
    if text.is_empty() {
        return result;
    }

    let normalized = text.strip_prefix('\u{FEFF}').unwrap_or(text);

    for raw_line in normalized.split('\n') {
        let trimmed = raw_line.trim_end_matches('\r').trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let line = trimmed
            .strip_prefix("export ")
            .map(str::trim)
            .unwrap_or(trimmed);

        let Some(eq_idx) = line.find('=') else {
            continue;
        };
        if eq_idx == 0 {
            continue;
        }

        let key = line[..eq_idx].trim();
        if !is_valid_env_key(key) {
            continue;
        }

        let raw_value = line[eq_idx + 1..].trim();
        if raw_value.is_empty() {
            result.insert(key.to_string(), String::new());
            continue;
        }

        if let Some(rest) = raw_value.strip_prefix('"') {
            let mut value = String::new();
            let mut escaped = false;
            for ch in rest.chars() {
                if escaped {
                    match ch {
                        'n' => value.push('\n'),
                        'r' => value.push('\r'),
                        't' => value.push('\t'),
                        other => value.push(other),
                    }
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    break;
                } else {
                    value.push(ch);
                }
            }
            result.insert(key.to_string(), value);
            continue;
        }

        if let Some(rest) = raw_value.strip_prefix('\'') {
            let value = match rest.find('\'') {
                Some(end_idx) => &rest[..end_idx],
                None => rest,
            };
            result.insert(key.to_string(), value.to_string());
            continue;
        }

        // Unquoted value: strip inline comment preceded by whitespace.
        let mut comment_idx = None;
        let mut prev_ws = false;
        for (idx, ch) in raw_value.char_indices() {
            if ch == '#' && prev_ws {
                comment_idx = Some(idx);
                break;
            }
            prev_ws = ch.is_whitespace();
        }
        let unquoted = match comment_idx {
            Some(idx) => &raw_value[..idx],
            None => raw_value,
        };
        result.insert(key.to_string(), unquoted.trim().to_string());
    }

    result
}

fn non_empty(value: Option<&String>) -> Option<&str> {
    value.map(|s| s.trim()).filter(|s| !s.is_empty())
}

fn parse_u64_option(
    raw: Option<&str>,
    name: &str,
    min: u64,
    max: u64,
    fallback: u64,
) -> Result<u64, String> {
    let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(fallback);
    };
    let parsed: i64 = text
        .parse()
        .map_err(|_| format!("Invalid integer for {name}: '{text}'"))?;
    if parsed < 0 || (parsed as u64) < min || (parsed as u64) > max {
        return Err(format!(
            "Out-of-range integer for {name}: {parsed} (expected {min}..{max})"
        ));
    }
    Ok(parsed as u64)
}

fn parse_bool_option(raw: Option<&str>, fallback: bool) -> bool {
    let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return fallback;
    };
    match text.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => true,
        "false" | "0" | "no" => false,
        _ => fallback,
    }
}

fn resolve_path(cwd: &Path, p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        cwd.join(p)
    }
}

fn normalize_raw_cookie_header(raw: &str) -> Option<String> {
    let mut trimmed = raw.trim();
    if trimmed
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("cookie:"))
    {
        trimmed = trimmed[7..].trim();
    } else if let Some(colon) = trimmed.find(':') {
        if trimmed[..colon].trim().eq_ignore_ascii_case("cookie") {
            trimmed = trimmed[colon + 1..].trim();
        }
    }

    let parts: Vec<&str> = trimmed
        .split(['\n', '\r', ';'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();

    if parts.is_empty() {
        None
    } else {
        Some(parts.join("; "))
    }
}

fn is_google_domain(domain: &str) -> bool {
    let trimmed = domain.trim();
    if trimmed.is_empty() {
        return true;
    }
    let clean = trimmed.to_ascii_lowercase();
    let clean = clean.strip_prefix('.').unwrap_or(&clean);
    clean == "google.com" || clean.ends_with(".google.com")
}

fn serialize_cookie_array(items: &[Value]) -> Option<String> {
    let has_any_domain = items
        .iter()
        .any(|v| v.as_object().and_then(|o| o.get("domain")).and_then(Value::as_str).is_some());

    let mut pairs = Vec::new();
    for item in items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let Some(name) = obj.get("name").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) else {
            continue;
        };
        let Some(val) = obj.get("value") else {
            continue;
        };
        let value_str = match val {
            Value::Null => continue,
            Value::String(s) => s.clone(),
            Value::Number(n) => n.to_string(),
            Value::Bool(b) => b.to_string(),
            _ => continue,
        };
        if has_any_domain {
            if let Some(domain) = obj.get("domain").and_then(Value::as_str) {
                if !is_google_domain(domain) {
                    continue;
                }
            }
        }
        pairs.push(format!("{name}={value_str}"));
    }

    if pairs.is_empty() {
        None
    } else {
        Some(pairs.join("; "))
    }
}

fn parse_cookie_file_content(raw: &str) -> Option<String> {
    let text = raw.trim();
    if text.is_empty() {
        return None;
    }

    if text.starts_with('[') || text.starts_with('{') {
        if let Ok(parsed) = serde_json::from_str::<Value>(text) {
            match parsed {
                Value::Array(arr) => return serialize_cookie_array(&arr),
                Value::Object(map) => {
                    if let Some(Value::Array(cookies)) = map.get("cookies") {
                        return serialize_cookie_array(cookies);
                    }
                    let mut pairs = Vec::new();
                    for (k, v) in map {
                        let key = k.trim();
                        if key.is_empty() {
                            continue;
                        }
                        match v {
                            Value::String(s) => pairs.push(format!("{key}={s}")),
                            Value::Number(n) => pairs.push(format!("{key}={n}")),
                            Value::Bool(b) => pairs.push(format!("{key}={b}")),
                            _ => {}
                        }
                    }
                    return if pairs.is_empty() {
                        None
                    } else {
                        Some(pairs.join("; "))
                    };
                }
                _ => {}
            }
        }
    }

    // Netscape cookies.txt (7 tab-separated columns; cols 1 and 3 are TRUE/FALSE booleans).
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && (!l.starts_with('#') || l.starts_with("#HttpOnly_")))
        .collect();

    if !lines.is_empty() {
        let mut looks_netscape = true;
        let mut netscape_pairs = Vec::new();
        for line in &lines {
            let clean = line.strip_prefix("#HttpOnly_").unwrap_or(line);
            let cols: Vec<&str> = clean.split('\t').collect();
            if cols.len() < 7
                || !(cols[1].eq_ignore_ascii_case("true") || cols[1].eq_ignore_ascii_case("false"))
                || !(cols[3].eq_ignore_ascii_case("true") || cols[3].eq_ignore_ascii_case("false"))
            {
                looks_netscape = false;
                break;
            }
            let domain = cols[0];
            let name = cols[5];
            let value = cols[6];
            if is_google_domain(domain) && !name.is_empty() {
                netscape_pairs.push(format!("{name}={value}"));
            }
        }
        if looks_netscape {
            return if netscape_pairs.is_empty() {
                None
            } else {
                Some(netscape_pairs.join("; "))
            };
        }
    }

    normalize_raw_cookie_header(text)
}

fn strip_bracketed_paste_markers(raw: &str) -> String {
    raw.replace("\x1b[200~", "").replace("\x1b[201~", "")
}

fn is_valid_cookie_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b > 0x20 && b < 0x7f && !matches!(b, b'=' | b';'))
}

fn strip_outer_matching_quotes(s: &str) -> &str {
    if s.len() >= 2 {
        let bytes = s.as_bytes();
        if bytes[0] == b'"' && bytes[bytes.len() - 1] == b'"' {
            let inner = &s[1..s.len() - 1];
            if !inner.contains('"') {
                return inner.trim();
            }
        } else if bytes[0] == b'\'' && bytes[bytes.len() - 1] == b'\'' {
            let inner = &s[1..s.len() - 1];
            if !inner.contains('\'') {
                return inner.trim();
            }
        }
    }
    s
}

fn tokenize_curl_command(raw: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut chars = raw.chars().peekable();

    while let Some(ch) = chars.next() {
        match ch {
            ' ' | '\t' | '\r' | '\n' => {
                if in_token {
                    tokens.push(std::mem::take(&mut current));
                    in_token = false;
                }
            }
            '\\' => match chars.peek().copied() {
                Some('\n') => {
                    chars.next();
                }
                Some('\r') => {
                    chars.next();
                    if chars.peek() == Some(&'\n') {
                        chars.next();
                    }
                }
                Some(next) => {
                    chars.next();
                    current.push(next);
                    in_token = true;
                }
                None => {}
            },
            '^' => match chars.peek().copied() {
                Some('\n') => {
                    chars.next();
                }
                Some('\r') => {
                    chars.next();
                    if chars.peek() == Some(&'\n') {
                        chars.next();
                    }
                }
                Some('"') => {
                    // Windows Chrome "Copy as cURL (cmd)" quotes arguments with ^" ... ^".
                    chars.next();
                    in_token = true;
                    while let Some(c) = chars.next() {
                        if c == '^' {
                            match chars.peek().copied() {
                                Some('"') => {
                                    chars.next();
                                    break;
                                }
                                Some(escaped) => {
                                    chars.next();
                                    current.push(escaped);
                                }
                                None => break,
                            }
                        } else {
                            current.push(c);
                        }
                    }
                }
                Some(next) => {
                    chars.next();
                    current.push(next);
                    in_token = true;
                }
                None => {}
            },
            '$' if chars.peek() == Some(&'\'') => {
                // ANSI-C quoting: $'...'
                chars.next();
                in_token = true;
                while let Some(c) = chars.next() {
                    if c == '\'' {
                        break;
                    }
                    if c == '\\' {
                        match chars.next() {
                            Some('n') => current.push('\n'),
                            Some('r') => current.push('\r'),
                            Some('t') => current.push('\t'),
                            Some('\'') => current.push('\''),
                            Some('"') => current.push('"'),
                            Some('\\') => current.push('\\'),
                            Some(other) => {
                                current.push('\\');
                                current.push(other);
                            }
                            None => break,
                        }
                    } else {
                        current.push(c);
                    }
                }
            }
            '\'' => {
                in_token = true;
                for c in chars.by_ref() {
                    if c == '\'' {
                        break;
                    }
                    current.push(c);
                }
            }
            '"' => {
                in_token = true;
                while let Some(c) = chars.next() {
                    if c == '"' {
                        break;
                    }
                    if c == '\\' {
                        match chars.peek().copied() {
                            Some('\n') => {
                                chars.next();
                            }
                            Some('\r') => {
                                chars.next();
                                if chars.peek() == Some(&'\n') {
                                    chars.next();
                                }
                            }
                            Some(esc @ ('"' | '\\' | '$' | '`')) => {
                                chars.next();
                                current.push(esc);
                            }
                            _ => current.push('\\'),
                        }
                    } else {
                        current.push(c);
                    }
                }
            }
            other => {
                current.push(other);
                in_token = true;
            }
        }
    }

    if in_token {
        tokens.push(current);
    }
    tokens
}

fn extract_cookie_header_value(header_line: &str) -> Option<&str> {
    let (name, value) = header_line.split_once(':')?;
    if name.trim().eq_ignore_ascii_case("cookie") {
        let v = value.trim();
        if !v.is_empty() {
            return Some(v);
        }
    }
    None
}

fn extract_cookie_from_curl(raw: &str) -> Result<Option<String>, String> {
    let tokens = tokenize_curl_command(raw);
    let Some(first) = tokens.first() else {
        return Ok(None);
    };
    if !first.eq_ignore_ascii_case("curl") && !first.eq_ignore_ascii_case("curl.exe") {
        return Ok(None);
    }

    let mut cookie_parts = Vec::new();
    let mut i = 1;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if tok == "-b" || tok == "--cookie" {
            if let Some(val) = tokens.get(i + 1) {
                let v = val.trim();
                if !v.is_empty() {
                    cookie_parts.push(v.to_string());
                }
                i += 2;
                continue;
            }
        } else if let Some(val) = tok.strip_prefix("--cookie=") {
            let v = val.trim();
            if !v.is_empty() {
                cookie_parts.push(v.to_string());
            }
        } else if let Some(val) = tok.strip_prefix("-b") {
            let v = val.trim();
            if !v.is_empty() {
                cookie_parts.push(v.to_string());
            }
        } else if tok == "-H" || tok == "--header" {
            if let Some(val) = tokens.get(i + 1) {
                if let Some(cookie_val) = extract_cookie_header_value(val) {
                    cookie_parts.push(cookie_val.to_string());
                }
                i += 2;
                continue;
            }
        } else if let Some(val) = tok.strip_prefix("--header=") {
            if let Some(cookie_val) = extract_cookie_header_value(val) {
                cookie_parts.push(cookie_val.to_string());
            }
        } else if let Some(val) = tok.strip_prefix("-H") {
            if let Some(cookie_val) = extract_cookie_header_value(val) {
                cookie_parts.push(cookie_val.to_string());
            }
        }
        i += 1;
    }

    if cookie_parts.is_empty() {
        return Err(
            "No Cookie header (-b, --cookie, or -H 'Cookie: ...') found in the pasted cURL command."
                .to_string(),
        );
    }

    let combined = cookie_parts.join("; ");
    normalize_raw_cookie_header(&combined)
        .map(Some)
        .ok_or_else(|| "Cookie header in the pasted cURL command was empty.".to_string())
}

fn parse_tab_separated_cookie_rows(text: &str) -> Option<String> {
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.is_empty() {
        return None;
    }

    let mut pairs = Vec::new();
    for line in &lines {
        let mut cols = line.split('\t');
        let name = cols.next()?.trim();
        let value = cols.next()?.trim();
        if name.eq_ignore_ascii_case("name") && value.eq_ignore_ascii_case("value") {
            continue;
        }
        if !is_valid_cookie_name(name) || value.is_empty() {
            return None;
        }
        // If col 2 looks like a domain (e.g. Chrome DevTools Application -> Cookies table),
        // filter non-Google domains just like JSON/Netscape exports.
        if let Some(col2) = cols.next().map(str::trim).filter(|s| !s.is_empty()) {
            if col2.contains('.') && !is_google_domain(col2) {
                continue;
            }
        }
        pairs.push(format!("{name}={value}"));
    }

    if pairs.is_empty() {
        None
    } else {
        Some(pairs.join("; "))
    }
}

fn finalize_parsed_cookie(
    cookie_header: String,
    wrapped_bare_value: bool,
) -> Result<ParsedCookieInput, String> {
    if HeaderValue::from_str(&cookie_header).is_err() {
        return Err(
            "Invalid cookie input: contains control characters or non-ASCII bytes that cannot be sent in an HTTP Cookie header."
                .to_string(),
        );
    }

    let mut cookie_count = 0usize;
    let mut non_empty_value_count = 0usize;
    let mut has_secure_1psid = false;
    for part in cookie_header.split(';') {
        let trimmed = part.trim();
        if let Some((name, val)) = trimmed.split_once('=') {
            let clean_name = name.trim();
            let clean_val = val.trim();
            if !clean_name.is_empty() {
                cookie_count += 1;
                if !clean_val.is_empty() {
                    non_empty_value_count += 1;
                    if clean_name == "__Secure-1PSID" {
                        has_secure_1psid = true;
                    }
                }
            }
        }
    }

    if cookie_count == 0 || non_empty_value_count == 0 {
        return Err(
            "Invalid cookie format: expected a non-empty Cookie header (e.g. \"__Secure-1PSID=...; __Secure-1PSIDTS=...\"), cURL command, JSON export, or __Secure-1PSID value."
                .to_string(),
        );
    }

    Ok(ParsedCookieInput {
        cookie_header,
        cookie_count,
        has_secure_1psid,
        wrapped_bare_value,
    })
}

fn parse_cookie_input_inner(raw: &str, allow_env_unwrap: bool) -> Result<ParsedCookieInput, String> {
    let cleaned = strip_bracketed_paste_markers(raw);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return Err(
            "No Gemini cookie provided. Pass a Cookie header (e.g. \"__Secure-1PSID=...; __Secure-1PSIDTS=...\"), cURL command, JSON export, or __Secure-1PSID value."
                .to_string(),
        );
    }

    // 1. Unwrap GEMINI_COOKIE=... or export GEMINI_COOKIE=... if pasted from a .env file.
    if allow_env_unwrap && !trimmed.contains('\n') && !trimmed.contains('\r') {
        let candidate = trimmed
            .strip_prefix("export ")
            .map(str::trim)
            .unwrap_or(trimmed);
        if let Some((k, _)) = candidate.split_once('=') {
            if k.trim() == "GEMINI_COOKIE" {
                let parsed = parse_dot_env(trimmed);
                let inner = parsed.get("GEMINI_COOKIE").map(String::as_str).unwrap_or("");
                if inner.trim().is_empty() {
                    return Err("GEMINI_COOKIE value is empty.".to_string());
                }
                return parse_cookie_input_inner(inner, false);
            }
        }
    }

    // 2. Chrome/Firefox/Safari "Copy as cURL" command.
    if let Some(curl_cookie) = extract_cookie_from_curl(trimmed)? {
        return finalize_parsed_cookie(curl_cookie, false);
    }

    // 3. JSON cookie array/object (e.g. Cookie-Editor / EditThisCookie exports).
    if trimmed.starts_with('[') || trimmed.starts_with('{') {
        let parsed: Value = serde_json::from_str(trimmed)
            .map_err(|_| "Invalid JSON cookie input: failed to parse JSON.".to_string())?;
        let extracted = match parsed {
            Value::Array(arr) => serialize_cookie_array(&arr),
            Value::Object(map) => {
                if let Some(Value::Array(cookies)) = map.get("cookies") {
                    serialize_cookie_array(cookies)
                } else {
                    let mut pairs = Vec::new();
                    for (k, v) in map {
                        let key = k.trim();
                        if !is_valid_cookie_name(key) {
                            continue;
                        }
                        match v {
                            Value::String(s) => pairs.push(format!("{key}={s}")),
                            Value::Number(n) => pairs.push(format!("{key}={n}")),
                            Value::Bool(b) => pairs.push(format!("{key}={b}")),
                            _ => {}
                        }
                    }
                    if pairs.is_empty() {
                        None
                    } else {
                        Some(pairs.join("; "))
                    }
                }
            }
            _ => None,
        };
        let header = extracted
            .ok_or_else(|| "No valid Google cookies found in JSON cookie input.".to_string())?;
        return finalize_parsed_cookie(header, false);
    }

    // 4. Netscape cookies.txt (7 tab-separated columns).
    let netscape_lines: Vec<&str> = trimmed
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && (!l.starts_with('#') || l.starts_with("#HttpOnly_")))
        .collect();
    if !netscape_lines.is_empty() {
        let mut looks_netscape = true;
        let mut netscape_pairs = Vec::new();
        for line in &netscape_lines {
            let clean = line.strip_prefix("#HttpOnly_").unwrap_or(line);
            let cols: Vec<&str> = clean.split('\t').collect();
            if cols.len() < 7
                || !(cols[1].eq_ignore_ascii_case("true") || cols[1].eq_ignore_ascii_case("false"))
                || !(cols[3].eq_ignore_ascii_case("true") || cols[3].eq_ignore_ascii_case("false"))
            {
                looks_netscape = false;
                break;
            }
            let domain = cols[0];
            let name = cols[5];
            let value = cols[6];
            if is_google_domain(domain) && is_valid_cookie_name(name) {
                netscape_pairs.push(format!("{name}={value}"));
            }
        }
        if looks_netscape {
            if netscape_pairs.is_empty() {
                return Err("No Google cookies found in Netscape cookies input.".to_string());
            }
            return finalize_parsed_cookie(netscape_pairs.join("; "), false);
        }
    }

    // 5. Tab-separated cookie rows (e.g. copied from DevTools Cookies table).
    if trimmed.contains('\t') {
        if let Some(tab_header) = parse_tab_separated_cookie_rows(trimmed) {
            return finalize_parsed_cookie(tab_header, false);
        }
    }

    // 6. Raw Cookie header (with optional "Cookie:" prefix or matching outer quotes) or bare __Secure-1PSID value.
    let unquoted = strip_outer_matching_quotes(trimmed);
    let normalized = normalize_raw_cookie_header(unquoted).ok_or_else(|| {
        "No Gemini cookie provided. Pass a Cookie header (e.g. \"__Secure-1PSID=...; __Secure-1PSIDTS=...\"), cURL command, JSON export, or __Secure-1PSID value."
            .to_string()
    })?;

    let segments: Vec<&str> = normalized
        .split(';')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();

    if segments.iter().any(|s| s.contains('=')) {
        let mut valid_pairs = Vec::new();
        for seg in segments {
            if let Some((name, val)) = seg.split_once('=') {
                let clean_name = name.trim();
                let clean_val = val.trim();
                if is_valid_cookie_name(clean_name) {
                    valid_pairs.push(format!("{clean_name}={clean_val}"));
                }
            }
        }
        if valid_pairs.is_empty() {
            return Err(
                "Invalid cookie format: expected valid name=value cookie pairs (e.g. \"__Secure-1PSID=...; __Secure-1PSIDTS=...\")."
                    .to_string(),
            );
        }
        finalize_parsed_cookie(valid_pairs.join("; "), false)
    } else if segments.len() == 1 && !segments[0].chars().any(char::is_whitespace) {
        // Bare __Secure-1PSID cookie value pasted directly.
        finalize_parsed_cookie(format!("__Secure-1PSID={}", segments[0]), true)
    } else {
        Err(
            "Invalid cookie format: expected a Cookie header (e.g. \"__Secure-1PSID=...; __Secure-1PSIDTS=...\"), cURL command, JSON export, or __Secure-1PSID value."
                .to_string(),
        )
    }
}

/// Parses and validates a Gemini cookie string supplied via `--auth`.
/// Supports raw `Cookie` headers, `Cookie: ...`, `GEMINI_COOKIE=...`, Chrome/Firefox `cURL` commands,
/// JSON cookie exports, Netscape `cookies.txt`, tab-separated rows, and bare `__Secure-1PSID` values.
pub fn parse_cookie_input(raw: &str) -> Result<ParsedCookieInput, String> {
    parse_cookie_input_inner(raw, true)
}

fn load_cookie_from_file_path(path: &Path) -> Result<ParsedCookieInput, String> {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("har"))
    {
        let har = extract_session_from_har(path).map_err(|e| e.to_string())?;
        let Some(header) = har.cookie_header.filter(|s| !s.is_empty()) else {
            return Err(format!(
                "HAR file {} contains 0 cookies (Chrome strips cookies unless \"Export HAR (with sensitive data)\" is enabled).",
                path.display()
            ));
        };
        return parse_cookie_input(&header);
    }

    let content = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read cookie file {}: {e}", path.display()))?;
    parse_cookie_input(&content)
}

/// Resolves `--auth` input from either a direct cookie value or a cookie/HAR file (`@path` or an existing file path).
pub fn resolve_cookie_input(raw: &str, cwd: &Path) -> Result<ParsedCookieInput, String> {
    let cleaned = strip_bracketed_paste_markers(raw);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return parse_cookie_input(trimmed);
    }

    if let Some(file_spec) = trimmed.strip_prefix('@') {
        let file_spec = file_spec.trim();
        if file_spec.is_empty() {
            return Err("Expected a file path after '@'.".to_string());
        }
        let path = resolve_path(cwd, Path::new(file_spec));
        return load_cookie_from_file_path(&path);
    }

    if !trimmed.contains('=')
        && !trimmed.contains(';')
        && !trimmed.contains('\n')
        && !trimmed.contains('\r')
    {
        let candidate = resolve_path(cwd, Path::new(trimmed));
        if candidate.is_file() {
            return load_cookie_from_file_path(&candidate);
        }
    }

    parse_cookie_input(trimmed)
}

pub fn resolve_env_file_path(env_file: Option<&Path>, cwd: &Path) -> PathBuf {
    match env_file {
        Some(p) => resolve_path(cwd, p),
        None => cwd.join(".env"),
    }
}

pub fn format_dot_env_value(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

fn match_dot_env_key(line: &str, target_key: &str) -> Option<&'static str> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let (export_prefix, rest) = if let Some(after_export) = trimmed.strip_prefix("export ") {
        ("export ", after_export.trim())
    } else {
        ("", trimmed)
    };
    let (key, _) = rest.split_once('=')?;
    if key.trim() == target_key {
        Some(export_prefix)
    } else {
        None
    }
}

pub fn upsert_dot_env_var(existing: Option<&str>, key: &str, value: &str) -> String {
    let formatted = format_dot_env_value(value);
    let Some(raw) = existing.filter(|s| !s.is_empty()) else {
        return format!("{key}={formatted}\n");
    };

    let (bom, body) = match raw.strip_prefix('\u{FEFF}') {
        Some(rest) => ("\u{FEFF}", rest),
        None => ("", raw),
    };
    let eol = if body.contains("\r\n") { "\r\n" } else { "\n" };

    let mut out_lines: Vec<String> = Vec::new();
    let mut replaced = false;

    for line in body.lines() {
        if let Some(export_prefix) = match_dot_env_key(line, key) {
            if !replaced {
                out_lines.push(format!("{export_prefix}{key}={formatted}"));
                replaced = true;
            }
            // Drop any duplicate uncommented assignments for the same key.
        } else {
            out_lines.push(line.to_string());
        }
    }

    if !replaced {
        out_lines.push(format!("{key}={formatted}"));
    }

    let mut result = String::with_capacity(raw.len() + formatted.len() + key.len() + 8);
    result.push_str(bom);
    result.push_str(&out_lines.join(eol));
    result.push_str(eol);
    result
}

pub fn save_cookie_to_env_file(path: &Path, cookie_header: &str) -> Result<(), String> {
    let existed = path.exists();
    let existing = if existed {
        Some(
            fs::read_to_string(path)
                .map_err(|e| format!("Failed to read {}: {e}", path.display()))?,
        )
    } else {
        None
    };

    let updated = upsert_dot_env_var(existing.as_deref(), "GEMINI_COOKIE", cookie_header);

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Failed to create parent directory {}: {e}",
                    parent.display()
                )
            })?;
        }
    }

    if existed {
        fs::write(path, updated.as_bytes())
            .map_err(|e| format!("Failed to write {}: {e}", path.display()))?;
    } else {
        let mut opts = OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts
            .open(path)
            .map_err(|e| format!("Failed to create {}: {e}", path.display()))?;
        file.write_all(updated.as_bytes())
            .map_err(|e| format!("Failed to write {}: {e}", path.display()))?;
    }

    Ok(())
}

fn parse_model_map(raw: Option<&str>) -> Result<BTreeMap<String, Option<String>>, String> {
    let mut aliases = default_model_aliases();
    let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(aliases);
    };

    let parsed: Value =
        serde_json::from_str(text).map_err(|e| format!("Invalid GEMINI_MODEL_MAP JSON: {e}"))?;

    let Some(obj) = parsed.as_object() else {
        return Err(
            "GEMINI_MODEL_MAP must be a JSON object mapping model names to Gemini IDs or null"
                .to_string(),
        );
    };

    for (key, value) in obj {
        let clean_key = key.trim();
        if clean_key.is_empty() {
            continue;
        }
        match value {
            Value::Null => {
                aliases.insert(clean_key.to_string(), None);
            }
            Value::String(s) => {
                aliases.insert(clean_key.to_string(), Some(s.clone()));
            }
            _ => {
                return Err(format!(
                    "GEMINI_MODEL_MAP value for '{clean_key}' must be a string or null"
                ));
            }
        }
    }

    Ok(aliases)
}

pub fn load_config_from(
    overrides: LoadConfigOverrides,
    env: &BTreeMap<String, String>,
    cwd: &Path,
) -> Result<Config, String> {
    let dot_env_vars = if let Some(ref env_file) = overrides.env_file {
        let explicit_path = resolve_path(cwd, env_file);
        if !explicit_path.exists() {
            return Err(format!("Env file not found: {}", explicit_path.display()));
        }
        let raw = fs::read_to_string(&explicit_path)
            .map_err(|e| format!("Failed to read env file {}: {e}", explicit_path.display()))?;
        parse_dot_env(&raw)
    } else {
        let default_path = cwd.join(".env");
        if default_path.exists() {
            let raw = fs::read_to_string(&default_path)
                .map_err(|e| format!("Failed to read .env file {}: {e}", default_path.display()))?;
            parse_dot_env(&raw)
        } else {
            BTreeMap::new()
        }
    };

    // Merge .env without overriding explicit env vars.
    let mut merged = dot_env_vars;
    for (k, v) in env {
        merged.insert(k.clone(), v.clone());
    }

    let host = overrides
        .host
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| non_empty(merged.get("HOST")))
        .unwrap_or("127.0.0.1")
        .to_string();

    let port = match overrides.port {
        Some(p) => p,
        None => parse_u64_option(non_empty(merged.get("PORT")), "port", 0, 65535, 3000)? as u16,
    };

    let api_key = non_empty(merged.get("OPENAI_API_KEY")).map(str::to_string);

    let raw_base_url = overrides
        .gemini_base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| non_empty(merged.get("GEMINI_BASE_URL")))
        .unwrap_or("https://gemini.google.com");
    let gemini_base_url = raw_base_url.trim_end_matches('/').to_string();

    let env_authuser = non_empty(merged.get("GEMINI_AUTHUSER"));
    let authuser_explicit = overrides.authuser.is_some() || env_authuser.is_some();
    let mut authuser = match overrides.authuser {
        Some(au) => {
            if au > 99 {
                return Err(format!(
                    "Out-of-range integer for authuser: {au} (expected 0..99)"
                ));
            }
            au
        }
        None => parse_u64_option(env_authuser, "authuser", 0, 99, 0)? as u32,
    };

    let locale = non_empty(merged.get("GEMINI_LOCALE"))
        .unwrap_or("en")
        .to_string();

    let default_model = match non_empty(merged.get("GEMINI_DEFAULT_MODEL")) {
        None => DEFAULT_MODEL_ID.to_string(),
        Some(s) if s.eq_ignore_ascii_case("null") => String::new(),
        Some(s) => s.to_string(),
    };

    let strict_models = parse_bool_option(non_empty(merged.get("GEMINI_STRICT_MODELS")), false);
    let model_aliases = parse_model_map(non_empty(merged.get("GEMINI_MODEL_MAP")))?;

    let max_header_size = parse_u64_option(
        non_empty(merged.get("GEMINI_MAX_HEADER_SIZE")),
        "GEMINI_MAX_HEADER_SIZE",
        4096,
        1_048_576,
        65_536,
    )? as usize;

    let request_timeout_ms = parse_u64_option(
        non_empty(merged.get("GEMINI_REQUEST_TIMEOUT_MS")),
        "GEMINI_REQUEST_TIMEOUT_MS",
        1000,
        600_000,
        120_000,
    )?;

    let raw_log_level = non_empty(merged.get("LOG_LEVEL"))
        .unwrap_or("info")
        .to_ascii_lowercase();
    let log_level = match raw_log_level.as_str() {
        "debug" | "info" | "warn" | "error" | "silent" => raw_log_level,
        _ => "info".to_string(),
    };

    let har_path = match overrides.har_path {
        Some(p) => Some(resolve_path(cwd, &p)),
        None => non_empty(merged.get("GEMINI_HAR_PATH")).map(|s| resolve_path(cwd, Path::new(s))),
    };

    // Resolve cookies in strict priority order:
    // 0) CLI --auth override
    // 1) GEMINI_COOKIE
    // 2) GEMINI_COOKIE_FILE
    // 3) GEMINI_SECURE_1PSID (+ optional GEMINI_SECURE_1PSIDTS, GEMINI_SECURE_1PSIDCC)
    // 4) GEMINI_HAR_PATH / --har
    let mut cookie_header: Option<String> = None;
    let mut cookie_source: Option<String> = None;
    let mut har_sanitized = false;

    if let Some(raw_cookie) = overrides
        .cookie
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if let Some(normalized) = normalize_raw_cookie_header(raw_cookie) {
            cookie_header = Some(normalized);
            cookie_source = Some("cli".to_string());
        }
    }

    if cookie_header.is_none() {
        if let Some(raw_cookie) = non_empty(merged.get("GEMINI_COOKIE")) {
            if let Some(normalized) = normalize_raw_cookie_header(raw_cookie) {
                cookie_header = Some(normalized);
                cookie_source = Some("env".to_string());
            }
        }
    }

    if cookie_header.is_none() {
        if let Some(cookie_file_raw) = non_empty(merged.get("GEMINI_COOKIE_FILE")) {
            let cookie_file = resolve_path(cwd, Path::new(cookie_file_raw));
            let raw_content = fs::read_to_string(&cookie_file)
                .map_err(|e| format!("Failed to read cookie file {}: {e}", cookie_file.display()))?;
            if let Some(parsed) = parse_cookie_file_content(&raw_content) {
                cookie_header = Some(parsed);
                cookie_source = Some("cookie_file".to_string());
            }
        }
    }

    if cookie_header.is_none() {
        if let Some(psid) = non_empty(merged.get("GEMINI_SECURE_1PSID")) {
            let mut parts = vec![format!("__Secure-1PSID={psid}")];
            if let Some(psidts) = non_empty(merged.get("GEMINI_SECURE_1PSIDTS")) {
                parts.push(format!("__Secure-1PSIDTS={psidts}"));
            }
            if let Some(psidcc) = non_empty(merged.get("GEMINI_SECURE_1PSIDCC")) {
                parts.push(format!("__Secure-1PSIDCC={psidcc}"));
            }
            cookie_header = Some(parts.join("; "));
            cookie_source = Some("env_parts".to_string());
        }
    }

    if let Some(ref resolved_har) = har_path {
        if cookie_header.is_none() {
            let har_session = extract_session_from_har(resolved_har).map_err(|e| e.to_string())?;
            if let Some(ref ch) = har_session.cookie_header {
                if !ch.is_empty() {
                    cookie_header = Some(ch.clone());
                    cookie_source = Some("har".to_string());
                }
            }
            if har_session.detected_sanitized || cookie_header.is_none() {
                har_sanitized = true;
            }
            if !authuser_explicit {
                if let Some(au) = har_session.authuser {
                    authuser = au;
                }
            }
        } else if resolved_har.exists() {
            let har_session = extract_session_from_har(resolved_har).map_err(|e| e.to_string())?;
            if har_session.detected_sanitized {
                har_sanitized = true;
            }
            if !authuser_explicit {
                if let Some(au) = har_session.authuser {
                    authuser = au;
                }
            }
        }
    }

    Ok(Config {
        host,
        port,
        api_key,
        gemini_base_url,
        authuser,
        authuser_explicit,
        locale,
        cookie_header,
        cookie_source,
        har_path,
        har_sanitized,
        default_model,
        strict_models,
        model_aliases,
        max_header_size,
        request_timeout_ms,
        log_level,
    })
}

pub fn load_config(overrides: LoadConfigOverrides) -> Result<Config, String> {
    let env: BTreeMap<String, String> = std::env::vars().collect();
    let cwd = std::env::current_dir().map_err(|e| format!("Failed to determine cwd: {e}"))?;
    load_config_from(overrides, &env, &cwd)
}
