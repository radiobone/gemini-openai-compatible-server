use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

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
    pub har_path: Option<PathBuf>,
    pub authuser: Option<u32>,
    pub env_file: Option<PathBuf>,
    pub gemini_base_url: Option<String>,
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

    // Netscape cookies.txt (7 tab-separated columns).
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
            if cols.len() < 7 {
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
    // 1) GEMINI_COOKIE
    // 2) GEMINI_COOKIE_FILE
    // 3) GEMINI_SECURE_1PSID (+ optional GEMINI_SECURE_1PSIDTS, GEMINI_SECURE_1PSIDCC)
    // 4) GEMINI_HAR_PATH / --har
    let mut cookie_header: Option<String> = None;
    let mut cookie_source: Option<String> = None;
    let mut har_sanitized = false;

    if let Some(raw_cookie) = non_empty(merged.get("GEMINI_COOKIE")) {
        if let Some(normalized) = normalize_raw_cookie_header(raw_cookie) {
            cookie_header = Some(normalized);
            cookie_source = Some("env".to_string());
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
