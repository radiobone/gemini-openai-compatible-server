use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use clap::{Parser, ValueEnum};
use futures_util::StreamExt;
use serde_json::{json, Value};

use gemini_openai_compatible_server::auth::apply_auth_flag;
use gemini_openai_compatible_server::config::{load_config, LoadConfigOverrides};
use gemini_openai_compatible_server::gemini::{
    extract_session_from_har, GeminiBackend, GeminiWebClient, HarMessage,
};
use gemini_openai_compatible_server::openai::mapper::resolve_model;
use gemini_openai_compatible_server::replay::{
    HarReplayServer, RecordedStreamRequest, ReplayOptions, DEFAULT_CONVERSATION_ID,
    DEFAULT_MODEL_ID, DEFAULT_PROMPT, DEFAULT_REPLY, DEFAULT_SNLM0E,
};
use gemini_openai_compatible_server::server::spawn_server;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Mode {
    Auto,
    Live,
    Replay,
}

impl Mode {
    fn as_str(self) -> &'static str {
        match self {
            Mode::Auto => "auto",
            Mode::Live => "live",
            Mode::Replay => "replay",
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "replicate",
    about = "Replicates captured Gemini Web HAR messages through the OpenAI-compatible server"
)]
struct Cli {
    /// Set and save Gemini cookie to .env (or --env-file) before replicating.
    /// Pass a Cookie header, cURL command, JSON export, file path, `-` for stdin,
    /// or omit the value to paste interactively.
    #[arg(long, value_name = "COOKIE")]
    auth: Option<Option<String>>,

    /// HAR file to load captured turns from (defaults to GEMINI_HAR_PATH, ./gemini.google.com.har, or built-in "hello")
    #[arg(long)]
    har: Option<PathBuf>,

    /// Execution mode: auto (live if cookies configured, else replay), live, or replay
    #[arg(long, value_enum, default_value_t = Mode::Auto)]
    mode: Mode,

    /// Target an already-running OpenAI server instead of starting one in-process
    #[arg(long)]
    server_url: Option<String>,

    /// Model ID or alias to request (default: model from HAR or "56fdd199312815e2")
    #[arg(long)]
    model: Option<String>,

    /// Google multi-account slot /u/<n>/ (default: from env or HAR)
    #[arg(long)]
    authuser: Option<u32>,

    /// Optional Bearer API key when target server enforces OPENAI_API_KEY
    #[arg(long)]
    api_key: Option<String>,

    /// Optional .env file path
    #[arg(long)]
    env_file: Option<PathBuf>,
}

fn default_local_har_path() -> Option<PathBuf> {
    let candidate = PathBuf::from("gemini.google.com.har");
    if candidate.exists() {
        Some(std::fs::canonicalize(&candidate).unwrap_or(candidate))
    } else {
        None
    }
}

fn builtin_turns() -> Vec<HarMessage> {
    vec![HarMessage {
        prompt: DEFAULT_PROMPT.to_string(),
        model_id: Some(DEFAULT_MODEL_ID.to_string()),
        authuser: Some(1),
        conversation_id: Some(DEFAULT_CONVERSATION_ID.to_string()),
        response_text: Some(DEFAULT_REPLY.to_string()),
        timestamp: Some("2026-12-19T04:21:59.926Z".to_string()),
    }]
}

fn validate_models_response(payload: &Value) -> Result<Vec<String>, String> {
    if payload.get("object").and_then(Value::as_str) != Some("list") {
        return Err("GET /v1/models must return object=\"list\"".to_string());
    }
    let Some(data) = payload.get("data").and_then(Value::as_array) else {
        return Err("GET /v1/models must include data array".to_string());
    };
    if data.is_empty() {
        return Err("GET /v1/models data array must be non-empty".to_string());
    }
    let mut ids = Vec::with_capacity(data.len());
    for entry in data {
        if entry.get("object").and_then(Value::as_str) != Some("model") {
            return Err("Each /v1/models item must have object=\"model\"".to_string());
        }
        let Some(id) = entry.get("id").and_then(Value::as_str) else {
            return Err("Each /v1/models item must have string id".to_string());
        };
        ids.push(id.to_string());
    }
    Ok(ids)
}

fn validate_non_streaming_completion(payload: &Value) -> Result<(String, String), String> {
    let id = payload
        .get("id")
        .and_then(Value::as_str)
        .ok_or("Completion id must be a string")?;
    if !id.starts_with("chatcmpl-") {
        return Err(format!("Completion id must start with \"chatcmpl-\", got {id}"));
    }
    if payload.get("object").and_then(Value::as_str) != Some("chat.completion") {
        return Err("Completion object must be \"chat.completion\"".to_string());
    }
    if payload.get("created").and_then(Value::as_i64).is_none() {
        return Err("Completion created must be an integer unix timestamp".to_string());
    }
    if payload.get("model").and_then(Value::as_str).is_none() {
        return Err("Completion model must be a string".to_string());
    }
    let choices = payload
        .get("choices")
        .and_then(Value::as_array)
        .filter(|c| !c.is_empty())
        .ok_or("Completion choices must be non-empty")?;

    let choice = &choices[0];
    if choice.get("index").and_then(Value::as_u64) != Some(0) {
        return Err("choice[0].index must be 0".to_string());
    }
    if choice
        .get("message")
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str)
        != Some("assistant")
    {
        return Err("choice[0].message.role must be \"assistant\"".to_string());
    }
    let content = choice
        .get("message")
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .ok_or("choice[0].message.content must be a string")?;
    if content.is_empty() {
        return Err("choice[0].message.content must be non-empty".to_string());
    }
    if choice.get("finish_reason").and_then(Value::as_str) != Some("stop") {
        return Err("choice[0].finish_reason must be \"stop\"".to_string());
    }

    let usage = payload
        .get("usage")
        .ok_or("Completion must include usage object")?;
    if usage.get("prompt_tokens").and_then(Value::as_u64).is_none()
        || usage
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .is_none()
        || usage.get("total_tokens").and_then(Value::as_u64).is_none()
    {
        return Err("Completion usage fields must be numeric".to_string());
    }

    Ok((id.to_string(), content.to_string()))
}

struct SseResult {
    content: String,
    chunk_count: usize,
    content_delta_count: usize,
    saw_done: bool,
}

async fn read_sse_completion(response: reqwest::Response) -> Result<SseResult, String> {
    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    if !content_type.contains("text/event-stream") {
        return Err(format!(
            "Expected text/event-stream content-type, got: {content_type}"
        ));
    }

    let mut raw_bytes = Vec::new();
    let mut byte_stream = response.bytes_stream();
    while let Some(item) = byte_stream.next().await {
        let chunk = item.map_err(|e| format!("Failed reading SSE response chunk: {e}"))?;
        raw_bytes.extend_from_slice(&chunk);
    }
    let raw_text = String::from_utf8(raw_bytes)
        .map_err(|e| format!("SSE response was not valid UTF-8: {e}"))?;

    let normalized = raw_text.replace("\r\n", "\n");
    let mut saw_role = false;
    let mut saw_done = false;
    let mut finish_reason: Option<String> = None;
    let mut assembled = String::new();
    let mut chunk_count = 0usize;
    let mut content_delta_count = 0usize;
    let mut stream_id: Option<String> = None;

    for block in normalized.split("\n\n") {
        let mut data_lines = Vec::new();
        for line in block.lines() {
            if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.trim_start());
            }
        }
        if data_lines.is_empty() {
            continue;
        }
        let payload = data_lines.join("\n");
        let payload = payload.trim();
        if payload.is_empty() {
            continue;
        }
        if payload == "[DONE]" {
            saw_done = true;
            break;
        }

        let chunk: Value = serde_json::from_str(payload)
            .map_err(|e| format!("Failed to parse SSE JSON chunk: {e}"))?;
        chunk_count += 1;

        if chunk.get("object").and_then(Value::as_str) != Some("chat.completion.chunk") {
            return Err("SSE chunk object must be \"chat.completion.chunk\"".to_string());
        }
        let cid = chunk
            .get("id")
            .and_then(Value::as_str)
            .ok_or("SSE chunk id must be a string")?;
        match &stream_id {
            None => stream_id = Some(cid.to_string()),
            Some(prev) if prev != cid => {
                return Err(format!("SSE chunk id mismatch: {prev} vs {cid}"));
            }
            _ => {}
        }
        if chunk.get("created").and_then(Value::as_i64).is_none() {
            return Err("SSE chunk created must be numeric".to_string());
        }
        let choices = chunk
            .get("choices")
            .and_then(Value::as_array)
            .filter(|c| !c.is_empty())
            .ok_or("SSE chunk must have non-empty choices")?;
        let choice = &choices[0];

        if let Some(delta) = choice.get("delta") {
            if delta.get("role").and_then(Value::as_str) == Some("assistant") {
                saw_role = true;
            }
            if let Some(text) = delta.get("content").and_then(Value::as_str) {
                if !text.is_empty() {
                    assembled.push_str(text);
                    content_delta_count += 1;
                }
            }
        }
        if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
            finish_reason = Some(fr.to_string());
        }
    }

    if !saw_role {
        return Err("SSE stream must emit initial assistant role delta".to_string());
    }
    if !saw_done {
        return Err("SSE stream must terminate with data: [DONE]".to_string());
    }
    if finish_reason.as_deref() != Some("stop") {
        return Err(format!(
            "SSE stream must emit finish_reason=\"stop\", got {:?}",
            finish_reason
        ));
    }
    if assembled.is_empty() {
        return Err("Assembled SSE content must be non-empty".to_string());
    }

    Ok(SseResult {
        content: assembled,
        chunk_count,
        content_delta_count,
        saw_done,
    })
}

fn verify_replay_protocol_request(
    recorded: &RecordedStreamRequest,
    expected_prompt: &str,
    expected_model_id: Option<&str>,
    expected_path: &str,
) -> Result<usize, String> {
    let mut checks = 0usize;
    let mut check = |name: &str, ok: bool, detail: String| -> Result<(), String> {
        if !ok {
            return Err(format!("Protocol check failed ({name}): {detail}"));
        }
        checks += 1;
        Ok(())
    };

    check(
        "path",
        recorded.path == expected_path,
        format!("expected={expected_path} actual={}", recorded.path),
    )?;
    check(
        "prompt",
        recorded.prompt.as_deref() == Some(expected_prompt),
        format!(
            "expected={:?} actual={:?}",
            expected_prompt, recorded.prompt
        ),
    )?;
    check(
        "model_id",
        recorded.model_id.as_deref() == expected_model_id,
        format!(
            "expected={:?} actual={:?}",
            expected_model_id, recorded.model_id
        ),
    )?;
    check(
        "x_same_domain",
        recorded.x_same_domain.as_deref() == Some("1"),
        format!("actual={:?}", recorded.x_same_domain),
    )?;
    check(
        "at_matches_snlm0e",
        recorded.at_token.as_deref() == Some(DEFAULT_SNLM0E),
        format!("present={}", recorded.at_token.is_some()),
    )?;
    check(
        "cookie_present",
        recorded.has_cookie,
        format!("has_cookie={}", recorded.has_cookie),
    )?;
    check(
        "query_params",
        recorded.query.get("rt").map(String::as_str) == Some("c")
            && recorded.query.get("pageId").map(String::as_str) == Some("none")
            && recorded.query.contains_key("bl")
            && recorded.query.contains_key("f.sid")
            && recorded.query.contains_key("hl")
            && recorded.reqid.is_some(),
        format!(
            "keys={:?} reqid={:?}",
            recorded.query.keys().collect::<Vec<_>>(),
            recorded.reqid
        ),
    )?;
    check(
        "request_uuid_matches",
        recorded.request_uuid_header.is_some()
            && recorded.request_uuid_header == recorded.request_uuid_body,
        format!(
            "header={:?} body={:?}",
            recorded.request_uuid_header, recorded.request_uuid_body
        ),
    )?;

    Ok(checks)
}

struct TurnReport {
    index: usize,
    prompt: String,
    model: String,
    captured_reply: Option<String>,
    non_stream_reply: String,
    non_stream_ms: u128,
    non_stream_id: String,
    stream_reply: String,
    stream_ms: u128,
    stream_chunks: usize,
    stream_content_deltas: usize,
    saw_done: bool,
    exact_match_non_stream: Option<bool>,
    exact_match_stream: Option<bool>,
    protocol_checks_passed: usize,
}

async fn run(cli: Cli) -> Result<(), String> {
    // 1. Resolve HAR path (--har -> GEMINI_HAR_PATH -> ./gemini.google.com.har -> built-in fixture)
    let resolved_har_path: Option<PathBuf> = if let Some(ref p) = cli.har {
        if !p.exists() {
            return Err(format!(
                "Specified --har file does not exist: {}",
                p.display()
            ));
        }
        Some(std::fs::canonicalize(p).unwrap_or_else(|_| p.clone()))
    } else if let Ok(env_har) = std::env::var("GEMINI_HAR_PATH") {
        let trimmed = env_har.trim();
        if !trimmed.is_empty() && Path::new(trimmed).exists() {
            let p = PathBuf::from(trimmed);
            Some(std::fs::canonicalize(&p).unwrap_or(p))
        } else {
            default_local_har_path()
        }
    } else {
        default_local_har_path()
    };

    let mut har_sanitized = false;
    let mut captured_turns = builtin_turns();
    let mut source_description = "built-in secret-free fixture (\"hello\")".to_string();

    if let Some(ref har_path) = resolved_har_path {
        let session = extract_session_from_har(har_path)
            .map_err(|e| format!("Failed to parse HAR {}: {e}", har_path.display()))?;
        har_sanitized = session.detected_sanitized;
        if !session.messages.is_empty() {
            let file_name = har_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("capture.har");
            source_description = format!(
                "HAR ({file_name}, {} turn(s), sanitized={har_sanitized})",
                session.messages.len()
            );
            captured_turns = session.messages;
        }
    }

    let cwd = std::env::current_dir().map_err(|e| format!("Failed to determine cwd: {e}"))?;
    let auth_result = if let Some(auth_opt) = cli.auth {
        let saved = apply_auth_flag(auth_opt.as_deref(), cli.env_file.as_deref(), &cwd)?;
        for line in saved.format_summary_lines(&cwd) {
            println!("{line}");
        }
        Some(saved)
    } else {
        None
    };

    // 2. Load Config via src/config.rs (respecting --authuser > GEMINI_AUTHUSER > HAR > 0)
    let config = load_config(LoadConfigOverrides {
        cookie: auth_result.as_ref().map(|r| r.cookie_header.clone()),
        har_path: resolved_har_path.clone(),
        authuser: cli.authuser,
        env_file: cli.env_file.clone(),
        ..Default::default()
    })?;

    let effective_authuser = if config.authuser_explicit || resolved_har_path.is_some() {
        config.authuser
    } else {
        captured_turns
            .first()
            .and_then(|t| t.authuser)
            .unwrap_or(config.authuser)
    };
    let effective_api_key = cli.api_key.clone().or_else(|| config.api_key.clone());

    // 3. Determine effective mode
    let external_server_url = cli
        .server_url
        .as_deref()
        .map(|s| s.trim_end_matches('/').to_string());

    let mut fallback_notice: Option<String> = None;
    let effective_mode = if external_server_url.is_some() {
        match cli.mode {
            Mode::Auto => Mode::Live,
            other => other,
        }
    } else {
        match cli.mode {
            Mode::Auto => {
                if config.cookie_header.is_some() {
                    Mode::Live
                } else {
                    let reason = if har_sanitized {
                        "  Chrome DevTools strips Cookie/Set-Cookie headers from default HAR exports (0 cookies found in HAR)."
                    } else {
                        "  No GEMINI_COOKIE, GEMINI_COOKIE_FILE, GEMINI_SECURE_1PSID, or unsanitized HAR was supplied."
                    };
                    fallback_notice = Some(format!(
                        "NOTE: Falling back to --mode replay because no live Google session cookies are configured.\n\
                         {reason}\n\
                         \x20 To replicate against live gemini.google.com, supply cookies via any of:\n\
                         \x20   1) cargo run --bin replicate -- --auth \"__Secure-1PSID=...; __Secure-1PSIDTS=...\" --mode live  (or bare `--auth` to paste interactively)\n\
                         \x20   2) Chrome DevTools -> \"Export HAR (with sensitive data)\" -> GEMINI_HAR_PATH=/path/to/full.har cargo run --bin replicate -- --mode live\n\
                         \x20   3) GEMINI_COOKIE=\"__Secure-1PSID=...; __Secure-1PSIDTS=...\" GEMINI_AUTHUSER=1 cargo run --bin replicate -- --mode live\n\
                         \x20   4) GEMINI_SECURE_1PSID=\"...\" GEMINI_SECURE_1PSIDTS=\"...\" GEMINI_AUTHUSER=1 cargo run --bin replicate -- --mode live"
                    ));
                    Mode::Replay
                }
            }
            Mode::Live => {
                if config.cookie_header.is_none() {
                    return Err(
                        "Cannot run in --mode live without Google session cookies (or --server-url). \
                         Pass --auth (e.g. `--auth \"<cookie>\"` or bare `--auth` to paste interactively), \
                         or provide GEMINI_COOKIE, GEMINI_COOKIE_FILE, GEMINI_SECURE_1PSID (+ GEMINI_SECURE_1PSIDTS), \
                         or an unsanitized HAR exported with \"Export HAR (with sensitive data)\", or run with --mode replay."
                            .to_string(),
                    );
                }
                Mode::Live
            }
            Mode::Replay => Mode::Replay,
        }
    };

    // 4. Spin up in-process server (and HAR wire-replay upstream when in replay mode)
    let mut replay_upstream: Option<HarReplayServer> = None;
    let mut in_process_server = None;

    let target_base_url = if let Some(ref ext) = external_server_url {
        ext.clone()
    } else if effective_mode == Mode::Replay {
        let replay = HarReplayServer::start(ReplayOptions {
            har_path: resolved_har_path.clone(),
            authuser: effective_authuser,
            require_cookie: true,
        })
        .await
        .map_err(|e| format!("Failed to start HAR replay server: {e}"))?;

        let mut replay_config = config.clone();
        replay_config.host = "127.0.0.1".to_string();
        replay_config.port = 0;
        replay_config.authuser = effective_authuser;
        replay_config.gemini_base_url = replay.url.clone();
        replay_config.cookie_header =
            Some("__Secure-1PSID=replay-mock-sid; __Secure-1PSIDTS=replay-mock-ts".to_string());
        replay_config.cookie_source = Some("replay-mock".to_string());
        replay_config.har_sanitized = har_sanitized;

        let client: Arc<dyn GeminiBackend> = Arc::new(
            GeminiWebClient::new(&replay_config)
                .map_err(|e| format!("Failed to initialize GeminiWebClient: {e}"))?,
        );
        let server = spawn_server(client, replay_config)
            .await
            .map_err(|e| format!("Failed to start in-process OpenAI server: {e}"))?;
        let url = server.url.clone();

        replay_upstream = Some(replay);
        in_process_server = Some(server);
        url
    } else {
        let mut live_config = config.clone();
        live_config.host = "127.0.0.1".to_string();
        live_config.port = 0;
        live_config.authuser = effective_authuser;

        let client: Arc<dyn GeminiBackend> = Arc::new(
            GeminiWebClient::new(&live_config)
                .map_err(|e| format!("Failed to initialize GeminiWebClient: {e}"))?,
        );
        let server = spawn_server(client, live_config)
            .await
            .map_err(|e| format!("Failed to start in-process OpenAI server: {e}"))?;
        let url = server.url.clone();
        in_process_server = Some(server);
        url
    };

    let run_result = async {
        println!("========================================================================");
        println!("Gemini Web -> OpenAI-Compatible Server Replication (Rust)");
        println!("========================================================================");
        println!(
            "Mode:       {}{}",
            effective_mode.as_str(),
            if cli.mode == Mode::Auto {
                " (resolved from auto)"
            } else {
                ""
            }
        );
        println!("Source:     {source_description}");
        println!(
            "Server URL: {target_base_url}{}",
            if external_server_url.is_some() {
                " (external)"
            } else {
                " (in-process)"
            }
        );
        println!(
            "Authuser:   {}",
            if effective_authuser > 0 {
                format!("/u/{effective_authuser}/")
            } else {
                "/app (authuser=0)".to_string()
            }
        );
        if let Some(ref replay) = replay_upstream {
            println!(
                "Upstream:   {} (HAR wire-replay mock, har_turns_loaded={})",
                replay.url,
                replay.har_turns_loaded()
            );
        }
        if let Some(ref notice) = fallback_notice {
            println!("\n{notice}");
        }
        println!();

        let http = reqwest::Client::new();

        // 5. Check GET /v1/models
        let mut models_req = http.get(format!("{target_base_url}/v1/models"));
        if let Some(ref key) = effective_api_key {
            models_req = models_req.bearer_auth(key);
        }
        let models_res = models_req
            .send()
            .await
            .map_err(|e| format!("GET /v1/models request failed: {e}"))?;
        if !models_res.status().is_success() {
            return Err(format!(
                "GET /v1/models failed with HTTP {}",
                models_res.status().as_u16()
            ));
        }
        let models_text = models_res
            .text()
            .await
            .map_err(|e| format!("Failed reading GET /v1/models body: {e}"))?;
        let models_json: Value = serde_json::from_str(&models_text)
            .map_err(|e| format!("Failed parsing GET /v1/models JSON: {e}"))?;
        let model_ids = validate_models_response(&models_json)?;
        println!(
            "[PASS] GET /v1/models -> {} models ({})",
            model_ids.len(),
            model_ids.join(", ")
        );

        // 6. Replicate every captured turn (non-streaming + SSE streaming)
        let mut turn_reports: Vec<TurnReport> = Vec::with_capacity(captured_turns.len());
        let mut history_by_conv: HashMap<String, Vec<Value>> = HashMap::new();

        for (idx, turn) in captured_turns.iter().enumerate() {
            let requested_model = cli
                .model
                .clone()
                .or_else(|| turn.model_id.clone())
                .unwrap_or_else(|| DEFAULT_MODEL_ID.to_string());
            let conv_key = turn
                .conversation_id
                .clone()
                .unwrap_or_else(|| format!("turn-{idx}"));

            let mut messages = history_by_conv.get(&conv_key).cloned().unwrap_or_default();
            messages.push(json!({ "role": "user", "content": turn.prompt }));

            // Non-streaming POST /v1/chat/completions
            let start_non_stream = Instant::now();
            let non_stream_payload = json!({
                "model": requested_model,
                "messages": messages,
                "stream": false
            })
            .to_string();
            let mut non_stream_req = http
                .post(format!("{target_base_url}/v1/chat/completions"))
                .header(reqwest::header::CONTENT_TYPE, "application/json")
                .body(non_stream_payload);
            if let Some(ref key) = effective_api_key {
                non_stream_req = non_stream_req.bearer_auth(key);
            }
            let non_stream_res = non_stream_req
                .send()
                .await
                .map_err(|e| format!("Non-streaming POST /v1/chat/completions failed: {e}"))?;
            if !non_stream_res.status().is_success() {
                let status = non_stream_res.status().as_u16();
                let body = non_stream_res.text().await.unwrap_or_default();
                return Err(format!(
                    "Non-streaming POST /v1/chat/completions failed (HTTP {status}): {body}"
                ));
            }
            let non_stream_text = non_stream_res
                .text()
                .await
                .map_err(|e| format!("Failed reading non-streaming completion body: {e}"))?;
            let non_stream_json: Value = serde_json::from_str(&non_stream_text)
                .map_err(|e| format!("Failed parsing non-streaming completion JSON: {e}"))?;
            let (non_stream_id, non_stream_reply) =
                validate_non_streaming_completion(&non_stream_json)?;
            let non_stream_ms = start_non_stream.elapsed().as_millis();

            // Streaming SSE POST /v1/chat/completions
            let start_stream = Instant::now();
            let stream_payload = json!({
                "model": requested_model,
                "messages": messages,
                "stream": true
            })
            .to_string();
            let mut stream_req = http
                .post(format!("{target_base_url}/v1/chat/completions"))
                .header(reqwest::header::CONTENT_TYPE, "application/json")
                .body(stream_payload);
            if let Some(ref key) = effective_api_key {
                stream_req = stream_req.bearer_auth(key);
            }
            let stream_res = stream_req
                .send()
                .await
                .map_err(|e| format!("Streaming POST /v1/chat/completions failed: {e}"))?;
            if !stream_res.status().is_success() {
                let status = stream_res.status().as_u16();
                let body = stream_res.text().await.unwrap_or_default();
                return Err(format!(
                    "Streaming POST /v1/chat/completions failed (HTTP {status}): {body}"
                ));
            }
            let stream_result = read_sse_completion(stream_res).await?;
            let stream_ms = start_stream.elapsed().as_millis();

            // Accumulate history for any subsequent turn in the same conversation
            let mut next_history = messages;
            next_history.push(json!({
                "role": "assistant",
                "content": turn.response_text.as_deref().unwrap_or(&non_stream_reply)
            }));
            history_by_conv.insert(conv_key, next_history);

            let mut exact_match_non_stream = None;
            let mut exact_match_stream = None;
            if effective_mode == Mode::Replay {
                if let Some(ref captured_reply) = turn.response_text {
                    let eq_non_stream = &non_stream_reply == captured_reply;
                    let eq_stream = &stream_result.content == captured_reply;
                    exact_match_non_stream = Some(eq_non_stream);
                    exact_match_stream = Some(eq_stream);
                    if !eq_non_stream {
                        return Err(format!(
                            "Replay non-streaming reply mismatch: expected {:?}, got {:?}",
                            captured_reply, non_stream_reply
                        ));
                    }
                    if !eq_stream {
                        return Err(format!(
                            "Replay streaming reply mismatch: expected {:?}, got {:?}",
                            captured_reply, stream_result.content
                        ));
                    }
                }
            }

            let mut protocol_checks_passed = 0usize;
            if let Some(ref replay) = replay_upstream {
                let recorded = replay.recorded_requests().await;
                let base_idx = idx * 2;
                let non_stream_rec = recorded.get(base_idx).ok_or_else(|| {
                    format!("Missing recorded non-streaming StreamGenerate request #{base_idx}")
                })?;
                let stream_rec = recorded.get(base_idx + 1).ok_or_else(|| {
                    format!(
                        "Missing recorded streaming StreamGenerate request #{}",
                        base_idx + 1
                    )
                })?;

                let expected_path = if effective_authuser > 0 {
                    format!(
                        "/u/{effective_authuser}/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate"
                    )
                } else {
                    "/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate"
                        .to_string()
                };
                let resolved_model = resolve_model(&requested_model, &config)
                    .map_err(|e| format!("Model resolution failed: {}", e.message))?;

                protocol_checks_passed += verify_replay_protocol_request(
                    non_stream_rec,
                    &turn.prompt,
                    resolved_model.gemini_model_id.as_deref(),
                    &expected_path,
                )?;
                protocol_checks_passed += verify_replay_protocol_request(
                    stream_rec,
                    &turn.prompt,
                    resolved_model.gemini_model_id.as_deref(),
                    &expected_path,
                )?;
            }

            turn_reports.push(TurnReport {
                index: idx + 1,
                prompt: turn.prompt.clone(),
                model: requested_model,
                captured_reply: turn.response_text.clone(),
                non_stream_reply,
                non_stream_ms,
                non_stream_id,
                stream_reply: stream_result.content,
                stream_ms,
                stream_chunks: stream_result.chunk_count,
                stream_content_deltas: stream_result.content_delta_count,
                saw_done: stream_result.saw_done,
                exact_match_non_stream,
                exact_match_stream,
                protocol_checks_passed,
            });
        }

        // Verify >18 KiB bootstrap response headers in replay mode
        if let Some(ref replay) = replay_upstream {
            if replay.bootstrap_count() == 0 {
                return Err("Expected at least one GET /app bootstrap request".to_string());
            }
            let header_bytes = replay.bootstrap_header_bytes();
            if header_bytes <= 18 * 1024 {
                return Err(format!(
                    "Expected bootstrap headers > 18 KiB, got {header_bytes} bytes"
                ));
            }
        }

        // 7. Print clean secret-free replication report
        println!();
        println!("--- Replication Report ---");
        for report in &turn_reports {
            println!("Turn #{} (model={}):", report.index, report.model);
            println!("  Captured HAR prompt:       {:?}", report.prompt);
            match &report.captured_reply {
                Some(r) => println!("  Captured HAR reply:        {r:?}"),
                None => println!("  Captured HAR reply:        (not present in source)"),
            }
            println!(
                "  OpenAI non-stream reply:   {:?} ({} ms, id={})",
                report.non_stream_reply, report.non_stream_ms, report.non_stream_id
            );
            println!(
                "  OpenAI SSE stream reply:   {:?} ({} ms, chunks={}, content_deltas={}, [DONE]={})",
                report.stream_reply,
                report.stream_ms,
                report.stream_chunks,
                report.stream_content_deltas,
                report.saw_done
            );
            if effective_mode == Mode::Replay {
                println!(
                    "  Exact reply parity:        non-stream={:?}, stream={:?}",
                    report.exact_match_non_stream.unwrap_or(false),
                    report.exact_match_stream.unwrap_or(false)
                );
                println!(
                    "  HAR wire protocol checks:  PASS ({} assertions verified)",
                    report.protocol_checks_passed
                );
            }
        }

        if let Some(ref replay) = replay_upstream {
            let recorded_len = replay.recorded_requests().await.len();
            println!();
            println!(
                "[PASS] Upstream bootstrap large headers verified ({} bytes > 18 KiB)",
                replay.bootstrap_header_bytes()
            );
            println!(
                "[PASS] Outgoing StreamGenerate wire protocol matched HAR ({recorded_len} requests verified, 0 secrets recorded)"
            );
        }

        println!();
        println!(
            "[PASS] Replication succeeded ({}/{} turn(s), mode={}).",
            turn_reports.len(),
            captured_turns.len(),
            effective_mode.as_str()
        );

        Ok(())
    }
    .await;

    if let Some(server) = in_process_server {
        server.shutdown().await;
    }
    if let Some(replay) = replay_upstream {
        replay.shutdown().await;
    }

    run_result
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("[FAIL] Replication failed: {err}");
            ExitCode::from(1)
        }
    }
}
