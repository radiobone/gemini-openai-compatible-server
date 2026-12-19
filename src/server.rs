use std::collections::VecDeque;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::{to_bytes, Body};
use axum::extract::{DefaultBodyLimit, Path, Request, State};
use axum::http::header::{self, HeaderValue};
use axum::http::{HeaderMap, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use bytes::Bytes;
use futures_util::stream;
use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio_util::sync::{CancellationToken, DropGuard};
use uuid::Uuid;

use crate::config::Config;
use crate::gemini::{GeminiBackend, GeminiEvent, GeminiEventStream, StreamGenerateParams};
use crate::openai::mapper::{
    build_chat_completion_chunk, build_chat_completion_response, format_gemini_error,
    format_openai_error, format_sse_event, format_validation_error, get_model, list_models,
    prepare_conversation_prompt, resolve_model, validate_chat_completion_request, SSE_DONE,
};

pub const DEFAULT_MAX_BODY_BYTES: usize = 2 * 1024 * 1024; // 2 MiB

#[derive(Clone)]
struct AppState {
    client: Arc<dyn GeminiBackend>,
    config: Config,
    max_body_bytes: usize,
}

pub struct RunningServer {
    pub addr: SocketAddr,
    pub url: String,
    shutdown_tx: Option<oneshot::Sender<()>>,
    join_handle: Option<tokio::task::JoinHandle<std::io::Result<()>>>,
}

impl RunningServer {
    pub async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.await;
        }
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

pub fn format_startup_summary(config: &Config, addr: SocketAddr, authenticated: bool) -> String {
    let display_url = if addr.is_ipv6() {
        format!("http://[{}]:{}", addr.ip(), addr.port())
    } else {
        format!("http://{}:{}", addr.ip(), addr.port())
    };
    let account_path = if config.authuser > 0 {
        format!("/u/{}/app", config.authuser)
    } else {
        "/app".to_string()
    };
    let default_model_display = if config.default_model.is_empty() {
        "account-default"
    } else {
        &config.default_model
    };
    let cred_status = if authenticated {
        format!(
            "configured (source: {})",
            config.cookie_source.as_deref().unwrap_or("custom")
        )
    } else {
        "NOT configured".to_string()
    };

    let mut lines = vec![
        format!("Gemini OpenAI-compatible server listening on {display_url}"),
        format!(
            "  Upstream: {}{} (authuser={}, locale={})",
            config.gemini_base_url, account_path, config.authuser, config.locale
        ),
        format!(
            "  Default model: {} (strictModels={})",
            default_model_display, config.strict_models
        ),
        format!(
            "  API key auth: {}",
            if config.api_key.is_some() {
                "enabled"
            } else {
                "disabled"
            }
        ),
        format!("  Credentials: {cred_status}"),
    ];

    if !authenticated && config.har_sanitized {
        lines.push(
            "  WARNING: The configured HAR file contains 0 cookies (Chrome strips cookies by default unless \"Export HAR (with sensitive data)\" is used).".to_string(),
        );
        lines.push(
            "  Provide live credentials via --auth (e.g. `--auth \"<cookie>\"` or bare `--auth`), GEMINI_COOKIE, GEMINI_COOKIE_FILE, GEMINI_SECURE_1PSID (+ GEMINI_SECURE_1PSIDTS), or an unsanitized --har file.".to_string(),
        );
    } else if !authenticated {
        lines.push(
            "  HINT: No Gemini session cookies configured. Chat requests will return 401 until you run with --auth (saves to .env) or supply credentials via .env / env vars (GEMINI_COOKIE, GEMINI_COOKIE_FILE, GEMINI_SECURE_1PSID, or unsanitized GEMINI_HAR_PATH).".to_string(),
        );
    }

    lines.join("\n")
}

fn attach_cors_headers(headers: &mut HeaderMap) {
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_static("*"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static("Authorization, Content-Type"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, OPTIONS"),
    );
}

fn json_response(status: StatusCode, payload: Value) -> Response {
    let body = serde_json::to_vec(&payload).unwrap_or_else(|_| b"{}".to_vec());
    let mut res = Response::builder()
        .status(status)
        .header(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json; charset=utf-8"),
        )
        .body(Body::from(body))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    attach_cors_headers(res.headers_mut());
    res
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn verify_api_key(headers: &HeaderMap, expected: Option<&str>) -> bool {
    let Some(expected_key) = expected else {
        return true;
    };
    let Some(raw_auth) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    else {
        return false;
    };

    let trimmed = raw_auth.trim();
    if !trimmed
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("bearer "))
    {
        return false;
    }
    let provided = trimmed[7..].trim();
    if provided.is_empty() {
        return false;
    }
    constant_time_eq(provided.as_bytes(), expected_key.as_bytes())
}

async fn cors_and_auth_middleware(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Response {
    if req.method() == Method::OPTIONS {
        let mut res = StatusCode::NO_CONTENT.into_response();
        attach_cors_headers(res.headers_mut());
        return res;
    }

    if req.uri().path().starts_with("/v1/")
        && !verify_api_key(req.headers(), state.config.api_key.as_deref())
    {
        let (status, body) = format_openai_error(
            401,
            "Invalid or missing API key",
            "authentication_error",
            None,
            Some("invalid_api_key"),
        );
        let mut res = json_response(status, body);
        res.headers_mut().insert(
            header::WWW_AUTHENTICATE,
            HeaderValue::from_static("Bearer"),
        );
        return res;
    }

    let mut res = next.run(req).await;
    attach_cors_headers(res.headers_mut());
    res
}

fn apply_stop_sequences(text: &str, stops: &[String]) -> (String, bool) {
    if stops.is_empty() || text.is_empty() {
        return (text.to_string(), false);
    }
    let mut earliest: Option<usize> = None;
    for seq in stops {
        if let Some(idx) = text.find(seq.as_str()) {
            earliest = Some(match earliest {
                Some(prev) => prev.min(idx),
                None => idx,
            });
        }
    }
    match earliest {
        Some(idx) => (text[..idx].to_string(), true),
        None => (text.to_string(), false),
    }
}

fn unix_timestamp() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn new_completion_id() -> String {
    let raw = Uuid::new_v4().simple().to_string();
    format!("chatcmpl-{}", &raw[..24])
}

async fn handle_health(State(state): State<AppState>) -> Response {
    json_response(
        StatusCode::OK,
        json!({
            "status": "ok",
            "authenticated": state.client.has_credentials(),
            "authuser": state.config.authuser,
            "har_sanitized": state.config.har_sanitized,
        }),
    )
}

async fn handle_list_models(State(state): State<AppState>) -> Response {
    json_response(StatusCode::OK, list_models(&state.config))
}

async fn handle_get_model(
    State(state): State<AppState>,
    path_res: Result<Path<String>, axum::extract::rejection::PathRejection>,
) -> Response {
    let Path(model_id) = match path_res {
        Ok(p) => p,
        Err(_) => {
            let (status, body) = format_openai_error(
                400,
                "Invalid model identifier encoding",
                "invalid_request_error",
                Some("model"),
                Some("invalid_request_error"),
            );
            return json_response(status, body);
        }
    };

    match get_model(&model_id, &state.config) {
        Some(model) => json_response(StatusCode::OK, model),
        None => {
            let (status, body) = format_openai_error(
                404,
                &format!("The model '{model_id}' does not exist"),
                "invalid_request_error",
                Some("model"),
                Some("model_not_found"),
            );
            json_response(status, body)
        }
    }
}

struct SseStreamState {
    upstream: GeminiEventStream,
    pending_chunks: VecDeque<Bytes>,
    finished: bool,
    completion_id: String,
    created: i64,
    public_model: String,
    stop: Option<Vec<String>>,
    max_stop_bytes: usize,
    pending_stop_buffer: String,
    hit_stop_sequence: bool,
    received_content_delta: bool,
    received_reasoning_delta: bool,
    finish_reason: String,
    cancel: CancellationToken,
    drop_guard: Option<DropGuard>,
}

impl SseStreamState {
    fn push_chunk(&mut self, delta: Value, finish_reason: Option<&str>) {
        let chunk = build_chat_completion_chunk(
            &self.completion_id,
            self.created,
            &self.public_model,
            delta,
            finish_reason,
        );
        self.pending_chunks
            .push_back(Bytes::from(format_sse_event(&chunk)));
    }

    fn emit_reasoning_delta(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        self.push_chunk(json!({ "reasoning_content": text }), None);
    }

    fn emit_content_delta(&mut self, text: &str) {
        if text.is_empty() || self.hit_stop_sequence {
            return;
        }
        let Some(ref stops) = self.stop else {
            self.push_chunk(json!({ "content": text }), None);
            return;
        };

        self.pending_stop_buffer.push_str(text);
        let (checked_text, stopped) = apply_stop_sequences(&self.pending_stop_buffer, stops);
        if stopped {
            self.hit_stop_sequence = true;
            self.pending_stop_buffer.clear();
            if !checked_text.is_empty() {
                self.push_chunk(json!({ "content": checked_text }), None);
            }
            return;
        }

        let keep_tail = self.max_stop_bytes.saturating_sub(1);
        if self.pending_stop_buffer.len() > keep_tail {
            let mut split_at = self.pending_stop_buffer.len() - keep_tail;
            while split_at > 0 && !self.pending_stop_buffer.is_char_boundary(split_at) {
                split_at -= 1;
            }
            if split_at > 0 {
                let to_emit = self.pending_stop_buffer[..split_at].to_string();
                self.pending_stop_buffer.drain(..split_at);
                self.push_chunk(json!({ "content": to_emit }), None);
            }
        }
    }

    fn handle_event(&mut self, event: GeminiEvent) {
        match event {
            GeminiEvent::Delta {
                content, reasoning, ..
            } => {
                if let Some(r) = reasoning {
                    if !r.is_empty() {
                        self.received_reasoning_delta = true;
                        self.emit_reasoning_delta(&r);
                    }
                }
                if let Some(c) = content {
                    if !c.is_empty() {
                        self.received_content_delta = true;
                        self.emit_content_delta(&c);
                    }
                }
            }
            GeminiEvent::Done {
                content,
                reasoning,
                finish_reason,
                ..
            } => {
                if !self.received_reasoning_delta && !reasoning.is_empty() {
                    self.received_reasoning_delta = true;
                    self.emit_reasoning_delta(&reasoning);
                }
                if !self.received_content_delta && !self.hit_stop_sequence && !content.is_empty() {
                    self.received_content_delta = true;
                    self.emit_content_delta(&content);
                }
                if !finish_reason.is_empty() {
                    self.finish_reason = finish_reason;
                }
            }
        }
    }

    fn finalize_ok(&mut self) {
        if !self.hit_stop_sequence && !self.pending_stop_buffer.is_empty() {
            let remaining = std::mem::take(&mut self.pending_stop_buffer);
            self.push_chunk(json!({ "content": remaining }), None);
        }
        let reason = if self.hit_stop_sequence {
            "stop".to_string()
        } else {
            self.finish_reason.clone()
        };
        self.push_chunk(json!({}), Some(&reason));
        self.pending_chunks.push_back(Bytes::from_static(SSE_DONE.as_bytes()));
        self.finished = true;
    }
}

async fn handle_chat_completions(State(state): State<AppState>, req: Request) -> Response {
    let max_bytes = state.max_body_bytes;

    // Fast-fail if Content-Length already exceeds limit.
    if let Some(cl) = req
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<usize>().ok())
    {
        if cl > max_bytes {
            let (status, body) = format_openai_error(
                413,
                &format!("Request body exceeds {max_bytes} bytes limit"),
                "invalid_request_error",
                None,
                Some("request_too_large"),
            );
            let mut res = json_response(status, body);
            res.headers_mut()
                .insert(header::CONNECTION, HeaderValue::from_static("close"));
            return res;
        }
    }

    let raw_bytes = match to_bytes(req.into_body(), max_bytes).await {
        Ok(b) => b,
        Err(_) => {
            let (status, body) = format_openai_error(
                413,
                &format!("Request body exceeds {max_bytes} bytes limit"),
                "invalid_request_error",
                None,
                Some("request_too_large"),
            );
            let mut res = json_response(status, body);
            res.headers_mut()
                .insert(header::CONNECTION, HeaderValue::from_static("close"));
            return res;
        }
    };

    if raw_bytes.iter().all(|b| b.is_ascii_whitespace()) {
        let (status, body) = format_openai_error(
            400,
            "Request body must not be empty",
            "invalid_request_error",
            None,
            Some("invalid_json"),
        );
        return json_response(status, body);
    }

    let raw_json: Value = match serde_json::from_slice(&raw_bytes) {
        Ok(v) => v,
        Err(_) => {
            let (status, body) = format_openai_error(
                400,
                "Invalid JSON in request body",
                "invalid_request_error",
                None,
                Some("invalid_json"),
            );
            return json_response(status, body);
        }
    };

    let parsed = match validate_chat_completion_request(raw_json) {
        Ok(p) => p,
        Err(err) => {
            let (status, body) = format_validation_error(&err);
            return json_response(status, body);
        }
    };

    let resolved = match resolve_model(&parsed.model, &state.config) {
        Ok(r) => r,
        Err(err) => {
            let (status, body) = format_validation_error(&err);
            return json_response(status, body);
        }
    };

    let prompt_bundle =
        match prepare_conversation_prompt(&parsed.messages, resolved.gemini_model_id.as_deref()) {
            Ok(p) => p,
            Err(err) => {
                let (status, body) = format_validation_error(&err);
                return json_response(status, body);
            }
        };

    let cancel = CancellationToken::new();
    let drop_guard = cancel.clone().drop_guard();

    let completion_id = new_completion_id();
    let created = unix_timestamp();

    let params = StreamGenerateParams {
        prompt: prompt_bundle.prompt,
        fallback_prompt: Some(prompt_bundle.fallback_prompt.clone()),
        model_id: resolved.gemini_model_id,
        conversation: None,
        prefix_key: prompt_bundle.prefix_key,
        next_key: prompt_bundle.next_key,
        cancel: Some(cancel.clone()),
    };

    let mut upstream = match state.client.stream_generate(params).await {
        Ok(stream) => stream,
        Err(err) => {
            drop_guard.disarm();
            let (status, body) = format_gemini_error(&err);
            return json_response(status, body);
        }
    };

    if !parsed.stream {
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut finish_reason = "stop".to_string();

        while let Some(item) = upstream.next().await {
            match item {
                Ok(GeminiEvent::Delta {
                    content: c,
                    reasoning: r,
                    ..
                }) => {
                    if let Some(c_str) = c {
                        content.push_str(&c_str);
                    }
                    if let Some(r_str) = r {
                        reasoning.push_str(&r_str);
                    }
                }
                Ok(GeminiEvent::Done {
                    content: c,
                    reasoning: r,
                    finish_reason: fr,
                    ..
                }) => {
                    content = c;
                    reasoning = r;
                    if !fr.is_empty() {
                        finish_reason = fr;
                    }
                }
                Err(err) => {
                    drop_guard.disarm();
                    let (status, body) = format_gemini_error(&err);
                    return json_response(status, body);
                }
            }
        }

        drop_guard.disarm();

        let (final_content, stopped) = match parsed.stop.as_deref() {
            Some(stops) => apply_stop_sequences(&content, stops),
            None => (content, false),
        };
        let final_reason = if stopped { "stop" } else { &finish_reason };

        let payload = build_chat_completion_response(
            &completion_id,
            created,
            &resolved.public_model,
            &final_content,
            &reasoning,
            final_reason,
            &prompt_bundle.fallback_prompt,
        );
        return json_response(StatusCode::OK, payload);
    }

    // Streaming SSE mode: await the first item BEFORE sending 200 text/event-stream
    // so pre-stream auth/rate-limit/upstream errors return proper HTTP status JSON.
    let first_event = match upstream.next().await {
        Some(Err(err)) => {
            drop_guard.disarm();
            let (status, body) = format_gemini_error(&err);
            return json_response(status, body);
        }
        Some(Ok(ev)) => Some(ev),
        None => None,
    };

    let max_stop_bytes = parsed
        .stop
        .as_ref()
        .map(|v| v.iter().map(|s| s.len()).max().unwrap_or(0))
        .unwrap_or(0);

    let mut sse_state = SseStreamState {
        upstream,
        pending_chunks: VecDeque::new(),
        finished: false,
        completion_id,
        created,
        public_model: resolved.public_model,
        stop: parsed.stop,
        max_stop_bytes,
        pending_stop_buffer: String::new(),
        hit_stop_sequence: false,
        received_content_delta: false,
        received_reasoning_delta: false,
        finish_reason: "stop".to_string(),
        cancel,
        drop_guard: Some(drop_guard),
    };

    // Initial OpenAI assistant role chunk.
    sse_state.push_chunk(json!({ "role": "assistant", "content": "" }), None);

    if let Some(ev) = first_event {
        sse_state.handle_event(ev);
        if sse_state.hit_stop_sequence {
            sse_state.cancel.cancel();
            sse_state.finalize_ok();
        }
    } else {
        sse_state.finalize_ok();
    }

    let body_stream = stream::unfold(sse_state, |mut st| async move {
        loop {
            if let Some(bytes) = st.pending_chunks.pop_front() {
                return Some((Ok::<Bytes, Infallible>(bytes), st));
            }

            if st.finished {
                if let Some(guard) = st.drop_guard.take() {
                    guard.disarm();
                }
                return None;
            }

            if st.hit_stop_sequence {
                st.cancel.cancel();
                st.finalize_ok();
                continue;
            }

            match st.upstream.next().await {
                Some(Ok(ev)) => {
                    st.handle_event(ev);
                }
                Some(Err(err)) => {
                    let (_, err_body) = format_gemini_error(&err);
                    st.pending_chunks
                        .push_back(Bytes::from(format_sse_event(&err_body)));
                    st.pending_chunks
                        .push_back(Bytes::from_static(SSE_DONE.as_bytes()));
                    st.finished = true;
                }
                None => {
                    st.finalize_ok();
                }
            }
        }
    });

    let mut res = Response::builder()
        .status(StatusCode::OK)
        .header(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        )
        .header(
            header::CACHE_CONTROL,
            HeaderValue::from_static("no-cache, no-transform"),
        )
        .header(header::CONNECTION, HeaderValue::from_static("keep-alive"))
        .header("x-accel-buffering", HeaderValue::from_static("no"))
        .body(Body::from_stream(body_stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    attach_cors_headers(res.headers_mut());
    res
}

async fn handle_not_found(req: Request) -> Response {
    let (status, body) = format_openai_error(
        404,
        &format!("Unknown route: {} {}", req.method(), req.uri().path()),
        "invalid_request_error",
        None,
        Some("not_found"),
    );
    json_response(status, body)
}

async fn handle_method_not_allowed(req: Request) -> Response {
    let (status, body) = format_openai_error(
        405,
        &format!(
            "Method {} not allowed for {}",
            req.method(),
            req.uri().path()
        ),
        "invalid_request_error",
        None,
        Some("method_not_allowed"),
    );
    json_response(status, body)
}

pub fn create_router_with_max_body_bytes(
    client: Arc<dyn GeminiBackend>,
    config: Config,
    max_body_bytes: usize,
) -> Router {
    let state = AppState {
        client,
        config,
        max_body_bytes,
    };

    Router::new()
        .route("/health", get(handle_health))
        .route("/v1/models", get(handle_list_models))
        .route("/v1/models/{id}", get(handle_get_model))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .method_not_allowed_fallback(handle_method_not_allowed)
        .fallback(handle_not_found)
        .layer(DefaultBodyLimit::disable())
        .layer(middleware::from_fn_with_state(
            state.clone(),
            cors_and_auth_middleware,
        ))
        .with_state(state)
}

pub fn create_router(client: Arc<dyn GeminiBackend>, config: Config) -> Router {
    create_router_with_max_body_bytes(client, config, DEFAULT_MAX_BODY_BYTES)
}

pub async fn spawn_server_with_max_body_bytes(
    client: Arc<dyn GeminiBackend>,
    config: Config,
    max_body_bytes: usize,
) -> std::io::Result<RunningServer> {
    let bind_host = config.host.clone();
    let bind_port = config.port;
    let router = create_router_with_max_body_bytes(client, config, max_body_bytes);

    let listener = TcpListener::bind((bind_host.as_str(), bind_port)).await?;
    let addr = listener.local_addr()?;
    let url = if addr.is_ipv6() {
        format!("http://[{}]:{}", addr.ip(), addr.port())
    } else {
        format!("http://{}:{}", addr.ip(), addr.port())
    };

    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let join_handle = tokio::spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(async {
                let _ = shutdown_rx.await;
            })
            .await
    });

    Ok(RunningServer {
        addr,
        url,
        shutdown_tx: Some(shutdown_tx),
        join_handle: Some(join_handle),
    })
}

pub async fn spawn_server(
    client: Arc<dyn GeminiBackend>,
    config: Config,
) -> std::io::Result<RunningServer> {
    spawn_server_with_max_body_bytes(client, config, DEFAULT_MAX_BODY_BYTES).await
}
