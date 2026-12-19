use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Path as AxumPath, RawQuery, State};
use axum::http::header::{
    ACCEPT_ENCODING, CACHE_CONTROL, CONTENT_DISPOSITION, CONTENT_ENCODING, CONTENT_TYPE, COOKIE,
    PRAGMA, SET_COOKIE,
};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use bytes::Bytes;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot, Mutex};
use tokio::task::JoinHandle;
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

use crate::gemini::ConversationIds;

pub const DEFAULT_BUILD_LABEL: &str = "boq_gemini-web-uiserver_20261218.08_p0";
pub const DEFAULT_MODEL_ID: &str = "56fdd199312815e2";
pub const DEFAULT_MODEL_CODENAME: &str = "Helium";
pub const DEFAULT_SNLM0E: &str = "FAKE_REPLAY_SNLM0E_TOKEN_000:1766118119000";
pub const DEFAULT_F_SID: &str = "-4123456789012345678";
pub const DEFAULT_CONVERSATION_ID: &str = "c_92adcfe062512f57";
pub const DEFAULT_RESPONSE_ID: &str = "r_838625cd81dfccde";
pub const DEFAULT_CANDIDATE_ID: &str = "rc_5524e05b56ddeea7";
pub const DEFAULT_PROMPT: &str = "hello";
pub const DEFAULT_REPLY: &str = "Hello! How can I help you today?";
pub const DEFAULT_TITLE: &str = "Friendly Greeting";
pub const SANITIZED_TRACE_ID: &str = "replay-trace-0001";

#[derive(Debug, Clone)]
pub struct ReplayOptions {
    pub har_path: Option<PathBuf>,
    pub authuser: u32,
    pub require_cookie: bool,
}

impl Default for ReplayOptions {
    fn default() -> Self {
        Self {
            har_path: None,
            authuser: 1,
            require_cookie: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RecordedStreamRequest {
    pub path: String,
    pub query: BTreeMap<String, String>,
    pub has_cookie: bool,
    pub x_same_domain: Option<String>,
    pub model_id: Option<String>,
    pub request_uuid_header: Option<String>,
    pub request_uuid_body: Option<String>,
    pub at_token: Option<String>,
    pub prompt: Option<String>,
    pub conversation: Option<ConversationIds>,
    pub reqid: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct SanitizedHarTurn {
    pub prompt: String,
    pub authuser: u32,
    pub model_id: String,
    pub model_codename: String,
    pub conversation_id: Option<String>,
    pub response_id: Option<String>,
    pub candidate_id: Option<String>,
    pub response_text: Option<String>,
    pub frames: Vec<Vec<Value>>,
}

#[derive(Debug, Clone)]
pub struct EncodedRtC {
    pub body: String,
    pub chunks: Vec<String>,
    pub total_bytes: usize,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
struct ConversationRecord {
    last_prompt: String,
    last_response: String,
    r_id: String,
    rc_id: String,
}

struct ReplayState {
    options: ReplayOptions,
    har_turns: Vec<SanitizedHarTurn>,
    recorded_requests: Mutex<Vec<RecordedStreamRequest>>,
    conversations: Mutex<HashMap<String, ConversationRecord>>,
    bootstrap_count: AtomicUsize,
    bootstrap_header_bytes: usize,
}

pub struct HarReplayServer {
    pub addr: SocketAddr,
    pub url: String,
    state: Arc<ReplayState>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    handle: Option<JoinHandle<()>>,
}

impl HarReplayServer {
    pub async fn start(options: ReplayOptions) -> std::io::Result<Self> {
        let har_turns = match &options.har_path {
            Some(path) if path.exists() => load_sanitized_har_turns(path).unwrap_or_default(),
            _ => Vec::new(),
        };

        let (_, bootstrap_header_bytes) = build_large_bootstrap_headers(options.authuser);

        let state = Arc::new(ReplayState {
            options,
            har_turns,
            recorded_requests: Mutex::new(Vec::new()),
            conversations: Mutex::new(HashMap::new()),
            bootstrap_count: AtomicUsize::new(0),
            bootstrap_header_bytes,
        });

        let router = Router::new()
            .route("/app", get(handle_app_default))
            .route("/u/{authuser}/app", get(handle_app_user))
            .route(
                "/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate",
                post(handle_stream_generate_default),
            )
            .route(
                "/u/{authuser}/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate",
                post(handle_stream_generate_user),
            )
            .with_state(Arc::clone(&state));

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let url = format!("http://127.0.0.1:{}", addr.port());

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, router)
                .with_graceful_shutdown(async {
                    let _ = shutdown_rx.await;
                })
                .await;
        });

        Ok(Self {
            addr,
            url,
            state,
            shutdown_tx: Some(shutdown_tx),
            handle: Some(handle),
        })
    }

    pub async fn recorded_requests(&self) -> Vec<RecordedStreamRequest> {
        self.state.recorded_requests.lock().await.clone()
    }

    pub fn bootstrap_header_bytes(&self) -> usize {
        self.state.bootstrap_header_bytes
    }

    pub fn bootstrap_count(&self) -> usize {
        self.state.bootstrap_count.load(Ordering::Relaxed)
    }

    pub fn har_turns_loaded(&self) -> usize {
        self.state.har_turns.len()
    }

    pub async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.await;
        }
    }
}

impl Drop for HarReplayServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

fn random_hex_16() -> String {
    let raw = Uuid::new_v4().simple().to_string();
    raw[..16].to_string()
}

fn is_cookie_authorized(cookie_header: Option<&str>, require_cookie: bool) -> bool {
    if !require_cookie {
        return true;
    }
    let Some(header) = cookie_header else {
        return false;
    };
    let trimmed = header.trim();
    if trimmed.is_empty() {
        return false;
    }
    let pairs: Vec<&str> = trimmed
        .split(';')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    if pairs.is_empty() {
        return false;
    }
    for pair in pairs {
        if let Some((_, val)) = pair.split_once('=') {
            let lower = val.trim().to_ascii_lowercase();
            if matches!(lower.as_str(), "expired" | "invalid" | "rejected") {
                return false;
            }
        }
    }
    true
}

fn build_large_bootstrap_headers(authuser: u32) -> (HeaderMap, usize) {
    let mut headers = HeaderMap::new();
    headers.insert(
        CONTENT_TYPE,
        HeaderValue::from_static("text/html; charset=utf-8"),
    );
    headers.insert(
        CACHE_CONTROL,
        HeaderValue::from_static("no-cache, no-store, max-age=0, must-revalidate"),
    );
    headers.insert(PRAGMA, HeaderValue::from_static("no-cache"));
    headers.insert(
        HeaderName::from_static("x-frame-options"),
        HeaderValue::from_static("SAMEORIGIN"),
    );
    headers.insert(
        HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
    headers.append(
        SET_COOKIE,
        HeaderValue::from_static("NID=replay-nid-token-0000; Path=/; HttpOnly"),
    );
    headers.append(
        SET_COOKIE,
        HeaderValue::from_static("COMPASS=replay-compass-token-0000; Path=/; HttpOnly"),
    );
    headers.insert(
        HeaderName::from_static("content-security-policy"),
        HeaderValue::from_static(
            "default-src 'self' https://gemini.google.com https://*.gstatic.com; script-src 'strict-dynamic' 'nonce-replay0000'; object-src 'none'; base-uri 'self'",
        ),
    );
    if let Ok(val) = HeaderValue::from_str(&authuser.to_string()) {
        headers.insert(HeaderName::from_static("x-replay-authuser"), val);
    }

    // Add >21 KiB of response headers to exercise large HTTP header handling (>16 KiB).
    let pad = "a".repeat(1024);
    for i in 0..20 {
        let name = format!("x-replay-header-pad-{i:02}");
        let value = format!("v{i}-{pad}");
        if let (Ok(hname), Ok(hval)) = (
            HeaderName::from_bytes(name.as_bytes()),
            HeaderValue::from_str(&value),
        ) {
            headers.insert(hname, hval);
        }
    }

    let mut total_bytes = "HTTP/1.1 200 OK\r\n".len();
    for (name, val) in &headers {
        total_bytes += name.as_str().len() + 2 + val.as_bytes().len() + 2;
    }
    total_bytes += 2; // trailing CRLF

    (headers, total_bytes)
}

fn render_app_html(authuser: u32, authorized: bool) -> String {
    let base_path = if authuser > 0 {
        format!("/u/{authuser}/_/BardChatUi/")
    } else {
        "/_/BardChatUi/".to_string()
    };
    let im6cmf = base_path.trim_end_matches('/');

    let mut wiz = serde_json::Map::new();
    wiz.insert("cfb2h".to_string(), json!(DEFAULT_BUILD_LABEL));
    wiz.insert("FdrFJe".to_string(), json!(DEFAULT_F_SID));
    wiz.insert("eptZe".to_string(), json!(base_path));
    wiz.insert("Im6cmf".to_string(), json!(im6cmf));
    wiz.insert(
        "S06Grb".to_string(),
        json!(if authorized {
            "100000000000000000000"
        } else {
            ""
        }),
    );
    if authorized {
        wiz.insert("SNlM0e".to_string(), json!(DEFAULT_SNLM0E));
    }

    let wiz_json = serde_json::to_string(&Value::Object(wiz)).unwrap_or_else(|_| "{}".to_string());
    format!(
        "<!doctype html>\n<html lang=\"en\">\n<head>\n  <meta charset=\"utf-8\" />\n  <title>Gemini Replay Upstream</title>\n  <script>window.WIZ_global_data = {wiz_json};</script>\n</head>\n<body><main>Gemini Web Wire-Replay Upstream</main></body>\n</html>"
    )
}

async fn handle_app_default(
    State(state): State<Arc<ReplayState>>,
    headers: HeaderMap,
) -> Response {
    serve_app_page(state, 0, headers)
}

async fn handle_app_user(
    State(state): State<Arc<ReplayState>>,
    AxumPath(authuser): AxumPath<u32>,
    headers: HeaderMap,
) -> Response {
    serve_app_page(state, authuser, headers)
}

fn serve_app_page(state: Arc<ReplayState>, authuser: u32, req_headers: HeaderMap) -> Response {
    let cookie = req_headers.get(COOKIE).and_then(|v| v.to_str().ok());
    let authorized = is_cookie_authorized(cookie, state.options.require_cookie);
    state.bootstrap_count.fetch_add(1, Ordering::Relaxed);

    let (resp_headers, _) = build_large_bootstrap_headers(authuser);
    let html = render_app_html(authuser, authorized);

    let mut resp = (StatusCode::OK, html).into_response();
    *resp.headers_mut() = resp_headers;
    resp
}

async fn handle_stream_generate_default(
    State(state): State<Arc<ReplayState>>,
    RawQuery(raw_query): RawQuery,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    serve_stream_generate(
        state,
        0,
        "/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate".to_string(),
        raw_query,
        headers,
        body,
    )
    .await
}

async fn handle_stream_generate_user(
    State(state): State<Arc<ReplayState>>,
    AxumPath(authuser): AxumPath<u32>,
    RawQuery(raw_query): RawQuery,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    serve_stream_generate(
        state,
        authuser,
        format!("/u/{authuser}/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate"),
        raw_query,
        headers,
        body,
    )
    .await
}

fn parse_query_map(raw_query: Option<String>) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    if let Some(q) = raw_query {
        for (k, v) in url::form_urlencoded::parse(q.as_bytes()) {
            map.insert(k.into_owned(), v.into_owned());
        }
    }
    map
}

fn parse_header_str(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
}

fn accepts_brotli(headers: &HeaderMap) -> bool {
    let Some(raw) = headers.get(ACCEPT_ENCODING).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    for part in raw.split(',') {
        let mut pieces = part.trim().split(';');
        let encoding = pieces.next().unwrap_or("").trim().to_ascii_lowercase();
        if encoding != "br" {
            continue;
        }
        let mut zero_q = false;
        for param in pieces {
            let trimmed = param.trim();
            if let Some(qval) = trimmed.strip_prefix("q=") {
                if let Ok(q) = qval.trim().parse::<f32>() {
                    if q <= 0.0 {
                        zero_q = true;
                    }
                }
            }
        }
        if !zero_q {
            return true;
        }
    }
    false
}

fn parse_conversation_tuple(val: Option<&Value>) -> Option<ConversationIds> {
    let arr = val?.as_array()?;
    let c_id = arr.first()?.as_str()?.trim();
    let r_id = arr.get(1)?.as_str()?.trim();
    let rc_id = arr.get(2)?.as_str()?.trim();
    if c_id.is_empty() || r_id.is_empty() || rc_id.is_empty() {
        return None;
    }
    Some(ConversationIds {
        c_id: c_id.to_string(),
        r_id: r_id.to_string(),
        rc_id: rc_id.to_string(),
    })
}

async fn serve_stream_generate(
    state: Arc<ReplayState>,
    _authuser: u32,
    path: String,
    raw_query: Option<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let query = parse_query_map(raw_query);
    let reqid = query.get("_reqid").and_then(|v| v.parse::<i64>().ok());

    let mut form_at: Option<String> = None;
    let mut form_f_req: Option<String> = None;
    for (k, v) in url::form_urlencoded::parse(&body) {
        match k.as_ref() {
            "at" => form_at = Some(v.into_owned()),
            "f.req" => form_f_req = Some(v.into_owned()),
            _ => {}
        }
    }

    let outer_f_req: Option<Value> = form_f_req
        .as_deref()
        .and_then(|raw| serde_json::from_str(raw).ok());
    let inner_f_req: Option<Value> = outer_f_req
        .as_ref()
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.get(1))
        .and_then(|v| v.as_str())
        .and_then(|s| serde_json::from_str(s).ok());

    let prompt = inner_f_req
        .as_ref()
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.first())
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.first())
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let conversation = inner_f_req
        .as_ref()
        .and_then(|v| v.as_array())
        .and_then(|arr| parse_conversation_tuple(arr.get(2)));

    let request_uuid_body = inner_f_req
        .as_ref()
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.get(59))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let cookie_header = headers.get(COOKIE).and_then(|v| v.to_str().ok());
    let has_cookie = cookie_header
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);
    let cookie_authorized = is_cookie_authorized(cookie_header, state.options.require_cookie);

    let x_same_domain = parse_header_str(&headers, "x-same-domain");
    let model_id = parse_header_str(&headers, "x-goog-ext-525001261-jspb")
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|v| v.as_array().and_then(|a| a.get(4)).and_then(|m| m.as_str()).map(String::from));

    let request_uuid_header = parse_header_str(&headers, "x-goog-ext-525005358-jspb")
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|v| v.as_array().and_then(|a| a.first()).and_then(|u| u.as_str()).map(String::from));

    let record = RecordedStreamRequest {
        path,
        query,
        has_cookie,
        x_same_domain: x_same_domain.clone(),
        model_id: model_id.clone(),
        request_uuid_header,
        request_uuid_body,
        at_token: form_at.clone(),
        prompt: prompt.clone(),
        conversation: conversation.clone(),
        reqid,
    };
    state.recorded_requests.lock().await.push(record);

    // Validate required protocol headers & fields
    if !cookie_authorized {
        return json_error(StatusCode::UNAUTHORIZED, "Missing or unauthorized cookie");
    }
    if x_same_domain.as_deref() != Some("1") {
        return json_error(
            StatusCode::BAD_REQUEST,
            "Missing required header x-same-domain: 1",
        );
    }
    if form_at.as_deref() != Some(DEFAULT_SNLM0E) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "Invalid or missing at (SNlM0e) token",
        );
    }
    let Some(prompt_text) = prompt else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "Invalid f.req JSON array or missing prompt at inner[0][0]",
        );
    };

    let frames = resolve_turn_frames(&state, &prompt_text, conversation.as_ref(), model_id.as_deref()).await;
    let encoded = encode_rtc_frames(&frames);
    let use_brotli = accepts_brotli(&headers);

    let mut resp_headers = HeaderMap::new();
    resp_headers.insert(
        CONTENT_TYPE,
        HeaderValue::from_static("application/json; charset=utf-8"),
    );
    resp_headers.insert(
        CONTENT_DISPOSITION,
        HeaderValue::from_static("attachment; filename=\"response.bin\""),
    );
    resp_headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-cache, no-store"));
    if use_brotli {
        resp_headers.insert(CONTENT_ENCODING, HeaderValue::from_static("br"));
    }

    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(16);
    tokio::spawn(async move {
        if use_brotli {
            let mut compressed = Vec::new();
            let mut compressor = brotli::CompressorWriter::new(&mut compressed, 4096, 4, 22);
            for chunk in &encoded.chunks {
                if compressor.write_all(chunk.as_bytes()).is_err() {
                    return;
                }
                if compressor.flush().is_err() {
                    return;
                }
            }
            drop(compressor);

            // Emit compressed output in realistic incremental chunks
            let step = (compressed.len() / 4).max(64);
            for slice in compressed.chunks(step) {
                if tx.send(Ok(Bytes::copy_from_slice(slice))).await.is_err() {
                    return;
                }
                tokio::task::yield_now().await;
            }
        } else {
            for chunk in encoded.chunks {
                if tx.send(Ok(Bytes::from(chunk))).await.is_err() {
                    return;
                }
                tokio::task::yield_now().await;
            }
        }
    });

    let stream = ReceiverStream::new(rx);
    let mut resp = Response::new(Body::from_stream(stream));
    *resp.status_mut() = StatusCode::OK;
    *resp.headers_mut() = resp_headers;
    resp
}

fn json_error(status: StatusCode, msg: &str) -> Response {
    let body = serde_json::to_string(&json!({ "error": msg })).unwrap_or_else(|_| "{}".to_string());
    let mut resp = (status, body).into_response();
    resp.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("application/json; charset=utf-8"),
    );
    resp
}

async fn resolve_turn_frames(
    state: &ReplayState,
    prompt: &str,
    conversation: Option<&ConversationIds>,
    model_id: Option<&str>,
) -> Vec<Vec<Value>> {
    let is_continuation = conversation.map(|c| c.c_id.starts_with("c_")).unwrap_or(false);

    // 1. HAR-backed sanitized StreamGenerate frames for fresh matching prompts
    if !is_continuation && !state.har_turns.is_empty() {
        if let Some(matched) = state.har_turns.iter().find(|t| t.prompt == prompt) {
            if let Some(c_id) = &matched.conversation_id {
                state.conversations.lock().await.insert(
                    c_id.clone(),
                    ConversationRecord {
                        last_prompt: prompt.to_string(),
                        last_response: matched.response_text.clone().unwrap_or_default(),
                        r_id: matched.response_id.clone().unwrap_or_default(),
                        rc_id: matched.candidate_id.clone().unwrap_or_default(),
                    },
                );
            }
            return matched.frames.clone();
        }
    }

    // 2. Built-in secret-free "hello" fixture for fresh turns
    if !is_continuation && prompt == DEFAULT_PROMPT {
        state.conversations.lock().await.insert(
            DEFAULT_CONVERSATION_ID.to_string(),
            ConversationRecord {
                last_prompt: prompt.to_string(),
                last_response: DEFAULT_REPLY.to_string(),
                r_id: DEFAULT_RESPONSE_ID.to_string(),
                rc_id: DEFAULT_CANDIDATE_ID.to_string(),
            },
        );
        return build_turn_frames(
            DEFAULT_REPLY,
            Some(&[
                "Hello! ",
                "Hello! How can I help ",
                "Hello! How can I help you today?",
            ]),
            DEFAULT_CONVERSATION_ID,
            DEFAULT_RESPONSE_ID,
            DEFAULT_CANDIDATE_ID,
            model_id.unwrap_or(DEFAULT_MODEL_ID),
            DEFAULT_MODEL_CODENAME,
            DEFAULT_TITLE,
            "",
        );
    }

    // 3. Multi-turn continuation or generic echo fallback
    let c_id = match conversation {
        Some(conv) if conv.c_id.starts_with("c_") => conv.c_id.clone(),
        _ => format!("c_{}", random_hex_16()),
    };
    let r_id = format!("r_{}", random_hex_16());
    let rc_id = format!("rc_{}", random_hex_16());

    let reply_text = if is_continuation {
        format!("Continued [{c_id}]: {prompt}")
    } else {
        format!("Echo: {prompt}")
    };

    // Split safely on a UTF-8 char boundary for cumulative streaming chunks
    let half_chars = (reply_text.chars().count() / 2).max(1);
    let split_idx = reply_text
        .char_indices()
        .nth(half_chars)
        .map(|(idx, _)| idx)
        .unwrap_or(reply_text.len());
    let chunk1 = &reply_text[..split_idx];

    state.conversations.lock().await.insert(
        c_id.clone(),
        ConversationRecord {
            last_prompt: prompt.to_string(),
            last_response: reply_text.clone(),
            r_id: r_id.clone(),
            rc_id: rc_id.clone(),
        },
    );

    build_turn_frames(
        &reply_text,
        Some(&[chunk1, &reply_text]),
        &c_id,
        &r_id,
        &rc_id,
        model_id.unwrap_or(DEFAULT_MODEL_ID),
        DEFAULT_MODEL_CODENAME,
        if is_continuation {
            "Continued Chat"
        } else {
            "Replay Chat"
        },
        "",
    )
}

/// Encodes frame envelope lists into Gemini's byte-exact `rt=c` wire format:
///   `)]}'\n\n` + `<N_0>\n<JSON_0>\n` + ... + `<N_e>\n[["e",<count>,null,null,<totalBytes>]]\n`
/// where `N == line.len() + 2`.
pub fn encode_rtc_frames(frame_envelopes_list: &[Vec<Value>]) -> EncodedRtC {
    let prefix = ")]}'\n\n";
    let mut chunks = Vec::with_capacity(frame_envelopes_list.len() + 2);
    chunks.push(prefix.to_string());
    let mut pre_bytes = prefix.len();
    let mut envelope_count: usize = 0;

    for frame in frame_envelopes_list {
        if frame.is_empty() {
            continue;
        }
        let filtered: Vec<&Value> = frame
            .iter()
            .filter(|env| {
                !env.as_array()
                    .and_then(|a| a.first())
                    .and_then(|v| v.as_str())
                    .map(|tag| tag == "e")
                    .unwrap_or(false)
            })
            .collect();
        if filtered.is_empty() {
            continue;
        }

        let line = serde_json::to_string(&filtered).unwrap_or_else(|_| "[]".to_string());
        let declared_len = line.len() + 2;
        let chunk = format!("{declared_len}\n{line}\n");
        pre_bytes += chunk.len();
        envelope_count += filtered.len();
        chunks.push(chunk);
    }

    // Converge fixed-point byte total for the final ["e", count, null, null, total_bytes] frame.
    let total_envelopes = envelope_count + 1;
    let mut total_bytes = pre_bytes + 30;
    let mut end_chunk = String::new();
    for _ in 0..6 {
        let end_line =
            serde_json::to_string(&json!([["e", total_envelopes, null, null, total_bytes]]))
                .unwrap_or_else(|_| "[]".to_string());
        let end_declared = end_line.len() + 2;
        end_chunk = format!("{end_declared}\n{end_line}\n");
        let next_total = pre_bytes + end_chunk.len();
        if next_total == total_bytes {
            break;
        }
        total_bytes = next_total;
    }

    chunks.push(end_chunk);
    let body = chunks.concat();
    EncodedRtC {
        body,
        chunks,
        total_bytes,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_candidate_inner(
    conversation_id: &str,
    response_id: &str,
    candidate_id: &str,
    text: &str,
    reasoning: &str,
    is_final: bool,
    model_id: &str,
    model_codename: &str,
) -> Value {
    let mut cand = vec![Value::Null; 38];
    cand[0] = json!(candidate_id);
    cand[1] = json!([text]);
    cand[8] = json!([if is_final { 2 } else { 1 }]);
    cand[9] = json!("en");
    cand[12] = json!([null, null, null, null, null, null, null, []]);
    cand[28] = json!([]);
    cand[37] = if reasoning.is_empty() {
        json!([])
    } else {
        json!([[reasoning]])
    };

    let mut inner = vec![Value::Null; if is_final { 64 } else { 60 }];
    inner[1] = json!([conversation_id, response_id]);
    inner[4] = json!([cand]);
    inner[5] = Value::Null; // Explicitly null — never include IP geolocation PII
    inner[8] = json!("en");
    inner[14] = json!(is_final);
    inner[19] = json!("en");
    inner[23] = json!(false);
    inner[26] = json!([[[[null, [null, 0, text]]]]]);
    inner[39] = json!(model_id);
    inner[42] = json!(model_codename);
    inner[43] = json!(false);
    if is_final {
        inner[63] = json!(1);
    }
    Value::Array(inner)
}

#[allow(clippy::too_many_arguments)]
pub fn build_turn_frames(
    response_text: &str,
    cumulative_chunks: Option<&[&str]>,
    conversation_id: &str,
    response_id: &str,
    candidate_id: &str,
    model_id: &str,
    model_codename: &str,
    title: &str,
    reasoning: &str,
) -> Vec<Vec<Value>> {
    let snapshots: Vec<&str> = match cumulative_chunks {
        Some(list) if !list.is_empty() => list.to_vec(),
        _ => vec![response_text],
    };
    let final_text = *snapshots.last().unwrap_or(&response_text);

    let mut frames: Vec<Vec<Value>> = Vec::new();

    // Frame 0: Ack frame
    let ack_inner = json!([
        null,
        [conversation_id, response_id],
        { "18": response_id, "21": ["replay-ack"], "44": true }
    ]);
    frames.push(vec![json!(["wrb.fr", null, ack_inner.to_string()])]);

    // Cumulative in-progress content snapshots
    for snap in &snapshots {
        let inner = build_candidate_inner(
            conversation_id,
            response_id,
            candidate_id,
            snap,
            reasoning,
            false,
            model_id,
            model_codename,
        );
        frames.push(vec![json!(["wrb.fr", null, inner.to_string()])]);
    }

    // Duplicate snapshot frame (mirrors HAR Frame 2 to exercise cumulative-to-delta dedup)
    let dup_inner = build_candidate_inner(
        conversation_id,
        response_id,
        candidate_id,
        final_text,
        reasoning,
        false,
        model_id,
        model_codename,
    );
    frames.push(vec![json!(["wrb.fr", null, dup_inner.to_string()])]);

    // Final content frame (cand[8]=[2], inner[14]=true, inner[63]=1)
    let final_inner = build_candidate_inner(
        conversation_id,
        response_id,
        candidate_id,
        final_text,
        reasoning,
        true,
        model_id,
        model_codename,
    );
    frames.push(vec![json!(["wrb.fr", null, final_inner.to_string()])]);

    // Metadata frames (title, checkpoint, conversation ref)
    let title_inner = json!([
        null,
        [conversation_id, response_id],
        { "11": [title], "44": true }
    ]);
    frames.push(vec![json!(["wrb.fr", null, title_inner.to_string()])]);

    let checkpoint_inner = json!([
        null,
        [conversation_id, response_id],
        { "26": "replay-checkpoint", "44": true }
    ]);
    frames.push(vec![json!(["wrb.fr", null, checkpoint_inner.to_string()])]);

    let conv_ref_inner = json!([
        null,
        [conversation_id, response_id],
        { "44": true, "46": [conversation_id, ""], "52": [] }
    ]);
    frames.push(vec![json!(["wrb.fr", null, conv_ref_inner.to_string()])]);

    // Control / telemetry frame
    frames.push(vec![
        json!(["di", 42]),
        json!(["af.httprm", 42, SANITIZED_TRACE_ID, 0]),
    ]);

    frames
}

fn parse_rtc_raw_frames(raw_text: &str) -> Vec<Vec<Value>> {
    if raw_text.is_empty() {
        return Vec::new();
    }
    let body = if let Some(rest) = raw_text.strip_prefix(")]}'") {
        rest.find('\n').map(|idx| &rest[idx + 1..]).unwrap_or("")
    } else {
        raw_text
    };

    let lines: Vec<&str> = body.lines().collect();
    let mut frames = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed.is_empty() {
            i += 1;
            continue;
        }
        if trimmed.bytes().all(|b| b.is_ascii_digit()) {
            let mut buf = String::new();
            while i + 1 < lines.len() {
                i += 1;
                if !buf.is_empty() {
                    buf.push('\n');
                }
                buf.push_str(lines[i]);
                if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(&buf) {
                    frames.push(arr);
                    break;
                }
            }
            i += 1;
            continue;
        }
        if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(trimmed) {
            frames.push(arr);
        }
        i += 1;
    }
    frames
}

fn sanitize_envelope(env: &Value) -> Value {
    let Some(arr) = env.as_array() else {
        return env.clone();
    };
    let tag = arr.first().and_then(|v| v.as_str()).unwrap_or("");

    // Replace raw HAR RPC trace ID on af.httprm control envelopes
    if tag == "af.httprm" {
        let mut out = arr.clone();
        if out.len() > 2 {
            out[2] = json!(SANITIZED_TRACE_ID);
        }
        return Value::Array(out);
    }

    if tag != "wrb.fr" {
        return env.clone();
    }
    let Some(inner_str) = arr.get(2).and_then(|v| v.as_str()) else {
        return env.clone();
    };
    let Ok(Value::Array(mut inner)) = serde_json::from_str::<Value>(inner_str) else {
        return env.clone();
    };

    // Strip IP geolocation / Maps tile PII at inner[5]
    if inner.len() > 5 && !inner[5].is_null() {
        inner[5] = Value::Null;
    }

    // Redact opaque ack & checkpoint tokens in inner[2]
    if let Some(meta) = inner.get_mut(2).and_then(|v| v.as_object_mut()) {
        if meta.contains_key("21") {
            meta.insert("21".to_string(), json!(["replay-ack"]));
        }
        if meta.contains_key("26") {
            meta.insert("26".to_string(), json!("replay-checkpoint"));
        }
    }

    let mut out = arr.clone();
    out[2] = json!(Value::Array(inner).to_string());
    Value::Array(out)
}

fn extract_authuser_from_path(pathname: &str) -> Option<u32> {
    if pathname == "/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate" {
        return Some(0);
    }
    let rest = pathname.strip_prefix("/u/")?;
    let (digits, tail) = rest.split_once('/')?;
    if tail != "_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate" {
        return None;
    }
    digits.parse::<u32>().ok()
}

/// Loads all StreamGenerate turns from a HAR file while stripping PII (`inner[5]`),
/// opaque ack/checkpoint tokens (`inner[2]["21"]`, `inner[2]["26"]`), and `af.httprm` trace IDs.
pub fn load_sanitized_har_turns(har_path: &Path) -> Result<Vec<SanitizedHarTurn>, String> {
    let raw = std::fs::read_to_string(har_path)
        .map_err(|e| format!("Failed to read HAR file {}: {e}", har_path.display()))?;
    let har: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("Failed to parse HAR JSON {}: {e}", har_path.display()))?;

    let Some(entries) = har
        .get("log")
        .and_then(|l| l.get("entries"))
        .and_then(|e| e.as_array())
    else {
        return Ok(Vec::new());
    };

    let mut turns = Vec::new();
    for entry in entries {
        let Some(req_url) = entry
            .get("request")
            .and_then(|r| r.get("url"))
            .and_then(|u| u.as_str())
        else {
            continue;
        };
        let Ok(parsed_url) = url::Url::parse(req_url) else {
            continue;
        };
        let Some(authuser) = extract_authuser_from_path(parsed_url.path()) else {
            continue;
        };

        // Extract f.req from postData.params or postData.text
        let mut f_req_raw: Option<String> = None;
        if let Some(params) = entry
            .get("request")
            .and_then(|r| r.get("postData"))
            .and_then(|p| p.get("params"))
            .and_then(|a| a.as_array())
        {
            for p in params {
                if p.get("name").and_then(|n| n.as_str()) == Some("f.req") {
                    if let Some(v) = p.get("value").and_then(|val| val.as_str()) {
                        let decoded: String = url::form_urlencoded::parse(
                            format!("k={v}").as_bytes(),
                        )
                        .next()
                        .map(|(_, val)| val.into_owned())
                        .unwrap_or_else(|| v.to_string());
                        f_req_raw = Some(decoded);
                        break;
                    }
                }
            }
        }
        if f_req_raw.is_none() {
            if let Some(text) = entry
                .get("request")
                .and_then(|r| r.get("postData"))
                .and_then(|p| p.get("text"))
                .and_then(|t| t.as_str())
            {
                for (k, v) in url::form_urlencoded::parse(text.as_bytes()) {
                    if k == "f.req" {
                        f_req_raw = Some(v.into_owned());
                        break;
                    }
                }
            }
        }

        let prompt = f_req_raw
            .as_deref()
            .and_then(|raw_f| serde_json::from_str::<Value>(raw_f).ok())
            .and_then(|outer| {
                outer
                    .as_array()
                    .and_then(|a| a.get(1))
                    .and_then(|s| s.as_str())
                    .and_then(|inner_s| serde_json::from_str::<Value>(inner_s).ok())
            })
            .and_then(|inner| {
                inner
                    .as_array()
                    .and_then(|a| a.first())
                    .and_then(|p| p.as_array())
                    .and_then(|p| p.first())
                    .and_then(|s| s.as_str())
                    .map(String::from)
            });

        let Some(prompt_text) = prompt else {
            continue;
        };

        // Extract modelId from x-goog-ext-525001261-jspb header
        let mut request_model_id: Option<String> = None;
        if let Some(req_headers) = entry
            .get("request")
            .and_then(|r| r.get("headers"))
            .and_then(|h| h.as_array())
        {
            for h in req_headers {
                let name = h.get("name").and_then(|n| n.as_str()).unwrap_or("");
                if name.eq_ignore_ascii_case("x-goog-ext-525001261-jspb") {
                    if let Some(val) = h.get("value").and_then(|v| v.as_str()) {
                        if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(val) {
                            if let Some(mid) = arr.get(4).and_then(|v| v.as_str()) {
                                request_model_id = Some(mid.to_string());
                            }
                        }
                    }
                }
            }
        }

        let resp_text = entry
            .get("response")
            .and_then(|r| r.get("content"))
            .and_then(|c| c.get("text"))
            .and_then(|t| t.as_str())
            .unwrap_or("");

        let raw_frames = parse_rtc_raw_frames(resp_text);
        let mut sanitized_frames: Vec<Vec<Value>> = Vec::new();
        for frame in raw_frames {
            let cleaned: Vec<Value> = frame
                .iter()
                .filter(|env| {
                    !env.as_array()
                        .and_then(|a| a.first())
                        .and_then(|v| v.as_str())
                        .map(|tag| tag == "e")
                        .unwrap_or(false)
                })
                .map(sanitize_envelope)
                .collect();
            if !cleaned.is_empty() {
                sanitized_frames.push(cleaned);
            }
        }

        if sanitized_frames.is_empty() {
            continue;
        }

        let mut conversation_id = None;
        let mut response_id = None;
        let mut candidate_id = None;
        let mut response_text = None;
        let mut meta_model_id = None;
        let mut model_codename = None;

        for frame in &sanitized_frames {
            for env in frame {
                let Some(arr) = env.as_array() else { continue };
                if arr.first().and_then(|v| v.as_str()) != Some("wrb.fr") {
                    continue;
                }
                let Some(inner_s) = arr.get(2).and_then(|v| v.as_str()) else {
                    continue;
                };
                let Ok(Value::Array(inner)) = serde_json::from_str::<Value>(inner_s) else {
                    continue;
                };
                if let Some(ids) = inner.get(1).and_then(|v| v.as_array()) {
                    if let Some(c) = ids.first().and_then(|v| v.as_str()) {
                        conversation_id = Some(c.to_string());
                    }
                    if let Some(r) = ids.get(1).and_then(|v| v.as_str()) {
                        response_id = Some(r.to_string());
                    }
                }
                if let Some(cand) = inner
                    .get(4)
                    .and_then(|v| v.as_array())
                    .and_then(|a| a.first())
                    .and_then(|v| v.as_array())
                {
                    if let Some(rc) = cand.first().and_then(|v| v.as_str()) {
                        candidate_id = Some(rc.to_string());
                    }
                    if let Some(txt) = cand
                        .get(1)
                        .and_then(|v| v.as_array())
                        .and_then(|a| a.first())
                        .and_then(|v| v.as_str())
                    {
                        response_text = Some(txt.to_string());
                    }
                }
                if let Some(mid) = inner.get(39).and_then(|v| v.as_str()) {
                    meta_model_id = Some(mid.to_string());
                }
                if let Some(code) = inner.get(42).and_then(|v| v.as_str()) {
                    model_codename = Some(code.to_string());
                }
            }
        }

        turns.push(SanitizedHarTurn {
            prompt: prompt_text,
            authuser,
            model_id: request_model_id
                .or(meta_model_id)
                .unwrap_or_else(|| DEFAULT_MODEL_ID.to_string()),
            model_codename: model_codename.unwrap_or_else(|| DEFAULT_MODEL_CODENAME.to_string()),
            conversation_id,
            response_id,
            candidate_id,
            response_text,
            frames: sanitized_frames,
        });
    }

    Ok(turns)
}
