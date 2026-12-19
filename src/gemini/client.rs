use std::collections::{BTreeMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use futures_core::Stream;
use futures_util::StreamExt;
use reqwest::header::CONTENT_TYPE;
use reqwest::{Method, Url};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::config::Config;

use super::framing::parse_gemini_stream;
use super::http::{
    GeminiError, GeminiErrorCode, GeminiHttpClient, HttpRequestOptions, DEFAULT_USER_AGENT,
};
use super::session::{GeminiSessionManager, SessionTokens};

pub const DEFAULT_MODEL_ID: &str = "56fdd199312815e2";
const DEFAULT_FEATURE_IDS: &[i64] = &[4, 33, 22, 5, 6, 8, 16, 19, 20, 38, 41, 50, 43, 52];
const DEFAULT_CAPABILITY_IDS: &[i64] = &[4, 52, 27, 28, 48, 16, 19, 12, 41];
const DEFAULT_CACHE_SIZE: usize = 200;
const DEFAULT_CACHE_TTL_MS: u64 = 30 * 60 * 1000;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
pub type GeminiEventStream = Pin<Box<dyn Stream<Item = Result<GeminiEvent, GeminiError>> + Send>>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConversationIds {
    pub c_id: String,
    pub r_id: String,
    pub rc_id: String,
}

impl ConversationIds {
    fn is_valid(&self) -> bool {
        !self.c_id.is_empty() && !self.r_id.is_empty() && !self.rc_id.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GeminiEvent {
    Delta {
        content: Option<String>,
        reasoning: Option<String>,
        conversation_id: Option<String>,
        response_id: Option<String>,
        candidate_id: Option<String>,
        model_id: Option<String>,
        model_codename: Option<String>,
    },
    Done {
        content: String,
        reasoning: String,
        finish_reason: String,
        conversation_id: Option<String>,
        response_id: Option<String>,
        candidate_id: Option<String>,
        title: Option<String>,
        model_id: Option<String>,
        model_codename: Option<String>,
    },
}

#[derive(Debug, Clone, Default)]
pub struct StreamGenerateParams {
    pub prompt: String,
    pub fallback_prompt: Option<String>,
    pub model_id: Option<String>,
    pub conversation: Option<ConversationIds>,
    pub prefix_key: Option<String>,
    pub next_key: Option<String>,
    pub cancel: Option<CancellationToken>,
}

pub trait GeminiBackend: Send + Sync {
    fn has_credentials(&self) -> bool;
    fn stream_generate(
        &self,
        params: StreamGenerateParams,
    ) -> BoxFuture<'_, Result<GeminiEventStream, GeminiError>>;
}

#[derive(Debug, Clone)]
pub struct BuiltStreamPayload {
    pub body: String,
    pub request_uuid: String,
    pub nonce_hex: String,
}

/// Builds the URL-encoded `StreamGenerate` form body (`f.req` and `at`) matching `docs/protocol.md` §4.
pub fn build_stream_generate_payload(
    prompt: &str,
    locale: &str,
    conversation: Option<&ConversationIds>,
    snlm0e: &str,
    request_uuid: Option<&str>,
    nonce_hex: Option<&str>,
) -> BuiltStreamPayload {
    let req_uuid = request_uuid
        .map(str::to_string)
        .unwrap_or_else(|| Uuid::new_v4().to_string().to_uppercase());
    let nonce = nonce_hex
        .map(str::to_string)
        .unwrap_or_else(|| Uuid::new_v4().simple().to_string());

    let mut inner: Vec<Value> = vec![Value::Null; 99];
    inner[0] = json!([prompt, 0, null, null, null, null, 0]);
    inner[1] = json!([locale]);
    inner[2] = match conversation.filter(|c| c.is_valid()) {
        Some(c) => json!([c.c_id, c.r_id, c.rc_id]),
        None => Value::Null,
    };
    inner[3] = Value::String(String::new());
    inner[4] = Value::String(nonce.clone());
    inner[6] = json!([1]);
    inner[7] = json!(1);
    inner[10] = json!(1);
    inner[11] = json!(0);
    inner[15] = json!([null, null, null, null, null, null, [539]]);
    inner[17] = json!([[0]]);
    inner[18] = json!(0);
    inner[22] = json!([null, null, null, null, null, null, null, [1, null, null, null, 1]]);
    inner[27] = json!(1);
    inner[30] = json!(DEFAULT_CAPABILITY_IDS);
    inner[49] = json!(0);
    inner[53] = json!(0);
    inner[59] = Value::String(req_uuid.clone());
    inner[61] = json!([]);
    inner[68] = json!(2);
    inner[79] = json!(1);
    inner[80] = json!(1);
    inner[91] = json!(1);
    inner[96] = json!(0);
    inner[98] = json!(1);

    let inner_json = serde_json::to_string(&inner).expect("serializing inner f.req array");
    let f_req = serde_json::to_string(&json!([null, inner_json])).expect("serializing outer f.req");

    let mut serializer = url::form_urlencoded::Serializer::new(String::new());
    serializer.append_pair("f.req", &f_req);
    if !snlm0e.is_empty() {
        serializer.append_pair("at", snlm0e);
    }

    BuiltStreamPayload {
        body: serializer.finish(),
        request_uuid: req_uuid,
        nonce_hex: nonce,
    }
}

/// Builds the HTTP headers for `StreamGenerate` matching `docs/protocol.md` §3.3–3.4.
#[allow(clippy::too_many_arguments)]
pub fn build_stream_generate_headers(
    model_id: Option<&str>,
    locale: &str,
    bl: &str,
    client_session_uuid: &str,
    request_uuid: &str,
    uptime: Duration,
    now_epoch: Duration,
    time_zone: &str,
    origin: &str,
) -> BTreeMap<String, String> {
    let uptime_sec = uptime.as_secs();
    let uptime_nanos = uptime.subsec_nanos();
    let epoch_sec = now_epoch.as_secs();
    let epoch_nanos = now_epoch.subsec_nanos();

    let mut ext_525001261: Vec<Value> = vec![Value::Null; 29];
    ext_525001261[0] = json!(1);
    ext_525001261[4] = match model_id {
        Some(id) if !id.is_empty() => Value::String(id.to_string()),
        _ => Value::Null,
    };
    ext_525001261[6] = Value::String(locale.to_string());
    ext_525001261[7] = json!(0);
    ext_525001261[8] = json!(DEFAULT_FEATURE_IDS);
    ext_525001261[11] = json!(2);
    ext_525001261[14] = json!(1);
    ext_525001261[15] = json!(1);
    ext_525001261[16] = Value::String(client_session_uuid.to_string());
    ext_525001261[17] = json!([bl, null, null, null, [1]]);
    ext_525001261[19] = json!([[uptime_sec, uptime_nanos], [epoch_sec, epoch_nanos], time_zone]);
    ext_525001261[27] = Value::String(time_zone.to_string());
    ext_525001261[28] = json!([1, null, null, null, 1]);

    let origin_clean = origin.trim_end_matches('/');

    let mut headers = BTreeMap::new();
    headers.insert("accept".to_string(), "*/*".to_string());
    headers.insert(
        "accept-encoding".to_string(),
        "br, gzip, deflate".to_string(),
    );
    headers.insert(
        "accept-language".to_string(),
        format!("{locale}-US,{locale};q=0.9"),
    );
    headers.insert(
        "content-type".to_string(),
        "application/x-www-form-urlencoded;charset=utf-8".to_string(),
    );
    headers.insert("origin".to_string(), origin_clean.to_string());
    headers.insert("referer".to_string(), format!("{origin_clean}/"));
    headers.insert("user-agent".to_string(), DEFAULT_USER_AGENT.to_string());
    headers.insert(
        "x-goog-ext-525001261-jspb".to_string(),
        serde_json::to_string(&ext_525001261).expect("serializing x-goog-ext-525001261-jspb"),
    );
    headers.insert(
        "x-goog-ext-525005358-jspb".to_string(),
        serde_json::to_string(&json!([request_uuid, 1]))
            .expect("serializing x-goog-ext-525005358-jspb"),
    );
    headers.insert("x-goog-ext-73010989-jspb".to_string(), "[0]".to_string());
    headers.insert(
        "x-goog-ext-73010990-jspb".to_string(),
        "[0,0,0]".to_string(),
    );
    headers.insert("x-same-domain".to_string(), "1".to_string());
    headers
}

struct CachedConversation {
    ids: ConversationIds,
    updated_at: Instant,
}

struct ConversationLruCache {
    entries: VecDeque<(String, CachedConversation)>,
    max_size: usize,
    ttl: Duration,
}

impl ConversationLruCache {
    fn new(max_size: usize, ttl: Duration) -> Self {
        Self {
            entries: VecDeque::with_capacity(max_size.min(256)),
            max_size,
            ttl,
        }
    }

    fn get(&mut self, key: &str) -> Option<ConversationIds> {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        let (k, entry) = self.entries.remove(pos)?;
        if !self.ttl.is_zero() && entry.updated_at.elapsed() > self.ttl {
            return None;
        }
        let ids = entry.ids.clone();
        self.entries.push_back((k, entry));
        Some(ids)
    }

    fn set(&mut self, key: String, ids: ConversationIds) {
        if key.is_empty() || !ids.is_valid() {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == &key) {
            self.entries.remove(pos);
        }
        self.entries.push_back((
            key,
            CachedConversation {
                ids,
                updated_at: Instant::now(),
            },
        ));
        while self.entries.len() > self.max_size {
            self.entries.pop_front();
        }
    }

    fn delete(&mut self, key: &str) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == key) {
            self.entries.remove(pos);
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

fn initial_random_req_id() -> i64 {
    let bytes = *Uuid::new_v4().as_bytes();
    let seed = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    100_000 + i64::from(seed % 900_000)
}

fn default_timezone() -> String {
    std::env::var("TZ")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "UTC".to_string())
}

fn apply_event_defaults(event: GeminiEvent, effective_model_id: &Option<String>) -> GeminiEvent {
    match event {
        GeminiEvent::Delta {
            content,
            reasoning,
            conversation_id,
            response_id,
            candidate_id,
            model_id,
            model_codename,
        } => GeminiEvent::Delta {
            content,
            reasoning,
            conversation_id,
            response_id,
            candidate_id,
            model_id: model_id.or_else(|| effective_model_id.clone()),
            model_codename,
        },
        GeminiEvent::Done {
            content,
            reasoning,
            finish_reason,
            conversation_id,
            response_id,
            candidate_id,
            title,
            model_id,
            model_codename,
        } => GeminiEvent::Done {
            content,
            reasoning,
            finish_reason,
            conversation_id,
            response_id,
            candidate_id,
            title,
            model_id: model_id.or_else(|| effective_model_id.clone()),
            model_codename,
        },
    }
}

fn cache_done_event(
    cache: &Mutex<ConversationLruCache>,
    next_key: Option<&str>,
    event: &GeminiEvent,
) {
    let Some(key) = next_key else {
        return;
    };
    if let GeminiEvent::Done {
        conversation_id: Some(c_id),
        response_id: Some(r_id),
        candidate_id: Some(rc_id),
        ..
    } = event
    {
        if let Ok(mut guard) = cache.lock() {
            guard.set(
                key.to_string(),
                ConversationIds {
                    c_id: c_id.clone(),
                    r_id: r_id.clone(),
                    rc_id: rc_id.clone(),
                },
            );
        }
    }
}

pub struct GeminiWebClient {
    gemini_base_url: String,
    authuser: u32,
    locale: String,
    default_model: String,
    request_timeout_ms: u64,
    http_client: GeminiHttpClient,
    session_manager: GeminiSessionManager,
    client_session_uuid: String,
    started_at: Instant,
    req_id: AtomicI64,
    conversation_cache: Arc<Mutex<ConversationLruCache>>,
}

impl GeminiWebClient {
    pub fn new(config: &Config) -> Result<Self, GeminiError> {
        let http_client = GeminiHttpClient::new(
            config.cookie_header.as_deref(),
            config.max_header_size,
            config.request_timeout_ms,
        )?;
        let gemini_base_url = config.gemini_base_url.trim_end_matches('/').to_string();
        let locale = if config.locale.trim().is_empty() {
            "en".to_string()
        } else {
            config.locale.clone()
        };
        let default_model = if config.default_model.trim().is_empty() {
            DEFAULT_MODEL_ID.to_string()
        } else {
            config.default_model.clone()
        };

        let session_manager = GeminiSessionManager::new(
            http_client.clone(),
            gemini_base_url.clone(),
            config.authuser,
            locale.clone(),
            config.request_timeout_ms,
        );

        Ok(Self {
            gemini_base_url,
            authuser: config.authuser,
            locale,
            default_model,
            request_timeout_ms: config.request_timeout_ms,
            http_client,
            session_manager,
            client_session_uuid: Uuid::new_v4().to_string().to_uppercase(),
            started_at: Instant::now(),
            req_id: AtomicI64::new(initial_random_req_id()),
            conversation_cache: Arc::new(Mutex::new(ConversationLruCache::new(
                DEFAULT_CACHE_SIZE,
                Duration::from_millis(DEFAULT_CACHE_TTL_MS),
            ))),
        })
    }

    pub fn has_credentials(&self) -> bool {
        self.session_manager.has_credentials()
    }

    pub async fn bootstrap(&self, force: bool) -> Result<SessionTokens, GeminiError> {
        self.session_manager.bootstrap(force, None).await
    }

    pub fn get_cached_conversation(&self, key: &str) -> Option<ConversationIds> {
        self.conversation_cache.lock().ok()?.get(key)
    }

    pub fn set_cached_conversation(&self, key: &str, conv: ConversationIds) {
        if let Ok(mut guard) = self.conversation_cache.lock() {
            guard.set(key.to_string(), conv);
        }
    }

    pub fn clear_conversation_cache(&self) {
        if let Ok(mut guard) = self.conversation_cache.lock() {
            guard.clear();
        }
    }

    pub fn default_model(&self) -> &str {
        &self.default_model
    }

    fn next_req_id(&self) -> i64 {
        self.req_id.fetch_add(100_000, Ordering::Relaxed)
    }

    fn build_stream_generate_url(
        &self,
        session: &SessionTokens,
        req_id: i64,
    ) -> Result<String, GeminiError> {
        let default_prefix = if self.authuser > 0 {
            format!("/u/{}/_/BardChatUi", self.authuser)
        } else {
            "/_/BardChatUi".to_string()
        };
        let base_path = if session.base_path.is_empty() {
            default_prefix.as_str()
        } else {
            session.base_path.trim_end_matches('/')
        };

        let raw = format!(
            "{}{}/data/assistant.lamda.BardFrontendService/StreamGenerate",
            self.gemini_base_url, base_path
        );
        let mut url = Url::parse(&raw).map_err(|err| {
            GeminiError::new(
                GeminiErrorCode::ProtocolError,
                format!("Failed to build StreamGenerate URL: {err}"),
            )
        })?;

        {
            let mut pairs = url.query_pairs_mut();
            pairs.append_pair("bl", &session.bl);
            if !session.f_sid.is_empty() {
                pairs.append_pair("f.sid", &session.f_sid);
            }
            pairs.append_pair("hl", &self.locale);
            pairs.append_pair("pageId", "none");
            pairs.append_pair("_reqid", &req_id.to_string());
            pairs.append_pair("rt", "c");
        }

        Ok(url.to_string())
    }

    async fn open_stream_attempt(
        &self,
        prompt_text: &str,
        conversation: Option<&ConversationIds>,
        effective_model_id: Option<&str>,
        session: &SessionTokens,
        cancel: Option<&CancellationToken>,
    ) -> Result<GeminiEventStream, GeminiError> {
        let req_id = self.next_req_id();
        let url = self.build_stream_generate_url(session, req_id)?;
        let request_uuid = Uuid::new_v4().to_string().to_uppercase();

        let payload = build_stream_generate_payload(
            prompt_text,
            &self.locale,
            conversation,
            &session.snlm0e,
            Some(&request_uuid),
            None,
        );

        let now_epoch = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let headers = build_stream_generate_headers(
            effective_model_id,
            &self.locale,
            &session.bl,
            &self.client_session_uuid,
            &request_uuid,
            self.started_at.elapsed(),
            now_epoch,
            &default_timezone(),
            "https://gemini.google.com",
        );

        let res = self
            .http_client
            .request_stream(
                &url,
                HttpRequestOptions {
                    method: Method::POST,
                    headers,
                    body: Some(Bytes::from(payload.body)),
                    timeout_ms: Some(self.request_timeout_ms),
                    cancel: cancel.cloned(),
                    follow_redirects: false,
                    max_redirects: 0,
                },
            )
            .await?;

        if res.status == 401 || res.status == 403 {
            return Err(GeminiError::new(
                GeminiErrorCode::AuthExpired,
                format!(
                    "Gemini StreamGenerate rejected with HTTP {}; session may be expired.",
                    res.status
                ),
            )
            .with_upstream_status(res.status));
        }

        if res.status == 429 {
            return Err(GeminiError::new(
                GeminiErrorCode::RateLimit,
                "Gemini rate limit exceeded.",
            )
            .with_upstream_status(res.status));
        }

        if !(200..300).contains(&res.status) {
            return Err(GeminiError::new(
                GeminiErrorCode::UpstreamError,
                format!("Gemini StreamGenerate failed with HTTP {}.", res.status),
            )
            .with_upstream_status(res.status));
        }

        let content_type = res
            .headers
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        if content_type.contains("text/html") {
            return Err(GeminiError::new(
                GeminiErrorCode::AuthExpired,
                "Gemini StreamGenerate returned HTML instead of JSON stream; session may be expired.",
            )
            .with_upstream_status(res.status));
        }

        Ok(parse_gemini_stream(res.stream))
    }

    pub async fn stream_generate_impl(
        &self,
        params: StreamGenerateParams,
    ) -> Result<GeminiEventStream, GeminiError> {
        if params.prompt.is_empty() {
            return Err(GeminiError::new(
                GeminiErrorCode::ProtocolError,
                "Prompt must be a non-empty string.",
            )
            .with_status(400));
        }

        // Preserve explicit `None` so `gemini-default` sends `null` at x-goog-ext-525001261-jspb[4].
        // Treat `Some("")` as fallback to default_model.
        let effective_model_id: Option<String> = match params.model_id {
            Some(ref id) if id.is_empty() => Some(self.default_model.clone()),
            other => other,
        };

        let mut conversation = params.conversation.filter(ConversationIds::is_valid);
        let mut used_cached_continuation = false;
        if conversation.is_none() {
            if let Some(ref pkey) = params.prefix_key {
                if let Some(cached) = self.get_cached_conversation(pkey) {
                    conversation = Some(cached);
                    used_cached_continuation = true;
                }
            }
        }

        // If starting fresh (no conversation tuple) and a full-history fallback_prompt exists,
        // send fallback_prompt so system/history turns are preserved. For single-turn no-system
        // prompts, fallback_prompt == prompt (exact verbatim text).
        let mut prompt_text = if conversation.is_some() {
            params.prompt.clone()
        } else {
            params
                .fallback_prompt
                .clone()
                .unwrap_or_else(|| params.prompt.clone())
        };

        let cancel = params.cancel.clone();
        let mut session = self
            .session_manager
            .bootstrap(false, cancel.as_ref())
            .await?;

        let mut did_auth_refresh = false;
        let mut did_continuation_fallback = false;

        loop {
            let attempt = self
                .open_stream_attempt(
                    &prompt_text,
                    conversation.as_ref(),
                    effective_model_id.as_deref(),
                    &session,
                    cancel.as_ref(),
                )
                .await;

            // Pull the first event BEFORE returning Ok(stream) so pre-stream errors (HTTP 401/400/500,
            // HTML login pages, or Frame 0 RPC errors) can be retried once transparently or surfaced
            // as proper pre-stream HTTP errors by the OpenAI server.
            let first_result: Result<(GeminiEvent, GeminiEventStream), GeminiError> = match attempt
            {
                Ok(mut parsed_stream) => match parsed_stream.next().await {
                    Some(Ok(ev)) => Ok((ev, parsed_stream)),
                    Some(Err(err)) => Err(err),
                    None => Err(GeminiError::new(
                        GeminiErrorCode::ProtocolError,
                        "Gemini stream completed without returning any events.",
                    )),
                },
                Err(err) => Err(err),
            };

            match first_result {
                Ok((first_raw, rest_stream)) => {
                    let first_event = apply_event_defaults(first_raw, &effective_model_id);
                    let cache_arc = Arc::clone(&self.conversation_cache);
                    let next_key = params.next_key.clone();

                    if matches!(first_event, GeminiEvent::Done { .. }) {
                        cache_done_event(&cache_arc, next_key.as_deref(), &first_event);
                        let single = futures_util::stream::once(async move { Ok(first_event) });
                        return Ok(Box::pin(single));
                    }

                    let eff_model = effective_model_id.clone();
                    let tail = rest_stream.map(move |item| {
                        item.map(|ev| {
                            let ev = apply_event_defaults(ev, &eff_model);
                            if matches!(ev, GeminiEvent::Done { .. }) {
                                cache_done_event(&cache_arc, next_key.as_deref(), &ev);
                            }
                            ev
                        })
                    });

                    let combined =
                        futures_util::stream::once(async move { Ok(first_event) }).chain(tail);
                    return Ok(Box::pin(combined));
                }
                Err(err) => {
                    if matches!(
                        err.code,
                        GeminiErrorCode::Aborted | GeminiErrorCode::AuthMissing
                    ) {
                        return Err(err);
                    }

                    // 1) Retry once with a force-refreshed SNlM0e session on auth expiry / HTTP 400
                    let looks_like_expired_token = err.code == GeminiErrorCode::AuthExpired
                        || (err.code == GeminiErrorCode::UpstreamError
                            && err.upstream_status == Some(400));

                    if looks_like_expired_token && !did_auth_refresh {
                        did_auth_refresh = true;
                        session = self
                            .session_manager
                            .bootstrap(true, cancel.as_ref())
                            .await?;
                        continue;
                    }

                    // 2) Retry once as a fresh turn with fallback_prompt if continuation failed
                    if conversation.is_some()
                        && params.fallback_prompt.is_some()
                        && !did_continuation_fallback
                        && err.code != GeminiErrorCode::RateLimit
                    {
                        did_continuation_fallback = true;
                        if used_cached_continuation {
                            if let Some(ref pkey) = params.prefix_key {
                                if let Ok(mut guard) = self.conversation_cache.lock() {
                                    guard.delete(pkey);
                                }
                            }
                        }
                        conversation = None;
                        used_cached_continuation = false;
                        prompt_text = params.fallback_prompt.clone().unwrap();
                        continue;
                    }

                    return Err(err);
                }
            }
        }
    }

    pub async fn generate(&self, params: StreamGenerateParams) -> Result<GeminiEvent, GeminiError> {
        let mut stream = self.stream_generate_impl(params).await?;
        let mut done_event: Option<GeminiEvent> = None;

        while let Some(item) = stream.next().await {
            let ev = item?;
            if matches!(ev, GeminiEvent::Done { .. }) {
                done_event = Some(ev);
            }
        }

        done_event.ok_or_else(|| {
            GeminiError::new(
                GeminiErrorCode::ProtocolError,
                "Gemini stream ended without a completion event.",
            )
        })
    }
}

impl GeminiBackend for GeminiWebClient {
    fn has_credentials(&self) -> bool {
        GeminiWebClient::has_credentials(self)
    }

    fn stream_generate(
        &self,
        params: StreamGenerateParams,
    ) -> BoxFuture<'_, Result<GeminiEventStream, GeminiError>> {
        Box::pin(self.stream_generate_impl(params))
    }
}
