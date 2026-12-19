use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use futures_util::StreamExt;
use serde_json::{json, Value};

use gemini_openai_compatible_server::config::{load_config_from, Config, LoadConfigOverrides};
use gemini_openai_compatible_server::gemini::{ConversationIds, GeminiBackend, GeminiWebClient};
use gemini_openai_compatible_server::replay::{
    build_turn_frames, encode_rtc_frames, load_sanitized_har_turns, HarReplayServer, ReplayOptions,
    DEFAULT_BUILD_LABEL, DEFAULT_CANDIDATE_ID, DEFAULT_CONVERSATION_ID, DEFAULT_MODEL_CODENAME,
    DEFAULT_MODEL_ID, DEFAULT_REPLY, DEFAULT_RESPONSE_ID, DEFAULT_SNLM0E, DEFAULT_TITLE,
    SANITIZED_TRACE_ID,
};
use gemini_openai_compatible_server::server::spawn_server;

fn make_base_config(replay_url: &str, authuser: u32, cookie_header: Option<&str>) -> Config {
    let empty_env = BTreeMap::new();
    let mut cfg = load_config_from(
        LoadConfigOverrides {
            host: Some("127.0.0.1".to_string()),
            port: Some(0),
            authuser: Some(authuser),
            gemini_base_url: Some(replay_url.to_string()),
            ..Default::default()
        },
        &empty_env,
        Path::new("."),
    )
    .expect("load_config_from should succeed with empty env");
    cfg.cookie_header = cookie_header.map(String::from);
    cfg.cookie_source = cookie_header.map(|_| "e2e-test".to_string());
    cfg.default_model = DEFAULT_MODEL_ID.to_string();
    cfg
}

async fn post_json(http: &reqwest::Client, url: &str, payload: &Value) -> reqwest::Response {
    http.post(url)
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(payload.to_string())
        .send()
        .await
        .expect("POST JSON request should succeed")
}

async fn read_json(resp: reqwest::Response) -> Value {
    let text = resp.text().await.expect("response body should read");
    serde_json::from_str(&text).expect("response body should be valid JSON")
}

async fn parse_sse_response(resp: reqwest::Response) -> (Vec<Value>, bool) {
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    assert!(
        content_type.contains("text/event-stream"),
        "expected text/event-stream, got {content_type}"
    );

    let mut raw = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        raw.extend_from_slice(&chunk.expect("SSE chunk read should succeed"));
    }
    let text = String::from_utf8(raw)
        .expect("SSE body should be UTF-8")
        .replace("\r\n", "\n");

    let mut chunks = Vec::new();
    let mut saw_done = false;
    for block in text.split("\n\n") {
        let data_lines: Vec<&str> = block
            .lines()
            .filter_map(|l| l.strip_prefix("data:").map(str::trim_start))
            .collect();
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
        chunks.push(serde_json::from_str::<Value>(payload).expect("SSE JSON chunk should parse"));
    }

    (chunks, saw_done)
}

#[tokio::test]
async fn health_and_models_endpoints() {
    let replay = HarReplayServer::start(ReplayOptions::default())
        .await
        .expect("replay start");
    let cfg = make_base_config(
        &replay.url,
        1,
        Some("__Secure-1PSID=e2e-sid; __Secure-1PSIDTS=e2e-ts"),
    );
    let client: Arc<dyn GeminiBackend> = Arc::new(GeminiWebClient::new(&cfg).expect("client init"));
    let server = spawn_server(client, cfg).await.expect("server start");
    let http = reqwest::Client::new();

    let health_res = http
        .get(format!("{}/health", server.url))
        .send()
        .await
        .expect("GET /health");
    assert_eq!(health_res.status().as_u16(), 200);
    let health = read_json(health_res).await;
    assert_eq!(health["status"], "ok");
    assert_eq!(health["authenticated"], true);
    assert_eq!(health["authuser"], 1);

    let models_res = http
        .get(format!("{}/v1/models", server.url))
        .send()
        .await
        .expect("GET /v1/models");
    assert_eq!(models_res.status().as_u16(), 200);
    let models = read_json(models_res).await;
    assert_eq!(models["object"], "list");
    let ids: Vec<&str> = models["data"]
        .as_array()
        .expect("models data array")
        .iter()
        .filter_map(|m| m["id"].as_str())
        .collect();
    assert!(ids.contains(&"gemini-web"), "expected gemini-web in {ids:?}");
    assert!(
        ids.contains(&DEFAULT_MODEL_ID),
        "expected {DEFAULT_MODEL_ID} in {ids:?}"
    );
    assert!(
        ids.contains(&"gemini-default"),
        "expected gemini-default in {ids:?}"
    );

    let single_res = http
        .get(format!("{}/v1/models/{DEFAULT_MODEL_ID}", server.url))
        .send()
        .await
        .expect("GET /v1/models/:id");
    assert_eq!(single_res.status().as_u16(), 200);
    let single = read_json(single_res).await;
    assert_eq!(single["id"], DEFAULT_MODEL_ID);
    assert_eq!(single["object"], "model");

    server.shutdown().await;
    replay.shutdown().await;
}

#[tokio::test]
async fn bootstrap_handles_large_21kib_headers() {
    let replay = HarReplayServer::start(ReplayOptions::default())
        .await
        .expect("replay start");
    assert!(
        replay.bootstrap_header_bytes() > 21 * 1024,
        "expected >21 KiB bootstrap headers, got {}",
        replay.bootstrap_header_bytes()
    );

    let cfg = make_base_config(
        &replay.url,
        1,
        Some("__Secure-1PSID=e2e-sid; __Secure-1PSIDTS=e2e-ts"),
    );
    let client = GeminiWebClient::new(&cfg).expect("client init");
    let tokens = client
        .bootstrap(true)
        .await
        .expect("bootstrap should handle >21 KiB headers cleanly");

    assert_eq!(tokens.snlm0e, DEFAULT_SNLM0E);
    assert_eq!(tokens.bl, DEFAULT_BUILD_LABEL);
    assert!(!tokens.f_sid.is_empty());
    assert!(tokens.base_path.starts_with("/u/1/"));
    assert_eq!(replay.bootstrap_count(), 1);

    replay.shutdown().await;
}

#[tokio::test]
async fn non_streaming_hello_matches_har_wire_protocol() {
    let replay = HarReplayServer::start(ReplayOptions::default())
        .await
        .expect("replay start");
    let cfg = make_base_config(
        &replay.url,
        1,
        Some("__Secure-1PSID=e2e-sid; __Secure-1PSIDTS=e2e-ts"),
    );
    let client: Arc<dyn GeminiBackend> = Arc::new(GeminiWebClient::new(&cfg).expect("client init"));
    let server = spawn_server(client, cfg).await.expect("server start");
    let http = reqwest::Client::new();

    let res = post_json(
        &http,
        &format!("{}/v1/chat/completions", server.url),
        &json!({
            "model": DEFAULT_MODEL_ID,
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": false
        }),
    )
    .await;

    assert_eq!(res.status().as_u16(), 200);
    let body = read_json(res).await;
    assert_eq!(body["object"], "chat.completion");
    assert!(body["id"].as_str().unwrap_or("").starts_with("chatcmpl-"));
    assert_eq!(body["model"], DEFAULT_MODEL_ID);
    assert_eq!(body["choices"][0]["message"]["role"], "assistant");
    assert_eq!(body["choices"][0]["message"]["content"], DEFAULT_REPLY);
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    let prompt_tokens = body["usage"]["prompt_tokens"].as_u64().unwrap();
    let completion_tokens = body["usage"]["completion_tokens"].as_u64().unwrap();
    assert_eq!(
        body["usage"]["total_tokens"].as_u64().unwrap(),
        prompt_tokens + completion_tokens
    );

    let recorded = replay.recorded_requests().await;
    assert_eq!(recorded.len(), 1);
    let rec = &recorded[0];
    assert_eq!(
        rec.path,
        "/u/1/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate"
    );
    assert_eq!(rec.prompt.as_deref(), Some("hello"));
    assert_eq!(rec.model_id.as_deref(), Some(DEFAULT_MODEL_ID));
    assert_eq!(rec.conversation, None);
    assert_eq!(rec.x_same_domain.as_deref(), Some("1"));
    assert_eq!(rec.at_token.as_deref(), Some(DEFAULT_SNLM0E));
    assert!(rec.has_cookie);
    assert!(rec.request_uuid_header.is_some());
    assert_eq!(rec.request_uuid_header, rec.request_uuid_body);
    assert_eq!(rec.query.get("rt").map(String::as_str), Some("c"));
    assert_eq!(rec.query.get("pageId").map(String::as_str), Some("none"));
    assert!(rec.query.contains_key("bl"));
    assert!(rec.query.contains_key("f.sid"));
    assert!(rec.reqid.is_some());

    server.shutdown().await;
    replay.shutdown().await;
}

#[tokio::test]
async fn streaming_sse_hello_cumulative_to_delta_and_done() {
    let replay = HarReplayServer::start(ReplayOptions::default())
        .await
        .expect("replay start");
    let cfg = make_base_config(
        &replay.url,
        1,
        Some("__Secure-1PSID=e2e-sid; __Secure-1PSIDTS=e2e-ts"),
    );
    let client: Arc<dyn GeminiBackend> = Arc::new(GeminiWebClient::new(&cfg).expect("client init"));
    let server = spawn_server(client, cfg).await.expect("server start");
    let http = reqwest::Client::new();

    let res = post_json(
        &http,
        &format!("{}/v1/chat/completions", server.url),
        &json!({
            "model": "gemini-web",
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": true
        }),
    )
    .await;

    assert_eq!(res.status().as_u16(), 200);
    let (chunks, saw_done) = parse_sse_response(res).await;
    assert!(saw_done, "SSE stream must terminate with data: [DONE]");
    assert!(chunks.len() >= 3, "expected >=3 SSE chunks, got {}", chunks.len());
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");

    let mut assembled = String::new();
    let mut content_deltas = Vec::new();
    let mut finish_reason: Option<String> = None;

    for chunk in &chunks {
        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert_eq!(chunk["model"], "gemini-web");
        if let Some(delta_text) = chunk["choices"][0]["delta"]["content"].as_str() {
            if !delta_text.is_empty() {
                assembled.push_str(delta_text);
                content_deltas.push(delta_text.to_string());
            }
        }
        if let Some(fr) = chunk["choices"][0]["finish_reason"].as_str() {
            finish_reason = Some(fr.to_string());
        }
    }

    assert_eq!(assembled, DEFAULT_REPLY);
    assert!(
        content_deltas.len() >= 2,
        "expected multiple incremental deltas from cumulative snapshots, got {content_deltas:?}"
    );
    assert_eq!(finish_reason.as_deref(), Some("stop"));

    server.shutdown().await;
    replay.shutdown().await;
}

#[tokio::test]
async fn multi_turn_continuation_sends_conversation_ids_and_increments_reqid() {
    let replay = HarReplayServer::start(ReplayOptions::default())
        .await
        .expect("replay start");
    let cfg = make_base_config(
        &replay.url,
        1,
        Some("__Secure-1PSID=e2e-sid; __Secure-1PSIDTS=e2e-ts"),
    );
    let concrete_client = Arc::new(GeminiWebClient::new(&cfg).expect("client init"));
    let client: Arc<dyn GeminiBackend> = concrete_client.clone();
    let server = spawn_server(client, cfg).await.expect("server start");
    let http = reqwest::Client::new();

    // Turn 1: fresh conversation
    let turn1_res = post_json(
        &http,
        &format!("{}/v1/chat/completions", server.url),
        &json!({
            "model": DEFAULT_MODEL_ID,
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": false
        }),
    )
    .await;
    assert_eq!(turn1_res.status().as_u16(), 200);
    let turn1 = read_json(turn1_res).await;
    let turn1_reply = turn1["choices"][0]["message"]["content"]
        .as_str()
        .expect("turn 1 content");
    assert_eq!(turn1_reply, DEFAULT_REPLY);

    // Turn 2: continuation using Turn 1 history
    let turn2_res = post_json(
        &http,
        &format!("{}/v1/chat/completions", server.url),
        &json!({
            "model": DEFAULT_MODEL_ID,
            "messages": [
                { "role": "user", "content": "hello" },
                { "role": "assistant", "content": turn1_reply },
                { "role": "user", "content": "Can you give a short follow-up?" }
            ],
            "stream": false
        }),
    )
    .await;
    assert_eq!(turn2_res.status().as_u16(), 200);
    let turn2 = read_json(turn2_res).await;
    assert_eq!(
        turn2["choices"][0]["message"]["content"],
        format!("Continued [{DEFAULT_CONVERSATION_ID}]: Can you give a short follow-up?")
    );

    let recorded = replay.recorded_requests().await;
    assert_eq!(recorded.len(), 2);
    assert_eq!(recorded[0].conversation, None);
    assert_eq!(
        recorded[1].conversation,
        Some(ConversationIds {
            c_id: DEFAULT_CONVERSATION_ID.to_string(),
            r_id: DEFAULT_RESPONSE_ID.to_string(),
            rc_id: DEFAULT_CANDIDATE_ID.to_string(),
        })
    );
    assert_eq!(
        recorded[1].prompt.as_deref(),
        Some("Can you give a short follow-up?")
    );

    let reqid1 = recorded[0].reqid.expect("turn 1 _reqid");
    let reqid2 = recorded[1].reqid.expect("turn 2 _reqid");
    assert_eq!(
        reqid2 - reqid1,
        100_000,
        "expected _reqid increment +100000 ({reqid1} -> {reqid2})"
    );

    concrete_client.clear_conversation_cache();
    server.shutdown().await;
    replay.shutdown().await;
}

#[tokio::test]
async fn missing_cookies_returns_401_openai_error() {
    let replay = HarReplayServer::start(ReplayOptions::default())
        .await
        .expect("replay start");
    let cfg = make_base_config(&replay.url, 1, None);
    let client: Arc<dyn GeminiBackend> = Arc::new(GeminiWebClient::new(&cfg).expect("client init"));
    let server = spawn_server(client, cfg).await.expect("server start");
    let http = reqwest::Client::new();

    let health_res = http
        .get(format!("{}/health", server.url))
        .send()
        .await
        .expect("GET /health");
    let health = read_json(health_res).await;
    assert_eq!(health["authenticated"], false);

    let res = post_json(
        &http,
        &format!("{}/v1/chat/completions", server.url),
        &json!({
            "model": DEFAULT_MODEL_ID,
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": false
        }),
    )
    .await;
    assert_eq!(res.status().as_u16(), 401);
    let err = read_json(res).await;
    assert!(err["error"]["message"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(err["error"]["type"].as_str().is_some());

    server.shutdown().await;
    replay.shutdown().await;
}

#[tokio::test]
async fn rejected_cookies_returns_401_openai_error_without_leaking_secrets() {
    let replay = HarReplayServer::start(ReplayOptions::default())
        .await
        .expect("replay start");
    let rejected_cookie = "__Secure-1PSID=expired; __Secure-1PSIDTS=expired";
    let cfg = make_base_config(&replay.url, 1, Some(rejected_cookie));
    let client: Arc<dyn GeminiBackend> = Arc::new(GeminiWebClient::new(&cfg).expect("client init"));
    let server = spawn_server(client, cfg).await.expect("server start");
    let http = reqwest::Client::new();

    let res = post_json(
        &http,
        &format!("{}/v1/chat/completions", server.url),
        &json!({
            "model": DEFAULT_MODEL_ID,
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": false
        }),
    )
    .await;
    assert_eq!(res.status().as_u16(), 401);
    let raw = res.text().await.expect("401 raw body");
    assert!(
        !raw.contains("__Secure-1PSID=expired"),
        "401 error must never leak raw cookie values"
    );
    let err: Value = serde_json::from_str(&raw).expect("401 JSON");
    assert!(err["error"]["message"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(err["error"]["type"].as_str().is_some());

    server.shutdown().await;
    replay.shutdown().await;
}

#[test]
fn har_sanitization_strips_inner5_tokens_and_af_httprm_trace_id() {
    let tmp_dir = std::env::temp_dir().join(format!(
        "gemini-rust-har-sanitize-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&tmp_dir).expect("mkdir tmp");
    let har_file = tmp_dir.join("synthetic.har");

    let mut frames = build_turn_frames(
        DEFAULT_REPLY,
        None,
        "c_1111222233334444",
        "r_5555666677778888",
        "rc_9999aaaabbbbcccc",
        DEFAULT_MODEL_ID,
        DEFAULT_MODEL_CODENAME,
        DEFAULT_TITLE,
        "",
    );

    // Inject synthetic PII, opaque tokens, and raw trace ID
    let mut ack_inner: Value =
        serde_json::from_str(frames[0][0][2].as_str().unwrap()).expect("ack inner");
    ack_inner[2]["21"] = json!(["secret-ack-token-value"]);
    frames[0][0][2] = json!(ack_inner.to_string());

    let mut cand_inner: Value =
        serde_json::from_str(frames[1][0][2].as_str().unwrap()).expect("cand inner");
    cand_inner[5] = json!([
        "Secret City, XX",
        "https://maps.example.invalid/staticmap?center=1,2"
    ]);
    frames[1][0][2] = json!(cand_inner.to_string());

    let last_idx = frames.len() - 1;
    frames[last_idx][1][2] = json!("original-har-rpc-trace-987654321");

    let encoded = encode_rtc_frames(&frames);
    let form_text: String = url::form_urlencoded::Serializer::new(String::new())
        .append_pair(
            "f.req",
            &json!([null, json!([["hello"], ["en"], null]).to_string()]).to_string(),
        )
        .append_pair("at", "synthetic-at:123")
        .finish();

    let synthetic_har = json!({
        "log": {
            "version": "1.2",
            "entries": [{
                "startedDateTime": "2026-12-19T04:21:59.926Z",
                "request": {
                    "method": "POST",
                    "url": "https://gemini.google.com/u/1/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate?rt=c",
                    "headers": [{
                        "name": "x-goog-ext-525001261-jspb",
                        "value": json!([1, null, null, null, DEFAULT_MODEL_ID]).to_string()
                    }],
                    "postData": { "text": form_text }
                },
                "response": {
                    "status": 200,
                    "content": { "text": encoded.body }
                }
            }]
        }
    });

    std::fs::write(&har_file, synthetic_har.to_string()).expect("write synthetic HAR");
    let turns = load_sanitized_har_turns(&har_file).expect("load_sanitized_har_turns");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert_eq!(turns.len(), 1);
    let serialized = serde_json::to_string(&turns[0].frames).unwrap();
    assert!(
        !serialized.contains("Secret City"),
        "inner[5] geolocation PII must be stripped"
    );
    assert!(
        !serialized.contains("secret-ack-token-value"),
        "ack token must be redacted"
    );
    assert!(
        !serialized.contains("original-har-rpc-trace-987654321"),
        "af.httprm trace ID must be replaced"
    );

    let httprm_trace = turns[0]
        .frames
        .iter()
        .flatten()
        .find(|env| env.get(0).and_then(Value::as_str) == Some("af.httprm"))
        .and_then(|env| env.get(2))
        .and_then(Value::as_str);
    assert_eq!(httprm_trace, Some(SANITIZED_TRACE_ID));
}

#[tokio::test]
async fn authuser_zero_and_gemini_default_model_replay_parity() {
    // Create a synthetic /u/1/ HAR and verify explicit GEMINI_AUTHUSER=0 overrides /u/1/
    // AND requesting "gemini-default" sends model_id=None while preserving exact reply parity.
    let tmp_dir = std::env::temp_dir().join(format!(
        "gemini-rust-authuser0-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&tmp_dir).expect("mkdir tmp");
    let har_file = tmp_dir.join("u1-capture.har");

    let encoded = encode_rtc_frames(&build_turn_frames(
        DEFAULT_REPLY,
        Some(&["Hello! ", DEFAULT_REPLY]),
        DEFAULT_CONVERSATION_ID,
        DEFAULT_RESPONSE_ID,
        DEFAULT_CANDIDATE_ID,
        DEFAULT_MODEL_ID,
        DEFAULT_MODEL_CODENAME,
        DEFAULT_TITLE,
        "",
    ));
    let form_text: String = url::form_urlencoded::Serializer::new(String::new())
        .append_pair(
            "f.req",
            &json!([null, json!([["hello"], ["en"], null]).to_string()]).to_string(),
        )
        .finish();
    let synthetic_har = json!({
        "log": {
            "version": "1.2",
            "entries": [{
                "startedDateTime": "2026-12-19T04:21:59.926Z",
                "request": {
                    "method": "POST",
                    "url": "https://gemini.google.com/u/1/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate?rt=c",
                    "headers": [{
                        "name": "x-goog-ext-525001261-jspb",
                        "value": json!([1, null, null, null, DEFAULT_MODEL_ID]).to_string()
                    }],
                    "postData": { "text": form_text }
                },
                "response": { "status": 200, "content": { "text": encoded.body } }
            }]
        }
    });
    std::fs::write(&har_file, synthetic_har.to_string()).expect("write synthetic HAR");

    let mut env_map = BTreeMap::new();
    env_map.insert("GEMINI_AUTHUSER".to_string(), "0".to_string());
    let mut cfg = load_config_from(
        LoadConfigOverrides {
            host: Some("127.0.0.1".to_string()),
            port: Some(0),
            har_path: Some(har_file.clone()),
            ..Default::default()
        },
        &env_map,
        Path::new("."),
    )
    .expect("load_config_from with GEMINI_AUTHUSER=0 and HAR");

    assert!(cfg.authuser_explicit, "GEMINI_AUTHUSER=0 must mark authuser_explicit=true");
    assert_eq!(cfg.authuser, 0, "GEMINI_AUTHUSER=0 must override HAR /u/1/");

    let replay = HarReplayServer::start(ReplayOptions {
        har_path: Some(har_file.clone()),
        authuser: cfg.authuser,
        require_cookie: true,
    })
    .await
    .expect("replay start");

    cfg.gemini_base_url = replay.url.clone();
    cfg.cookie_header = Some("__Secure-1PSID=e2e-sid; __Secure-1PSIDTS=e2e-ts".to_string());
    cfg.cookie_source = Some("e2e-test".to_string());

    let client: Arc<dyn GeminiBackend> = Arc::new(GeminiWebClient::new(&cfg).expect("client init"));
    let server = spawn_server(client, cfg).await.expect("server start");
    let http = reqwest::Client::new();

    // Non-streaming with gemini-default
    let non_stream_res = post_json(
        &http,
        &format!("{}/v1/chat/completions", server.url),
        &json!({
            "model": "gemini-default",
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": false
        }),
    )
    .await;
    assert_eq!(non_stream_res.status().as_u16(), 200);
    let non_stream = read_json(non_stream_res).await;
    assert_eq!(non_stream["choices"][0]["message"]["content"], DEFAULT_REPLY);

    // Streaming SSE with gemini-default
    let stream_res = post_json(
        &http,
        &format!("{}/v1/chat/completions", server.url),
        &json!({
            "model": "gemini-default",
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": true
        }),
    )
    .await;
    let (chunks, saw_done) = parse_sse_response(stream_res).await;
    assert!(saw_done);
    let assembled: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(assembled, DEFAULT_REPLY);

    // Verify both outgoing requests hit /_/BardChatUi/... (authuser=0) with model_id=None
    let recorded = replay.recorded_requests().await;
    assert_eq!(recorded.len(), 2);
    for rec in &recorded {
        assert_eq!(
            rec.path,
            "/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate"
        );
        assert_eq!(rec.model_id, None, "gemini-default must send model_id=None");
        assert_eq!(rec.prompt.as_deref(), Some("hello"));
    }

    server.shutdown().await;
    replay.shutdown().await;
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
