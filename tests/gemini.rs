use std::collections::BTreeMap;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::extract::Query;
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use bytes::Bytes;
use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

use gemini_openai_compatible_server::config::Config;
use gemini_openai_compatible_server::gemini::client::{
    build_stream_generate_headers, build_stream_generate_payload, ConversationIds, GeminiEvent,
    GeminiWebClient, StreamGenerateParams,
};
use gemini_openai_compatible_server::gemini::framing::{
    compute_cumulative_delta, parse_envelope_frame, parse_gemini_response_sync, parse_gemini_stream,
    EnvelopeEvent,
};
use gemini_openai_compatible_server::gemini::http::{
    redact_headers, redact_secrets, CookieJar, GeminiError, GeminiErrorCode, GeminiHttpClient,
    HttpRequestOptions,
};
use gemini_openai_compatible_server::gemini::session::{
    extract_session_from_har, parse_wiz_global_data, GeminiSessionManager,
};

fn encode_rt_c_frames(outer_frames: &[Value]) -> String {
    let mut out = String::from(")]}'\n\n");
    for frame in outer_frames {
        let line = serde_json::to_string(frame).unwrap();
        out.push_str(&format!("{}\n{}\n", line.len() + 2, line));
    }
    out
}

fn brotli_compress(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut writer = brotli::CompressorWriter::new(&mut out, 4096, 4, 22);
        writer.write_all(input).unwrap();
    }
    out
}

/// Builds a valid uncompressed (stored-block) RFC 1951 deflate stream with zlib header (RFC 1950).
fn zlib_stored_compress(data: &[u8]) -> Vec<u8> {
    assert!(data.len() <= u16::MAX as usize);
    let len = data.len() as u16;
    let nlen = !len;
    let mut out = Vec::with_capacity(data.len() + 11);
    // Zlib header: CMF=0x78 (deflate, 32K window), FLG=0x01 (check bits)
    out.push(0x78);
    out.push(0x01);
    // Single final stored block: BFINAL=1, BTYPE=00 -> 0x01
    out.push(0x01);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&nlen.to_le_bytes());
    out.extend_from_slice(data);
    // Adler-32 checksum (big-endian)
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for &b in data {
        s1 = (s1 + u32::from(b)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    let adler = (s2 << 16) | s1;
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

/// Builds a valid uncompressed (stored-block) RFC 1952 gzip stream.
fn gzip_stored_compress(data: &[u8]) -> Vec<u8> {
    assert!(data.len() <= u16::MAX as usize);
    let len = data.len() as u16;
    let nlen = !len;
    let mut out = Vec::with_capacity(data.len() + 23);
    // Gzip 10-byte header
    out.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff]);
    // Single final stored deflate block
    out.push(0x01);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&nlen.to_le_bytes());
    out.extend_from_slice(data);
    // CRC-32 (IEEE 802.3)
    let mut crc: u32 = 0xffff_ffff;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    crc = !crc;
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out
}

#[allow(clippy::too_many_arguments)]
fn make_candidate_inner(
    c_id: &str,
    r_id: &str,
    rc_id: &str,
    text: &str,
    reasoning: Option<&str>,
    status: i64,
    is_final: bool,
    model_id: &str,
    codename: &str,
    include_fake_geo_pii: bool,
) -> Value {
    let mut cand = vec![Value::Null; 38];
    cand[0] = json!(rc_id);
    cand[1] = json!([text]);
    cand[8] = json!([status]);
    cand[9] = json!("en");
    cand[12] = json!([null, null, null, null, null, null, null, []]);
    cand[28] = json!([]);
    cand[37] = match reasoning {
        Some(r) => json!([[r]]),
        None => json!([]),
    };

    let mut inner = vec![Value::Null; if is_final { 64 } else { 60 }];
    inner[1] = json!([c_id, r_id]);
    inner[4] = Value::Array(vec![Value::Array(cand)]);
    if include_fake_geo_pii {
        inner[5] = json!([
            "SyntheticCity, XX, USA",
            "SWML_DESCRIPTION_FROM_YOUR_INTERNET_ADDRESS",
            false,
            null,
            "//example.invalid/map"
        ]);
    }
    inner[14] = json!(is_final);
    inner[19] = json!("en");
    inner[26] = json!([[[[null, [null, 0, text]]]]]);
    inner[39] = json!(model_id);
    inner[42] = json!(codename);
    if is_final {
        inner[63] = json!(1);
    }
    Value::Array(inner)
}

fn make_har_style_hello_wire() -> String {
    let f0 = json!([[
        "wrb.fr",
        null,
        json!([null, ["c_92adcfe062512f57", "r_838625cd81dfccde"], { "18": "r_838625cd81dfccde", "21": ["fake-ack-token"], "44": true }]).to_string()
    ]]);
    let c1 = make_candidate_inner(
        "c_92adcfe062512f57",
        "r_838625cd81dfccde",
        "rc_5524e05b56ddeea7",
        "Hello! How can I help you today?",
        None,
        1,
        false,
        "56fdd199312815e2",
        "Helium",
        true,
    );
    let c3 = make_candidate_inner(
        "c_92adcfe062512f57",
        "r_838625cd81dfccde",
        "rc_5524e05b56ddeea7",
        "Hello! How can I help you today?",
        None,
        2,
        true,
        "56fdd199312815e2",
        "Helium",
        true,
    );
    let f1 = json!([["wrb.fr", null, c1.to_string()]]);
    let f2 = json!([["wrb.fr", null, c1.to_string()]]); // duplicate snapshot
    let f3 = json!([["wrb.fr", null, c3.to_string()]]);
    let f4 = json!([[
        "wrb.fr",
        null,
        json!([null, ["c_92adcfe062512f57", "r_838625cd81dfccde"], { "11": ["Friendly Greeting"], "44": true }]).to_string()
    ]]);
    let f5 = json!([[
        "wrb.fr",
        null,
        json!([null, ["c_92adcfe062512f57", "r_838625cd81dfccde"], { "26": "fake-checkpoint", "44": true }]).to_string()
    ]]);
    let f6 = json!([[
        "wrb.fr",
        null,
        json!([null, ["c_92adcfe062512f57", "r_838625cd81dfccde"], { "44": true, "46": ["c_92adcfe062512f57", ""], "52": [] }]).to_string()
    ]]);
    let f7 = json!([["di", 3344], ["af.httprm", 3343, "-1234567890123456789", 22]]);
    let f8 = json!([["e", 10, null, null, 9999]]);
    encode_rt_c_frames(&[f0, f1, f2, f3, f4, f5, f6, f7, f8])
}

fn make_wiz_html(snlm0e: Option<&str>, bl: &str, f_sid: &str, ept_ze: &str) -> String {
    let mut wiz = serde_json::Map::new();
    wiz.insert("cfb2h".to_string(), json!(bl));
    wiz.insert("FdrFJe".to_string(), json!(f_sid));
    wiz.insert("eptZe".to_string(), json!(ept_ze));
    wiz.insert(
        "Im6cmf".to_string(),
        json!(ept_ze.trim_end_matches('/')),
    );
    wiz.insert(
        "S06Grb".to_string(),
        json!(if snlm0e.is_some() { "12345" } else { "" }),
    );
    if let Some(tok) = snlm0e {
        wiz.insert("SNlM0e".to_string(), json!(tok));
    }
    format!(
        "<!DOCTYPE html><html><head><title>Google Gemini</title><script>window.WIZ_global_data = {};</script></head><body></body></html>",
        Value::Object(wiz)
    )
}

async fn spawn_axum(router: Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    (format!("http://{addr}"), handle)
}

// ============================================================================
// 1. src/gemini/http.rs tests
// ============================================================================

#[test]
fn redact_secrets_and_headers_mask_sensitive_values() {
    let raw = format!(
        "Cookie: __Secure-1PSID=abc123; __Secure-1PSIDTS=def456\n\
         https://gemini.google.com/x?f.sid=-1234567890&at=TOKEN_VALUE:1234567890123 \
         {{\"SNlM0e\":\"SECRET_AT:999\"}} user@example.com !{}",
        "A".repeat(60)
    );
    let redacted = redact_secrets(&raw);
    assert!(!redacted.contains("abc123"), "redacted: {redacted}");
    assert!(!redacted.contains("def456"), "redacted: {redacted}");
    assert!(!redacted.contains("1234567890"), "redacted: {redacted}");
    assert!(!redacted.contains("TOKEN_VALUE"), "redacted: {redacted}");
    assert!(!redacted.contains("SECRET_AT"), "redacted: {redacted}");
    assert!(!redacted.contains("user@example.com"), "redacted: {redacted}");
    assert!(!redacted.contains(&"A".repeat(40)), "redacted: {redacted}");

    let mut hdrs = BTreeMap::new();
    hdrs.insert("cookie".to_string(), "__Secure-1PSID=secret".to_string());
    hdrs.insert("Authorization".to_string(), "Bearer secret".to_string());
    hdrs.insert("x-same-domain".to_string(), "1".to_string());
    let safe = redact_headers(&hdrs);
    assert_eq!(safe.get("cookie").map(String::as_str), Some("<REDACTED>"));
    assert_eq!(
        safe.get("Authorization").map(String::as_str),
        Some("<REDACTED>")
    );
    assert_eq!(safe.get("x-same-domain").map(String::as_str), Some("1"));

    let err = GeminiError::new(
        GeminiErrorCode::AuthExpired,
        "Failed with __Secure-1PSID=supersecret and user@example.com",
    );
    assert_eq!(err.code, GeminiErrorCode::AuthExpired);
    assert_eq!(err.status, 401);
    assert!(!err.message.contains("supersecret"));
    assert!(!err.message.contains("user@example.com"));
}

#[test]
fn cookie_jar_parses_merges_expires_and_redacts_debug() {
    let jar = CookieJar::new(Some("__Secure-1PSID=val==1; NID=abc=def; OLD=keep"));
    assert_eq!(jar.len(), 3);
    assert_eq!(jar.get("__Secure-1PSID").as_deref(), Some("val==1"));
    assert_eq!(jar.get("NID").as_deref(), Some("abc=def"));

    jar.merge_set_cookie(&[
        "__Secure-1PSIDTS=rotated_val; Path=/; Secure; HttpOnly",
        "NID=deleted; Max-Age=0; Path=/",
        "OLD=gone; Expires=Thu, 01 Jan 1970 00:00:00 GMT; Path=/",
    ]);

    assert_eq!(jar.get("__Secure-1PSIDTS").as_deref(), Some("rotated_val"));
    assert!(!jar.has("NID"));
    assert!(!jar.has("OLD"));
    assert_eq!(
        jar.cookie_names(),
        vec!["__Secure-1PSID".to_string(), "__Secure-1PSIDTS".to_string()]
    );
    let hdr = jar.to_header().unwrap();
    assert!(hdr.contains("__Secure-1PSID=val==1"));
    assert!(hdr.contains("__Secure-1PSIDTS=rotated_val"));

    // Debug formatting must never print cookie values
    let dbg = format!("{jar:?}");
    assert!(dbg.contains("__Secure-1PSID"));
    assert!(!dbg.contains("val==1"));
    assert!(!dbg.contains("rotated_val"));
}

#[tokio::test]
async fn http_client_handles_large_headers_brotli_gzip_deflate_and_cookie_sync() {
    let second_cookie = Arc::new(Mutex::new(String::new()));
    let sc = Arc::clone(&second_cookie);

    let app = Router::new()
        .route(
            "/large-headers-br",
            get(|| async {
                let mut res = Response::new(Body::from(brotli_compress(b"hello brotli world")));
                let h = res.headers_mut();
                // >21 KiB response headers (exercises large-header handling)
                h.insert(
                    HeaderName::from_static("x-large-csp-1"),
                    HeaderValue::from_str(&"a".repeat(11_000)).unwrap(),
                );
                h.insert(
                    HeaderName::from_static("x-large-csp-2"),
                    HeaderValue::from_str(&"b".repeat(11_000)).unwrap(),
                );
                h.insert(header::CONTENT_ENCODING, HeaderValue::from_static("br"));
                h.append(
                    header::SET_COOKIE,
                    HeaderValue::from_static("NID=fresh_nid; Path=/"),
                );
                h.append(
                    header::SET_COOKIE,
                    HeaderValue::from_static("__Secure-1PSIDTS=ts2; Path=/"),
                );
                res
            }),
        )
        .route(
            "/gzip",
            get(move |headers: HeaderMap| {
                let sc = Arc::clone(&sc);
                async move {
                    if let Some(c) = headers.get(header::COOKIE).and_then(|v| v.to_str().ok()) {
                        *sc.lock().unwrap() = c.to_string();
                    }
                    let mut res = Response::new(Body::from(gzip_stored_compress(b"hello gzip")));
                    res.headers_mut()
                        .insert(header::CONTENT_ENCODING, HeaderValue::from_static("gzip"));
                    res
                }
            }),
        )
        .route(
            "/deflate",
            get(|| async {
                let mut res =
                    Response::new(Body::from(zlib_stored_compress(b"hello deflate")));
                res.headers_mut().insert(
                    header::CONTENT_ENCODING,
                    HeaderValue::from_static("deflate"),
                );
                res
            }),
        );

    let (base_url, handle) = spawn_axum(app).await;
    let client = GeminiHttpClient::new(Some("__Secure-1PSID=fake1"), 65_536, 30_000).unwrap();

    let r1 = client
        .request_text(
            &format!("{base_url}/large-headers-br"),
            HttpRequestOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(r1.status, 200);
    assert_eq!(r1.text, "hello brotli world");

    let r2 = client
        .request_text(&format!("{base_url}/gzip"), HttpRequestOptions::default())
        .await
        .unwrap();
    assert_eq!(r2.text, "hello gzip");
    let sent_cookie = second_cookie.lock().unwrap().clone();
    assert!(sent_cookie.contains("__Secure-1PSID=fake1"));
    assert!(sent_cookie.contains("NID=fresh_nid"));
    assert!(sent_cookie.contains("__Secure-1PSIDTS=ts2"));

    let r3 = client
        .request_text(&format!("{base_url}/deflate"), HttpRequestOptions::default())
        .await
        .unwrap();
    assert_eq!(r3.text, "hello deflate");

    handle.abort();
}

#[tokio::test]
async fn http_client_detects_login_redirect() {
    let app = Router::new().route(
        "/login-redir",
        get(|| async {
            let mut res = Response::new(Body::empty());
            *res.status_mut() = StatusCode::FOUND;
            res.headers_mut().insert(
                header::LOCATION,
                HeaderValue::from_static(
                    "https://accounts.google.com/ServiceLogin?continue=https://gemini.google.com/app",
                ),
            );
            res
        }),
    );

    let (base_url, handle) = spawn_axum(app).await;
    let client = GeminiHttpClient::new(Some("__Secure-1PSID=stale"), 65_536, 30_000).unwrap();

    // Login redirect -> AuthExpired (401)
    let err = client
        .request_text(
            &format!("{base_url}/login-redir"),
            HttpRequestOptions::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(err.code, GeminiErrorCode::AuthExpired);
    assert_eq!(err.status, 401);
    assert_eq!(err.upstream_status, Some(302));

    handle.abort();
}

#[tokio::test]
async fn http_client_honors_cancellation_and_timeout() {
    let app = Router::new().route(
        "/slow",
        get(|| async {
            let stream = futures_util::stream::unfold(0u8, |state| async move {
                if state == 0 {
                    Some((
                        Ok::<Bytes, std::io::Error>(Bytes::from_static(b"part1\n")),
                        1,
                    ))
                } else {
                    tokio::time::sleep(Duration::from_secs(5)).await;
                    None
                }
            });
            Response::new(Body::from_stream(stream))
        }),
    );

    let (base_url, handle) = spawn_axum(app).await;
    let client = GeminiHttpClient::new(Some("__Secure-1PSID=stale"), 65_536, 30_000).unwrap();

    // Pre-aborted token -> Aborted (499)
    let pre = CancellationToken::new();
    pre.cancel();
    let err = client
        .request_text(
            &format!("{base_url}/slow"),
            HttpRequestOptions {
                cancel: Some(pre),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(err.code, GeminiErrorCode::Aborted);
    assert_eq!(err.status, 499);

    // Mid-stream abort -> Aborted (499)
    let mid = CancellationToken::new();
    let mut res = client
        .request_stream(
            &format!("{base_url}/slow"),
            HttpRequestOptions {
                cancel: Some(mid.clone()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let first = res.stream.next().await.unwrap().unwrap();
    assert_eq!(&first[..], b"part1\n");
    mid.cancel();
    let second_err = res.stream.next().await.unwrap().unwrap_err();
    assert_eq!(second_err.code, GeminiErrorCode::Aborted);
    assert_eq!(second_err.status, 499);

    // Timeout -> NetworkError
    let err = client
        .request_text(
            &format!("{base_url}/slow"),
            HttpRequestOptions {
                timeout_ms: Some(80),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(err.code, GeminiErrorCode::NetworkError);

    handle.abort();
}

#[tokio::test]
#[ignore = "live read-only network check against https://gemini.google.com/app"]
async fn live_unauthenticated_get_gemini_app_parses_wiz_global_data() {
    let client = GeminiHttpClient::new(None, 65_536, 30_000).unwrap();
    let res = client
        .request_text("https://gemini.google.com/app", HttpRequestOptions::default())
        .await
        .expect("live GET https://gemini.google.com/app should succeed with large headers");
    assert_eq!(res.status, 200);
    let wiz = parse_wiz_global_data(&res.text);
    assert!(wiz.bl.is_some(), "expected cfb2h/bl in WIZ_global_data");
    assert!(wiz.f_sid.is_some(), "expected FdrFJe/f.sid in WIZ_global_data");
    assert!(!wiz.logged_in, "unauthenticated GET must not report logged_in");
    println!(
        "Live GET /app OK: status={}, html_len={}, bl={:?}, has_fsid={}, cookie_names={:?}",
        res.status,
        res.text.len(),
        wiz.bl,
        wiz.f_sid.is_some(),
        client.cookie_jar().cookie_names()
    );
}

// ============================================================================
// 2. src/gemini/framing.rs tests
// ============================================================================

#[test]
fn compute_cumulative_delta_handles_appends_duplicates_rewrites_and_utf8() {
    let d1 = compute_cumulative_delta("", Some("Hello"));
    assert_eq!(d1.delta, "Hello");
    assert_eq!(d1.next, "Hello");

    let d2 = compute_cumulative_delta("Hello", Some("Hello"));
    assert_eq!(d2.delta, "");
    assert_eq!(d2.next, "Hello");

    let d3 = compute_cumulative_delta("Hello", Some("Hello, world!"));
    assert_eq!(d3.delta, ", world!");
    assert_eq!(d3.next, "Hello, world!");

    // Mid-stream punctuation revision earlier in text
    let rev = compute_cumulative_delta("Hello world", Some("Hello, world! How are you?"));
    assert_eq!(rev.delta, "! How are you?");
    assert_eq!(rev.next, "Hello, world! How are you?");

    // Shorter revision does not panic or emit negative slice
    let shrink = compute_cumulative_delta("Hello world!", Some("Hello"));
    assert_eq!(shrink.delta, "");

    // Multi-byte UTF-8 rewrite safety
    let utf8_rev = compute_cumulative_delta("你好世界", Some("你好，世界！继续"));
    assert_eq!(utf8_rev.next, "你好，世界！继续");
    assert!(!utf8_rev.delta.is_empty());
}

#[tokio::test]
async fn parse_gemini_stream_parses_har_fixture_fragmented_without_leaking_inner5() {
    let wire = make_har_style_hello_wire();
    let bytes = wire.into_bytes();
    let chunks: Vec<Result<Bytes, GeminiError>> = bytes
        .chunks(7)
        .map(|c| Ok(Bytes::copy_from_slice(c)))
        .collect();

    let mut stream = parse_gemini_stream(futures_util::stream::iter(chunks));
    let mut events = Vec::new();
    while let Some(item) = stream.next().await {
        events.push(item.unwrap());
    }

    let deltas: Vec<_> = events
        .iter()
        .filter(|e| matches!(e, GeminiEvent::Delta { .. }))
        .collect();
    let dones: Vec<_> = events
        .iter()
        .filter(|e| matches!(e, GeminiEvent::Done { .. }))
        .collect();

    assert_eq!(deltas.len(), 1);
    assert_eq!(dones.len(), 1);

    match &deltas[0] {
        GeminiEvent::Delta { content, .. } => {
            assert_eq!(content.as_deref(), Some("Hello! How can I help you today?"));
        }
        _ => unreachable!(),
    }

    match &dones[0] {
        GeminiEvent::Done {
            content,
            conversation_id,
            response_id,
            candidate_id,
            title,
            model_id,
            model_codename,
            finish_reason,
            ..
        } => {
            assert_eq!(content, "Hello! How can I help you today?");
            assert_eq!(conversation_id.as_deref(), Some("c_92adcfe062512f57"));
            assert_eq!(response_id.as_deref(), Some("r_838625cd81dfccde"));
            assert_eq!(candidate_id.as_deref(), Some("rc_5524e05b56ddeea7"));
            assert_eq!(title.as_deref(), Some("Friendly Greeting"));
            assert_eq!(model_id.as_deref(), Some("56fdd199312815e2"));
            assert_eq!(model_codename.as_deref(), Some("Helium"));
            assert_eq!(finish_reason, "stop");
        }
        _ => unreachable!(),
    }

    // Verify inner[5] geolocation PII never leaks into any yielded event
    let dbg = format!("{events:?}");
    assert!(!dbg.contains("SyntheticCity"));
    assert!(!dbg.contains("SWML_DESCRIPTION"));
}

#[tokio::test]
async fn parse_gemini_stream_diffs_progressive_text_reasoning_and_split_multibyte_utf8() {
    let frames = vec![
        json!([["wrb.fr", null, make_candidate_inner("c_1", "r_1", "rc_1", "Hi ", Some("Step 1"), 1, false, "56fdd199312815e2", "Helium", false).to_string()]]),
        json!([["wrb.fr", null, make_candidate_inner("c_1", "r_1", "rc_1", "Hi 🚀", Some("Step 1 -> Step 2"), 1, false, "56fdd199312815e2", "Helium", false).to_string()]]),
        json!([["wrb.fr", null, make_candidate_inner("c_1", "r_1", "rc_1", "Hi 🚀", Some("Step 1 -> Step 2"), 1, false, "56fdd199312815e2", "Helium", false).to_string()]]),
        json!([["wrb.fr", null, make_candidate_inner("c_1", "r_1", "rc_1", "Hi 🚀 世界!", Some("Step 1 -> Step 2"), 2, true, "56fdd199312815e2", "Helium", false).to_string()]]),
        json!([["e", 5, null, null, 999]]),
    ];

    let wire = encode_rt_c_frames(&frames).into_bytes();
    // 2-byte chunks split 4-byte emoji 🚀 and 3-byte CJK mid-codepoint
    let chunks: Vec<Result<Bytes, GeminiError>> = wire
        .chunks(2)
        .map(|c| Ok(Bytes::copy_from_slice(c)))
        .collect();

    let mut stream = parse_gemini_stream(futures_util::stream::iter(chunks));
    let mut assembled_content = String::new();
    let mut assembled_reasoning = String::new();
    let mut done_ev = None;

    while let Some(item) = stream.next().await {
        match item.unwrap() {
            GeminiEvent::Delta {
                content, reasoning, ..
            } => {
                if let Some(c) = content {
                    assembled_content.push_str(&c);
                }
                if let Some(r) = reasoning {
                    assembled_reasoning.push_str(&r);
                }
            }
            ev @ GeminiEvent::Done { .. } => done_ev = Some(ev),
        }
    }

    assert_eq!(assembled_content, "Hi 🚀 世界!");
    assert_eq!(assembled_reasoning, "Step 1 -> Step 2");
    match done_ev.unwrap() {
        GeminiEvent::Done {
            content, reasoning, ..
        } => {
            assert_eq!(content, "Hi 🚀 世界!");
            assert_eq!(reasoning, "Step 1 -> Step 2");
        }
        _ => unreachable!(),
    }
}

#[tokio::test]
async fn parse_gemini_stream_classifies_rpc_errors_and_html() {
    let rate_limit_wire = encode_rt_c_frames(&[json!([["wrb.fr", null, null, null, null, [1037]]])]);
    let mut s = parse_gemini_stream(futures_util::stream::iter(vec![Ok(Bytes::from(
        rate_limit_wire,
    ))]));
    let err = s.next().await.unwrap().unwrap_err();
    assert_eq!(err.code, GeminiErrorCode::RateLimit);
    assert_eq!(err.status, 429);

    let auth_wire = encode_rt_c_frames(&[json!([["wrb.fr", null, null, null, null, [16]]])]);
    let mut s = parse_gemini_stream(futures_util::stream::iter(vec![Ok(Bytes::from(auth_wire))]));
    let err = s.next().await.unwrap().unwrap_err();
    assert_eq!(err.code, GeminiErrorCode::AuthExpired);
    assert_eq!(err.status, 401);

    let mut s = parse_gemini_stream(futures_util::stream::iter(vec![Ok(Bytes::from(
        "<!DOCTYPE html><html><body>Sign in</body></html>",
    ))]));
    let err = s.next().await.unwrap().unwrap_err();
    assert_eq!(err.code, GeminiErrorCode::AuthExpired);
    assert_eq!(err.status, 401);

    let sync_parsed = parse_gemini_response_sync(&make_har_style_hello_wire()).unwrap();
    assert_eq!(
        sync_parsed.content.as_deref(),
        Some("Hello! How can I help you today?")
    );
    assert_eq!(sync_parsed.title.as_deref(), Some("Friendly Greeting"));
    assert!(matches!(
        parse_envelope_frame(&json!([["di", 12]]))[0],
        EnvelopeEvent::Telemetry { .. }
    ));
}

// ============================================================================
// 3. src/gemini/session.rs tests
// ============================================================================

#[test]
fn parse_wiz_global_data_handles_authed_unauthed_and_bare_integer() {
    let authed = parse_wiz_global_data(&make_wiz_html(
        Some("FAKE_SNLM0E_TOKEN:1797654119000"),
        "boq_gemini-web-uiserver_20261218.08_p0",
        "-1111222233334444555",
        "/_/BardChatUi/",
    ));
    assert!(authed.logged_in);
    assert_eq!(
        authed.snlm0e.as_deref(),
        Some("FAKE_SNLM0E_TOKEN:1797654119000")
    );
    assert_eq!(
        authed.bl.as_deref(),
        Some("boq_gemini-web-uiserver_20261218.08_p0")
    );
    assert_eq!(authed.f_sid.as_deref(), Some("-1111222233334444555"));
    assert_eq!(authed.base_path.as_deref(), Some("/_/BardChatUi"));

    let logged_out = parse_wiz_global_data(
        r#"<script>window.WIZ_global_data = {"cfb2h":"boq_gemini-web-uiserver_20261218.08_p0","FdrFJe":-999888777,"eptZe":"/_/BardChatUi/"};</script>"#,
    );
    assert!(!logged_out.logged_in);
    assert_eq!(logged_out.snlm0e, None);
    assert_eq!(logged_out.f_sid.as_deref(), Some("-999888777"));
    assert_eq!(logged_out.base_path.as_deref(), Some("/_/BardChatUi"));
}

#[test]
fn extract_session_from_har_handles_sanitized_and_unsanitized_hars() {
    let tmp_dir = std::env::temp_dir().join(format!(
        "gemini-rust-har-test-{}",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let payload = build_stream_generate_payload(
        "hello",
        "en",
        None,
        "FAKE_AT:1797654119000",
        None,
        None,
    );
    let headers = build_stream_generate_headers(
        Some("56fdd199312815e2"),
        "en",
        "boq_gemini-web-uiserver_20261218.05_p0",
        "11111111-2222-3333-4444-555555555555",
        &payload.request_uuid,
        Duration::from_secs(11),
        Duration::from_secs(1_797_654_119),
        "UTC",
        "https://gemini.google.com",
    );
    let header_list: Vec<Value> = headers
        .iter()
        .map(|(k, v)| json!({ "name": k, "value": v }))
        .collect();

    // 1) Sanitized HAR (0 cookies, /u/1/)
    let sanitized_path = tmp_dir.join("sanitized.har");
    let sanitized_har = json!({
        "log": {
            "version": "1.2",
            "entries": [{
                "startedDateTime": "2026-12-19T04:21:59.926Z",
                "request": {
                    "method": "POST",
                    "url": "https://gemini.google.com/u/1/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate?bl=boq_gemini-web-uiserver_20261218.05_p0&f.sid=12345&hl=en&pageId=none&_reqid=2684003&rt=c",
                    "headers": header_list,
                    "cookies": [],
                    "postData": {
                        "mimeType": "application/x-www-form-urlencoded;charset=utf-8",
                        "text": payload.body,
                    }
                },
                "response": {
                    "status": 200,
                    "content": {
                        "mimeType": "application/json",
                        "text": make_har_style_hello_wire(),
                    }
                }
            }]
        }
    });
    std::fs::write(&sanitized_path, sanitized_har.to_string()).unwrap();

    let sanitized = extract_session_from_har(&sanitized_path).unwrap();
    assert!(sanitized.detected_sanitized);
    assert_eq!(sanitized.cookie_header, None);
    assert!(sanitized.cookies.is_empty());
    assert_eq!(sanitized.authuser, Some(1));
    assert_eq!(sanitized.messages.len(), 1);
    assert_eq!(sanitized.messages[0].prompt, "hello");
    assert_eq!(
        sanitized.messages[0].model_id.as_deref(),
        Some("56fdd199312815e2")
    );
    assert_eq!(sanitized.messages[0].authuser, Some(1));
    assert_eq!(
        sanitized.messages[0].conversation_id.as_deref(),
        Some("c_92adcfe062512f57")
    );
    assert_eq!(
        sanitized.messages[0].response_text.as_deref(),
        Some("Hello! How can I help you today?")
    );

    // 2) Unsanitized HAR (cookies in both header and cookies[])
    let mut unsanitized_headers = header_list.clone();
    unsanitized_headers.push(json!({
        "name": "Cookie",
        "value": "__Secure-1PSID=fake_psid; NID=fake_nid"
    }));
    let unsanitized_path = tmp_dir.join("unsanitized.har");
    let unsanitized_har = json!({
        "log": {
            "version": "1.2",
            "entries": [{
                "startedDateTime": "2026-12-19T04:21:59.926Z",
                "request": {
                    "method": "POST",
                    "url": "https://gemini.google.com/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate?rt=c",
                    "headers": unsanitized_headers,
                    "cookies": [{ "name": "__Secure-1PSIDTS", "value": "fake_psidts" }],
                    "postData": {
                        "mimeType": "application/x-www-form-urlencoded;charset=utf-8",
                        "text": payload.body,
                    }
                },
                "response": {
                    "status": 200,
                    "content": { "text": make_har_style_hello_wire() }
                }
            }]
        }
    });
    std::fs::write(&unsanitized_path, unsanitized_har.to_string()).unwrap();

    let unsanitized = extract_session_from_har(&unsanitized_path).unwrap();
    assert!(!unsanitized.detected_sanitized);
    assert_eq!(unsanitized.authuser, Some(0));
    assert_eq!(
        unsanitized.cookies.get("__Secure-1PSID").map(String::as_str),
        Some("fake_psid")
    );
    assert_eq!(
        unsanitized
            .cookies
            .get("__Secure-1PSIDTS")
            .map(String::as_str),
        Some("fake_psidts")
    );
    assert_eq!(
        unsanitized.cookies.get("NID").map(String::as_str),
        Some("fake_nid")
    );
    let hdr = unsanitized.cookie_header.unwrap();
    assert!(hdr.contains("__Secure-1PSID=fake_psid"));
    assert!(hdr.contains("__Secure-1PSIDTS=fake_psidts"));

    // 3) Malformed non-ASCII UTF-8 timezone in startedDateTime must not panic
    let utf8_ts_path = tmp_dir.join("utf8_ts.har");
    let utf8_ts_har = json!({
        "log": {
            "version": "1.2",
            "entries": [{
                "startedDateTime": "2026-12-19T04:21:59+00:🚀",
                "request": {
                    "method": "POST",
                    "url": "https://gemini.google.com/u/1/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate?rt=c",
                    "headers": header_list,
                    "cookies": [],
                    "postData": {
                        "mimeType": "application/x-www-form-urlencoded;charset=utf-8",
                        "text": payload.body,
                    }
                },
                "response": {
                    "status": 200,
                    "content": { "text": make_har_style_hello_wire() }
                }
            }]
        }
    });
    std::fs::write(&utf8_ts_path, utf8_ts_har.to_string()).unwrap();

    let utf8_parsed = extract_session_from_har(&utf8_ts_path).unwrap();
    assert_eq!(utf8_parsed.messages.len(), 1);
    assert_eq!(utf8_parsed.messages[0].prompt, "hello");

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[tokio::test]
async fn session_manager_handles_auth_missing_expired_caching_single_flight_and_authuser_path() {
    let bootstrap_count = Arc::new(AtomicUsize::new(0));
    let return_logged_out = Arc::new(AtomicBool::new(false));
    let bc = Arc::clone(&bootstrap_count);
    let rlo = Arc::clone(&return_logged_out);

    let app = Router::new().route(
        "/u/1/app",
        get(move || {
            let bc = Arc::clone(&bc);
            let rlo = Arc::clone(&rlo);
            async move {
                let n = bc.fetch_add(1, Ordering::SeqCst) + 1;
                tokio::time::sleep(Duration::from_millis(25)).await;
                let tok = if rlo.load(Ordering::SeqCst) {
                    None
                } else {
                    Some(format!("TOKEN_{n}:1797654119000"))
                };
                let html = make_wiz_html(
                    tok.as_deref(),
                    "boq_gemini-web-uiserver_20261218.08_p0",
                    "-1111222233334444555",
                    "/_/BardChatUi/",
                );
                let mut res = Response::new(Body::from(html));
                res.headers_mut().insert(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("text/html; charset=utf-8"),
                );
                res
            }
        }),
    );

    let (base_url, handle) = spawn_axum(app).await;

    // Missing cookies -> AuthMissing (401)
    let no_auth_http = GeminiHttpClient::new(None, 65_536, 30_000).unwrap();
    let no_auth_mgr = GeminiSessionManager::new(no_auth_http, &base_url, 1, "en", 30_000);
    assert!(!no_auth_mgr.has_credentials());
    let err = no_auth_mgr.bootstrap(false, None).await.unwrap_err();
    assert_eq!(err.code, GeminiErrorCode::AuthMissing);
    assert_eq!(err.status, 401);

    // Valid cookies + single-flight concurrency + cache + force refresh
    let authed_http =
        GeminiHttpClient::new(Some("__Secure-1PSID=fake"), 65_536, 30_000).unwrap();
    let mgr = Arc::new(GeminiSessionManager::new(
        authed_http,
        &base_url,
        1,
        "en",
        30_000,
    ));
    assert!(mgr.has_credentials());

    let (r1, r2) = tokio::join!(mgr.bootstrap(false, None), mgr.bootstrap(false, None));
    let s1 = r1.unwrap();
    let s2 = r2.unwrap();
    assert_eq!(bootstrap_count.load(Ordering::SeqCst), 1);
    assert_eq!(s1.snlm0e, "TOKEN_1:1797654119000");
    assert_eq!(s2.snlm0e, "TOKEN_1:1797654119000");
    assert_eq!(s1.base_path, "/u/1/_/BardChatUi");

    // Cached hit
    let s3 = mgr.bootstrap(false, None).await.unwrap();
    assert_eq!(bootstrap_count.load(Ordering::SeqCst), 1);
    assert_eq!(s3.snlm0e, "TOKEN_1:1797654119000");

    // Forced refresh
    let s4 = mgr.bootstrap(true, None).await.unwrap();
    assert_eq!(bootstrap_count.load(Ordering::SeqCst), 2);
    assert_eq!(s4.snlm0e, "TOKEN_2:1797654119000");

    // Logged-out HTML -> AuthExpired (401)
    return_logged_out.store(true, Ordering::SeqCst);
    let err = mgr.bootstrap(true, None).await.unwrap_err();
    assert_eq!(err.code, GeminiErrorCode::AuthExpired);
    assert_eq!(err.status, 401);

    handle.abort();
}

// ============================================================================
// 4. src/gemini/client.rs tests
// ============================================================================

#[test]
fn build_stream_generate_payload_and_headers_match_protocol_indices() {
    let conv = ConversationIds {
        c_id: "c_1".to_string(),
        r_id: "r_1".to_string(),
        rc_id: "rc_1".to_string(),
    };
    let payload = build_stream_generate_payload(
        "hello",
        "en",
        Some(&conv),
        "FAKE_AT:1797654119000",
        None,
        None,
    );

    let form: BTreeMap<String, String> =
        url::form_urlencoded::parse(payload.body.as_bytes())
            .into_owned()
            .collect();
    assert_eq!(form.get("at").map(String::as_str), Some("FAKE_AT:1797654119000"));
    let outer: Value = serde_json::from_str(form.get("f.req").unwrap()).unwrap();
    assert!(outer[0].is_null());
    let inner: Value = serde_json::from_str(outer[1].as_str().unwrap()).unwrap();
    let inner_arr = inner.as_array().unwrap();
    assert_eq!(inner_arr.len(), 99);
    assert_eq!(inner_arr[0], json!(["hello", 0, null, null, null, null, 0]));
    assert_eq!(inner_arr[1], json!(["en"]));
    assert_eq!(inner_arr[2], json!(["c_1", "r_1", "rc_1"]));
    assert_eq!(inner_arr[4].as_str().unwrap(), payload.nonce_hex);
    assert_eq!(payload.nonce_hex.len(), 32);
    assert_eq!(inner_arr[59].as_str().unwrap(), payload.request_uuid);

    let headers = build_stream_generate_headers(
        Some("56fdd199312815e2"),
        "en",
        "boq_gemini-web-uiserver_20261218.08_p0",
        "AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE",
        &payload.request_uuid,
        Duration::from_secs(11),
        Duration::from_secs(1_797_654_119),
        "UTC",
        "https://gemini.google.com",
    );
    assert_eq!(headers.get("x-same-domain").map(String::as_str), Some("1"));
    assert_eq!(
        headers.get("content-type").map(String::as_str),
        Some("application/x-www-form-urlencoded;charset=utf-8")
    );
    assert_eq!(
        headers.get("origin").map(String::as_str),
        Some("https://gemini.google.com")
    );
    assert_eq!(
        headers.get("referer").map(String::as_str),
        Some("https://gemini.google.com/")
    );
    assert_eq!(
        headers.get("x-goog-ext-73010989-jspb").map(String::as_str),
        Some("[0]")
    );
    assert_eq!(
        headers.get("x-goog-ext-73010990-jspb").map(String::as_str),
        Some("[0,0,0]")
    );
    let ext_req: Value =
        serde_json::from_str(headers.get("x-goog-ext-525005358-jspb").unwrap()).unwrap();
    assert_eq!(ext_req, json!([payload.request_uuid, 1]));

    let ext: Value =
        serde_json::from_str(headers.get("x-goog-ext-525001261-jspb").unwrap()).unwrap();
    let ext_arr = ext.as_array().unwrap();
    assert_eq!(ext_arr.len(), 29);
    assert_eq!(ext_arr[4], json!("56fdd199312815e2"));
    assert_eq!(ext_arr[16], json!("AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE"));
    assert_eq!(ext_arr[17][0], json!("boq_gemini-web-uiserver_20261218.08_p0"));
}

#[derive(Debug, Clone)]
struct RecordedCall {
    req_id: i64,
    at: String,
    prompt: String,
    conversation: Option<Vec<String>>,
    inner_uuid: String,
    header_uuid: String,
    model_id: Option<String>,
    same_domain: String,
}

#[tokio::test]
async fn web_client_executes_stream_generate_continuation_fallback_and_snlm0e_refresh() {
    let bootstrap_calls = Arc::new(AtomicUsize::new(0));
    let fail_next_cont = Arc::new(AtomicBool::new(false));
    let reject_old_tok = Arc::new(AtomicBool::new(false));
    let recorded: Arc<Mutex<Vec<RecordedCall>>> = Arc::new(Mutex::new(Vec::new()));

    let bc = Arc::clone(&bootstrap_calls);
    let fnc = Arc::clone(&fail_next_cont);
    let rot = Arc::clone(&reject_old_tok);
    let rec = Arc::clone(&recorded);

    let app = Router::new()
        .route(
            "/u/1/app",
            get(move || {
                let bc = Arc::clone(&bc);
                async move {
                    let n = bc.fetch_add(1, Ordering::SeqCst) + 1;
                    let tok = format!("TOKEN_V{n}:1797654119000");
                    let html = make_wiz_html(
                        Some(&tok),
                        "boq_gemini-web-uiserver_20261218.08_p0",
                        "-1111222233334444555",
                        "/u/1/_/BardChatUi/",
                    );
                    let mut res = Response::new(Body::from(html));
                    res.headers_mut().insert(
                        header::CONTENT_TYPE,
                        HeaderValue::from_static("text/html; charset=utf-8"),
                    );
                    // >21 KiB headers exercising large-header support
                    res.headers_mut().insert(
                        HeaderName::from_static("x-large-padding-1"),
                        HeaderValue::from_str(&"p".repeat(11_000)).unwrap(),
                    );
                    res.headers_mut().insert(
                        HeaderName::from_static("x-large-padding-2"),
                        HeaderValue::from_str(&"q".repeat(11_000)).unwrap(),
                    );
                    res
                }
            }),
        )
        .route(
            "/u/1/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate",
            post(
                move |Query(qp): Query<BTreeMap<String, String>>,
                      headers: HeaderMap,
                      body: Bytes| {
                    let fnc = Arc::clone(&fnc);
                    let rot = Arc::clone(&rot);
                    let rec = Arc::clone(&rec);
                    async move {
                        let form: BTreeMap<String, String> =
                            url::form_urlencoded::parse(&body).into_owned().collect();
                        let at = form.get("at").cloned().unwrap_or_default();
                        let outer: Value =
                            serde_json::from_str(form.get("f.req").unwrap()).unwrap();
                        let inner: Value =
                            serde_json::from_str(outer[1].as_str().unwrap()).unwrap();
                        let ext: Value = serde_json::from_str(
                            headers
                                .get("x-goog-ext-525001261-jspb")
                                .unwrap()
                                .to_str()
                                .unwrap(),
                        )
                        .unwrap();
                        let ext_req: Value = serde_json::from_str(
                            headers
                                .get("x-goog-ext-525005358-jspb")
                                .unwrap()
                                .to_str()
                                .unwrap(),
                        )
                        .unwrap();

                        let conv = inner[2].as_array().map(|a| {
                            a.iter()
                                .filter_map(|v| v.as_str().map(str::to_string))
                                .collect::<Vec<_>>()
                        });
                        let prompt = inner[0][0].as_str().unwrap().to_string();
                        let model_id = ext[4].as_str().map(str::to_string);

                        let call_num = {
                            let mut guard = rec.lock().unwrap();
                            guard.push(RecordedCall {
                                req_id: qp.get("_reqid").unwrap().parse().unwrap(),
                                at: at.clone(),
                                prompt: prompt.clone(),
                                conversation: conv.clone(),
                                inner_uuid: inner[59].as_str().unwrap().to_string(),
                                header_uuid: ext_req[0].as_str().unwrap().to_string(),
                                model_id: model_id.clone(),
                                same_domain: headers
                                    .get("x-same-domain")
                                    .unwrap()
                                    .to_str()
                                    .unwrap()
                                    .to_string(),
                            });
                            guard.len()
                        };

                        if at == "TOKEN_V1:1797654119000"
                            && rot.swap(false, Ordering::SeqCst)
                        {
                            let mut res = Response::new(Body::from("expired token"));
                            *res.status_mut() = StatusCode::UNAUTHORIZED;
                            return res;
                        }

                        if conv.is_some() && fnc.swap(false, Ordering::SeqCst) {
                            let mut res = Response::new(Body::from("stale conversation"));
                            *res.status_mut() = StatusCode::INTERNAL_SERVER_ERROR;
                            return res;
                        }

                        let reply = if prompt == "hello" {
                            "Hello! How can I help you today?".to_string()
                        } else {
                            format!(
                                "Echo[{}]: {}",
                                if conv.is_some() { "cont" } else { "fresh" },
                                prompt
                            )
                        };

                        let r_id = format!("r_{call_num}");
                        let rc_id = format!("rc_{call_num}");
                        let mid = model_id.as_deref().unwrap_or("56fdd199312815e2");
                        let partial_reply: String = reply.chars().take(6).collect();
                        let wire = encode_rt_c_frames(&[
                            json!([["wrb.fr", null, json!([null, ["c_92adcfe062512f57", r_id]]).to_string()]]),
                            json!([["wrb.fr", null, make_candidate_inner("c_92adcfe062512f57", &r_id, &rc_id, &partial_reply, None, 1, false, mid, "Helium", false).to_string()]]),
                            json!([["wrb.fr", null, make_candidate_inner("c_92adcfe062512f57", &r_id, &rc_id, &reply, None, 2, true, mid, "Helium", false).to_string()]]),
                            json!([["wrb.fr", null, json!([null, ["c_92adcfe062512f57", r_id], { "11": ["Friendly Greeting"], "44": true }]).to_string()]]),
                            json!([["e", 5, null, null, 1000]]),
                        ]);

                        let mut res = Response::new(Body::from(brotli_compress(wire.as_bytes())));
                        res.headers_mut().insert(
                            header::CONTENT_TYPE,
                            HeaderValue::from_static("application/json; charset=utf-8"),
                        );
                        res.headers_mut()
                            .insert(header::CONTENT_ENCODING, HeaderValue::from_static("br"));
                        res
                    }
                },
            ),
        );

    let (base_url, handle) = spawn_axum(app).await;

    let cfg = Config {
        cookie_header: Some("__Secure-1PSID=fake_cookie".to_string()),
        gemini_base_url: base_url,
        authuser: 1,
        default_model: "56fdd199312815e2".to_string(),
        ..Config::default()
    };

    let client = GeminiWebClient::new(&cfg).unwrap();

    // Turn 1: exact "hello" prompt, caches under next_key="turn1"
    let turn1 = client
        .generate(StreamGenerateParams {
            prompt: "hello".to_string(),
            fallback_prompt: Some("hello".to_string()),
            model_id: Some("56fdd199312815e2".to_string()),
            next_key: Some("turn1".to_string()),
            ..Default::default()
        })
        .await
        .unwrap();
    match turn1 {
        GeminiEvent::Done {
            content,
            conversation_id,
            response_id,
            candidate_id,
            title,
            ..
        } => {
            assert_eq!(content, "Hello! How can I help you today?");
            assert_eq!(conversation_id.as_deref(), Some("c_92adcfe062512f57"));
            assert_eq!(response_id.as_deref(), Some("r_1"));
            assert_eq!(candidate_id.as_deref(), Some("rc_1"));
            assert_eq!(title.as_deref(), Some("Friendly Greeting"));
        }
        _ => panic!("expected Done"),
    }
    assert_eq!(
        client.get_cached_conversation("turn1"),
        Some(ConversationIds {
            c_id: "c_92adcfe062512f57".to_string(),
            r_id: "r_1".to_string(),
            rc_id: "rc_1".to_string(),
        })
    );

    // Turn 2: multi-turn continuation via prefix_key="turn1"
    let turn2 = client
        .generate(StreamGenerateParams {
            prompt: "follow up".to_string(),
            fallback_prompt: Some("User: hello\nAssistant: Hello!\nUser: follow up".to_string()),
            model_id: Some("56fdd199312815e2".to_string()),
            prefix_key: Some("turn1".to_string()),
            next_key: Some("turn2".to_string()),
            ..Default::default()
        })
        .await
        .unwrap();
    match turn2 {
        GeminiEvent::Done { content, .. } => assert_eq!(content, "Echo[cont]: follow up"),
        _ => panic!("expected Done"),
    }

    // Turn 3: cache MISS -> sends fallback_prompt with null conversation
    let turn3 = client
        .generate(StreamGenerateParams {
            prompt: "latest only".to_string(),
            fallback_prompt: Some("User: prior\nAssistant: answer\nUser: latest only".to_string()),
            model_id: Some("56fdd199312815e2".to_string()),
            prefix_key: Some("missing-key".to_string()),
            ..Default::default()
        })
        .await
        .unwrap();
    match turn3 {
        GeminiEvent::Done { content, .. } => {
            assert_eq!(
                content,
                "Echo[fresh]: User: prior\nAssistant: answer\nUser: latest only"
            );
        }
        _ => panic!("expected Done"),
    }

    // Turn 4: continuation fails upstream -> evicts cache & retries once as fresh turn with fallback_prompt
    fail_next_cont.store(true, Ordering::SeqCst);
    let turn4 = client
        .generate(StreamGenerateParams {
            prompt: "will fail cont".to_string(),
            fallback_prompt: Some("FULL TRANSCRIPT FOR TURN 4".to_string()),
            model_id: Some("56fdd199312815e2".to_string()),
            prefix_key: Some("turn2".to_string()),
            ..Default::default()
        })
        .await
        .unwrap();
    match turn4 {
        GeminiEvent::Done { content, .. } => {
            assert_eq!(content, "Echo[fresh]: FULL TRANSCRIPT FOR TURN 4");
        }
        _ => panic!("expected Done"),
    }
    assert_eq!(client.get_cached_conversation("turn2"), None);

    // Turn 5: expired SNlM0e -> force-refreshes bootstrap once & succeeds transparently; explicit model_id: None sends null
    reject_old_tok.store(true, Ordering::SeqCst);
    let turn5 = client
        .generate(StreamGenerateParams {
            prompt: "after token expiry".to_string(),
            model_id: None,
            ..Default::default()
        })
        .await
        .unwrap();
    match turn5 {
        GeminiEvent::Done { content, .. } => {
            assert_eq!(content, "Echo[fresh]: after token expiry");
        }
        _ => panic!("expected Done"),
    }
    assert_eq!(bootstrap_calls.load(Ordering::SeqCst), 2);

    let calls = recorded.lock().unwrap().clone();
    assert_eq!(calls.len(), 7);
    assert_eq!(calls[0].prompt, "hello");
    assert_eq!(calls[0].conversation, None);
    assert_eq!(calls[0].model_id.as_deref(), Some("56fdd199312815e2"));
    assert_eq!(calls[0].inner_uuid, calls[0].header_uuid);
    assert_eq!(calls[0].same_domain, "1");

    assert_eq!(
        calls[1].conversation.as_deref(),
        Some(&[
            "c_92adcfe062512f57".to_string(),
            "r_1".to_string(),
            "rc_1".to_string()
        ][..])
    );
    assert_eq!(calls[1].prompt, "follow up");
    assert_eq!(calls[1].req_id, calls[0].req_id + 100_000);

    assert_eq!(calls[2].conversation, None);

    assert_eq!(
        calls[3].conversation.as_deref(),
        Some(&[
            "c_92adcfe062512f57".to_string(),
            "r_2".to_string(),
            "rc_2".to_string()
        ][..])
    );
    assert_eq!(calls[4].conversation, None);
    assert_eq!(calls[4].prompt, "FULL TRANSCRIPT FOR TURN 4");

    assert_eq!(calls[5].at, "TOKEN_V1:1797654119000");
    assert_eq!(calls[6].at, "TOKEN_V2:1797654119000");
    assert_eq!(calls[6].model_id, None);

    client.clear_conversation_cache();
    assert_eq!(client.get_cached_conversation("turn1"), None);

    handle.abort();
}
