use std::collections::BTreeMap;
use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::stream;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use gemini_openai_compatible_server::config::{
    load_config_from, parse_dot_env, Config, LoadConfigOverrides,
};
use gemini_openai_compatible_server::gemini::{
    BoxFuture, GeminiBackend, GeminiError, GeminiErrorCode, GeminiEvent, GeminiEventStream,
    StreamGenerateParams,
};
use gemini_openai_compatible_server::openai::mapper::{
    build_chat_completion_chunk, build_chat_completion_response, default_model_aliases,
    format_gemini_error, format_openai_error, format_sse_event, get_model, list_models,
    prepare_conversation_prompt, resolve_model, validate_chat_completion_request,
    NormalizedMessage, SSE_DONE,
};
use gemini_openai_compatible_server::server::{
    format_startup_summary, spawn_server, spawn_server_with_max_body_bytes,
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", Uuid::new_v4().simple()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn parse_sse_body(raw: &str) -> (Vec<Value>, bool) {
    let mut events = Vec::new();
    let mut saw_done = false;
    for block in raw.split("\n\n").filter(|b| !b.trim().is_empty()) {
        assert!(
            block.starts_with("data: "),
            "Expected SSE data prefix, got: {block}"
        );
        let payload = &block[6..];
        if payload == "[DONE]" {
            saw_done = true;
        } else {
            events.push(serde_json::from_str(payload).expect("valid JSON SSE event"));
        }
    }
    (events, saw_done)
}

type StreamHandler = Box<
    dyn Fn(StreamGenerateParams) -> BoxFuture<'static, Result<GeminiEventStream, GeminiError>>
        + Send
        + Sync,
>;

struct MockBackend {
    authenticated: bool,
    handler: StreamHandler,
}

impl MockBackend {
    fn new<F>(authenticated: bool, f: F) -> Arc<Self>
    where
        F: Fn(StreamGenerateParams) -> BoxFuture<'static, Result<GeminiEventStream, GeminiError>>
            + Send
            + Sync
            + 'static,
    {
        Arc::new(Self {
            authenticated,
            handler: Box::new(f),
        })
    }
}

impl GeminiBackend for MockBackend {
    fn has_credentials(&self) -> bool {
        self.authenticated
    }

    fn stream_generate(
        &self,
        params: StreamGenerateParams,
    ) -> BoxFuture<'_, Result<GeminiEventStream, GeminiError>> {
        (self.handler)(params)
    }
}

fn delta_event(content: Option<&str>, reasoning: Option<&str>) -> Result<GeminiEvent, GeminiError> {
    Ok(GeminiEvent::Delta {
        content: content.map(str::to_string),
        reasoning: reasoning.map(str::to_string),
        conversation_id: None,
        response_id: None,
        candidate_id: None,
        model_id: None,
        model_codename: None,
    })
}

fn done_event(content: &str, reasoning: &str) -> Result<GeminiEvent, GeminiError> {
    Ok(GeminiEvent::Done {
        content: content.to_string(),
        reasoning: reasoning.to_string(),
        finish_reason: "stop".to_string(),
        conversation_id: None,
        response_id: None,
        candidate_id: None,
        title: None,
        model_id: None,
        model_codename: None,
    })
}

fn test_config() -> Config {
    Config {
        host: "127.0.0.1".to_string(),
        port: 0,
        log_level: "silent".to_string(),
        ..Config::default()
    }
}

fn env_map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

// ============================================================================
// 1. parse_dot_env
// ============================================================================

#[test]
fn parse_dot_env_handles_comments_exports_quotes_escapes_and_equals_in_values() {
    let raw = [
        "\u{FEFF}# Top comment",
        "",
        "HOST=0.0.0.0 # inline comment",
        "export PORT=8080",
        "EMPTY_VAR=",
        "GEMINI_COOKIE=__Secure-1PSID=fake_a; __Secure-1PSIDTS=fake_b",
        r#"DOUBLE_QUOTED="hello\nworld \"quoted\" # not a comment""#,
        r#"SINGLE_QUOTED='literal\nvalue # kept'"#,
        "INVALID LINE WITHOUT EQUALS",
    ]
    .join("\r\n");

    let parsed = parse_dot_env(&raw);
    assert_eq!(parsed.get("HOST").map(String::as_str), Some("0.0.0.0"));
    assert_eq!(parsed.get("PORT").map(String::as_str), Some("8080"));
    assert_eq!(parsed.get("EMPTY_VAR").map(String::as_str), Some(""));
    assert_eq!(
        parsed.get("GEMINI_COOKIE").map(String::as_str),
        Some("__Secure-1PSID=fake_a; __Secure-1PSIDTS=fake_b")
    );
    assert_eq!(
        parsed.get("DOUBLE_QUOTED").map(String::as_str),
        Some("hello\nworld \"quoted\" # not a comment")
    );
    assert_eq!(
        parsed.get("SINGLE_QUOTED").map(String::as_str),
        Some("literal\\nvalue # kept")
    );
    assert!(!parsed.contains_key("INVALID LINE WITHOUT EQUALS"));
}

// ============================================================================
// 2. load_config_from
// ============================================================================

#[test]
fn load_config_returns_expected_defaults() {
    let tmp = TempDir::new("cfg-defaults");
    let cfg = load_config_from(LoadConfigOverrides::default(), &BTreeMap::new(), &tmp.path)
        .expect("default config");

    assert_eq!(cfg.host, "127.0.0.1");
    assert_eq!(cfg.port, 3000);
    assert_eq!(cfg.api_key, None);
    assert_eq!(cfg.gemini_base_url, "https://gemini.google.com");
    assert_eq!(cfg.authuser, 0);
    assert!(!cfg.authuser_explicit);
    assert_eq!(cfg.locale, "en");
    assert_eq!(cfg.cookie_header, None);
    assert_eq!(cfg.cookie_source, None);
    assert_eq!(cfg.har_path, None);
    assert!(!cfg.har_sanitized);
    assert_eq!(cfg.default_model, "56fdd199312815e2");
    assert!(!cfg.strict_models);
    assert_eq!(cfg.model_aliases, default_model_aliases());
    assert_eq!(cfg.max_header_size, 65_536);
    assert_eq!(cfg.request_timeout_ms, 120_000);
    assert_eq!(cfg.log_level, "info");
}

#[test]
fn load_config_respects_dotenv_env_and_cli_override_precedence() {
    let tmp = TempDir::new("cfg-precedence");
    fs::write(
        tmp.path.join(".env"),
        "HOST=0.0.0.0\nPORT=4000\nGEMINI_AUTHUSER=2\nGEMINI_LOCALE=fr\nGEMINI_STRICT_MODELS=true\n",
    )
    .unwrap();

    let env = env_map(&[("PORT", "5000"), ("GEMINI_LOCALE", "de")]);
    let overrides = LoadConfigOverrides {
        port: Some(9001),
        host: Some("127.0.0.2".to_string()),
        ..Default::default()
    };

    let cfg = load_config_from(overrides, &env, &tmp.path).expect("load config");
    assert_eq!(cfg.host, "127.0.0.2");
    assert_eq!(cfg.port, 9001);
    assert_eq!(cfg.authuser, 2);
    assert!(cfg.authuser_explicit);
    assert_eq!(cfg.locale, "de");
    assert!(cfg.strict_models);
}

#[test]
fn load_config_supports_env_file_override_and_errors_when_missing() {
    let tmp = TempDir::new("cfg-envfile");
    fs::write(
        tmp.path.join("custom.env"),
        "PORT=4321\nOPENAI_API_KEY=test-key\n",
    )
    .unwrap();

    let cfg = load_config_from(
        LoadConfigOverrides {
            env_file: Some(PathBuf::from("custom.env")),
            ..Default::default()
        },
        &BTreeMap::new(),
        &tmp.path,
    )
    .expect("custom env");
    assert_eq!(cfg.port, 4321);
    assert_eq!(cfg.api_key.as_deref(), Some("test-key"));

    let err = load_config_from(
        LoadConfigOverrides {
            env_file: Some(PathBuf::from("missing.env")),
            ..Default::default()
        },
        &BTreeMap::new(),
        &tmp.path,
    )
    .unwrap_err();
    assert!(err.contains("Env file not found"), "unexpected err: {err}");
}

#[test]
fn load_config_resolves_cookie_priority_order() {
    let tmp = TempDir::new("cfg-cookies");
    let cookie_file = tmp.path.join("cookies.txt");
    fs::write(
        &cookie_file,
        "Cookie: __Secure-1PSID=from_file; __Secure-1PSIDTS=ts_file\n",
    )
    .unwrap();

    let unsanitized_har = tmp.path.join("unsanitized.har");
    fs::write(
        &unsanitized_har,
        json!({
            "log": {
                "version": "1.2",
                "entries": [{
                    "startedDateTime": "2026-12-19T04:21:59.926Z",
                    "request": {
                        "method": "POST",
                        "url": "https://gemini.google.com/u/1/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate?rt=c",
                        "headers": [
                            { "name": "cookie", "value": "__Secure-1PSID=from_har" }
                        ],
                        "cookies": []
                    },
                    "response": { "status": 200, "headers": [], "content": { "text": "" } }
                }]
            }
        })
        .to_string(),
    )
    .unwrap();

    // Priority 1: GEMINI_COOKIE
    let c1 = load_config_from(
        LoadConfigOverrides::default(),
        &env_map(&[
            ("GEMINI_COOKIE", "__Secure-1PSID=from_env"),
            ("GEMINI_COOKIE_FILE", cookie_file.to_str().unwrap()),
            ("GEMINI_SECURE_1PSID", "from_parts"),
        ]),
        &tmp.path,
    )
    .unwrap();
    assert_eq!(c1.cookie_header.as_deref(), Some("__Secure-1PSID=from_env"));
    assert_eq!(c1.cookie_source.as_deref(), Some("env"));

    // Priority 2: GEMINI_COOKIE_FILE
    let c2 = load_config_from(
        LoadConfigOverrides::default(),
        &env_map(&[
            ("GEMINI_COOKIE", ""),
            ("GEMINI_COOKIE_FILE", cookie_file.to_str().unwrap()),
            ("GEMINI_SECURE_1PSID", "from_parts"),
        ]),
        &tmp.path,
    )
    .unwrap();
    assert_eq!(
        c2.cookie_header.as_deref(),
        Some("__Secure-1PSID=from_file; __Secure-1PSIDTS=ts_file")
    );
    assert_eq!(c2.cookie_source.as_deref(), Some("cookie_file"));

    // Priority 3: individual GEMINI_SECURE_1PSID + TS + CC
    let c3 = load_config_from(
        LoadConfigOverrides::default(),
        &env_map(&[
            ("GEMINI_SECURE_1PSID", "p1"),
            ("GEMINI_SECURE_1PSIDTS", "p2"),
            ("GEMINI_SECURE_1PSIDCC", "p3"),
        ]),
        &tmp.path,
    )
    .unwrap();
    assert_eq!(
        c3.cookie_header.as_deref(),
        Some("__Secure-1PSID=p1; __Secure-1PSIDTS=p2; __Secure-1PSIDCC=p3")
    );
    assert_eq!(c3.cookie_source.as_deref(), Some("env_parts"));

    // Priority 4: HAR with cookies + auto-detected authuser=1
    let c4 = load_config_from(
        LoadConfigOverrides {
            har_path: Some(unsanitized_har.clone()),
            ..Default::default()
        },
        &BTreeMap::new(),
        &tmp.path,
    )
    .unwrap();
    assert_eq!(c4.cookie_header.as_deref(), Some("__Secure-1PSID=from_har"));
    assert_eq!(c4.cookie_source.as_deref(), Some("har"));
    assert_eq!(c4.authuser, 1);
    assert!(!c4.authuser_explicit);
    assert!(!c4.har_sanitized);

    // Regression: non-ASCII UTF-8 spanning byte index 7 in GEMINI_COOKIE must not panic
    let c_utf8 = load_config_from(
        LoadConfigOverrides::default(),
        &env_map(&[("GEMINI_COOKIE", "abcdef🚀=1")]),
        &tmp.path,
    )
    .unwrap();
    assert_eq!(c_utf8.cookie_header.as_deref(), Some("abcdef🚀=1"));
    assert_eq!(c_utf8.cookie_source.as_deref(), Some("env"));

    let c_utf8_prefix = load_config_from(
        LoadConfigOverrides::default(),
        &env_map(&[("GEMINI_COOKIE", "Cookie: abcdef🚀=1")]),
        &tmp.path,
    )
    .unwrap();
    assert_eq!(c_utf8_prefix.cookie_header.as_deref(), Some("abcdef🚀=1"));

    // Explicit authuser override wins over HAR authuser
    let c5 = load_config_from(
        LoadConfigOverrides {
            har_path: Some(unsanitized_har),
            authuser: Some(3),
            ..Default::default()
        },
        &BTreeMap::new(),
        &tmp.path,
    )
    .unwrap();
    assert_eq!(c5.authuser, 3);
    assert!(c5.authuser_explicit);
}

#[test]
fn load_config_parses_json_array_and_object_cookie_files() {
    let tmp = TempDir::new("cfg-cookie-json");
    let arr_file = tmp.path.join("cookies-arr.json");
    fs::write(
        &arr_file,
        json!([
            { "name": "__Secure-1PSID", "value": "v1", "domain": ".google.com" },
            { "name": "__Secure-1PSIDTS", "value": "v2", "domain": "gemini.google.com" },
            { "name": "unrelated", "value": "skip", "domain": "example.com" }
        ])
        .to_string(),
    )
    .unwrap();

    let cfg_arr = load_config_from(
        LoadConfigOverrides::default(),
        &env_map(&[("GEMINI_COOKIE_FILE", arr_file.to_str().unwrap())]),
        &tmp.path,
    )
    .unwrap();
    assert_eq!(
        cfg_arr.cookie_header.as_deref(),
        Some("__Secure-1PSID=v1; __Secure-1PSIDTS=v2")
    );
    assert_eq!(cfg_arr.cookie_source.as_deref(), Some("cookie_file"));

    let obj_file = tmp.path.join("cookies-obj.json");
    fs::write(
        &obj_file,
        json!({ "__Secure-1PSID": "o1", "__Secure-1PSIDCC": "o2" }).to_string(),
    )
    .unwrap();

    let cfg_obj = load_config_from(
        LoadConfigOverrides::default(),
        &env_map(&[("GEMINI_COOKIE_FILE", obj_file.to_str().unwrap())]),
        &tmp.path,
    )
    .unwrap();
    let header = cfg_obj.cookie_header.unwrap();
    assert!(header.contains("__Secure-1PSID=o1"));
    assert!(header.contains("__Secure-1PSIDCC=o2"));
}

#[test]
fn load_config_sanitized_har_and_env_example_allow_authuser_autodetect() {
    let tmp = TempDir::new("cfg-sanitized-har");
    let sanitized_har = tmp.path.join("sanitized.har");
    fs::write(
        &sanitized_har,
        json!({
            "log": {
                "version": "1.2",
                "entries": [{
                    "startedDateTime": "2026-12-19T04:21:59.926Z",
                    "request": {
                        "method": "POST",
                        "url": "https://gemini.google.com/u/1/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate?rt=c",
                        "headers": [],
                        "cookies": []
                    },
                    "response": { "status": 200, "headers": [], "content": { "text": "" } }
                }]
            }
        })
        .to_string(),
    )
    .unwrap();

    let cfg = load_config_from(
        LoadConfigOverrides {
            har_path: Some(sanitized_har.clone()),
            ..Default::default()
        },
        &BTreeMap::new(),
        &tmp.path,
    )
    .unwrap();
    assert_eq!(cfg.cookie_header, None);
    assert_eq!(cfg.cookie_source, None);
    assert!(cfg.har_sanitized);
    assert_eq!(cfg.authuser, 1);

    // Regression: copying .env.example to .env with GEMINI_HAR_PATH must NOT block authuser auto-detection
    let env_example_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(".env.example");
    let env_example = fs::read_to_string(&env_example_path).expect("read .env.example");
    let modified = env_example
        .lines()
        .map(|l| {
            if l.starts_with("GEMINI_HAR_PATH=") {
                format!("GEMINI_HAR_PATH={}", sanitized_har.display())
            } else {
                l.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(tmp.path.join(".env"), modified).unwrap();

    let cfg_from_example =
        load_config_from(LoadConfigOverrides::default(), &BTreeMap::new(), &tmp.path).unwrap();
    assert_eq!(cfg_from_example.authuser, 1);
    assert!(cfg_from_example.har_sanitized);
    assert!(!cfg_from_example.authuser_explicit);

    // Plain .env.example without GEMINI_HAR_PATH still defaults authuser to 0
    fs::write(tmp.path.join(".env"), env_example).unwrap();
    let cfg_plain =
        load_config_from(LoadConfigOverrides::default(), &BTreeMap::new(), &tmp.path).unwrap();
    assert_eq!(cfg_plain.authuser, 0);
    assert!(!cfg_plain.authuser_explicit);
}

#[test]
fn load_config_merges_model_map_and_rejects_invalid_json() {
    let tmp = TempDir::new("cfg-modelmap");
    let cfg = load_config_from(
        LoadConfigOverrides::default(),
        &env_map(&[(
            "GEMINI_MODEL_MAP",
            r#"{"my-model":"abcdef0123456789","custom":null}"#,
        )]),
        &tmp.path,
    )
    .unwrap();
    assert_eq!(
        cfg.model_aliases.get("gemini-web"),
        Some(&Some("56fdd199312815e2".to_string()))
    );
    assert_eq!(
        cfg.model_aliases.get("my-model"),
        Some(&Some("abcdef0123456789".to_string()))
    );
    assert_eq!(cfg.model_aliases.get("custom"), Some(&None));

    let err_bad = load_config_from(
        LoadConfigOverrides::default(),
        &env_map(&[("GEMINI_MODEL_MAP", "{bad json")]),
        &tmp.path,
    )
    .unwrap_err();
    assert!(err_bad.contains("Invalid GEMINI_MODEL_MAP"));

    let err_arr = load_config_from(
        LoadConfigOverrides::default(),
        &env_map(&[("GEMINI_MODEL_MAP", r#"["array"]"#)]),
        &tmp.path,
    )
    .unwrap_err();
    assert!(err_arr.contains("must be a JSON object"));
}

// ============================================================================
// 3. OpenAI mapper
// ============================================================================

#[test]
fn mapper_lists_gets_and_resolves_models_including_strict_mode() {
    let cfg = Config::default();

    let listed = list_models(&cfg);
    assert_eq!(listed["object"], "list");
    let data = listed["data"].as_array().unwrap();
    assert!(data
        .iter()
        .any(|m| m["id"] == "gemini-web" && m["object"] == "model"));
    assert!(data.iter().any(|m| m["id"] == "56fdd199312815e2"));
    assert!(data.iter().any(|m| m["id"] == "gemini-default"));

    assert_eq!(get_model("gemini-web", &cfg).unwrap()["id"], "gemini-web");
    assert_eq!(
        get_model("0123456789abcdef", &cfg).unwrap()["id"],
        "0123456789abcdef"
    );
    assert!(get_model("does-not-exist", &cfg).is_none());

    let r_helium = resolve_model("gemini-helium", &cfg).unwrap();
    assert_eq!(r_helium.public_model, "gemini-helium");
    assert_eq!(
        r_helium.gemini_model_id.as_deref(),
        Some("56fdd199312815e2")
    );

    let r_default = resolve_model("gemini-default", &cfg).unwrap();
    assert_eq!(r_default.public_model, "gemini-default");
    assert_eq!(r_default.gemini_model_id, None);

    let r_hex = resolve_model("ABCDEF0123456789", &cfg).unwrap();
    assert_eq!(r_hex.public_model, "ABCDEF0123456789");
    assert_eq!(r_hex.gemini_model_id.as_deref(), Some("abcdef0123456789"));

    let r_fallback = resolve_model("gpt-4o", &cfg).unwrap();
    assert_eq!(r_fallback.public_model, "gpt-4o");
    assert_eq!(
        r_fallback.gemini_model_id.as_deref(),
        Some("56fdd199312815e2")
    );

    let strict_cfg = Config {
        strict_models: true,
        ..cfg
    };
    assert_eq!(
        resolve_model("0123456789abcdef", &strict_cfg)
            .unwrap()
            .gemini_model_id
            .as_deref(),
        Some("0123456789abcdef")
    );
    let err = resolve_model("gpt-4o", &strict_cfg).unwrap_err();
    assert_eq!(err.status, 404);
    assert_eq!(err.param.as_deref(), Some("model"));
    assert_eq!(err.code, "model_not_found");
}

#[test]
fn mapper_validates_chat_requests_content_parts_and_empty_trailing_user() {
    let normalized = validate_chat_completion_request(json!({
        "model": "gemini-web",
        "messages": [
            { "role": "system", "content": "Be helpful" },
            {
                "role": "user",
                "content": [
                    { "type": "text", "text": "hello" },
                    { "type": "text", "text": "world" }
                ]
            }
        ],
        "stream": true,
        "stop": "END",
        "user": "u-1"
    }))
    .unwrap();

    assert_eq!(normalized.model, "gemini-web");
    assert!(normalized.stream);
    assert_eq!(normalized.stop, Some(vec!["END".to_string()]));
    assert_eq!(normalized.user.as_deref(), Some("u-1"));
    assert_eq!(
        normalized.messages,
        vec![
            NormalizedMessage {
                role: "system".into(),
                content: "Be helpful".into()
            },
            NormalizedMessage {
                role: "user".into(),
                content: "hello\nworld".into()
            },
        ]
    );

    assert_eq!(
        validate_chat_completion_request(json!({
            "model": "",
            "messages": [{ "role": "user", "content": "hi" }]
        }))
        .unwrap_err()
        .param
        .as_deref(),
        Some("model")
    );

    assert_eq!(
        validate_chat_completion_request(json!({
            "model": "gemini-web",
            "messages": []
        }))
        .unwrap_err()
        .param
        .as_deref(),
        Some("messages")
    );

    assert_eq!(
        validate_chat_completion_request(json!({
            "model": "gemini-web",
            "messages": [{
                "role": "user",
                "content": [{ "type": "image_url", "image_url": { "url": "x" } }]
            }]
        }))
        .unwrap_err()
        .status,
        400
    );

    assert_eq!(
        validate_chat_completion_request(json!({
            "model": "gemini-web",
            "messages": [{ "role": "user", "content": "hi" }],
            "stream": "yes"
        }))
        .unwrap_err()
        .param
        .as_deref(),
        Some("stream")
    );

    // Regression #11.3: empty trailing user message must be rejected with 400 invalid_request_error
    let trailing_err = validate_chat_completion_request(json!({
        "model": "gemini-web",
        "messages": [
            { "role": "user", "content": "hi" },
            { "role": "assistant", "content": "hello" },
            { "role": "user", "content": "" }
        ]
    }))
    .unwrap_err();
    assert_eq!(trailing_err.status, 400);
    assert_eq!(trailing_err.param.as_deref(), Some("messages"));
    assert_eq!(trailing_err.code, "invalid_request_error");

    let ws_err = prepare_conversation_prompt(
        &[
            NormalizedMessage {
                role: "user".into(),
                content: "hi".into(),
            },
            NormalizedMessage {
                role: "assistant".into(),
                content: "hello".into(),
            },
            NormalizedMessage {
                role: "user".into(),
                content: "   ".into(),
            },
        ],
        None,
    )
    .unwrap_err();
    assert_eq!(ws_err.status, 400);
    assert_eq!(ws_err.param.as_deref(), Some("messages"));
}

#[test]
fn mapper_preserves_verbatim_single_turn_and_links_multi_turn_keys() {
    let model_id = Some("56fdd199312815e2");

    let turn1 = prepare_conversation_prompt(
        &[NormalizedMessage {
            role: "user".into(),
            content: "hello".into(),
        }],
        model_id,
    )
    .unwrap();
    assert_eq!(turn1.prompt, "hello");
    assert_eq!(turn1.fallback_prompt, "hello");
    assert_eq!(turn1.prefix_key, None);
    assert_eq!(turn1.next_key.as_ref().unwrap().len(), 64);

    let turn2 = prepare_conversation_prompt(
        &[
            NormalizedMessage {
                role: "user".into(),
                content: "hello".into(),
            },
            NormalizedMessage {
                role: "assistant".into(),
                content: "Hello! How can I help you today?".into(),
            },
            NormalizedMessage {
                role: "user".into(),
                content: "What is 2+2?".into(),
            },
        ],
        model_id,
    )
    .unwrap();
    assert_eq!(turn2.prompt, "What is 2+2?");
    assert_eq!(turn2.prefix_key, turn1.next_key);
    assert_ne!(turn2.next_key, turn1.next_key);
    assert!(turn2.fallback_prompt.contains("User: hello"));
    assert!(turn2
        .fallback_prompt
        .contains("Assistant: Hello! How can I help you today?"));
    assert!(turn2.fallback_prompt.contains("User: What is 2+2?"));

    let turn3 = prepare_conversation_prompt(
        &[
            NormalizedMessage {
                role: "user".into(),
                content: "hello".into(),
            },
            NormalizedMessage {
                role: "assistant".into(),
                content: "Hello! How can I help you today?".into(),
            },
            NormalizedMessage {
                role: "user".into(),
                content: "What is 2+2?".into(),
            },
            NormalizedMessage {
                role: "assistant".into(),
                content: "4".into(),
            },
            NormalizedMessage {
                role: "user".into(),
                content: "Multiply by 3".into(),
            },
        ],
        model_id,
    )
    .unwrap();
    assert_eq!(turn3.prompt, "Multiply by 3");
    assert_eq!(turn3.prefix_key, turn2.next_key);

    // Different model ID changes prefix_key
    let turn2_other = prepare_conversation_prompt(
        &[
            NormalizedMessage {
                role: "user".into(),
                content: "hello".into(),
            },
            NormalizedMessage {
                role: "assistant".into(),
                content: "Hello! How can I help you today?".into(),
            },
            NormalizedMessage {
                role: "user".into(),
                content: "What is 2+2?".into(),
            },
        ],
        Some("0000000000000001"),
    )
    .unwrap();
    assert_ne!(turn2_other.prefix_key, turn1.next_key);

    // System + user continuity
    let sys1 = prepare_conversation_prompt(
        &[
            NormalizedMessage {
                role: "system".into(),
                content: "Speak like a pirate.".into(),
            },
            NormalizedMessage {
                role: "user".into(),
                content: "hello".into(),
            },
        ],
        model_id,
    )
    .unwrap();
    assert_eq!(sys1.prefix_key, None);
    assert_eq!(sys1.prompt, sys1.fallback_prompt);
    assert!(sys1.prompt.contains("System: Speak like a pirate."));
    assert!(sys1.prompt.contains("User: hello"));

    let sys2 = prepare_conversation_prompt(
        &[
            NormalizedMessage {
                role: "system".into(),
                content: "Speak like a pirate.".into(),
            },
            NormalizedMessage {
                role: "user".into(),
                content: "hello".into(),
            },
            NormalizedMessage {
                role: "assistant".into(),
                content: "Ahoy!".into(),
            },
            NormalizedMessage {
                role: "user".into(),
                content: "How are ye?".into(),
            },
        ],
        model_id,
    )
    .unwrap();
    assert_eq!(sys2.prompt, "How are ye?");
    assert_eq!(sys2.prefix_key, sys1.next_key);
}

#[test]
fn mapper_builds_responses_chunks_and_redacts_secrets() {
    let resp_no_reason = build_chat_completion_response(
        "chatcmpl-test1",
        1_700_000_000,
        "gemini-web",
        "Hello! How can I help you today?",
        "",
        "stop",
        "hello",
    );
    assert_eq!(resp_no_reason["object"], "chat.completion");
    assert_eq!(resp_no_reason["choices"][0]["message"]["role"], "assistant");
    assert_eq!(
        resp_no_reason["choices"][0]["message"]["content"],
        "Hello! How can I help you today?"
    );
    assert!(resp_no_reason["choices"][0]["message"]
        .as_object()
        .unwrap()
        .get("reasoning_content")
        .is_none());
    let pt = resp_no_reason["usage"]["prompt_tokens"].as_u64().unwrap();
    let ct = resp_no_reason["usage"]["completion_tokens"]
        .as_u64()
        .unwrap();
    assert!(pt > 0 && ct > 0);
    assert_eq!(resp_no_reason["usage"]["total_tokens"], pt + ct);

    let resp_reason = build_chat_completion_response(
        "chatcmpl-test2",
        1_700_000_000,
        "gemini-web",
        "4",
        "2 plus 2 equals 4",
        "stop",
        "2+2?",
    );
    assert_eq!(
        resp_reason["choices"][0]["message"]["reasoning_content"],
        "2 plus 2 equals 4"
    );

    let chunk = build_chat_completion_chunk(
        "chatcmpl-c1",
        1_700_000_000,
        "gemini-web",
        json!({ "content": "Hi" }),
        None,
    );
    assert_eq!(format_sse_event(&chunk), format!("data: {chunk}\n\n"));
    assert_eq!(SSE_DONE, "data: [DONE]\n\n");

    let leaky = GeminiError::new(
        GeminiErrorCode::AuthExpired,
        "Auth failed with Cookie: __Secure-1PSID=SECRET123; at=ABC1234567890123456789012345:1734567890123\n    at secretStack (/app/src/secret.rs:99:1)",
    );
    let (status, err_body) = format_gemini_error(&leaky);
    assert_eq!(status.as_u16(), 401);
    assert_eq!(err_body["error"]["type"], "authentication_error");
    assert_eq!(err_body["error"]["code"], "auth_expired");
    let msg = err_body["error"]["message"].as_str().unwrap();
    assert!(!msg.contains("SECRET123"), "leaked cookie: {msg}");
    assert!(
        !msg.contains("ABC1234567890123456789012345"),
        "leaked token: {msg}"
    );
    assert!(!msg.contains("secretStack"), "leaked stack: {msg}");

    let (status_bearer, bearer_body) = format_openai_error(
        401,
        "Failed with Bearer sk-top-secret-999",
        "authentication_error",
        None,
        Some("invalid_api_key"),
    );
    assert_eq!(status_bearer.as_u16(), 401);
    assert!(!bearer_body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("sk-top-secret-999"));
}

// ============================================================================
// 4. OpenAI HTTP server
// ============================================================================

#[tokio::test]
async fn server_handles_options_cors_health_models_and_404_routes() {
    let mock = MockBackend::new(false, |_| {
        Box::pin(async { Ok(Box::pin(stream::empty()) as GeminiEventStream) })
    });
    let mut cfg = test_config();
    cfg.authuser = 1;
    cfg.har_sanitized = true;

    let srv = spawn_server(mock, cfg).await.unwrap();
    let http = reqwest::Client::new();

    // OPTIONS * (without Origin header!) -> 204 + CORS headers
    let opt = http
        .request(
            reqwest::Method::OPTIONS,
            format!("{}/v1/chat/completions", srv.url),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(opt.status(), 204);
    assert_eq!(opt.headers().get("access-control-allow-origin").unwrap(), "*");
    assert_eq!(
        opt.headers().get("access-control-allow-headers").unwrap(),
        "Authorization, Content-Type"
    );
    assert_eq!(
        opt.headers().get("access-control-allow-methods").unwrap(),
        "GET, POST, OPTIONS"
    );

    // GET /health
    let health = http
        .get(format!("{}/health", srv.url))
        .send()
        .await
        .unwrap();
    assert_eq!(health.status(), 200);
    assert_eq!(
        health.json::<Value>().await.unwrap(),
        json!({
            "status": "ok",
            "authenticated": false,
            "authuser": 1,
            "har_sanitized": true
        })
    );

    // GET /v1/models
    let models = http
        .get(format!("{}/v1/models", srv.url))
        .send()
        .await
        .unwrap();
    assert_eq!(models.status(), 200);
    let models_body: Value = models.json().await.unwrap();
    assert_eq!(models_body["object"], "list");
    assert!(models_body["data"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["id"] == "56fdd199312815e2"));

    // GET /v1/models/:id
    let one = http
        .get(format!("{}/v1/models/gemini-web", srv.url))
        .send()
        .await
        .unwrap();
    assert_eq!(one.status(), 200);
    let one_body: Value = one.json().await.unwrap();
    assert_eq!(one_body["id"], "gemini-web");
    assert_eq!(one_body["object"], "model");

    // GET /v1/models/:unknown -> 404
    let missing_model = http
        .get(format!("{}/v1/models/not-a-model", srv.url))
        .send()
        .await
        .unwrap();
    assert_eq!(missing_model.status(), 404);
    assert_eq!(
        missing_model.json::<Value>().await.unwrap()["error"]["code"],
        "model_not_found"
    );

    // Unknown route -> 404
    let unknown = http
        .get(format!("{}/v1/does-not-exist", srv.url))
        .send()
        .await
        .unwrap();
    assert_eq!(unknown.status(), 404);
    assert_eq!(
        unknown.json::<Value>().await.unwrap()["error"]["code"],
        "not_found"
    );

    srv.shutdown().await;
}

#[tokio::test]
async fn server_handles_non_streaming_chat_verbatim_and_multi_turn_keys() {
    let recorded = Arc::new(Mutex::new(Vec::<StreamGenerateParams>::new()));
    let recorded_clone = recorded.clone();

    let mock = MockBackend::new(true, move |params| {
        let recorded_clone = recorded_clone.clone();
        Box::pin(async move {
            let prompt = params.prompt.clone();
            recorded_clone.lock().unwrap().push(params);
            let items = if prompt == "hello" {
                vec![
                    delta_event(Some("Hello! "), None),
                    delta_event(Some("How can I help you today?"), None),
                    done_event("Hello! How can I help you today?", ""),
                ]
            } else {
                vec![
                    delta_event(None, Some("Thinking...")),
                    delta_event(Some("You said hello earlier."), None),
                    done_event("You said hello earlier.", "Thinking..."),
                ]
            };
            Ok(Box::pin(stream::iter(items)) as GeminiEventStream)
        })
    });

    let srv = spawn_server(mock, test_config()).await.unwrap();
    let http = reqwest::Client::new();

    // Turn 1: exact verbatim "hello"
    let res1 = http
        .post(format!("{}/v1/chat/completions", srv.url))
        .json(&json!({
            "model": "56fdd199312815e2",
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(res1.status(), 200);
    let body1: Value = res1.json().await.unwrap();
    assert_eq!(body1["object"], "chat.completion");
    assert_eq!(body1["model"], "56fdd199312815e2");
    assert_eq!(body1["choices"][0]["message"]["role"], "assistant");
    assert_eq!(
        body1["choices"][0]["message"]["content"],
        "Hello! How can I help you today?"
    );
    assert!(body1["choices"][0]["message"]
        .as_object()
        .unwrap()
        .get("reasoning_content")
        .is_none());
    assert_eq!(body1["choices"][0]["finish_reason"], "stop");

    // Turn 2: multi-turn continuation
    let res2 = http
        .post(format!("{}/v1/chat/completions", srv.url))
        .json(&json!({
            "model": "gemini-helium",
            "messages": [
                { "role": "user", "content": "hello" },
                { "role": "assistant", "content": "Hello! How can I help you today?" },
                { "role": "user", "content": "What did I say?" }
            ],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(res2.status(), 200);
    let body2: Value = res2.json().await.unwrap();
    assert_eq!(body2["model"], "gemini-helium");
    assert_eq!(
        body2["choices"][0]["message"]["content"],
        "You said hello earlier."
    );
    assert_eq!(
        body2["choices"][0]["message"]["reasoning_content"],
        "Thinking..."
    );

    {
        let calls = recorded.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].prompt, "hello");
        assert_eq!(calls[0].fallback_prompt.as_deref(), Some("hello"));
        assert_eq!(calls[0].model_id.as_deref(), Some("56fdd199312815e2"));
        assert_eq!(calls[0].prefix_key, None);
        assert!(calls[0].next_key.is_some());

        assert_eq!(calls[1].prompt, "What did I say?");
        assert_eq!(calls[1].prefix_key, calls[0].next_key);
        assert!(calls[1]
            .fallback_prompt
            .as_deref()
            .unwrap()
            .contains("User: hello"));
    }

    srv.shutdown().await;
}

#[tokio::test]
async fn server_streams_sse_chunks_with_role_reasoning_content_finish_and_done() {
    let mock = MockBackend::new(true, |_| {
        Box::pin(async {
            let items = vec![
                delta_event(None, Some("Step 1. ")),
                delta_event(Some("Hello! "), None),
                delta_event(Some("How can I help you today?"), None),
                done_event("Hello! How can I help you today?", "Step 1. "),
            ];
            Ok(Box::pin(stream::iter(items)) as GeminiEventStream)
        })
    });

    let srv = spawn_server(mock, test_config()).await.unwrap();
    let http = reqwest::Client::new();

    let res = http
        .post(format!("{}/v1/chat/completions", srv.url))
        .json(&json!({
            "model": "gemini-web",
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": true
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(res.status(), 200);
    assert_eq!(
        res.headers().get("content-type").unwrap(),
        "text/event-stream; charset=utf-8"
    );
    assert_eq!(res.headers().get("access-control-allow-origin").unwrap(), "*");

    let raw = res.text().await.unwrap();
    let (events, saw_done) = parse_sse_body(&raw);
    assert!(saw_done);
    assert_eq!(events.len(), 5);
    assert_eq!(events[0]["object"], "chat.completion.chunk");
    assert_eq!(
        events[0]["choices"][0]["delta"],
        json!({ "role": "assistant", "content": "" })
    );
    assert!(events[0]["choices"][0]["finish_reason"].is_null());

    assert_eq!(
        events[1]["choices"][0]["delta"],
        json!({ "reasoning_content": "Step 1. " })
    );
    assert_eq!(
        events[2]["choices"][0]["delta"],
        json!({ "content": "Hello! " })
    );
    assert_eq!(
        events[3]["choices"][0]["delta"],
        json!({ "content": "How can I help you today?" })
    );
    assert_eq!(events[4]["choices"][0]["delta"], json!({}));
    assert_eq!(events[4]["choices"][0]["finish_reason"], "stop");

    let assembled: String = events
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(assembled, "Hello! How can I help you today?");

    srv.shutdown().await;
}

#[tokio::test]
async fn server_propagates_client_disconnect_via_cancellation_token() {
    let captured_token = Arc::new(Mutex::new(None::<CancellationToken>));
    let token_slot = captured_token.clone();

    let mock = MockBackend::new(true, move |params| {
        let token_slot = token_slot.clone();
        Box::pin(async move {
            let cancel = params.cancel.expect("cancel token passed to backend");
            *token_slot.lock().unwrap() = Some(cancel.clone());

            let st = stream::unfold(0u8, move |step| {
                let cancel = cancel.clone();
                async move {
                    if step == 0 {
                        Some((delta_event(Some("first-chunk "), None), 1))
                    } else {
                        tokio::select! {
                            _ = cancel.cancelled() => None,
                            _ = tokio::time::sleep(Duration::from_millis(50)) => {
                                Some((delta_event(Some("tick "), None), step.saturating_add(1)))
                            }
                        }
                    }
                }
            });
            Ok(Box::pin(st) as GeminiEventStream)
        })
    });

    let srv = spawn_server(mock, test_config()).await.unwrap();

    // Use a raw TCP connection so dropping it immediately closes the socket mid-SSE.
    let mut tcp = TcpStream::connect(srv.addr).await.unwrap();
    let payload = json!({
        "model": "gemini-web",
        "messages": [{ "role": "user", "content": "long stream" }],
        "stream": true
    })
    .to_string();
    let raw_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        payload.len(),
        payload
    );
    tcp.write_all(raw_req.as_bytes()).await.unwrap();

    let mut buf = vec![0u8; 4096];
    let n = tcp.read(&mut buf).await.unwrap();
    assert!(n > 0);
    // Drop TCP socket mid-stream to simulate client disconnect.
    drop(tcp);

    let cancel = captured_token
        .lock()
        .unwrap()
        .clone()
        .expect("token captured");

    let cancelled = tokio::time::timeout(Duration::from_secs(2), cancel.cancelled()).await;
    assert!(
        cancelled.is_ok() && cancel.is_cancelled(),
        "expected CancellationToken to fire after client disconnect"
    );

    srv.shutdown().await;
}

#[tokio::test]
async fn server_enforces_bearer_api_key_on_v1_while_allowing_health_and_options() {
    let mock = MockBackend::new(true, |_| {
        Box::pin(async {
            Ok(Box::pin(stream::iter(vec![done_event("ok", "")])) as GeminiEventStream)
        })
    });

    let mut cfg = test_config();
    cfg.api_key = Some("sk-test-secret-123".to_string());

    let srv = spawn_server(mock, cfg).await.unwrap();
    let http = reqwest::Client::new();

    assert_eq!(
        http.get(format!("{}/health", srv.url))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        http.request(reqwest::Method::OPTIONS, format!("{}/v1/models", srv.url))
            .send()
            .await
            .unwrap()
            .status(),
        204
    );

    let no_key = http
        .get(format!("{}/v1/models", srv.url))
        .send()
        .await
        .unwrap();
    assert_eq!(no_key.status(), 401);
    assert_eq!(
        no_key.json::<Value>().await.unwrap()["error"]["code"],
        "invalid_api_key"
    );

    let bad_key = http
        .get(format!("{}/v1/models", srv.url))
        .header("Authorization", "Bearer wrong-key")
        .send()
        .await
        .unwrap();
    assert_eq!(bad_key.status(), 401);

    let ok_models = http
        .get(format!("{}/v1/models", srv.url))
        .header("Authorization", "Bearer sk-test-secret-123")
        .send()
        .await
        .unwrap();
    assert_eq!(ok_models.status(), 200);

    let ok_chat = http
        .post(format!("{}/v1/chat/completions", srv.url))
        .header("Authorization", "Bearer sk-test-secret-123")
        .json(&json!({
            "model": "gemini-web",
            "messages": [{ "role": "user", "content": "hi" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(ok_chat.status(), 200);

    srv.shutdown().await;
}

#[tokio::test]
async fn server_returns_401_for_pre_stream_auth_error_400_for_bad_json_and_413_for_oversized_body() {
    let mock = MockBackend::new(false, |_| {
        Box::pin(async {
            Err(GeminiError::new(
                GeminiErrorCode::AuthMissing,
                "Missing cookies __Secure-1PSID=leak",
            ))
        })
    });

    let srv = spawn_server_with_max_body_bytes(mock, test_config(), 1024)
        .await
        .unwrap();
    let http = reqwest::Client::new();

    // Pre-stream auth error with stream: true must still return HTTP 401 JSON (not 200 SSE)
    let auth_err = http
        .post(format!("{}/v1/chat/completions", srv.url))
        .json(&json!({
            "model": "gemini-web",
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(auth_err.status(), 401);
    let err_body: Value = auth_err.json().await.unwrap();
    assert_eq!(err_body["error"]["code"], "auth_missing");
    assert!(!err_body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("leak"));

    // Invalid JSON -> 400
    let bad_json = http
        .post(format!("{}/v1/chat/completions", srv.url))
        .header("Content-Type", "application/json")
        .body("{not-valid-json")
        .send()
        .await
        .unwrap();
    assert_eq!(bad_json.status(), 400);
    assert_eq!(
        bad_json.json::<Value>().await.unwrap()["error"]["code"],
        "invalid_json"
    );

    // Oversized body -> 413
    let big_body = json!({
        "model": "gemini-web",
        "messages": [{ "role": "user", "content": "x".repeat(2048) }]
    })
    .to_string();
    let big_res = http
        .post(format!("{}/v1/chat/completions", srv.url))
        .header("Content-Type", "application/json")
        .body(big_body)
        .send()
        .await
        .unwrap();
    assert_eq!(big_res.status(), 413);
    assert_eq!(
        big_res.json::<Value>().await.unwrap()["error"]["code"],
        "request_too_large"
    );

    srv.shutdown().await;
}

#[tokio::test]
async fn server_handles_stop_sequences_short_delta_regression_mid_stream_error_strict_404_and_405() {
    let mode = Arc::new(Mutex::new("normal".to_string()));
    let mode_clone = mode.clone();

    let mock = MockBackend::new(true, move |_| {
        let current = mode_clone.lock().unwrap().clone();
        Box::pin(async move {
            let items: Vec<Result<GeminiEvent, GeminiError>> = match current.as_str() {
                "mid_error" => vec![
                    delta_event(Some("partial "), None),
                    Err(GeminiError::new(
                        GeminiErrorCode::UpstreamError,
                        "Upstream broke with at=SECRET_TOKEN_VALUE_1234567890:1700000000000",
                    )),
                ],
                "done_only" => vec![done_event("single shot", "")],
                "short_delta" => vec![
                    delta_event(Some("Hello"), None),
                    done_event("Hello", ""),
                ],
                "utf8_stop" => vec![
                    delta_event(Some("Hi 😀🔥 "), None),
                    delta_event(Some("STOP"), None),
                    delta_event(Some("_HERE tail"), None),
                    done_event("Hi 😀🔥 STOP_HERE tail", ""),
                ],
                _ => vec![
                    delta_event(Some("Hello, "), None),
                    delta_event(Some("STOP"), None),
                    delta_event(Some("_HERE ignored tail"), None),
                    done_event("Hello, STOP_HERE ignored tail", ""),
                ],
            };
            Ok(Box::pin(stream::iter(items)) as GeminiEventStream)
        })
    });

    let mut cfg = test_config();
    cfg.strict_models = true;
    let srv = spawn_server(mock, cfg).await.unwrap();
    let http = reqwest::Client::new();

    // Non-streaming stop sequence
    let stop_json = http
        .post(format!("{}/v1/chat/completions", srv.url))
        .json(&json!({
            "model": "gemini-web",
            "messages": [{ "role": "user", "content": "test" }],
            "stop": ["STOP_HERE"],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(stop_json.status(), 200);
    assert_eq!(
        stop_json.json::<Value>().await.unwrap()["choices"][0]["message"]["content"],
        "Hello, "
    );

    // Streaming stop sequence split across deltas ('STOP' + '_HERE')
    let stop_sse = http
        .post(format!("{}/v1/chat/completions", srv.url))
        .json(&json!({
            "model": "gemini-web",
            "messages": [{ "role": "user", "content": "test" }],
            "stop": ["STOP_HERE"],
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(stop_sse.status(), 200);
    let (events, saw_done) = parse_sse_body(&stop_sse.text().await.unwrap());
    assert!(saw_done);
    let assembled: String = events
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(assembled, "Hello, ");

    // UTF-8 multi-byte emoji safety under stop-sequence window buffering
    *mode.lock().unwrap() = "utf8_stop".to_string();
    let utf8_sse = http
        .post(format!("{}/v1/chat/completions", srv.url))
        .json(&json!({
            "model": "gemini-web",
            "messages": [{ "role": "user", "content": "test" }],
            "stop": ["STOP_HERE"],
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(utf8_sse.status(), 200);
    let (utf8_events, utf8_done) = parse_sse_body(&utf8_sse.text().await.unwrap());
    assert!(utf8_done);
    let utf8_text: String = utf8_events
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(utf8_text, "Hi 😀🔥 ");

    // Regression #11.1: short delta buffered under longer stop sequence MUST NOT double
    *mode.lock().unwrap() = "short_delta".to_string();
    let short_sse = http
        .post(format!("{}/v1/chat/completions", srv.url))
        .json(&json!({
            "model": "gemini-web",
            "messages": [{ "role": "user", "content": "test" }],
            "stop": ["STOP_HERE"],
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(short_sse.status(), 200);
    let (short_events, short_done) = parse_sse_body(&short_sse.text().await.unwrap());
    assert!(short_done);
    let short_text: String = short_events
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(short_text, "Hello");

    // Regression #11.3: empty trailing user message returns HTTP 400 invalid_request_error
    let empty_trail = http
        .post(format!("{}/v1/chat/completions", srv.url))
        .json(&json!({
            "model": "gemini-web",
            "messages": [
                { "role": "user", "content": "hi" },
                { "role": "assistant", "content": "hello" },
                { "role": "user", "content": "" }
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(empty_trail.status(), 400);
    let empty_body: Value = empty_trail.json().await.unwrap();
    assert_eq!(empty_body["error"]["type"], "invalid_request_error");
    assert_eq!(empty_body["error"]["param"], "messages");

    // Single 'done' event without prior deltas still streams content
    *mode.lock().unwrap() = "done_only".to_string();
    let done_only = http
        .post(format!("{}/v1/chat/completions", srv.url))
        .json(&json!({
            "model": "gemini-web",
            "messages": [{ "role": "user", "content": "test" }],
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    let (done_events, done_saw) = parse_sse_body(&done_only.text().await.unwrap());
    assert!(done_saw);
    let done_text: String = done_events
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(done_text, "single shot");

    // Mid-stream SSE error emits redacted error event + [DONE]
    *mode.lock().unwrap() = "mid_error".to_string();
    let mid_err = http
        .post(format!("{}/v1/chat/completions", srv.url))
        .json(&json!({
            "model": "gemini-web",
            "messages": [{ "role": "user", "content": "test" }],
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(mid_err.status(), 200);
    let mid_raw = mid_err.text().await.unwrap();
    assert!(!mid_raw.contains("SECRET_TOKEN_VALUE"));
    let (mid_events, mid_done) = parse_sse_body(&mid_raw);
    assert!(mid_done);
    assert!(mid_events
        .iter()
        .any(|e| e["error"]["code"] == "upstream_error"));

    // strictModels 404 on unknown model
    *mode.lock().unwrap() = "normal".to_string();
    let strict_res = http
        .post(format!("{}/v1/chat/completions", srv.url))
        .json(&json!({
            "model": "unknown-model",
            "messages": [{ "role": "user", "content": "test" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(strict_res.status(), 404);
    assert_eq!(
        strict_res.json::<Value>().await.unwrap()["error"]["code"],
        "model_not_found"
    );

    // 405 Method Not Allowed on GET /v1/chat/completions
    let method_res = http
        .get(format!("{}/v1/chat/completions", srv.url))
        .send()
        .await
        .unwrap();
    assert_eq!(method_res.status(), 405);
    assert_eq!(
        method_res.json::<Value>().await.unwrap()["error"]["code"],
        "method_not_allowed"
    );

    srv.shutdown().await;
}

// ============================================================================
// 5. Startup summary redaction & hints
// ============================================================================

#[test]
fn startup_summary_never_leaks_secrets_and_prints_sanitized_har_hints() {
    let cfg = Config {
        host: "127.0.0.1".to_string(),
        port: 3000,
        authuser: 1,
        api_key: Some("super-secret-api-key".to_string()),
        cookie_header: Some("__Secure-1PSID=super-secret-cookie".to_string()),
        cookie_source: None,
        har_sanitized: true,
        ..Config::default()
    };
    let addr: SocketAddr = "127.0.0.1:3000".parse().unwrap();
    let summary = format_startup_summary(&cfg, addr, false);

    assert!(summary.contains("/u/1/app"));
    assert!(summary.contains("0 cookies"));
    assert!(summary.contains("API key auth: enabled"));
    assert!(!summary.contains("super-secret-api-key"));
    assert!(!summary.contains("super-secret-cookie"));
}
