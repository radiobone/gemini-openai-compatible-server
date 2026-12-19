use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Cursor, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::stream;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use gemini_openai_compatible_server::auth::{
    apply_auth_flag_with_reader, needs_more_interactive_lines, read_interactive_from_buf_read,
};
use gemini_openai_compatible_server::config::{
    format_dot_env_value, load_config_from, parse_cookie_input, parse_dot_env,
    resolve_cookie_input, save_cookie_to_env_file, upsert_dot_env_var, Config, LoadConfigOverrides,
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

// ============================================================================
// 6. --auth cookie parsing, .env persistence, interactive input & CLI E2E
// ============================================================================

#[test]
fn parse_cookie_input_accepts_common_formats_and_rejects_invalid_without_leaking() {
    // Raw Cookie header
    let raw = parse_cookie_input("__Secure-1PSID=sid_val; __Secure-1PSIDTS=ts_val").unwrap();
    assert_eq!(
        raw.cookie_header,
        "__Secure-1PSID=sid_val; __Secure-1PSIDTS=ts_val"
    );
    assert_eq!(raw.cookie_count, 2);
    assert!(raw.has_secure_1psid);
    assert!(!raw.wrapped_bare_value);
    assert!(!format!("{raw:?}").contains("sid_val"));

    // Cookie: header prefix + matching outer quotes + bracketed paste markers
    let prefixed = parse_cookie_input(
        "\x1b[200~\"Cookie: __Secure-1PSID=sid_q; __Secure-1PSIDCC=cc_q\"\x1b[201~",
    )
    .unwrap();
    assert_eq!(
        prefixed.cookie_header,
        "__Secure-1PSID=sid_q; __Secure-1PSIDCC=cc_q"
    );
    assert_eq!(prefixed.cookie_count, 2);

    // .env line copy-paste (GEMINI_COOKIE=... and export GEMINI_COOKIE=...)
    let from_env_line =
        parse_cookie_input(r#"export GEMINI_COOKIE="__Secure-1PSID=env_sid; NID=nid_val""#)
            .unwrap();
    assert_eq!(
        from_env_line.cookie_header,
        "__Secure-1PSID=env_sid; NID=nid_val"
    );

    // Chrome DevTools "Copy as cURL (bash)" with -b, line continuations, and ANSI-C / escaped quotes
    let curl_bash = r#"curl 'https://gemini.google.com/u/1/app' \
  -H 'accept: text/html' \
  -b $'__Secure-1PSID=curl_sid; __Secure-1PSIDTS=curl_ts; QUOTED=a\'b' \
  -H 'user-agent: Mozilla/5.0'"#;
    let from_curl_b = parse_cookie_input(curl_bash).unwrap();
    assert_eq!(
        from_curl_b.cookie_header,
        "__Secure-1PSID=curl_sid; __Secure-1PSIDTS=curl_ts; QUOTED=a'b"
    );
    assert_eq!(from_curl_b.cookie_count, 3);
    assert!(from_curl_b.has_secure_1psid);

    // Firefox / older Chrome "Copy as cURL" with -H 'Cookie: ...'
    let curl_header = r#"curl 'https://gemini.google.com/app' \
  -H 'Cookie: __Secure-1PSID=hdr_sid; __Secure-1PSIDTS=hdr_ts'"#;
    let from_curl_h = parse_cookie_input(curl_header).unwrap();
    assert_eq!(
        from_curl_h.cookie_header,
        "__Secure-1PSID=hdr_sid; __Secure-1PSIDTS=hdr_ts"
    );

    // Windows Chrome "Copy as cURL (cmd)" with ^ continuations and ^" quotes
    let curl_cmd = "curl ^\"https://gemini.google.com/app^\" ^\r\n  -H ^\"cookie: __Secure-1PSID=win_sid; __Secure-1PSIDTS=win_ts^\"";
    let from_curl_cmd = parse_cookie_input(curl_cmd).unwrap();
    assert_eq!(
        from_curl_cmd.cookie_header,
        "__Secure-1PSID=win_sid; __Secure-1PSIDTS=win_ts"
    );

    // cURL command missing cookies returns clear error
    let curl_err = parse_cookie_input("curl 'https://gemini.google.com/app' -H 'accept: */*'")
        .unwrap_err();
    assert!(curl_err.contains("No Cookie header"));

    // JSON cookie array export (filters non-Google domains)
    let json_arr = json!([
        { "name": "__Secure-1PSID", "value": "j1", "domain": ".google.com" },
        { "name": "__Secure-1PSIDTS", "value": "j2", "domain": "gemini.google.com" },
        { "name": "other", "value": "skip", "domain": "example.com" }
    ])
    .to_string();
    let from_json = parse_cookie_input(&json_arr).unwrap();
    assert_eq!(
        from_json.cookie_header,
        "__Secure-1PSID=j1; __Secure-1PSIDTS=j2"
    );

    // Netscape cookies.txt
    let netscape = "# Netscape HTTP Cookie File\n\
#HttpOnly_.google.com\tTRUE\t/\tTRUE\t1900000000\t__Secure-1PSID\tns1\n\
gemini.google.com\tFALSE\t/\tTRUE\t1900000000\t__Secure-1PSIDTS\tns2\n\
example.com\tFALSE\t/\tFALSE\t1900000000\tignore\tno\n";
    let from_netscape = parse_cookie_input(netscape).unwrap();
    assert_eq!(
        from_netscape.cookie_header,
        "__Secure-1PSID=ns1; __Secure-1PSIDTS=ns2"
    );

    // Tab-separated DevTools Application -> Cookies rows (with header & domain filtering)
    let tsv = "Name\tValue\tDomain\tPath\n\
__Secure-1PSID\ttsv_sid\t.google.com\t/\n\
__Secure-1PSIDTS\ttsv_ts\t.google.com\t/\n\
unrelated\tbad\texample.com\t/\n";
    let from_tsv = parse_cookie_input(tsv).unwrap();
    assert_eq!(
        from_tsv.cookie_header,
        "__Secure-1PSID=tsv_sid; __Secure-1PSIDTS=tsv_ts"
    );

    // Bare __Secure-1PSID value (no '=') wraps automatically
    let bare = parse_cookie_input("g.a000bare_token_value.123").unwrap();
    assert_eq!(
        bare.cookie_header,
        "__Secure-1PSID=g.a000bare_token_value.123"
    );
    assert_eq!(bare.cookie_count, 1);
    assert!(bare.has_secure_1psid);
    assert!(bare.wrapped_bare_value);

    // Reject empty, empty-valued pairs, multi-word garbage, and non-ASCII secrets without leaking values
    assert!(parse_cookie_input("   \n\t ").is_err());
    assert!(parse_cookie_input("__Secure-1PSID=").is_err());
    assert!(parse_cookie_input("not a valid cookie at all").is_err());
    let non_ascii_err = parse_cookie_input("__Secure-1PSID=SECRET_🚀_VAL").unwrap_err();
    assert!(!non_ascii_err.contains("SECRET_"));
}

#[test]
fn resolve_cookie_input_loads_at_file_existing_file_and_har() {
    let tmp = TempDir::new("auth-file-input");
    let cookie_file = tmp.path.join("my-cookies.txt");
    fs::write(&cookie_file, "__Secure-1PSID=file_sid; __Secure-1PSIDTS=file_ts\n").unwrap();

    let via_at = resolve_cookie_input("@my-cookies.txt", &tmp.path).unwrap();
    assert_eq!(
        via_at.cookie_header,
        "__Secure-1PSID=file_sid; __Secure-1PSIDTS=file_ts"
    );

    let via_path = resolve_cookie_input("my-cookies.txt", &tmp.path).unwrap();
    assert_eq!(
        via_path.cookie_header,
        "__Secure-1PSID=file_sid; __Secure-1PSIDTS=file_ts"
    );

    let har_path = tmp.path.join("session.har");
    fs::write(
        &har_path,
        json!({
            "log": {
                "version": "1.2",
                "entries": [{
                    "startedDateTime": "2026-12-19T04:21:59.926Z",
                    "request": {
                        "method": "GET",
                        "url": "https://gemini.google.com/app",
                        "headers": [{ "name": "cookie", "value": "__Secure-1PSID=har_sid" }],
                        "cookies": []
                    },
                    "response": { "status": 200, "headers": [], "content": { "text": "" } }
                }]
            }
        })
        .to_string(),
    )
    .unwrap();
    let via_har = resolve_cookie_input("session.har", &tmp.path).unwrap();
    assert_eq!(via_har.cookie_header, "__Secure-1PSID=har_sid");
}

#[test]
fn dot_env_upsert_and_save_preserve_comments_round_trip_and_set_permissions() {
    // Lossless round-trip for tricky special characters
    let tricky = r#"__Secure-1PSID=a"b'c\d # not comment; __Secure-1PSIDTS=e$f=g"#;
    let formatted = format_dot_env_value(tricky);
    let parsed = parse_dot_env(&format!("GEMINI_COOKIE={formatted}\n"));
    assert_eq!(parsed.get("GEMINI_COOKIE").map(String::as_str), Some(tricky));

    // Upsert preserves comments, other keys, CRLF, BOM, and export prefix while deduplicating
    let existing = "\u{FEFF}# Keep me\r\nHOST=127.0.0.1\r\nexport GEMINI_COOKIE=old1\r\nPORT=3000\r\nGEMINI_COOKIE=old2\r\n";
    let updated = upsert_dot_env_var(Some(existing), "GEMINI_COOKIE", "__Secure-1PSID=new_val");
    assert!(updated.starts_with('\u{FEFF}'));
    assert!(updated.contains("# Keep me\r\nHOST=127.0.0.1\r\n"));
    assert!(updated.contains("export GEMINI_COOKIE=\"__Secure-1PSID=new_val\"\r\n"));
    assert!(updated.contains("PORT=3000\r\n"));
    assert!(!updated.contains("old1"));
    assert!(!updated.contains("old2"));
    assert_eq!(
        parse_dot_env(&updated)
            .get("GEMINI_COOKIE")
            .map(String::as_str),
        Some("__Secure-1PSID=new_val")
    );

    // Appends when absent or only commented out
    let commented_only = "# GEMINI_COOKIE=commented\nPORT=4000\n";
    let appended = upsert_dot_env_var(Some(commented_only), "GEMINI_COOKIE", "__Secure-1PSID=app");
    assert!(appended.contains("# GEMINI_COOKIE=commented\n"));
    assert_eq!(
        parse_dot_env(&appended)
            .get("GEMINI_COOKIE")
            .map(String::as_str),
        Some("__Secure-1PSID=app")
    );

    // save_cookie_to_env_file creates parent dirs and sets 0600 on Unix
    let tmp = TempDir::new("auth-save-env");
    let nested_env = tmp.path.join("nested").join("custom.env");
    save_cookie_to_env_file(&nested_env, "__Secure-1PSID=saved_sid").unwrap();
    let content = fs::read_to_string(&nested_env).unwrap();
    assert_eq!(
        parse_dot_env(&content)
            .get("GEMINI_COOKIE")
            .map(String::as_str),
        Some("__Secure-1PSID=saved_sid")
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&nested_env).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "newly created .env should have 0600 permissions");
    }

    // Updating existing .env copied from .env.example updates GEMINI_COOKIE in-place
    let example = fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(".env.example"),
    )
    .unwrap();
    let dot_env = tmp.path.join(".env");
    fs::write(&dot_env, &example).unwrap();
    save_cookie_to_env_file(&dot_env, "__Secure-1PSID=ex_sid; __Secure-1PSIDTS=ex_ts").unwrap();
    let loaded = load_config_from(LoadConfigOverrides::default(), &BTreeMap::new(), &tmp.path)
        .expect("load updated .env");
    assert_eq!(
        loaded.cookie_header.as_deref(),
        Some("__Secure-1PSID=ex_sid; __Secure-1PSIDTS=ex_ts")
    );
    assert_eq!(loaded.cookie_source.as_deref(), Some("env"));
}

#[test]
fn load_config_cli_cookie_override_beats_env_and_dotenv() {
    let tmp = TempDir::new("cfg-cli-cookie");
    fs::write(tmp.path.join(".env"), "GEMINI_COOKIE=__Secure-1PSID=from_dotenv\n").unwrap();

    let cfg = load_config_from(
        LoadConfigOverrides {
            cookie: Some("__Secure-1PSID=from_cli; __Secure-1PSIDTS=cli_ts".to_string()),
            ..Default::default()
        },
        &env_map(&[("GEMINI_COOKIE", "__Secure-1PSID=from_env")]),
        &tmp.path,
    )
    .unwrap();
    assert_eq!(
        cfg.cookie_header.as_deref(),
        Some("__Secure-1PSID=from_cli; __Secure-1PSIDTS=cli_ts")
    );
    assert_eq!(cfg.cookie_source.as_deref(), Some("cli"));
}

#[test]
fn interactive_auth_multiline_reader_and_apply_flag_with_reader() {
    // Single-line Cookie header finishes on line 1
    assert!(!needs_more_interactive_lines("__Secure-1PSID=a\n"));
    let mut single = Cursor::new("__Secure-1PSID=a\nignored_next_line\n");
    assert_eq!(
        read_interactive_from_buf_read(&mut single).unwrap(),
        "__Secure-1PSID=a\n"
    );

    // Multi-line cURL continues across trailing '\'
    let curl_input = "curl 'https://gemini.google.com/app' \\\n  -b '__Secure-1PSID=c1'\nignored\n";
    let mut curl_reader = Cursor::new(curl_input);
    let read_curl = read_interactive_from_buf_read(&mut curl_reader).unwrap();
    assert!(read_curl.contains("__Secure-1PSID=c1"));
    assert!(!read_curl.contains("ignored"));

    // Multi-line JSON continues until valid JSON closes
    let json_input = "[\n  {\"name\": \"__Secure-1PSID\", \"value\": \"j1\"}\n]\nignored\n";
    let mut json_reader = Cursor::new(json_input);
    let read_json = read_interactive_from_buf_read(&mut json_reader).unwrap();
    assert!(read_json.contains("\"j1\""));
    assert!(!read_json.contains("ignored"));

    // Empty second line terminates even malformed JSON so the user is never trapped
    assert!(!needs_more_interactive_lines("{broken\n\n"));

    // apply_auth_flag_with_reader saves to custom --env-file and formats secret-free summary
    let tmp = TempDir::new("auth-apply");
    let mut stdin_mock = Cursor::new("Cookie: __Secure-1PSID=secret_psid; __Secure-1PSIDTS=secret_ts\n");
    let saved = apply_auth_flag_with_reader(
        None,
        Some(PathBuf::from("my.env").as_path()),
        &tmp.path,
        &mut stdin_mock,
    )
    .unwrap();
    assert_eq!(saved.cookie_count, 2);
    assert!(saved.has_secure_1psid);
    assert!(!format!("{saved:?}").contains("secret_psid"));

    let summary = saved.format_summary_lines(&tmp.path).join("\n");
    assert!(summary.contains("Saved Gemini cookie to my.env (2 cookies)"));
    assert!(!summary.contains("secret_psid"));
    assert!(!summary.contains("secret_ts"));

    // Bare value summary includes helpful note; missing __Secure-1PSID includes warning
    let mut empty = Cursor::new("");
    let bare_saved = apply_auth_flag_with_reader(
        Some("g.a000bare_secret"),
        None,
        &tmp.path,
        &mut empty,
    )
    .unwrap();
    let bare_summary = bare_saved.format_summary_lines(&tmp.path).join("\n");
    assert!(bare_summary.contains("1 cookie"));
    assert!(bare_summary.contains("Wrapped bare value"));
    assert!(!bare_summary.contains("g.a000bare_secret"));

    let non_psid = apply_auth_flag_with_reader(
        Some("NID=only_nid"),
        None,
        &tmp.path,
        &mut empty,
    )
    .unwrap();
    let warn_summary = non_psid.format_summary_lines(&tmp.path).join("\n");
    assert!(warn_summary.contains("Warning"));
    assert!(!warn_summary.contains("only_nid"));
}

#[tokio::test]
async fn server_binary_auth_flag_saves_to_dotenv_and_persists_across_restarts() {
    let bin = env!("CARGO_BIN_EXE_gemini-openai-compatible-server");
    let tmp = TempDir::new("bin-auth-e2e");

    // 1. Start binary with inline --auth "<cookie>" (overrides any stale GEMINI_COOKIE env var)
    let mut child1 = Command::new(bin)
        .current_dir(&tmp.path)
        .env("GEMINI_COOKIE", "__Secure-1PSID=stale_env_cookie")
        .args([
            "--auth",
            "__Secure-1PSID=cli_secret_sid; __Secure-1PSIDTS=cli_secret_ts",
            "--port",
            "0",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn server with --auth");

    let mut reader1 = BufReader::new(child1.stdout.take().unwrap());
    let mut startup_lines1 = Vec::new();
    let mut listen_url1 = None;
    for _ in 0..10 {
        let mut line = String::new();
        let n = reader1.read_line(&mut line).unwrap();
        if n == 0 {
            break;
        }
        if let Some(idx) = line.find("http://") {
            listen_url1 = Some(line[idx..].trim().to_string());
        }
        startup_lines1.push(line);
        if startup_lines1.iter().any(|l| l.contains("Credentials:")) {
            break;
        }
    }
    let output1 = startup_lines1.join("");
    let url1 = listen_url1.expect("server printed listen URL");
    assert!(
        output1.contains("Saved Gemini cookie to .env (2 cookies)"),
        "unexpected output: {output1}"
    );
    assert!(
        output1.contains("Credentials: configured (source: cli)"),
        "unexpected output: {output1}"
    );
    assert!(!output1.contains("cli_secret_sid"));
    assert!(!output1.contains("cli_secret_ts"));

    let health1: Value = reqwest::get(format!("{url1}/health"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health1["authenticated"], true);

    let _ = child1.kill();
    let _ = child1.wait();

    // Verify .env was written with the cookie
    let dot_env_raw = fs::read_to_string(tmp.path.join(".env")).expect(".env created");
    assert_eq!(
        parse_dot_env(&dot_env_raw)
            .get("GEMINI_COOKIE")
            .map(String::as_str),
        Some("__Secure-1PSID=cli_secret_sid; __Secure-1PSIDTS=cli_secret_ts")
    );

    // 2. Restart WITHOUT --auth and without GEMINI_COOKIE env var -> loads saved cookie from .env
    let mut child2 = Command::new(bin)
        .current_dir(&tmp.path)
        .env_remove("GEMINI_COOKIE")
        .env_remove("GEMINI_COOKIE_FILE")
        .env_remove("GEMINI_SECURE_1PSID")
        .env_remove("GEMINI_HAR_PATH")
        .args(["--port", "0"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn server loading saved .env");

    let mut reader2 = BufReader::new(child2.stdout.take().unwrap());
    let mut startup_lines2 = Vec::new();
    let mut listen_url2 = None;
    for _ in 0..10 {
        let mut line = String::new();
        let n = reader2.read_line(&mut line).unwrap();
        if n == 0 {
            break;
        }
        if let Some(idx) = line.find("http://") {
            listen_url2 = Some(line[idx..].trim().to_string());
        }
        startup_lines2.push(line);
        if startup_lines2.iter().any(|l| l.contains("Credentials:")) {
            break;
        }
    }
    let output2 = startup_lines2.join("");
    let url2 = listen_url2.expect("server 2 printed listen URL");
    assert!(
        output2.contains("Credentials: configured (source: env)"),
        "unexpected output: {output2}"
    );
    let health2: Value = reqwest::get(format!("{url2}/health"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health2["authenticated"], true);

    let _ = child2.kill();
    let _ = child2.wait();

    // 3. Pipe a >2 KiB cookie via bare `--auth` with `--env-file custom.env`
    let long_val = "x".repeat(2500);
    let piped_cookie = format!("__Secure-1PSID={long_val}; __Secure-1PSIDTS=ts_long\n");
    let mut child3 = Command::new(bin)
        .current_dir(&tmp.path)
        .env_remove("GEMINI_COOKIE")
        .args(["--auth", "--env-file", "custom.env", "--port", "0"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn server with piped --auth");

    {
        let mut stdin = child3.stdin.take().unwrap();
        stdin.write_all(piped_cookie.as_bytes()).unwrap();
    }

    let mut reader3 = BufReader::new(child3.stdout.take().unwrap());
    let mut startup_lines3 = Vec::new();
    for _ in 0..10 {
        let mut line = String::new();
        let n = reader3.read_line(&mut line).unwrap();
        if n == 0 {
            break;
        }
        startup_lines3.push(line);
        if startup_lines3.iter().any(|l| l.contains("Credentials:")) {
            break;
        }
    }
    let output3 = startup_lines3.join("");
    assert!(
        output3.contains("Saved Gemini cookie to custom.env (2 cookies)"),
        "unexpected output: {output3}"
    );
    assert!(output3.contains("Credentials: configured (source: cli)"));

    let _ = child3.kill();
    let _ = child3.wait();

    let custom_env = fs::read_to_string(tmp.path.join("custom.env")).expect("custom.env created");
    assert_eq!(
        parse_dot_env(&custom_env)
            .get("GEMINI_COOKIE")
            .map(String::as_str),
        Some(format!("__Secure-1PSID={long_val}; __Secure-1PSIDTS=ts_long").as_str())
    );
}
