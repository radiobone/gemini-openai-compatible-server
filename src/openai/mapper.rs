use std::collections::{BTreeMap, HashSet};
use std::fmt;

use http::StatusCode;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::config::Config;
use crate::gemini::{redact_secrets, GeminiError, GeminiErrorCode};

pub const DEFAULT_MODEL_ID: &str = "56fdd199312815e2";
pub const SSE_DONE: &str = "data: [DONE]\n\n";
const MODEL_CREATED_EPOCH: i64 = 1_735_689_600;

pub fn default_model_aliases() -> BTreeMap<String, Option<String>> {
    let mut map = BTreeMap::new();
    map.insert("gemini-web".to_string(), Some(DEFAULT_MODEL_ID.to_string()));
    map.insert("gemini-fast".to_string(), Some(DEFAULT_MODEL_ID.to_string()));
    map.insert(
        "gemini-helium".to_string(),
        Some(DEFAULT_MODEL_ID.to_string()),
    );
    map.insert(
        DEFAULT_MODEL_ID.to_string(),
        Some(DEFAULT_MODEL_ID.to_string()),
    );
    map.insert("gemini-default".to_string(), None);
    map
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationError {
    pub message: String,
    pub status: u16,
    pub param: Option<String>,
    pub code: &'static str,
}

impl ValidationError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            status: 400,
            param: None,
            code: "invalid_request_error",
        }
    }

    pub fn with_status(mut self, status: u16) -> Self {
        self.status = status;
        self
    }

    pub fn with_param(mut self, param: impl Into<String>) -> Self {
        self.param = Some(param.into());
        self
    }

    pub fn with_code(mut self, code: &'static str) -> Self {
        self.code = code;
        self
    }
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for ValidationError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModel {
    pub public_model: String,
    pub gemini_model_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedChatRequest {
    pub model: String,
    pub messages: Vec<NormalizedMessage>,
    pub stream: bool,
    pub stop: Option<Vec<String>>,
    pub user: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedPrompt {
    pub prompt: String,
    pub fallback_prompt: String,
    pub prefix_key: Option<String>,
    pub next_key: Option<String>,
}

fn is_hex_model_id(id: &str) -> bool {
    id.len() == 16 && id.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_allowed_role(role: &str) -> bool {
    matches!(
        role,
        "system" | "developer" | "user" | "assistant" | "tool" | "function"
    )
}

fn make_model_object(id: &str) -> Value {
    json!({
        "id": id,
        "object": "model",
        "created": MODEL_CREATED_EPOCH,
        "owned_by": "google-gemini-web",
    })
}

pub fn list_models(config: &Config) -> Value {
    let mut seen = HashSet::new();
    let mut data = Vec::new();

    for id in config.model_aliases.keys() {
        if seen.insert(id.clone()) {
            data.push(make_model_object(id));
        }
    }

    if !config.default_model.is_empty() && seen.insert(config.default_model.clone()) {
        data.push(make_model_object(&config.default_model));
    }

    json!({
        "object": "list",
        "data": data,
    })
}

pub fn get_model(id: &str, config: &Config) -> Option<Value> {
    if id.is_empty() {
        return None;
    }
    if config.model_aliases.contains_key(id) {
        return Some(make_model_object(id));
    }
    if !config.default_model.is_empty() && config.default_model == id {
        return Some(make_model_object(id));
    }
    if is_hex_model_id(id) {
        return Some(make_model_object(id));
    }
    None
}

pub fn resolve_model(requested: &str, config: &Config) -> Result<ResolvedModel, ValidationError> {
    let model_name = requested.trim();
    let default_model_opt = if config.default_model.is_empty() {
        None
    } else {
        Some(config.default_model.clone())
    };

    if model_name.is_empty() {
        if config.strict_models {
            return Err(ValidationError::new("'model' is required")
                .with_status(400)
                .with_param("model"));
        }
        return Ok(ResolvedModel {
            public_model: default_model_opt
                .clone()
                .unwrap_or_else(|| "gemini-default".to_string()),
            gemini_model_id: default_model_opt,
        });
    }

    if let Some(mapped) = config.model_aliases.get(model_name) {
        return Ok(ResolvedModel {
            public_model: model_name.to_string(),
            gemini_model_id: mapped.clone(),
        });
    }

    if is_hex_model_id(model_name) {
        return Ok(ResolvedModel {
            public_model: model_name.to_string(),
            gemini_model_id: Some(model_name.to_ascii_lowercase()),
        });
    }

    if config.strict_models {
        return Err(
            ValidationError::new(format!("The model '{model_name}' does not exist"))
                .with_status(404)
                .with_param("model")
                .with_code("model_not_found"),
        );
    }

    Ok(ResolvedModel {
        public_model: model_name.to_string(),
        gemini_model_id: default_model_opt,
    })
}

fn extract_message_content(
    content: &Value,
    role: &str,
    index: usize,
) -> Result<String, ValidationError> {
    if let Some(text) = content.as_str() {
        return Ok(text.to_string());
    }

    if content.is_null() && role == "assistant" {
        return Ok(String::new());
    }

    if let Some(parts) = content.as_array() {
        let mut text_parts = Vec::with_capacity(parts.len());
        for (j, part) in parts.iter().enumerate() {
            let Some(obj) = part.as_object() else {
                return Err(ValidationError::new(format!(
                    "messages[{index}].content[{j}] must be an object"
                ))
                .with_param("messages"));
            };
            let part_type = obj.get("type").and_then(Value::as_str).unwrap_or("");
            if matches!(part_type, "text" | "input_text" | "output_text") {
                let Some(text) = obj.get("text").and_then(Value::as_str) else {
                    return Err(ValidationError::new(format!(
                        "messages[{index}].content[{j}].text must be a string"
                    ))
                    .with_param("messages"));
                };
                text_parts.push(text);
            } else {
                let shown = obj
                    .get("type")
                    .map(|v| match v.as_str() {
                        Some(s) => s.to_string(),
                        None => v.to_string(),
                    })
                    .unwrap_or_else(|| "undefined".to_string());
                return Err(ValidationError::new(format!(
                    "Unsupported content part type '{shown}' in messages[{index}].content[{j}]; only text parts are supported"
                ))
                .with_param("messages"));
            }
        }
        return Ok(text_parts.join("\n"));
    }

    Err(ValidationError::new(format!(
        "messages[{index}].content must be a string or an array of content parts"
    ))
    .with_param("messages"))
}

pub fn validate_chat_completion_request(
    body: Value,
) -> Result<ValidatedChatRequest, ValidationError> {
    let Some(obj) = body.as_object() else {
        return Err(ValidationError::new("Request body must be a JSON object"));
    };

    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            ValidationError::new("'model' must be a non-empty string").with_param("model")
        })?
        .to_string();

    let raw_messages = obj
        .get("messages")
        .and_then(Value::as_array)
        .filter(|arr| !arr.is_empty())
        .ok_or_else(|| {
            ValidationError::new("'messages' must be a non-empty array").with_param("messages")
        })?;

    let mut messages = Vec::with_capacity(raw_messages.len());
    let mut has_user_message = false;

    for (i, raw) in raw_messages.iter().enumerate() {
        let Some(msg_obj) = raw.as_object() else {
            return Err(
                ValidationError::new(format!("messages[{i}] must be an object"))
                    .with_param("messages"),
            );
        };
        let Some(role) = msg_obj.get("role").and_then(Value::as_str) else {
            return Err(
                ValidationError::new(format!("messages[{i}].role is invalid"))
                    .with_param("messages"),
            );
        };
        if !is_allowed_role(role) {
            return Err(
                ValidationError::new(format!("messages[{i}].role is invalid"))
                    .with_param("messages"),
            );
        }

        let content_val = msg_obj.get("content").unwrap_or(&Value::Null);
        let text = extract_message_content(content_val, role, i)?;
        if role == "user" {
            has_user_message = true;
        }
        messages.push(NormalizedMessage {
            role: role.to_string(),
            content: text,
        });
    }

    if !has_user_message {
        return Err(
            ValidationError::new("'messages' must contain at least one user message")
                .with_param("messages"),
        );
    }

    if !messages.iter().any(|m| !m.content.trim().is_empty()) {
        return Err(
            ValidationError::new("'messages' must contain non-empty text content")
                .with_param("messages"),
        );
    }

    if let Some(last) = messages.last() {
        if last.role == "user" && last.content.trim().is_empty() {
            return Err(ValidationError::new(
                "The last user message must contain non-empty text content",
            )
            .with_param("messages"));
        }
    }

    let stream = match obj.get("stream") {
        None => false,
        Some(v) => v.as_bool().ok_or_else(|| {
            ValidationError::new("'stream' must be a boolean").with_param("stream")
        })?,
    };

    let stop = match obj.get("stop") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            if s.is_empty() {
                None
            } else {
                Some(vec![s.clone()])
            }
        }
        Some(Value::Array(arr)) => {
            let mut normalized = Vec::new();
            for item in arr {
                let Some(s) = item.as_str() else {
                    return Err(
                        ValidationError::new("'stop' array elements must be strings")
                            .with_param("stop"),
                    );
                };
                if !s.is_empty() {
                    normalized.push(s.to_string());
                }
            }
            if normalized.is_empty() {
                None
            } else {
                Some(normalized)
            }
        }
        Some(_) => {
            return Err(
                ValidationError::new("'stop' must be a string or an array of strings")
                    .with_param("stop"),
            );
        }
    };

    let user = match obj.get("user") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => {
            return Err(ValidationError::new("'user' must be a string").with_param("user"));
        }
    };

    Ok(ValidatedChatRequest {
        model,
        messages,
        stream,
        stop,
        user,
    })
}

fn hash_conversation(model_id: Option<&str>, messages: &[NormalizedMessage]) -> String {
    let pairs: Vec<[&str; 2]> = messages
        .iter()
        .map(|m| [m.role.as_str(), m.content.as_str()])
        .collect();
    let canonical = json!({
        "modelId": model_id,
        "messages": pairs,
    });
    let serialized = serde_json::to_string(&canonical).unwrap_or_default();
    let digest = Sha256::digest(serialized.as_bytes());
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn format_role_label(role: &str) -> String {
    match role {
        "system" | "developer" => "System".to_string(),
        "user" => "User".to_string(),
        "assistant" => "Assistant".to_string(),
        other => {
            let mut chars = other.chars();
            match chars.next() {
                None => String::new(),
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
            }
        }
    }
}

fn serialize_transcript(messages: &[NormalizedMessage]) -> String {
    if messages.len() == 1 && messages[0].role == "user" {
        return messages[0].content.clone();
    }
    messages
        .iter()
        .map(|m| format!("{}: {}", format_role_label(&m.role), m.content))
        .collect::<Vec<_>>()
        .join("\n\n")
}

pub fn prepare_conversation_prompt(
    messages: &[NormalizedMessage],
    model_id: Option<&str>,
) -> Result<PreparedPrompt, ValidationError> {
    if messages.is_empty() {
        return Err(
            ValidationError::new("'messages' must be a non-empty array").with_param("messages"),
        );
    }

    let last = &messages[messages.len() - 1];
    if last.role == "user" && last.content.trim().is_empty() {
        return Err(ValidationError::new(
            "The last user message must contain non-empty text content",
        )
        .with_param("messages"));
    }

    // Single user message with no system prompt: exact verbatim 1:1 prompt.
    if messages.len() == 1 && messages[0].role == "user" {
        let exact = messages[0].content.clone();
        return Ok(PreparedPrompt {
            prompt: exact.clone(),
            fallback_prompt: exact,
            prefix_key: None,
            next_key: Some(hash_conversation(model_id, messages)),
        });
    }

    let prev = &messages[messages.len() - 2];
    let fallback_prompt = serialize_transcript(messages);

    let prior_prefix = &messages[..messages.len() - 2];
    let can_continue = messages.len() >= 3
        && last.role == "user"
        && prev.role == "assistant"
        && prior_prefix.iter().any(|m| m.role == "user");

    if can_continue {
        return Ok(PreparedPrompt {
            prompt: last.content.clone(),
            fallback_prompt,
            prefix_key: Some(hash_conversation(model_id, prior_prefix)),
            next_key: Some(hash_conversation(model_id, messages)),
        });
    }

    Ok(PreparedPrompt {
        prompt: fallback_prompt.clone(),
        fallback_prompt,
        prefix_key: None,
        next_key: if last.role == "user" {
            Some(hash_conversation(model_id, messages))
        } else {
            None
        },
    })
}

fn estimate_tokens(text: &str) -> u64 {
    let chars = text.chars().count();
    if chars == 0 {
        0
    } else {
        (chars.div_ceil(4)).max(1) as u64
    }
}

pub fn build_chat_completion_response(
    id: &str,
    created: i64,
    model: &str,
    content: &str,
    reasoning: &str,
    finish_reason: &str,
    prompt_text: &str,
) -> Value {
    let mut message = serde_json::Map::new();
    message.insert("role".to_string(), Value::String("assistant".to_string()));
    message.insert("content".to_string(), Value::String(content.to_string()));
    if !reasoning.is_empty() {
        message.insert(
            "reasoning_content".to_string(),
            Value::String(reasoning.to_string()),
        );
    }

    let prompt_tokens = estimate_tokens(prompt_text);
    let completion_tokens = estimate_tokens(&format!("{content}{reasoning}"));

    json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": Value::Object(message),
                "logprobs": Value::Null,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    })
}

pub fn build_chat_completion_chunk(
    id: &str,
    created: i64,
    model: &str,
    delta: Value,
    finish_reason: Option<&str>,
) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "logprobs": Value::Null,
                "finish_reason": finish_reason,
            }
        ]
    })
}

pub fn format_sse_event(obj: &Value) -> String {
    format!("data: {obj}\n\n")
}

fn sanitize_error_message(raw: &str) -> String {
    let first_line = raw.lines().next().unwrap_or("");
    let mut sanitized = redact_secrets(first_line);

    // Extra defensive scrubbing for Bearer tokens and Cookie/Authorization headers.
    sanitized = redact_header_value(&sanitized, "Cookie:");
    sanitized = redact_header_value(&sanitized, "Set-Cookie:");
    sanitized = redact_header_value(&sanitized, "Authorization:");
    sanitized = redact_bearer(&sanitized);
    sanitized
}

fn redact_header_value(input: &str, header_prefix: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let needle = header_prefix.to_ascii_lowercase();
    if let Some(pos) = lower.find(&needle) {
        let end = pos + header_prefix.len();
        format!("{} [REDACTED]", &input[..end])
    } else {
        input.to_string()
    }
}

fn redact_bearer(input: &str) -> String {
    let lower = input.to_ascii_lowercase();
    if let Some(pos) = lower.find("bearer ") {
        let token_start = pos + 7;
        let rest = &input[token_start..];
        let trimmed_ws = rest.len() - rest.trim_start().len();
        let after_ws = &rest[trimmed_ws..];
        let token_end = after_ws
            .find(|c: char| c.is_whitespace() || matches!(c, ';' | ',' | '"' | '\''))
            .unwrap_or(after_ws.len());
        let mut out = String::with_capacity(input.len());
        out.push_str(&input[..token_start + trimmed_ws]);
        out.push_str("[REDACTED]");
        out.push_str(&after_ws[token_end..]);
        out
    } else {
        input.to_string()
    }
}

pub fn format_openai_error(
    status: u16,
    message: &str,
    err_type: &str,
    param: Option<&str>,
    code: Option<&str>,
) -> (StatusCode, Value) {
    let status_code = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let safe_msg = sanitize_error_message(message);
    let final_msg = if safe_msg.is_empty() {
        "Request failed".to_string()
    } else {
        safe_msg
    };

    (
        status_code,
        json!({
            "error": {
                "message": final_msg,
                "type": err_type,
                "param": param,
                "code": code,
            }
        }),
    )
}

pub fn format_validation_error(err: &ValidationError) -> (StatusCode, Value) {
    let err_type = match err.status {
        401 => "authentication_error",
        403 => "permission_error",
        429 => "rate_limit_error",
        400..=499 => "invalid_request_error",
        _ => "server_error",
    };
    format_openai_error(
        err.status,
        &err.message,
        err_type,
        err.param.as_deref(),
        Some(err.code),
    )
}

pub fn format_gemini_error(err: &GeminiError) -> (StatusCode, Value) {
    let (default_status, err_type, code) = match err.code {
        GeminiErrorCode::AuthMissing => (401, "authentication_error", "auth_missing"),
        GeminiErrorCode::AuthExpired => (401, "authentication_error", "auth_expired"),
        GeminiErrorCode::RateLimit => (429, "rate_limit_error", "rate_limit_exceeded"),
        GeminiErrorCode::Aborted => (499, "request_cancelled", "aborted"),
        GeminiErrorCode::UpstreamError => (502, "upstream_error", "upstream_error"),
        GeminiErrorCode::ProtocolError => (502, "upstream_error", "protocol_error"),
        GeminiErrorCode::NetworkError => (502, "upstream_error", "network_error"),
    };

    let status = if (400..=599).contains(&err.status) {
        err.status
    } else {
        default_status
    };

    format_openai_error(status, &err.message, err_type, None, Some(code))
}
