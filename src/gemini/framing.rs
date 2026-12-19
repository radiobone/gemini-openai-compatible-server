use std::collections::VecDeque;

use bytes::Bytes;
use futures_core::Stream;
use futures_util::StreamExt;
use serde_json::Value;

use super::client::{GeminiEvent, GeminiEventStream};
use super::http::{GeminiError, GeminiErrorCode};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CumulativeDelta {
    pub delta: String,
    pub next: String,
}

/// Computes the incremental UTF-8-safe text delta between cumulative snapshots emitted by Gemini Web.
/// Handles:
///  - Standard prefix appends (`current.starts_with(previous)`)
///  - Duplicate snapshots (`current == previous`) -> empty delta
///  - Mid-stream prefix rewrites (e.g. markdown/punctuation revisions) without duplicating prior text
pub fn compute_cumulative_delta(previous: &str, current: Option<&str>) -> CumulativeDelta {
    let Some(curr) = current else {
        return CumulativeDelta {
            delta: String::new(),
            next: previous.to_string(),
        };
    };

    if curr.is_empty() || curr == previous {
        return CumulativeDelta {
            delta: String::new(),
            next: previous.to_string(),
        };
    }

    if previous.is_empty() {
        return CumulativeDelta {
            delta: curr.to_string(),
            next: curr.to_string(),
        };
    }

    if let Some(suffix) = curr.strip_prefix(previous) {
        return CumulativeDelta {
            delta: suffix.to_string(),
            next: curr.to_string(),
        };
    }

    // Mid-stream prefix revision: anchor on a char-boundary suffix of `previous` near its end
    let prev_chars: Vec<(usize, char)> = previous.char_indices().collect();
    let curr_chars: Vec<(usize, char)> = curr.char_indices().collect();
    let prev_len = prev_chars.len();
    let curr_len = curr_chars.len();

    let max_anchor = prev_len.min(24);
    let mut anchor_len = max_anchor;
    while anchor_len >= 4 {
        let tail_start_byte = prev_chars[prev_len - anchor_len].0;
        let tail = &previous[tail_start_byte..];

        let search_char_idx = prev_len.saturating_sub(anchor_len + 24);
        let search_start_byte = if search_char_idx < curr_len {
            curr_chars[search_char_idx].0
        } else {
            curr.len()
        };

        if let Some(rel_idx) = curr[search_start_byte..].find(tail) {
            let end_pos = search_start_byte + rel_idx + tail.len();
            if end_pos < curr.len() {
                return CumulativeDelta {
                    delta: curr[end_pos..].to_string(),
                    next: curr.to_string(),
                };
            }
            return CumulativeDelta {
                delta: String::new(),
                next: curr.to_string(),
            };
        }

        if anchor_len < 6 {
            break;
        }
        anchor_len -= 2;
    }

    if curr_len > prev_len {
        let slice_byte = curr_chars[prev_len].0;
        return CumulativeDelta {
            delta: curr[slice_byte..].to_string(),
            next: curr.to_string(),
        };
    }

    CumulativeDelta {
        delta: String::new(),
        next: previous.to_string(),
    }
}

#[derive(Debug)]
pub enum EnvelopeEvent {
    Candidate {
        conversation_id: Option<String>,
        response_id: Option<String>,
        candidate_id: Option<String>,
        text: Option<String>,
        reasoning: Option<String>,
        title: Option<String>,
        model_id: Option<String>,
        model_codename: Option<String>,
        candidate_status: Option<i64>,
        is_final: bool,
    },
    Meta {
        conversation_id: Option<String>,
        response_id: Option<String>,
        title: Option<String>,
        model_id: Option<String>,
        model_codename: Option<String>,
    },
    Telemetry {
        tag: String,
    },
    End {
        envelope_count: Option<i64>,
        total_bytes: Option<i64>,
    },
    Error {
        error_code: Option<i64>,
        error: GeminiError,
    },
}

fn extract_reasoning_text(candidate: &[Value]) -> Option<String> {
    let slot = candidate.get(37)?.as_array()?;
    let first = slot.first()?;
    if let Some(s) = first.as_str() {
        return (!s.is_empty()).then(|| s.to_string());
    }
    if let Some(arr) = first.as_array() {
        let joined: String = arr.iter().filter_map(Value::as_str).collect();
        return (!joined.is_empty()).then_some(joined);
    }
    None
}

fn extract_candidate_text(inner: &[Value], candidate: &[Value]) -> Option<String> {
    if let Some(parts) = candidate.get(1).and_then(Value::as_array) {
        let joined: String = parts.iter().filter_map(Value::as_str).collect();
        if !joined.is_empty() {
            return Some(joined);
        }
    }

    // Fallback to structured rich-text mirror at inner[26][0][0][0][1][2]
    let rich = inner
        .get(26)
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_array)
        .and_then(|a| a.get(1))
        .and_then(Value::as_array)
        .and_then(|a| a.get(2))
        .and_then(Value::as_str);

    rich.filter(|s| !s.is_empty()).map(str::to_string)
}

fn extract_rpc_error_code(err_field: &Value) -> Option<i64> {
    if let Some(n) = err_field.as_i64() {
        return Some(n);
    }
    if let Some(arr) = err_field.as_array() {
        for item in arr {
            if let Some(n) = item.as_i64() {
                return Some(n);
            }
            if let Some(nested) = item.as_array().and_then(|a| a.first()).and_then(Value::as_i64) {
                return Some(nested);
            }
        }
    }
    None
}

fn classify_rpc_error(error_code: Option<i64>) -> GeminiError {
    match error_code {
        Some(8 | 429 | 1037 | 1050) => GeminiError::new(
            GeminiErrorCode::RateLimit,
            format!(
                "Gemini rate limit or quota exceeded (RPC error {}).",
                error_code.unwrap()
            ),
        ),
        Some(16 | 401 | 403) => GeminiError::new(
            GeminiErrorCode::AuthExpired,
            format!("Gemini session rejected (RPC error {}).", error_code.unwrap()),
        ),
        Some(code) => GeminiError::new(
            GeminiErrorCode::UpstreamError,
            format!("Gemini returned an upstream RPC error (RPC error {code})."),
        ),
        None => GeminiError::new(
            GeminiErrorCode::UpstreamError,
            "Gemini returned an upstream RPC error.",
        ),
    }
}

/// Unwraps a parsed outer JSON frame array (e.g. `[["wrb.fr", ...]]` or `[["e", 10, null, null, 16999]]`).
/// Strictly ignores `inner[5]` (IP geolocation PII).
pub fn parse_envelope_frame(outer_frame: &Value) -> Vec<EnvelopeEvent> {
    let Some(envelopes) = outer_frame.as_array() else {
        return Vec::new();
    };
    let mut events = Vec::new();

    for envelope in envelopes {
        let Some(env) = envelope.as_array() else {
            continue;
        };
        let Some(tag) = env.first().and_then(Value::as_str) else {
            continue;
        };

        if tag == "e" {
            events.push(EnvelopeEvent::End {
                envelope_count: env.get(1).and_then(Value::as_i64),
                total_bytes: env.get(4).and_then(Value::as_i64),
            });
            continue;
        }

        if tag == "di" || tag == "af.httprm" {
            events.push(EnvelopeEvent::Telemetry {
                tag: tag.to_string(),
            });
            continue;
        }

        if tag != "wrb.fr" {
            continue;
        }

        let payload_raw = env.get(2);
        let error_field = env.get(5);

        if payload_raw.is_none() || payload_raw.is_some_and(Value::is_null) {
            if let Some(ef) = error_field.filter(|v| !v.is_null()) {
                let error_code = extract_rpc_error_code(ef);
                events.push(EnvelopeEvent::Error {
                    error_code,
                    error: classify_rpc_error(error_code),
                });
            }
            continue;
        }

        let payload_val = payload_raw.unwrap();
        let inner_val: Value = if let Some(s) = payload_val.as_str() {
            match serde_json::from_str(s) {
                Ok(v) => v,
                Err(_) => {
                    events.push(EnvelopeEvent::Error {
                        error_code: None,
                        error: GeminiError::new(
                            GeminiErrorCode::ProtocolError,
                            "Failed to parse inner wrb.fr JSON payload.",
                        ),
                    });
                    continue;
                }
            }
        } else {
            payload_val.clone()
        };

        let Some(inner) = inner_val.as_array() else {
            continue;
        };

        // NOTE: inner[5] carries IP geolocation PII — intentionally NEVER accessed.
        let ids = inner.get(1).and_then(Value::as_array);
        let conversation_id = ids
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .map(str::to_string);
        let response_id = ids
            .and_then(|a| a.get(1))
            .and_then(Value::as_str)
            .map(str::to_string);

        let title = inner
            .get(2)
            .and_then(Value::as_object)
            .and_then(|m| m.get("11"))
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .map(str::to_string);

        let model_id = inner.get(39).and_then(Value::as_str).map(str::to_string);
        let model_codename = inner.get(42).and_then(Value::as_str).map(str::to_string);

        let candidate = inner
            .get(4)
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_array);

        if let Some(cand) = candidate {
            let candidate_id = cand.first().and_then(Value::as_str).map(str::to_string);
            let text = extract_candidate_text(inner, cand);
            let reasoning = extract_reasoning_text(cand);
            let candidate_status = cand
                .get(8)
                .and_then(Value::as_array)
                .and_then(|a| a.first())
                .and_then(Value::as_i64);
            let is_final = candidate_status == Some(2)
                || inner.get(14).and_then(Value::as_bool) == Some(true)
                || inner.get(63).and_then(Value::as_i64) == Some(1);

            events.push(EnvelopeEvent::Candidate {
                conversation_id,
                response_id,
                candidate_id,
                text,
                reasoning,
                title,
                model_id,
                model_codename,
                candidate_status,
                is_final,
            });
        } else if conversation_id.is_some()
            || response_id.is_some()
            || title.is_some()
            || model_id.is_some()
            || model_codename.is_some()
        {
            events.push(EnvelopeEvent::Meta {
                conversation_id,
                response_id,
                title,
                model_id,
                model_codename,
            });
        }
    }

    events
}

#[derive(Default)]
struct FrameLineState {
    prefix_handled: bool,
    pending_json: String,
}

fn process_line(
    line: &str,
    state: &mut FrameLineState,
    out: &mut Vec<Value>,
) -> Result<(), GeminiError> {
    let clean = line.strip_suffix('\r').unwrap_or(line);
    let trimmed = clean.trim();
    if trimmed.is_empty() {
        return Ok(());
    }

    if !state.prefix_handled {
        if trimmed == ")]}'" {
            state.prefix_handled = true;
            return Ok(());
        }
        if let Some(rest) = trimmed.strip_prefix(")]}'") {
            state.prefix_handled = true;
            let rest = rest.trim();
            if !rest.is_empty() {
                return process_line(rest, state, out);
            }
            return Ok(());
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("<!doctype html") || lower.starts_with("<html") {
            return Err(GeminiError::new(
                GeminiErrorCode::AuthExpired,
                "Gemini returned HTML instead of a chunked JSON stream; session may be unauthenticated or expired.",
            ));
        }
        state.prefix_handled = true;
    }

    // Length-prefix line (<N>) preceding a JSON frame
    if state.pending_json.is_empty() && trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return Ok(());
    }

    if !state.pending_json.is_empty() {
        state.pending_json.push('\n');
    }
    state.pending_json.push_str(clean);

    match serde_json::from_str::<Value>(&state.pending_json) {
        Ok(parsed) => {
            state.pending_json.clear();
            out.push(parsed);
            Ok(())
        }
        Err(_) => {
            let first = state.pending_json.trim_start().as_bytes().first().copied();
            if !matches!(first, Some(b'[') | Some(b'{')) {
                return Err(GeminiError::new(
                    GeminiErrorCode::ProtocolError,
                    "Unexpected non-JSON frame in Gemini stream response.",
                ));
            }
            Ok(())
        }
    }
}

/// Synchronous frame parser for buffered `rt=c` responses (e.g. HAR analysis & unit tests).
pub fn parse_raw_frames_sync(raw_text: &str) -> Result<Vec<Value>, GeminiError> {
    if raw_text.is_empty() {
        return Ok(Vec::new());
    }
    let mut state = FrameLineState::default();
    let mut frames = Vec::new();

    for line in raw_text.split('\n') {
        process_line(line, &mut state, &mut frames)?;
    }

    if !state.pending_json.trim().is_empty() {
        let parsed = serde_json::from_str::<Value>(&state.pending_json).map_err(|_| {
            GeminiError::new(
                GeminiErrorCode::ProtocolError,
                "Truncated or malformed JSON frame in buffered Gemini response.",
            )
        })?;
        frames.push(parsed);
    }

    Ok(frames)
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ParsedGeminiResponse {
    pub conversation_id: Option<String>,
    pub response_id: Option<String>,
    pub candidate_id: Option<String>,
    pub title: Option<String>,
    pub model_id: Option<String>,
    pub model_codename: Option<String>,
    pub content: Option<String>,
    pub reasoning: Option<String>,
    pub saw_candidate: bool,
    pub saw_end: bool,
}

/// Synchronous convenience parser returning the final extracted metadata and text
/// from a complete buffered `StreamGenerate` response body.
pub fn parse_gemini_response_sync(raw_text: &str) -> Result<ParsedGeminiResponse, GeminiError> {
    let frames = parse_raw_frames_sync(raw_text)?;
    let mut res = ParsedGeminiResponse::default();

    for outer in &frames {
        for ev in parse_envelope_frame(outer) {
            match ev {
                EnvelopeEvent::Error { error, .. } => return Err(error),
                EnvelopeEvent::End { .. } => res.saw_end = true,
                EnvelopeEvent::Telemetry { .. } => {}
                EnvelopeEvent::Meta {
                    conversation_id,
                    response_id,
                    title,
                    model_id,
                    model_codename,
                } => {
                    if conversation_id.is_some() {
                        res.conversation_id = conversation_id;
                    }
                    if response_id.is_some() {
                        res.response_id = response_id;
                    }
                    if title.is_some() {
                        res.title = title;
                    }
                    if model_id.is_some() {
                        res.model_id = model_id;
                    }
                    if model_codename.is_some() {
                        res.model_codename = model_codename;
                    }
                }
                EnvelopeEvent::Candidate {
                    conversation_id,
                    response_id,
                    candidate_id,
                    text,
                    reasoning,
                    title,
                    model_id,
                    model_codename,
                    ..
                } => {
                    res.saw_candidate = true;
                    if conversation_id.is_some() {
                        res.conversation_id = conversation_id;
                    }
                    if response_id.is_some() {
                        res.response_id = response_id;
                    }
                    if candidate_id.is_some() {
                        res.candidate_id = candidate_id;
                    }
                    if title.is_some() {
                        res.title = title;
                    }
                    if model_id.is_some() {
                        res.model_id = model_id;
                    }
                    if model_codename.is_some() {
                        res.model_codename = model_codename;
                    }
                    if let Some(t) = text {
                        res.content = Some(t);
                    }
                    if let Some(r) = reasoning {
                        res.reasoning = Some(r);
                    }
                }
            }
        }
    }

    Ok(res)
}

#[derive(Default)]
struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid = std::str::from_utf8(&self.pending[..valid_up_to]).unwrap();
                        out.push_str(valid);
                    }
                    if let Some(invalid_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..valid_up_to + invalid_len);
                    } else {
                        self.pending.drain(..valid_up_to);
                        break;
                    }
                }
            }
        }
        out
    }

    fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

struct StreamParserState<S> {
    inner: S,
    utf8: Utf8StreamDecoder,
    line_state: FrameLineState,
    line_buf: String,
    queue: VecDeque<Result<GeminiEvent, GeminiError>>,
    finished: bool,

    conversation_id: Option<String>,
    response_id: Option<String>,
    candidate_id: Option<String>,
    title: Option<String>,
    model_id: Option<String>,
    model_codename: Option<String>,

    emitted_content: String,
    latest_content: String,
    emitted_reasoning: String,
    latest_reasoning: String,
    saw_candidate: bool,
}

impl<S> StreamParserState<S> {
    fn new(inner: S) -> Self {
        Self {
            inner,
            utf8: Utf8StreamDecoder::default(),
            line_state: FrameLineState::default(),
            line_buf: String::new(),
            queue: VecDeque::new(),
            finished: false,
            conversation_id: None,
            response_id: None,
            candidate_id: None,
            title: None,
            model_id: None,
            model_codename: None,
            emitted_content: String::new(),
            latest_content: String::new(),
            emitted_reasoning: String::new(),
            latest_reasoning: String::new(),
            saw_candidate: false,
        }
    }

    fn ingest_frames(&mut self, frames: Vec<Value>) {
        for outer in &frames {
            for ev in parse_envelope_frame(outer) {
                match ev {
                    EnvelopeEvent::Error { error, .. } => {
                        self.queue.push_back(Err(error));
                        self.finished = true;
                        return;
                    }
                    EnvelopeEvent::End { .. } | EnvelopeEvent::Telemetry { .. } => {}
                    EnvelopeEvent::Meta {
                        conversation_id,
                        response_id,
                        title,
                        model_id,
                        model_codename,
                    } => {
                        if conversation_id.is_some() {
                            self.conversation_id = conversation_id;
                        }
                        if response_id.is_some() {
                            self.response_id = response_id;
                        }
                        if title.is_some() {
                            self.title = title;
                        }
                        if model_id.is_some() {
                            self.model_id = model_id;
                        }
                        if model_codename.is_some() {
                            self.model_codename = model_codename;
                        }
                    }
                    EnvelopeEvent::Candidate {
                        conversation_id,
                        response_id,
                        candidate_id,
                        text,
                        reasoning,
                        title,
                        model_id,
                        model_codename,
                        ..
                    } => {
                        self.saw_candidate = true;
                        if conversation_id.is_some() {
                            self.conversation_id = conversation_id;
                        }
                        if response_id.is_some() {
                            self.response_id = response_id;
                        }
                        if candidate_id.is_some() {
                            self.candidate_id = candidate_id;
                        }
                        if title.is_some() {
                            self.title = title;
                        }
                        if model_id.is_some() {
                            self.model_id = model_id;
                        }
                        if model_codename.is_some() {
                            self.model_codename = model_codename;
                        }

                        let mut content_delta = String::new();
                        if let Some(t) = text {
                            self.latest_content = t.clone();
                            let diff = compute_cumulative_delta(&self.emitted_content, Some(&t));
                            content_delta = diff.delta;
                            self.emitted_content = diff.next;
                        }

                        let mut reasoning_delta = String::new();
                        if let Some(r) = reasoning {
                            self.latest_reasoning = r.clone();
                            let diff = compute_cumulative_delta(&self.emitted_reasoning, Some(&r));
                            reasoning_delta = diff.delta;
                            self.emitted_reasoning = diff.next;
                        }

                        if !content_delta.is_empty() || !reasoning_delta.is_empty() {
                            self.queue.push_back(Ok(GeminiEvent::Delta {
                                content: (!content_delta.is_empty()).then_some(content_delta),
                                reasoning: (!reasoning_delta.is_empty()).then_some(reasoning_delta),
                                conversation_id: self.conversation_id.clone(),
                                response_id: self.response_id.clone(),
                                candidate_id: self.candidate_id.clone(),
                                model_id: self.model_id.clone(),
                                model_codename: self.model_codename.clone(),
                            }));
                        }
                    }
                }
            }
        }
    }

    fn process_buffered_lines(&mut self, flush_tail: bool) {
        let mut parsed_frames = Vec::new();
        while let Some(nl_idx) = self.line_buf.find('\n') {
            let line: String = self.line_buf.drain(..=nl_idx).collect();
            let line = line.strip_suffix('\n').unwrap_or(&line);
            if let Err(err) = process_line(line, &mut self.line_state, &mut parsed_frames) {
                self.queue.push_back(Err(err));
                self.finished = true;
                return;
            }
        }

        if flush_tail {
            if !self.line_buf.is_empty() {
                let tail = std::mem::take(&mut self.line_buf);
                if let Err(err) = process_line(&tail, &mut self.line_state, &mut parsed_frames) {
                    self.queue.push_back(Err(err));
                    self.finished = true;
                    return;
                }
            }
            if !self.line_state.pending_json.trim().is_empty() {
                let rem = std::mem::take(&mut self.line_state.pending_json);
                match serde_json::from_str::<Value>(&rem) {
                    Ok(v) => parsed_frames.push(v),
                    Err(_) => {
                        self.queue.push_back(Err(GeminiError::new(
                            GeminiErrorCode::ProtocolError,
                            "Truncated or malformed JSON frame at end of Gemini stream.",
                        )));
                        self.finished = true;
                        return;
                    }
                }
            }
        }

        if !parsed_frames.is_empty() {
            self.ingest_frames(parsed_frames);
        }
    }
}

/// High-level streaming parser turning raw `rt=c` HTTP byte chunks into normalized
/// cumulative-diffed `GeminiEvent::Delta` events and a final `GeminiEvent::Done` event.
pub fn parse_gemini_stream<S>(byte_stream: S) -> GeminiEventStream
where
    S: Stream<Item = Result<Bytes, GeminiError>> + Unpin + Send + 'static,
{
    let state = StreamParserState::new(byte_stream);

    let stream = futures_util::stream::unfold(state, |mut st| async move {
        loop {
            if let Some(item) = st.queue.pop_front() {
                return Some((item, st));
            }
            if st.finished {
                return None;
            }

            match st.inner.next().await {
                Some(Ok(chunk)) => {
                    let decoded = st.utf8.push(&chunk);
                    st.line_buf.push_str(&decoded);
                    st.process_buffered_lines(false);
                }
                Some(Err(err)) => {
                    st.finished = true;
                    return Some((Err(err), st));
                }
                None => {
                    let tail = st.utf8.finish();
                    st.line_buf.push_str(&tail);
                    st.process_buffered_lines(true);
                    st.finished = true;

                    // If we haven't already queued a terminal error, emit Done or ProtocolError
                    let has_err = st.queue.iter().any(Result::is_err);
                    if !has_err {
                        if !st.saw_candidate {
                            st.queue.push_back(Err(GeminiError::new(
                                GeminiErrorCode::ProtocolError,
                                "Gemini stream completed without returning any response candidate.",
                            )));
                        } else {
                            let content = if !st.latest_content.is_empty() {
                                st.latest_content.clone()
                            } else {
                                st.emitted_content.clone()
                            };
                            let reasoning = if !st.latest_reasoning.is_empty() {
                                st.latest_reasoning.clone()
                            } else {
                                st.emitted_reasoning.clone()
                            };
                            st.queue.push_back(Ok(GeminiEvent::Done {
                                content,
                                reasoning,
                                finish_reason: "stop".to_string(),
                                conversation_id: st.conversation_id.clone(),
                                response_id: st.response_id.clone(),
                                candidate_id: st.candidate_id.clone(),
                                title: st.title.clone(),
                                model_id: st.model_id.clone(),
                                model_codename: st.model_codename.clone(),
                            }));
                        }
                    }
                }
            }
        }
    });

    Box::pin(stream)
}
