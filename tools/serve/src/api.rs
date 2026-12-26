//! The OpenAI wire format: request parsing and validation, response
//! and stream-chunk objects, and errors.

use std::sync::Arc;

use serde_json::{Value, json};
use streammoe_chat_core::constrain::{self, Grammar};
use streammoe_chat_core::tools::{self, Plan, Tool, ToolCall, ToolError};

use crate::sampler::Params;
use crate::template::{Kind, Message, Role};

/// An error answered in OpenAI's shape:
/// `{"error": {"message", "type", "param", "code"}}`.
#[derive(Debug, PartialEq)]
pub struct ApiError {
    pub status: u16,
    pub kind: &'static str,
    pub message: String,
    pub param: Option<&'static str>,
    pub code: Option<&'static str>,
}

impl ApiError {
    pub fn new(status: u16, kind: &'static str, message: impl Into<String>) -> Self {
        Self { status, kind, message: message.into(), param: None, code: None }
    }

    /// 400 `invalid_request_error`, about field `param`.
    pub fn bad(param: &'static str, message: impl Into<String>) -> Self {
        Self { param: Some(param), ..Self::new(400, "invalid_request_error", message) }
    }

    pub fn code(mut self, code: &'static str) -> Self {
        self.code = Some(code);
        self
    }

    pub fn to_json(&self) -> Value {
        json!({"error": {
            "message": self.message,
            "type": self.kind,
            "param": self.param,
            "code": self.code,
        }})
    }
}

/// The reason phrase for a status code.
pub fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

/// What to generate from.
#[derive(Debug, PartialEq)]
pub enum Prompt {
    /// `/v1/chat/completions`: rendered with the model's template.
    /// `think` opens a think block (`chat_template_kwargs.enable_thinking`).
    Chat { messages: Vec<Message>, think: bool },
    /// `/v1/completions` with a string prompt: tokenized as is.
    Text(String),
    /// `/v1/completions` with token ids.
    Tokens(Vec<i32>),
}

/// A validated generation request.
#[derive(Debug, PartialEq)]
pub struct Gen {
    pub prompt: Prompt,
    pub stream: bool,
    /// `stream_options.include_usage`: a last chunk with `usage`.
    pub include_usage: bool,
    pub max_tokens: Option<usize>,
    pub params: Params,
    pub stop: Vec<String>,
    /// `response_format` `json_object` / `json_schema`: the grammar the
    /// answer follows (`None`: free text).
    pub format: Option<Arc<Grammar>>,
    /// `tools` with a `tool_choice` other than `none` (`None`: a plain
    /// request).
    pub tools: Option<ToolReq>,
}

/// A request's tools and what to do with them.
#[derive(Debug, PartialEq)]
pub struct ToolReq {
    pub tools: Vec<Tool>,
    pub plan: Plan,
}

/// Server-side defaults for fields a request leaves out.
#[derive(Clone)]
pub struct Defaults {
    pub params: Params,
    pub think: bool,
    /// The model's chat template (tool calls are written in its format).
    pub kind: Kind,
}

/// Most stop strings a request may give.
const MAX_STOP: usize = 16;

fn num(v: &Value, k: &'static str, lo: f64, hi: f64) -> Result<Option<f64>, ApiError> {
    match &v[k] {
        Value::Null => Ok(None),
        Value::Number(n) => {
            let x = n.as_f64().unwrap_or(f64::NAN);
            if (lo..=hi).contains(&x) {
                Ok(Some(x))
            } else {
                Err(ApiError::bad(k, format!("{k} must be between {lo} and {hi}, got {x}")))
            }
        }
        _ => Err(ApiError::bad(k, format!("{k} must be a number"))),
    }
}

fn int(v: &Value, k: &'static str) -> Result<Option<i64>, ApiError> {
    match &v[k] {
        Value::Null => Ok(None),
        Value::Number(n) => n.as_i64().map(Some).ok_or_else(|| ApiError::bad(k, format!("{k} must be an integer"))),
        _ => Err(ApiError::bad(k, format!("{k} must be an integer"))),
    }
}

fn flag(v: &Value, k: &'static str) -> Result<Option<bool>, ApiError> {
    match &v[k] {
        Value::Null => Ok(None),
        Value::Bool(b) => Ok(Some(*b)),
        _ => Err(ApiError::bad(k, format!("{k} must be a boolean"))),
    }
}

/// The fields both endpoints share: sampling, length, stop, stream.
fn common(v: &Value, d: &Defaults, prompt: Prompt) -> Result<Gen, ApiError> {
    if !v.is_object() {
        return Err(ApiError::bad("body", "the request body must be a JSON object"));
    }
    if let Some(n) = int(v, "n")? {
        if n != 1 {
            return Err(ApiError::bad("n", "only n = 1 is supported"));
        }
    }
    if v["logprobs"].as_bool() == Some(true) || v["logprobs"].is_number() {
        return Err(ApiError::bad("logprobs", "logprobs are not supported"));
    }
    if v.get("best_of").is_some_and(|b| b.as_i64() != Some(1) && !b.is_null()) {
        return Err(ApiError::bad("best_of", "only best_of = 1 is supported"));
    }
    let format = constrain::parse_response_format(&v["response_format"])
        .map_err(|e| ApiError::bad("response_format", format!("response_format: {e}")))?
        .map(Arc::new);
    let mut p = d.params.clone();
    if let Some(x) = num(v, "temperature", 0.0, 2.0)? {
        p.temperature = x as f32;
    }
    if let Some(x) = num(v, "top_p", 0.0, 1.0)? {
        if x == 0.0 {
            return Err(ApiError::bad("top_p", "top_p must be above 0"));
        }
        p.top_p = x as f32;
    }
    if let Some(x) = int(v, "top_k")? {
        if x < 0 {
            return Err(ApiError::bad("top_k", "top_k must be 0 (off) or more"));
        }
        p.top_k = x as usize;
    }
    if let Some(x) = num(v, "min_p", 0.0, 1.0)? {
        p.min_p = x as f32;
    }
    if let Some(x) = num(v, "presence_penalty", -2.0, 2.0)? {
        p.presence_penalty = x as f32;
    }
    if let Some(x) = num(v, "frequency_penalty", -2.0, 2.0)? {
        p.frequency_penalty = x as f32;
    }
    if let Some(s) = int(v, "seed")? {
        p.seed = Some(s as u64);
    }
    match &v["logit_bias"] {
        Value::Null => {}
        Value::Object(m) => {
            for (k, b) in m {
                let t = k.parse::<i32>().ok().filter(|&t| t >= 0)
                    .ok_or_else(|| ApiError::bad("logit_bias", format!("logit_bias key {k:?} is not a token id")))?;
                let b = b.as_f64().filter(|b| (-100.0..=100.0).contains(b))
                    .ok_or_else(|| ApiError::bad("logit_bias", "logit_bias values must be between -100 and 100"))?;
                p.logit_bias.push((t, b as f32));
            }
        }
        _ => return Err(ApiError::bad("logit_bias", "logit_bias must be an object")),
    }
    // `max_completion_tokens` replaces `max_tokens` in the chat API.
    let mut max_tokens = None;
    for k in ["max_tokens", "max_completion_tokens"] {
        if let Some(n) = int(v, k)? {
            if n < 1 {
                return Err(ApiError::bad(k, format!("{k} must be at least 1")));
            }
            max_tokens = Some(n as usize);
        }
    }
    let stop = match &v["stop"] {
        Value::Null => Vec::new(),
        Value::String(s) => vec![s.clone()],
        Value::Array(a) => a.iter().map(|s| s.as_str().map(str::to_string))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| ApiError::bad("stop", "stop must be a string or an array of strings"))?,
        _ => return Err(ApiError::bad("stop", "stop must be a string or an array of strings")),
    };
    let stop: Vec<String> = stop.into_iter().filter(|s| !s.is_empty()).collect();
    if stop.len() > MAX_STOP {
        return Err(ApiError::bad("stop", format!("at most {MAX_STOP} stop strings")));
    }
    let stream = flag(v, "stream")?.unwrap_or(false);
    let include_usage = stream && v["stream_options"]["include_usage"].as_bool() == Some(true);
    Ok(Gen { prompt, stream, include_usage, max_tokens, params: p, stop, format, tools: None })
}

/// A message's text: a string, null (an assistant message with only
/// tool calls), or an array of `{"type": "text", "text"}` parts.
fn content(m: &Value, i: usize) -> Result<String, ApiError> {
    match &m["content"] {
        Value::String(s) => Ok(s.clone()),
        Value::Null => Ok(String::new()),
        Value::Array(parts) => {
            let mut s = String::new();
            for part in parts {
                match (part["type"].as_str(), part["text"].as_str()) {
                    (Some("text"), Some(t)) => s += t,
                    (Some(t), _) if t != "text" => {
                        return Err(ApiError::bad("messages", format!(
                            "messages[{i}]: content part type {t} is not supported (text only)")))
                    }
                    _ => return Err(ApiError::bad("messages", format!("messages[{i}]: bad content part"))),
                }
            }
            Ok(s)
        }
        _ => Err(ApiError::bad("messages", format!("messages[{i}].content must be a string or an array"))),
    }
}

/// `POST /v1/chat/completions`.
pub fn parse_chat(v: &Value, d: &Defaults) -> Result<Gen, ApiError> {
    let Some(list) = v["messages"].as_array() else {
        return Err(ApiError::bad("messages", "messages must be an array"));
    };
    if list.is_empty() {
        return Err(ApiError::bad("messages", "messages must not be empty"));
    }
    let tool_err = |e: ToolError| ApiError::bad(e.param, e.message);
    let tool_list = tools::parse_tools(&v["tools"]).map_err(tool_err)?;
    let choice = tools::parse_tool_choice(&v["tool_choice"], &tool_list).map_err(tool_err)?;
    let parallel = flag(v, "parallel_tool_calls")?.unwrap_or(true);
    let plan = tools::plan(d.kind, &tool_list, &choice, parallel).map_err(tool_err)?;
    let mut messages = Vec::with_capacity(list.len());
    for (i, m) in list.iter().enumerate() {
        let role = match m["role"].as_str() {
            Some("system" | "developer") => Role::System,
            Some("user") => Role::User,
            Some("assistant") => Role::Assistant,
            Some("tool") => Role::Tool,
            Some(r) => {
                return Err(ApiError::bad("messages", format!("messages[{i}]: role {r} is not supported \
                                                               (system, developer, user, assistant, tool)")))
            }
            None => return Err(ApiError::bad("messages", format!("messages[{i}] has no role"))),
        };
        let mut msg = Message::new(role, content(m, i)?);
        if role == Role::Assistant {
            msg.tool_calls = tools::parse_message_calls(&m["tool_calls"], i).map_err(tool_err)?;
        }
        if role == Role::Tool {
            msg.tool_call_id = m["tool_call_id"].as_str().map(str::to_string);
        }
        messages.push(msg);
    }
    let mut think = d.think;
    if let Some(t) = v["chat_template_kwargs"]["enable_thinking"].as_bool() {
        think = t;
    }
    let mut g = common(v, d, Prompt::Chat { messages, think })?;
    if plan.calls() && g.format.is_some() {
        return Err(ApiError::bad("response_format", "response_format with tools is not supported \
                                                     (use tool_choice none, or no tools)"));
    }
    // A constrained answer is the JSON (or the calls) alone: no think
    // block before it.
    if g.format.is_some() || !plan.think {
        g.prompt = match g.prompt {
            Prompt::Chat { messages, .. } => Prompt::Chat { messages, think: false },
            p => p,
        };
    }
    if plan.prompt {
        g.tools = Some(ToolReq { tools: tool_list, plan });
    }
    Ok(g)
}

/// `POST /v1/completions`: a string, a one-string array, or token ids.
pub fn parse_completion(v: &Value, d: &Defaults) -> Result<Gen, ApiError> {
    let bad = || ApiError::bad("prompt", "prompt must be a string, one string in an array, or token ids");
    let prompt = match &v["prompt"] {
        Value::String(s) => Prompt::Text(s.clone()),
        Value::Array(a) if a.len() == 1 && a[0].is_string() => Prompt::Text(a[0].as_str().unwrap().to_string()),
        Value::Array(a) if a.len() > 1 && a.iter().all(Value::is_string) => {
            return Err(ApiError::bad("prompt", "one prompt per request (batched prompts are not supported)"))
        }
        Value::Array(a) => Prompt::Tokens(a.iter()
            .map(|t| t.as_i64().filter(|&t| (0..=i32::MAX as i64).contains(&t)).map(|t| t as i32))
            .collect::<Option<Vec<_>>>().ok_or_else(bad)?),
        _ => return Err(bad()),
    };
    if v["echo"].as_bool() == Some(true) {
        return Err(ApiError::bad("echo", "echo is not supported"));
    }
    if v["suffix"].as_str().is_some_and(|s| !s.is_empty()) {
        return Err(ApiError::bad("suffix", "suffix is not supported"));
    }
    let mut g = common(v, d, prompt)?;
    // The legacy API defaults to 16 tokens.
    g.max_tokens = g.max_tokens.or(Some(16));
    Ok(g)
}

/// How a request's prompt was served, and how fast.
#[derive(Clone, Debug, Default)]
pub struct Timings {
    pub prompt_n: usize,
    /// Prompt tokens already in the slot's KV cache (not prefilled).
    pub cache_n: usize,
    pub prompt_ms: f64,
    pub predicted_n: usize,
    pub predicted_ms: f64,
    pub slot: usize,
    /// Expert bytes read from disk per decode token, and the hot-tier
    /// hit rate, while this request ran (with several slots decoding,
    /// shared with the others).
    pub disk_mib_per_token: Option<f64>,
    pub hot_hit_rate: Option<f64>,
    /// `response_format`: the masks' cost.
    pub constrain: Option<constrain::Stats>,
}

impl Timings {
    /// llama-server's `timings` object, plus streammoe's I/O figures.
    pub fn to_json(&self) -> Value {
        let new = self.prompt_n - self.cache_n;
        json!({
            "prompt_n": new,
            "cache_n": self.cache_n,
            "prompt_ms": self.prompt_ms,
            "prompt_per_second": new as f64 / (self.prompt_ms / 1e3).max(1e-9),
            "predicted_n": self.predicted_n,
            "predicted_ms": self.predicted_ms,
            "predicted_per_second": self.predicted_n as f64 / (self.predicted_ms / 1e3).max(1e-9),
            "slot": self.slot,
            "disk_mib_per_token": self.disk_mib_per_token,
            "hot_hit_rate": self.hot_hit_rate,
            "constrain": self.constrain.map(|c| json!({
                "steps": c.steps,
                "walks": c.walks,
                "mask_ms_per_token": c.total_ms / c.steps.max(1) as f64,
                "mask_ms_max": c.max_ms,
            })),
        })
    }
}

pub fn usage(t: &Timings) -> Value {
    json!({
        "prompt_tokens": t.prompt_n,
        "completion_tokens": t.predicted_n,
        "total_tokens": t.prompt_n + t.predicted_n,
        "prompt_tokens_details": {"cached_tokens": t.cache_n},
    })
}

/// The identity of one response: every chunk repeats it.
pub struct Head<'a> {
    pub id: &'a str,
    pub created: u64,
    pub model: &'a str,
}

/// A whole `chat.completion`. With tool calls: `message.tool_calls`,
/// and `content` null when the answer wrote nothing before them.
pub fn chat_response(h: &Head, content: &str, reasoning: Option<&str>, calls: &[ToolCall], finish: &str,
                     t: &Timings) -> Value {
    let mut message = json!({"role": "assistant", "content": content});
    if let Some(r) = reasoning {
        message["reasoning_content"] = json!(r);
    }
    if !calls.is_empty() {
        if content.is_empty() {
            message["content"] = Value::Null;
        }
        message["tool_calls"] = calls.iter().map(ToolCall::to_json).collect();
    }
    json!({
        "id": h.id,
        "object": "chat.completion",
        "created": h.created,
        "model": h.model,
        "choices": [{"index": 0, "message": message, "logprobs": null, "finish_reason": finish}],
        "usage": usage(t),
        "timings": t.to_json(),
    })
}

/// A streamed call's first delta: its index, id and name, no arguments
/// yet.
pub fn tool_call_start(index: usize, id: &str, name: &str) -> Value {
    json!({"tool_calls": [{"index": index, "id": id, "type": "function",
                           "function": {"name": name, "arguments": ""}}]})
}

/// More of a streamed call's arguments.
pub fn tool_call_args(index: usize, json_piece: &str) -> Value {
    json!({"tool_calls": [{"index": index, "function": {"arguments": json_piece}}]})
}

/// The streamed chat delta of one call-parser event.
pub fn tool_delta(e: tools::Event) -> Value {
    match e {
        tools::Event::Content(c) => json!({"content": c}),
        tools::Event::Start { index, id, name } => tool_call_start(index, &id, &name),
        tools::Event::Args { index, json } => tool_call_args(index, &json),
    }
}

/// One `chat.completion.chunk` with `delta`; `finish` on the last.
pub fn chat_chunk(h: &Head, delta: Value, finish: Option<&str>) -> Value {
    json!({
        "id": h.id,
        "object": "chat.completion.chunk",
        "created": h.created,
        "model": h.model,
        "choices": [{"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish}],
    })
}

/// A whole `text_completion`.
pub fn completion_response(h: &Head, text: &str, finish: &str, t: &Timings) -> Value {
    json!({
        "id": h.id,
        "object": "text_completion",
        "created": h.created,
        "model": h.model,
        "choices": [{"index": 0, "text": text, "logprobs": null, "finish_reason": finish}],
        "usage": usage(t),
        "timings": t.to_json(),
    })
}

/// One streamed `text_completion` piece.
pub fn completion_chunk(h: &Head, text: &str, finish: Option<&str>) -> Value {
    json!({
        "id": h.id,
        "object": "text_completion",
        "created": h.created,
        "model": h.model,
        "choices": [{"index": 0, "text": text, "logprobs": null, "finish_reason": finish}],
    })
}

/// The `include_usage` chunk: no choices, the usage.
pub fn usage_chunk(h: &Head, object: &str, t: &Timings) -> Value {
    json!({
        "id": h.id,
        "object": object,
        "created": h.created,
        "model": h.model,
        "choices": [],
        "usage": usage(t),
        "timings": t.to_json(),
    })
}

/// One server-sent event carrying `v`.
pub fn sse(v: &Value) -> String {
    format!("data: {v}\n\n")
}

/// The stream's end.
pub const SSE_DONE: &str = "data: [DONE]\n\n";

#[cfg(test)]
mod tests {
    use super::*;

    fn d() -> Defaults {
        Defaults { params: Params::default(), think: false, kind: Kind::Nemotron }
    }

    #[test]
    fn chat_request_fields() {
        let v = json!({
            "model": "x",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": [{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}]},
            ],
            "stream": true, "stream_options": {"include_usage": true},
            "max_completion_tokens": 50, "temperature": 0, "top_p": 0.9, "top_k": 5, "min_p": 0.1,
            "seed": 7, "stop": "END", "presence_penalty": 0.5, "n": 1,
            "logit_bias": {"42": -100},
        });
        let g = parse_chat(&v, &d()).unwrap();
        let Prompt::Chat { messages, think } = &g.prompt else { panic!() };
        assert_eq!(messages[1].content, "Hi there");
        assert_eq!(messages[0].role, Role::System);
        assert!(!think);
        assert!(g.stream && g.include_usage);
        assert_eq!(g.max_tokens, Some(50));
        assert_eq!((g.params.temperature, g.params.top_k, g.params.seed), (0.0, 5, Some(7)));
        assert_eq!(g.params.logit_bias, vec![(42, -100.0)]);
        assert_eq!(g.stop, vec!["END".to_string()]);
    }

    #[test]
    fn chat_defaults_and_thinking() {
        let v = json!({"messages": [{"role": "user", "content": "Hi"}],
                       "chat_template_kwargs": {"enable_thinking": true}});
        let g = parse_chat(&v, &d()).unwrap();
        assert_eq!(g.params, Params::default());
        assert!(matches!(g.prompt, Prompt::Chat { think: true, .. }));
        assert!(!g.stream && !g.include_usage);
        assert_eq!(g.max_tokens, None);
    }

    #[test]
    fn chat_request_errors() {
        let bad = |v: Value| parse_chat(&v, &d()).unwrap_err();
        let user = json!([{"role": "user", "content": "Hi"}]);
        assert_eq!(bad(json!({"messages": []})).param, Some("messages"));
        assert_eq!(bad(json!({})).param, Some("messages"));
        assert_eq!(bad(json!({"messages": user, "n": 2})).param, Some("n"));
        assert_eq!(bad(json!({"messages": user, "temperature": 3})).param, Some("temperature"));
        assert_eq!(bad(json!({"messages": user, "temperature": "hot"})).param, Some("temperature"));
        assert_eq!(bad(json!({"messages": user, "max_tokens": 0})).param, Some("max_tokens"));
        assert_eq!(bad(json!({"messages": user, "stop": [1]})).param, Some("stop"));
        assert_eq!(bad(json!({"messages": user, "tools": [{"type": "function"}]})).param, Some("tools"));
        assert_eq!(bad(json!({"messages": [{"role": "critic", "content": "x"}]})).param, Some("messages"));
        assert_eq!(bad(json!({"messages": user, "response_format": {"type": "grammar"}})).param,
                   Some("response_format"));
        let img = json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]);
        assert!(bad(json!({"messages": img})).message.contains("image_url"));
        let e = bad(json!({"messages": user, "n": 3}));
        assert_eq!(e.status, 400);
        assert_eq!(e.to_json()["error"]["type"], "invalid_request_error");
        // tools with tool_choice none are left out; null content is "".
        let ok = json!({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": null}],
                        "tools": [{"type": "function", "function": {"name": "f"}}], "tool_choice": "none"});
        let g = parse_chat(&ok, &d()).unwrap();
        assert!(g.tools.is_none());
    }

    #[test]
    fn response_format_requests() {
        let user = json!([{"role": "user", "content": "Hi"}]);
        // text and no response_format: free text, the same request as before.
        for rf in [Value::Null, json!({"type": "text"})] {
            let mut v = json!({"messages": user});
            if !rf.is_null() {
                v["response_format"] = rf;
            }
            assert_eq!(parse_chat(&v, &d()).unwrap().format, None);
        }
        // json_object: any object, and thinking is off for it.
        let v = json!({"messages": user, "response_format": {"type": "json_object"},
                       "chat_template_kwargs": {"enable_thinking": true}});
        let g = parse_chat(&v, &d()).unwrap();
        let f = g.format.expect("a grammar");
        assert!(f.matches(br#"{"a":[1]}"#) && !f.matches(b"[1]"));
        assert!(matches!(g.prompt, Prompt::Chat { think: false, .. }));
        let think = Defaults { think: true, ..d() };
        assert!(matches!(parse_chat(&v, &think).unwrap().prompt, Prompt::Chat { think: false, .. }));
        // json_schema, strict, on both endpoints.
        let rf = json!({"type": "json_schema", "json_schema": {"name": "city", "strict": true, "schema": {
            "type": "object", "properties": {"city": {"type": "string"}, "pop": {"type": "integer"}},
            "required": ["city", "pop"], "additionalProperties": false}}});
        let f = parse_chat(&json!({"messages": user, "response_format": rf}), &d()).unwrap().format.unwrap();
        assert!(f.matches(br#"{"city":"Oslo","pop":709000}"#) && !f.matches(br#"{"pop":1,"city":"Oslo"}"#));
        let c = parse_completion(&json!({"prompt": "x", "response_format": rf}), &d()).unwrap();
        assert!(c.format.is_some());
        // 400s: an unsupported keyword under strict, a bad type, a
        // missing schema; the message says where.
        let bad = |rf: Value| parse_chat(&json!({"messages": user, "response_format": rf}), &d()).unwrap_err();
        let e = bad(json!({"type": "json_schema", "json_schema": {"name": "x", "strict": true, "schema": {
            "type": "object", "properties": {"email": {"type": "string", "format": "email"}}}}}));
        assert_eq!((e.status, e.param), (400, Some("response_format")));
        assert!(e.message.contains("/json_schema/schema/properties/email/format") && e.message.contains("not supported"),
                "{}", e.message);
        for rf in [json!({"type": "grammar"}), json!({"type": "json_schema"}), json!("json"),
                   json!({"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "wat"}}}),
                   json!({"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "string", "minLength": 5,
                          "maxLength": 1}}})] {
            assert_eq!(bad(rf.clone()).param, Some("response_format"), "{rf}");
        }
        // Not strict: the unsupported keyword is ignored.
        let lax = json!({"type": "json_schema", "json_schema": {"name": "x", "schema": {
            "type": "string", "pattern": "^a"}}});
        assert!(parse_chat(&json!({"messages": user, "response_format": lax}), &d()).unwrap().format.is_some());
        let e = parse_completion(&json!({"prompt": "x", "response_format": {"type": "json_object", "schema": 5}}), &d());
        assert_eq!(e.unwrap_err().param, Some("response_format"));
    }

    #[test]
    fn constrain_timings() {
        let t = Timings { constrain: Some(constrain::Stats { steps: 4, walks: 2, total_ms: 2.0, max_ms: 1.5 }),
                          ..Timings::default() };
        let j = t.to_json();
        assert_eq!(j["constrain"]["mask_ms_per_token"], 0.5);
        assert_eq!(j["constrain"]["walks"], 2);
        assert!(Timings::default().to_json()["constrain"].is_null());
    }

    #[test]
    fn completion_prompts() {
        let g = parse_completion(&json!({"prompt": "Once"}), &d()).unwrap();
        assert_eq!(g.prompt, Prompt::Text("Once".into()));
        assert_eq!(g.max_tokens, Some(16));
        let g = parse_completion(&json!({"prompt": ["Once"], "max_tokens": 5}), &d()).unwrap();
        assert_eq!((g.prompt, g.max_tokens), (Prompt::Text("Once".into()), Some(5)));
        let g = parse_completion(&json!({"prompt": [1, 2, 3]}), &d()).unwrap();
        assert_eq!(g.prompt, Prompt::Tokens(vec![1, 2, 3]));
        assert!(parse_completion(&json!({"prompt": ["a", "b"]}), &d()).is_err());
        assert!(parse_completion(&json!({"prompt": [-1]}), &d()).is_err());
        assert!(parse_completion(&json!({"prompt": 5}), &d()).is_err());
        assert!(parse_completion(&json!({"prompt": "x", "echo": true}), &d()).is_err());
    }

    #[test]
    fn response_shapes() {
        let h = Head { id: "chatcmpl-1", created: 9, model: "m" };
        let t = Timings { prompt_n: 10, cache_n: 4, predicted_n: 3, ..Timings::default() };
        let r = chat_response(&h, "Hi", None, &[], "stop", &t);
        assert_eq!(r["object"], "chat.completion");
        assert_eq!(r["choices"][0]["message"], json!({"role": "assistant", "content": "Hi"}));
        assert_eq!(r["choices"][0]["finish_reason"], "stop");
        assert_eq!(r["usage"]["total_tokens"], 13);
        assert_eq!(r["usage"]["prompt_tokens_details"]["cached_tokens"], 4);
        assert_eq!(r["timings"]["prompt_n"], 6);
        let r = completion_response(&h, "x", "length", &t);
        assert_eq!((r["object"].as_str(), r["choices"][0]["text"].as_str()), (Some("text_completion"), Some("x")));
    }

    fn weather_tools() -> Value {
        json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather in a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}},
               {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}])
    }

    #[test]
    fn tool_requests() {
        let user = json!([{"role": "user", "content": "Weather in Paris?"}]);
        let call = b"<tool_call>\n<function=get_time>\n</function>\n</tool_call>";
        // auto (the default): the tools are listed, a call is constrained
        // once it starts, thinking stays as asked.
        let v = json!({"messages": user, "tools": weather_tools(), "chat_template_kwargs": {"enable_thinking": true}});
        let g = parse_chat(&v, &d()).unwrap();
        let r = g.tools.as_ref().unwrap();
        assert_eq!(r.tools.len(), 2);
        assert!(r.plan.prompt && r.plan.trigger.is_some() && r.plan.start.is_none());
        assert!(matches!(g.prompt, Prompt::Chat { think: true, .. }));
        // required: constrained from the start, no think block.
        let v = json!({"messages": user, "tools": weather_tools(), "tool_choice": "required",
                       "chat_template_kwargs": {"enable_thinking": true}});
        let g = parse_chat(&v, &d()).unwrap();
        let start = g.tools.as_ref().unwrap().plan.start.clone().unwrap();
        assert!(start.matches(call) && !start.matches(b"Hello"));
        let two = [&call[..], b"\n", &call[..]].concat();
        assert!(start.matches(&two));
        assert!(matches!(g.prompt, Prompt::Chat { think: false, .. }));
        // parallel_tool_calls false: one call.
        let v = json!({"messages": user, "tools": weather_tools(), "tool_choice": "required",
                       "parallel_tool_calls": false});
        let start = parse_chat(&v, &d()).unwrap().tools.unwrap().plan.start.unwrap();
        assert!(start.matches(call) && !start.matches(&two));
        // A named function: only it.
        let v = json!({"messages": user, "tools": weather_tools(),
                       "tool_choice": {"type": "function", "function": {"name": "get_weather"}}});
        let start = parse_chat(&v, &d()).unwrap().tools.unwrap().plan.start.unwrap();
        assert!(!start.matches(call));
        assert!(start.matches(b"<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"));
        // none: a plain request.
        let v = json!({"messages": user, "tools": weather_tools(), "tool_choice": "none"});
        assert!(parse_chat(&v, &d()).unwrap().tools.is_none());
        // History: an assistant message's calls and the tool results.
        let v = json!({"tools": weather_tools(), "messages": [
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "sunny"}]}]});
        let g = parse_chat(&v, &d()).unwrap();
        let Prompt::Chat { messages, .. } = &g.prompt else { panic!() };
        assert_eq!(messages[1].tool_calls[0].name, "get_weather");
        assert_eq!(messages[1].tool_calls[0].id, "call_1");
        assert_eq!((messages[2].role, messages[2].content.as_str()), (Role::Tool, "sunny"));
        assert_eq!(messages[2].tool_call_id.as_deref(), Some("call_1"));
    }

    #[test]
    fn tool_request_errors() {
        let user = json!([{"role": "user", "content": "Hi"}]);
        let bad = |extra: Value| {
            let mut v = json!({"messages": user});
            for (k, x) in extra.as_object().unwrap() {
                v[k] = x.clone();
            }
            parse_chat(&v, &d()).unwrap_err()
        };
        let t = weather_tools();
        for (extra, param) in [
            (json!({"tools": {"type": "function"}}), "tools"),
            (json!({"tools": [{"type": "function", "function": {"name": "has space"}}]}), "tools"),
            (json!({"tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object",
                    "properties": {"x": {"type": "wat"}}}}}]}), "tools"),
            (json!({"tools": t, "tool_choice": "maybe"}), "tool_choice"),
            (json!({"tools": t, "tool_choice": {"type": "function", "function": {"name": "nope"}}}), "tool_choice"),
            (json!({"tool_choice": "required"}), "tool_choice"),
            (json!({"tools": t, "parallel_tool_calls": "yes"}), "parallel_tool_calls"),
            (json!({"tools": t, "response_format": {"type": "json_object"}}), "response_format"),
        ] {
            let e = bad(extra.clone());
            assert_eq!((e.status, e.param), (400, Some(param)), "{extra}: {}", e.message);
        }
        let e = bad(json!({"tools": t, "tool_choice": {"type": "function", "function": {"name": "nope"}}}));
        assert!(e.message.contains("nope"), "{}", e.message);
        // A call in the history whose arguments are not a JSON object.
        let v = json!({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": null,
            "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{not json"}}]}]});
        assert_eq!(parse_chat(&v, &d()).unwrap_err().param, Some("messages"));
        // Qwen3-Next's template has no tool calls here.
        let plain = Defaults { kind: Kind::Plain, ..d() };
        let e = parse_chat(&json!({"messages": user, "tools": t}), &plain).unwrap_err();
        assert_eq!(e.param, Some("tools"));
        // But tool_choice none works there too.
        assert!(parse_chat(&json!({"messages": user, "tools": t, "tool_choice": "none"}), &plain).is_ok());
    }

    /// The non-streamed message, and the streamed deltas an OpenAI
    /// client assembles (by index), give the same calls.
    #[test]
    fn tool_call_response_shapes() {
        let h = Head { id: "chatcmpl-1", created: 9, model: "m" };
        let t = Timings::default();
        let tl = tools::parse_tools(&weather_tools()).unwrap();
        let text = "Checking.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
                    <parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n\
                    <function=get_time>\n</function>\n</tool_call>";
        let (content, calls) = tools::parse_calls(text, &tl);
        let r = chat_response(&h, &content, None, &calls, "tool_calls", &t);
        let m = &r["choices"][0]["message"];
        assert_eq!(r["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(m["content"], "Checking.");
        let tc = m["tool_calls"].as_array().unwrap();
        assert_eq!(tc.len(), 2);
        assert_eq!(tc[0]["type"], "function");
        assert_eq!(tc[0]["function"]["name"], "get_weather");
        let args: Value = serde_json::from_str(tc[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args, json!({"city": "Paris", "unit": "celsius"}));
        assert_eq!(tc[1]["function"]["arguments"], "{}");
        assert!(tc[0]["id"].as_str().unwrap().starts_with("call_"));
        // Calls only: content is null.
        let r = chat_response(&h, "", None, &calls, "tool_calls", &t);
        assert!(r["choices"][0]["message"]["content"].is_null());
        // Streamed, in small pieces.
        let mut p = tools::CallParser::new(&tl);
        let mut deltas = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        for c in chars.chunks(5) {
            deltas.extend(p.feed(&c.iter().collect::<String>()).into_iter().map(tool_delta));
        }
        deltas.extend(p.finish().into_iter().map(tool_delta));
        let (mut content, mut got): (String, Vec<Value>) = (String::new(), Vec::new());
        for d in &deltas {
            let chunk = sse(&chat_chunk(&h, d.clone(), None));
            let back: Value = serde_json::from_str(&chunk[6..]).unwrap();
            let delta = &back["choices"][0]["delta"];
            if let Some(c) = delta["content"].as_str() {
                content += c;
            }
            for c in delta["tool_calls"].as_array().into_iter().flatten() {
                let i = c["index"].as_u64().unwrap() as usize;
                if i == got.len() {
                    // The first delta of a call: id, type, name.
                    assert!(c["id"].is_string() && c["type"] == "function" && c["function"]["name"].is_string());
                    got.push(json!({"id": c["id"], "type": "function", "function": {
                        "name": c["function"]["name"], "arguments": ""}}));
                }
                let a = got[i]["function"]["arguments"].as_str().unwrap().to_string()
                    + c["function"]["arguments"].as_str().unwrap_or("");
                got[i]["function"]["arguments"] = json!(a);
            }
        }
        assert_eq!(content, "Checking.");
        let want: Vec<Value> = p.calls().iter().map(ToolCall::to_json).collect();
        assert_eq!(got, want);
        assert_eq!(got.len(), 2);
        let s = tool_call_start(0, "call_x", "f");
        assert_eq!(s, json!({"tool_calls": [{"index": 0, "id": "call_x", "type": "function",
                                             "function": {"name": "f", "arguments": ""}}]}));
    }

    #[test]
    fn sse_chunk_format() {
        let h = Head { id: "chatcmpl-1", created: 9, model: "m" };
        let c = chat_chunk(&h, json!({"content": "Hel"}), None);
        let s = sse(&c);
        assert!(s.starts_with("data: {") && s.ends_with("}\n\n"));
        assert!(!s[6..s.len() - 2].contains('\n'), "one line per event");
        let back: Value = serde_json::from_str(&s[6..]).unwrap();
        assert_eq!(back["object"], "chat.completion.chunk");
        assert_eq!(back["choices"][0]["delta"]["content"], "Hel");
        assert!(back["choices"][0]["finish_reason"].is_null());
        let end = chat_chunk(&h, json!({}), Some("length"));
        assert_eq!(end["choices"][0]["finish_reason"], "length");
        let u = usage_chunk(&h, "chat.completion.chunk", &Timings::default());
        assert_eq!(u["choices"], json!([]));
        assert_eq!(SSE_DONE, "data: [DONE]\n\n");
        // A newline in the text stays escaped inside the JSON line.
        assert!(!sse(&chat_chunk(&h, json!({"content": "a\nb"}), None))[6..].trim_end().contains('\n'));
    }
}
