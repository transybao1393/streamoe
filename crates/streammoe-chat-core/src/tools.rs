//! Tool calling, OpenAI style: the request's `tools` and `tool_choice`
//! ([`parse_tools`], [`parse_tool_choice`]), what a request does with
//! them ([`plan`]), and the calls read back out of the answer
//! ([`CallParser`], streaming or whole).
//!
//! The models this crate serves write tool calls in one XML format,
//! the one their chat templates (`chat_template.jinja` of
//! Qwen3.6 / Qwen3.8 and NVIDIA-Nemotron-3-Nano) define:
//!
//! ```text
//! <tool_call>
//! <function=get_weather>
//! <parameter=city>
//! Paris
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! A string parameter's value is raw text, any other value JSON. The
//! tool list in the system turn differs by family (Qwen: one JSON
//! object per tool; Nemotron-H: XML); [`crate::template::render_tools`]
//! writes each as its template does.
//!
//! What each `tool_choice` does ([`plan`]):
//!
//! - `auto` (the default with tools): the tools are in the prompt and
//!   the model writes freely (a think block too, when on); once it
//!   writes `<tool_call>` outside the think block, the rest of the call
//!   is constrained ([`crate::answer::Answer::tool_trigger`]): one of
//!   the tools' names, then arguments that validate against its
//!   parameters, then `</tool_call>`; after it another call
//!   (`parallel_tool_calls`) or the end.
//! - `required`: the answer is one call or more (one without
//!   `parallel_tool_calls`), constrained from its first token. No think
//!   block.
//! - a named function (`{"type": "function", "function": {"name"}}`):
//!   exactly one call of that function, constrained from its first
//!   token; every tool is still in the prompt. No think block.
//! - `none`: no tools in the prompt, no constraint: the request is a
//!   plain chat request.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Map, Value, json};

use crate::constrain::{CallStart, Grammar, SchemaError, ToolSpec, raw_string_param};
use crate::template::Kind;

/// A function the model may call.
#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    /// Its name (`[A-Za-z0-9_-]{1,64}`).
    pub name: String,
    /// Its parameters' JSON schema (an object schema; `null`: none).
    pub parameters: Value,
    /// The request's tool object as given (`{"type": "function",
    /// "function": {...}}`), which the templates render.
    pub raw: Value,
}

impl Tool {
    /// A tool from its parts.
    pub fn function(name: &str, description: &str, parameters: Value) -> Self {
        let raw = json!({"type": "function", "function": {
            "name": name, "description": description, "parameters": parameters}});
        Self { name: name.into(), parameters, raw }
    }

    /// The `function` object (what Nemotron-H's template lists).
    pub fn function_obj(&self) -> &Value {
        match self.raw.get("function") {
            Some(f) if f.is_object() => f,
            _ => &self.raw,
        }
    }
}

/// A call the model made (or made earlier, in a conversation's
/// history).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ToolCall {
    /// `call_...`: the tool message answering it names it.
    pub id: String,
    /// The function's name.
    pub name: String,
    /// The arguments, a JSON object as text.
    pub arguments: String,
}

impl ToolCall {
    /// OpenAI's shape: `{id, type: "function", function: {name,
    /// arguments}}`.
    pub fn to_json(&self) -> Value {
        json!({"id": self.id, "type": "function", "function": {"name": self.name, "arguments": self.arguments}})
    }
}

/// `tool_choice`.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum ToolChoice {
    /// The model decides (the default with tools).
    #[default]
    Auto,
    /// No tool calls; the tools are left out of the prompt.
    None,
    /// At least one call.
    Required,
    /// Exactly one call of this function.
    Function(String),
}

/// A tool-calling error in a request: the field and why.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolError {
    /// `tools`, `tool_choice` or `messages`.
    pub param: &'static str,
    /// What is wrong.
    pub message: String,
}

impl std::fmt::Display for ToolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.param, self.message)
    }
}

impl std::error::Error for ToolError {}

fn terr(param: &'static str, message: impl Into<String>) -> ToolError {
    ToolError { param, message: message.into() }
}

/// OpenAI's function names: 1–64 of `A-Z a-z 0-9 _ -`.
fn valid_name(n: &str) -> bool {
    (1..=64).contains(&n.len()) && n.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// The request's `tools` (null or absent: none). Each is `{"type":
/// "function", "function": {"name", "description", "parameters"}}`;
/// the parameters are checked by [`plan`].
pub fn parse_tools(v: &Value) -> Result<Vec<Tool>, ToolError> {
    let list = match v {
        Value::Null => return Ok(Vec::new()),
        Value::Array(a) => a,
        _ => return Err(terr("tools", "tools must be an array")),
    };
    let mut out: Vec<Tool> = Vec::with_capacity(list.len());
    for (i, t) in list.iter().enumerate() {
        if t["type"] != "function" {
            return Err(terr("tools", format!("tools[{i}].type must be \"function\"")));
        }
        let f = &t["function"];
        if !f.is_object() {
            return Err(terr("tools", format!("tools[{i}].function must be an object")));
        }
        let Some(name) = f["name"].as_str() else {
            return Err(terr("tools", format!("tools[{i}].function.name is required")));
        };
        if !valid_name(name) {
            return Err(terr("tools", format!(
                "tools[{i}].function.name {name:?} must be 1-64 letters, digits, underscores or dashes")));
        }
        if out.iter().any(|o| o.name == name) {
            return Err(terr("tools", format!("tools[{i}]: two tools are named {name:?}")));
        }
        if !(f["description"].is_null() || f["description"].is_string()) {
            return Err(terr("tools", format!("tools[{i}].function.description must be a string")));
        }
        let parameters = f.get("parameters").cloned().unwrap_or(Value::Null);
        if !(parameters.is_null() || parameters.is_object()) {
            return Err(terr("tools", format!("tools[{i}].function.parameters must be a JSON schema object")));
        }
        out.push(Tool { name: name.into(), parameters, raw: t.clone() });
    }
    Ok(out)
}

/// The request's `tool_choice` (null or absent: `auto`).
pub fn parse_tool_choice(v: &Value, tools: &[Tool]) -> Result<ToolChoice, ToolError> {
    let c = match v {
        Value::Null => ToolChoice::Auto,
        Value::String(s) => match s.as_str() {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            _ => return Err(terr("tool_choice", format!("tool_choice {s:?} is not one of auto, none, required"))),
        },
        Value::Object(_) => {
            let name = v["function"]["name"].as_str().filter(|_| v["type"] == "function")
                .ok_or_else(|| terr("tool_choice", "tool_choice must be auto, none, required or \
                                                    {\"type\": \"function\", \"function\": {\"name\": ...}}"))?;
            ToolChoice::Function(name.into())
        }
        _ => return Err(terr("tool_choice", "tool_choice must be a string or an object")),
    };
    match &c {
        ToolChoice::Required | ToolChoice::Function(_) if tools.is_empty() => {
            Err(terr("tool_choice", "tool_choice needs tools"))
        }
        ToolChoice::Function(n) if !tools.iter().any(|t| &t.name == n) => {
            Err(terr("tool_choice", format!("tool_choice names {n:?}, which is not in tools")))
        }
        _ => Ok(c),
    }
}

/// The `tool_calls` of a request's assistant message (null or absent:
/// none): `[{id, type: "function", function: {name, arguments}}]`,
/// arguments a JSON object as a string (or the object itself).
pub fn parse_message_calls(v: &Value, i: usize) -> Result<Vec<ToolCall>, ToolError> {
    let list = match v {
        Value::Null => return Ok(Vec::new()),
        Value::Array(a) => a,
        _ => return Err(terr("messages", format!("messages[{i}].tool_calls must be an array"))),
    };
    list.iter().enumerate().map(|(j, c)| {
        let at = format!("messages[{i}].tool_calls[{j}]");
        let f = &c["function"];
        let name = f["name"].as_str().ok_or_else(|| terr("messages", format!("{at}.function.name is required")))?;
        let arguments = match &f["arguments"] {
            Value::String(s) => {
                let parsed: Value = serde_json::from_str(s)
                    .map_err(|e| terr("messages", format!("{at}.function.arguments is not JSON: {e}")))?;
                if !parsed.is_object() {
                    return Err(terr("messages", format!("{at}.function.arguments must be a JSON object")));
                }
                s.clone()
            }
            o @ Value::Object(_) => o.to_string(),
            Value::Null => "{}".into(),
            _ => return Err(terr("messages", format!("{at}.function.arguments must be a JSON object string"))),
        };
        Ok(ToolCall { id: c["id"].as_str().unwrap_or_default().into(), name: name.into(), arguments })
    }).collect()
}

/// What one request does with its tools.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    /// List the tools in the prompt.
    pub prompt: bool,
    /// Constrain the answer from its first token (`required`, a named
    /// function).
    pub start: Option<Arc<Grammar>>,
    /// `auto`: constrain the rest of a call once the model writes
    /// `<tool_call>` ([`crate::answer::Answer::tool_trigger`]).
    pub trigger: Option<Arc<Grammar>>,
    /// A think block may open (off when the calls start the answer).
    pub think: bool,
}

impl Plan {
    /// Tool calls may come back (parse the answer with
    /// [`CallParser`]).
    pub fn calls(&self) -> bool {
        self.start.is_some() || self.trigger.is_some()
    }
}

/// What a request with `tools`, `choice` and `parallel`
/// (`parallel_tool_calls`) does on the model whose template is `kind`.
/// No tools or `none`: nothing (a plain request). An error names a tool
/// whose parameters cannot be constrained (the path is into `tools`),
/// or a template without tool calls ([`Kind::Plain`]: Qwen3-Next's
/// template is not on this machine to follow).
pub fn plan(kind: Kind, tools: &[Tool], choice: &ToolChoice, parallel: bool) -> Result<Plan, ToolError> {
    if tools.is_empty() || *choice == ToolChoice::None {
        return Ok(Plan { think: true, ..Plan::default() });
    }
    if kind == Kind::Plain {
        return Err(terr("tools", "tool calling is not supported for this model's chat template (Qwen3-Next)"));
    }
    let specs = |only: Option<&str>| -> Vec<ToolSpec<'_>> {
        tools.iter().filter(|t| only.is_none_or(|n| n == t.name))
            .map(|t| ToolSpec { name: &t.name, parameters: &t.parameters }).collect()
    };
    let py = kind == Kind::Nemotron;
    let at = |e: SchemaError| {
        // The path starts with the tool's index among those compiled.
        terr("tools", format!("tools{}: {}", e.path.replacen("/parameters", "].function.parameters", 1)
            .replacen('/', "[", 1), e.message))
    };
    let named = |name: &str| -> Result<Plan, ToolError> {
        let g = Grammar::tool_calls(&specs(Some(name)), CallStart::Open, false, py).map_err(|e| {
            let i = tools.iter().position(|t| t.name == name).unwrap_or(0);
            at(SchemaError { path: e.path.replacen("/0", &format!("/{i}"), 1), ..e })
        })?;
        Ok(Plan { prompt: true, start: Some(Arc::new(g)), trigger: None, think: false })
    };
    match choice {
        ToolChoice::None => unreachable!("handled above"),
        ToolChoice::Function(n) => named(n),
        ToolChoice::Required => {
            let g = Grammar::tool_calls(&specs(None), CallStart::Open, parallel, py).map_err(at)?;
            Ok(Plan { prompt: true, start: Some(Arc::new(g)), trigger: None, think: false })
        }
        ToolChoice::Auto => {
            let g = Grammar::tool_calls(&specs(None), CallStart::AfterOpen, parallel, py).map_err(at)?;
            Ok(Plan { prompt: true, start: None, trigger: Some(Arc::new(g)), think: true })
        }
    }
}

/// The tag that opens a call.
pub const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

/// A new call id: `call_` and 24 hex digits, unique in this process.
pub fn new_call_id() -> String {
    static N: AtomicU64 = AtomicU64::new(0);
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    let n = N.fetch_add(1, Ordering::Relaxed);
    let mix = |mut z: u64| {
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    };
    let a = mix(t ^ n.wrapping_mul(0x9e3779b97f4a7c15));
    format!("call_{:016x}{:08x}", a, mix(a ^ n) as u32)
}

/// What the answer's text turns into, piece by piece.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// Answer text (not a call).
    Content(String),
    /// A call starts: its index among the answer's calls, id and name.
    Start {
        /// 0 for the first call.
        index: usize,
        /// Its id ([`new_call_id`]).
        id: String,
        /// The function.
        name: String,
    },
    /// More of a call's arguments (JSON text; the pieces of one call
    /// concatenate to its `arguments`).
    Args {
        /// The call's index.
        index: usize,
        /// The next piece.
        json: String,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    /// Free text: looking for `<tool_call>`.
    Text,
    /// After `<tool_call>`: `<function=NAME>`.
    Head,
    /// In a call: a parameter or `</function>`.
    Params,
    /// After `</function>`: `</tool_call>`.
    Close,
}

/// Turns an answer's text (after the think block) into content and
/// tool calls, as it streams: feed it each piece, then
/// [`CallParser::finish`]. Each parameter's value is converted with its
/// tool's schema: a string parameter's raw text is a JSON string, any
/// other is parsed as JSON (Python's `True` / `False` / `None` too).
pub struct CallParser {
    params: HashMap<String, Value>,
    buf: String,
    mode: Mode,
    /// Whitespace after a call is not content.
    after_call: bool,
    calls: Vec<ToolCall>,
    /// Parameters of the current call so far.
    n_args: usize,
    content: String,
}

impl CallParser {
    /// A parser for calls of `tools`.
    pub fn new(tools: &[Tool]) -> Self {
        Self {
            params: tools.iter().map(|t| (t.name.clone(), t.parameters.clone())).collect(),
            buf: String::new(),
            mode: Mode::Text,
            after_call: false,
            calls: Vec::new(),
            n_args: 0,
            content: String::new(),
        }
    }

    /// The next piece of the answer's text: what it completes.
    pub fn feed(&mut self, piece: &str) -> Vec<Event> {
        self.buf.push_str(piece);
        let mut ev = Vec::new();
        while self.step(&mut ev, false) {}
        ev
    }

    /// The answer ended: the text held back (a partial `<tool_call>`,
    /// trailing whitespace). A call cut off before its `</tool_call>` is
    /// dropped (`calls` holds only complete ones).
    pub fn finish(&mut self) -> Vec<Event> {
        let mut ev = Vec::new();
        while self.step(&mut ev, true) {}
        if self.mode == Mode::Text && !self.buf.is_empty() {
            let t = std::mem::take(&mut self.buf);
            let t = if self.after_call { t.trim_start().to_string() } else { t };
            self.emit(&mut ev, t);
        }
        if self.mode != Mode::Text {
            // Cut off inside a call: it is not a call (one that only
            // misses its `</tool_call>` is).
            if self.mode == Mode::Params {
                self.calls.pop();
            }
            self.mode = Mode::Text;
            self.buf.clear();
        }
        ev
    }

    /// The complete calls so far.
    pub fn calls(&self) -> &[ToolCall] {
        &self.calls
    }

    /// The content so far (the text outside calls).
    pub fn content(&self) -> &str {
        &self.content
    }

    fn emit(&mut self, ev: &mut Vec<Event>, t: String) {
        if !t.is_empty() {
            self.after_call = false;
            self.content.push_str(&t);
            ev.push(Event::Content(t));
        }
    }

    /// One step; `false` when it needs more text.
    fn step(&mut self, ev: &mut Vec<Event>, last: bool) -> bool {
        match self.mode {
            Mode::Text => {
                if self.after_call {
                    let t = self.buf.trim_start();
                    if t.len() != self.buf.len() {
                        self.buf = t.to_string();
                    }
                    if self.buf.is_empty() {
                        return false;
                    }
                }
                if let Some(i) = self.buf.find(OPEN) {
                    let before = self.buf[..i].trim_end().to_string();
                    self.emit(ev, before);
                    self.buf.drain(..i + OPEN.len());
                    self.mode = Mode::Head;
                    return true;
                }
                if last {
                    return false;
                }
                // Hold back trailing whitespace and a partial tag: they
                // may come before a call.
                let mut hold = (1..OPEN.len()).rev().find(|&k| self.buf.ends_with(&OPEN[..k])).unwrap_or(0);
                let rest = &self.buf[..self.buf.len() - hold];
                hold += rest.len() - rest.trim_end().len();
                let emit = self.buf.len() - hold;
                if emit > 0 {
                    let t: String = self.buf.drain(..emit).collect();
                    self.emit(ev, t);
                }
                false
            }
            Mode::Head => {
                let t = self.buf.trim_start();
                const F: &str = "<function=";
                if t.len() < F.len() && F.starts_with(t) {
                    return false;
                }
                if !t.starts_with(F) {
                    return self.malformed(ev);
                }
                let Some(j) = t.find('>') else { return false };
                let name = t[F.len()..j].to_string();
                let skip = self.buf.len() - t.len() + j + 1;
                self.buf.drain(..skip);
                if self.buf.starts_with('\n') {
                    self.buf.remove(0);
                }
                let index = self.calls.len();
                let id = new_call_id();
                self.calls.push(ToolCall { id: id.clone(), name: name.clone(), arguments: String::new() });
                self.n_args = 0;
                self.mode = Mode::Params;
                ev.push(Event::Start { index, id, name });
                true
            }
            Mode::Params => {
                let t = self.buf.trim_start();
                const P: &str = "<parameter=";
                const END_F: &str = "</function>";
                if t.starts_with(P) {
                    let Some(j) = t.find('>') else { return false };
                    let key = t[P.len()..j].to_string();
                    let body = &t[j + 1..];
                    let body = body.strip_prefix('\n').unwrap_or(body);
                    // The value ends at the first `\n</parameter>\n` (the
                    // grammar's marker; at the very end of the answer the
                    // last newline may be missing).
                    const END_P: &str = "\n</parameter>";
                    let k = match body.find("\n</parameter>\n") {
                        Some(k) => k,
                        None if last && body.ends_with(END_P) => body.len() - END_P.len(),
                        None => return false,
                    };
                    let after = &body[k + END_P.len()..];
                    let raw = &body[..k];
                    let val = self.value(&key, raw);
                    let piece = format!("{}{}:{}", if self.n_args == 0 { "{" } else { "," },
                                        Value::String(key.clone()), val);
                    let used = self.buf.len() - after.len();
                    self.buf.drain(..used);
                    if self.buf.starts_with('\n') {
                        self.buf.remove(0);
                    }
                    self.n_args += 1;
                    self.args(ev, piece);
                    return true;
                }
                if t.starts_with(END_F) {
                    let skip = self.buf.len() - t.len() + END_F.len();
                    self.buf.drain(..skip);
                    let piece = if self.n_args == 0 { "{}" } else { "}" };
                    self.args(ev, piece.into());
                    self.mode = Mode::Close;
                    return true;
                }
                if (t.len() < P.len() && P.starts_with(t)) || (t.len() < END_F.len() && END_F.starts_with(t)) {
                    return false;
                }
                self.malformed(ev)
            }
            Mode::Close => {
                let t = self.buf.trim_start();
                if t.len() < CLOSE.len() && CLOSE.starts_with(t) {
                    return false;
                }
                if t.starts_with(CLOSE) {
                    let skip = self.buf.len() - t.len() + CLOSE.len();
                    self.buf.drain(..skip);
                } else {
                    // A call closed by `</function>` alone: keep it.
                    self.buf = t.to_string();
                }
                self.mode = Mode::Text;
                self.after_call = true;
                true
            }
        }
    }

    fn args(&mut self, ev: &mut Vec<Event>, json: String) {
        let index = self.calls.len() - 1;
        self.calls[index].arguments.push_str(&json);
        ev.push(Event::Args { index, json });
    }

    /// Not the call format after all (unconstrained text): the call is
    /// dropped and the rest is content.
    fn malformed(&mut self, ev: &mut Vec<Event>) -> bool {
        if self.mode != Mode::Head {
            self.calls.pop();
        }
        let t = format!("{OPEN}{}", std::mem::take(&mut self.buf));
        self.mode = Mode::Text;
        self.emit(ev, t);
        false
    }

    /// A parameter's value as JSON text.
    fn value(&self, key: &str, raw: &str) -> String {
        let name = &self.calls.last().expect("in a call").name;
        let schema = self.params.get(name).map(|p| &p["properties"][key]).filter(|s| !s.is_null());
        if schema.is_some_and(raw_string_param) {
            return Value::String(raw.into()).to_string();
        }
        let t = raw.trim();
        if let Ok(v) = serde_json::from_str::<Value>(t) {
            // A string schema'd as something else stays the text.
            return v.to_string();
        }
        match t {
            "True" => "true".into(),
            "False" => "false".into(),
            "None" => "null".into(),
            _ => Value::String(raw.into()).to_string(),
        }
    }
}

/// The content and the complete calls of a whole answer `text`.
pub fn parse_calls(text: &str, tools: &[Tool]) -> (String, Vec<ToolCall>) {
    let mut p = CallParser::new(tools);
    p.feed(text);
    p.finish();
    (p.content.clone(), p.calls.clone())
}

/// Python's `json.dumps(v)` (Jinja's `tojson` in Hugging Face chat
/// templates: `", "` and `": "` separators, non-ASCII kept).
pub(crate) fn py_json(v: &Value) -> String {
    let mut s = String::new();
    py_json_into(v, &mut s);
    s
}

fn py_json_into(v: &Value, s: &mut String) {
    match v {
        Value::Null => s.push_str("null"),
        Value::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => s.push_str(&py_number(n)),
        Value::String(t) => s.push_str(&Value::String(t.clone()).to_string()),
        Value::Array(a) => {
            s.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                py_json_into(x, s);
            }
            s.push(']');
        }
        Value::Object(m) => {
            s.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                s.push_str(&Value::String(k.clone()).to_string());
                s.push_str(": ");
                py_json_into(x, s);
            }
            s.push('}');
        }
    }
}

/// A JSON number as Python prints the value `json.loads` made of it
/// (an integer as is, a float as `repr`).
fn py_number(n: &serde_json::Number) -> String {
    if n.is_i64() || n.is_u64() {
        return n.to_string();
    }
    let x = n.as_f64().unwrap_or(0.0);
    py_float(x)
}

/// Python's `repr(float)`: the shortest digits, positional for
/// exponents −4..16, else `d.ddde±XX`.
fn py_float(x: f64) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let e = format!("{x:e}");
    let (mant, exp) = e.split_once('e').expect("exponent form");
    let exp: i32 = exp.parse().expect("an exponent");
    let (sign, mant) = match mant.strip_prefix('-') {
        Some(m) => ("-", m),
        None => ("", mant),
    };
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    if (-4..16).contains(&exp) {
        let n = digits.len() as i32;
        let body = if exp >= 0 {
            let int_len = (exp + 1) as usize;
            if digits.len() <= int_len {
                format!("{}{}.0", digits, "0".repeat(int_len - digits.len()))
            } else {
                format!("{}.{}", &digits[..int_len], &digits[int_len..])
            }
        } else {
            let _ = n;
            format!("0.{}{}", "0".repeat((-exp - 1) as usize), digits)
        };
        format!("{sign}{body}")
    } else {
        let m = if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits };
        format!("{sign}{m}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

/// Python's `str(v)` of the value `json.loads` made (Jinja's `string`
/// filter): `None`, `True`, a string as is, a list or dict as `repr`.
pub(crate) fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        _ => py_repr(v),
    }
}

fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True".into() } else { "False".into() },
        Value::Number(n) => py_number(n),
        Value::String(s) => py_repr_str(s),
        Value::Array(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(m) => format!("{{{}}}", m.iter().map(|(k, x)| format!("{}: {}", py_repr_str(k), py_repr(x)))
            .collect::<Vec<_>>().join(", ")),
    }
}

/// Python's `repr(str)` (printable characters as they are).
fn py_repr_str(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut o = String::with_capacity(s.len() + 2);
    o.push(q);
    for c in s.chars() {
        match c {
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if c == q => {
                o.push('\\');
                o.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => o.push_str(&format!("\\x{:02x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push(q);
    o
}

/// A call's arguments as the object the templates iterate (an empty
/// one if they are not a JSON object).
pub(crate) fn arguments_obj(c: &ToolCall) -> Map<String, Value> {
    match serde_json::from_str::<Value>(&c.arguments) {
        Ok(Value::Object(m)) => m,
        _ => Map::new(),
    }
}

#[cfg(test)]
mod tests;
