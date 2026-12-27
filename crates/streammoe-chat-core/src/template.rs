//! Qwen and Nemotron-H chat templates for a whole OpenAI `messages`
//! list ([`render`]), and the pieces of them a turn-by-turn caller
//! needs ([`Kind::always_system`], [`Kind::answer_open`]).
//!
//! The template is chosen at run time by [`Kind`]: this crate has no
//! model feature, so a front end maps its own build's model to a kind
//! with [`Kind::for_build`].
//!
//! Nemotron-H (Nemotron-3-Nano) uses the same `<|im_start|>` turns
//! with three differences from its `chat_template.jinja`: the system
//! turn is always there (empty when none is given), the empty think
//! block is `<think></think>` with no newlines, and earlier assistant
//! turns carry that empty block before their content.
//!
//! Qwen4 always starts with a system turn of its own, `Reasoning
//! effort is set to off.` (`high` with thinking on), with the tool
//! list after it; a system message of the request is a second system
//! turn. Its empty think block is `<think></think>`, thinking opens
//! `<think>`, calls follow the content with no separator, and each tool
//! result is a `tool` turn.
//!
//! Qwen3.6 / Qwen3.5 / Qwen3.8 open the answer with a think block: an
//! empty one (`<think>\n\n</think>\n\n`) with thinking off, `<think>\n`
//! with it on. Qwen3-Next-80B-A3B-Instruct's template has no think
//! block. Earlier assistant turns are rendered the way the server's own
//! answers sit in the KV cache (empty think block, then the content,
//! then `<|im_end|>`), so a continued conversation's prompt starts with
//! exactly the tokens a slot already holds and only the new turn is
//! prefilled.
//!
//! With tools ([`render_tools`]) each family's tool section is written
//! as its template writes it: Qwen3.6's lists each tool as one JSON
//! object (`tojson`) before the system prompt; Nemotron-3-Nano's as XML
//! after it; Qwen4's as JSON objects in its own system turn. All write
//! calls in the same XML format ([`crate::tools`]); Qwen3.6 and
//! Nemotron-H write tool results as `<tool_response>` blocks in a user
//! turn. Checked byte for byte against the templates on disk
//! (`fixtures/tool_templates.json`, rendered by Hugging Face's
//! `apply_chat_template`).

use serde_json::Value;

use crate::tools::{Tool, ToolCall, arguments_obj, py_json, py_str};

/// Which template the model uses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// Qwen3.x with a think block in the answer header.
    Think,
    /// Qwen3-Next-Instruct: no think block.
    Plain,
    /// Nemotron-H: always a system turn, `<think></think>` when empty.
    Nemotron,
    /// Qwen4: a reasoning-effort system turn first, `<think></think>`
    /// when empty, tool results as `tool` turns.
    Qwen4,
}

impl Kind {
    /// The kind for a front end's model build: Qwen3-Next and
    /// Qwen3-Coder-Next (`qnext`) are [`Kind::Plain`], Nemotron-H (`nh`)
    /// is [`Kind::Nemotron`], Qwen4 (`q4`) is [`Kind::Qwen4`], every
    /// other model is [`Kind::Think`]. A front end calls it with its own
    /// features: `Kind::for_build(cfg!(feature = "qnext"),
    /// cfg!(feature = "nh"), cfg!(feature = "q4"))`.
    pub const fn for_build(qnext: bool, nh: bool, q4: bool) -> Self {
        if qnext {
            Kind::Plain
        } else if nh {
            Kind::Nemotron
        } else if q4 {
            Kind::Qwen4
        } else {
            Kind::Think
        }
    }

    /// The kind for the engine's model name (`Ctx::model_name`,
    /// `streammoe::riir::VARIANT.name`): Nemotron-H's is
    /// [`Kind::Nemotron`], Qwen3-Next's and Qwen3-Coder-Next's
    /// [`Kind::Plain`], Qwen4's [`Kind::Qwen4`], every other
    /// [`Kind::Think`]. The same choice as [`Kind::for_build`], made at
    /// run time.
    pub fn for_model_name(name: &str) -> Self {
        Self::for_build(name.starts_with("Qwen3-Next") || name.starts_with("Qwen3-Coder-Next"),
                        name.contains("Nemotron"), name.starts_with("Qwen4"))
    }

    /// The end-of-text token's name in the model's vocabulary
    /// (`<|endoftext|>`; Nemotron-H: `</s>`).
    pub const fn eos_token(self) -> &'static str {
        match self {
            Kind::Nemotron => "</s>",
            Kind::Think | Kind::Plain | Kind::Qwen4 => "<|endoftext|>",
        }
    }

    /// The conversation starts with a system turn even when none is
    /// given (an empty one).
    pub const fn always_system(self) -> bool {
        matches!(self, Kind::Nemotron)
    }

    /// The turn a conversation starts with before any message (Qwen4's
    /// reasoning-effort system turn; "" for the others). A request's
    /// system message comes after it.
    pub const fn preamble(self, think: bool) -> &'static str {
        match self {
            Kind::Qwen4 if think => "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n",
            Kind::Qwen4 => "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n",
            _ => "",
        }
    }

    /// What follows `<|im_start|>assistant\n` to open a new answer: a
    /// think block for the model to fill with `think`, else the empty
    /// one ("" for [`Kind::Plain`], which has none).
    pub const fn answer_open(self, think: bool) -> &'static str {
        match self {
            Kind::Plain => "",
            Kind::Qwen4 if think => "<think>",
            _ if think => "<think>\n",
            _ => empty_think(self),
        }
    }
}

/// Who wrote a message.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Role {
    /// The system prompt.
    System,
    /// The user.
    User,
    /// The model.
    Assistant,
    /// A tool's result (OpenAI's `role: "tool"`).
    Tool,
}

/// One message of a conversation.
#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    /// Who wrote it.
    pub role: Role,
    /// Its text.
    pub content: String,
    /// An assistant message's tool calls.
    pub tool_calls: Vec<ToolCall>,
    /// A tool message: the call it answers.
    pub tool_call_id: Option<String>,
}

impl Message {
    /// A message of `role` with text `content`.
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into(), tool_calls: Vec::new(), tool_call_id: None }
    }

    /// An assistant message with tool calls (and the text before them).
    pub fn calls(content: impl Into<String>, calls: Vec<ToolCall>) -> Self {
        Self { tool_calls: calls, ..Self::new(Role::Assistant, content) }
    }

    /// A tool's result for the call `id`.
    pub fn tool_result(id: impl Into<String>, content: impl Into<String>) -> Self {
        Self { tool_call_id: Some(id.into()), ..Self::new(Role::Tool, content) }
    }

    /// An assistant message the next answer continues (no tool calls).
    fn continued(&self) -> bool {
        self.role == Role::Assistant && self.tool_calls.is_empty()
    }
}

const EMPTY_THINK: &str = "<think>\n\n</think>\n\n";
const NEMOTRON_EMPTY_THINK: &str = "<think></think>";

/// The empty think block of `kind` ("" without one).
const fn empty_think(kind: Kind) -> &'static str {
    match kind {
        Kind::Think => EMPTY_THINK,
        Kind::Plain => "",
        Kind::Nemotron | Kind::Qwen4 => NEMOTRON_EMPTY_THINK,
    }
}

/// The prompt text for `messages`. Ending on a user (or system or
/// tool) message opens an assistant answer; ending on an assistant
/// message continues that message (no `<|im_end|>`, no new header).
/// `think` opens a think block for the model to fill (ignored by
/// [`Kind::Plain`]).
pub fn render(kind: Kind, messages: &[Message], think: bool) -> String {
    render_tools(kind, messages, &[], think)
}

/// The tool-calling instructions both templates append to the tool
/// list.
const TOOL_FORMAT: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n\
<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n\
</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified \
format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required \
parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE \
the function call, but NOT after\n- If there is no function call available, answer the question like normal with your \
current knowledge and do not tell the user about function calls\n</IMPORTANT>";

const TOOLS_HEAD: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";

/// Qwen4's tool section, around its list of `tojson` lines.
const QWEN4_TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const QWEN4_TOOLS_TAIL: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n\
</function>\n</tool_call>";

/// [`render`] with `tools` listed in the system turn as the model's
/// template lists them (none: exactly [`render`]'s text). Assistant
/// messages' tool calls and tool results are written in the template's
/// format either way.
pub fn render_tools(kind: Kind, messages: &[Message], tools: &[Tool], think: bool) -> String {
    let mut s = String::new();
    let first_system = messages.first().is_some_and(|m| m.role == Role::System);
    let mut rest = messages;
    if kind == Kind::Qwen4 {
        // Its own system turn, the tools in it; a request's system
        // message stays a turn of its own.
        let p = kind.preamble(think);
        if tools.is_empty() {
            s += p;
        } else {
            s += &p[..p.len() - "<|im_end|>\n".len()];
            s += "\n\n";
            s += QWEN4_TOOLS_HEAD;
            for t in tools {
                s += &py_json(&t.raw);
                s += "\n";
            }
            s += QWEN4_TOOLS_TAIL;
            s += "<|im_end|>\n";
        }
    } else if !tools.is_empty() && kind != Kind::Plain {
        let sys = if first_system { messages[0].content.as_str() } else { "" };
        if first_system {
            rest = &messages[1..];
        }
        s += "<|im_start|>system\n";
        match kind {
            Kind::Nemotron => {
                s += sys;
                if !sys.is_empty() {
                    s += "\n\n";
                }
                s += &nemotron_tools(tools);
            }
            _ => {
                s += TOOLS_HEAD;
                for t in tools {
                    s += "\n";
                    s += &py_json(&t.raw);
                }
                s += "\n</tools>";
                s += TOOL_FORMAT;
                let sys = sys.trim();
                if !sys.is_empty() {
                    s += "\n\n";
                    s += sys;
                }
            }
        }
        s += "<|im_end|>\n";
    } else if kind.always_system() && !first_system {
        s += "<|im_start|>system\n<|im_end|>\n";
    }
    // Nemotron-H's template drops reasoning from turns before the last
    // user message; the content it keeps is the same here.
    let n = rest.len();
    for (i, m) in rest.iter().enumerate() {
        let last = i + 1 == n;
        match m.role {
            Role::System => s += &format!("<|im_start|>system\n{}<|im_end|>\n", m.content),
            Role::User => s += &format!("<|im_start|>user\n{}<|im_end|>\n", m.content),
            Role::Assistant if m.tool_calls.is_empty() => {
                s += "<|im_start|>assistant\n";
                s += empty_think(kind);
                s += &m.content;
                if !last {
                    s += "<|im_end|>\n";
                }
            }
            Role::Assistant => {
                s += "<|im_start|>assistant\n";
                s += &calls_text(kind, &m.content, &m.tool_calls);
                s += "<|im_end|>\n";
            }
            Role::Tool => {
                let prev_tool = i > 0 && rest[i - 1].role == Role::Tool;
                let next_tool = !last && rest[i + 1].role == Role::Tool;
                match kind {
                    Kind::Qwen4 => {
                        s += &format!("<|im_start|>tool\n{}\n<|im_end|>\n", m.content);
                        continue;
                    }
                    Kind::Nemotron => {
                        if i > 0 && !prev_tool {
                            s += "<|im_start|>user\n";
                        }
                        s += &format!("<tool_response>\n{}\n</tool_response>\n", m.content);
                    }
                    _ => {
                        if i > 0 && !prev_tool {
                            s += "<|im_start|>user";
                        }
                        s += &format!("\n<tool_response>\n{}\n</tool_response>", m.content.trim());
                    }
                }
                if !next_tool {
                    s += "<|im_end|>\n";
                }
            }
        }
    }
    if messages.last().is_some_and(|m| !m.continued()) {
        s += "<|im_start|>assistant\n";
        s += kind.answer_open(think);
    }
    s
}

/// An assistant turn's body with tool calls, up to its `<|im_end|>`:
/// the think block and content, then each call.
fn calls_text(kind: Kind, content: &str, calls: &[ToolCall]) -> String {
    let mut s = String::new();
    let content = content.trim();
    match kind {
        Kind::Nemotron => {
            s += NEMOTRON_EMPTY_THINK;
            s += content;
            s += "\n";
            for c in calls {
                s += &format!("<tool_call>\n<function={}>\n", c.name);
                for (k, v) in arguments_obj(c) {
                    let v = if v.is_object() || v.is_array() { py_json(&v) } else { py_str(&v) };
                    s += &format!("<parameter={k}>\n{v}\n</parameter>\n");
                }
                s += "</function>\n</tool_call>\n";
            }
        }
        Kind::Qwen4 => {
            s += NEMOTRON_EMPTY_THINK;
            s += content;
            for c in calls {
                s += &format!("<tool_call>\n<function={}>\n", c.name);
                for (k, v) in arguments_obj(c) {
                    let v = match &v {
                        Value::String(t) => t.clone(),
                        v => py_json(v),
                    };
                    s += &format!("<parameter={k}>\n{v}\n</parameter>\n");
                }
                s += "</function>\n</tool_call>";
            }
        }
        _ => {
            s += empty_think(kind);
            s += content;
            for (i, c) in calls.iter().enumerate() {
                if i > 0 {
                    s += "\n";
                } else if !content.is_empty() {
                    s += "\n\n";
                }
                s += &format!("<tool_call>\n<function={}>\n", c.name);
                for (k, v) in arguments_obj(c) {
                    let v = match &v {
                        Value::String(t) => t.clone(),
                        v => py_json(v),
                    };
                    s += &format!("<parameter={k}>\n{v}\n</parameter>\n");
                }
                s += "</function>\n</tool_call>";
            }
        }
    }
    s
}

/// Nemotron-3-Nano's tool list (its template's XML), through the
/// format instructions.
fn nemotron_tools(tools: &[Tool]) -> String {
    /// `render_extra_keys`: every key of `d` not in `handled`.
    fn extra(d: &Value, handled: &[&str], s: &mut String) {
        if let Some(m) = d.as_object() {
            for (k, v) in m {
                if handled.contains(&k.as_str()) {
                    continue;
                }
                let v = if v.is_object() || v.is_array() { py_json(v) } else { py_str(v) };
                *s += &format!("\n<{k}>{v}</{k}>");
            }
        }
    }
    let mut s = String::from(TOOLS_HEAD);
    for t in tools {
        let f = t.function_obj();
        s += &format!("\n<function>\n<name>{}</name>", py_str(&f["name"]));
        if let Some(d) = f.get("description") {
            s += &format!("\n<description>{}</description>", py_str(d).trim());
        }
        s += "\n<parameters>";
        let p = f.get("parameters");
        if let Some(props) = p.and_then(|p| p.get("properties")).and_then(Value::as_object) {
            for (name, pf) in props {
                s += &format!("\n<parameter>\n<name>{name}</name>");
                if let Some(t) = pf.get("type") {
                    s += &format!("\n<type>{}</type>", py_str(t));
                }
                if let Some(d) = pf.get("description") {
                    s += &format!("\n<description>{}</description>", py_str(d).trim());
                }
                if let Some(e) = pf.get("enum") {
                    s += &format!("\n<enum>{}</enum>", py_json(e));
                }
                extra(pf, &["name", "type", "description", "enum"], &mut s);
                s += "\n</parameter>";
            }
        }
        if let Some(p) = p {
            extra(p, &["type", "properties", "required"], &mut s);
            if let Some(r) = p.get("required") {
                s += &format!("\n<required>{}</required>", py_json(r));
            }
        }
        s += "\n</parameters>";
        extra(f, &["type", "name", "description", "parameters"], &mut s);
        s += "\n</function>";
    }
    s += "\n</tools>";
    s += TOOL_FORMAT;
    s
}

/// The answer will start inside a think block (its text up to
/// `</think>` is reasoning).
pub fn opens_think(kind: Kind, messages: &[Message], think: bool) -> bool {
    kind != Kind::Plain && think && messages.last().is_some_and(|m| !m.continued())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: Role, content: &str) -> Message {
        Message::new(role, content)
    }

    #[test]
    fn kind_from_the_engine_model_name() {
        for (name, kind) in [
            ("NVIDIA-Nemotron-3-Nano-30B-A3B-4bit", Kind::Nemotron),
            ("Nemotron-H-tiny", Kind::Nemotron),
            ("Qwen3-Next-80B-A3B-Instruct-4bit", Kind::Plain),
            ("Qwen3-Coder-Next-4bit", Kind::Plain),
            ("Qwen3-Next-tiny", Kind::Plain),
            ("Qwen3.6-35B-A3B-4bit", Kind::Think),
            ("Qwen3.8-Flash-Next-4bit", Kind::Think),
            ("Qwen4-35B-A3B-4bit", Kind::Qwen4),
        ] {
            assert_eq!(Kind::for_model_name(name), kind, "{name}");
        }
    }

    #[test]
    fn think_template_one_turn() {
        let m = [msg(Role::System, "Be brief."), msg(Role::User, "Hi")];
        assert_eq!(
            render(Kind::Think, &m, false),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert!(render(Kind::Think, &m, true).ends_with("<|im_start|>assistant\n<think>\n"));
        assert!(opens_think(Kind::Think, &m, true));
        assert!(!opens_think(Kind::Plain, &m, true));
    }

    #[test]
    fn plain_template_has_no_think_block() {
        let m = [msg(Role::User, "Hi"), msg(Role::Assistant, "Hello."), msg(Role::User, "Bye")];
        assert_eq!(
            render(Kind::Plain, &m, true),
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello.<|im_end|>\n\
             <|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn continued_conversation_extends_the_first_prompt() {
        // The second prompt starts with the first prompt plus the answer
        // as the server generated it: what the slot holds.
        let first = [msg(Role::User, "Hi")];
        let second = [msg(Role::User, "Hi"), msg(Role::Assistant, "Hello!"), msg(Role::User, "More")];
        for kind in [Kind::Think, Kind::Plain, Kind::Nemotron] {
            let p1 = render(kind, &first, false);
            let p2 = render(kind, &second, false);
            assert!(p2.starts_with(&format!("{p1}Hello!<|im_end|>\n")), "{kind:?}");
            assert!(p2.ends_with("<|im_start|>user\nMore<|im_end|>\n<|im_start|>assistant\n")
                    || p2.ends_with(empty_think(kind)));
        }
    }

    /// As `chat_template.jinja` of NVIDIA-Nemotron-3-Nano-30B-A3B
    /// renders it (`add_generation_prompt`, `enable_thinking` false /
    /// true).
    #[test]
    fn nemotron_template() {
        let m = [msg(Role::User, "Hi"), msg(Role::Assistant, "Hello."), msg(Role::User, "Bye")];
        assert_eq!(
            render(Kind::Nemotron, &m, false),
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n<think></think>Hello.<|im_end|>\n\
             <|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        let s = [msg(Role::System, "Be brief."), msg(Role::User, "Hi")];
        assert_eq!(
            render(Kind::Nemotron, &s, true),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        assert!(opens_think(Kind::Nemotron, &s, true));
    }

    #[test]
    fn kind_pieces() {
        assert_eq!(Kind::for_build(false, false, false), Kind::Think);
        assert_eq!(Kind::for_build(true, false, false), Kind::Plain);
        assert_eq!(Kind::for_build(false, true, false), Kind::Nemotron);
        assert_eq!(Kind::for_build(false, false, true), Kind::Qwen4);
        assert_eq!(Kind::Nemotron.eos_token(), "</s>");
        assert_eq!(Kind::Think.eos_token(), "<|endoftext|>");
        assert_eq!(Kind::Think.answer_open(false), "<think>\n\n</think>\n\n");
        assert_eq!(Kind::Think.answer_open(true), "<think>\n");
        assert_eq!(Kind::Nemotron.answer_open(false), "<think></think>");
        assert_eq!(Kind::Nemotron.answer_open(true), "<think>\n");
        assert_eq!(Kind::Plain.answer_open(true), "");
        assert!(Kind::Nemotron.always_system() && !Kind::Think.always_system());
    }

    #[test]
    fn last_assistant_message_is_continued() {
        let m = [msg(Role::User, "Count"), msg(Role::Assistant, "1, 2,")];
        let s = render(Kind::Think, &m, false);
        assert!(s.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n1, 2,"));
        assert!(!opens_think(Kind::Think, &m, true));
    }
}
