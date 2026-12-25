//! Qwen chat templates, as `tools/chat` and `tools/chat/src/bin/quality.rs`
//! build them, for a whole OpenAI `messages` list.
//!
//! Nemotron-H (Nemotron-3-Nano) uses the same `<|im_start|>` turns
//! with three differences from its `chat_template.jinja`: the system
//! turn is always there (empty when none is given), the empty think
//! block is `<think></think>` with no newlines, and earlier assistant
//! turns carry that empty block before their content.
//!
//! Qwen3.6 / Qwen3.5 / Qwen3.8 open the answer with a think block: an
//! empty one (`<think>\n\n</think>\n\n`) with thinking off, `<think>\n`
//! with it on. Qwen3-Next-80B-A3B-Instruct's template has no think
//! block. Earlier assistant turns are rendered the way the server's own
//! answers sit in the KV cache (empty think block, then the content,
//! then `<|im_end|>`), so a continued conversation's prompt starts with
//! exactly the tokens a slot already holds and only the new turn is
//! prefilled.

/// Which template the model uses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// Qwen3.x with a think block in the answer header.
    Think,
    /// Qwen3-Next-Instruct: no think block.
    Plain,
    /// Nemotron-H: always a system turn, `<think></think>` when empty.
    Nemotron,
}

/// The template of the model this binary is built for.
pub const KIND: Kind = if cfg!(feature = "qnext") {
    Kind::Plain
} else if cfg!(feature = "nh") {
    Kind::Nemotron
} else {
    Kind::Think
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

const EMPTY_THINK: &str = "<think>\n\n</think>\n\n";
const NEMOTRON_EMPTY_THINK: &str = "<think></think>";

/// The empty think block of `kind` ("" without one).
fn empty_think(kind: Kind) -> &'static str {
    match kind {
        Kind::Think => EMPTY_THINK,
        Kind::Plain => "",
        Kind::Nemotron => NEMOTRON_EMPTY_THINK,
    }
}

/// The prompt text for `messages`. Ending on a user (or system) message
/// opens an assistant answer; ending on an assistant message continues
/// that message (no `<|im_end|>`, no new header). `think` opens a think
/// block for the model to fill (ignored by [`Kind::Plain`]).
pub fn render(kind: Kind, messages: &[Message], think: bool) -> String {
    let mut s = String::new();
    if kind == Kind::Nemotron && messages.first().is_none_or(|m| m.role != Role::System) {
        s += "<|im_start|>system\n<|im_end|>\n";
    }
    let n = messages.len();
    for (i, m) in messages.iter().enumerate() {
        let last = i + 1 == n;
        match m.role {
            Role::System => s += &format!("<|im_start|>system\n{}<|im_end|>\n", m.content),
            Role::User => s += &format!("<|im_start|>user\n{}<|im_end|>\n", m.content),
            Role::Assistant => {
                s += "<|im_start|>assistant\n";
                s += empty_think(kind);
                s += &m.content;
                if !last {
                    s += "<|im_end|>\n";
                }
            }
        }
    }
    if messages.last().is_some_and(|m| m.role != Role::Assistant) {
        s += "<|im_start|>assistant\n";
        if kind != Kind::Plain {
            s += if think { "<think>\n" } else { empty_think(kind) };
        }
    }
    s
}

/// The answer will start inside a think block (its text up to
/// `</think>` is reasoning).
pub fn opens_think(kind: Kind, messages: &[Message], think: bool) -> bool {
    kind != Kind::Plain && think && messages.last().is_some_and(|m| m.role != Role::Assistant)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: Role, content: &str) -> Message {
        Message { role, content: content.into() }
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
    fn last_assistant_message_is_continued() {
        let m = [msg(Role::User, "Count"), msg(Role::Assistant, "1, 2,")];
        let s = render(Kind::Think, &m, false);
        assert!(s.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n1, 2,"));
        assert!(!opens_think(Kind::Think, &m, true));
    }
}
