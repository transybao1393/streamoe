//! A terminal chat on [`Session`]: each turn prefills only the new
//! message. Build with one model feature, which turns `engine` on:
//!
//!   cargo run --release -p streammoe-chat-core --features nh --example chat -- \
//!       ~/models/nemotron-h-30b-a3b --cap 4
//!
//! Type a message and Enter; `/reset` forgets the conversation; an
//! empty line or end of input quits. Scripted turns instead of stdin:
//! `--turn TEXT` / `--turn-file FILE` (in order), `--schema FILE`
//! (a JSON schema for the next turn's answer). `--json-out FILE` writes
//! one JSON line per turn.
//!
//! `--tools` gives the model two demo tools, `add` (two numbers) and
//! `get_time` (the local time): when the answer calls one, the example
//! runs it, sends the result back and lets the model answer with it, in
//! a loop (`--tool-choice auto|required|none|NAME`, default auto).

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;

use serde_json::json;
use streammoe_chat_core::constrain::Grammar;
use streammoe_chat_core::session::{Params, Session, SessionConfig};
use streammoe_chat_core::template::{Message, Role};
use streammoe_chat_core::tools::{Tool, ToolCall, ToolChoice};

const USAGE: &str = "usage: chat MODEL_DIR [--cap GIB] [-c N_CTX] [--temp X] [--seed N] [--max-tokens N] [--think]
            [--system TEXT] [--cache-dir DIR] [--verbose] [--turn TEXT | --turn-file FILE | --schema FILE]...
            [--json-out FILE] [--tools [--tool-choice auto|required|none|NAME]]";

/// The demo tools of `--tools`.
fn demo_tools() -> Vec<Tool> {
    vec![
        Tool::function("add", "Add two numbers.", json!({"type": "object", "properties": {
            "a": {"type": "number", "description": "The first number"},
            "b": {"type": "number", "description": "The second number"}}, "required": ["a", "b"]})),
        Tool::function("get_time", "The current local date and time.", json!({"type": "object", "properties": {}})),
    ]
}

/// Run a demo tool call: its result as text.
fn run_tool(c: &ToolCall) -> String {
    let a: serde_json::Value = serde_json::from_str(&c.arguments).unwrap_or_default();
    match c.name.as_str() {
        "add" => match (a["a"].as_f64(), a["b"].as_f64()) {
            (Some(x), Some(y)) => json!({"sum": x + y}).to_string(),
            _ => json!({"error": "a and b must be numbers"}).to_string(),
        },
        "get_time" => {
            let out = std::process::Command::new("date").arg("+%Y-%m-%d %H:%M:%S %Z").output();
            let t = out.map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default();
            json!({"time": t}).to_string()
        }
        n => json!({"error": format!("no tool {n}")}).to_string(),
    }
}

/// A scripted turn: the message and an optional schema for the answer.
struct Turn {
    text: String,
    schema: Option<serde_json::Value>,
}

fn main() {
    if let Err(e) = run() {
        eprintln!("[chat] {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cfg = SessionConfig::default();
    let mut params = Params::default();
    let (mut model, mut system, mut json_out, mut schema) = (None, None, None, None);
    let mut turns: Vec<Turn> = Vec::new();
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().ok_or_else(|| format!("{a} needs a value\n{USAGE}"));
        match a.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--cap" | "--cap-gib" => cfg.cap_gib = Some(val()?.parse()?),
            "-c" | "--ctx-size" => cfg.n_ctx = val()?.parse()?,
            "--temp" => params.temperature = val()?.parse()?,
            "--seed" => params.seed = Some(val()?.parse()?),
            "--max-tokens" => params.max_tokens = Some(val()?.parse()?),
            "--think" => cfg.think = true,
            "--system" => system = Some(val()?),
            "--cache-dir" => cfg.cache_dir = Some(PathBuf::from(val()?)),
            "--verbose" => cfg.verbose = true,
            "--json-out" => json_out = Some(PathBuf::from(val()?)),
            "--schema" => schema = Some(serde_json::from_str(&std::fs::read_to_string(val()?)?)?),
            "--turn" => turns.push(Turn { text: val()?, schema: schema.take() }),
            "--turn-file" => turns.push(Turn { text: std::fs::read_to_string(val()?)?, schema: schema.take() }),
            "--tools" => params.tools = demo_tools(),
            "--tool-choice" => params.tool_choice = match val()?.as_str() {
                "auto" => ToolChoice::Auto,
                "required" => ToolChoice::Required,
                "none" => ToolChoice::None,
                n => ToolChoice::Function(n.into()),
            },
            _ if model.is_none() && !a.starts_with('-') => model = Some(PathBuf::from(a)),
            _ => return Err(format!("unknown option {a}\n{USAGE}").into()),
        }
    }
    let model = model.ok_or(USAGE)?;
    let mut out = match &json_out {
        Some(p) => Some(std::fs::File::create(p)?),
        None => None,
    };
    let mut s = Session::open(&model, cfg)?;
    eprintln!("[chat] {} open ({:?} template, context {} tokens)", model.display(), s.kind(), s.n_ctx());
    let mut messages: Vec<Message> = system.into_iter().map(|c| Message::new(Role::System, c)).collect();
    let scripted = !turns.is_empty();
    let mut script = turns.into_iter();
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    loop {
        let turn = if scripted {
            match script.next() {
                Some(t) => t,
                None => break,
            }
        } else {
            eprint!("> ");
            match lines.next() {
                Some(l) => Turn { text: l?, schema: None },
                None => break,
            }
        };
        if turn.text.trim().is_empty() {
            break;
        }
        if turn.text.trim() == "/reset" {
            messages.retain(|m| m.role == Role::System);
            s.reset();
            continue;
        }
        let grammar = match &turn.schema {
            Some(v) => Some(Arc::new(Grammar::from_schema(v, true)?)),
            None => None,
        };
        let mut p = Params { format: grammar.clone(), ..params.clone() };
        messages.push(Message::new(Role::User, turn.text));
        // With tools: answer, run the calls, answer again, until the
        // answer calls nothing (at most 8 rounds).
        let mut round = 0;
        let o = loop {
            let mut in_reasoning = false;
            let o = s.chat(&messages, &p, |d| {
                use streammoe_chat_core::session::Delta;
                match d {
                    Delta::Reasoning(t) => {
                        if !in_reasoning {
                            print!("\x1b[2m");
                            in_reasoning = true;
                        }
                        print!("{t}");
                    }
                    Delta::Content(t) => {
                        if in_reasoning {
                            print!("\x1b[0m\n");
                            in_reasoning = false;
                        }
                        print!("{t}");
                    }
                    Delta::ToolCall { name, .. } => print!("\n\x1b[36m[call {name}("),
                    Delta::ToolArgs { json, .. } => print!("{json}"),
                }
                let _ = std::io::stdout().flush();
            })?;
            if in_reasoning {
                print!("\x1b[0m");
            }
            if !o.tool_calls.is_empty() {
                print!(")]\x1b[0m");
            }
            println!();
            round += 1;
            if o.tool_calls.is_empty() || round >= 8 {
                break o;
            }
            messages.push(Message::calls(o.text.clone(), o.tool_calls.clone()));
            for c in &o.tool_calls {
                let r = run_tool(c);
                eprintln!("[chat] {}({}) -> {r}", c.name, c.arguments);
                messages.push(Message::tool_result(c.id.clone(), r));
            }
            if let Some(f) = &mut out {
                writeln!(f, "{}", json!({"tool_calls": o.tool_calls.iter().map(ToolCall::to_json).collect::<Vec<_>>(),
                                         "text": o.text, "finish": o.finish.as_str()}))?;
            }
            // `required` / a named function would call again forever.
            p.tool_choice = ToolChoice::Auto;
        };
        let valid = grammar.as_ref().map(|g| g.matches(o.text.as_bytes()));
        eprintln!("[chat] prompt {} tok: {} reused ({}), {} prefilled in {:.0} ms; answer {} tok at {:.2} tok/s ({}){}",
                  o.prompt_tokens, o.cached_tokens, o.reuse, o.prefilled_tokens(), o.prefill_ms, o.completion_tokens,
                  o.decode_tok_s(), o.finish.as_str(),
                  valid.map_or(String::new(), |v| format!("; valid against its schema: {v}")));
        if let Some(f) = &mut out {
            writeln!(f, "{}", json!({
                "text": o.text, "reasoning": o.reasoning, "finish": o.finish.as_str(),
                "prompt_tokens": o.prompt_tokens, "cached_tokens": o.cached_tokens,
                "prefilled_tokens": o.prefilled_tokens(), "reuse": o.reuse.to_string(),
                "completion_tokens": o.completion_tokens, "prefill_ms": o.prefill_ms, "decode_ms": o.decode_ms,
                "decode_tok_s": o.decode_tok_s(), "schema_valid": valid,
            }))?;
        }
        messages.push(Message::new(Role::Assistant, o.text));
    }
    Ok(())
}
