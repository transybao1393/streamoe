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

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;

use serde_json::json;
use streammoe_chat_core::constrain::Grammar;
use streammoe_chat_core::session::{Params, Session, SessionConfig};
use streammoe_chat_core::template::{Message, Role};

const USAGE: &str = "usage: chat MODEL_DIR [--cap GIB] [-c N_CTX] [--temp X] [--seed N] [--max-tokens N] [--think]
            [--system TEXT] [--cache-dir DIR] [--verbose] [--turn TEXT | --turn-file FILE | --schema FILE]...
            [--json-out FILE]";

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
    let mut messages: Vec<Message> = system.into_iter().map(|c| Message { role: Role::System, content: c }).collect();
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
        let p = Params { format: grammar.clone(), ..params.clone() };
        messages.push(Message { role: Role::User, content: turn.text });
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
            }
            let _ = std::io::stdout().flush();
        })?;
        if in_reasoning {
            print!("\x1b[0m");
        }
        println!();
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
        messages.push(Message { role: Role::Assistant, content: o.text });
    }
    Ok(())
}
