# streammoe-chat-core

The chat-level code of streammoe's two front ends, `tools/serve`
(streammoe-serve, the OpenAI-compatible server) and `tools/chat`
(streammoe-chat, the chat page), in one crate. Until this crate each
kept its own copy. With the `engine` feature it also holds `Session`,
the API for a Rust program that embeds streammoe: a conversation in a
few lines, with the server's prefix reuse, checkpoints, prompt cache,
sampling, stop strings, reasoning split, structured output and tool
calling.

| Module | What it holds |
|---|---|
| `template` | Chat templates for an OpenAI `messages` list (Qwen3.x with a think block, Qwen3-Next without one, Nemotron-H), chosen at run time by `Kind`; `render_tools` lists tools and writes tool calls and results as each model's own template does |
| `tok` | The model folder's `tokenizer.json` and its end-of-answer tokens (`<|im_end|>`, `<|endoftext|>` / `</s>`) |
| `sampler` | `Params` (temperature, top-k, top-p, min-p, presence / frequency penalty, logit bias, seed) and `sample`, with a seedable `Rng` |
| `stop` | `scan`: stop strings matched on the decoded text even across tokens, held-back partial stops and split UTF-8; `Reasoning`: the `<think>` block split into reasoning and content |
| `lookup` | Prompt-lookup drafting for speculative decoding (`Drafter`, `Guard`) |
| `reuse` | Prefix reuse along a prompt: which slot and how much of it a prompt reuses, where a prefill checkpoints, which checkpoint to drop |
| `cache` | `DiskCache`: prompt states on disk, longest saved prefix first, kept under a size limit |
| `sequence` | `Sequence`: one sequence on a context (its tokens, checkpoints with the logits at a prompt's end, the optional `DiskCache`); `prepare` / `prefill` / `admit` a prompt (reuse what it holds, restore a checkpoint or load from disk, prefill the rest split at the checkpoints), `checkpoint`, `reset`. Engine calls go through the `EvalCtx` trait |
| `answer` | `Answer`: the decode side of one request (sampler state, stop scan, `max_tokens`, cancel flag, `response_format` constraint, optional `Drafter`), fed one row of logits at a time; it says which token to evaluate next |
| `session` (feature `engine`) | `Session`: `Ctx` + `Tok` + one `Sequence` + an `Answer` per call, with `chat(&messages, &params, on_delta)`, `complete(text, ...)` and `complete_tokens(ids, ...)` |
| `engine` (feature `engine`) | `EvalCtx` for `streammoe::Ctx`; `cache_identity` (what a prompt-cache file must match) |
| `constrain` | Structured output: `parse_response_format` / `Grammar::from_schema` compile OpenAI's `response_format` (`json_object`, `json_schema`) into a byte-level pushdown recognizer; `Vocab` holds the tokenizer's tokens as raw bytes in a trie; `Constraint` masks the logits each step to the tokens that keep the answer valid JSON (end tokens only once it is complete) and follows the sampled token. `Grammar::tool_calls`: the tool-call format, each call's arguments under its tool's schema |
| `tools` | Tool calling: `parse_tools` / `parse_tool_choice` (OpenAI's `tools`, `tool_choice`), `plan` (what a request does: tools in the prompt, a constraint from the start for `required` / a named function, a trigger for `auto`), `CallParser` (the calls read out of the answer's text as it streams: content, call start, argument pieces) |

## Structured output (`constrain`)

```rust
use std::sync::Arc;
use streammoe_chat_core::constrain::{Constraint, Vocab, parse_response_format};

// Once per tokenizer (~0.1 s for Nemotron-H's 131K tokens, ~0.23 s for Qwen's 248K).
let vocab = Arc::new(Vocab::from_tokenizer(&tok.tok, &[tok.im_end, tok.eos]));
// Per request: None for free text; an Err is a 400 (it says where in the schema).
let g = parse_response_format(&body["response_format"])?.map(Arc::new);
let mut c = g.map(|g| Constraint::new(g, vocab.clone()));
// Per step, before sampling:
if let Some(c) = &mut c { c.apply(&mut logits); }
let t = sampler::sample(&mut logits, &params, &counts, &mut rng);
if let Some(c) = &mut c { c.accept(t)?; if c.must_end() { /* the JSON is complete */ } }
```

The recognizer accepts JSON with at most 32 whitespace bytes between
two tokens (the model writes `": "` and pretty-prints as it likes) and
an object's properties in the schema's order; a mask over the
vocabulary is one walk of the token trie, a refused byte skipping its
whole subtree; inside an unbounded string only the tokens holding a
`"` or `\` are walked (the rest are allowed as a precomputed set), and
masks are cached by recognizer state. Token bytes are the raw bytes
(byte-level BPE mapped back; a token holding part of a UTF-8 character
is that part), and the recognizer checks UTF-8 inside strings, so the
decoded text is exactly the JSON. The supported schema subset and the
measured cost are in [docs/serve.md](../../docs/serve.md#structured-output);
`cargo run --release -p streammoe-chat-core --example constrain_bench --
MODEL_DIR [nh]` measures the mask on a model folder's tokenizer.

## Tool calling (`tools`)

```rust
use streammoe_chat_core::tools::{self, CallParser, Event};
use streammoe_chat_core::template;

let tools = tools::parse_tools(&body["tools"])?;          // Err: a 400 on `tools`
let choice = tools::parse_tool_choice(&body["tool_choice"], &tools)?;
let plan = tools::plan(kind, &tools, &choice, true)?;     // parallel_tool_calls
let listed = if plan.prompt { &tools[..] } else { &[] };
let prompt = template::render_tools(kind, &messages, listed, think && plan.think);
// required / named: a constraint from the first token.
let c = plan.start.clone().map(|g| Constraint::new(g, vocab.clone()));
let mut ans = Answer::new(params, max_tokens, stop, c, None);
// auto: free text until the model writes `<tool_call>`, then the call grammar.
if let Some(g) = plan.trigger.clone() { ans.tool_trigger(g, vocab.clone(), think); }
// The answer's content (after the think block) through the parser:
let mut p = CallParser::new(&tools);
for e in p.feed(&content_piece) {
    match e {
        Event::Content(t) => { /* text */ }
        Event::Start { index, id, name } => { /* a call starts */ }
        Event::Args { index, json } => { /* more of its arguments */ }
    }
}
p.finish();
let calls = p.calls(); // [ToolCall { id, name, arguments }]
```

Qwen3.x and Nemotron-3-Nano write calls in the same XML format
(`<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n…</function>\n</tool_call>`,
a string value as raw text, others as JSON); `render_tools` writes the
tool list in each family's own form (Qwen3.6 and Qwen4: a JSON object
per tool; Nemotron-H: XML) and is checked byte for byte against the templates on
disk (`fixtures/tool_templates.json`, made with Hugging Face's
`apply_chat_template`). The call grammar reuses `constrain`'s recognizer
with markup nodes (a literal, a sequence, raw text up to an end marker,
keyed items): function names are one keyed choice, parameters keyed in
the schema's order (each at most once, every required one), each value
raw text or JSON under its schema. `Session` does all of this with
`Params::tools`; see [docs/serve.md](../../docs/serve.md#tool-calling)
for the behaviour per `tool_choice`.

## `Session`: one conversation from Rust

```rust
use streammoe_chat_core::session::{Params, Session, SessionConfig};
use streammoe_chat_core::template::{Message, Role};

let mut s = Session::open(model_dir, SessionConfig { cap_gib: Some(4.0), n_ctx: 8192, ..Default::default() })?;
let mut messages = vec![Message::new(Role::User, "What is the capital of France?")];
let out = s.chat(&messages, &Params { temperature: 0.7, ..Default::default() }, |delta| print!("{delta}"))?;
println!("\n{} prompt tokens, {} reused, {} answer tokens at {:.1} tok/s ({})",
         out.prompt_tokens, out.cached_tokens, out.completion_tokens, out.decode_tok_s(), out.finish.as_str());
messages.push(Message::new(Role::Assistant, out.text));
messages.push(Message::new(Role::User, "And of Italy?"));
let out = s.chat(&messages, &Params::greedy(), |delta| print!("{delta}"))?; // prefills the new turn only
```

- `Session::open(model_dir, SessionConfig)` opens the model folder as
  `streammoe-serve` does with one slot: cap, context, expert precision,
  KV format, prefetch, the checkpoints (end of prompt; prefix and every
  4096 tokens by default for Nemotron-H), an optional `cache_dir`
  (prompt states on disk, also across processes), default thinking,
  the template (`None`: from the engine's model name), `verbose`
  (stderr), and `engine: OpenConfig` for every other engine setting.
- `chat` renders the template, reuses what the session holds (pass the
  whole conversation each call, earlier answers as they came back: only
  the new messages are prefilled; a prompt that differs only near its
  end, or after an edit in a long text, restores a checkpoint), prefills
  the rest and decodes. `on_delta` gets each piece as
  `Delta::Content` or `Delta::Reasoning` (it prints as its text; with
  tools also `Delta::ToolCall { index, id, name }` and
  `Delta::ToolArgs { index, json }`) and
  returns `()` or a `Flow`: `Flow::Stop` ends the answer, as does
  setting `Params::cancel` from another thread.
- `Params`: sampling (temperature, top-k, top-p, min-p, penalties, logit
  bias, seed), `max_tokens`, `stop` strings, `think`, `format` (an
  `Arc<Grammar>`: `constrain::parse_response_format` or
  `Grammar::from_schema` for structured output), `cancel`, `tools`
  (`Tool::function(name, description, parameters)`), `tool_choice`
  (`ToolChoice::Auto` default, `None`, `Required`, `Function(name)`),
  `parallel_tool_calls` (default on).
- `Output`: `text`, `reasoning` (when the answer opened a think block),
  `tool_calls` (`ToolCall { id, name, arguments }`; run them, push
  `Message::calls(text, calls)` and a `Message::tool_result(id, result)`
  per call, and `chat` again), `finish` (`Stop`, `Length`, `Cancelled`,
  `ToolCalls`), `prompt_tokens`,
  `cached_tokens`, `reuse` (`Fresh`, `Whole`, `Ckpt`, `Disk`),
  `completion_tokens`, `prefill_ms`, `decode_ms`.
- `complete(text, ...)` / `complete_tokens(ids, ...)`: raw text or token
  ids, no template.

One sequence, one request at a time; no speculative decoding (`--spec`
is serve's) and no images (tools/chat's). `examples/chat.rs` is a
terminal chat on it:

```bash
cargo run --release -p streammoe-chat-core --features nh --example chat -- ~/models/nemotron-h-30b-a3b --cap 4
# with two demo tools (add, get_time) run in a loop:
cargo run --release -p streammoe-chat-core --features nh --example chat -- ~/models/nemotron-h-30b-a3b --cap 4 --tools
```

## The `engine` feature and the model

The engine crate (`streammoe`) needs exactly one `model-*` feature and
does not build without one. Without features this crate does not
depend on the engine at all: everything but `session` and `engine`
works on token ids, logits, positions and byte streams, so it builds
and tests on its own (`cargo test -p streammoe-chat-core`) and adds no
dependency to the engine.

`engine` adds the optional `streammoe` dependency **without choosing a
model**: the program that turns it on also depends on `streammoe` with
one `model-*` feature, and Cargo builds one `streammoe` with that
feature for both. This is how `tools/serve` uses it
(`streammoe-chat-core = { ..., features = ["engine"] }` next to its own
`streammoe` dependency with the model of its `nh` / `a3b` / ... feature),
and how an outside app would:

```toml
[dependencies]
streammoe = { path = "../streamoe/crates/streammoe", features = ["model-nemotron-h-30b-a3b"] }
streammoe-chat-core = { path = "../streamoe/crates/streammoe-chat-core", features = ["engine"] }
```

The model stays a compile-time choice of the final program, as for the
engine itself, rather than being fixed by a library in between (a
model feature here would clash with the program's own). For this
crate's example and tests, `a3b`, `a17b`, `q38`, `q4`, `qnext`, `qcn`
and `nh` turn on `engine` and the matching model. The engine needs
macOS (Metal), so does `engine`.

`Sequence` and `Answer` do not need the feature: `Sequence` calls the
engine through `EvalCtx` (unit-tested with a fake context) and `Answer`
decodes through `Decode` (`Tok`, or a table in tests). The chat format
is a run-time value: `Kind::for_build(cfg!(feature = "qnext"),
cfg!(feature = "nh"), cfg!(feature = "q4"))` in a front end, `Kind::for_model_name` from the
engine's model name in `Session`.

## Who uses what

- `tools/serve` keeps a `Sequence` per `--parallel` slot (slot 0 with
  the checkpoints and the disk cache under `-np 1`) and an `Answer` per
  request; it keeps the scheduling, the batched `Ctx::eval_requests`
  decode step and the `--spec` verify pass.
- `tools/chat` uses the template, tokenizer, sampler and lookup
  modules but not `Sequence` / `Answer` yet: its conversations carry
  image embeddings (prefilled through `Ctx::eval_stage_mrope` with
  hidden rows and M-RoPE positions, which `EvalCtx::eval` does not
  take) and prefill while the user types (a message prefilled in pieces
  before it is sent, rolled back to a checkpoint when it changes).
  Moving it over needs an `EvalCtx` call for embedding rows with
  positions, a `Sequence::prefill` that may stop early and resume, and
  its per-chat decode state on `Answer` (straightforward: the same
  sampler and stop scan).

## Usage

```rust
use std::collections::HashMap;
use std::path::Path;

use streammoe_chat_core::sampler::{self, Params, Rng};
use streammoe_chat_core::stop::{self, Scan};
use streammoe_chat_core::template::{self, Kind, Message, Role};
use streammoe_chat_core::tok::Tok;

const KIND: Kind = Kind::for_build(cfg!(feature = "qnext"), cfg!(feature = "nh"), cfg!(feature = "q4"));

fn answer(ctx: &mut streammoe::Ctx, model: &Path, question: &str) -> String {
    let tok = Tok::load(model, KIND).expect("tokenizer");
    let msgs = [Message { role: Role::User, content: question.into() }];
    let prompt = tok.encode(&template::render(KIND, &msgs, false));
    let mut logits = vec![0f32; ctx.n_vocab()];
    ctx.eval_prompt(&prompt, 0, 0, &mut logits).expect("prefill");

    let params = Params { temperature: 0.0, ..Params::default() };
    let (mut rng, counts) = (Rng::seeded(0), HashMap::new());
    let stops = vec!["\n\nUser:".to_string()];
    let (mut generated, mut sent, mut out) = (Vec::new(), 0, String::new());
    loop {
        let t = sampler::sample(&mut logits, &params, &counts, &mut rng);
        if tok.is_end(t) || generated.len() == 256 {
            break;
        }
        generated.push(t);
        let text = tok.decode(&generated).unwrap_or_default();
        match stop::scan(&text, sent, &stops) {
            Scan::Stop(at) => {
                out += &text[sent..at];
                return out;
            }
            Scan::Emit(end) => {
                out += &text[sent..end]; // stream this piece
                sent = end;
            }
        }
        let pos = prompt.len() + generated.len() - 1;
        ctx.eval_token(t, pos, 0, &mut logits).expect("decode");
    }
    out + &tok.decode(&generated).unwrap_or_default()[sent..]
}
```
