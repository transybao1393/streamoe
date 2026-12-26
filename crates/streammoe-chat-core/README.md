# streammoe-chat-core

The chat-level code of streammoe's two front ends, `tools/serve`
(streammoe-serve, the OpenAI-compatible server) and `tools/chat`
(streammoe-chat, the chat page), in one crate. Until this crate each
kept its own copy.

| Module | What it holds |
|---|---|
| `template` | Chat templates for an OpenAI `messages` list (Qwen3.x with a think block, Qwen3-Next without one, Nemotron-H), chosen at run time by `Kind` |
| `tok` | The model folder's `tokenizer.json` and its end-of-answer tokens (`<|im_end|>`, `<|endoftext|>` / `</s>`) |
| `sampler` | `Params` (temperature, top-k, top-p, min-p, presence / frequency penalty, logit bias, seed) and `sample`, with a seedable `Rng` |
| `stop` | `scan`: stop strings matched on the decoded text even across tokens, held-back partial stops and split UTF-8; `Reasoning`: the `<think>` block split into reasoning and content |
| `lookup` | Prompt-lookup drafting for speculative decoding (`Drafter`, `Guard`) |
| `reuse` | Prefix reuse along a prompt: which slot and how much of it a prompt reuses, where a prefill checkpoints, which checkpoint to drop |
| `cache` | `DiskCache`: prompt states on disk, longest saved prefix first, kept under a size limit |
| `constrain` | Structured output: `parse_response_format` / `Grammar::from_schema` compile OpenAI's `response_format` (`json_object`, `json_schema`) into a byte-level pushdown recognizer; `Vocab` holds the tokenizer's tokens as raw bytes in a trie; `Constraint` masks the logits each step to the tokens that keep the answer valid JSON (end tokens only once it is complete) and follows the sampled token |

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

## No model feature

The engine crate (`streammoe`) needs exactly one `model-*` feature and
does not build without one. This crate does not depend on the engine at
all: every function works on token ids, logits, positions and byte
streams, and the caller makes the engine calls (`Ctx::eval_prompt`,
`Ctx::checkpoint_pos`, `Ctx::state_write`, ...). So it builds and tests
on its own (`cargo test -p streammoe-chat-core`), adds no dependency to
the engine, and a front end picks the model through its own `streammoe`
dependency as before. The one model-specific choice, the chat format,
is a run-time value: a front end maps its build to it with
`Kind::for_build(cfg!(feature = "qnext"), cfg!(feature = "nh"))`.

## Usage

```rust
use std::collections::HashMap;
use std::path::Path;

use streammoe_chat_core::sampler::{self, Params, Rng};
use streammoe_chat_core::stop::{self, Scan};
use streammoe_chat_core::template::{self, Kind, Message, Role};
use streammoe_chat_core::tok::Tok;

const KIND: Kind = Kind::for_build(cfg!(feature = "qnext"), cfg!(feature = "nh"));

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

## Not here yet: a `Session` type

The next step is a `Session` that owns a `Ctx`, the tokenizer, the
template kind and the reuse state, with a streaming
`chat(&messages, &params, on_delta)`. It is not in this first step
because neither front end runs one sequence per context: serve's
engine keeps `--parallel` slots on one `Ctx`, admits requests between
decode steps and decodes every running slot in one
`Ctx::eval_requests` pass (speculative verify passes share that step),
and the chat page does the same with `--max-chats`, plus image
embeddings and prefill while typing. A `Session` that owns the `Ctx`
fits neither without rewriting their loops. The planned shape:

1. `Sequence`: one slot's state (request id, history, checkpoints with
   their logits, the `reuse::Ckpts` plan, the optional `DiskCache`)
   with `admit(&mut Ctx, prompt) -> Prefilled` (choose reuse, restore
   or load from disk, split the prefill at its checkpoints) and
   `checkpoint(&mut Ctx, logits)`. It borrows the `Ctx`, so serve's
   slots and the chat page's conversations can each hold one. This is
   serve's `Engine::admit` / `checkpoint` / `disk_load` / `disk_save`
   moved over; the crate would depend on `streammoe` with no model
   feature (behind an optional `engine` feature, so the crate still
   tests on its own), the front end's dependency choosing the model.
2. `Answer`: the decode side of one request (sampler state, stop scan,
   reasoning split, optional `Drafter`), fed one row of logits at a
   time, so batched decoding stays in the front end.
3. `Session` = `Ctx` + `Tok` + one `Sequence` + `Answer`, with the
   `chat(&messages, &params, on_delta)` loop: the single-conversation
   API for an embedding program.
