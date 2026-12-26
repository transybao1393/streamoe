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
