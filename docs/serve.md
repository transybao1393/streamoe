# OpenAI-compatible server

`tools/serve` builds `streammoe-serve`, a local inference server in
the spirit of llama.cpp's `llama-server`: OpenAI clients (the `openai`
Python and JS packages, Open WebUI, editors, agent tools) can use a
streammoe model unchanged, under the same hard memory cap as the chat
page. It has no web page; `GET /` answers with a short JSON pointer to
the API. Like `tools/chat` it is a standalone crate (the engine gains
no dependencies) built for one model at a time. Its chat templates,
tokenizer loading, sampler, stop strings, prompt lookup (`--spec`),
prefix-reuse planning and prompt cache on disk come from
[`streammoe-chat-core`](../crates/streammoe-chat-core/README.md),
shared with `tools/chat`; `tools/serve` itself holds the HTTP layer,
the API validation and the engine thread with its slots.

```bash
cd tools/serve
cargo run --release -- --model ~/models/qwen3-6-35b-a3b --cap-gib 4
# base URL: http://127.0.0.1:8080/v1
```

Other models: `--no-default-features --features a17b` (Qwen3.5-397B-A17B),
`q38` (Qwen3.8-Flash-Next), `q4` (Qwen4-35B-A3B), `qnext` (Qwen3-Next-80B-A3B), `qcn` (Qwen3-Coder-Next) or `nh` (NVIDIA-Nemotron-3-Nano-30B-A3B, experimental), the same
feature names as `tools/chat`. Setting up a model's files is in the
[README](../README.md#other-models).

## Flags

Names follow `llama-server` where the meaning is the same.

| Flag | Default | |
| --- | --- | --- |
| `--model DIR` (`-m`) | `~/models/qwen3-6-35b-a3b` | model folder: `artifacts/`, `root/` (and `root-3bit/`), `tokenizer.json` or `mlx-4bit/tokenizer.json` |
| `--precision 4\|3` | 4 | 3 reads packed 3-bit experts from `DIR/root-3bit` |
| `--cap-gib N` | none | hard memory cap, GiB |
| `--cap auto` | | cap = reclaimable memory − 1.5 GiB, at most `--cap-max` (default 16), rounded down to 0.25 GiB; refuses to start under 2.5 GiB |
| `-c`, `--ctx-size N` | 8192 | context **per slot** (llama-server divides `-c` among slots; here each slot gets all of it) |
| `-np`, `--parallel N` | 1 | request slots decoded together, 1–4 |
| `--host ADDR` | 127.0.0.1 | bind address; anything else prints a warning (and another if there is no `--api-key`) |
| `--port N` | 8080 | |
| `--api-key KEY` | none | require `Authorization: Bearer KEY` on every endpoint except `/`, `/health` |
| `--alias NAME` (`-a`) | the model folder's name | the model id `/v1/models` and responses report; requests may name any model |
| `--kv f32\|f16\|turbo4\|turbo3` | f32 | KV cache format, as in `tools/chat` (Nemotron-H too: f16 / turbo4 leave 0.5 / 1.0 GiB more hot tier at `-c 131072`) |
| `--prefetch N` | 6 (4 for q38, qnext, qcn; 2 for nh) | experts read ahead per layer (`0` = off) |
| `--guess cross\|prev` | cross | how the prefetch guesses the next experts |
| `--spec`, `--spec-min-match N` | off, 8 | prompt-lookup speculative decoding for greedy requests, `-np 1` only ([chat page notes](chat-page.md#speculative-decoding---spec)) |
| `--fast-dir DIR` | none | a second, faster disk holding `DIR/root` (or `DIR/root-3bit`): whole layer files and/or a warm tier |
| `--attn-threads N` | engine default | CPU attention threads |
| `--overhead-mib N` | 512 | room the budget plan keeps for memory it doesn't itemize (Metal / driver state, heap), when it decides whether the other parts fit the cap |
| `--reserve-mib N` | 256 | room left above the footprint measured at open, for what grows later; the hot tier gets the cap minus the measured footprint minus this |
| `--no-prompt-checkpoint` | checkpoint on with `-np 1` | see [Prompt cache](#prompt-cache) |
| `--prefix-checkpoint`, `--no-prefix-checkpoint` | on for `nh`, off otherwise | a second checkpoint before the prompt's end; see [Prompt cache](#prompt-cache) |
| `--checkpoint-every N` | 4096 for `nh`, 0 (off) otherwise | `-np 1`: also checkpoint a long prompt every N tokens, as many as 1/16 of the cap holds; see [Prompt cache](#prompt-cache) |
| `--cache-dir DIR`, `--cache-size GIB` | off, 8 | `-np 1`: save long prompts' states in `DIR` and reuse them, also after a restart; see [Prompt cache on disk](#prompt-cache-on-disk) |
| `--think` | off | thinking on by default (Qwen3.x; Qwen3-Next-Instruct has none) |
| `--temp`, `--top-k`, `--top-p`, `--min-p` | 0.7, 20, 0.8, 0 | sampling defaults for requests that leave them out (Qwen's non-thinking settings) |
| `--no-banner` | banner on | skip the startup logo; on a color terminal the plates animate for ~0.7 s (`STREAMMOE_NO_ANIM=1` draws it still); piped output, `NO_COLOR` or `TERM=dumb` get one plain line |

## Endpoints

| Endpoint | |
| --- | --- |
| `POST /v1/chat/completions` | chat, streaming (SSE) or not |
| `POST /v1/completions` | raw prompt (string, one-string array, or token ids), streaming or not |
| `GET /v1/models` | one model, `id` = `--alias`, with the server's settings under `meta` |
| `GET /health` | `{"status": "ok"}`; 503 while the model opens |
| `POST /tokenize` | `{"content": "…", "with_pieces": false}` → `{"tokens": […]}` |
| `POST /detokenize` | `{"tokens": […]}` → `{"content": "…"}` |
| `GET /slots` | per slot: `busy`, `tokens_cached`, `checkpoint`, `tok_s` and `last` (the last request's timings) |
| `GET /metrics` | Prometheus text, see below |
| `GET /favicon.ico`, `/favicon.svg` | the logo (`docs/media/favicon.svg`), for clients that show one |

The `/v1/` paths also answer without the prefix (`/chat/completions`).
`/slots`, `/metrics`, `/health` and the tokenizer endpoints answer
while requests decode.

### Chat completions

Request fields:

- `messages`: `system` (or `developer`), `user`, `assistant` and
  `tool` roles; `content` a string or an array of `{"type": "text"}`
  parts. An `assistant` message may carry `tool_calls` and a `tool`
  message answers one by `tool_call_id`. A last `assistant` message
  (without tool calls) is continued (the answer is appended to it).
- `tools`, `tool_choice`, `parallel_tool_calls`: see [Tool
  calling](#tool-calling).
- `stream`, `stream_options.include_usage` (a last chunk with `usage`
  and no choices).
- `max_tokens` / `max_completion_tokens`; without either, the answer
  may use the rest of the slot's context.
- `temperature` (0 = greedy), `top_p`, `top_k`, `min_p`, `seed` (per
  request: the same seed and settings give the same answer),
  `presence_penalty` / `frequency_penalty` (OpenAI's definition, over
  the tokens generated so far), `logit_bias`.
- `stop`: a string or up to 16 strings, matched on the decoded text
  (also across token boundaries) and not included in the answer.
- `n`: 1 only (anything else is a 400).
- `chat_template_kwargs.enable_thinking` (as in vLLM and llama.cpp):
  thinking on or off for this request. With thinking on, the answer's
  think block comes back as `reasoning_content` (in the message, or in
  stream deltas) and `content` holds the rest.
- `response_format`: `{"type": "text"}` (the default),
  `{"type": "json_object"}` or `{"type": "json_schema", ...}`: see
  [Structured output](#structured-output). `/v1/completions` takes it
  too.

The response is OpenAI's: `id`, `object` (`chat.completion` or
`chat.completion.chunk`), `created`, `model`, `choices[0]` with
`message` or `delta` and `finish_reason` (`stop`: end of answer or a
stop string; `length`: `max_tokens` or the context; `tool_calls`: the
answer called tools), and `usage`
(`prompt_tokens`, `completion_tokens`, `total_tokens`,
`prompt_tokens_details.cached_tokens`). Like llama-server, the
response (or the last stream chunk) also carries `timings`: prompt
tokens prefilled and reused (`prompt_n`, `cache_n`), prefill and
decode time and speed, the slot, and the expert MiB read from disk per
token and hot-tier hit rate while the request ran. A stream is
`data: {chunk}\n\n` events ending with `data: [DONE]`; the first
chunk carries the role.

Errors use OpenAI's shape, `{"error": {"message", "type", "param",
"code"}}`, with 400 (a bad field: `param` names it; a prompt over
the context: `code` `context_length_exceeded`), 401 (`--api-key`),
404, 405, 413 (body over 16 MiB), 500 (the engine failed; the slot is
reset) and 503 (the model is still opening). An error after a stream
started arrives as a `data: {"error": …}` event.

### Examples

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Name three primary colors."}],
  "max_tokens": 60, "temperature": 0}'

curl -N http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Count to five."}], "stream": true}'

curl http://127.0.0.1:8080/v1/completions -H 'Content-Type: application/json' -d '{
  "prompt": "The capital of France is", "max_tokens": 8, "temperature": 0}'
```

Python, with the `openai` package:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")  # or your --api-key
r = client.chat.completions.create(
    model="qwen3-6-35b-a3b",
    messages=[{"role": "user", "content": "Name three primary colors."}],
    max_tokens=60,
)
print(r.choices[0].message.content, r.usage)

for chunk in client.chat.completions.create(
        model="qwen3-6-35b-a3b", stream=True,
        messages=[{"role": "user", "content": "Count to five."}]):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

Open WebUI: *Settings → Connections → OpenAI API*, base URL
`http://127.0.0.1:8080/v1` (from a Docker container,
`http://host.docker.internal:8080/v1` with `--host 0.0.0.0` and an
`--api-key`), any key unless `--api-key` is set. The model list comes
from `/v1/models`.

## Slots, the queue and the cap

`-np N` opens N request slots. Each has its own KV cache (`--ctx-size`
positions) and linear-attention state, all planned under the cap when
the model opens, so `-np` never pushes memory past `--cap-gib`; what
the slots take comes out of the hot tier (on Qwen3.6-35B-A3B, F32 KV:
`ctx-size` × 40 KiB of KV plus 0.12 GiB of recurrence state per slot,
and 0.06–0.22 GiB of pass buffers). Up to N requests decode together:
one engine thread owns the model and, between decode steps, prefills
newly arrived requests (the running ones pause for it), then decodes
one token of every running request in one `eval_requests` pass. Each
answer is token for token what it would be alone. Requests beyond N
wait in a FIFO queue (`/metrics` `requests_deferred`). A client that
disconnects is dropped from the queue, or stops decoding and frees its
slot within one step.

Serving requests together is about fairness, not speed: at a fixed cap
total tok/s stays near that of one request at a time, because
concurrent requests need the union of their experts and the extra
slots shrink the hot tier ([measurements](chat-page.md#several-chats-at-once)).
A bigger cap, a smaller `--ctx-size` or `--kv f16` leave more hot tier.

## Prompt cache

A slot keeps its tokens when a request ends. A new request goes to the
idle slot whose cached tokens are the longest prefix of its prompt,
and only the rest is prefilled; with no match it takes an empty slot,
else the one idle longest, and starts from 0. A client continuing a
conversation sends the whole history again, and the server renders an
earlier answer exactly as it sits in the cache (the template's empty
think block, the text, `<|im_end|>`), so only the new user turn is
prefilled. `usage.prompt_tokens_details.cached_tokens`, `timings.cache_n`,
`/slots` and the log show what was reused.

The KV cache could be cut back to a shorter prefix, but the
linear-attention recurrence cannot ([known issues](known-issues.md)),
so a slot is reused only when all of its tokens match. With `-np 1`
the slot also keeps one checkpoint (`Ctx::checkpoint_pos`) at the end
of its last prompt, with that prompt's last logits: a request that
repeats the prompt (a regenerated answer, the same question at
temperature 0) restores it and prefills nothing, and one that extends
the prompt but not the answer (a reply to a thinking answer whose
reasoning the client left out, an answer cut by a stop string)
restores it and prefills the rest. The checkpoint buffer is planned
under the cap, sized for a snapshot at the full `--ctx-size`, and its
room comes out of the hot tier (0.22 GiB at 4096 positions, F32 KV);
`--no-prompt-checkpoint` turns it off. With `-np` > 1 there is no
checkpoint (the engine checkpoints the default request only).

With `--prefix-checkpoint` the slot keeps a second checkpoint, at the
last multiple of 256 tokens at least 64 tokens before the prompt's
end (the prompt is prefilled up to there, checkpointed, then
finished). A prompt that changes only in its last 64–320 tokens — a
new question after the same long document, an edited last message —
restores it and prefills only the tail; the log says `reused
(checkpoint)`. It is on by default for Nemotron-H (`nh`), whose
checkpoints hold its Mamba-2 state only (48 MiB at any length: the
attention K / V rows stay in the cache, which only appends past the
checkpoint), and off for the Qwen hybrids, whose checkpoints hold the
whole KV cache (a second buffer of the size above). If the second
buffer does not fit the cap, the server opens with one.

With `--checkpoint-every N` (default 4096 for `nh`, off otherwise) a
long prefill also stops every N tokens to checkpoint, so a prompt
edited anywhere — a changed sentence in the middle of a document —
restores the latest checkpoint at or before its first changed token
and prefills from there. Restoring drops the checkpoints past it (the
new prefill overwrites their K / V rows); the prefill then lays new
ones. The interval checkpoints get at most 1/16 of the cap: fewer
buffers are spread further apart, on multiples of 1024 tokens (at
`-c 33000`: every 6144 tokens with 5 buffers at 4 GiB, every 4096 with
8 at 6 GiB). If they do not fit at open the server halves their
number until they do. When the slot is full a new checkpoint replaces
the oldest one off the interval grid (an earlier prompt's end or
prefix point). For the Qwen hybrids, whose checkpoints hold the whole
KV cache, the flag is opt-in and the cap share usually leaves room for
none.

### Prompt cache on disk

`--cache-dir DIR` (`-np 1`) saves a long prompt's state to a file in
`DIR` and reuses it on a later request that starts with the same
tokens, also after the server restarts. The state is saved at the
prefix checkpoint's point (the last multiple of 256 tokens at least 64
before the end, prompts of 1024 tokens or more), so the same document
with a new question loads it and prefills only the tail. A request
loads the longest saved prefix of its prompt when it holds more than
256 tokens beyond what the slot could reuse in memory; the log says
`reused (disk, loaded in … ms)`.

A file is the tokens and the full sequence state (Nemotron-H: the
Mamba state and the attention K / V rows, 420 MiB at 31,744 tokens),
named by a hash of the model and of the tokens, and is loaded only
for the same model (variant, `--precision`, `--kv`, vocabulary, the
weight file's size and time) and only if its tokens match the prompt's
exactly. Saving streams the state from the GPU buffers to the file and
loading streams it back into them, with no host copy of the state, so
the footprint does not move under the cap (Nemotron-H; the other
families save into and load from one host buffer of the state's size).
Files bypass the page cache. `--cache-size GIB` (default 8) bounds
the directory; least recently used files are deleted first (a hit
counts as a use), and files of other models in the directory count
toward it too. Files are written under a `.tmp` name and renamed, so
a crash leaves no partial file.

## Structured output

`response_format` constrains the answer to JSON, as in OpenAI's API:

- `{"type": "json_object"}`: any JSON object.
- `{"type": "json_schema", "json_schema": {"name": "…", "schema": {…},
  "strict": true}}`: a value that validates against the schema. With
  `strict: true` a keyword outside the [supported
  subset](#supported-schema-subset) is a 400 that names it and where it
  is; without it such keywords are ignored (the answer then validates
  against the schema without them). Annotations (`title`,
  `description`, `default`, `examples`, `$comment`, …) are always fine.
- llama.cpp's `{"type": "json_object", "schema": {…}}` is that schema,
  not strict.

At every step the server masks the logits: a token whose bytes would
make the text invalid gets −∞, and the end of the answer is allowed
only once the value is complete; sampling (penalties, `logit_bias`,
temperature, top-k / top-p / min-p, the seed) then runs as usual over
the allowed tokens, so greedy stays deterministic. When the value is
complete the answer ends at once (`finish_reason` `stop`) without
another decode step. An answer cut by `max_tokens` (`finish_reason`
`length`) or by a `stop` string is incomplete JSON, as in OpenAI's API.

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Describe three fruits and their colors as a JSON object."}],
  "response_format": {"type": "json_object"}, "max_tokens": 200, "temperature": 0}'

curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Extract the person: Maria Chen, 34, a senior data engineer at Northwind in Seattle since 2021, codes in Python, SQL and Rust."}],
  "max_tokens": 300, "temperature": 0,
  "response_format": {"type": "json_schema", "json_schema": {"name": "person", "strict": true, "schema": {
    "type": "object",
    "properties": {
      "name": {"type": "string"},
      "age": {"type": "integer"},
      "employer": {"type": "object", "properties": {"company": {"type": "string"}, "city": {"type": "string"}},
                   "required": ["company", "city"], "additionalProperties": false},
      "seniority": {"enum": ["junior", "mid", "senior", "principal"]},
      "languages": {"type": "array", "items": {"type": "string"}, "maxItems": 5}
    },
    "required": ["name", "age", "employer", "seniority", "languages"],
    "additionalProperties": false}}}}'
```

With the `openai` package, `client.chat.completions.create(...,
response_format={"type": "json_schema", "json_schema": {...}})`, and
`client.beta.chat.completions.parse(..., response_format=MyModel)`
(Pydantic: its `$defs` / `$ref` are supported) work unchanged.

### Supported schema subset

| Keyword | |
| --- | --- |
| `type` | `object`, `array`, `string`, `number`, `integer`, `boolean`, `null`, or an array of them (`["string", "null"]`) |
| `properties`, `required` | the listed properties only, **in the schema's order**; optional ones may be left out; a `required` name must be listed |
| `additionalProperties` | `false` (or anything, with `properties`: extra keys are never written); an object without `properties` takes any keys, with values of the `additionalProperties` schema (`false`: only `{}`) |
| `items`, `minItems`, `maxItems` | one schema for every item (no tuple form) |
| `minLength`, `maxLength` | in code points |
| `enum`, `const` | any JSON values, written exactly as serialized compactly (`["a",1]`) |
| `anyOf` | alternatives, also nested and overlapping (several are followed until the text decides) |
| `allOf` | with one schema only |
| `$ref`, `$defs`, `definitions` | local references (`#/$defs/X`, any JSON pointer, `#`), recursion included |

Refused under `strict`: `pattern`, `format`, `minimum` / `maximum`,
`multipleOf`, `oneOf`, `not`, `if` / `then`, `prefixItems`,
`uniqueItems`, `patternProperties`, `propertyNames`,
`min/maxProperties`, `dependentRequired`, remote `$ref`. Also a 400: a
schema no finite value satisfies (`minLength` above `maxLength`, an
empty `enum`, a required property that needs itself forever) and a
`$ref` / `anyOf` loop with no value in between.

Whitespace is the model's: up to 32 bytes (space, tab, newline, CR)
between two JSON tokens, so it writes `{"name": "Maria"}` or
pretty-prints as it was trained to; none before the value, after it,
or between a key and its colon. (A compact-only first version made
Nemotron-H write `{"name":", Maria Chen"` and empty keys: the tokens
it wanted, `": "` and newlines, were refused.) Numbers have at most 16 integer
digits, 16 fraction digits and a 2-digit exponent (every one fits an
f64), and an integer is never `-0`. Strings are valid UTF-8 (a token
that holds part of a character is allowed where the character may
continue), escapes are JSON's, and `\u` escapes of surrogates are
refused (a character outside the BMP is written as itself). Nesting
is limited to 128 levels.

### Thinking and drafts

A request with `response_format` (`json_object` or `json_schema`)
runs with thinking off, whatever `enable_thinking` or `--think` say:
the template opens the answer with the empty think block and the
constraint starts at the answer's first token. Constraining the text
after a think block would also work but costs the whole reasoning
before the JSON; ask without `response_format` for that.

`--spec` (prompt-lookup drafting) is off for constrained requests: a
draft is checked against the plain argmax, not the masked one.
Unconstrained requests run the same code path as before, with no mask.

### Cost

The mask runs on the CPU between decode steps. Its vocabulary (every
token's raw bytes in a trie) is built on the first constrained request:
131,072 tokens / 266,358 nodes in 0.11 s for Nemotron-H, 248,077 /
591,650 in 0.23 s for Qwen3.6. A step walks the trie with the
recognizer, skipping a refused byte's whole subtree; inside a string
without length bounds the tokens free of `"` and `\` are a precomputed
set and only the rest is walked; masks are cached by recognizer state.
Measured on the tokenizers alone (`cargo run --release -p
streammoe-chat-core --example constrain_bench -- MODEL_DIR [nh]`,
random walks): 0.05–0.3 ms per walked step (p99 0.26 ms Nemotron-H,
0.33 ms Qwen), 0.05 ms from the cache; a string with `minLength` /
`maxLength` counts its characters and takes the slow walk, up to
~6.6 ms (Nemotron-H) per step.

On the model (NVIDIA-Nemotron-3-Nano-30B-A3B, `nh`):

Setup: M3 Pro 18 GB, other apps open, internal SSD, `--cap-gib 4 -c
4096`, one slot, default flags, 2026-12-26, same server for every row.

| Request | Sampling | Tokens | Decode tok/s | Mask ms/token (max) | Valid |
| --- | --- | --- | --- | --- | --- |
| extract a person (nested object, array, enum, `anyOf` null) | greedy | 101 | 8.41 | 0.11 (0.56) | yes |
| same, streamed | greedy | 101 | 8.63 | 0.11 (0.29) | yes |
| same | t 0.7, seed 7 | 95 | 8.34 | 0.10 (0.28) | yes |
| `json_object`: three fruits | greedy | 67 | 9.19 | 0.12 (0.34) | yes |
| same | t 0.7 | 67 | 8.98 | 0.12 (0.35) | yes |
| unnatural schema (`zz_score`, enum `QX-1..3`, 3 codes of ≤ 4 chars) for "What is the capital of France?" | greedy | 65 | 8.85 | 0.44 (3.97) | yes |
| same | t 0.7 | 46 | 8.95 | 0.45 (3.92) | yes |
| the extraction prompt, no `response_format` | greedy | 163 | 8.54 | – | – |

Every answer parsed and validated (Python `jsonschema`); the mask is
0.1% of a ~110 ms decode step (0.4% with bounded strings), within the
run-to-run noise of decode speed. The three short prompts of the
Nemotron-H baseline, unconstrained, gave the same answers as before
the change. Without `response_format` the free answer to the
extraction prompt invents its own keys (`current_position`,
`start_date`, …); with it the model fills the schema's.

## Tool calling

`/v1/chat/completions` takes OpenAI's tool calling, streamed or not:

- `tools`: `[{"type": "function", "function": {"name", "description",
  "parameters"}}]`, `parameters` a JSON schema of an object (the
  [supported subset](#supported-schema-subset) is enforced on the
  arguments; other keywords are ignored). Names are 1–64 letters,
  digits, `_` or `-`.
- `tool_choice`: `"auto"` (the default with tools), `"none"`,
  `"required"`, or `{"type": "function", "function": {"name": …}}`.
- `parallel_tool_calls` (default `true`): more than one call per
  answer.
- In `messages`: an `assistant` message with `tool_calls` (`[{id,
  type: "function", function: {name, arguments}}]`, `arguments` a JSON
  object as a string) and `tool` messages with `tool_call_id` and the
  result as `content`.

The answer comes back as `choices[0].message.tool_calls` (`[{id:
"call_…", type: "function", function: {name, arguments}}]`, `arguments`
a JSON string) with `finish_reason` `"tool_calls"`; `content` holds
what the model wrote before the calls, or is `null`. A stream sends a
call's first delta with its `index`, `id`, `type` and `name` (and
`arguments: ""`), then `arguments` in pieces under the same `index`,
as OpenAI does.

The prompt and the calls use the model's own chat template, followed
byte for byte (checked against `chat_template.jinja` rendered by
Hugging Face's `apply_chat_template`): Nemotron-3-Nano lists the tools
as XML after the system prompt, Qwen3.6 as one JSON object per tool
before it, and both have the model write calls as

```text
<tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
</function>
</tool_call>
```

(a string argument as raw text, any other as JSON) and get results as
`<tool_response>` blocks in a user turn. Qwen4 builds use Qwen4's own
template: the tool list goes in its reasoning-effort system turn (`Reasoning
effort is set to off.`, `high` with thinking on), calls follow the
answer's text with no separator, and each result is a `tool` turn.
Qwen3.8 builds use the Qwen3.6 format (their template writes calls the
same way; the tool list's wording differs slightly). Qwen3-Next / Qwen3-Coder-Next builds
(`qnext`, `qcn`) do not take tools yet: their templates are not on this
machine to follow.

What each `tool_choice` does:

| `tool_choice` | prompt | answer |
| --- | --- | --- |
| `auto` | tools listed | free text (and a think block, with thinking on); once the model writes `<tool_call>` after the think block, the rest of the call is constrained: one of the tools' names, then arguments that validate against its `parameters` (in the schema's order, every required one), then `</tool_call>`, then another call (`parallel_tool_calls`) or the end. Text before the calls is `content`; none after them. |
| `required` | tools listed | one call or more (one without `parallel_tool_calls`), constrained from the first token; no think block. |
| a named function | tools listed | exactly one call of that function, constrained from the first token; no think block. |
| `none` | no tools | a plain answer: the same request as without `tools`. |

The constraint is the [structured output](#structured-output) one
(`constrain`): each step masks the tokens that would break the call, so
every call parses and its arguments validate against the tool's
schema. A request without `tools` (or with `tool_choice: none`) takes
the same path as before, with no mask. An answer cut by `max_tokens` in
the middle of a call drops that call (`finish_reason` `length`).

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
  "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Current weather in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"},
      "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}],
  "temperature": 0, "max_tokens": 200}'
# → "finish_reason": "tool_calls", "message": {"content": null, "tool_calls": [{"id": "call_…",
#    "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]}
```

With the `openai` package, the usual loop:

```python
import json
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
tools = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
messages = [{"role": "user", "content": "What is the weather in Paris?"}]
while True:
    r = client.chat.completions.create(model="x", messages=messages, tools=tools, temperature=0)
    m = r.choices[0].message
    if not m.tool_calls:
        print(m.content)
        break
    messages.append(m)
    for c in m.tool_calls:
        args = json.loads(c.function.arguments)
        result = {"city": args["city"], "temp_c": 18, "sky": "light rain"}  # your function here
        messages.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(result)})
```

### Thinking

With thinking on (`chat_template_kwargs.enable_thinking`), `auto`
lets the model reason first: the think block comes back as
`reasoning_content`, and a `<tool_call>` inside it is reasoning, not a
call. `required` and a named function turn thinking off (the answer
is the calls alone), as `response_format` does.

### Measured

Setup: NVIDIA-Nemotron-3-Nano-30B-A3B (`nh`), 4-bit, internal SSD,
`--cap-gib 4 -c 4096`, greedy, M3 Pro 18 GB with other apps open; two
tools (`get_weather {city, unit?}`, `get_time {timezone}`).

| Request | `tool_choice` | Answer | Decode |
| --- | --- | --- | --- |
| "What's the weather like in Paris right now?" | auto | `get_weather {"city":"Paris"}`, same streamed (OpenAI-shaped deltas) | 7.6–8.0 tok/s |
| the same + the tool's result | auto | "The current weather in Paris is 18°C with light rain …" (from the result) | 8.3 tok/s |
| "I am planning a picnic in Rome tomorrow." | required | `get_weather {"city":"Rome"}`, `get_time {"timezone":"Europe/Rome"}` | 7.8 tok/s |
| "Hello! How are you?" | `get_weather` | `get_weather {"city":"Paris","unit":"celsius"}` | 7.6 tok/s |
| the weather question | none | a plain answer (no real-time data, check a weather service) | 9.1 tok/s |
| "What's the weather in Paris, and what time is it in Tokyo?" | auto | both calls in one answer; then an answer using both results | 7.8 tok/s |
| "What is 2 + 2?" | auto | "… The answer is **4**." (no call) | 6.9 tok/s |
| the weather question, thinking on | auto | 440 tokens of reasoning, then `get_weather {"city":"Paris"}` | 8.2 tok/s |

Every call parsed and validated against its tool's schema
(`jsonschema`). Without tools the same server decodes 8.0–9.1 tok/s on
the baseline prompts, with the same answers as before tool calling.

### Limits

- `tools` with `response_format` is a 400 (unless `tool_choice` is
  `none`).
- A string argument is raw text in the call format, so `minLength` /
  `maxLength` / `pattern` on it are not enforced; it cannot contain
  `\n</parameter>\n` (that ends it). Arguments come in the schema's
  order; additional properties are never written. Nemotron-H may write
  a boolean or null argument as Python's `True` / `False` / `None` (its
  template's own spelling); they come back as JSON.
- In `auto` the model decides whether to call: a question that needs
  no tool is answered directly; a model that writes about a tool
  instead of calling it is not forced.
- History: earlier calls are rendered from `tool_calls` as the
  template writes them; Qwen3.6's template drops the empty think block
  of assistant turns before the last user message and streammoe keeps
  it (as for plain turns), so those turns differ by that block.
- No `--spec` drafting for `auto` requests with tools (the grammar can
  start mid-answer).

## `/metrics`

Prometheus text, names prefixed `streammoe:` (llama-server's
`llamacpp:` names where they exist): `requests_total`,
`prompt_tokens_total`, `prompt_tokens_cached_total`,
`tokens_predicted_total`, `prompt_tokens_seconds` and
`predicted_tokens_seconds` (average prefill and per-request decode
speed), `last_tokens_seconds`, `requests_processing`,
`requests_deferred`, `decode_disk_mib_per_token` (expert MiB read
from disk per decode token since open), `prefill_disk_bytes_total`,
`fast_dir_bytes_total`, `hot_tier_hit_ratio`, `hot_tier_resident`,
`hot_tier_capacity`, `memory_bytes` and `memory_peak_bytes` (process
footprint), `memory_cap_bytes`, `memory_cap_ratio` and
`host_reclaimable_bytes`.

## Not supported yet

- Grammars other than JSON (GBNF, regex), and the schema keywords
  outside the [supported subset](#supported-schema-subset).
- Tool calls on Qwen3-Next / Qwen3-Coder-Next builds (`qnext`, `qcn`:
  `tools` is a 400 there unless `tool_choice` is `none`), and tools
  together with `response_format`.
- Images (`image_url` parts; the chat page has the vision encoder),
  embeddings, `logprobs`, `n` > 1, `echo` and `suffix`.
- Reuse at an arbitrary point between a slot's checkpoints (only the
  checkpointed positions can be restored), and checkpoints with
  `-np` > 1.
- Switching the model, precision or cap without a restart.
