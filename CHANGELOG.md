# Changelog

## Unreleased

### Fixed

- **The server spent 16 ms per token copying the vocabulary**: `Tok::decode` (chat-core, used by `Answer::next` on every generated token) asked tokenizers for `get_vocab_size(true)`, which builds the whole ~248K-entry vocabulary map: 14.4 ms per call on an M3 Pro (`examples/decode_bench.rs`). The size is now read once when the tokenizer is wrapped. Server, a3b 4-bit at 4 GiB, standard prompts, 5 interleaved rounds each: 10.39 → 12.19 tok/s median (+17%), server-only time 16.1 → 0.19 ms per token, answers identical, peak 3.64 → 3.63 GiB. The call shipped with the first server (07cfee9, 2026-12-25, `tools/serve/src/tok.rs`) and moved into chat-core with it, so every server number since 2026-12-25 includes this cost; `verify_bench` and the engine counters do not. Paired by round, the 13.3 ms per token saved is 16.0 ms less server time, 3.0 ms less I/O wait and 5.7 ms more non-I/O engine time.
- **Decode read twice the expert bytes it needed (cross-layer prefetch)**: since db49d01 the cross guess ranked 16 candidates and read the strongest `prefetch_experts` of them not in the hot tier, so the better the hot tier, the weaker the guesses it read. On Qwen3.6-35B-A3B at 4 GiB with prefetch 6, 221 experts were prefetched per token and 36% of them used; decode was no faster than with prefetch off. The guess now reads its top `prefetch_experts` minus the resident ones again (the rule before db49d01), in the single-token, multi-token and Flash-Next / Qwen4 paths (`io::prefetch::cross_pool`). M3 Pro, 4 GiB, 5 runs each in random order: 4-bit 6.59 ± 0.12 → 7.79 ± 0.04 tok/s, 411 → 207 MiB per token; packed 3-bit 7.57 ± 0.14 → 8.53 ± 0.22, 303 → 143 MiB; hot-tier hits and answers unchanged. The commit itself against its parent (`verify_bench`, 4-bit, 4 GiB, 5 alternating rounds): 7.63 ± 0.41 vs 9.01 ± 0.22 tok/s, 426 vs 232 MiB per token, hits 64% both. Qwen4-35B-A3B at 6 GiB (prefetch 4): same speed (5.85 ± 0.03 vs 5.92 ± 0.33 tok/s), 303 → 140 MiB per token. Found from the three-Mac benchmark (disk per token doubled since the 2026-10-28 build while hits held). `STREAMMOE_CROSS_POOL=<n>` overrides the number of ranked candidates, for A/B runs.
- **Command-line checking for every binary**: `streammoe-chat`, `quality`, `batch_bench`, `spec_bench`, `verify_bench` and `constrain_bench` now print their usage on `--help` and stop with an error (exit 2) on an unknown argument, a flag without its value or a missing required flag, before any model opens (`streammoe_chat_core::cli`). Before, `streammoe-chat` ignored flags it did not know, so `--help` or a mistyped `--cap` opened the model with no memory cap, and the benches panicked on a missing `--model`. `streammoe-node` and `streammoe-coord` print their usage on `--help`.
- **Qwen4 and Qwen3.8-Flash-Next over the memory cap after a long prompt**: the end-of-prompt checkpoint built the sequence state in a temporary host copy before writing it into its buffer (0.4 GiB at 8K tokens), so an 8K-token prompt's first decode failed at 6 GiB on Qwen4-35B-A3B one run in two (peak 6.04 GiB). `state_save` / `state_load` of the Flash-Next engine now copy in place, the format unchanged; the same run peaks at 5.74 GiB.
- **Qwen4's chat template**: Qwen4 builds used Qwen3.6's prompt format. They now use Qwen4's own (`Kind::Qwen4` in `streammoe-chat-core`): the reasoning-effort system turn (`Reasoning effort is set to off.`, `high` with thinking on) with the tool list in it, a request's system message as a second system turn, `<think></think>` as the empty think block, calls right after the text and tool results as `tool` turns; checked byte for byte against the model's `chat_template.jinja` (13 conversations). With tools listed, Qwen4-35B-A3B answered "What is 2 + 2?" with "2" under the old prompt and "4" now; every tool, structured-output, multi-turn and long-document check of `tools/model_check/qwen4.py` passes (25 of 25 at 6 GiB), decode 6.3–8.6 tok/s, about as before (6.1–8.2). `Kind::for_build` takes a third argument, the `q4` feature.
- **Nemotron-H over the memory cap after a long prompt**: the end-of-prompt checkpoint copied the whole sequence state once more on the host (0.42 GiB at 32K tokens), so a 32K prompt's first decode failed at 5 GiB. `state_save` / `state_load` now copy in place and checkpoints keep the Mamba state only.

### Added

- **Decode chain, experimental and off by default (`STREAMMOE_CHAIN=1`, or `linear` for the linear-attention layers only)**: for a layer whose experts are all resident (the hot tier holding the whole layer, or mmap'd files), decode routes on the GPU (`moe_route_chain`: top-K, weights and the shared-gate score) and runs the experts through a table of their GPU addresses (`dequant_matvec_4bit_v3_experts_ind`, `_3bit_`), in the same command buffer as the layer's attention, so the layer no longer waits for its router logits; linear-attention layers then need no CPU, a full-attention layer waits once, for its CMD1. It chains only when every MoE layer is resident (20 GiB, or mmap'd files): with 7 of 40 layers chained at 6 GiB decode was 2.2–2.4 ms per token slower (the layer after a chained one loses its prefetch guess); `STREAMMOE_CHAIN_PARTIAL=1` chains the resident layers anyway, for tests. The first decode token logs how many layers chain (`[chain] All: chaining 40 of 40 layers`). Chained layers are pinned in the hot tier and traced as `chain.layer` (`STREAMMOE_GPU_TIMING`; `tools/gpu_timing_report.py` counts them toward decode tokens and reports waits and GPU busy / idle per path). The GPU router picks the CPU's experts in the same slots (12,560 recorded router inputs; weights within 1.2e-7); chained decode keeps the greedy token on every step (logits within 2.1e-5). `STREAMMOE_HOT_SEED_LAYERS=N` seeds the first N layers whole, to test it under small caps; `STREAMMOE_GATE_DUMP=<path>` writes the CPU router's inputs, for `tests/chain_route.rs`. Speed is measured on the Studio before it becomes the default (docs/device-remeasure.md, Part 1c).
- **`tools/model_check/`: checks on real models, one script per family** (Qwen3.6, Qwen3-Next / Coder-Next, Qwen3.8-Flash-Next, Qwen4, Qwen3.5-A17B, Nemotron-H) on a shared runner: it builds `streammoe-serve` with the family's feature, starts it under the cap with the host's locks and a memory guard, and checks short prompts, structured output, tool calling (or the 400 where tools are refused), a long document and multi-turn reuse; the peak footprint must stay under the cap; `--compare DIR` lists the greedy answers that changed since an earlier run.
- **Tool calling in `streammoe-serve` and `Session`**: `tools`, `tool_choice` (`auto`, `none`, `required`, a named function) and `parallel_tool_calls` on `/v1/chat/completions`, streamed or not, in OpenAI's shape (`message.tool_calls` with `finish_reason` `tool_calls`; stream deltas with `index`, then `id` / `name`, then `arguments` pieces), and the `tool` role and assistant `tool_calls` in `messages`. The prompt lists the tools and writes earlier calls and results in each model's own template (Nemotron-3-Nano's XML tool list, Qwen3.6's JSON lines; both call as `<tool_call>` / `<function=…>` / `<parameter=…>`), checked byte for byte against the templates on disk rendered by Hugging Face's `apply_chat_template` (19 cases). Calls are constrained with the `constrain` recognizer, extended with markup nodes: `required` and a named function from the first token, `auto` from the moment the model writes `<tool_call>` (after any think block); every call parses and its arguments validate against the tool's schema. `none` and tool-free requests take the unchanged path. In `Session`: `Params::tools` / `tool_choice` / `parallel_tool_calls`, `Output::tool_calls`, `Delta::ToolCall` / `ToolArgs`, `Message::calls` / `Message::tool_result`; `examples/chat.rs --tools` runs a demo tool loop. Qwen3-Next builds (`qnext`, `qcn`) refuse tools (400) for now. NVIDIA-Nemotron-3-Nano-30B-A3B at 4 GiB, greedy: every call of 9 tool requests (auto streamed and not, required, named, none, two tools in parallel, thinking on) parsed and validated against its schema, the model answered from the results it was sent, and a question needing no tool was answered directly; decode 7.6–8.3 tok/s with tools against 8.0–9.1 without; the three baseline prompts gave the same answers as before.
- **`Session`: streammoe from Rust in a few lines** (`streammoe_chat_core::session`, feature `engine` of `streammoe-chat-core`). `Session::open(model_dir, SessionConfig { cap_gib, n_ctx, .. })` then `chat(&messages, &params, |delta| ...)`: the chat template, prefix reuse across turns (only the new message is prefilled), checkpoints along long prompts, an optional prompt cache on disk, sampling, stop strings, the think / reasoning split, structured output (`Params::format`), cancellation (`Flow::Stop` from the callback or `Params::cancel`), and an `Output` with text, reasoning, token counts, finish reason and timings; `complete` / `complete_tokens` for raw text or ids. The `engine` feature selects no model: the program enables one `model-*` feature on its own `streammoe` dependency. `examples/chat.rs` is a terminal chat on it (`--features nh`).
- **`Sequence` and `Answer` in `streammoe-chat-core`**, used by `streammoe-serve`: `Sequence` is one slot's tokens, checkpoints and disk cache (`prepare`, `prefill`, `checkpoint`; engine calls through the `EvalCtx` trait), `Answer` one request's decode side fed one row of logits at a time. serve's per-slot admit / checkpoint / disk logic and per-request decode bookkeeping moved there unchanged; both are unit-tested without a model.
- **Structured output in `streammoe-serve`**: `response_format` `{"type": "json_object"}` and `{"type": "json_schema", "json_schema": {"schema": …, "strict": true}}` on `/v1/chat/completions` and `/v1/completions`, OpenAI's request shape. Each step masks the logits to the tokens that keep the answer valid JSON (whitespace as the model writes it, at most 32 bytes per gap; end of answer only once the value is complete), then samples as usual. Supported: `type` (also arrays), `properties` (generated in the schema's order), `required`, `additionalProperties`, `items`, `minItems` / `maxItems`, `minLength` / `maxLength`, `enum`, `const`, `anyOf`, `allOf` of one, local `$ref` / `$defs` with recursion; under `strict` any other keyword is a 400 naming it. Constrained requests run with thinking off and without `--spec` drafting; unconstrained requests are unchanged. NVIDIA-Nemotron-3-Nano-30B-A3B at 4 GiB: every answer of seven constrained requests (greedy and temperature 0.7, a nested extraction schema, `json_object`, a schema the model would not follow on its own) parsed and validated; the mask costs 0.1–0.45 ms per token (0.05–0.3 ms on Qwen3.6's 248K vocabulary), 0.1–0.4% of a decode step; decode 8.3–9.2 tok/s against 8.5 unconstrained. The code is `streammoe-chat-core`'s new `constrain` module (a byte-level pushdown recognizer and a trie over the vocabulary's raw token bytes), no third-party grammar engine.
- **`streammoe-serve --cache-dir DIR`: a prompt cache on disk.** A long prompt's state is saved to a file (keyed by the model and a hash of its tokens, least recently used files deleted past `--cache-size`, default 8 GiB) and loaded by a later request with the same start, also after a restart. Nemotron-H, 32K-token document, 4 GiB cap: 31,744 tokens loaded in 0.12 s and the new question answered in 4.9 s, instead of 222 s of prefill. New engine API `Ctx::state_write` / `Ctx::state_read`, which for Nemotron-H stream the state straight between the GPU buffers and the file (no host copy, so the cap holds).
- **`streammoe-serve --checkpoint-every N`** (default 4096 for `nh`, off otherwise): checkpoints along a long prefill, as many as 1/16 of the cap holds, so a prompt edited anywhere prefills only from the checkpoint before the edit. A 32K document with a sentence inserted in the middle: 12,288 tokens reused, 152 s instead of 224 s; their buffers (1/16 of the cap) come out of the hot tier, decode ~4% slower at 4 GiB.
- **Qwen4-35B-A3B (experimental)**: feature `model-qwen4-35b-a3b`, `q4` in `tools/chat` and `tools/serve`, and a converter (`tools/model_layer/qwen4/convert.py`). It runs the Qwen3.8-Flash-Next code path with group-64 quantization and a BF16 router: 4.9–6.6 tok/s in 4–6 GiB on an 18 GB M3 Pro. Packed 3-bit experts are not supported for it yet.
- A BF16 matvec for unquantized router weights, on both backends.
- **Compact KV for Nemotron-H** (`kv_format`, `--kv f16|turbo4|turbo3` in `tools/serve`): the attention layers' K / V take 6 / 1.6 / 1.2 KiB per token instead of 12 (plus a 2 KiB shared f32 scratch), and the hot tier gets the rest: at 128K positions under a 4 GiB cap it grows from 0.33 GiB (F32) to 0.83 (F16) and 1.38 (Turbo4). The passphrase is found in 8K- and 32K-token prompts with every format; F16 answers match F32 word for word, Turbo4 / Turbo3 reword some answers. Snapshots of a compact format are `NHS1` v2.
- **NVIDIA-Nemotron-3-Nano-30B-A3B (experimental)**: Nemotron-H (`nemotron_h`), NVIDIA's hybrid of Mamba-2, MoE and attention layers. Feature `model-nemotron-h-30b-a3b`, `nh` in `tools/chat`, `tools/serve` and `tools/get_model.py`, and a converter, an MLX reference and a tiny test model in `tools/model_layer/nemotron_h/`. Its own engine in `model_layer/nemotron_h/` adds the Mamba-2 conv and scan, the gated group norm, ReLU² experts and the sigmoid router with a correction bias, on Metal and on the CPU backend. On the tiny model it matches MLX within 3.2e-6 (relative), prefill and decode, with state save / load and checkpoints. The real model decodes 8.5–9.2 tok/s in a 4 GiB cap and 8.9–10.8 in 6 GiB (internal SSD). Packed 3-bit experts and several requests at once are not supported for it yet.

### Changed

- **Decode skips the expert-read pool when a layer misses nothing**: with every routed expert in the hot tier or prefetched, the layer no longer wakes the 8-thread read pool for an empty pass (35–46 µs a layer in a microbenchmark), in the single-token and multi-token paths. At 100% hits that is about 1.5–1.9 ms per token over 40 layers, which the I/O-wait counter showed as ~1.4 ms per token at 0 MiB per token (M4 Max Studio, 20 GiB); on the M3 Pro at 4 GiB few layers miss nothing, so no change there. Greedy answers unchanged (21 of 21, model check at 4 GiB).
- **Faster CPU decode attention** (`attn::sdpa::sdpa_cpu_pool`, the F32 KV path of the full-attention layers): the 8 query heads of a KV head are served together over blocks of rows, so each K / V row is read once for all of them; QK and PV run on NEON FMA (4 heads × 2 rows, 4 heads × 8 dims in registers) instead of a scalar add chain, and the softmax uses a polynomial exp (within 2 ULP of libm) instead of `expf` per element. Threads split the work by KV head and row block (block size from the row count only) and the blocks merge in a fixed order, so the output is the same for any thread count. One layer, M3 Pro, 4 threads: 256 rows 0.224 → 0.045 ms, 1K 0.863 → 0.128, 4K 3.56 → 0.434, 8K 8.79 → 1.56, 32K 42.2 → 7.66 (5–9×; from 8K rows reading K / V sets the pace). Against an f64 reference 2–4e-7 relative (was up to 2.6e-6). A3b 4-bit at 4 GiB, server, M3 Pro: decode after an 8K-token prompt 4.21–4.64 → 5.83–7.29 tok/s and after a 32K one 1.71–1.84 → 4.32–5.25 (2 rounds each, alternating); 1500-token answers 4.4% faster (paired median −5.4 ms per token, gain 4.0–6.2%, 3 pairs), short answers no clear change (gain −1.0% to +3.9%, 3 pairs: the kernel can save only 1–2 ms there); the greedy answers of the full model-check suite are word for word the same as before (25 of 25). The compact KV formats (F16, Turbo4 / Turbo3, `sdpa_cpu_quant_pool`) keep the old kernel for now.
- **The hot tier is sized from the memory measured at open**: under a cap, open now measures the footprint once everything but the hot tier is allocated and gives the hot tier the cap less that footprint less a growth reserve (`EngineConfig::growth_reserve`, default 320 MiB: the full model-check suite at 4 GiB on the M4 Max grew up to 191 MiB, so 256 left too little margin; `streammoe-serve --reserve-mib`), in whole experts, instead of the plan's itemized estimate with a fixed 512 MiB runtime overhead. The log line `[budget] hot tier X = cap - measured - growth reserve (the plan had Y)` shows both. A3b at 3 GiB, M3 Pro, server, 6 interleaved rounds each, paired by round (all runs): 4-bit hot tier 0.21 → 0.37 GiB, −6.2 ms per token median (I/O wait −2.9, the rest −3.4; gain 2.8–11.5%, median 5.8%), hits 51 → 54%; packed 3-bit −3.3 ms (I/O wait −1.4, the rest −2.6; gain 3.6–7.0%, median 3.8%), hits 55 → 59%; peak 2.66 → 2.78 GiB; answers identical. Model checks with the reserve (M3 Pro): a3b at 4 GiB (8K and 32K prompts, tools, JSON, multi-turn, a cancelled request, `-np 2`), Nemotron-H at 4 GiB and Qwen4 at 6 GiB all pass, growth from open to peak 28–130 MiB, once 184 MiB (an a3b full suite that grew 75 MiB when run again).
- **Nemotron-H with `--kv turbo4` / `turbo3` reads the cache in place too**: the attention kernels (`nh_attn_rows_t`, `nh_attn_tg_t`) decode the codes as they load them (each 8-key block once, the level table in threadgroup memory), and two small passes (`nh_rot_rows`) rotate the queries into the cache's rotated space before attention and the output back after, so no pass dequantizes the prefix and the f32 scratch holds only a pass's rows. Not bit-identical to the copy (rounding falls in other places): the kernels match attention on the dequantized rows within 4.2e-7; on the real model the passphrase is found at 32K and 128K and the first answer is word for word the same, the follow-up story drifts after 37–67 words. One attention layer, M3 Pro: Turbo4 / Turbo3 cost 1.06–1.13× f32 at decode and 1.03–1.06× at prefill. At a 4 GiB cap, answer decode: Turbo4 6.57 → 7.28 tok/s at 32K and 5.86 → 6.59 at 128K, Turbo3 6.90 → 7.44 and 5.67 → 6.90 (story 6.55 → 8.77); prefill unchanged (231–233 tok/s at 128K); hot tier at 128K 211 → 258 slots (Turbo4), 220 → 267 (Turbo3).
- **Nemotron-H with `--kv f16` reads the f16 cache in place**: the attention kernels (`nh_attn_rows_h`, `nh_attn_tg_h`) widen the f16 rows as they load them, instead of every pass first dequantizing the whole prefix into the f32 scratch (about 2.4 GB of reads and writes a decode token at 128K). Output is identical (the kernels are bit-identical to the f32 ones on the same values; on the real model the 32K and 128K answers and stories are word for word the same). At a 4 GiB cap: story decode 6.58 → 7.15 tok/s at 32K and 5.17 → 5.72 at 128K, the 128K answer 3.84 → 4.69, prefill 224 → 233 tok/s. `STREAMMOE_NH_KV_DIRECT=0` keeps the dequantized copy. Its f32 scratch now holds only a pass's rows (`kv_scratch_rows`; `Op::KvConvertRows` takes the f32 row apart from the store row, `f32_row_start`), so at 128K 0.25 GiB goes back to the hot tier (107 → 154 slots at a 4 GiB cap; 247 → 259 at 32K), answers again identical.
- **Faster Nemotron-H attention at long contexts**: two Metal kernels of its own (`FamOp::Attn`) run the 16 query heads of a KV head together, so each K / V row is read once for all of them: prefill stages each K / V block in threadgroup memory for 64 rows, decode splits the prefix across ~500 threadgroups and merges them. One attention layer, M3 Pro: decode at 128K 12.4 → 2.8 ms, a 4,096-token pass at 128K 9.8 → 2.8 s. NVIDIA-Nemotron-3-Nano-30B-A3B, 4 GiB, internal SSD: 8K / 32K / 128K-token prompts at 315 / 336 / 220 tok/s (were 293 / 245 / 104; 128K in 9.7 min instead of 20.6), decode after them 9.9 / 9.2 / 6.9 tok/s (were 7.4 / 6.3 / 4.6), every answer word for word as before; logits match MLX layer by layer (1,093 rows, cosine 1.000000, top-1 the same on every row). `STREAMMOE_NH_ATTN=sdpa` keeps the old kernel.
- **`streammoe-chat-core`: one crate for the chat-level code of `tools/serve` and `tools/chat`** ([crates/streammoe-chat-core](crates/streammoe-chat-core/README.md)). Chat templates (`template`, chosen at run time by `Kind`), tokenizer loading (`tok`), sampling (`sampler`), stop strings and the think split (`stop`), prompt-lookup drafting (`lookup`, which the two tools had as two copies), the prompt cache on disk (`cache`) and serve's prefix-reuse planning (`reuse`) moved there with their tests; both tools now use it and keep only their HTTP layer and engine loop. It has no model feature and no engine dependency, so `cargo test -p streammoe-chat-core` runs without a model. Answers and speed are unchanged (Nemotron-H at 4 GiB: the same greedy answers as before the move). The one visible difference: the prompt cache logs an eviction as `[cache] deleted …` instead of `[serve] cache: deleted …`.
- **Nemotron-H prefill reads each expert once per 8K tokens** (layer-major prefill): a prompt longer than one 1024-token chunk runs layer by layer over windows of up to 8,192 tokens (`STREAMMOE_NH_WINDOW`, `0` = off), so each MoE layer routes the whole window and reads its experts once, the next group of experts read while the GPU runs the last, and an expert's rows over the window run as one GEMM. NVIDIA-Nemotron-3-Nano-30B-A3B, 4 GiB, `-c 33000`, default serve flags, same session: 8K-token prompt 154.5 → 297.3 tok/s, 32K 141.4 → 244.6 tok/s (226 → 131 s), the same answers and passphrase, decode as fast or slightly faster; prefill is now GPU-bound. Logits are bit-identical to chunk by chunk. The window's buffers (0.17 GiB) are lent to the hot tier between prompts, and the pass buffers of the three layer kinds now share memory (0.13 GiB back to the hot tier at chunk 1024).
- **Nemotron-H decode reads experts ahead** (cross-layer guess): each MoE layer runs the next MoE layer's router on its own input and reads that layer's 2 strongest guesses not in the hot tier while the GPU computes. NVIDIA-Nemotron-3-Nano-30B-A3B, same session: 7.1–8.3 → 8.2–10.1 tok/s at 4 GiB (code and summary prompts), 7.8–9.4 → 8.9–9.8 at 6 GiB, 7.75 → 9.04 after an 8K-token prompt at 4 GiB; the same answers. `streammoe-serve --prefetch N` (default 2 for `nh`, `0` = off) or `STREAMMOE_NH_PREFETCH`; in the library, `prefetch_guess: CrossLayer` with `prefetch_experts`.
- **Faster Nemotron-H prefill**: an expert's rows in a prefill chunk run as one 4-bit GEMM (`qmm_t`) instead of a matvec per row, and the default prefill chunk is 1024 tokens (`STREAMMOE_NH_CHUNK`, was 256). NVIDIA-Nemotron-3-Nano-30B-A3B: 40 → 102 tok/s on a 1,058-token prompt at 5 GiB, 142–155 tok/s on 8K–32K-token prompts at 4 GiB (was 44–47 at 5 GiB), the same answers. The larger chunk's buffers come out of the hot tier (decode 2–3% slower at 4 GiB; `STREAMMOE_NH_CHUNK=256` for the old trade).
- **`streammoe-serve` reuses a prompt that changes only near its end** (`--prefix-checkpoint`, default for `nh`): a second checkpoint 64–320 tokens before the prompt's end, so the same long document with a new question prefills only the tail (32K tokens: 31,744 reused, 5 s instead of 12 minutes). Nemotron-H checkpoints now hold the Mamba state only (48 MiB at any length; the K / V rows stay in the cache).
- **Faster Nemotron-H decode**: each MoE layer waits on the GPU once (for the router logits) instead of twice, hot-tier experts are bound in place instead of copied into the staging, and the shared expert and those experts run on the GPU while the other experts are read from disk. NVIDIA-Nemotron-3-Nano-30B-A3B: 6.5–7.1 → 8.5–9.2 tok/s at 4 GiB, 6.7–7.5 → 8.9–10.8 at 6 GiB, the same answers. `STREAMMOE_NH_STAGE_SPLIT=1` gives the experts their own waited command buffer for `STREAMMOE_GPU_TIMING`.
- **Faster decode on the Flash-Next path**: when every expert gets one token (decode), 4-bit experts run as per-expert matvecs instead of MLX's gather GEMM, 4.5× less GPU time for that step. Qwen4-35B-A3B: 3.1–3.3 → 4.9–6.6 tok/s at 6 GiB, the same answers. `STREAMMOE_MOE_GATHER=1` restores the old path. Packed 3-bit is unchanged.
- **`tools/get_model.py`: a model in one command.** `python3 -I tools/get_model.py qcn --3bit` checks the free disk, downloads the MLX build (resumable, every file's SHA-256 checked), converts it (one shard at a time where the converter allows, so peak disk is the model plus one shard), makes packed 3-bit experts one layer at a time and deletes the download, keeping the tokenizer. Rerunning continues where it stopped. No Hugging Face CLI needed.
- **Prebuilt `streammoe-serve` for each model** on GitHub Releases (`streammoe-serve-<model>-macos-arm64.tar.gz` with a `.sha256`), built by `.github/workflows/release-binaries.yml` when a release is published. `tools/get_model.py --bin` installs the right one into `~/.streammoe/<model>/bin`; Rust is only needed to build it yourself.

## 0.2.0-beta.4 — 2026-12-25

Fourth beta: an OpenAI-compatible server and four more models.
`streammoe-serve` serves any supported model to OpenAI clients under
the same hard memory cap, and the engine now runs Qwen3-Coder-Next,
Qwen3-Next-80B-A3B, Qwen3.8-Flash-Next and Qwen3.5-397B-A17B as well
as Qwen3.6-35B-A3B. Speeds on an M3 Pro (18 GB, other apps open):

| Model | Cap | Decode |
| --- | --- | --- |
| Qwen3.6-35B-A3B | 4–6 GiB | 10–14 tok/s |
| Qwen3-Coder-Next (packed 3-bit) | 6 GiB | 8.7 tok/s |
| Qwen3-Next-80B-A3B (packed 3-bit, external SSD) | 6 / 9 GiB | 6.3 / 8.5 tok/s |
| Qwen3.8-Flash-Next (packed 3-bit, external SSD) | 6 GiB | 1.55 tok/s |
| Qwen3.5-397B-A17B (external SSD) | 9 GiB | 0.54 tok/s |

### Added

- **`streammoe-serve`** (`tools/serve`), a local server in the spirit
  of llama.cpp's `llama-server`: `/v1/chat/completions` and
  `/v1/completions` (streaming or not), `/v1/models`, `/health`,
  `/tokenize`, `/detokenize`, `/slots` and Prometheus `/metrics`;
  `--cap-gib` or `--cap auto`; `-np` up to 4 requests decoded
  together; a prompt cache that prefills only a conversation's new
  turn; `--api-key`. Install with
  `cargo install --path tools/serve --locked`. See `docs/serve.md`.
- **Qwen3-Coder-Next** (`model-qwen3-coder-next`, `--features qcn`):
  Qwen3-Next's shapes with `rope_theta` 5e6; 5.9 tok/s at a 6 GiB cap
  with 4-bit experts, 8.7 with packed 3-bit, internal SSD.
- **Qwen3-Next-80B-A3B** (`model-qwen3-next-80b-a3b`, `--features
  qnext`) with its converter (`tools/model_layer/qwen3_next/`): 4.6
  tok/s at 6 GiB with 4-bit experts, 6.3 with packed 3-bit, 8.5 at
  9 GiB, from an external SSD.
- **Qwen3.8-Flash-Next** (`model-qwen3-8-flash-next`, `--features
  q38`): a new layer family (Gated DeltaNet, Qwen Sparse Attention,
  the Gated Residual stream, the n-gram embedding) in
  `riir/model_layer/qwen3_8_flash_next/`, with batched prefill, GPU
  PLE and packed 3-bit experts (1.55 tok/s at 6 GiB, KL 0.025).
- **Qwen3.5-397B-A17B in a 9 GiB cap** from an external SSD: prefill
  stages a layer's experts in bounded groups, so it opens below the
  10.5 GiB it needed before.
- **A warm tier on a faster disk** (`--fast-dir`, built with
  `tools/warm_experts.py`): the most-read experts are copied to the
  internal SSD while the model stays on an external one.
- Chat page: `--max-chats` (up to 4 chats at once), prefill while
  typing (default), prompt-lookup speculative decoding (`--spec`),
  `--fast-dir`, and a feature per model.
- Tools: `tools/expert_checksums.py` (SHA-256 per model file),
  `tools/sim_tokps.py` (predicts decode tok/s and disk reads for a
  setup), `tools/gpu_timing_report.py`.

### Changed

- **Layer-major prefill is the default**: each layer runs a window of
  up to 2,048 prompt tokens (4,096 on Flash-Next) before the next, so
  its experts are read once per window instead of once per 512-token
  chunk. First word on a 2,062-token prompt: 368 → 135 s on the 397B;
  a 2,000-token prompt on Qwen3-Next: 36 → 17 s. Output unchanged.
  `STREAMMOE_LAYER_MAJOR=0` turns it off.
- **The cross-layer guess reads its strongest experts not already in
  the hot tier**, with vectorized gate logits: +31% decode on
  Qwen3-Next (3-bit, 6 GiB), +34% on Flash-Next. The chat page and
  server read 4 experts ahead on those models.
- On by default: prefill expert reads overlapped with GPU work, the
  token-embedding table streamed on demand (frees 0.53 GiB for the
  hot tier on the 397B), and attention-first decode.
- `RsCtx::open` compares the manifest's `config.rope_theta` with the
  build and returns `ModelMismatch` on a mismatch, so a build for
  another RoPE base no longer opens a model and decodes with the
  wrong positions (issue #1).
- Expert ids are checked once where they enter the I/O layer, expert
  files are checked against their expected size at open, and the
  rate limiter saturates instead of overflowing.
- The README is now a user guide; every measurement moved to
  `docs/technical.md`.

### Tests (2026-12-25)

All passing: unit tier (172), `streammoe-serve` (40), kernel fuzzing
(new: sentinel tails on every kernel's output), `batched_diff_oracle`
(33), `graph_diff_oracle` (22), `checkpoint_restore` (23),
`budget_cap` (11), `layer_range` (7), `requests` (7), `streaming` (7),
`expert_source_equivalence` (3), `mrope` (3), `layer_major` (2),
`mlx_regression`, `vision`, `engine_op_diff`, `warm_tier_equivalence`
(new: the warm tier is bit-identical to the cold path), and Kani
proofs (6) and loom tests for the budget planner and I/O gates;
compile checks for every variant. Qwen3-Coder-Next was run through
`streammoe-serve` at 4 and 6 GiB caps. Not run: `diff_oracle` (needs
~9 GiB free uncapped) and the two tests sized for more than this
host's memory.

## 0.2.0-beta.3 — 2026-10-28

Third beta: faster decode under a cap. a3b at a 4 GiB cap now decodes
10.2 tok/s with 4-bit experts and 11.4 with packed 3-bit (7.4 / 8.1 on
beta.1's build; 8.3–14.2 tok/s from a 3 to a 6 GiB cap), from a hot
tier that forgets old topics in ~13 tokens and also borrows the idle
prefill scratch. `spec_bench` speculative decoding drafts only on long
matches and is now 1.08–1.12× plain decode.

### Changed

- Decode lends the batched-prefill scratch to the hot tier as well as
  the staging buffer, and the next batched prefill takes it back. a3b
  chat at a 4 GiB cap, greedy output identical, peak unchanged:
  packed 3-bit 8.47 / 7.47 / 8.27 → 8.98 / 7.70 / 8.49 tok/s on the
  three standard prompts (hot-tier hits 64 / 38 / 54% → 67 / 44 /
  59%); 4-bit flat within noise (hits 59 / 34 / 54% → 61 / 38 / 58%).
  Hot tier while lent: 637 → 1012 slots at 4-bit, 893 → 1317 at packed
  3-bit (staging + scratch). `STREAMMOE_HOT_LEND_SCRATCH=0` lends only
  the staging buffer; `STREAMMOE_HOT_LEND=0` still turns all lending
  off.

- `spec_bench` drafts only when the prompt-lookup match is at least
  8 tokens long (`--min-match`) and takes a plain step otherwise, so
  speculative decoding loses at most ~5% where drafts miss (was up to
  ~15%) and still wins on copy-heavy text. a3b at a
  4 GiB cap, 128 tokens, mean of 2 alternating rounds, guarded vs
  unguarded speedup over plain: all five prompts 1.08 / 1.03×
  (packed 3-bit) and 1.12 / 1.02× (4-bit); grammar fix 0.95 / 0.85×
  and 1.00 / 0.91×; docstrings 1.02 / 0.92× and 1.00 / 0.88×;
  copy-heavy prompts (repeat a paragraph with one word replaced,
  rename a function) 1.17–1.26×. Output token-identical to plain
  decode in every run; peak unchanged (3.82 GiB). `--arms old` or
  `STREAMMOE_SPEC_GUARD=0` restores drafting on every lookup hit;
  `--arms old,guard` runs both; `--backoff`, `--after-full` and
  `--trace` (per-pass match length, accept, ms) are for tuning.

- The hot tier's popularity counters halve every 4096 recorded picks
  (~13 tokens on a3b) instead of every 65536 (~205 tokens), so the
  previous topic's experts stop holding slots within a sentence. a3b
  chat at a 4 GiB cap, mean of 2 alternating rounds, greedy output
  identical, peak unchanged (3.61–3.65 GiB): packed 3-bit 11.44 /
  8.20 / 9.15 → 12.01 / 10.22 / 11.65 tok/s on the three standard
  prompts (hot-tier hits 67 / 43 / 59% → 73 / 61 / 72%), 4-bit
  9.55 / 7.17 / 8.80 → 10.48 / 8.59 / 10.61 (61 / 38 / 57% → 67 /
  56 / 70%). A prose → code → prose chat in one session, per turn:
  packed 3-bit 11.45 / 8.25 / 9.83 → 11.73 / 9.30 / 11.28 tok/s,
  4-bit 9.50 / 6.68 / 8.35 → 9.93 / 8.08 / 10.01. 16384 and 1024
  gain less. `STREAMMOE_HOT_DECAY=<picks>` sets the period (65536
  restores the old one).

### Added

- `budget_cap::a3b_prefill_after_lent_decode_matches_first_prefill`:
  prefill and decode after the lent slots filled match the first ones
  bit for bit.
- `budget_cap::a3b_mixed_workload_unplanned_footprint`: logs what
  `runtime_overhead` covers over a mixed workload at a 4 GiB cap
  (+104 MiB 4-bit, +76 MiB packed 3-bit at peak, of 512 MiB).

## 0.2.0-beta.2 — 2026-10-28

Second beta: long runs now stay inside the memory cap (a leak of
autoreleased Metal objects is fixed), the mmap-vs-pread test is exact
again, and more of the a3b model suites ran.

### Fixed

- Long decodes went over the memory cap: Metal command buffers and
  encoders are autoreleased and the engine never drained a pool, so
  the footprint grew ~0.33 MiB per token until `OverBudget`. Every
  public `eval_*` and `rewind_tokens` now runs inside an autorelease
  pool. A 130-token prompt + 128-token decode stays flat at a 4 GiB cap
  with the default 512 MiB `runtime_overhead`; `spec_bench` and
  `batch_bench` drop their 768 MiB default for the library's.
- `mmap_matches_pread` failed: mmap mode decodes full attention with
  the GPU SDPA and pread mode with the CPU one (≥ 32 KV rows), which
  round differently (~1e-5). The test now forces the CPU path in both
  modes and is bit-identical.

### Added

- `STREAMMOE_DECODE_SDPA=cpu|gpu`: overrides the expert-I/O-mode gate
  for decode attention (default unchanged).
- `budget_cap::a3b_long_decode_stays_under_4gib_cap`: long decode under
  a 4 GiB cap at the default overhead; fails if warm decode grows.

### Tests

- Run on 2026-10-28 (a3b, M3 Pro, ~7 GiB free): `vision` passes
  (cosine 1.000000 on 3 images), `engine_op_diff` passes with
  `STREAMMOE_EXPERT_IO=mmap`, `mmap_matches_pread` passes after the fix.
  `diff_oracle` cannot run under a cap (two contexts in one process;
  the cap counts the whole process) and needs ~8 GiB free uncapped.

## 0.2.0-beta.1 — 2026-10-27

First beta. Highlights: vision input, packed 3-bit experts, several
tokens per pass (parallel decoding), early expert dispatch, the a3b
model suites run under a cap, and the moeflux → streammoe rename.
Numbers below use the standard setup in `docs/benchmarks.md`.

### Added

- `OpenConfig::max_checkpoints` (default 4): checkpoint buffers planned
  under a cap (`Account::Checkpoints`).
- `tools/chat`: a local chat page for Qwen3.6-35B-A3B under a cap.
- README guide for running Qwen3.6-35B-A3B on a small Mac, with measured
  memory and speed (6.5–9.2 tok/s at 3–6 GiB caps on an M3 Pro), and
  `docs/benchmarks.md` with the full tables and the test setup.
- Multimodal RoPE for Qwen3.5 / 3.6 (`MROPE_SECTION`, interleaved
  `[11, 11, 10]`): `Ctx::eval_stage_mrope` takes per-token `[t, h, w]`
  positions; CPU `apply_mrope` and the Metal `rope_n_tokens_mrope`
  kernel. `[p, p, p]` rows are bit-identical to the plain path.
- `riir::vision`: a CPU vision encoder for Qwen3.5 / 3.6 (Accelerate
  GEMMs, weights streamed per matrix with `F_NOCACHE`, all buffers
  preallocated and reported by `bytes()` for `host_buffers`), plus
  `smart_resize` and `image_rope_positions`. Matches transformers'
  `Qwen3_5MoeVisionModel` (cosine 1.000000 per row) and mlx_vlm (0.997,
  bf16). `tools/export_vision.py` writes `vision_weights.{bin,json}`.
- `tools/chat`: images (upload or paste) and a live CPU / RAM bar
  (`/stats`, served while a turn runs).
- `tools/chat`: `--precision 4|3` and an Experts selector in the header
  (the server re-executes itself to switch); per-turn I/O and CPU stats.
- `tools/requant_experts.py` (3-/2-bit rounding kept in the 4-bit
  layout) and the chat crate's `quality` binary (KL, top-1 agreement,
  perplexity, scored tasks against a reference run).
- `STREAMMOE_GPU_TIMING`: GPU timestamps per command buffer;
  `CmdbufStat::gpu_ns` is now real GPU time.
- `OpenConfig::max_decode_tokens` (default 1): the longest
  `eval_tokens` / `eval_requests` pass. Its buffers are planned under
  a cap (`multi_decode` account, 0.22 GiB at 4 on a3b, exact — a pool
  test keeps the formula in step); a longer pass is refused.
- Early expert dispatch: when some of a layer's experts must come from
  disk, the RAM-resident ones' FFN goes to the GPU before the reads,
  and the main dispatch adds the rest and the unchanged combine.
  Bit-identical; ~5% faster warm decode on a3b at a 4 GiB cap.
  `STREAMMOE_EARLY_EXPERTS=0` turns it off.
- `Ctx::eval_tokens`: decode with T ≤ 4 tokens in one forward pass —
  decode's kernels and expert streaming, each layer's attention for all
  T tokens in one command buffer, the experts of all T read once —
  with logits at every position bit-identical to `eval_token`. The
  verification half of speculative decoding. On a3b, packed 3-bit at a
  4 GiB cap: 176 / 238 / 310 ms per pass for T = 2 / 3 / 4 vs 103–118
  ms for one token.
- `Ctx::rewind_tokens`: keep the first `keep` tokens of the last
  `eval_tokens` pass (the KV drops the rest, the linear-attention
  recurrence goes back to its copy after token `keep - 1`), so
  rejected speculative drafts can be undone.
- `Ctx::eval_requests`: parallel decoding — one token from each of up
  to 4 admitted requests in one pass, each on its own KV and
  recurrence, logits identical to `eval_request` per request. On a3b,
  packed 3-bit, 4 requests × 64 tokens: 1.18–1.25× total tok/s at a
  5 GiB cap, 1.22–1.47× at 7 GiB.
- `tools/chat` benches: `verify_bench` (cost of checking T tokens in
  one pass, bit-identity of `eval_tokens`, `--profile`), `spec_bench`
  (prompt-lookup speculative decoding vs plain decode, end to end) and
  `batch_bench` (parallel decoding vs one request at a time).
- `MetalContext::record_wait`; `Ctx::cmdbuf_stats` now includes the
  deferred expert dispatches and the LM head. An ignored expert-kernel
  GPU-time bench in `tests/packed_3bit.rs`.
- `STREAMMOE_IO_TRACE` + `tools/io_trace_report.py`: a timeline of
  expert reads and forward-pass phases, summarized as disk busy / idle
  time per phase (costs ~15% decode speed while on).
- Ignored benches: `matvec_decode_bench` (decode matvec kernels) and
  `ssd_read_bench` (expert reads at decode sizes, sync vs async).
- `STREAMMOE_TEST_CAP_GIB=<n>`: the model suites that open uncapped
  (`smoke`, `mlx_regression`, `consecutive_eval_prompt`,
  `checkpoint_restore`, `diff_oracle`) open under an n-GiB cap instead,
  so they run on a small host.

### Performance

- Packed 3-bit experts: `tools/pack_experts.py` packs 3-bit codes 8 per
  3 bytes (1.77 → 1.38 MB per expert on a3b); the engine detects the
  layout from the expert files (`variants::ExpertLayout`,
  `ExpertFiles::layout`) and runs 3-bit decode and prefill kernels with
  output bit-identical to the same codes in 4-bit nibbles. a3b at a
  4 GiB cap: 8.1 vs 7.4 tok/s (9–15% faster at every cap from 3 to
  6 GiB). `tools/chat --precision 3` uses it.
- Decode waits per prefetch slot instead of for the whole layer's
  prefetch (−1.5 to −5% per token on a3b at a 4 GiB cap).
- The prefill staging buffer is lent to the hot tier during decode
  (256 more slots on a3b, no new memory; 6.9 → 7.4 tok/s at a 4 GiB
  cap). `STREAMMOE_HOT_LEND=0` turns it off.
- `qmv` kernel for single-token 4-bit matvecs (LM head 8.2 → 5.9 ms).
  `STREAMMOE_MATVEC_QMV=0` turns it off.

### Fixed

- Checkpoints allocated after open under a cap; now preallocated,
  touched at open and reused, with `restore_to` loading in place.
- Whole-model weights counted at raw length instead of whole pages.
- Parked request slots' host linear-attn state not touched at open.
- Intermittent `footprint_is_readable_and_nonzero` failure.
- `dequant_matvec_4bit_n_tokens_v3_n1_matches_single` compared the qmv
  path against the v3 kernel; its reference now follows
  `STREAMMOE_MATVEC_QMV` like the engine.

### Changed

- `MoeGraphScratch::new` takes the expert size; `MoeBuffers::new_for`
  sizes the decode slots for an `ExpertLayout` (`new` stays 4-bit);
  `ExpertIoError` gains `MixedLayouts`; `streammoe-metal`'s
  `MoeGatherIdCall` gains `bits`.
- **Renamed moeflux → streammoe.** Crates `streammoe`, `streammoe-metal`,
  `streammoe-net` (directories `crates/streammoe*`), binaries
  `streammoe-node`, `streammoe-coord`, `streammoe-chat`, and env vars
  `MOEFLUX_*` → `STREAMMOE_*`. Downstream code changes
  `use moeflux::…` to `use streammoe::…`. Snapshot, routing-profile and
  network-frame formats are unchanged (same magics), so existing files
  still load.
- Under a cap, checkpoint buffers take cap memory at open (set
  `max_checkpoints: 0` if unused); `set_max_checkpoints` cannot raise
  the count past the opened value; `checkpoint_pos` can return
  `StateSnapshotError::CheckpointsFull`. `moeflux-node` plans none.
- License: work after commit `7d73350` is under PolyForm Noncommercial
  1.0.0 (`LICENSE.md`); earlier code stays MIT (`LICENSE-MIT`); `NOTICE`
  draws the boundary.
- Removed flash-moe leftovers (C engine results, the paper, a
  model-specific `expert_index.json`); `repack_experts.py` moved to
  `scripts/`.

## 0.2.0-alpha.1 — 2026-10-26

First alpha of the fork revamp, on top
of moeflux `0.1.0-pre.4`. The version is `0.2.0` because, in semver,
`0.1.0-alpha.*` would sort before `0.1.0-pre.4`. APIs may still
change. Known gaps and precautions: [`docs/known-issues.md`](docs/known-issues.md).

### Added

- **Hard memory cap** (phase 1): `RsCtx::open_with(OpenConfig { mem_cap,
  n_ctx, … })`. A budget plan per account, reserve-and-touch at open,
  and footprint checks (current and lifetime peak); `open` fails with
  `Error::OverBudget` before anything else is affected. `open()` is
  unchanged for drama_llama.
- **`F_NOCACHE` streaming and a fixed hot tier** (phase 2):
  page-cache-free reads into aligned buffers, a frequency-based expert
  hot tier sized from what the cap leaves, routing-profile seeding,
  expert-I/O counters.
- **Layer-range execution** (phase 3): `layer_range`, `eval_stage`,
  f32 hidden in/out, per-range snapshots (v3).
- **Per-request state** (phase 4): `max_requests` pool,
  `admit_request` / `drop_request` / `eval_request`.
- **`moeflux-net`** (phase 5): frames, `moeflux-node`,
  `moeflux-coord` and a layer-range planner (TCP).
- **Streaming improvements** (phase 6): `ExpertIoStats` telemetry and
  CSV, bounded I/O (`io_queue_depth`, `io_bytes_per_sec`), coalesced
  prefill reads, cross-layer and lookahead prefetch,
  `fast_experts_dir` disk tier, `prefetch_experts` (default 4 under a
  cap, +4–15% tok/s on OLMoE).
- **OLMoE-1B-7B variant** (`model-olmoe-1b-7b`): converter, NumPy
  reference forward, and model tests under a cap — the test bed on
  hosts without a3b weights.
- **KV cache formats** (`kv_format`): F32 (default), F16, TurboQuant
  4/3-bit; snapshot v4. OLMoE, 3 GiB cap, n_ctx 4096: KV 1.00 → 0.56 /
  0.19 GiB (F16 / Turbo4), decode +29% / +44%.
- **Decode attention threads** (`attn_threads`, default 4):
  bit-identical; +55–58% tok/s at 2.7k context.
- **Tooling**: `scripts/check_test_host.sh`, `scripts/watch_run.sh`,
  `MOEFLUX_ROUTING_TRACE`, `tools/sim_expert_cache.py`.

### Fixed

- Prefill scratch sized for 8192 tokens outside the budget
  (`prefill_chunk`, `Account::PrefillScratch`).
- Allocations after open under a cap: pool re-coloring, first-submit
  driver state, untouched slot ring.
- `moeflux-net` session reset, rollback and input checks.
- `extract_weights.py` on Qwen3-MoE configs.

### Known gaps

- Checkpoints, whole-model weight rounding and parked request slots
  are not fully inside the cap plan (see `docs/known-issues.md`).
- a3b / a17b model-level tests have not run yet; verified on
  OLMoE-1B-7B plus unit / kernel tests on all four variants.
