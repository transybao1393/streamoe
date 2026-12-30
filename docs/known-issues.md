# Known issues

What has been fixed, what is still open, and what to watch out for in
the fork revamp. Add an entry when a bug
is fixed or a trap is found; move open items to *Fixed* when they land.
Older engine history (graph mode, prefill, kernels) is in the git
history of `.claude/memory/`, which is no longer tracked.

## Open

| Issue | Impact | Plan |
| --- | --- | --- |
| Speculative decoding (prompt lookup + `eval_tokens` + `rewind_tokens`) only pays on copy-heavy text. With the match-length guard (`spec_bench` default: draft only when the lookup match is ≥ 8 tokens), a3b at a 4 GiB cap, mean of 2 alternating rounds: 1.08× (packed 3-bit) / 1.12× (4-bit) over plain on five prompts, vs 1.03× / 1.02× unguarded; copy-heavy prompts 1.17–1.26×, grammar fix 0.95× / 1.00× (unguarded 0.85× / 0.91×). Output is token-identical. | A verify pass of ~4 tokens costs ~340–400 ms packed 3-bit and yields 3.8–4.0 tokens on long matches, 2.4–3.0 on short ones; break-even is ~3.3. The guard's residual loss on the grammar prompt is real (~3%): two passes on matches of exactly 8 tokens accept nothing. | Cut the pass cost (it grows with T mostly in disk wait and per-token GPU work — see the multi-column matvec dead end); fewer wrong-draft expert reads; try `--backoff`. |
| `qsa::tests::graph::graph_cpu_and_metal_match_cpu_path` (`model-qwen3-8-flash-next` lib) failed once in 9 full-suite runs on 2026-11-07 (190 of 191 passed); it passed 5/5 alone and 3/3 in the full suite right after. Its Metal error is normally 3.9e-7–6.9e-7 against a 2e-5 bound. | Flaky under the parallel lib run; cause not found (likely GPU contention with other Metal tests). | Rerun before calling a run red; if it recurs, capture the failing `[qsa graph]` line with `--nocapture` and run the suite with `--test-threads=1`. |
| Qwen3-Next-80B-A3B (`model-qwen3-next-80b-a3b`) is checked against a reference on a tiny random model only (`tests/qnext_engine.rs`: per-token rows within 1.7e-5 of a pure-torch port of transformers, 600-token prompts, both full-attention layers). On the real MLX build (2026-11-07) the converter's norm check passed (norms hold `1 + w`, as mlx-lm writes them) and greedy answers are correct ("The capital of France is Paris.", a coherent summary of a 979-token text); no logit-level comparison exists at full size. | A real-model difference in long contexts or rare tokens would only show as worse answers. | Compare a few greedy prompts against MLX on a host that fits it. Decode prefetch: use the cross-layer guess with 4 experts (`--guess cross --prefetch 4` on the chat page; `prefetch_guess: CrossLayer`, `prefetch_experts: Some(4)` in `OpenConfig`): 85% of its top 10 are picked, and decode at 6 GiB went 4.77 → 6.23 tok/s (3-bit) and 3.96 → 4.44 (4-bit) against prefetch off; the previous-token guess is right for 17% of the experts it reads and gains nothing (design-notes, "Cross-layer guess on Qwen3-Next and Flash-Next"). The chat page's 0.4–0.5 tok/s with prefetch 6 + cross guess did not reproduce in the decode runner; rerun it with a server log if it shows up again. Packed 3-bit experts: KL 0.048 vs 4-bit, 6/6 scored tasks, 1.7× faster at 6 GiB. |
| Decode attention with compact KV (`--kv f16`, `turbo4`, `turbo3` on a3b and the Qwen3-Next family: `kv_quant::sdpa_cpu_quant_pool`) still runs the old CPU kernel: one task per query head, each re-reading the KV head's rows, scalar sums. The F32 path got the new kernel on 2026-12-30 (`sdpa_cpu_pool`, 5–9× per layer). | Long answers and long contexts with compact KV stay as slow as F32 was: the 3 GiB model-check suite (turbo4, needed at 3 GiB with a 32K context) runs on it. | After the tag: the same block structure, decoding each row once for all 8 heads; thread-count invariance and the dequantized-rows tests as for F32. |
| Decode chain (prototype B, branch `proto-b`, `STREAMMOE_CHAIN`, off by default): routing on the GPU (`moe_route_chain`) and the experts through an address table (`dequant_matvec_*_v3_experts_ind`) in the layer's command buffer, for layers whose experts are all resident (`moe::chain`). Checked on the M3 Pro (2026-12-30): the GPU router picks the CPU's experts in the CPU's slots on 12,560 recorded router inputs of a decode run (weights within 1.2e-7, `tests/chain_route.rs`); chained against unchained decode at 6 GiB with 6 layers seeded whole (`STREAMMOE_HOT_SEED_LAYERS`), 25 steps, greedy token the same on every step, logits within 2.1e-5 (`tests/chain_decode.rs`); server at 6 GiB, 7 layers chained (`STREAMMOE_CHAIN_PARTIAL=1`), answers identical. Not chained: multi-token decode (`eval_tokens`, `--spec`), prefill, MLA variants, layers with a missing expert. | Chaining some layers under a cap is slower: server, a3b 4-bit at 6 GiB, 8 layers seeded whole, 7 of 40 chained, 2 pairs against the same seeding unchained (M3 Pro, 2026-12-30): server +2.2 / +2.4 ms per token (gain −2.9% to −3.2%), non-I/O time −3.2 / −3.3, I/O wait +5.5 / +5.6, answers identical, peak 5.77 vs 5.78 GiB. The layer after a chained one has no cross-layer prefetch guess (its residual snapshot is skipped), and pinned layers are never evicted, so the tier cannot trade them for hotter experts. So `STREAMMOE_CHAIN=1` chains only when every MoE layer is resident (20 GiB, or mmap) and chains nothing otherwise, logging `[chain] All: chaining 0 of 40 layers (N of 40 layers fully resident; ...)`; `STREAMMOE_CHAIN_PARTIAL=1` chains the resident layers anyway, for the correctness tests on small hosts. The routing trace (`STREAMMOE_ROUTING_TRACE`) and guess telemetry skip chained layers. | Go / no-go on 2027-01-02 from the Studio ([device-remeasure Part 1c](device-remeasure.md#part-1c-decode-chain-prototype-b-go--no-go)): at least 4 ms per token less at 20 GiB on short answers, greedy answers unchanged or explained, the MLX decode check passing with the chain on; otherwise option-c is tagged without B. |
| `resuming_prefill_after_seq_rm_matches_full_prefill` fails. | Known: linear-attn recurrence state is not position-truncatable (a partial truncate resets the layer). | `--skip` it; see the fn-level comment and `snapshot/state.rs`. |
| Qwen3.8-Flash-Next in the engine (`Q38Engine`, `riir/q38_ctx.rs`): refused at open: layer ranges, non-f32 KV, `max_requests > 1`, `max_decode_tokens > 1`; `memory_seq_rm` to a middle position returns `false`. Prefill runs in chunks (`STREAMMOE_Q38_CHUNK`, default 512) grouped into layer-major windows (`STREAMMOE_Q38_WINDOW`, default 4,096 tokens; `STREAMMOE_Q38_LAYER_MAJOR=0` off): each layer runs the window's chunks, then its experts once for every window row (`Q38Engine::forward_window`; window buffers 60 KB per token in `PrefillScratch`; under a cap `q38_ctx::plan` halves the window, then turns it off, then halves the staging, then the chunk, until the plan fits). A chunk's experts go through their own prefill staging (`STREAMMOE_Q38_PREFILL_SLOTS`, default 64, at the files' padded stride, `PrefillStaging` account): adjacent experts share a pread; a layer needing at least `STREAMMOE_Q38_LAYER_READ_FRAC` of its experts from disk (default stride / (size + 512 KiB) = 0.86 real, 0.06 tiny) is read whole, gaps read through, in preads of up to `STREAMMOE_Q38_MAX_READ` (16) experts; the slots split in two halves so a batch's reads (up to 32 experts in flight) run while the GPU computes the previous batch. Counters per chunk: `Q38Engine::prefill_io_stats`, `STREAMMOE_Q38_IO_TRACE=1`. Host round trips left per layer: the router logits (to pick the experts to read) and, past the QSA budget, the chunk's indexer projection (block scoring stays on the CPU); the QSA within the budget, the MoE input rows and the PLE no longer go through the host. Expert prefetch uses the a3b `PrefetchState` in decode only (hot-tier experts are copied into the staging, not bound in place); with `PrefetchGuess::CrossLayer` the guess is layer L+1's router on layer L's MoE input, computed on the GPU, and read as soon as layer L's reads land (real model, 4-bit, 6 GiB: 1.46 tok/s vs 1.09 prefetch off; the previous-token guess ~1.0); the PLE gate / norms / conv run on the GPU at T rows (`ple_gpu.rs`; host path: `STREAMMOE_Q38_PLE=host`). Checked only on the tiny random-weight model (`model-qwen3-8-flash-next-tiny`: every golden row within 6.2e-5 relative, CPU vs Metal 2.9e-6; batched prefill vs a step per token 1.3e-6 on Metal, bit-identical on the CPU backend, past the QSA budget; prefetch and hot tier on / off bit-identical; `prefill_io_tests`: chunks 1 / 5 / 64 / 512, whole-layer read forced / off, 1 / 2 / 6 / 64 staging slots, 1–16 experts per pread, hot tier and prefetch on / off — bit-identical to a step per token on the CPU backend, 1.8e-6 on Metal and bit-identical between arms). | Expert I/O still dominates prefill on the real model (6 GiB cap, external SSD): the routing is not uniform — a 512-token chunk reaches ~300 of 512 experts per layer (58%), so the whole-layer read never fires chunk by chunk; layer-major windows read each layer once per window: 983 tokens 46.4 → 30.5 s, 1,908 tokens 105.5 → 39 s (48–49 tok/s), same output (design-notes, Layer-major prefill). Each layer's reads still start only after its router readback (IO idle during the attention / router GPU work, ~8 s of GPU wait per 1,908-token window). Measured dead end: reading a layer's first 64 experts early, during that GPU work (`STREAMMOE_Q38_EARLY_READ=64`, off by default) — within noise in layer-major prefill (+0.7% to +9%), slower chunk-major, and decode after it ~13% slower in all three runs (cause not found); in a whole-layer read the hot-tier experts inside the read range are read through, not skipped. A padded expert stride is read expert by expert by `read_run_disk` (q38 uses `read_span_disk`); the mmap-mode batched path still assumes stride = size (q38 uses pread). | A whole-layer read before the router pays only where a window reaches ≳ 86% of a layer (it reached 78% at 1,908 tokens); a larger staging so routed experts read ahead of the router are not overwritten; bind hot-tier experts in place (needs per-bucket buffers in the permute-fuse op); keep each layer's router readback waiting for all earlier command buffers (the prefetch's set reuse relies on it); a real-weights run. |
| Nemotron-H (`model-nemotron-h-30b-a3b`, `NhEngine` in `model_layer/nemotron_h/`) is checked against MLX on the tiny random-weight model (`model-nemotron-h-tiny`, MLX goldens: every row within 3.2e-6 relative token by token and after the batched prefill, CPU backend vs Metal 3.4e-6, chunk sizes 1 / 37 / 64 / 256 with 6–16 staging slots within 2.3e-6 of a step per token, state save / load and `restore_to` bit-identical, hot tier on / off bit-identical). The real model runs (2026-12-26, internal SSD): correct answers, 8.5–9.2 tok/s at 4 GiB, 8.9–10.8 at 6 GiB; the passphrase found in 8K- and 32K-token prompts at 4 GiB with `-c 33000`, prefill 245–297 tok/s layer-major (142–155 chunk by chunk; window vs chunked bit-identical on the tiny model) ([technical](technical.md#running-nemotron-3-nano-30b-a3b-in-46-gib)); at full size against mlx-lm's own layers in f32 on the same 4-bit weights (2026-12-26, layer by layer: `tools/model_layer/nemotron_h/compare_layerwise.py` against `nhdump`): 42 rows of a 34-token prompt + 8 greedy tokens within 4.9e-6 relative, 1,051 rows of a 1,043-token prompt (`eval_prompt` layer-major too) with cosine ≥ 0.99993, median 2.8e-6, top-1 the same on every row ([technical](technical.md#running-nemotron-3-nano-30b-a3b-in-46-gib)). The passphrase is found at 128K tokens (`-c 131500`, cap 4 GiB, F32 / F16 / Turbo4, 10 / 50 / 90% deep). Refused at open: layer ranges, `max_requests > 1`, `max_decode_tokens > 1` (so no `--parallel` > 1 or `--spec`); a middle `memory_seq_rm` returns `false`. Compact KV (`kv_format` F16 / Turbo4 / Turbo3, `--kv`) is supported: see [configuration rules](#configuration-rules) and [technical](technical.md#running-nemotron-3-nano-30b-a3b-in-46-gib). | Decode is now disk-bound: of 110 ms per token at 4 GiB, the expert reads take 55 ms and the GPU sits idle for most of them. Prefill is GPU-bound past one chunk (layer-major windows of up to 8,192 tokens). Attention runs `nh_attn_tg` / `nh_attn_rows` (`FamOp::Attn`, 2026-12-27; the 16 query heads of a KV head together, decode split across ~500 threadgroups): 336 tok/s at 32K, 220 tok/s at 128K (9.7 min, was 20.6), decode 9.2 tok/s after a 32K prompt and 6.9 at 128K (was 6.3 and 4.6) ([technical](technical.md#running-nemotron-3-nano-30b-a3b-in-46-gib)). Before them at 32K the GPU was busy 121 of 131 s, attention 41 s of it, the routed experts 32 s, the Mamba layers 26 s. With `--kv f16` the attention kernels read the f16 cache in place (2026-12-27: story decode 6.58 → 7.15 tok/s at 32K, 5.17 → 5.72 at 128K, output identical); its f32 scratch holds only a pass's rows (at least 8: passes of fewer rows still take the dequantized copy), so at 128K 0.25 GiB goes to the hot tier (107 → 154 slots at 4 GiB). Turbo4 / Turbo3 are read in place the same way (codes decoded as they load, the queries rotated before attention and the output back after; not bit-identical to the dequantized copy, within 4.2e-7 of it: answer decode +11–22% at 32K–128K). Their level table sits in threadgroup memory: in `constant` memory, lanes reading different entries are served one address at a time, and 4-bit attention cost 2.4× f32 (now 1.1×). The tiny model (2 query heads a KV head) never runs `nh_attn`, so its engine tests do not cover the in-place read: the kernel tests (`attn_tests::nh_attn_f16_rows_match_f32_rows_bitwise`, `nh_attn_turbo_records_match_dequantized_rows`) and the real model do. A prompt of one chunk or less runs chunk by chunk, its reads and GPU still taking turns. The default 1024-token chunk's pass buffers (0.25 GiB, the layer kinds sharing four of them) come out of the hot tier (`STREAMMOE_NH_CHUNK=256` gives more back); the window's (0.17 GiB) are lent back between prompts. Each MoE layer waits once on the host, for the router logits (routing runs on the CPU in f32); a prefill chunk that misses more experts than the staging holds (`STREAMMOE_NH_STAGING_EXPERTS`, default 32) waits once more per extra batch. Decode reads up to 6 × 5.4 MB per MoE layer from disk on a hot-tier miss (23 × 6 × 5.6 MB = 0.77 GB per token cold); the cross-layer read ahead (`--prefetch 2`, the serve default for `nh`) takes about a third of those reads off the critical path, but its guess picks only 63–69% of the next layer's experts, so it reads 50–90 MiB per token that is not used. The routed experts run as one 4-bit kernel per expert (`FamOp::ExpertMatvec`: a matvec for one row, `qmm_t` for several), not a gather GEMM; the Mamba conv / scan walk a prefill chunk's tokens in order (1% of prefill: not worth a chunked scan, [dead ends](#measured-dead-ends--dont-retry-without-new-evidence)). | Turbo4 / Turbo3 read by the attention kernels directly (q rotated once, codes × scale in the rotated domain, the output unrotated once); a better guess for the read ahead (two layers away; the first MoE layer has none). |
| `diff_oracle`, the 10 GiB-cap tests and all a17b / Cogito model tests have not run on this host (~7 GiB reclaimable, no a17b / Cogito weights). `diff_oracle` cannot run under a cap at all: the cap check measures the whole process, and the tests hold two contexts in one process, so the second open sees the first's ~2.5 GiB (`OverBudget: footprint 5.09 GiB exceeds cap 3.00 GiB` at a 3 GiB cap with no checkpoints). | Every other a3b model suite passes: on 2026-10-26 `mlx_regression`, `smoke`, `checkpoint_restore`, `consecutive_eval_prompt`, `mrope`, `layer_range`, `requests`, `streaming`, `expert_source_equivalence`, `budget_cap`, `graph_diff_oracle`, `batched_diff_oracle`; on 2026-10-28 `vision` (cosine 1.000000 on 3 images), `engine_op_diff` (with `STREAMMOE_EXPERT_IO=mmap`) and `mmap_matches_pread` (after the fix below). Suites that open uncapped ran under `STREAMMOE_TEST_CAP_GIB=4`. | `diff_oracle` uncapped with ~8 GiB free; the 10 GiB-cap tests with 10 GiB free; a17b / Cogito where their weights are. |
| Structured output (`response_format`, `streammoe_chat_core::constrain`) has limits by design: the schema subset of [serve.md](serve.md#supported-schema-subset) (no `pattern`, `format`, numeric bounds, `oneOf`, tuples; under `strict` they are a 400, otherwise ignored, and the answer may then break them); properties only in the schema's order and never additional ones; `enum` / `const` strings only in their compact serialization (`"é"` and `"é"` are not interchangeable); at most 32 whitespace bytes per gap, 16 + 16 digits and a 2-digit exponent per number, 128 levels of nesting; thinking off and no `--spec` drafting for constrained requests; the vocabulary must hold every byte as a token (byte-level BPE does) or a state can dead-end. | Strings with `minLength` / `maxLength` count characters, so their states do not repeat and each step walks the trie (up to ~6.6 ms per step on the Nemotron-H vocabulary and ~11 ms on the Qwen3.6 one, the cost of a whole-trie walk there, against 0.05–0.3 ms otherwise). A compact-only first version (no whitespace) made Nemotron-H write `{"name":", Maria Chen"` and empty keys: it wanted `": "` and newlines. Answers cut by `max_tokens` or a `stop` string are incomplete JSON, as in OpenAI's API. | Count bounded strings from a per-token character count (bucketed clean sets) if bounded strings get common; constrain the text after a think block if reasoning before JSON is wanted; `pattern` (regex) would need a regex automaton composed into the string frame. |
| Tool calling (`tools`, `streammoe_chat_core::tools`) has limits by design: Qwen3-Next / Qwen3-Coder-Next builds (`Kind::Plain`) refuse tools with a 400 (their templates are not on this host to follow); Qwen3.8 builds use the Qwen3.6 rendering (same call format, the tool list's wording differs slightly from its own template); Qwen4's own template does not reorder tool results to the order of their calls' ids here (they are rendered as sent); `tools` with `response_format` is a 400; a named `tool_choice` gives exactly one call; `required` and a named function run with thinking off; string arguments are raw text, so `minLength` / `maxLength` / `pattern` on them are not enforced and a value cannot contain `\n</parameter>\n`; arguments come in the schema's order; no `--spec` drafting with tools in `auto`. Qwen3.6's template drops the empty think block of assistant turns before the last user message; streammoe keeps it (as for plain turns), so a rendered history differs there by that block. | In `auto` the model decides whether to call: nothing forces a call when it describes one in words instead. An answer cut by `max_tokens` in a call drops that call. | Render Qwen3.8's own tool prompt; Qwen3-Next's template once its files are here; enforce bounded raw strings with the character counting of the JSON strings. |
| `Session` (`streammoe_chat_core::session`, feature `engine`) has limits by design: one sequence and one request at a time (no `--parallel`), no speculative decoding (`--spec` stays in streammoe-serve) and no images (tools/chat's `eval_stage_mrope` path). The model is the program's compile-time choice (`engine` selects none; `cargo build -p streammoe-chat-core --features engine` alone does not build, like the engine without a model feature). Prefix reuse across turns needs the earlier answers passed back as they came: an edited or re-tokenized answer that no longer starts the prompt with the session's tokens falls back to the latest checkpoint before the change, else a full prefill. `Flow::Stop` from `on_delta` ends the answer at the next step (the token whose text was just streamed is still evaluated). | An embedding app with several concurrent users needs serve's scheduling. | Multi-sequence sessions over `Sequence` + `Ctx::eval_requests` if an embedding user needs them; tools/chat onto `Sequence` / `Answer` once `EvalCtx` takes embedding rows. |
| Vision reads small or short printed text unreliably ("STOP" → "SOM" / "Form", "HELLO 2026" → "HILLCO" at 128–160 image tokens); scenes, colors, layout and counting are right. | Not an engine bug: on the same image embeddings, MLX (mlx_vlm, 4-bit) has the same top tokens ("F", "S", "T" for "STOP"); the engine follows MLX layer by layer (cosine ≥ 0.99 at layer 32, 0.96 on the last token at layer 40, bf16 vs f32); positions equal mlx_vlm's `get_rope_index`; the encoder matches transformers exactly and mlx_vlm to 0.997; all 92 160 packed expert tensors are byte-identical to the safetensors. | Use larger images. Re-check against a bf16 / 8-bit checkpoint if text reading matters. |
| Decode kernels run 3–4× slower than in isolation (a3b, 4 GiB cap: GPU busy ~87 of ~143 ms/token; LM head 9–11 ms vs 2.8 ms). | Reproduced without the model (`tests/matvec_decode_bench.rs`, `matvec_decode_load_pattern`): ~1 ms GPU bursts separated by ~1 ms CPU gaps leave the GPU in a slow state. A spin kernel on a second queue during the gaps restores speed when the GPU is slow but costs 8–15 ms/token when it is not. | `dequant_matvec_4bit_qmv` is wired (LM head 8.2 → 5.9 ms, tok/s flat). Re-profiled 2026-12-27 (`verify_bench --profile`, 4-bit, 4 GiB, 3 prompts × 64 tokens): ~130 ms/token = the per-layer `post_attn_tail.cmd2_3` waits 47–49 (GPU busy 30–31 of it), I/O wait 50–55, `full_attn.cmd1` 8, LM head 6.5, the rest 13. At this cap decode is disk-bound: GPU-side cuts so far move time into the I/O wait (see the dead ends). Lever left: read fewer bytes per token. |

## Fixed

### Memory cap

- **Qwen4 / Qwen3.8-Flash-Next went over the cap after a long prompt**
  (2026-12-27): Qwen4-35B-A3B at 6 GiB, an 8K-token document
  prefilled, then the first decode failed with `peak footprint 6.04 GiB
  since open exceeds cap 6.00 GiB (now 5.64 GiB)` (one run in two: the
  other peaked at 5.99). The same bug as Nemotron-H's below:
  `Q38Engine::state_save` built the snapshot in a temporary `Vec` (plus
  one per layer's download) before copying it into the checkpoint
  buffer, and `state_load` decoded the whole snapshot into `Vec<f32>`s
  before uploading. Both now work in place (the K / V rows download
  into the caller's buffer and upload from it; the format is
  unchanged). Sampled every 20 ms from outside, the end-of-prompt
  spike went from 5.57 → 5.98 GiB to a peak of 5.64 GiB; the whole
  `tools/model_check/qwen4.py` run peaks at 5.74 GiB (25 of 25 pass).
- **Nemotron-H went over the cap after a long prompt** (2026-12-26):
  at 5 GiB with `-c 33000`, a 31,982-token prompt prefilled, then the
  first decode failed with `peak footprint 5.05 GiB since open exceeds
  cap 5.00 GiB (now 4.64 GiB)`. The 0.41 GiB over the current
  footprint was one copy of the sequence state: `NhEngine::state_save`
  built the snapshot in a temporary `Vec` (plus one per layer) and
  then copied it into the caller's buffer, and the server's
  end-of-prompt `checkpoint_pos` called it; at 32K tokens the state
  is 0.42 GiB (48 MiB Mamba + 12 KiB of K / V per token).
  `state_load` likewise decoded the whole snapshot into `Vec<f32>`s
  before uploading. Measured on the tiny model at 15K / 30K tokens: the
  peak rose exactly one state size (59 / 118 MiB) at each checkpoint.
  Now both copy straight between the pool and the caller's buffer,
  and a checkpoint (`NhEngine::checkpoint_save`, `NHC1`) keeps only
  the Mamba state and the position — the K / V rows stay in the caches,
  which only append past the position, and `restore_to` refuses
  (`NoCheckpoint`) a checkpoint whose rows a later write below it
  overwrote. A checkpoint slot is 48 MiB at any length, not 0.42 GiB at
  33K (`checkpoint_size`). `long_prefill_checkpoint_stays_in_plan`
  (`tests/nemotron_h_engine.rs`): 30,000 tokens, two checkpoints, a
  restore, the peak stays within 2 MiB of the open peak. The pass's
  host rows (embeddings, router logits, the logits row) are now in the
  plan's `prefill_scratch` too.

- **Prefill scratch outside the plan** (`bfd4070`). Every batched-prefill
  buffer was sized for 8192 tokens whatever `n_ctx` or the cap
  (OLMoE 2.6 GiB, a3b 3.6 GiB), with no account: a 3 GiB cap failed at
  open. Now `OpenConfig::prefill_chunk` (512 under a cap) sizes it and
  `Account::PrefillScratch` plans it exactly.
- **Expert slot ring never touched at open** (`bfd4070`) —
  heap-backed, so the open-time check missed it.
  `MetalBufferPool::touch_aligned`.
- **`commit_plan` re-colored the pool on the first graph** (+48 MB after
  open; `bfd4070`, `6f8cc46`). Under a cap the pool layout is frozen at
  open.
- **First GPU submit allocated ~80 MB of driver state after open**
  (`6f8cc46`). A warm submit now runs at open.
- **Tripwire only compared the current footprint** (`6f8cc46`), so a
  transient peak over the cap went unnoticed. `check_cap` also checks
  the lifetime-max footprint.
- **`DEFAULT_RUNTIME_OVERHEAD` 1.5 GiB → 512 MiB** (`bfd4070`): ~90 MiB
  is actually unitemized at peak on OLMoE.
- **`kv_format` scratch** (`ff6619d`): a quantized KV cache needs an f32
  prefill scratch; it has its own account (`kv_scratch`) and is touched
  at open.
- **Checkpoints outside the plan** (`cb717b5`). `checkpoint_pos`
  allocated a `state_size()` buffer per checkpoint after open (~1 GiB
  each on OLMoE at n_ctx 4096 F32) and `restore_to` cloned one more.
  Now `Account::Checkpoints` = `max_checkpoints` × the largest state at
  `n_ctx`; under a cap the buffers are allocated and touched at open
  and reused (overwrite, LRU victim, spare); `restore_to` loads in
  place without a copy. Open footprint 99.8% of the lifetime peak
  through save / evict / restore / clear
  (`olmoe_checkpoints_stay_inside_the_cap`).
- **Whole-model weights counted at raw length** (`cb717b5`): now
  rounded to whole 16 KiB pages like the allocation.
- **Parked request slots' host `LinearAttnState` untouched at open**
  (`cb717b5`): every slot's linear state is committed at a capped
  open.
- **Long decodes went over the cap** (a 128-token decode after a
  ~130-token prompt hit `OverBudget` in `eval_token` at 4 and 5 GiB;
  `spec_bench` needed `runtime_overhead` 768 MiB). metal-rs hands out
  command buffers, encoders and labels autoreleased, and the engine
  never drained an autorelease pool, so every one stayed alive until
  the calling thread exited: the footprint grew ~0.33 MiB per decode
  token, without bound (a Metal-only probe: 10,000 command buffers of
  8 encoders kept 16.2 MiB; 0.4 MiB inside a pool). Every public
  `eval_*` (and `rewind_tokens`) now runs its GPU work inside
  `objc::rc::autoreleasepool`, drained before `check_cap`. a3b packed
  3-bit, 4 GiB cap, default 512 MiB overhead
  (`budget_cap::a3b_long_decode_stays_under_4gib_cap`, 130-token
  prompt + 128 tokens): +25 → +66 MiB from token 16 to 128 before,
  +25 → +26 MiB after (the test now fails if warm decode grows 8 MiB).
  `spec_bench` (three prompts, ~1,150 tokens): `OverBudget` at
  4.00 GiB on the third prompt before; peak 3.78 GiB after, with the
  benches back on the default overhead. `verify_bench` peak 3.85 →
  3.77 GiB, decode speed unchanged (eval_token 115.5 / 114.5 ms/tok
  before, 114.4 / 117.6 after, alternating runs); outputs unchanged
  (`spec_bench` / `verify_bench` match plain decode, `mlx_regression`
  passes).
- **Prefill staging held every expert of a layer** (`9cf7d58`). The
  pread-mode staging buffer (`prefill_staging`) was
  `num_experts × expert_size`: 3.38 GiB on Qwen3.5-397B-A17B (512 ×
  6.75 MiB), so its plan was 10.46 GiB and it could not open at 7 or
  9 GiB. Under a cap where full staging misses the plan, the open now
  falls back to `BOUNDED_STAGING_EXPERTS` (64) slots, 0.42 GiB on
  a17b, so its plan drops to ≈ 7.50 GiB: it opens at 9 GiB (1.5 GiB
  left for the hot tier); 7 GiB still needs a smaller `n_ctx` or
  fewer checkpoints (derived from the plan code — no a17b weights on
  this host to run it). `OpenConfig::prefill_staging_experts` forces
  a size (`None`
  keeps full staging whenever it fits, so nothing changes for a3b /
  OLMoE). With fewer slots than experts, each batched MoE layer stages
  its routed experts in groups (compact slots, `stage_layer_compact`)
  and runs the gather-id matmul once per group with the router ids
  remapped to the group's slots (others → `0xFFFF`, dropped by map0);
  each group fills only its rows of `down_mid` (kept in the
  persistent `bucket_input`), and the last group's graph is the full
  graph2 (shared FFN, `combine_topk` over all rows, residual). Every
  expert is still read once per layer chunk; a group costs one more
  GPU submit. Logits are bit-identical to full staging
  (`bounded_staging.rs`, 16 and 40 slots, a3b 4-bit and packed
  3-bit, through a 3-chunk prefill, decode on the lent buffer and a
  second prefill); `prefill_staging_matches_pool` keeps the account
  exact.

### Correctness

- **A model with another RoPE base opened silently** (issue #1):
  Qwen3-Coder-Next has Qwen3-Next's shapes but `rope_theta` 5e6, not
  1e7, so the `qnext` build passed the layer-count and hidden-dim guard
  and would have decoded with the wrong positions (no error, worse
  output). `RsCtx::open` now compares the manifest's
  `config.rope_theta` with `ROPE_THETA` and returns `ModelMismatch`;
  Coder-Next has its own feature, `model-qwen3-coder-next`.
- **`extract_weights.py` broke on Qwen3-MoE configs** (`7466141`): no
  linear-attn / shared-expert keys and no `rope_parameters`; now
  defaulted.
- **Metal kernel signature** (`ff6619d`, caught by the CPU-vs-Metal
  test): mixing `uint2` and `uint` thread-position inputs fails to
  compile at runtime. Use the same vector type for both.
- **`mmap_matches_pread` failed** (step 0 bit-identical; from the first
  `eval_token`, 243,030 logits differ by up to 1.07e-5; greedy tokens
  identical). Not the expert bytes: the decode attention gate in
  `full_attn_forward.rs` sends full-attention layers to the GPU SDPA in
  mmap mode and to the CPU SDPA in pread mode (kept off the GPU for
  a17b's streaming) once the KV cache holds 32 rows, and the two sum
  in a different order. The test's 48-token prompt crosses 32 at its
  first decode step. `STREAMMOE_DECODE_SDPA=cpu|gpu` now overrides the
  gate; `expert_source_equivalence.rs` sets `cpu` for every run, and
  mmap vs pread is bit-identical again (all 17 steps; ~6 min, peak RSS
  1.5 GiB). Default behavior is unchanged in both modes.
- **Flaky `footprint_is_readable_and_nonzero`** (`cb717b5`): asserted
  `peak >= current`, but the kernel updates the lifetime max lazily,
  so with other test threads allocating it failed intermittently.

### Speed

- **Decode attention on the CPU made long answers slow** (fixed
  2026-12-30): `sdpa_cpu_pool` ran one task per query head, so the
  8 heads of a KV head each read the same K / V rows; the Mac assembly
  showed the QK dot as vector multiplies with a scalar add chain (a
  strict float sum, which LLVM keeps in order) and `bl _expf` per
  softmax element. On the M4 Max Studio this grew about 4.9 ms per
  1,000 rows over the 10 full-attention layers (5.6 at 8K / 32K
  context at 4 GiB). Now all 8 heads go through a block of rows
  together on NEON FMA, with a polynomial exp: one layer at 4 threads
  0.86 → 0.13 ms at 1K rows, 8.8 → 1.6 ms at 8K, 42 → 7.7 ms at 32K;
  a3b 4-bit at 4 GiB decodes 1.7 → 4.3–5.3 tok/s after a 32K-token
  prompt; short answers show no clear change. Output is the same for
  any thread count (tested at 1, 2, 3, 4 and 7 threads); greedy
  answers as before. Not yet for compact KV (see Open).

- **The server lost 16 ms per token to a vocabulary copy** (07cfee9,
  2026-12-25 → fixed 2026-12-28): `Tok::decode` called tokenizers'
  `get_vocab_size(true)` per generated token, and that builds the full
  ~248K-entry vocabulary map (14.4 ms on an M3 Pro). Seen as a constant
  16–27 ms per token between the server's decode time and the engine's
  own `decode_ns` (it grows on a slow host), and as `verify_bench`
  being ~14% faster than the server at the same commit. Fixed by
  reading the size once: server 10.39 → 12.19 tok/s at 4 GiB, server-only
  0.19 ms per token. Lesson: compare the front end's time with the
  engine counters; `device_bench` records both per prompt and fails a
  sweep whose server-only time passes 2 ms per token.

- **Cross-layer prefetch read twice the expert bytes it needed**
  (db49d01, 2026-11-07 → fixed 2026-12-28): the cross guess ranked 16
  candidates and read the strongest `prefetch_experts` not in the hot
  tier, so a better hot tier meant weaker guesses read. Qwen3.6 at
  4 GiB, prefetch 6: 221 experts prefetched per token, 36% used, decode
  no faster than prefetch off (4-bit 6.59 tok/s, 411 MiB per token).
  Back to the top `prefetch_experts` minus the resident ones
  (`io::prefetch::cross_pool`): 7.79 tok/s, 207 MiB, 72% used. Seen
  in the three-Mac benchmark as disk per token doubled since the
  2026-10-28 build with the same hit rate; the change had only been
  measured as guess types against each other, never against the old
  rule. Lesson: a prefetch change needs its bytes per token and the
  share of prefetched experts used next to tok/s, against the rule it
  replaces. `STREAMMOE_CROSS_POOL=<n>` sets the candidate count for
  A/B runs.

- **Chat page, Nemotron-H: the first turn's typing was always thrown
  away** (2026-12-26): with no system prompt, prefill while typing
  (`tools/chat/src/draft.rs`) built the turn's head without the empty
  system turn that `begin_inner` adds for Nemotron-H, so the drafted
  tokens were never a prefix of the real prompt and were rolled back
  when the message was sent (same answer, wasted work). `draft.rs` now
  uses `KIND.always_system()` like `begin_inner`. Checked with
  `tools/chat/typing_check.py` on `nh` (cap 4 GiB, three turns, off vs
  on): answers identical, 16 / 16 / 13 tokens kept from typing, first
  word 2.52 / 2.06 / 1.96 s → 0.99 / 1.07 / 1.15 s.

- **Nemotron-H prefill read every expert's weights once per row**
  (2026-12-26): a prefill bucket of `r` rows ran `matvec_n_tokens`,
  which reads the 5.4 MB expert `r` times (12 rows on average at a
  256-token chunk); `STREAMMOE_GPU_TIMING`, 1,058 tokens at 5 GiB: 7.5 s
  of GPU in the experts, 15.7 s of expert reads, 26.3 s in all. Now a
  bucket of several rows is one `qmm_t` GEMM on Metal
  (`encode_dense_matmul_n_tokens`; one row — decode — keeps the matvec,
  so decode is unchanged; `STREAMMOE_NH_EXPERT_MATVEC=1` for A/B):
  2.5 s. Each pass still reads nearly every expert of every MoE layer,
  so the default chunk went from 256 to 1024 tokens
  (`STREAMMOE_NH_CHUNK`): 1,058 tokens at 51 / 73 / 102 tok/s with
  chunks 256 / 512 / 1024, against 40 before. Tiny model: within
  2.3e-6 of a step per token, as before. Real model: the three
  standard answers identical at 4 GiB; 8K / 32K prompts 47 / 44 →
  155 / 142 tok/s (at 4 GiB instead of 5).
- **Nemotron-H prefill read every expert once per 1024-token chunk,
  the GPU idle meanwhile** (2026-12-26): a 32K-token prompt took 226 s
  at 4 GiB, its expert reads (nearly all 23 × 128 experts, 15 GiB,
  once per chunk: 32 times) and the GPU taking turns. Now a prompt longer than one chunk
  runs layer-major over windows of up to 8,192 tokens
  (`STREAMMOE_NH_WINDOW`; `engine_window.rs`): each MoE layer routes
  the window, reads its experts once in id groups of half the staging,
  the next group while the GPU runs the last, and runs an expert's
  window rows as one GEMM. Same session, main `07940ad` against it,
  default serve flags: 8K 154.5 → 297.3 tok/s, 32K 141.4 → 244.6, same
  answers and passphrase, decode as fast or faster; bit-identical to
  chunk by chunk on the tiny model (`layer_major_window_matches_chunked_bit_for_bit`,
  Metal and CPU, F32 / F16 / Turbo4 KV). Also the pass buffers of the
  three layer kinds share four buffers (0.13 GiB back to the hot tier
  at chunk 1024), and the window's buffers are lent to the hot tier
  between prompts. `--checkpoint-every` cuts the prefill at its stride
  (6,144 tokens at 4 GiB, `-c 33000`), so windows there are 6,144
  tokens: measured no slower (237 vs 233 tok/s with it off). Code that
  keeps a MoE layer's `b_in` / `b_mid` / `b_out` rows across the next
  layer's steps now needs its own buffers (they alias the Mamba and
  attention scratch).
- **A Nemotron-H prompt that changed only at its end was prefilled
  again from 0** (2026-12-26): the server checkpointed a prompt only
  at its end, and the Mamba state cannot be cut back, so the same
  8K-token document with a new question logged `0 reused (new)` and
  took 170 s again. Now `streammoe-serve --prefix-checkpoint` (default
  for `nh`) also checkpoints at the last multiple of 256 tokens at
  least 64 before the end; with checkpoints of 48 MiB (Mamba state
  only) both fit in 0.09 GiB at `-c 33000`, where one full snapshot
  took 0.42. 8K: 7,680 reused, 292 prefilled in 4.7 s; 32K: 31,744
  reused, 234 prefilled in 5.1 s.
- **A long prompt edited before its last 320 tokens, or sent again
  after a restart, was prefilled from 0** (2026-12-26): the slot kept
  checkpoints only at the prompt's end and 64–320 tokens before it,
  and nothing survived the process. A 32K document with a sentence
  changed in the middle took 225 s again. Now `streammoe-serve`
  checkpoints along a long prefill (`--checkpoint-every`, default 4096
  for `nh`, within 1/16 of the cap: 5 × 48 MiB, every 6,144 tokens, at
  4 GiB and `-c 33000`) and restores the latest one before the edit:
  12,288 reused, 152 s (224 s before). Decode at 32K is ~4% slower at 4 GiB (hot tier 234 experts instead of 278; `--checkpoint-every 0` gives it back). `--cache-dir` saves the state at the prefix
  point to disk (`Ctx::state_write` / `state_read`, which stream the
  GPU buffers to and from the file with no host copy, so the cap holds:
  peak 3.65 GiB of 4) and a later request with the same start loads
  it, also after a restart: 31,744 tokens in 0.12 s, the request in
  4.9 s. Limits: `-np 1` only; one disk save per prompt, at the prefix
  point (a file is the whole state, 420 MiB at 32K); an edit reuses at
  most the stride before it (up to 6,144 tokens re-prefilled at 4 GiB);
  restoring a checkpoint drops the later ones, so after an edit the
  original prompt's tail must be prefilled again (or loaded from
  disk). Splitting the prefill at 1024-aligned points keeps today's
  chunks; a layer-major prefill spanning several chunks would be cut
  at each checkpoint.
- **Nemotron-H decode ran its disk reads, GPU work and host waits one
  after another** (2026-12-26): each MoE layer waited for the router
  logits, copied hot-tier experts into the staging (under the tier's
  lock, so one at a time) and read the misses, then waited again for
  the experts. `STREAMMOE_GPU_TIMING` at 4 GiB: 140 ms per token = 57
  ms GPU + 58 ms expert reads + 25 ms of launch / wake gaps. Now
  (`NhEngine::moe_layer`) the router command buffer carries no shared
  expert and is the layer's only wait; the shared expert, the gathered
  rows and the hot-tier experts, bound in place (`ExpertSrc::Ext`,
  `NhExec::fam_ext`; the CPU backend still copies), go in a command
  buffer nobody waits on (`nh.moe.early`) that runs during the reads;
  the misses, the scatter-add and the residual run with the next
  layer's command buffer. Each pass starts a hot-tier epoch, so a
  long prompt's bound slots do not stay pinned. 110 ms per token:
  6.5–7.1 → 8.5–9.2 tok/s at 4 GiB, 6.7–7.5 → 8.9–10.8 at 6 GiB, the
  same greedy text on the three standard prompts, the same hit rates
  and disk per token. `STREAMMOE_NH_STAGE_SPLIT=1` waits on the
  experts in their own `nh.moe.experts` command buffer (for
  proportions only).
- **Nemotron-H decode read each MoE layer's experts only once it was
  routed** (2026-12-26): the GPU sat idle for the reads, ~55 of 110 ms
  per token at 4 GiB. Now (`nemotron_h/prefetch.rs`) each decode MoE
  layer also runs the next MoE layer's norm and router on its own
  input, in the router command buffer it waits on anyway; after its own
  misses are read, the strongest guesses not in the hot tier are read
  into spare staging slots (two sets of `prefetch` slots after the
  top-k demand slots, by MoE-layer parity) while the GPU runs this
  layer's experts and the Mamba / attention layer between. The next
  layer binds what arrived (done reads run with the hot experts, reads
  still in flight are waited for after its own misses) and reads the
  rest. Same bytes in the same kernels: greedy text identical in every
  run. On with `prefetch_guess: CrossLayer` and `prefetch_experts > 0`
  (`streammoe-serve` default 2 for `nh`; `--prefetch 0` or
  `STREAMMOE_NH_PREFETCH=0` off), bounded by the staging. Setup: M3 Pro
  18 GB, other apps open, internal SSD, serve with one slot, greedy, a
  fresh server per row, same session, off and on alternated; decode
  tok/s fact / code / summary. 4 GiB: off 7.77 / 8.20 / 7.47 and 7.40 /
  8.23 / 7.05 → 2 ahead 8.35 / 9.77 / 8.92 and 9.42 / 10.09 / 9.38
  (+14–33%). 5 GiB: 8.43 / 9.10 / 7.89 → 8.80 / 10.04 / 9.38. 6 GiB:
  7.78 / 9.42 / 8.40 → 8.88 / 9.76 / 9.79. 8K-token prompt at `-c
  33000`, 118-token story after it: 7.75 → 9.04 tok/s at 4 GiB, 8.30 →
  10.86 at 6 GiB; passphrase found, prefill unchanged (156 / 157 tok/s).
  Two more rounds with the final build (serve default): off 5.57–8.08 /
  8.25–8.27 / 7.40–7.51 → 7.79–9.37 / 9.19–10.05 / 8.16–9.29. 32K-token
  needle found at 4 GiB, decode after it 6.43 tok/s (5.3 before).
  At 4 GiB the summary's demand reads fall 89 → 57 per token, 76% of
  the 42 reads ahead are used, disk per token 477 → 532 MiB. Tiny
  model: `nemotron_h_engine::prefetch_does_not_change_logits` and
  `engine_tests::prefetch_is_bit_identical` (Metal, asynchronous; CPU
  backend, waited at issue), bit-identical to prefetch off.
- **Flash-Next-path decode ran its experts through the gather GEMM**
  (2026-12-25): `Op::MoeBatchedPermuteFuse` used MLX's
  `affine_gather_qmm_rhs` for every shape, and at decode (8 buckets of
  one row) it took 3.8 ms of GPU per layer on Qwen4-35B-A3B, 157 of
  286 ms per token. 4-bit buckets of one row now take the per-bucket
  matvecs (0.84 ms per layer, `encode_moe_batched_permute_fuse`):
  decode 3.1–3.3 → 4.9–6.6 tok/s at 6 GiB, 3.0–3.1 → 5.4–5.5 at
  4 GiB, same greedy text on the three standard prompts.
  `STREAMMOE_MOE_GATHER`: unset = this auto choice, `1` = the gather
  GEMM for every shape (the old behavior), `0` = the matvecs for every
  shape (`MetalBackend::set_moe_gather` in tests). Packed 3-bit still
  runs the gather GEMM (no 3-bit matvec there), so packed vs nibble
  3-bit is bit-identical at decode only with the GEMM forced
  (`packed3_tests` force it; `q38_engine`'s ctx test checks the prompt
  row bit-exact and decode rows within 1e-4). Qwen3.8-Flash-Next 4-bit
  decode takes the same path; not measured on that model.
  Stage timing: `STREAMMOE_Q38_STAGE_SPLIT=1` with
  `STREAMMOE_GPU_TIMING=<path>` commits each decode stage as its own
  labeled command buffer (slower; for proportions only);
  `STREAMMOE_SERVE_IO_CSV=1` makes `streammoe-serve` log the
  expert-I/O counters before and after each request.
- **Prefetch read all K guesses** (`b9587b8`): 42% of decode reads were
  wasted on OLMoE at a 6 GiB cap. `prefetch_experts` = 4 under a cap.
- **F16 KV decode was slower than F32** (`ff6619d`): the f16 → f32
  conversion did not vectorize (19 ms vs 4.5 ms per layer). It now uses
  the hardware `fcvtl`; bit-exact over all 65,536 halves.
- **Decode attention ran on one core** (`3eb7f13`): at 2.7k context it
  was ~half of decode time. `OpenConfig::attn_threads` (default 4)
  splits heads across a pool, bit-identical: needle decode
  303.6 → 192.6 ms/tok (F32), 205.8 → 132.8 (Turbo4).
- **A routing profile froze the hot tier on its own topics**:
  `seed_from_counts` installed the profile's counts (hundreds) as the
  tier's popularity, so a new conversation's experts (count 1–2) could
  not displace unused seeded ones until decay, ~200 tokens later.
  a3b chat at a 4 GiB cap: first-answer hot-tier hits 51% cold vs 28%
  seeded. Seeding now loads the profile's experts with zero popularity;
  seeded and cold runs match (51 / 22 / 42% on three prompts).
- **Each layer waited for every prefetch read before reading its
  misses**, wrong guesses included. `PrefetchState::begin_layer` /
  `wait_slot` now start the misses right after routing and wait only
  for the prefetch slots the layer binds. a3b, 4 GiB cap, greedy
  output identical: forward 124.0 → 122.2, 157.1 → 149.2 and
  135.6 → 132.6 ms/token on three prompts (most where misses are many).
- **The prefill staging buffer sat idle during decode** (0.42 GiB on
  a3b, one block per expert, already in the budget). It is now lent to
  the hot tier as extra slots for decode (`HotTier::lend`, 637 → 893
  slots at a 4 GiB cap) and reclaimed at the start of every batched
  prefill (`HotTier::reclaim`); `STREAMMOE_HOT_LEND=0` turns it off.
  a3b chat at a 4 GiB cap, greedy output identical, peak unchanged
  (3.67–3.72 GiB): hot-tier hits 51 / 22 / 42% → 58 / 34 / 54%,
  forward 124.3 → 111.8, 150.2 → 149.5, 135.2 → 119.1 ms/token.
- **The batched-prefill scratch sat idle during decode** too
  (`prefill_scratch`, 0.23 GiB at chunk 512 on a3b). a3b chat at a
  4 GiB cap, scratch lending off → on, mean of 2 alternating runs,
  greedy output identical, peak unchanged (3.62 GiB 4-bit, 3.61 GiB
  packed 3-bit): packed 3-bit 8.47 / 7.47 / 8.27 → 8.98 / 7.70 /
  8.49 tok/s (forward 117.8 → 111.1, 133.6 → 129.6, 120.6 →
  117.5 ms/token), hot-tier hits 64 / 38 / 54% → 67 / 44 / 59%;
  4-bit flat within noise (8.07 / 6.53 / 7.67 → 7.73 / 6.75 /
  7.68 tok/s, one slow run in the first; hits 59 / 34 / 54% → 61 /
  38 / 58%). It is lent with the staging buffer: 637 + 256 + 119 =
  1012 slots at 4-bit, 893 + 256 + 168 = 1317 at packed 3-bit (each
  buffer gives `length / expert_size` slots, so ~85% of the ideal).
  Only `step_internal` (batched prefill, `eval_stage` with n > 1)
  touches the scratch; it reclaims first. Lent only once the pool
  layout is frozen (any capped open) and never the RoPE `inv_freq`
  table, which is uploaded once. Slots the tier wrote are zeroed on
  reclaim (`Loan::scrub`): expert bytes read as f32 can be NaN, stale
  activations can't. `STREAMMOE_HOT_LEND_SCRATCH=0` lends only the
  staging buffer. `budget_cap::a3b_prefill_after_lent_decode_matches_first_prefill`
  checks that the prefill and decode after a decode that filled every
  lent slot are bit-identical to the first ones.
- **Single-token 4-bit matvecs use `dequant_matvec_4bit_qmv`**
  (1.3–1.5× v3's bandwidth in isolation; `STREAMMOE_MATVEC_QMV=0`
  restores v3). LM head 8.2 → 5.9 ms, full-attention projections
  3.2 → 2.8 ms per token; greedy output identical. tok/s is unchanged
  within noise because decode waits on disk reads, and `cmd2_3`
  (~15 small dependent dispatches per layer) is bound by dispatch
  latency, not bandwidth.
- **3-bit experts read as much as 4-bit ones** (3-bit codes kept in
  4-bit nibbles, 1.77 MB per expert). Packed 3-bit experts
  (`tools/pack_experts.py`, 8 codes per 3 bytes, MLX's layout) are
  1.38 MB, 22% smaller; the engine detects the layout from the layer
  file size (`ExpertLayout`), sizes slots, staging and hot tier from
  it, and runs `dequant_matvec_3bit_v3_experts` (decode) and
  `streammoe_mm_id` with `bits = 3` (prefill). Both keep the 4-bit
  kernels' element order and per-weight `scale * q + bias`, so packed
  and nibble 3-bit give bit-identical output (`tests/packed_3bit.rs`,
  `moe_mm_id_packed_3bit_matches_nibble_layout`; on the model: same
  perplexity to every digit, KL 5e-12, 10/10 identical texts). a3b
  chat at a 4 GiB cap, 4-bit → packed 3-bit: forward 118 → 89,
  146 → 115, 121 → 97 ms/token; first word 1.57 → 1.11, 1.38 → 0.92,
  1.36 → 0.90 s; hot tier 719 → 997 slots in the same memory.
- **Qwen3.8-Flash-Next had 4-bit experts only**: its MoE (prefill and
  decode) runs `Op::MoeBatchedPermuteFuse`, whose kernels and CPU path
  assumed 4-bit, and the requant / pack tools hardcoded the 35B-A3B
  shapes. The op now carries `bits` (a padded stride cannot tell the
  layouts apart: the tiny model's 4-bit and packed experts both sit at
  32,768 B); 3-bit always takes the gather GEMM
  (`affine_gather_qmm_rhs` instantiated at b 3, gs 32, BM=32
  tile), the CPU backend rewrites packed experts as nibbles; the tools
  read shapes and the padded stride from `layout.json`. Packed 2.34 MiB
  vs 2.93 MiB per expert (−20%: the group-32 scales do not shrink).
  Tiny model: packed == nibble 3-bit bit for bit, CPU and Metal,
  chunked prefill, a step per token, hot tier (`packed3_tests`,
  `q38_engine::ctx_packed_3bit_matches_nibbles_under_cap`). Not yet
  converted or run at full size; steps in
  `tools/model_layer/qwen3_8_flash_next/README.md`.
- **Old popularity held the hot tier for ~200 tokens**: counters
  halved every 65536 picks, ~205 tokens on a3b (40 layers × 8 picks),
  so after a topic change the previous topic's experts still beat the
  new ones in admission for most of an answer (hits 23% on a code
  prompt vs 47% on prose). They now halve every 4096 picks (~13
  tokens). a3b chat at a 4 GiB cap, mean of 2 alternating rounds,
  greedy output identical in every arm, peak unchanged
  (3.61–3.65 GiB): packed 3-bit 11.44 / 8.20 / 9.15 → 12.01 /
  10.22 / 11.65 tok/s on the three standard prompts (forward 87.2 →
  83.1, 121.9 → 97.6, 111.5 → 85.7 ms/token; io wait 29.6 → 26.3,
  54.0 → 37.3, 43.0 → 28.1 ms/token; hits 67 / 43 / 59% → 73 / 61 /
  72%); 4-bit 9.55 / 7.17 / 8.80 → 10.48 / 8.59 / 10.61 (hits 61 /
  38 / 57% → 67 / 56 / 70%). A prose → code → prose chat in one
  session (200 tokens a turn), per turn: packed 3-bit 11.45 / 8.25 /
  9.83 → 11.73 / 9.30 / 11.28 tok/s (hits 68 / 42 / 57% → 73 / 58 /
  72%), 4-bit 9.50 / 6.68 / 8.35 → 9.93 / 8.08 / 10.01 (63 / 37 /
  54% → 66 / 53 / 68%). 16384 picks gains about half as much; 1024
  is a little behind 4096 everywhere (it is still LFU, just a short
  memory — cf. the LRU dead end). `STREAMMOE_HOT_DECAY=<picks>` sets
  the period, read once at open and printed in the `[hot_tier]` line.
- **The GPU idled between each layer's experts and the next layer's
  attention** while the CPU ran that layer's prefetch: the cross-layer
  guess (a 256 × 2048 gate matvec on the CPU) and `drain_set` (waits
  out reads still in flight into the set) took 0.51 ms (median) after
  the expert commit and before the attention commit, longer than the
  ~0.3 ms expert buffer — ~7.4 ms of GPU idle per token in ~40 gaps
  (a3b, 4-bit, 4 GiB cap, `tools/gpu_timing_report.py`; a token then
  had 126 command buffers, 91 of them waited on). Attention-first decode
  (default on since 2026-11-05; `STREAMMOE_ATTN_FIRST=0` turns it off,
  read at open) runs the prefetch in the commit-to-wait
  slot of the layer's first command buffer instead, where the CPU
  waits on the GPU anyway: that gap falls to 0.04 ms per token, and
  the kernels run 4–9% faster in the longer bursts. Same GPU work in
  the same order, so output is bit-identical
  (`budget_cap::a3b_attn_first_decode_is_bit_identical`; the oracles
  pass with it on). a3b chat, 4-bit, off → on, 2 runs each,
  2026-11-05, greedy output identical in every run, peak unchanged
  (3.62 / 5.62 GiB): 4 GiB 9.68, 9.87 → 10.19, 10.37 tok/s over the
  three prompts (+5%; per prompt 10.3 / 8.0 / 10.6 → 10.8 / 8.4 /
  11.3); 6 GiB 12.27, 12.37 → 13.38, 14.26 (+12%; 12.9 / 10.5 / 13.2
  → 14.5 / 11.3 / 15.2). The `io` wait counter grows 2–7 ms per token
  (the routing now arrives sooner after the prefetch starts, so more of
  its reads are still in flight) while forward time falls 4–12 ms.
- **Decode prefetch guessed wrong on Qwen3-Next and Flash-Next**
  (2026-11-07). The previous-token guess minus hot-tier experts is
  mostly the rare picks that don't repeat: 17% of its reads used on
  Qwen3-Next, 27% on Flash-Next. The cross-layer guess (next layer's
  router on this layer's residual) is right far more often (top-10
  overlap 85% / 62%); it now reads its strongest `prefetch_experts`
  candidates not in the hot tier, its CPU gate matvec is vectorized
  (1.49 → 0.34 ms per layer), and the Flash-Next engine computes it on
  the GPU. 6 GiB cap, external SSD, 48 tokens, medians of 3–11 runs,
  prefetch off → cross 4, output identical: Qwen3-Next 3-bit 4.77 →
  6.23 tok/s, 4-bit 3.96 → 4.44, Flash-Next 1.09 → 1.46. Bit-identical
  logits: q38 `prefetch_tests` (cross arms on Metal and CPU),
  `qnext_engine::prefetch_guesses_do_not_change_logits`, a3b
  `streaming` 7/7. Opt-in: `prefetch_guess` stays `PrevToken` in
  `OpenConfig` (the chat page defaults to the cross guess). See
  [`design-notes.md`](design-notes.md#cross-layer-guess-on-qwen3-next-and-flash-next).
- **Prefill staged a layer's experts, then computed — never both at
  once.** `OpenConfig::prefill_overlap_groups` (env
  `STREAMMOE_PREFILL_OVERLAP=<n>`; on by default with n = 8 since
  2026-11-05, `STREAMMOE_PREFILL_OVERLAP=0` turns it off) overlaps them: with full staging an I/O thread reads the layer's
  routed experts (`ExpertFiles::stage_layer_notify`) and every batch of
  ≥ 1/n of them that has landed goes to the GPU as an expert group,
  committed without a wait (`Backend::execute_nowait` /
  `wait_pending`); what lands after the last such group is the last
  group (shared FFN, combine). Groups follow read completion, not
  expert order, so the disk never stalls on a group boundary. Bounded
  staging double-buffers (groups of half the slots, alternating
  halves). Each in-flight group reads its own index table
  (`MOE_INDEX_SETS` = 8 in `expert_indices`, 16 KiB each at chunk
  512, in `prefill_scratch`); no other memory. Bit-identical
  (`bounded_staging::overlapped_staging_matches_staging_first`: full
  staging at n = 2 / 3 / 8, bounded 16 / 40 slots). A first version
  that staged fixed groups in turn (stage g+1, then commit it) gained
  on the long prompt only: each group's staging call ended on its
  slowest read, so I/O time rose (short prompts +70 ms I/O, −100 ms
  GPU, net zero). a3b chat, 4-bit, internal SSD, n_ctx 4096, F32 KV,
  off → n = 8, 3 runs each, 2026-11-05, greedy output and hot-tier hits
  identical in every run: 4 GiB, three chat prompts (24–25 tokens)
  first word 1.210 → 1.046 s (−14%, prefill ~21 → ~24 tok/s); a
  1659-token prompt 15.43 → 13.04 s (−15%, 107.7 → 127.5 tok/s);
  6 GiB 1.170 → 0.989 s (−15%) and 15.19 → 12.84 s (−15%, 109.4 →
  129.4 tok/s). n = 2 and 4 gained less (one sweep run at 4 GiB). The
  397B (bounded, 64-slot groups) has not been measured with it.
- **A long prompt read each layer's experts once per prefill chunk.**
  Under a cap prompts prefill in chunks of 512, each through every
  layer before the next, so a 4-chunk prompt staged most experts of
  every layer four times. Layer-major prefill
  (`OpenConfig::layer_major`; on by default since 2026-11-07, env
  `STREAMMOE_LAYER_MAJOR=0` turns it off) runs a window of up to
  `layer_major_chunks` chunks (default 4, env
  `STREAMMOE_LAYER_MAJOR_CHUNKS`) layer by layer: each layer runs all
  of the window's chunks in order (KV rows and linear-attn recurrence
  still advance chunk by chunk) before the next layer, and the chunks'
  hidden rows wait in a window buffer. Full staging keeps the layer's
  staged experts across its chunks and stages only new ones
  (`MoeGraphScratch::keep_staged`); bounded staging runs the chunks'
  attention first, then stages the union of their experts once in
  groups and runs each group for every chunk (`moe_window_forward`),
  each chunk keeping its own boundary rows and `down_mid` until its
  combine. Same rows, same combine order: logits, state and decode are
  bit-identical (`tests/layer_major.rs`: full staging, staging first
  and overlap 8; bounded 64 and 16 slots, staging first and double
  buffered; windows of 4, 2 + 2 and 3 + 1 chunks). Memory
  (`Account::LayerMajor`, lent to the hot tier during decode like the
  prefill scratch), at chunk 512 and 4 chunks: the window's hidden
  rows, a3b 16 MiB / a17b 32 MiB; bounded staging adds 3 chunk sets of
  40 / 96 MiB (a17b total 320 MiB). A capped open that cannot fit the
  window lowers it, then turns it off, and logs it. a3b 4-bit, 4 GiB
  cap, n_ctx 4096, F32 KV, internal SSD, a 2062-token prompt, fresh
  server per run, 2 runs each, 2026-11-05: prefill 14.0 / 14.0 →
  7.7 / 7.7 s (147 → 269 tok/s, −45%), staging I/O 10.6 → 3.5 s, prefill
  disk reads 55,890 → 18,887 MiB; output text and peak (3.63 GiB)
  identical. The 397B (bounded, 9 GiB cap, external SSD, 2,062
  tokens, 2026-11-06): first word 368 → 135 s, same answer; its
  0.31 GiB window comes out of the hot tier's plan (305 → 257 slots,
  lent back during decode; decode 0.43 → 0.42 tok/s). Qwen3-Next-80B
  packed 3-bit (6 GiB cap, external SSD, 2026-11-07): 979 tokens
  18.2 → 12.2 s, 1,998 tokens 36.1 → 17.0 s (prefill disk reads
  65,811 → 21,530 MiB), output identical in 18 runs, decode unchanged
  (see the next entry). Made the default after those runs.
- **Layer-major prefill skewed the hot tier toward late layers (fixed
  2026-11-07).** The tier halves every popularity counter each 4096
  recorded picks. Chunk by chunk, each layer adds 512 × top-k picks
  per chunk, about one halving per layer; layer-major adds a whole
  window's picks per layer at once (4 × 512 × 10 = 20,480 on
  Qwen3-Next, five halvings), so by the end of the window the early
  layers' counts were near zero and admission favored the late
  layers' experts. `HotTier::hold_decay` / `release_decay` now hold
  the halvings for the window and apply them at its end. Qwen3-Next
  3-bit, 6 GiB, 1,998 tokens, 32 decode tokens: hot hits 10,613 →
  10,932, demand reads 4,747 → 4,428 (chunk by chunk: 10,669 /
  4,691); 979 tokens: 11,739 / 3,621 vs chunk by chunk 10,973 /
  4,387. Logits never depended on it. Decode tok/s on this shared host
  swings 2–6 tok/s run to run with other agents' load (the same
  chunk-major run measured 5.0 and 2.0); compare hot hits and demand
  reads, not tok/s, unless the host is quiet.

## Precautions

### The shared server

- Other services run on this machine and must not be affected: run
  `scripts/check_test_host.sh` before every test phase, run model tests
  one process at a time (`--test-threads=1`), and keep caps within the
  reclaimable memory it reports. `scripts/watch_run.sh` samples memory,
  swap and pressure during a run.
- Host load changes timings a lot (load 12 vs 2 changed decode by
  > 30%). Compare speeds only within one batch of runs; rerun the
  baseline with every comparison.
- `attn_threads` and `io_threads` use CPU cores other services share;
  lower them if that matters more than speed.

### Configuration rules

- `expert_io = Mmap` is rejected with `mem_cap` (file-backed pages
  escape the cap); a hot tier needs `Pread`.
- `prefetch_lookahead` needs `prefetch_guess = PrevToken`.
- **a3b at a 3 GiB cap with a 32K-token context needs compact KV**:
  at `-c 33500` F32 KV takes 1.28 GiB and the plan (3.36 GiB 4-bit,
  3.34 3-bit) is refused at open (Studio, 2026-12-29). `--kv turbo4`
  fits: the full model-check suite passed at 3 GiB, 4-bit, on the M3
  Pro (27 of 27, growth 91 MiB, peak 2.78 GiB).
- Packed 3-bit experts need the default prefill path
  (`MoeGatherIdFuse`): it is forced for them, and the
  `STREAMMOE_MOE_GATHER_ID=0` fallbacks and the per-expert decode
  fallback (hidden > 4096, Cogito) have 4-bit kernels only. Every
  layer file must hold the same layout (`ExpertIoError::MixedLayouts`).
  Qwen3.8-Flash-Next's permute-fuse MoE runs packed 3-bit through the
  gather GEMM whatever `STREAMMOE_MOE_GATHER` says (its per-bucket
  matvec fallback is 4-bit only).
- **Nemotron-H has no packed 3-bit experts**: its expert path is the
  4-bit per-expert matvec (decode) and `qmm_t` GEMM (prefill buckets of
  several rows) (`NhEngine` refuses another expert size at
  open), and the packed 3-bit gather kernel exists only at group 32
  while the model is group 64; `tools/get_model.py nh --3bit` is
  refused. Only its MoE layers have `packed_experts` files: a missing
  file for a Mamba-2 or attention layer is expected (`layer_has_experts`).
- **Qwen3.8-Flash-Next reads `ngram.mfng` from the experts
  directory**, so a `root-3bit/` made by the tools needs the n-gram
  table next to its `packed_experts/` (`ln root/ngram.mfng
  root-3bit/`); without it the open fails. Padded experts need their
  `layout.json` too: the tools copy it with the new size and stride.
- **Qwen4-35B-A3B (`model-qwen4-35b-a3b`) runs on the Flash-Next
  path at group 64**: the family's packed 3-bit gather GEMM exists at
  group 32 only, so a packed 3-bit `root-3bit/` is refused at open
  (3-bit codes in the 4-bit nibble layout open). Its router
  `mlp.gate` is unquantized BF16 (`ROUTER_BITS` 16, a BF16 matvec on
  both backends); Flash-Next's is 8-bit. Convert with
  `tools/model_layer/qwen4/convert.py`, not the Flash-Next converter
  (the MLX layout differs: no `language_model.` prefix, block-inject
  rows fused under `input_mix_weight_down`, folded `1 + w` norms,
  per-head n-gram tables).
  First real run (2026-12-25, internal disk, greedy, 4-bit): correct
  answers to a fact, a coding and a 1,040-token summary prompt; decode
  2.96–3.10 tok/s at a 4 GiB cap (431 MiB/token from disk, hot tier
  62%), 3.19–3.53 at 6 GiB (333 MiB/token, 85%); prefill 147–152
  tok/s at 1,040 tokens. Checked against a reference on the tiny
  model only (`model-qwen4-tiny`, worst row 4.8e-5).
- **The n-gram EOS id differs between the two builds.** Qwen4 passes
  `eos_token_2` (248044 = transformers' `text_config.eos_token_id`);
  Flash-Next passes `eos_token_1` (248046, `<|im_end|>`) while
  `ngram.rs`'s own `QWEN3_8_FLASH_NEXT` const and the reference use
  248044. Flash-Next's behavior is kept as it was; check which one its
  transformers config uses before changing it (it only changes where
  the n-gram history restarts).
- **Quantization group size is compile-time, per variant and per
  bits** (`variants::group_size_for_bits`): 4-bit / packed 3-bit use
  `GROUP_SIZE` (64; 32 under `model-qwen3-8-flash-next` unless
  `model-qwen4-35b-a3b`, which is group 64), 8-bit use
  `GROUP_SIZE_8BIT` (64). Every kernel takes `group_size` at runtime;
  the MLX GEMMs (`QmmCall` / `GatherQmmCall`) are instantiated for 64
  and 32 only, and group 32 has only the default BM=32 gather tile
  (`STREAMMOE_GATHER_QMM_TILE` is ignored there). A model converted at
  another group size gives wrong output, not an error — nothing checks
  the manifest's scale shapes against it yet.
- **The batched-prefill MoE (`gather_mm_id.metal`) is instantiated for
  top-k 8 and 10 only**: a variant with another `num_experts_per_tok`
  panics at its first batched call (`MoeIdMap0Call: no map0 PSO for
  k=4`). The Qwen3-Next tiny model uses k = 10 for that reason.
- Bounded prefill staging (`prefill_staging_experts` below the expert
  count, or the capped fallback) always uses `MoeGatherIdFuse`;
  `STREAMMOE_MOE_GATHER_ID=0` is ignored there.
- **Checkpoints cost cap memory up front.** Under `mem_cap`,
  `max_checkpoints` (default 4) full-context snapshots are planned
  whether or not they are used: on OLMoE at n_ctx 2048 F32 that is
  4 × 0.5 GiB, enough to fail a 3 GiB cap. Set `max_checkpoints: 0`
  when nothing calls `checkpoint_pos` (pipeline stages: `streammoe-node`
  does), lower it, or use a quantized `kv_format` (Turbo4 snapshots are
  ~5× smaller). Under a cap `set_max_checkpoints` cannot raise it past
  the opened value, and `checkpoint_pos` returns
  `CheckpointsFull` instead of allocating when only protected
  positions (0 and the one being saved) remain.
- `kv_format`: MLA (Cogito) accepts only F32; Turbo needs a
  power-of-two `head_dim`. Non-F32 formats always use the CPU decode
  attention (the GPU SDPA fast path is F32-only).
- Snapshots are not converted between KV formats: loading a snapshot
  into a context with another `kv_format` fails with
  `ShapeMismatch { field: "kv_format" }`. F32 snapshots stay v2 / v3.
- **Nemotron-H compact KV** (`kv_format` F16 / Turbo4 / Turbo3 on
  `model-nemotron-h-30b-a3b`, 2026-12-26): decode attention stays on
  the GPU, unlike the Qwen path: every pass, decode tokens too,
  dequantizes the whole attended prefix of each attention layer into
  one shared f32 scratch (`kv_dequant_rows`) before the f32 SDPA. The
  GPU cost grows with the context (at 32K ~0.4 GB of writes per
  token); not visible in decode tok/s at 32K because decode is
  disk-bound, but it is there. The scratch (2 KiB / token, `KvScratch`)
  is most of a Turbo format's KV bytes: an SDPA that reads the stored
  rows (or dequantizes tile by tile) would drop it and the per-token
  dequant. Snapshots: F32 stays `NHS1` v1, other formats write v2
  (format code after the header) and a mismatched format is refused.
  Prefix checkpoints carry no K / V, so they need nothing per format.
  Turbo changes greedy wording on the real model (summary after 8
  words, Turbo3 also the `is_prime` body) while answers stay correct;
  F16 matched F32 word for word on every prompt run.
- `embed_stream` (on by default since 2026-11-05; `STREAMMOE_EMBED_STREAM=0`
  turns it off) reads token-embedding
  rows from `model_weights.bin` on demand instead of keeping the table
  resident: under `mem_cap` the weights account drops by the table
  (a3b 0.27 GiB, a17b 0.53 GiB) and the hot tier gets it; the row
  cache (`STREAMMOE_EMBED_CACHE_ROWS`, default 4096 rows, 4.5 MiB on
  a3b) and one prefill chunk of row staging are planned as
  `embed_cache`. Logits are bit-identical (`tests/embed_stream.rs`).
  It is ignored for a range that does not start at layer 0 and when
  the manifest has no `lm_head.weight` (a tied LM head reads the
  table); no current variant ties it. Off by default until it has been
  measured more widely: a3b 4-bit chat, 4 GiB cap, 11.2 → 11.7 tok/s,
  hits 65 → 68%; 6 GiB cap, 14.9 → 14.9 tok/s, hits 82 → 83%; first
  word unchanged.

### Expected behavior, not bugs

- **Turbo KV changes greedy output wording early** (3–19 tokens on
  OLMoE) while answers stay correct and coherent; F16 matches F32 for
  hundreds of tokens. Logits cosine vs F32: F16 0.999999, Turbo4
  0.9928, Turbo3 0.9780.
- **Turbo CPU and Metal quantizers are not bit-identical**: their norm
  reductions sum in a different order, so a code at a level boundary
  can flip (reconstructions agree to ~1e-13 relative). Batched prefill
  vs per-token decode agree at cosine 0.9975 (Turbo4), not 1.0.
- **mmap and pread decode differ by rounding** once a full-attention
  KV cache holds 32 rows: mmap mode uses the GPU SDPA, pread mode the
  CPU one (~1e-5 on the logits, same greedy tokens on the tests). Set
  `STREAMMOE_DECODE_SDPA=cpu` (or `gpu`) on both to compare them bit
  for bit.
- **Batched prefill is less exact than per-token decode** on the
  qwen3_5_moe path: its MoE runs the gather-id GEMM. On the Qwen3-Next
  tiny model vs the f32 reference: `eval_token` rows ≤ 1.7e-5 relative,
  `eval_prompt` 4.7e-4 – 7.5e-4 and decode after a 600-token prompt up
  to 2.5e-3; with `STREAMMOE_MOE_GATHER_ID=0` every row is ≤ 5e-6.
- **`memory_seq_pos_max` means two things**: the qwen3_5_moe path
  returns the KV length (the C oracle's semantics), Qwen3.8-Flash-Next's
  context the last position.
- **Turbo3 is slower than Turbo4**: its 3-bit unpack costs more than
  the 0.04 GiB of extra hot tier saves. Prefer Turbo4.

### Measuring

- **Benchmark on AC power**: on battery macOS can turn on Low Power
  Mode (`pmset -g custom`: `lowpowermode 1` under Battery Power on the
  M3 Pro), which slows the CPU. On 2026-12-30 the M3 Pro ran on battery
  with it on: the canary's CPU check took 36.8–38.2 ms (25–29 on
  2026-12-28), its GPU checks were unchanged, and short answers at
  4 GiB took ~106–108 ms per token against ~75–81 two days before with
  the same prompts, hot hits (69–71%) and disk reads (180–195 MiB per
  token); the difference was in the non-I/O time. Paired arms on the
  same power still compare; absolute numbers do not. Check
  `pmset -g batt` before a run.
- **macOS `F_NOCACHE` only bypasses the page cache for page-aligned
  buffers with `F_RDAHEAD` off.** Python reads into unaligned buffers
  still fill the cache. Benchmark SSD reads into an `mmap` buffer with
  readahead off.
- **Files read recently are still in the page cache**: a "disk"
  benchmark on them measures RAM. Use a fresh cold copy, check
  residency, delete it afterwards.
- **A 6 GiB cap passes the free-memory check and still slows down**
  (Nemotron-H, 2026-12-26): with free + inactive at 7.9–8.4 GiB (the
  check wants cap + 1.3) and 1.7 GiB of other apps' swap, one of two
  runs prefilled an 8K prompt at 72 tok/s instead of 286 and another
  decoded a story at 2.5 tok/s instead of 8.3, with no guard trip; caps
  4 and 5 in the same hour were steady. Most of "inactive" was the
  other apps' memory, not reclaimable cache. Repeat a slow cap-6 row
  before reading anything into it; NH long-context rows of record are
  at cap 4.
- **Nemotron-H long-context profile**: `STREAMMOE_GPU_TIMING` plus
  `STREAMMOE_NH_STAGE_SPLIT=1` gives attention its own command buffer
  in decode (labels `nh.attn`, `nh.moe.*`, `nh.mamba.*`; prefill
  windows `nh.w.attn`, `nh.w.mamba`, `nh.w.moe.*`). Decode runs up to
  22% slower traced; use it for proportions only.
- **GPU time per command buffer**: set `STREAMMOE_GPU_TIMING=<file>`
  to log `<label> <gpu_start> <gpu_end> <cpu_resumed>` (seconds, host
  clock) for every waited command buffer; `CmdbufStat::gpu_ns` now
  holds GPU time too (it was always 0 — metal-rs has no binding for
  `GPUStartTime` / `GPUEndTime`, so `gpu_timing.rs` calls them through
  `msg_send!`). The early expert buffers (never waited on) are logged
  once complete, and host events as `@<label> <time>` (each labeled
  commit, `commit:moe.experts[_early]`, `io_start` / `io_end` around a
  layer's expert reads, `layer_prefetched`).
  `python3 tools/gpu_timing_report.py <file>` prints, per decode token,
  command buffers and CPU waits, GPU busy / idle, the idle gaps by the
  buffers on either side, and the host time between consecutive marks.
  Tracing adds ~5–10 ms per token.
- **Disk timeline**: set `STREAMMOE_IO_TRACE=<file>` to log every
  expert read (start, end, kind, layer, bytes) and per-layer phase
  markers, then `python3 tools/io_trace_report.py <file>` prints disk
  busy / idle time per decode phase and prefill staging throughput.
  It slows decode ~15% — use it to see where time goes, never to
  measure speed.
- The SSD tops out at ~6.7 GB/s once ≥ 4 reads are in flight in older
  measurements; at decode sizes on 2026-10-26 (`tests/ssd_read_bench.rs`,
  1.77 MB experts, `F_NOCACHE`) it gave 2.9 GB/s for one read, 4.0 for
  four and 4.4 at most. Decode is bandwidth-bound — a3b at a 4 GiB cap
  reads ~330 MiB per token, ~75 ms of disk at 4.4 GB/s — so fewer bytes
  per token is what speeds it up.
- **`Ctx::cmdbuf_stats` now counts every waited command buffer.**
  It used to miss the deferred expert dispatch (`moe.experts_chained`,
  `moe.experts`) and the LM head, ~37 of ~74 ms GPU per a3b decode
  token, which made ~40 ms per token look unexplained. Their wait is
  ~0 (done by the time the next layer drains them), so wall − waits −
  I/O is CPU time that overlaps expert GPU work, not idle time.
- **Expert kernels are not the decode bottleneck by themselves**
  (`tests/packed_3bit.rs` `decode_experts_gpu_time_4bit_vs_packed_3bit`,
  synthetic, warm GPU): one 8-expert dispatch takes 0.22 ms at 4-bit
  (64 GB/s) and 0.21 ms packed 3-bit (52 GB/s — the byte unpacking
  costs some efficiency, so 3-bit saves disk and RAM, not GPU time).
  Inside decode the same dispatch takes ~0.75 ms: the GPU's slow
  state between short bursts, not the kernel. The first, cold runs
  in the bench take 0.56–0.62 ms.
- **Parallel decoding pays; speculative decoding does not yet.**
  `batch_bench` (4 requests × 64 tokens, packed 3-bit): batches of
  2 / 3 / 4 give 1.18 / 1.12 / 1.25× total tok/s at a 5 GiB cap and
  1.22 / 1.47 / 1.35× at 7 GiB (one run each), 1.16–1.23 / 1.28–1.29 /
  1.30–1.33× at 6 GiB (three runs, early experts on), every output identical
  to one-at-a-time decode; each request then gets 3–5.7 tok/s instead
  of ~9. A bigger cap helps batches more than plain decode, since the
  pass's distinct experts hit RAM more. In `tools/chat --max-chats`
  (2026-11-05, 6 GiB cap, prefills and cold tier included) it did not
  pay: 0.87–1.03× total tok/s for 2–4 concurrent chats, both
  precisions. The extra request slots shrink the hot tier (3.05 →
  2.13 GiB at 4 chats, 4-bit) and concurrent conversations need the
  union of their experts, so hits fall 85 → 59%
  ([chat page](chat-page.md#several-chats-at-once)). What a 4-token pass adds over
  one token (`verify_bench --profile`): disk wait 20 → 81 ms, expert
  GPU 31 → 94, attention GPU 33 → 96, LM head 6 → 21.
- **Speculative decoding guard** (`spec_bench`, default; arm `old`
  or `STREAMMOE_SPEC_GUARD=0` drafts on every lookup hit). a3b, 4 GiB
  cap, 128 tokens, mean of 2 rounds with the arm order swapped,
  speedup over plain, guarded / unguarded:

  | Prompt | packed 3-bit | 4-bit |
  | --- | --- | --- |
  | grammar fix | 0.95 / 0.85 | 1.00 / 0.91 |
  | docstrings | 1.02 / 0.92 | 1.00 / 0.88 |
  | photosynthesis (no drafts) | 1.12 / 1.10 | 1.12 / 1.00 |
  | repeat paragraph, one word replaced | 1.17 / 1.24 | 1.24 / 1.26 |
  | rename a function in code | 1.19 / 1.12 | 1.26 / 1.14 |
  | all five | 1.08 / 1.03 | 1.12 / 1.02 |

  Guarded runs skip 33–72 of the lookup hits per prompt and accept
  61–100% of what they draft (unguarded 44–88%); peak 3.79–3.82 GiB
  either way. Threshold from unguarded per-pass traces (`--trace`,
  packed 3-bit): matches of 2–7 tokens accept 20–67% and gain
  0.51–0.93× over plain steps, 8–11 tokens 86% / 1.20×, 16+ tokens
  93–96% / 1.24×. Drafting right after a fully accepted pass on a
  short match loses too (52%, 0.80×), so `--after-full` is off by
  default. The bench's plain baseline averages a cold first run and a
  warm last one, so a run with no drafts reads 1.07–1.16×; compare
  arms with each other rather than with 1.0.
- **Early expert dispatch** (resident experts' FFN sent before the
  disk reads of the rest; `STREAMMOE_EARLY_EXPERTS`): alternating
  `verify_bench` runs, packed 3-bit, 4 GiB cap — warm decode 107.1 /
  107.2 ms/tok off vs 100.8 / 102.8 on (~5%), cold first decode ~1.5%;
  quality harness bit-identical. The GPU only gets the resident
  experts' share of a layer (~0.5 ms) to fill the disk wait, so it
  does not end the slow state.
- Per-turn decode I/O in the chat log: `io` in each `[chat]` line gives
  forward ms per token, the I/O wait inside it, and demand / prefetch
  reads per token.

### Tests and tooling

- `checkpoint_restore.rs` compiles only with `model-qwen3-6-35b-a3b`,
  `graph_diff_oracle.rs` with it or `model-qwen3-next-80b-a3b` (not the
  tiny build: its fixtures are sized for the a3b head counts); the
  graph-diff kernel tests need no model files, so run them even on a
  host without the weights.
- `qnext_engine.rs` needs `STREAMMOE_QNEXT_TINY` (see
  `tools/model_layer/qwen3_next/README.md`); it skips when unset.
- `checkpoint_restore.rs` fails under a17b — expected.
- `nemotron_h_engine.rs` and the `nemotron_h::engine_tests` lib tests
  need `STREAMMOE_NH_TINY` (see `tools/model_layer/nemotron_h/README.md`);
  they skip when unset. The tiny model's seed matters: with random
  weights a router margin can be ~1e-5, below the engine-vs-MLX error,
  and one flipped expert fails the goldens. `make_tiny.py` reports the
  smallest top-k margin per prompt; seed 7 (the default) has 1.7e-4.
- The CPU backend's `RmsNormBf16NTokens` took the whole buffer and its
  debug assertion failed when a buffer held more rows than the pass
  (a family engine's chunk-sized buffers at one decode token); it now
  slices `n_tokens · dim`.
- A Metal kernel's input attributes must be all scalars or all vectors
  of one width: `uint2 [[threadgroup_position_in_grid]]` with
  `uint [[thread_position_in_threadgroup]]` fails to compile (the
  family shaders compile at engine init, so this shows as an init
  error, not a build error).
- `dequant_matvec_4bit_n_tokens_v3_n1_matches_single`
  (`batched_diff_oracle.rs`) failed since the qmv kernel landed: one-token
  `encode_matvec_n_tokens` takes qmv, but the test's reference was still
  the v3 kernel, which sums in another order. The reference now follows
  `STREAMMOE_MATVEC_QMV` like the engine; the test passes either way.
- Model suites that open uncapped (`smoke`, `mlx_regression`,
  `consecutive_eval_prompt`, `checkpoint_restore`, `diff_oracle`) take
  `STREAMMOE_TEST_CAP_GIB=<n>` to open under a cap; 4 is the smallest
  that holds the default checkpoints. `diff_oracle` opens two contexts
  at once; the cap check measures the whole process, so it cannot run
  under any cap and needs an uncapped run with ~8 GiB free. Run model
  tests under a memory guard, one binary at a time.
- `engine_op_diff` and `mmap_matches_pread` need mmap mode; the auto
  gate picks pread on an 18 GB host, so `engine_op_diff` needs
  `STREAMMOE_EXPERT_IO=mmap` (`mmap_matches_pread` sets the mode
  itself). `vision` needs `STREAMMOE_VISION_DIR` (the exported
  `vision_weights`; for a3b that is `artifacts/`, not the model's top
  folder) and `STREAMMOE_VISION_REF` (reference embeddings,
  `vision-ref/`).
- Two a3b tests set their own cap and ignore `STREAMMOE_TEST_CAP_GIB`:
  `budget_cap`'s `a3b_under_10gib_cap_stays_under_cap` (10 GiB cap) and
  `layer_range`'s `mode_b_range_holds_all_experts_under_cap` (holds 14
  layers of experts, ~6–7 GiB). On a host with ~7 GiB free, `--skip`
  both: on 2026-12-25 the first one grew swap by 1.2 GiB before the
  guard killed it.
- A cap counts the whole process, the caller's buffers included: a
  `state_save` buffer or logits rows the application holds come out
  of `runtime_overhead` unless passed as `host_buffers`.
- `CpuBackend` ops assert exact buffer lengths (`n_tokens × dim`) in
  debug builds, so a graph run on it needs chunk-sized scratch; its
  `SdpaCausalTiled` arm asserted the KV buffers held exactly
  `kv_len_total` rows, which an `n_ctx`-sized cache never does. It now
  attends over the filled prefix, as the Metal kernel does (found by
  the QSA graph test, `model_layer/qwen3_8_flash_next/qsa`).
- `kernel_fuzz.rs` fuzzes the decode matvec and expert kernels on
  random shapes (no model files); `STREAMMOE_FUZZ_CASES=<n>` and
  `STREAMMOE_FUZZ_SEED=<s>` widen or replay it.
- The lock-free I/O limits (`IoGate`, `RateLimiter::reserve_at` in
  `riir/io/io_limit.rs`) have loom model-checking tests:
  `CARGO_TARGET_DIR=target/loom RUSTFLAGS="--cfg loom" cargo test -p
  streammoe --features model-qwen3-6-35b-a3b --lib --release io_limit`.
  The separate target dir keeps the RUSTFLAGS change from rebuilding
  the shared `target/`. Under `cfg(loom)` only `io_limit` swaps to
  loom atomics; its std tests are compiled out there. The hot tier has
  no loom test: it is one `Mutex`, and its hazard (GPU still reading a
  slot) is the epoch rule, which loom cannot model.
- **Kani proofs** (`#[cfg(kani)] mod proofs` in `budget.rs`,
  `io/expert_io.rs`, `io/io_limit.rs`) model-check the pure planning
  functions. Install, once: rustup without touching PATH or the
  default toolchain (`sh -s -- -y --no-modify-path --default-toolchain
  none`), then `cargo install --locked kani-verifier` and
  `~/.cargo/bin/cargo-kani setup`; setup sets a rustup default, so
  `~/.cargo/bin/rustup default none` afterwards (Homebrew's `cargo`
  stays first on PATH). About 1.7 GB in `~/.rustup` and `~/.kani`.
  Run, one harness at a time, under the memory guard:
  `PATH=~/.cargo/bin:$PATH cargo kani -Z stubbing -p streammoe
  --features model-qwen3-6-35b-a3b --harness <name>`. The engine
  crate compiles under Kani as is (objc warnings only).
  - `hot_tier_fits_the_cap` — `fit_hot_tier` stays under the request,
    the range and the cap; all u64 inputs. 14 s.
  - `hot_tier_whole_experts` — whole experts only; bounded (bytes
    < 2^16, expert size < 2^8): a 64-bit `%` of `/ *` got no result
    in 10 min with CaDiCaL, nor in 3 with kissat or z3. 18 s.
  - `total_saturates_and_check_agrees` — `BudgetPlan::total` saturates
    and `check` passes iff the exact sum fits; 3 accounts, all u64.
    Stubs `fmt_gib`, `breakdown` and `std::fmt::format`: f64
    formatting blew the checker past 4 GiB. 1 s.
  - `mixed_segments_cover_once` — runs up to 8, any warm set;
    unwind 10. 34 s.
  - `plan_staging_covers_once` — up to 2 ids (-1 or any id), any 2 hot
    experts, `max_run` 1..=3; unwind 4. Stubs `sort_unstable` with an
    insertion sort (std's sort on a symbolic-length vector does not
    finish; std's sort is trusted, not proved). 3 ids need > 5 GiB;
    `plan_staging_exhaustive` covers 4 ids in -1..6. 48 s, 3.1 GiB.
  - `gcra_is_total` — `gcra` never overflows, waits only past the
    burst, time never runs backwards; all u64. 0.5 s.

  Last run 2026-12-25, Kani 0.69.0 / CBMC 6.11.0: all six pass. The
  run found one bug: `BudgetPlan::check` compared the saturated total,
  so a plan whose sum overflows u64 passed a `u64::MAX` cap. It now
  compares the exact u128 sum (regression assert in
  `fit_hot_tier_grid`).
- `cargo fmt` is not a gate (the crate is ~600 hunks off rustfmt); match
  the surrounding style, don't bulk-reformat.
- zsh does not word-split variables (`$G commit` fails): export
  `GIT_AUTHOR_*` / `GIT_COMMITTER_*` instead. `grep --include=*.rs`
  errors as an unmatched glob; quote it or drop it.
- Metal: per-thread arrays indexed in loops with run-time bounds
  (`for i < head_dim / 32`) leave registers. The QSA sparse-attention
  kernel (`qwen3_8_flash_next/qsa/gpu.rs`) ran 21.6 ms instead of
  7.6 ms for 64 queries until `head_dim / 32` and the heads per
  threadgroup became `#define`s compiled per shape.

### Measured dead ends — don't retry without new evidence

- Spinning on GPU command buffers instead of blocking, during decode (`STREAMMOE_SPIN_WAIT_US`, 2026-12-28, not merged): the decode thread polled each command buffer for up to 500 or 2000 µs before `wait_until_completed`. Server, a3b 4-bit, 4 GiB, M3 Pro, 5 rotated rounds per arm, idle and under 2 × `yes`: no gain (median paired gain −2.3% / +0.5% idle, +2.0% / +0.4% under load; no arm faster in every round), answers identical. The spinning took 22 / 33 ms per token and package power went 3.66 → 4.13 / 4.38 W idle (powermetrics during the prompts). P-cluster clocks were ~3.7 GHz in every arm, spin or not, while the GPU ran at ~600 MHz with 94% active residency. So this test gave no sign that the CPU clock drops in decode. Not tried on the Studio or the M4 mini: the M3 Pro already failed the accept rule (faster in every paired round, ≥ 5% at 4 GiB). The GPU clock, on the M3 Pro only: a light GPU load (`gpu_canary --load`, 5 interleaved rounds, 2026-12-28) raised the median GPU clock 672 → 802 MHz and cut the non-I/O time 44.0 → 37.3 ms per token, the total by a paired median of −5.8 ms (−7%), 5 of 5 rounds; consistent with a low GPU clock costing time on the M3 Pro, not proven. It does not explain the gap to MLX on the M4 Max Studio (2026-12-29, 20 GiB cap, every expert in RAM, 1500-token answers): ours ran 80% of decode at the top 1578 MHz (median 1466) against MLX's 100%, yet decoded 39.3 tok/s to MLX's 114.4, with 10.0 W of GPU power to MLX's 18.1 W at the same 100% active residency, so the GPU is clocked up but not kept busy; the light GPU load gave 0–3% there (4–20 GiB, 5 pairs each). Future work: measure the GPU's busy time per token (command buffer GPU start / end) against the token's time, to tell gaps between command buffers from slow kernels.

- Committing the shared expert's FFN in its own command buffer behind the router's, so the CPU waits only for the router logits and the disk reads start earlier (`STREAMMOE_SHARED_LATE`, 2026-12-27, not merged): greedy output identical (`verify_bench` token checksums, 3 prompts × 64 tokens, 3-bit and 4-bit). a3b at a 4 GiB cap, alternating arms, 3 prompts × 2 runs × 2 rounds: 4-bit 131.9 → 132.0 ms/token (the non-I/O time fell 75.4 → 70.6 ms, the I/O wait grew 56.5 → 61.5); packed 3-bit 101.6 → 98.7 in one set, 101.3 → 101.5 in a repeat. The reads start earlier but finish no sooner: the disk sets the pace.

- Nemotron-H attention kernel shapes (2026-12-27, `attn_tests::nh_attn_bench`, M3 Pro, one layer): two 8-row tiles a simdgroup sharing each K / V fragment are twice slower than one (registers spill: 13.3 vs 6.5 s for 4,096 tokens at 128K, unstaged); `nh_attn_tg` with 4 or 16 simdgroups a threadgroup, or only room for 16, is slower than 8 (4.0 / 3.3 / 2.9 vs 2.8 s): more threadgroup memory, fewer threadgroups resident. Q held in registers lost to Q read from the cache (1.3× vs 1.5× the old kernel at 128K, unstaged).
- Nemotron-H read ahead wider or earlier (2026-12-26, setup of the
  read-ahead entry above, 4 GiB, fact / code / summary): 3 ahead
  9.19 / 9.83 / 8.86 and 4 ahead 9.08–9.12 / 9.29–9.36 / 8.99–9.00
  tok/s, no better than 2 (9.42 / 10.09 / 9.38) while reading 40–90
  MiB more per token; 6 ahead 5.45 / 9.32 / 7.74 (190 MiB wasted per
  token). At 6 GiB 3 and 4 ahead are within noise of 2. Starting the
  reads right after the layer's routing, alongside its own misses
  instead of after them: 7.51 / 7.97 / 7.32 at 4 ahead (off: 7.40–7.77
  / 8.20–8.23 / 7.05–7.47) — they delay the misses on the critical
  path, as on a3b.

- A chunked (SSD) Mamba-2 scan for Nemotron-H prefill: the token-by-
  token scan is not what makes prefill slow. `STREAMMOE_NH_STAGE_SPLIT=1`
  with `STREAMMOE_GPU_TIMING`, 1,058 tokens at 5 GiB (27.1 s): the scan
  0.27 s (1%), the conv 0.01 s, the Mamba projections 0.54 s,
  attention 0.12 s, the routed experts 9.3 s of GPU and their reads
  16.0 s. The host chunked form stays within 3e-7 of the step form
  over 4,096 tokens (`mamba::tests::step_matches_chunked_long`), so
  MLX's chunked prefill and the engine agree at length too.

- Predicting the next experts from a moving router score or recency:
  ties the previous-token guess (±1 pt) or loses.
- Topping up the previous-token prefetch from its weaker picks (read
  the first N of its picks not in the hot tier): on Flash-Next 26% of
  those reads were used and decode fell 1.01 → 0.42 tok/s. A
  transition table learned online over 47 tokens: 10% / 33% precision
  (Qwen3-Next / Flash-Next) at 4 reads per layer, vs 45% / 69% for the
  cross guess. Boosting the previous token's picks inside the cross
  ranking: lower precision on both.
- On the shared host, within noise (2026-11-07, Qwen3-Next and
  Flash-Next at 6 GiB): a thread pool of the prefetch's own
  (`STREAMMOE_PREFETCH_THREADS`) and issuing the qwen3_5_moe path's
  cross prefetch right after the expert dispatch
  (`STREAMMOE_CROSS_EARLY=1`); both stay opt-in.
- LRU or short-retention hot tiers: LFU wins.
- A 64-slot recent-read window: 0 hits in the engine (~145 slot fills
  per token).
- Re-laying-out experts on disk for coalesced reads: no gain (the SSD
  is flat once ≥ 4 reads are in flight).
- A multi-column qmv for decode with T tokens (one weight read for
  T ≤ 4 inputs, bit-exact to qmv with `clang fp reassociate(off)` on
  both): 1.15–1.9× at T=4 in a warm microbench, no gain inside
  `eval_tokens` / `eval_requests` (attention GPU 63 / 100 / 96 ms at
  T=2/3/4 vs 52 / 71 / 95 per-token; parallel decoding 1.18–1.25× either
  way). In decode's slow GPU state the per-token arithmetic, not the
  weight reads, sets the cost. `fp contract(off)` on top made T=2/3
  3× slower.
- More from §8 of the plan: soft page-cache allowance, growing the hot
  tier when idle, lazily committed KV, LZ4 / LZFSE compression,
  per-expert files, all-2-bit experts.
- Warm-starting the chat from a routing profile at small caps: at
  4 GiB the tier holds 637 experts and each token routes 320, so the
  tier turns over within the first tokens of any prompt and seeded and
  cold launches measure the same. May help at caps where the tier holds
  a large share of the model — unmeasured.
- Skipping low-weight experts to save reads: a3b's gate weights are
  flat — the top 6 of 8 carry 84% of the weight and only 1.4% of picks
  are under 5% — so dropping picks costs real quality.
- Splitting each expert read into 2–8 pieces for more reads in flight:
  slower (4 experts: 1.76 ms whole, 1.92 ms in 4 pieces).
- Larger or sequential reads: one `pread` of n adjacent experts is only
  5–8% faster than n random ones (8 experts: 3.14 vs 3.39 ms) — a
  1.77 MB expert is already a large block. Worth it only bundled with
  a co-activation file layout, and decode reads ~1.5 misses per layer.
- GPU SDPA for full-attention decode under a cap
  (`STREAMMOE_DECODE_SDPA=gpu`; pread mode defaults to the CPU SDPA
  once `kv_len` ≥ 32): a3b chat at a 4 GiB cap, n_ctx 4096, F32 KV,
  cpu vs gpu, mean of 2 alternating rounds, 2026-10-28 — packed 3-bit
  11.53 / 8.51 / 10.27 → 11.62 / 8.76 / 9.95 tok/s, 4-bit 9.19 / 7.30 /
  8.85 → 9.72 / 7.08 / 9.21 (−3 to +6% per prompt, mean +1%, run-to-run
  spread ±5%); greedy output identical, peak 3.60–3.65 GiB either way.
  At these context lengths (≤ ~200 rows) the CPU SDPA is a sliver of
  the token, and the GPU path still needs CMD1's round trip for the
  host-side norms, RoPE and KV append. Default left as is. Longer
  contexts, 2026-12-29: M4 Max Studio, a3b 4-bit at a 20 GiB cap (100%
  hot hits, so no disk reads hide the difference), cpu vs gpu, 3 pairs
  each — short answers median −0.4%, 1500-token answers (up to ~1,550
  rows) median −0.8%, answers identical. Switching paths gives no gain
  up to ~1,500 rows because both kernels are slow, not because
  attention is cheap: a Studio trace (same setup) has the CPU SDPA
  gap `full_attn.cmd1` → `cmd2_3` grow 2.04 → 8.35 ms/token from
  tokens 0–100 to 1,200–1,500, and the GPU SDPA's `cmd2_3` 1.21 →
  7.49 ms, about 4.9 ms per 1,000 rows over the 10 full-attention
  layers (5.6 at 8K / 32K context at 4 GiB). That growth is what
  makes long answers slow; the fix is a faster kernel, not the other
  path (done for the CPU path on 2026-12-30, see
  [Fixed, Speed](#speed)).
- One serial compute encoder per command buffer instead of one per
  dispatch (~1000 small dispatches per decode token, same kernels and
  order, so bit-identical): 0.398 vs 0.404 ms per 15-matvec layer
  command buffer in a microbench with or without 1 ms CPU gaps, and
  flat end to end — a3b chat at a 4 GiB cap, separate vs merged, mean
  of 2 alternating rounds: packed 3-bit 11.25 / 8.33 / 10.14 → 11.45 /
  8.77 / 10.04 tok/s, 4-bit 9.50 / 7.11 / 8.69 → 9.38 / 7.24 / 8.62
  (mean +1%, within noise); greedy output identical. Encoder
  boundaries cost nothing measurable on the M3 Pro; reverted.
- Using idle disk time during decode (a3b, 4 GiB cap, 2026-10-26; I/O
  timeline trace of 314 tokens): of ~141 ms/token the disk is idle
  ~54 ms, but ~45 ms of that is ~1.1 ms per layer while the GPU runs
  attention — too short to absorb extra reads, which then delay the
  miss reads (the critical path). Wider cross-layer prefetch: 8 guesses
  within noise, 10 / 12 / 16 slower (up to 258 ms/token); misses fall
  54 → 14 but total bytes grow faster. Guessing two layers ahead:
  top-8 overlap 5.75/8 vs 6.37/8 one ahead — weaker. I/O threads at
  user-interactive QoS and `io_threads` 12: no effect. Guessing layer 0
  from the token embedding cuts its misses 6.57 → 4.49 per token but is
  within noise end to end. Decode is bandwidth-bound: read fewer bytes.
- Overlapping prefill staging with GPU work: staging already reads only
  the routed experts at the SSD's peak (~4.6 GB/s); GPU time between
  stages is ~0.33 s per short prefill, so the ceiling is −23% time to
  first word with perfect guesses, realistically −10–15%, for staging
  slots the GPU may still be reading. (Overlapping within a layer —
  no guesses — reached −14–15%: see `prefill_overlap_groups` under
  Fixed > Speed.)
- All-2-bit experts, re-measured on a3b (2026-10-26): experts rounded
  to 4 levels (`tools/requant_experts.py`, kept in the 4-bit layout) vs
  the 4-bit model on 314 teacher-forced tokens and 10 scored tasks
  (`tools/chat/src/bin/quality.rs`): KL 0.29, top-1 agreement 82%,
  perplexity 1.15 → 1.64; broke a tool call (no opening `<tool_call>`),
  17 × 23 = 39, a JSON array of objects came back as flat strings, and
  `is_prime` returned True for every n ≤ 7. 3-bit (8 levels) held up:
  KL 0.048, top-1 93%, perplexity 1.21, all 10 tasks right — now the
  packed 3-bit format (see Fixed > Speed).

- Mixed precision, 4-bit hot tier with 3-bit streamed misses
  (2026-11-05; not merged — the code, an opt-in
  `OpenConfig::stream_experts_dir`, is on branch
  `worktree-agent-a6ebbf4ee6e62a7bd`, commits `bb9c1dc`, `4e6185a`):
  a decode miss
  the hot tier would admit is read at 4-bit, any other from
  `root-3bit` and run with the 3-bit kernel; prefill stays 4-bit.
  Quality sits between the two (a3b, 4 GiB cap, 353 teacher-forced
  tokens + 10 tasks vs 4-bit): KL 0.010 / top-1 97.5% / ppl 2.978 vs
  3-bit's 0.044 / 92.4% / 3.005 (4-bit ppl 2.966), 10/10 tasks for
  all three. But it is slower than 4-bit: chat (3 prompts × 120
  tokens, n_ctx 4096, F32 KV, 2 runs) 4 GiB: 4-bit 12.1 tok/s, 3-bit
  12.5, mixed 11.6; 6 GiB: 15.6 / 16.6 / 14.8. Every admission still
  costs a 4-bit read (at 6 GiB 34 of 80 reads per token are), so disk
  bytes per token fall only 216 → 192 MiB at 4 GiB and not at all at
  6 GiB (117), while the tier admits a little less (hits 66 → 64%,
  82 → 80%) and mixed reads more experts per token (128 → 138,
  69 → 80). All-3-bit stays the faster choice; mixed only buys
  quality back at a speed cost below 4-bit.

- Longer hot-tier decay on the 397B (2026-11-05, 9 GiB cap, 305
  slots): `STREAMMOE_HOT_DECAY` 16k / 64k / 256k ran 0.5 / 0.5 /
  0.4–0.5 tok/s against 0.5–0.6 at the default 4096. A replay of a
  192-token trace agrees: hits 25.5% at 4096, 21.2% at 16k, 15.3% at
  256k (2048 ties 4096); LRU 0%, best fixed set 17.2%, Belady's optimum
  44.7%. The default is at the top of the curve. See
  [`design-notes.md`](design-notes.md#hot-tier-lfu-with-decay).
- A probation segment for experts a prompt drags in (SLRU / 2Q: LRU
  probation, promoted on the first decode hit; branch
  `worktree-agent-ad49b03d6621548f5`): in the lent slots it can't work,
  since those are emptied at every prefill; with its own slots it costs
  4–6 points of hits. Counting prefill picks once per expert per chunk
  (`STREAMMOE_HOT_PREFILL=once`) gains 1–3 points on long prompts, a
  wash on chat; not merged.
- Prompt-lookup speculative decoding (`--spec`) on the 397B in chat
  (2026-11-05): 0.52 vs 0.54 tok/s. Guesses rarely match on normal
  chat, and the check-pass buffers (0.74 GiB) shrink the hot tier
  2.01 → 1.27 GiB.
