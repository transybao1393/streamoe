# Technical details

How streamoe works, what state each part is in, and every measurement
behind the claims in the [README](../README.md): speed per model and
cap, the comparisons with MLX and llama.cpp, quality of packed 3-bit
experts, and predictions for bigger caps. Installation and usage are
in the README.

- [Direction](#direction)
- [Architecture — AEGIS](#architecture--aegis)
- [Status](#status)
- [Models](#models)
  - [Qwen3.6-35B-A3B on a small Mac](#running-qwen36-35b-a3b-on-a-small-mac)
  - [Qwen3.5-397B-A17B in 9 GiB](#running-qwen35-397b-a17b-in-9-gib)
  - [Qwen3.8-Flash-Next in 6 GiB](#running-qwen38-flash-next-in-6-gib)
  - [Qwen3-Next-80B-A3B in 6 GiB](#running-qwen3-next-80b-a3b-in-6-gib)
  - [Qwen3-Coder-Next in 4–6 GiB](#running-qwen3-coder-next-in-46-gib)
  - [Qwen4-35B-A3B in 4–6 GiB](#running-qwen4-35b-a3b-in-46-gib)
- [Roadmap](#roadmap)

More depth: [`architecture.md`](architecture.md) (the memory plan, hot
tier, timeline), [`benchmarks.md`](benchmarks.md) (per-prompt numbers,
test setup, the tok/s simulator), [`status.md`](status.md) (how each
part is tested), [`design-notes.md`](design-notes.md) and
[`known-issues.md`](known-issues.md) (open bugs, traps, dead ends).

## Direction

Inference engines usually ask *"how much memory does this model need?"*
streamoe asks instead: *"here is the memory you may use — make the
model fit, and make it fast."*

- **Memory is a contract, not an estimate.** Weights, KV, scratch,
  checkpoints, driver overhead, the vision encoder — and the page
  cache the engine would otherwise cause — are planned and touched at
  open. If the plan does not fit, `open` fails before anything else on
  the machine is affected.
- **Disk is a tier, not a fallback.** `F_NOCACHE` streaming, a hot
  tier and speculative prefetch let a model 4–6× larger than its
  budget decode at 8–14 tokens per second.
- **Speculation never changes the math.** Guesses only decide *what to
  read early*; routing uses the model's own logits, and output is
  identical across caps.
- **Every claim is measured.** Correctness is checked against MLX and
  transformers, CPU against Metal, batched against per-token; ideas
  that did not pay off are written down in
  [`docs/known-issues.md`](known-issues.md).

This repository is the single-node engine (one Mac runs every layer).
Splitting a model across several Macs lives in a separate repository
built on this engine's `layer_range` / `eval_stage` API.

## Architecture — AEGIS

An aegis is a shield. The memory cap is its rim: nothing inside
crosses it, nothing outside it is disturbed, and everything inside
works to run a model several times larger than the shield — fast.

| | Principle | What does it |
| --- | --- | --- |
| **A** · Adaptive | Fit the work to the cap and to what the model is doing right now | cross-layer expert guesses, per-slot prefetch waits, a hot tier that forgets old topics in ~13 tokens, lending idle buffers |
| **E** · Expert | Make every routed expert cheap to read and to run | packed 3-bit experts (−22% bytes), fused gather kernels, `qmv` for single-token matvecs |
| **G** · Guarded | Memory is a contract, not an estimate | the budget plan at open (`OverBudget` before anything is touched), `F_NOCACHE`, vision and KV inside the plan |
| **I** · In-memory | Bytes already in RAM do as much work as they can | the hot tier (zero-copy bind), the slot ring, compact KV (F16, Turbo4/3), prefill buffers lent to decode |
| **S** · Streaming | Disk is a tier, and its time is measured | parallel `F_NOCACHE` pread overlapped with GPU work, I/O and GPU timelines |

<p align="center">
  <img src="media/aegis-dataflow.svg" width="100%"
       alt="AEGIS data flow, left to right: the application sends a prompt to Ctx and the budget plan and an image to the vision encoder; tokens then pass through attention, router, expert kernels and the LM head inside the red memory-cap rim, looping over 40 layers, and the next token returns to the application. Below, the residual and the router's picks go to the adaptive guesser, which prefetches into the slot ring; the slot ring and the hot tier bind experts to the kernels; non-expert weights and the KV cache and linear-attention state feed attention. Outside the rim, the SSD streams missed and prefetched experts into the slot ring and the vision weights into the encoder, all with F_NOCACHE reads.">
</p>

Each decode step: attention reads the always-resident weights and the
KV cache; the router picks 8 of 256 experts; hot experts bind straight
from RAM while the rest stream from the SSD into a slot ring, and the
next layer's experts are guessed and prefetched meanwhile. The memory
plan, the hot tier, packed 3-bit experts, vision and the per-layer
timeline are explained in [`docs/architecture.md`](architecture.md).

## Status

**Beta** — `0.2.0-beta.4`, based on moeflux `0.1.0-pre.4`. APIs may
still change before 0.2.0; changes are listed in
[`CHANGELOG.md`](../CHANGELOG.md).

| Area | State |
| --- | --- |
| Memory cap, `F_NOCACHE` streaming, hot tier, prefetch | Implemented, tested on Qwen3.6-35B-A3B under a 4 GiB cap |
| Layer-range execution, per-request state, snapshots | Implemented, tested |
| KV formats (F32, F16, Turbo4/3), decode attention threads | Implemented, tested |
| Vision for Qwen3.5 / 3.6 | Implemented; matches transformers (cosine 1.000000) |
| Packed 3-bit experts | Implemented; KL 0.048 vs 4-bit, 10/10 scored tasks |
| Several tokens per pass (parallel requests, speculative checks) | Implemented; 1.3× throughput with 4 requests |
| Models | Qwen3.6-35B-A3B tested; Qwen3.5-397B-A17B runs in 9 GiB (0.53 tok/s, [below](#running-qwen35-397b-a17b-in-9-gib)); Qwen3.8-Flash-Next runs in 6 GiB (1.41 tok/s; 1.55 with packed 3-bit experts, [below](#running-qwen38-flash-next-in-6-gib)); Qwen3-Next-80B-A3B runs in 6 GiB (4.6 tok/s; 6.3 with packed 3-bit experts, [below](#running-qwen3-next-80b-a3b-in-6-gib)); Qwen3-Coder-Next runs in 6 GiB (5.9 tok/s; 8.7 with packed 3-bit experts, [below](#running-qwen3-coder-next-in-46-gib)); Qwen4-35B-A3B runs in 4–6 GiB (4.9–6.6 tok/s, experimental, [below](#running-qwen4-35b-a3b-in-46-gib)); NVIDIA-Nemotron-3-Nano-30B-A3B runs in 4–6 GiB (8.5–10.8 tok/s, experimental, [below](#running-nemotron-3-nano-30b-a3b-in-46-gib)); Cogito-V2, OLMoE-1B-7B variants build |
| Router policy, per-expert precision | Planned |

The full table, how each part was tested, and the last test run are in
[`docs/status.md`](status.md); open issues and traps in
[`docs/known-issues.md`](known-issues.md). Run
`scripts/check_test_host.sh` before any tests.

### Running the model tests

With Qwen3.6-35B-A3B set up as in the [README](../README.md#get-a-model),
point the tests at it:

```bash
export STREAMMOE_SMOKE_ARTIFACTS=$M/artifacts STREAMMOE_SMOKE_ROOT=$M/root STREAMMOE_SMOKE_MLX=$M/mlx-4bit
cargo test --release -p streammoe --features model-qwen3-6-35b-a3b --test <suite> -- --include-ignored --test-threads=1
```

`tests/mrope.rs` (multimodal positions) runs the model under a 3 GiB
cap. `tests/vision.rs` checks the vision encoder against reference
embeddings from transformers: set `STREAMMOE_VISION_DIR=$M/artifacts`
and `STREAMMOE_VISION_REF` to a folder of `<name>.rgb` (resized RGB
bytes), `<name>.emb` (f32 rows) and `meta.json` (`{name: {h, w}}`).

The a3b oracle suites open the model *without* a cap and need ≥ 8 GiB
reclaimable; `check_test_host.sh` says whether this host qualifies. On
a smaller host set `STREAMMOE_TEST_CAP_GIB=4` and run one test binary
at a time; the exceptions and traps are in
[`known-issues.md`](known-issues.md).

## Models

Every table has its own setup line, so numbers are comparable within
a table, not across tables.

### Running Qwen3.6-35B-A3B on a small Mac

**Qwen3.6-35B-A3B**: 3B active of 35B, 19 GiB on disk, runs in 3–6 GiB: **8.3–12.8 tok/s** with 4-bit experts, **9.4–14.2** with packed 3-bit; speed, costs, setup and the chat page

The model is 19 GiB at 4-bit. Under a cap streamoe keeps only the
hottest experts in RAM and streams the rest from the SSD, so it runs in
3–6 GiB.

#### Speed

*Standard setup: M3 Pro (18 GB RAM, shared with other apps), n_ctx
4096, F32 KV, greedy, three chat prompts, mean of 2 runs, 2026-10-28
build ([details](benchmarks.md#test-setup)).* Decode tok/s, with
the 2026-10-26 build's figure for comparison:

| Cap | 4-bit experts | Packed 3-bit experts | Peak memory |
| --- | --- | --- | --- |
| 3 GiB | **8.3** (was 6.5) | **9.4** (was 7.5) | 2.6 GiB |
| 4 GiB | **10.2** (was 7.4) | **11.4** (was 8.1) | 3.6 GiB |
| 5 GiB | **11.5** (was 7.9) | **13.1** (was 8.6) | 4.6 GiB |
| 6 GiB | **12.8** (was 8.3) | **14.2** (was 9.2) | 5.6 GiB |

- Output is identical across caps; with 4-bit experts it matches the
  MLX reference. Packed 3-bit is 11–14% faster for a small quality
  cost (KL 0.048, same top token 93% of the time).
- The gain over 2026-10-26 comes from the hot tier: forgetting old
  topics in ~13 tokens (+20%) and borrowing idle prefill memory
  (+16%).
- **Against MLX** on the same Mac, same 4-bit files and prompt: MLX
  needs 18.6 GB for the model (more than this 18 GB Mac can spare with
  other apps open), filled 15.5 of 16 GB of swap and produced about
  3 tokens in 10 minutes before it was stopped; streamoe decodes the
  same prompt at 10.7 tok/s in 3.6 GiB
  ([details](benchmarks.md#compared-with-mlx)).
- **Against llama.cpp** with mmap, same Mac: at equal memory (8 GiB)
  streamoe is 79% faster (14.1 vs 7.9 tok/s); llama.cpp holds about
  10.5 GiB of the model file in page cache in every setting, and only
  matches streamoe's 3 GiB cap
  ([below](#against-llamacpp-mmap)).
- Per-prompt numbers, what each feature is worth, multi-token passes
  and where a token's time goes: [`docs/benchmarks.md`](benchmarks.md).

##### From an external SSD

*Setup: standard, except: model on a Kingston NV3 500 GB (QLC) in a
USB4 enclosure (2.3–2.6 GB/s uncached reads), 4-bit experts, caps 7
and 9 GiB run alternately back to back (7, 9, 7, 9), 2026-10-30, same
engine build.* Decode tok/s over all three prompts, with each run in
brackets:

| Cap | tok/s, all | Hot-tier hits | Expert reads from disk / token | Disk wait / token | Peak memory |
| --- | --- | --- | --- | --- | --- |
| 7 GiB | **10.2** (10.6, 9.9) | 85% | 24 | 40 ms | 6.6 GiB |
| 9 GiB | **11.2** (11.7, 10.7) | 90% | 18 | 31 ms | 8.7 GiB |

- The 2 GiB larger cap is worth ~10%. The GPU's work per token is the
  same at both caps (~39 ms in the Metal timeline); the larger hot tier
  saves ~6 expert reads per token, so the GPU waits less for the drive.
- Compare caps within this table, not with the one above. On the same
  day a 7 GiB run from the internal SSD gave 9.5 tok/s with half the
  disk wait (20 ms per token for about as many reads, 25), so that day's
  differences outside the disk were larger than the external drive's
  cost.
- Per-prompt numbers: [`docs/benchmarks.md`](benchmarks.md#from-an-external-ssd).

##### Against llama.cpp (mmap)

*Setup: standard, internal SSD, 4-bit experts, 2026-10-30 19:22–20:13,
same engine build. llama.cpp b11988 (official macOS release) with
`unsloth/Qwen3.6-35B-A3B-GGUF` `UD-Q4_K_S` (19.46 GiB):
`llama-server -c 4096 -np 1 --reasoning off --no-warmup --no-repack
-ngl 99`, mmap on (its default), F16 KV, 5 threads. The GGUF is dropped
from the page cache before every llama.cpp run, so each starts cold.
Same three prompts, greedy, thinking off, a fresh server per run. Each
llama.cpp setting runs back to back with the streamoe cap that pins
about the same memory, plus an 8 GiB cap for about the memory
`--cpu-moe` ends up holding; mean of 2 runs (3 for `--cpu-moe`).*
tok/s per prompt (Photosynthesis / JavaScript / Hiking):

| Engine, setting | tok/s per prompt | tok/s, all (each run) | First word | Model file in page cache | Wired memory | CPU cores | Disk MiB / token |
| --- | --- | --- | --- | --- | --- | --- | --- |
| llama.cpp `--cpu-moe` | 9.5 / 5.6 / 8.6 | **7.9** (8.0, 7.9, 7.8) | 4.5–6.5 s | 10.5 GiB | +2.4 GiB | 1.8 | 38 |
| streamoe, 3 GiB cap | 8.2 / 7.0 / 8.4 | **7.9** (7.9, 7.8) | 1.4–1.7 s | 0 | 2.65 GiB peak | 0.4 | 315 |
| streamoe, 8 GiB cap | 15.1 / 12.2 / 15.0 | **14.1** (14.1, 14.1) | 1.1–1.6 s | 0 | 7.64 GiB peak | 0.7 | 78 |
| llama.cpp `--n-cpu-moe 36` | 9.5 / 5.7 / 8.8 | **8.0** (8.2, 7.8) | 4.7–5.8 s | 10.6 GiB | +4.6 GiB | 1.7 | 38 |
| streamoe, 4 GiB cap | 10.3 / 8.5 / 10.7 | **9.8** (9.7, 10.0) | 1.4–1.7 s | 0 | 3.65 GiB peak | 0.5 | 212 |
| llama.cpp `--n-cpu-moe 34` | 9.8 / 5.7 / 8.8 | **8.1** (8.2, 8.0) | 4.9–5.4 s | 10.5 GiB | +5.3 GiB | 1.6 | 39 |
| streamoe, 5 GiB cap | 12.1 / 9.4 / 12.3 | **11.3** (11.4, 11.2) | 1.3–1.6 s | 0 | 4.62 GiB peak | 0.6 | 154 |
| llama.cpp `--n-cpu-moe 32` | 9.2 / 5.3 / 8.4 | **7.6** (7.7, 7.5) | 4.8–6.8 s | 10.4 GiB | +6.0 GiB | 1.5 | 43 |
| streamoe, 6 GiB cap | 13.6 / 10.7 / 13.2 | **12.5** (12.7, 12.3) | 1.3–1.5 s | 0 | 5.62 GiB peak | 0.6 | 116 |
| llama.cpp, all on GPU (no expert override) | — | **no token**: stopped after 37 s with under 1 GiB of host memory free | — | 10.4 GiB | — | — | — |

- **At equal memory streamoe is 79% faster**: at an 8 GiB cap it
  decodes 14.1 tok/s in 7.64 GiB, while llama.cpp `--cpu-moe` decodes
  7.9 holding 10.5 GiB of the model file in page cache plus 2.4 GiB
  wired. At a 3 GiB cap the two are level (7.9 tok/s), with streamoe in
  a quarter of the memory.
- **Against each matching setting** streamoe is level at 3 GiB and
  23%, 39% and 64% faster at 4, 5 and 6 GiB, with no page cache,
  a quarter to under half the CPU, and a first word 3–5× sooner.
- **llama.cpp's memory is set by the machine, not the flag**: in every
  setting its page cache grew until about 10.5 GiB of the 19.5 GiB file
  was in RAM, whatever was free; `--n-cpu-moe` only moves more of it
  into wired memory (the GPU-side weights are mapped from the same
  file, so the two columns overlap). Its speed stays at 7.6–8.1 tok/s.
- **llama.cpp reads 2–8× less from disk per token**: its 10.5 GiB
  page cache keeps experts that streamoe, with `F_NOCACHE` and a hot
  tier inside the cap, reads again. With 8 GiB, streamoe still reads
  twice as much per token (78 vs 38 MiB) and is still faster.
- **All on the GPU, llama.cpp never produced a token**: its 19.5 GiB of
  weights don't fit, so macOS keeps evicting and re-reading the mapped
  file. The memory guard stopped it after 37 s, before the first
  token, with 10.4 GiB of the file already in page cache.
- **The streamoe rows read 2–5% below the Speed table above** at the
  same cap (4 GiB: 9.8 here, 10.2 there). Same engine build and
  settings; the Speed table was measured on 2026-10-28 and these rows
  on 2026-10-30, so the gap is the host on different days. Compare
  rows within each table.
- `--no-warmup` and `--no-repack` keep llama.cpp a true mmap run: its
  warm-up activates every expert and pulls most of the file into
  memory, and repacking copies the CPU-side experts into private
  memory. Without them both first attempts pushed this host into swap.
- How it was measured, every second during each run: model file in page
  cache is the GGUF's resident size from `mincore` (exact; the file is
  evicted with `msync(MS_INVALIDATE)` before each llama.cpp run, no
  `sudo` needed); wired memory is the rise in wired pages for llama.cpp
  and the engine's own peak for streamoe; disk MiB / token is internal
  SSD traffic during decode (first token to last) divided by the
  tokens decoded, for both engines. Answers are not compared token by
  token: the quantizations differ.

#### What it costs

| Resource | Cost |
| --- | --- |
| Disk | ~38 GiB: the 19 GiB download plus 19 GiB converted (the download can be deleted afterwards); packed 3-bit experts add 13.1 GiB |
| RAM | Whatever you cap it at, from ~3 GiB up |
| Page cache | None from expert reads (`F_NOCACHE`) |
| CPU | ~0.6 cores while decoding; the GPU does the rest |

#### Setup and the chat page

Download, conversion and the run commands are in the [README](../README.md#get-a-model).


### Running Qwen3.5-397B-A17B in 9 GiB

**Qwen3.5-397B-A17B**: 17B active of 397B, 208 GiB on disk, runs in 9 GiB from an external SSD: **0.53 tok/s** (2026-11-05)

Qwen3.5-397B-A17B has 397 billion parameters (17 billion active per
token). At 4-bit it is **208 GiB** on disk: 203 GiB of experts (60
layers × 512 experts, 6.75 MiB each) plus 5.1 GiB of weights that stay
in RAM. Under a **9 GiB cap** streamoe runs it from an external SSD,
with a peak of 8.63 GiB, about 1/24 of the model's size. Until prefill
staged a layer's experts in bounded groups (64 at a time instead of
all 512), it could not open below 10.5 GiB.

*Setup: standard, except: model on a Kingston NV3 500 GB (QLC) in a
USB4 enclosure, 4-bit experts, 9 GiB cap, one run, 2026-11-05, build
`e15b79b`.* Open-time plan: 9.00 GiB, of which the always-resident
weights are 5.14 GiB and the hot tier 1.49 GiB (226 experts).

| Prompt | tok/s | First word | Prompt speed | Hot-tier hits | Expert reads from disk / token | Peak memory |
| --- | --- | --- | --- | --- | --- | --- |
| Photosynthesis | 0.55 | 24.1 s | 1.0 tok/s | 27% | 477 | 8.63 GiB |
| JavaScript | 0.50 | 22.4 s | 1.1 tok/s | 21% | 526 | 8.63 GiB |
| Hiking | 0.55 | 22.8 s | 1.1 tok/s | 26% | 479 | 8.63 GiB |
| **All** | **0.53** | | | | | |

- It works, but slowly: about 1.6 s of each ~1.9 s token is waiting
  for the drive. Each token reads ~490 experts (~3.3 GiB), counting
  demand reads and prefetches, because the hot tier holds only 226 of
  the model's 30,720 experts.
- Interactive use needs short messages with thinking off: the first
  word takes ~20 s and a prompt is processed at ~1 token per second.

With the 2026-11-05 defaults (`07c75ec`: prefill overlap and a
streamed embedding, which frees 0.53 GiB for the hot tier: 226 → 305
experts), same setup, 32 tokens per answer, identical answers:

| Setup | First word | tok/s | Hot-tier hits |
| --- | --- | --- | --- |
| Both off | 22.6 s | 0.53 | 21–24% |
| **Defaults** | **21.2 s** | **0.54** | 23–26% |
| Defaults + prefill while typing (chat page default) | 13.9–14.5 s on prompts 2–3 | 0.55 | 23–25% |
| Defaults + `--spec` | 20.4 s | 0.52 | 19–23% |

**Long prompts.** Layer-major prefill (the default since 2026-11-07;
`STREAMMOE_LAYER_MAJOR=0` turns it off) runs each layer over up to
2,048 tokens of the prompt before the next layer, so each layer's
experts are read once per window instead of once per 512-token chunk.

*Setup: M3 Pro 18 GB, model on the same external SSD, 4-bit experts,
9 GiB cap, n_ctx 4096, a 2,062-token prompt + 4 tokens, one run each,
2026-11-06, build `98a6263` (opt-in then). Same answer.*

| | First word | Prompt speed | tok/s | Hot tier | Peak memory |
| --- | --- | --- | --- | --- | --- |
| Chunk by chunk (default) | 368 s | 5.6 tok/s | 0.43 | 305 experts | 8.64 GiB |
| **Layer-major** | **135 s (2.7× sooner)** | 15.3 tok/s | 0.42 | 257 experts | 8.61 GiB |

Its 0.31 GiB window comes out of the hot tier's plan (lent back
during decode), so it pays only for prompts longer than 512 tokens.

#### With a bigger cap (predicted)

*Not measured.* This Mac has 18 GB, so caps above ~10 GiB need a
larger Mac. The prediction combines two measured things:

- **Hit rate:** a 192-token decode trace of the three standard prompts
  (600 picks per token), replayed through the engine's own LFU rule at
  each tier size. At 9 GiB the replay gives 25.5% and the engine
  measured 23–26%.
- **Time per token:** fitted to the 9 GiB runs, ~0.3 s of compute plus
  ~3.2 ms per 6.75 MiB read on the external SSD (~2.4 GB/s), counting
  ~35 wrong prefetches per token. For the internal SSD, ~5 GB/s
  measured on 6.75 MiB reads.

Everything except the hot tier stays at ~7 GiB, so the tier is the cap
minus 7 GiB, plus 124 lent prefill slots.

| Cap | Hot tier (experts) | Share of 30,720 | Hits (replay) | Reads / token | tok/s, external SSD | tok/s, internal SSD |
| --- | --- | --- | --- | --- | --- | --- |
| **9 GiB** (measured: 0.54) | 429 | 1.4% | 25.5% | 447 | 0.54 | ~0.9 |
| 12 GiB | ~880 | 2.9% | 34.9% | 390 | ~0.6 | ~1.0 |
| 16 GiB | ~1,490 | 4.9% | 42.7% | 344 | ~0.65 | ~1.1 |
| 24 GiB | ~2,700 | 8.8% | 54.0% | 276 | ~0.75 | ~1.25 |
| 32 GiB | ~3,920 | 13% | 61.0% | 234 | ~0.85 | ~1.35 |
| 48 GiB | ~6,340 | 21% | 69.2% | 185 | ~1.0 | ~1.6 |
| 80 GiB | ~11,200 | 36% | 78.5% | 129 | ~1.2 | ~1.8 |
| 120 GiB | ~17,000 | 55% | 83.8% | 97 | ~1.4 | ~2.0 |
| ~215 GiB (whole model) | 30,720 | 100% | 100% | 0 | ~3 | ~3 |

- A bigger cap helps steadily but slowly: doubling it from 16 to
  32 GiB adds ~30%. Above ~48 GiB the ~0.3 s of compute per token
  becomes the larger part.
- Above ~24 GiB these hit rates are pessimistic. In 192 tokens the
  trace touches 18,313 different experts, so no tier can score above
  ~84% on it, while a long session reuses more.
- The drive matters as much as the cap: the internal SSD at 9 GiB is
  predicted to beat the external SSD at 32 GiB. The model (208 GiB)
  doesn't fit on this Mac's internal disk.
- Packed 3-bit experts (5.3 MiB instead of 6.75) would put ~27% more
  experts in the same tier and read ~22% fewer bytes per miss. Not
  converted yet for the 397B.

Replaying the trace also shows the LFU rule is already at its best
decay setting. A perfect policy (Belady) would read 26% fewer experts
at 9 GiB; at bigger caps the gap closes (84.1% vs 83.8% at 120 GiB).
Details, plus notes on prefill, prefetch, a DGX Spark and
Qwen3.8-Flash-Next: [`docs/design-notes.md`](design-notes.md).


### Running Qwen3.8-Flash-Next in 6 GiB

**Qwen3.8-Flash-Next**: 6B active of 125B, 103 GiB on disk, runs in 6 GiB from an external SSD: **1.41 tok/s**, prompts at **22 tok/s** (first run); now **1.55 tok/s** and **34.5 tok/s** with packed 3-bit experts, layer-major prefill and the cross-layer guess (2026-11-07)

Qwen3.8-Flash-Next (`qwen4_exp`, feature `model-qwen3-8-flash-next`)
is a different design from the Qwen3.5 / 3.6 models above: 48 layers
of Gated DeltaNet and Qwen Sparse Attention (3 + 1, repeated), a
4-copy Gated Residual stream in place of layer norms, 512 experts per
layer with 10 used per token plus a shared expert, and an n-gram
embedding table read at layer 1. Its code lives in
`crates/streammoe/src/riir/model_layer/qwen3_8_flash_next/`, its
converter and Python reference in
`tools/model_layer/qwen3_8_flash_next/`.

At 4-bit it is **103.2 GiB** on disk:

| Part | Size | Where it lives |
| --- | --- | --- |
| Experts: 48 layers × 512, 2.93 MiB each (3,080,192 B stride) | 70.5 GiB | Streamed from the SSD; the hottest in the hot tier |
| n-gram embedding table (320 M rows × 160, 4-bit) | 29.8 GiB | On the SSD; ~8–16 small reads per token |
| Everything else | 2.9 GiB | In RAM (2.54 GiB with the embedding streamed) |

*Setup: standard, except: model on the same external SSD as the 397B
(Kingston NV3 500 GB, QLC, USB4 enclosure), 4-bit experts, 6 GiB cap,
greedy decoding, one run each, 2026-11-06/07, build `d8b8a0e`.*

**Answers.** "What is the capital of France? Answer in one sentence."
→ *"The capital of France is Paris."*, then it stops by itself. A
983-token text about a warehouse, "summarize in two sentences" →
*"The warehouse faces critical inefficiencies due to disorganized pick
lists that cause excessive walking, a lack of standardized packing
materials that increases courier fees, and a slow, undifferentiated
returns process that leaves items in limbo. To address these
issues…"* (cut at the 48-token limit).

| Setup (6 GiB cap) | Hot tier | Prompt speed (983 tokens) | tok/s | Peak memory |
| --- | --- | --- | --- | --- |
| Defaults (1 checkpoint reserved) | 226 experts, 0.65 GiB | 22.6 tok/s (43.5 s) | 1.25 | 5.56 GiB |
| **No checkpoints** | 675 experts, 1.93 GiB | 22.2 tok/s | **1.41** | 5.58 GiB |
| No checkpoints, no prefetch | 683 experts, 1.95 GiB | 22.5 tok/s | 1.35 | 5.56 GiB |

A 24-token prompt runs at 4.0 tok/s (6.0 s): a short prompt still
reads most of each layer's experts once.

- **Prompts are limited by the drive.** Each 512-token chunk needs
  ~300 of the 512 experts per layer (14,353 of 24,576 in the first
  chunk), read in 5,846 preads averaging 7.4 MiB, 41 GiB per chunk.
  Of the chunk's 21.2 s, 18.7 s is waiting on the drive (~2.3 GB/s)
  and 2.0 s on the GPU.
- **Decode is mostly reads too.** Each token picks 480 experts
  (1.4 GiB if none were cached), and the hot tier holds 675 of the
  24,576.
- **Checkpoints cost cache.** A reserved checkpoint takes 1.28 GiB,
  which the hot tier gets back with `max_checkpoints: 0`
  (+13% tok/s).
- **Prefetch guesses badly here.** The previous token's experts are
  right for 12% of the next token's picks (2,416 of 19,714). It still
  wins slightly (1.41 vs 1.35 tok/s).
- Against the 397B on the same drive: 2.6× the tok/s in two-thirds of
  the cap, because an expert is 2.93 MiB instead of 6.75 MiB.

**Correctness.** No reference fits in this Mac's memory at full size,
so correctness is checked on tiny random-weight models with the same
structure against a pure-PyTorch port of the transformers code: every
logits row within 6.2e-5, CPU vs Metal 2.7e-6, chunked prefill vs one
token at a time 1.8e-6.

**Setup:** [README](../README.md#other-models).

**Not supported yet:** images (the vision tower was not converted;
the text model also needs M-RoPE for image positions), several chats
at once, prefill while typing (needs a checkpoint), layer ranges,
non-F32 KV caches, and `memory_seq_rm` to a middle position.

**Since the first run.** Two changes, each measured on its own
branch before they were merged together.

*Layer-major prefill (now the default; `STREAMMOE_Q38_LAYER_MAJOR=0`
turns it off). Setup: standard, except: external SSD, 4-bit, 6 GiB
cap, no checkpoints, default prefetch, 16 tokens generated, greedy,
2026-11-07, build `221779c`.* Each layer runs a whole window of the
prompt (default 4,096 tokens) before the next layer, so its experts
are read once per window instead of once per 512-token chunk:

| Prompt | Chunk by chunk | **Layer-major** | Expert reads | Output |
| --- | --- | --- | --- | --- |
| 983 tokens | 46.4 s (21.2 tok/s) | **30.5 s (32.3 tok/s)** | 85.6 → 48.9 GiB | same |
| 1,908 tokens | 105.5 s (18.1 tok/s) | **39 s (49 tok/s)** | 174.1 → 55.0 GiB | same |

*Cross-layer expert guess. Setup: standard, except: external SSD,
4-bit, 6 GiB cap, no checkpoints, the 979-token prompt, 48 tokens,
median of several runs, 2026-11-07, build `cdae4f2`.* Layer L+1's
router runs on layer L's output on the GPU and its strongest
experts not in the hot tier are read while layer L finishes: **1.46
tok/s** with 4 read ahead, vs 1.09 with prefetch off and ~1.0 with the
previous-token guess (+34%), same tokens. The first run's 1.41 tok/s
was on a quieter host; this table's runs are comparable to each other
only.

**Packed 3-bit experts.** Requantized from the 4-bit experts one
layer at a time (`tools/model_layer/qwen3_8_flash_next/README.md`;
38 min on the external SSD): 2.34 MiB per expert instead of 2.93,
56.25 GiB in `root-3bit/`, 20% smaller rather than the 35B's 22%
because the group-32 scales and biases don't shrink. The n-gram table
is hard-linked into `root-3bit/`, so it costs no space.

*Setup: standard, except: external SSD, 6 GiB cap, no checkpoints,
layer-major prefill, cross-layer guess with 4 read ahead, the
983-token prompt, 48 tokens, one run each, 4-bit and 3-bit back to
back, 2026-11-07, main at `1d364ea`.*

| Experts | Hot tier | Prompt speed | tok/s | Peak memory |
| --- | --- | --- | --- | --- |
| 4-bit | 593 experts, 1.70 GiB | 30.4 tok/s (32.3 s) | 1.25 | 5.96 GiB |
| **Packed 3-bit** | 762 experts, 1.74 GiB | **34.5 tok/s (28.5 s)** | **1.55 (+23%)** | 5.96 GiB |

Quality against 4-bit (`tools/chat` `quality`, the same 4 forced
texts and 6 scored tasks as the Qwen3-Next check, 6 GiB cap):

| | 4-bit | Packed 3-bit |
| --- | --- | --- |
| Scored tasks | 6/6 | 6/6 |
| Perplexity on the forced texts | 2.70 | 2.66 |
| KL vs 4-bit / same top token | — | 0.025 / 94% |

Half the KL of the 35B's and Qwen3-Next's 3-bit (0.048). The gain is
smaller than Qwen3-Next's (+71%): fewer bytes are saved per expert and
the tier grows by 29%, not 37%.

**Next:** images and MTP speculative decoding.


### Running Qwen3-Next-80B-A3B in 6 GiB

**Qwen3-Next-80B-A3B**: 3B active of 80B, 42 GiB on disk, runs in 6 GiB from an external SSD: **4.6 tok/s**, prompts at **46 tok/s**; with packed 3-bit experts **6.3 tok/s** in 6 GiB and **8.5 tok/s** in 9 GiB, the fastest large model on this Mac (2026-11-07)

Qwen3-Next-80B-A3B (`qwen3_next`, feature `model-qwen3-next-80b-a3b`)
is the model the Qwen3.5 / 3.6 family grew out of: 48 layers of Gated
DeltaNet and gated full attention (3 + 1, repeated), 512 experts per
layer with 10 used per token plus a sigmoid-gated shared expert. Its
math is the same as the 35B-A3B's, so it runs on the engine's original
code path with its own shape constants and no engine changes. Only the
checkpoint layout differs: the converter
(`tools/model_layer/qwen3_next/`) splits the fused `in_proj_qkvz` /
`in_proj_ba` projections, which are grouped per key head, into the
layout the engine reads.

At 4-bit it is **41.8 GiB** on disk:

| Part | Size | Where it lives |
| --- | --- | --- |
| Experts: 48 layers × 512, 1.69 MiB each (same as the 35B-A3B) | 40.5 GiB | Streamed from the SSD; the hottest in the hot tier |
| Everything else | 1.26 GiB | In RAM (1.10 GiB with the embedding streamed) |
| Optional packed 3-bit experts: 1.31 MiB each | 31.5 GiB more | `root-3bit/`, read instead of `root/` |

*Setup: standard, except: model on the same external SSD as the 397B
(Kingston NV3 500 GB, QLC, USB4 enclosure), 4-bit experts, 6 GiB cap,
no checkpoints, greedy decoding, one run each, 2026-11-07, build
`4ff0303` (merged in `d5ffbfa`).* Open-time plan: 6.00 GiB, of
which the resident weights are 1.10 GiB, prefill staging 0.84 GiB and
the hot tier 2.87 GiB (1,743 experts, 7.1% of 24,576).

**Answers.** "What is the capital of France? Answer in one sentence."
→ *"The capital of France is Paris."*, then it stops by itself. The
same 979-token warehouse text as the Flash-Next run, "summarize in two
sentences" → *"Our warehouse faces chronic inefficiencies in order
fulfillment, including inefficient pick routing, mismatched packaging,
delayed returns processing, and inventory inaccuracies—exacerbated by
seasonal spikes and fragmented systems across sales channels. Despite
a successful past pilot of zone…"* (cut at the 48-token limit).

| Prompt | Prompt speed | tok/s | Peak memory |
| --- | --- | --- | --- |
| 20 tokens ("capital of France") | 5.8 tok/s (3.4 s) | 4.1 (7 tokens, 0.23–0.38 s each) | 5.60 GiB |
| **979 tokens (summary)** | **46.2 tok/s (21.2 s)** | **4.64** (46 tokens) | 5.61 GiB |

Against the other large models on the same drive:

| | Qwen3-Next-80B-A3B | Qwen3.8-Flash-Next | Qwen3.5-397B-A17B |
| --- | --- | --- | --- |
| Active / total | 3B / 80B | 6B / 125B | 17B / 397B |
| Expert size | 1.69 MiB | 2.93 MiB | 6.75 MiB |
| Cap | 6 GiB | 6 GiB | 9 GiB |
| Hot tier | 1,743 experts | 675 | 305 |
| tok/s | **4.64** | 1.41 | 0.54 |
| Long-prompt speed | **46 tok/s** (3-bit, 2,000 tokens: 118) | 22 tok/s | 15.3 tok/s (5.6 chunk by chunk) |

- **Small experts are why it's fast.** Each token reads at most 480
  experts of 1.69 MiB, 58% of Flash-Next's bytes, and the same
  cap holds 2.6× as many of them.
- **Prefetch: the cross-layer guess pays, the previous-token one
  doesn't.** The previous token's experts were right for 1.6% of
  reads ahead. The cross-layer guess (layer L+1's router run on layer
  L's output) picks 85% of the router's top 10; since it reads its
  strongest experts not already in the hot tier and its gate runs
  vectorized, decode at 6 GiB is 6.23 vs 4.77 tok/s with prefetch off
  (3-bit, +31%) and 4.44 vs 3.96 (4-bit, +12%), same output; 4 reads
  ahead beat 6 ([notes](design-notes.md)). The chat page reads 4
  ahead for this model.
- The conversion took 15 min (912 s) for 9 shards, every tensor read
  back and hash-checked.

**Packed 3-bit experts and bigger caps.** Requantized from the 4-bit
experts with `tools/requant_experts.py` and packed with
`tools/pack_experts.py`, the same as the 35B-A3B (21 min on the SSD;
steps in `tools/model_layer/qwen3_next/README.md`). The shapes match
the 35B-A3B's, so the tools and the engine need no changes.

*Setup: as above, except: prefetch off, Safari open, 4-bit and 3-bit
measured in the same session, 2026-11-07, build `4ff0303`.* This
session's 4-bit numbers are lower than the first run's (3.70 vs 4.64
tok/s at 6 GiB); the first run had more free memory.

| Cap | Hot tier 4-bit / 3-bit | tok/s 4-bit | tok/s 3-bit | Prompt 4-bit | Prompt 3-bit | Peak memory (3-bit) |
| --- | --- | --- | --- | --- | --- | --- |
| 6 GiB | 1,743 / 2,387 | 3.70 | **6.32** | 40.2 tok/s | 56.7 tok/s | 5.54 GiB |
| 8 GiB | 2,956 / 3,947 | 4.55 | **7.90** | 39.4 tok/s | 57.2 tok/s | 7.54 GiB |
| 9 GiB | 3,563 / 4,727 | 4.89 | **8.54** | 40.3 tok/s | 58.4 tok/s | 8.53 GiB |

(979-token prompt, 48 tokens generated.) 3-bit gains far more here
(+71% at 6 GiB) than on the 35B-A3B (11–14%): decode on this model
waits on the SSD for about 60% of each token, and 3-bit both shrinks
each read by 22% and lets the same cap hold 37% more experts, so fewer
are read. A bigger cap helps either way; prompt speed doesn't depend
on it.

Quality against 4-bit (`tools/chat` `quality`, 4 forced texts of 204
tokens and 6 scored generation tasks, 8 GiB cap):

| | 4-bit | Packed 3-bit |
| --- | --- | --- |
| Scored tasks (arithmetic, fact, JSON, tool call, trick question, fact) | 6/6 | 6/6 |
| Perplexity on the forced texts | 7.64 | 7.62 |
| KL vs 4-bit / same top token | — | 0.048 / 93% |

The KL matches the 35B-A3B's (0.048). Long answers stay on topic but
the wording drifts: on the 979-token summary the first 11 tokens
match, then 3-bit writes "poorly optimized pick routes" where 4-bit
writes "inefficient pick routing".

**Long prompts.** Layer-major prefill (default since 2026-11-07)
reads each layer's experts once per 2,048-token window instead of once
per 512-token chunk, so a long prompt is processed about twice as fast,
with the same output.

*Setup: standard (M3 Pro 18 GB), except: model on the same external
SSD, packed 3-bit experts, 6 GiB cap, prefetch off, no checkpoints,
n_ctx 4096, greedy, 32 tokens generated; the 979-token warehouse text and a
1,998-token one (the start of `docs/known-issues.md`, "summarize in two
sentences"); 3–6 runs per arm, alternating, 2026-11-07, builds
`9c67937` / `4966de6`.* Output tokens identical in all 18 runs.

| Prompt | Chunk by chunk | Layer-major | Prefill disk reads | Decode (last pair) |
| --- | --- | --- | --- | --- |
| 979 tokens | 18.2 s (53.7 tok/s) | **12.2 s (80.4 tok/s)** | 33.2 → 19.7 GiB | 5.37 → 6.18 tok/s |
| 1,998 tokens | 36.1 s (55.3 tok/s) | **17.0 s (118 tok/s)** | 64.3 → 21.0 GiB | 4.98 → 5.13 tok/s |

Decode is unchanged: the same number of experts come from the hot
tier (decode speed on the shared test host swings with other jobs, so
only the last, quiet pair is shown).

**Correctness.** On a tiny random-weight model with the same layout
(fused projections, 8-bit router), against a pure-PyTorch port of the
transformers code: every row within 1.7e-5 one token at a time, and
within 2.5e-3 after a batched prefill (the shared batched MoE kernel;
5e-6 with it off). Converting without regrouping the fused projections
gives 1.28, so the test catches a wrong split.

**Setup:** [README](../README.md#other-models).

**Not supported yet:** images (Qwen3-Next has no vision tower), and
thinking mode (this is the Instruct build; the chat page leaves out the
empty think block for it).


### Running Qwen3-Coder-Next in 4–6 GiB

**Qwen3-Coder-Next**: 3B active of 80B, 42 GiB on disk, runs in 4–6 GiB from the internal SSD: **5.9 tok/s** in 6 GiB with 4-bit experts, **8.7 tok/s** with packed 3-bit experts (2026-12-25)

Qwen3-Coder-Next (`qwen3_next`, feature `model-qwen3-coder-next`, `--features qcn` in the tools) is the coding model of the Qwen3-Next family. Every shape and tensor name is Qwen3-Next-80B-A3B's, so it converts with `tools/model_layer/qwen3_next/convert.py` (1,891 tensors, none missing or unexpected) and runs on the same code path. The one difference is the RoPE base: `rope_theta` 5e6 instead of 1e7. The feature turns on `model-qwen3-next-80b-a3b` and sets `ROPE_THETA` to 5e6, and `RsCtx::open` now compares the manifest's `config.rope_theta` with the build: the `qnext` build refuses this model with `ModelMismatch` ("weights have rope_theta 5000000, this binary expects 10000000") instead of decoding with the wrong positions. Requested in issue #1.

Conversion: 42 GiB download (`mlx-community/Qwen3-Coder-Next-4bit`), 249 s on the internal SSD with every tensor read back; packed 3-bit experts one layer at a time (`--only N`), ~13 s a layer, 10.5 min, 31.5 GiB.

*Setup: standard (M3 Pro 18 GB, other apps open), except: model on the internal SSD, `streammoe-serve` with one slot, n_ctx 4096, F32 KV, prompt checkpoint on, cross-layer guess with 4 read ahead, greedy (`temperature` 0), a fresh server per row with an empty hot tier, four prompts in order (a fact, a Python function, a bug fix, a Rust function with tests), one run each, 2026-12-25, main at `344ac65` plus the Coder-Next feature.* Decode tok/s per prompt (fact / fizzbuzz / bug fix / Rust):

| Experts, cap | Hot tier | tok/s per prompt | Prompt speed | Hot-tier hits | Disk / token | Peak at open |
| --- | --- | --- | --- | --- | --- | --- |
| 4-bit, 4 GiB | 361 experts, 0.59 GiB | 5.35 / 4.91 / 4.80 / 5.15 | 9.7–13.9 tok/s | 35–51% | 495–583 MiB | 3.58 GiB |
| 4-bit, 6 GiB | 1,575 experts, 2.60 GiB | 6.23 / 5.73 / 5.60 / 6.11 | 9.8–14.1 tok/s | 51–66% | 397–483 MiB | 5.60 GiB |
| **Packed 3-bit, 6 GiB** | 2,171 experts, 2.78 GiB | **9.09 / 8.64 / 8.51 / 8.64** | 15.2–22.8 tok/s | 62–73% | 277–326 MiB | 5.57 GiB |

- **Output is identical across caps**: with 4-bit experts all four answers at 6 GiB match the 4 GiB ones token for token.
- **Packed 3-bit is ~50% faster** at 6 GiB (8.6–9.1 vs 5.6–6.2 tok/s) and processes prompts ~60% faster, for the reasons it helps Qwen3-Next: each read is 22% smaller and the same cap holds 38% more experts.
- **3-bit answers differ in wording, not in correctness**: the fact answer is identical; fizzbuzz returns `"FizzBuzz"` instead of `"fizzbuzz"`; the bug fix finds the same bug and adds `sum(xs) / len(xs)`; the Rust function is the same, with a third test, and reaches the 400-token limit. The KL check against 4-bit (`tools/chat` `quality`) has not been run for this model yet.
- **These are cold-start numbers.** Each server started with an empty hot tier and decoded under 600 tokens, so the hit rates (35–73%) are below what a longer session reaches; Qwen3-Next's hot tier settles near 80% at 6 GiB.
- Faster than Qwen3-Next's 6 GiB rows above (4-bit 3.70–4.64, 3-bit 6.32 tok/s) because the model is on the internal SSD here, not the external one.

### Running Qwen4-35B-A3B in 4–6 GiB

**Qwen4-35B-A3B**: 3B active of 35B, 30 GiB on disk, runs in 4–6 GiB from the internal SSD: **5.4–5.5 tok/s** in 4 GiB, **4.9–6.6 tok/s** in 6 GiB, 4-bit experts (2026-12-25). Experimental.

Qwen4-35B-A3B (`qwen4_moe`, feature `model-qwen4-35b-a3b`, `--features q4` in the tools) has the Qwen3.8-Flash-Next architecture (Gated DeltaNet, Qwen Sparse Attention, the Gated Residual stream, the n-gram embedding) at the 35B-A3B size: 40 layers, hidden 2048, 256 experts top-8. The feature turns on `model-qwen3-8-flash-next` and runs that code path; what differs is set per build: quantization group 64 (Flash-Next: 32), a BF16 router (Flash-Next: 8-bit; a BF16 matvec on both backends), `hc_lowrank` 256, `ple_embed_dim` 2048 and the n-gram vocabulary. The MLX layout differs too (no `language_model.` prefix, block-inject rows fused into the mix-down projection, `1 + w` norms stored with the 1 added, 16 per-head n-gram tables), so it has its own converter, `tools/model_layer/qwen4/convert.py`: 178 s, peak RSS 6.8 GiB, every tensor read back. Checked against the PyTorch reference on a tiny random-weight model (`model-qwen4-tiny`, worst row 4.8e-5); not yet against MLX at full size.

*Setup: standard (M3 Pro 18 GB, other apps open), except: model on the internal SSD, `streammoe-serve` with one slot, n_ctx 4096, F32 KV, greedy (`temperature` 0), a fresh server per cap with an empty hot tier, three prompts in order (a fact, a Python function, a 1,040-token summary), one run each, 2026-12-25. Rows marked *first run*: main at `fd3b4aa` plus the Qwen4 feature; the others: main at `e6126a8` plus the decode expert fix below.*

| Cap | Hot tier | Decode tok/s (fact / code / summary) | Prompt speed (1,040 tokens) | Hot-tier hits | Disk / token | Peak |
| --- | --- | --- | --- | --- | --- | --- |
| 4 GiB, *first run* | 676 experts | 3.10 / 2.96 / 3.00 | 147 tok/s | 60–70% | 399–434 MiB | 3.72 GiB |
| 6 GiB, *first run* | 1,889 experts | 3.53 / 3.19 / 3.23 | 152 tok/s | 84–91% | 297–338 MiB | 5.72 GiB |
| **4 GiB** | 676 experts | **5.52 / 5.41 / 5.38** | 148 tok/s | 61–70% | 399–435 MiB | 3.90 GiB |
| **6 GiB** | 1,889 experts | **4.92 / 5.37 / 6.57** | 153 tok/s | 84–90% | 299–338 MiB | 5.90 GiB |

- **Answers are correct and identical at both caps**: "The capital of France is Paris.", a correct `is_prime` with a docstring, an accurate summary.
- **The first runs spent most of each token in one kernel.** A trace at 6 GiB (286 ms/token) put 157 ms of GPU time in the routed experts: at decode each of the 8 experts gets one row, and MLX's gather GEMM took 3.8 ms per layer where the per-expert matvecs take 0.84 ms. Decode now takes the matvecs for one-row 4-bit buckets ([known issues](known-issues.md#speed)); the rest of the GPU time is Gated DeltaNet 22 ms, the hyper-connection mixes 23 ms, the LM head 7 ms, QSA 6 ms, the shared expert 5 ms and the router 4 ms per token.
- **Compute-bound, not disk-bound**: 4 GiB is as fast as 6 GiB in these short runs, and the 7-token fact answer is noisy. Of the ~300 MiB read per token at 6 GiB, demand misses are 78 MiB; the rest is the cross-layer guess, of which 21% is used. Qwen3.6-35B-A3B decodes 10–14 tok/s in the same caps.
- **Packed 3-bit is refused at open**: the family's 3-bit gather GEMM exists at group 32 only. 3-bit codes in the 4-bit nibble layout do open.
- Not loaded: the MTP head and the vision tower.

### Running Nemotron-3-Nano-30B-A3B in 4–6 GiB

**NVIDIA-Nemotron-3-Nano-30B-A3B**: 3B active of 30B, 17 GiB on disk, runs in 4–6 GiB from the internal SSD: **8.5–9.2 tok/s** in 4 GiB, **8.9–10.8 tok/s** in 6 GiB, 4-bit experts (2026-12-26). Experimental.

Nemotron-H (`nemotron_h`, feature `model-nemotron-h-30b-a3b`, `--features nh` in the tools) is NVIDIA's hybrid stack: 52 layers, 23 Mamba-2, 23 MoE (128 ReLU² experts top-6, width 1856, one shared expert) and 6 attention layers without RoPE, hidden 2688. It runs on its own engine (`model_layer/nemotron_h/`). `tools/get_model.py nh` downloaded and converted it in 5.5 minutes (`convert.py`, per shard, every tensor read back): 1.17 GiB of resident weights, 23 × 128 experts of 5.35 MiB. Checked against MLX on a tiny random-weight model (`model-nemotron-h-tiny`, worst row 3.2e-6); not yet against MLX at full size.

*Setup: standard (M3 Pro 18 GB, other apps open), except: model on the internal SSD, `streammoe-serve` with one slot, n_ctx 4096, F32 KV, greedy (`temperature` 0), a fresh server per cap with an empty hot tier, three prompts in order (a fact, a Python function, a 1,058-token summary), one run each, main at `0c9de46` plus the one-wait MoE layer, 2026-12-26.*

| Cap | Hot tier | Decode tok/s (fact / code / summary) | Prompt speed (1,058 tokens) | Hot-tier hits | Disk / token | Peak |
| --- | --- | --- | --- | --- | --- | --- |
| **4 GiB** | 395 experts | **8.53 / 9.23 / 8.84** | 43 tok/s | 20–39% | 390–446 MiB | 3.72 GiB |
| **6 GiB** | 777 experts | **8.85 / 10.83 / 9.90** | 41 tok/s | 27–57% | 267–311 MiB | 4.72 GiB |

- **Answers are correct and identical at both caps**, and identical to the build before the one-wait MoE layer: "The capital of France is Paris.", a correct `is_prime` with a docstring, an accurate summary.
- **Before (2026-12-25, `55ce054`)**: 7.02 / 7.10 / 6.53 tok/s at 4 GiB, 6.65 / 7.53 / 7.10 at 6 GiB, same hit rates and disk per token. Each MoE layer then waited twice on the GPU and copied hot experts into the staging, so disk reads, GPU work and host waits ran one after another: 140 ms per token at 4 GiB = 57 ms GPU + 58 ms expert reads + 25 ms launch / wake gaps (`STREAMMOE_GPU_TIMING`). Now each MoE layer waits once (router logits); the shared expert and the hot-tier experts, bound in place, run on the GPU while the misses are read; the misses run with the next layer's command buffer. 110 ms per token at 4 GiB, the reads (55 ms) now the longest serial step. Peak RSS (the run's memory guard) varies by run as the hot tier fills: the old build read 2.60 GiB at 4 GiB in its table run and 3.45–3.73 GiB in two later runs; the open footprint is 3.53 GiB of the 4 GiB cap either way.
- **Disk-bound now**: 6 GiB reads 30% less per token and decodes 4–17% faster than 4 GiB.
- **Cross-layer read ahead (2026-12-26)**: each decode MoE layer also runs the next MoE layer's norm and router on its own input (in the command buffer it already waits on), and once its own misses are read, starts reading the 2 strongest guesses not in the hot tier into spare staging slots; they load while the GPU runs this layer's experts and the Mamba or attention layer between. *Setup as above, except one session (main at `b8bc228` plus the read ahead), off and on alternated, a fresh server per row:*

  | Cap | Off (fact / code / summary) | 2 ahead | Guess right | Reads ahead used | Disk / token |
  | --- | --- | --- | --- | --- | --- |
  | **4 GiB** | 5.57–8.08 / 8.20–8.27 / 7.05–7.51 | **7.79–9.42 / 9.19–10.09 / 8.16–9.38** | 63–69% | 67–76% | 414–479 → 461–532 MiB |
  | **5 GiB** | 8.43 / 9.10 / 7.89 | **8.80 / 10.04 / 9.38** | 63–69% | 62–72% | 333–400 → 399–460 MiB |
  | **6 GiB** | 7.78 / 9.42 / 8.40 | **8.88 / 9.76 / 9.79** | 63–69% | 56–68% | 283–334 → 343–400 MiB |

  4 GiB: four rounds of each (two with the final `--prefetch` default build); the 7-token fact answer is noisy. "Guess right": of the next layer's top 6 guessed, the share it picked. After an 8K-token prompt (`-c 33000`, a 118-token story): 7.75 → 9.04 tok/s at 4 GiB, 8.30 → 10.86 at 6 GiB; after the 32K-token prompt at 4 GiB 6.43 tok/s (5.3 before), prefill 139 tok/s. Greedy text is identical in every run, the passphrase is found, prefill is unchanged. 3, 4 or 6 ahead are no faster and read more ([dead ends](known-issues.md#measured-dead-ends--dont-retry-without-new-evidence)). `streammoe-serve --prefetch N` (default 2 for `nh`, `0` = off), `STREAMMOE_NH_PREFETCH=<n>`; in the library it needs `prefetch_guess: CrossLayer`.
- **Long prompts (2026-12-26, after the prefill fixes)**: *setup as above, except n_ctx 33000, cap 4 GiB (5 GiB did not fit the host's free memory that hour), the server's default prefix checkpoint, one run.* A document with a passphrase in it, then the same document with a new question:

  | Prompt | Prefill | Passphrase | Decode | Same document, new question |
  | --- | --- | --- | --- | --- |
  | 7,976 tokens | **155 tok/s** (51 s; was 47 tok/s, 170 s at 5 GiB) | found | 5.8 tok/s | 7,680 reused, 292 prefilled in 4.7 s (was 0 reused, 170 s) |
  | 31,982 tokens | **142 tok/s** (225 s; was 44 tok/s, 722 s at 5 GiB) | found | 5.3 tok/s | 31,744 reused, 234 prefilled in 5.1 s |

  Peak footprint 3.65 GiB of the 4 GiB cap (open 3.54). Before, the 32K prompt's first decode failed at 5 GiB with `peak footprint 5.05 GiB since open exceeds cap`: the end-of-prompt checkpoint copied the whole sequence state (0.42 GiB) once more on the host ([known issues](known-issues.md)).
- **Reusing a long prompt (2026-12-26)**: *setup as in Long prompts (cap 4 GiB, `-c 33000`, one run), the 31,982-token document; prompt cache files on the internal SSD.* `streammoe-serve` checkpoints along a long prefill (`--checkpoint-every`, 5 buffers of 48 MiB 6,144 tokens apart at 4 GiB) and saves the state at the prefix point to `--cache-dir` ([serve](serve.md#prompt-cache-on-disk)):

  | Request | Reused | Prefilled | Time | Before |
  | --- | --- | --- | --- | --- |
  | the document (first time) | 0 | 31,982 at 141.8 tok/s | 225 s, + 0.26 s to save 420 MiB | 141.4 tok/s, 226 s |
  | a sentence inserted 50% in (~16K tokens) | 12,288 (checkpoint) | 19,707 | **152 s** | 0 reused, 224 s |
  | server restarted, same document, new question | 31,744 (disk, **loaded in 0.12 s**) | 238 | **4.9 s** | 0 reused, 222 s |

  "Before": the same build with `--checkpoint-every 0` and no cache dir, the three requests on one server, same session. Answers identical in both (the passphrase twice, then "the archive room"). Peak footprint 3.65 GiB of 4 either way: the disk load reads into the GPU buffers in place and adds nothing. The interval checkpoints' 240 MiB come out of the hot tier, 234 experts instead of 278 at this n_ctx; decode at 32K context was 5.38–5.44 tok/s against 5.64–5.68 (8-token answers, one run: about 4% slower). `--checkpoint-every 0` gives the hot tier back. Splitting the prefill at the checkpoints costs nothing measurable (141.8 vs 141.4 tok/s).
- **Where prefill time goes**: `STREAMMOE_GPU_TIMING` on the 1,058-token summary at 5 GiB. Before: 26.3 s = 15.7 s of expert reads + 10.6 s of GPU, 7.5 s of it in the routed experts, which read each expert's weights once per row; with `STREAMMOE_NH_STAGE_SPLIT=1` the Mamba-2 scan was 0.27 s and the conv 0.01 s, so a chunked scan would save 1%. Now multi-row expert buckets run as one `qmm_t` GEMM (2.5 s) and the chunk is 1024 tokens: 10.5 s = 7.3 s of reads + 3.3 s of GPU, 102 tok/s (51 at chunk 256, 73 at 512). The reads and the GPU still take turns chunk by chunk (layer-major prefill, next, overlaps them). The 1024-token chunk's pass buffers (0.37 GiB, 0.09 at 256) shrink the hot tier: at 4 GiB, n_ctx 4096, decode reads 6–8% more per token and runs 2–3% slower than with `STREAMMOE_NH_CHUNK=256` (same build, same session); the three answers are identical either way and to the table above.
- **Layer-major prefill (2026-12-26)**: a prompt longer than one 1024-token chunk runs layer by layer over windows of up to 8,192 tokens (`STREAMMOE_NH_WINDOW`, `0` = off; whole chunks, halved first when the cap is short). Each layer walks the window's chunks in order (the Mamba state and the K / V carry from chunk to chunk); each MoE layer routes the whole window with one wait, then reads its experts once, by id in groups of half the staging (16), the next group read while the GPU runs the last, and runs each expert's rows over the window as one `qmm_t` GEMM. The logits are bit-identical to chunk by chunk (same chunks, same sum order; tiny-model test on Metal and CPU, F32 / F16 / Turbo4 KV). The window's residual and expert-sum rows (0.17 GiB at 8,192) are planned in `PrefillScratch` and lent to the hot tier between prompts (30 slots at 4 GiB); the Mamba, attention and MoE pass buffers now share four buffers (0.13 GiB less at chunk 1024). *Setup: as the long prompts above (cap 4 GiB, `-c 33000`, internal SSD, greedy, one run), the server's default flags (prefix checkpoint, `--checkpoint-every 4096`, `--prefetch 2`), main at `07940ad` against this change on it, same session, a fresh server each.*

  | Prompt | Prefill, chunk by chunk | **Layer-major** | Passphrase | Decode after (needle / story) | Peak |
  | --- | --- | --- | --- | --- | --- |
  | 1,058 tokens (summary) | 99.8 tok/s | 93.9 tok/s (noise: 96–101 in the decode runs below) | — | 7.47 → 7.64 tok/s | |
  | 7,976 tokens | 154.5 tok/s (52 s) | **297.3 tok/s (27 s)** | found, both | 5.42 → 5.54 / 7.56 → 7.47 tok/s | 3.72 → 3.71 GiB (whole run) |
  | 31,982 tokens | 141.4 tok/s (226 s) | **244.6 tok/s (131 s)** | found, both | 4.80 → 5.03 tok/s | |

  All six answers identical between the two builds, and the three short ones identical to the table above. Where the 32K prefill's time goes now (`STREAMMOE_GPU_TIMING`, 131 s): the GPU is busy 121 s — attention 41.4 s (the `head_dim` 128 SDPA, 8 queries per threadgroup, so each K / V block is read for 8 rows: 32K² work), the routed experts 31.8 s (47.3 s before their window rows ran as one GEMM), the Mamba layers 26.5 s, the shared expert 9.3 s, the routers 10.9 s; the expert reads take 26.6 s, 19 s of it under GPU work, and the GPU idles 10.5 s (router waits, reads not covered). Prefill is GPU-bound. `--checkpoint-every` splits a long prefill at its stride (6,144 tokens at 4 GiB, `-c 33000`), so the windows are 6,144 tokens there: 32K at 237 tok/s with it, 233 without (`--checkpoint-every 0`, one run each, before the one-GEMM change). Decode at n_ctx 4096 (two rounds each, same session, fact / code / summary): 6.18–7.18 / 8.03–8.14 / 7.44–7.50 tok/s chunk by chunk, 7.37–7.40 / 8.06–8.36 / 7.80–7.88 layer-major, 2% less disk per token (the lent window and the shared pass buffers: hot tier 341 → 349 slots of its own, plus 16 lent); the summary's prefill 96–100 vs 96–101 tok/s.
- **Compact KV (`--kv f16|turbo4|turbo3`, 2026-12-26)**: the 6 attention layers' K / V can be stored as F16 or TurboQuant 4- / 3-bit, the formats of the Qwen path (`attn::kv_quant`, same kernels). Each pass appends its K / V rows to one f32 scratch shared by the attention layers, quantizes them into the layer's store, then dequantizes every row up to the pass's end back into the scratch for the unchanged SDPA. Bytes per token, K + V over the 6 layers, plus the scratch (2 KiB / token, once):

  | Format | Cache / token | With scratch | 32K tokens | 128K tokens | 128K at 4 GiB: hot tier | Snapshot at 32K (K / V) |
  | --- | --- | --- | --- | --- | --- | --- |
  | F32 | 12 KiB | 12 KiB | 0.38 GiB | 1.50 GiB | 0.33 GiB | 0.38 GiB |
  | F16 | 6 KiB | 8 KiB | 0.25 GiB | 1.00 GiB | 0.83 GiB | 0.19 GiB |
  | Turbo4 | 1.6 KiB | 3.6 KiB | 0.11 GiB | 0.45 GiB | 1.38 GiB | 0.05 GiB |
  | Turbo3 | 1.2 KiB | 3.2 KiB | 0.10 GiB | 0.40 GiB | 1.43 GiB | 0.04 GiB |

  All four open at n_ctx 131,072 under a 4 GiB cap (open footprint 3.52–3.53 GiB; 128K prompts in F32, F16 and Turbo4 are in the 128K bullet below). *Setup: as the long prompts above (n_ctx 33,000, cap 4 GiB, internal SSD, greedy, one run per format, a fresh server each), this branch; the last column is the three short prompts at n_ctx 4096, cap 4.*

  | Format | Passphrase 8K / 32K | Prefill 8K / 32K | Decode at 8K / 32K (story, ~120 tokens) | Hot-tier hits at 32K | Short prompts vs F32 |
  | --- | --- | --- | --- | --- | --- |
  | F32 | found / found | 157 / 142 tok/s | 7.32 / 6.54 tok/s | 30% | (baseline: identical to the table above) |
  | F16 | found / found | 158 / 144 tok/s | 7.48 / 6.57 tok/s | 32% | all three identical |
  | Turbo4 | found / found | 155 / 141 tok/s | 7.22 / 7.09 tok/s | 34% | fact, code identical; summary reworded after 8 words, still accurate |
  | Turbo3 | found / found | 159 / 143 tok/s | 7.94 / 6.97 tok/s | 34% | fact identical; `is_prime` correct but simpler (no even-number shortcut); summary reworded, still accurate |

  The stories differ by format from F16 on (F16's 8K and 32K stories are word for word F32's). Decode is not slower with a compact format, though each decode token now dequantizes the whole prefix in every attention layer (at 32K, ~0.4 GB of GPU writes per token); decode is disk-bound, and the hot tier gains what the KV gives back (0.13–0.27 GiB at 33K, 0.5–1.1 GiB at 128K). Single runs on a shared host: the decode differences between formats at 32K are within run-to-run noise. On the tiny model, logits vs F32 over 365 rows: F16 worst 1.4e-4 relative (cosine 1.000000, every greedy pick the same), Turbo4 0.31 (cosine 0.963, 343 / 365 picks), Turbo3 0.40 (0.921, 328 / 365): random weights make attention unusually sensitive.
- **128K tokens, caps 4–6 and MLX at full size (2026-12-26, main at `1c20602`: layer-major prefill, checkpoints along the prompt, compact KV, read ahead).** *Setup: standard (M3 Pro 18 GB, other apps open, an unrelated process using one CPU core throughout), model on the internal SSD, `streammoe-serve` with one slot and its default flags (prefix checkpoint, `--checkpoint-every 4096`, `--prefetch 2`), greedy, a fresh server per row, one run each.* The short prompts at cap 4 give answers identical to the table above.

  A 127,976-token document (the needle prompts' generator, the passphrase 10%, 50% or 90% in), `-c 131500`, cap 4 GiB, then the same document with a new question (a ~120-token story; 127,744 tokens reused from the prefix checkpoint, 228 prefilled in 7.1–7.5 s):

  | KV | Depth | Prefill | Passphrase | Decode: answer (8 tokens) / story | Hot tier | Peak footprint |
  | --- | --- | --- | --- | --- | --- | --- |
  | F32 | 50% | 103.5 tok/s (1,238 s) | found | 3.87 / 4.50 tok/s | 9 slots (+30 lent) | 3.66 GiB |
  | F16 | 50% | 103.9 tok/s (1,234 s) | found | 3.90 / 4.63 tok/s | 105 | 3.66 GiB |
  | Turbo4 | 50% | 103.1 tok/s (1,243 s) | found | 3.90 / 4.60 tok/s | 211 | 3.66 GiB |
  | F16 | 10% | 103.1 tok/s (1,243 s) | found | 4.16 / 4.83 tok/s (timing on) | 105 | 3.66 GiB |
  | F16 | 90% | 104.9 tok/s (1,220 s) | found | 4.53 / — tok/s | 105 | 3.64 GiB |

  F16's story is word for word F32's; Turbo4's is another (accurate) story. The KV format changes neither prefill nor decode at 128K: both are bound by attention (below), not by the hot tier it gives back (9 → 211 slots).

  Caps 4–6, the 8K and 32K needle prompts (`-c 33000`) and the three short prompts (n_ctx 4096); every answer and story identical across the three caps, and the short ones identical to the table above:

  | Cap | Hot tier (n_ctx 33,000) | 8K: prefill / story decode | 32K: prefill / story decode | Story disk / token (8K) | Short prompts: decode (fact / code / summary) | Peak footprint |
  | --- | --- | --- | --- | --- | --- | --- |
  | **4 GiB** | 225 slots | 293 tok/s / 7.36 tok/s | 245 tok/s / 6.27 tok/s | 534 MiB | 5.96 / 7.85 / 7.98 tok/s | 3.64 GiB |
  | **5 GiB** | 407 | 297 / 7.92 | 239 / 6.34 | 453 MiB | 6.10 / 8.46 / 7.79 | 4.65 GiB |
  | **6 GiB** | 581 | 286 / 8.42 | 237 / 8.32 | 389 MiB | 6.30 / 9.17 / 8.33 | 5.65 GiB |

  At 6 GiB the host ran short twice (free + inactive 7.9–8.4 GiB at start, 1.7 GiB of swap in use by other apps): the first run's 32K story ran at 2.47 tok/s and a second run's 8K prompt prefilled at 72 tok/s; the 6 GiB row takes the 8K numbers from the first run and the 32K story from the second. Prefill does not change with the cap (it is GPU-bound); the 8K story decodes 14% faster at 6 GiB than at 4 (7.36 → 8.42 tok/s) as its reads drop from 534 to 389 MiB per token.

- **Where long-context time goes (2026-12-26)**: `STREAMMOE_GPU_TIMING` with `STREAMMOE_NH_STAGE_SPLIT=1` (attention in its own command buffer in decode; for proportions: decode ran up to 22% slower traced), cap 4 GiB, the needle prompt then its story; 8K and 32K with F32 KV, 128K with F16 (same speed as F32 above):

  | Context | Prefill GPU busy | Attention | Routed experts | Mamba | Shared + routers | Decode GPU / token | Decode attention / token | Decode tok/s (story, untraced) |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | 8K | 19.9 s | 2.2 s (11%) | 8.1 s | 6.5 s | 3.5 s | 83 ms | 20 ms (24%) | 7.36 |
  | 32K | 114 s | 41.8 s (36%) | 32.0 s | 26.7 s | 14.5 s | 100 ms | 52 ms (52%) | 6.27 |
  | 128K | 1,226 s | **931 s (76%)** | 128 s | 111 s | 60 s | 113 ms | **92 ms (81%)** | 4.50–4.63 |

  Everything but attention grows with the prompt (×4 per ×4 tokens); prefill attention grows 19× from 8K to 32K and 22× from 32K to 128K, a bit worse than the quadratic 16×. The `head_dim` 128 prefill SDPA (`attn_sdpa_causal_flash_va_hd128`) runs one threadgroup per 8 query rows per query head: each K / V row is read once per 8 rows of each of the 32 query heads, though 16 of them share each KV head; at 128K it does 8.1e14 FLOP in 931 s, 0.87 TFLOP/s, about 13% of the GPU's f32 peak (~6.4 TFLOP/s). Decode runs the same kernel with one query row: 32 threadgroups, each walking its KV head's whole prefix alone, 7 of its 8 query rows empty; at 32K that is 52 ms for 0.38 GiB of K / V (7 GB/s). Decode wall per token (traced) goes 172 → 197 → 206 ms from 8K to 128K; untraced the story decodes at 7.4, 6.3 and 4.5–4.6 tok/s.

  What faster attention needs, and what it would give (estimates, not measured): **decode**, a split-K kernel (flash-decoding): the prefix cut into blocks across many threadgroups, each threadgroup serving all 16 query heads of one KV head so each K / V row is read once per token, then a small reduce; reading F16 / Turbo rows directly would also drop the per-token dequant into the f32 scratch. At memory speed (~100 GB/s) that is ~4 ms at 32K and ~8–15 ms at 128K instead of 52 and 92: decode about 6.3 → 7.5 tok/s at 32K and 4.6 → 6–7 tok/s at 128K. **Prefill**, a query tile of 32–64 rows with the 16 query heads of a KV head folded into the threadgroup (each staged K / V block used for 16× more rows), `simdgroup_matrix` 8×8 products for QK^T and PV, F16 K / V with f32 accumulation (as MLX's steel attention does, reaching about half of peak): 3–4× faster attention, so 128K prefill about 1,234 → 550–600 s (~220 tok/s) and 32K 131 → ~100 s (~320 tok/s).
- **Attention kernels for long contexts (2026-12-27)**: Nemotron-H's attention is now its own op (`FamOp::Attn`, `model_layer/nemotron_h/engine_exec.rs`) with two Metal kernels. Rows are (token, query head) pairs; a simdgroup takes 8 rows, 8 of the 16 query heads that share a KV head at one token, so they share the causal mask and every K / V fragment. **`nh_attn_tg`** (passes of more than 4 tokens): 8 simdgroups (64 rows, 4 tokens × 16 heads) stage each 16-key K / V block in threadgroup memory once, rows past the threadgroup's last key zeroed. **`nh_attn_rows`** (decode): the simdgroups read K / V from the device, apart, and the prefix is split across ~500 threadgroups (at least 256 keys a split, within a 4 MiB scratch) whose partial results `nh_attn_reduce` merges. Both read Q from the cache and keep O in registers. Other shapes (the tiny model's 2 heads per KV head) and the CPU backend run the graph's SDPA; `STREAMMOE_NH_ATTN=sdpa` forces it on Metal. Checked against an f64 reference on random Q / K / V at the real shape (32 / 2 heads, `head_dim` 128; decode with 1–241 splits, tails off the tiles, passes from position 0): max error 2.8e-7 (the old kernel: up to 2.8e-7).

  The kernels alone (`attn_tests::nh_attn_bench`, one attention layer, M3 Pro):

  | Shape | Old SDPA | New | |
  | --- | --- | --- | --- |
  | decode, 8K context | 0.89 ms | 0.24 ms | ×3.6 |
  | decode, 32K | 3.09 ms | 0.80 ms | ×3.8 |
  | decode, 128K | 12.4 ms | 2.77 ms | ×4.5 |
  | 1,024 tokens at 7K–8K | 62.6 ms | 40.5 ms | ×1.5 |
  | 1,024 tokens at 31K–32K | 547 ms | 169 ms | ×3.2 |
  | 4,096 tokens at 124K–128K | 9.81 s | 2.78 s | ×3.5 (3.1 TFLOPS) |

  What did not pay: a simdgroup holding Q in registers (the first version, 1.3× at 128K prefill: K / V device reads took half the time, the math little); two 8-row tiles a simdgroup (twice slower: registers spill); 16 simdgroups a threadgroup or room for them (slower: more threadgroup memory, fewer threadgroups resident). Staging pays for prefill, not for decode, whose split threadgroups hold only 16 rows.

  On the real model (*setup as the 128K bullet above: M3 Pro 18 GB, other apps open, internal SSD, `streammoe-serve` default flags, one slot, greedy, cap 4 GiB, a fresh server per row, one run each*):

  | Prompt | Prefill before → now | Answer (8 tokens) | Story decode before → now | Same document, new question |
  | --- | --- | --- | --- | --- |
  | 7,976 tokens (`-c 33000`) | 293 → **315 tok/s** (25 s) | 7.33 tok/s | 7.36 → **9.91 tok/s** | 292 prefilled in 3.9 s |
  | 31,982 tokens (`-c 33000`) | 245 → **336 tok/s** (95 s) | 7.40 tok/s | 6.27 → **9.21 tok/s** | 234 prefilled in 4.0 s |
  | 127,976 tokens (`-c 131500`, `--kv f16`, 50% deep) | 104 → **220 tok/s** (1,234 → 582 s) | 3.90 → 5.66 tok/s | 4.63 → **6.90 tok/s** | 228 prefilled in 4.8 s |

  Every answer and story is word for word the earlier run's, and the passphrase is found in all three; the three short prompts (n_ctx 4096) give the same answers too. Against MLX layer by layer (`compare_layerwise.py`, the bullet below): 34 tokens + 8 decoded, 42 rows, cosine 1.000000, relative error max 4.9e-6, top-1 42 / 42; the 1,043-token summary + 8, 1,051 rows, cosine min 1.000000, max 8.1e-6, top-1 1,051 / 1,051 (the router near-tie of the earlier run did not occur this time). Decode at 8K–32K is now as fast as after a short prompt; at 128K attention is no longer most of a token, and with `--kv f16` each token still dequantizes the whole prefix into the f32 scratch (about 2.4 GB of reads and writes a token at 128K).
- **Logits against MLX at full size (2026-12-26)**: `tools/model_layer/nemotron_h/compare_layerwise.py` runs mlx-lm's own Nemotron-H layers in f32 one at a time from the converted files (the MLX safetensors were deleted after conversion; the converter copies their 4-bit codes, scales and biases byte for byte), only the routed experts the router picked dequantized, peak 1.1–2.0 GiB; `nhdump` writes the engine's rows (cap 4 GiB, token by token, then `eval_prompt`). Teacher-forced on the engine's greedy tokens:

  | Prompt | Rows | Cosine (min) | Relative error max / median | Top-1 same | Top-5 overlap | `eval_prompt` last row |
  | --- | --- | --- | --- | --- | --- | --- |
  | 34 tokens + 8 decoded | 42 | 1.000000 | 4.9e-6 / 1.9e-6 | 42 / 42 | 5.00 / 5 | 1.5e-6 |
  | the 1,043-token summary + 8 decoded | 1,051 | 0.999930 | 8.0e-3 / 2.8e-6 | 1,051 / 1,051 | 5.00 / 5 | 4.9e-6 (two layer-major chunks) |

  On the 1,043-token prompt 57 rows exceed 1e-4, in two runs starting at rows 621 and 925 and fading over ~10 rows: the pattern of a near-tie in one MoE router (an expert picked on one side and not the other) carried by the Mamba state; the greedy tokens are the same in both.
- **Packed 3-bit, several requests at once and `--spec` are refused at open.** Not loaded: the MTP head.

## Roadmap

- **Faster time to first word**: layer-major prefill, which reads each
  layer's experts once per prompt instead of once per 512-token chunk
  (default since 2026-11-07; on a 2,062-token prompt −45% prefill on
  the 35B, first word 368 → 135 s on the 397B, 36 → 17 s on Qwen3-Next
  for 2,000 tokens); next, stage layer L+1's experts while the GPU
  computes layer L.
- **Qwen3.8-Flash-Next**: runs ([above](#running-qwen38-flash-next-in-6-gib));
  layer-major prefill (2.7× faster on a 1,908-token prompt) and the
  cross-layer guess (+34% decode) and packed 3-bit experts (+23%,
  KL 0.025) landed; next are images and MTP speculative decoding
  ([notes](design-notes.md#qwen38-flash-next)).
- **Nemotron-H long contexts**: the attention kernels landed (128K
  prefill 20.6 → 9.7 min, decode 4.6 → 6.9 tok/s), and `--kv f16` is
  read in place (no dequantized copy of the prefix per token: decode
  +9–11% at 32K–128K). Next: Turbo4 / Turbo3 read the same way, then a
  sharper read-ahead guess. All Nemotron-H numbers are
  from the internal SSD.
- **Router policy and per-expert precision**: per expert, 4-bit, 3-bit
  or skip, chosen at run time.
- **Fewer, longer GPU bursts**: more than half of each token is GPU
  and CPU work that a bigger cap doesn't remove.
- **More model families**: Qwen3-30B-A3B, then runtime variant
  dispatch.
