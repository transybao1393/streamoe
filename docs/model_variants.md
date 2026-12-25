# Model variants

streammoe compiles for one model shape at a time. Model shape is
*compile-time*, not runtime: the per-variant constants are folded into
the binary, and Metal shader dispatch dims are simpler to reason about
that way. Runtime model parameterization is future work — for now,
one build per target model.

## How selection works

Select a variant with exactly one Cargo feature:

```bash
cargo build --features model-qwen3-5-a17b      # original target
cargo build --features model-qwen3-6-35b-a3b   # smaller test target
cargo build --features model-cogito-v2-671b    # DeepSeek-V3 architecture
cargo build --features model-olmoe-1b-7b       # OLMoE, small all-full-attn MoE
cargo build --features model-qwen3-next-80b-a3b  # Qwen3-Next, the qwen3_5_moe path
cargo build --features model-qwen3-coder-next   # Qwen3-Coder-Next: Qwen3-Next with rope_theta 5e6
cargo build --features model-qwen4-35b-a3b      # Qwen4-35B-A3B: the Flash-Next path, group 64, BF16 router
cargo build --features model-nemotron-h-30b-a3b # Nemotron-H 30B-A3B: Mamba-2 / MoE / attention, its own engine
```

The feature gates the shape constants in `src/riir/variants.rs`.
Selecting no feature, or more than one, is a build error.

## Supported variants

| Variant                | Feature                 | Source                                        |
| ---------------------- | ----------------------- | --------------------------------------------- |
| Qwen3.5-397B-A17B-4bit | `model-qwen3-5-a17b`    | `mlx-community/Qwen3.5-397B-A17B-4bit`        |
| Qwen3.6-35B-A3B-4bit   | `model-qwen3-6-35b-a3b` | `Qwen/Qwen3.6-35B-A3B` (convert to MLX 4-bit) |
| Cogito-V2-Preview-671B | `model-cogito-v2-671b`  | DeepSeek-V3 architecture                      |
| OLMoE-1B-7B-0125-Instruct-4bit | `model-olmoe-1b-7b` | `allenai/OLMoE-1B-7B-0125-Instruct` (MLX 4-bit) |
| Qwen3-Next-80B-A3B-Instruct-4bit | `model-qwen3-next-80b-a3b` | `mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit` (convert with `tools/model_layer/qwen3_next/`) |
| Qwen3-Coder-Next-4bit | `model-qwen3-coder-next` | `mlx-community/Qwen3-Coder-Next-4bit` (the same converter; turns on `model-qwen3-next-80b-a3b` and sets `ROPE_THETA` to 5e6) |
| Qwen4-35B-A3B-4bit | `model-qwen4-35b-a3b` | `mlx-community/Qwen4-35B-A3B-4bit` (`tools/model_layer/qwen4/convert.py`; turns on `model-qwen3-8-flash-next`) |
| NVIDIA-Nemotron-3-Nano-30B-A3B-4bit (experimental) | `model-nemotron-h-30b-a3b` | `mlx-community/NVIDIA-Nemotron-3-Nano-30B-A3B-4bit` (`tools/model_layer/nemotron_h/convert.py`); `model-nemotron-h-tiny` is the test build |

### Shape table — Qwen variants

The Qwen variants are the `qwen3_5_moe` architecture family:
attention-output-gate, mixed linear-attention + full-attention (3:1,
`FULL_ATTN_INTERVAL=4`), MTP head, Qwen tokenizer (vocab 248320).

| Parameter             | A17B    | 35B-A3B | Next-80B-A3B |
| --------------------- | ------- | ------- | ------------ |
| `HIDDEN_DIM`          | 4096    | 2048    | 2048         |
| `NUM_LAYERS`          | 60      | 40      | 48           |
| `NUM_ATTN_HEADS`      | 32      | 16      | 16           |
| `NUM_KV_HEADS`        | 2       | 2       | 2            |
| `HEAD_DIM`            | 256     | 256     | 256          |
| `NUM_EXPERTS`         | 512     | 256     | 512          |
| `NUM_EXPERTS_PER_TOK` | 10      | 8       | 10           |
| `MOE_INTERMEDIATE`    | 1024    | 512     | 512          |
| `SHARED_INTERMEDIATE` | 1024    | 512     | 512          |
| `LINEAR_NUM_V_HEADS`  | 64      | 32      | 32           |
| `LINEAR_NUM_K_HEADS`  | 16      | 16      | 16           |
| `VOCAB_SIZE`          | 248320  | 248320  | 151936       |
| `EXPERT_SIZE` (bytes) | 7077888 | 1769472 | 1769472      |

`EXPERT_SIZE` and the `*_OFF` byte offsets are *derived* from
`HIDDEN_DIM`, `MOE_INTERMEDIATE`, `GROUP_SIZE`, and `BITS` — do not
hand-tune them.

### Qwen3-Next-80B-A3B

`qwen3_next` is the model the `qwen3_5_moe` family grew out of, and
its math is that family's: the same 3:1 Gated DeltaNet / gated
full-attention stack, `1 + w` norms (stored with the 1 added by
mlx-lm), quarter-head rotate-half RoPE (theta 1e7, no M-RoPE: no
vision tower), q / k l2-normalised Gated DeltaNet with
`g = -exp(A_log) * softplus(a + dt_bias)`, the `w * norm(x) * silu(z)`
gated norm, the per-head `[q | gate]` q_proj with a sigmoid output
gate, a softmax top-k router renormalised over the chosen experts and
a sigmoid-gated shared expert. Per layer it has the 35B-A3B's shapes;
it has 48 layers, 512 experts top-10 and the Qwen3 vocabulary (151,936;
eos `<|im_end|>` 151645 and `<|endoftext|>` 151643). No MTP weights
in the MLX build. So the variant is shape constants only, on the
existing code path.

The checkpoint differs in layout only: `linear_attn.in_proj_qkvz` and
`in_proj_ba` are fused and grouped per key head (per group g:
`[q_g | k_g | v_g (2 value heads) | z_g (2)]` and `[b_g (2) | a_g (2)]`,
transformers' `fix_query_key_value_ordering`). The converter
(`tools/model_layer/qwen3_next/convert.py`) moves their rows into the
engine's `in_proj_qkv` (`[all q | all k | all v]`), `in_proj_z`,
`in_proj_b` and `in_proj_a`; quantization groups run along the input
axis, so weight, scales and biases move together and nothing is
requantized. A_log (BF16 in the MLX build) is stored F32. The
`model-qwen3-next-tiny` test build runs a tiny random model of the same
layout against a pure-torch port of the transformers model
(`crates/streammoe/tests/qnext_engine.rs`).

Converted size: `model_weights.bin` 1.26 GiB, experts 48 × 512 ×
1,769,472 B = 40.5 GiB (the same 1.77 MB expert as the 35B-A3B).

### Nemotron-H (NVIDIA-Nemotron-3-Nano-30B-A3B)

`nemotron_h` is NVIDIA's hybrid stack, a separate family with its own
engine in `src/riir/model_layer/nemotron_h/` (`NhEngine`; `RsCtx`
routes every eval and state op to it, like Qwen3.8-Flash-Next). Stage 1
is the 30B-A3B layout, which Nemotron-3-Nano, Nemotron-Cascade and
Nemotron 3.5 Lightning-30B-A3B share; the latent-MoE Super / Ultra
(stage 2) go in the same folder. Reference: mlx-lm 0.32.2
`models/nemotron_h.py` and `models/ssm.py`.

Each of the 52 layers is `x + mixer(rms_norm(x))` (eps 1e-5), its kind
from `hybrid_override_pattern` (`LAYER_PATTERN` in `variants.rs`):

| Kind | Layers | Mixer |
| --- | --- | --- |
| `M` Mamba-2 | 23 | `in_proj` → `[z (4096) \| xBC (6144) \| dt (64)]`; depthwise causal conv (4 taps, bias) + SiLU; selective scan, 64 heads × 64, 8 groups of B / C, state 128, `dt = softplus(dt + dt_bias)`, `dA = exp(-exp(A_log) · dt)`, `+ D · x`; gated norm `rms_norm_groups(silu(z) · y) · w` (8 groups of 512); `out_proj` |
| `E` MoE | 23 | 128 experts top-6, each `fc2(relu²(fc1(x)))` (1856 wide, no gate projection); shared expert `down(relu²(up(x)))` (3712); BF16 router: `sigmoid(x · Wᵀ) + e_score_correction_bias` picks the experts, the plain sigmoids renormalized (`Σ + 1e-20`) × 2.5 weight them (one group) |
| `*` attention | 6 | 32 query / 2 KV heads of 128, no RoPE (NoPE), no bias, no Q/K norm, no output gate, scale `128^-0.5` |

Hidden 2688, vocab 131072 (`lm_head` untied), group-64 4-bit
everywhere except the BF16 router and norms (the converter stores the
conv weight `[C, 4]`, conv bias, A_log, D, dt_bias and the correction
bias as F32). The experts are two blocks (`EXPERT_BLOCKS` = 2,
`[fc1 w|s|b, fc2 w|s|b]`): 5,612,544 B; only the 23 `E` layers have
`packed_experts/layer_XX.bin` files (XX the absolute layer index;
`layer_has_experts` / `expert_layers_in`). Converted size:
`model_weights.bin` 1.17 GiB, experts 23 × 128 × 5.61 MB = 15.4 GiB.

The engine prefills token-parallel through every op except the conv
and scan, which walk the chunk's tokens in order (the step form; MLX
prefills with the chunked SSD form — the two agree within 3.2e-6 on
the tiny model, and `mamba.rs` checks them against each other). Its
sequence state is per Mamba layer the conv's last 3 inputs and the
`[64, 64, 128]` scan state (2.1 MB a layer, 47.6 MiB for the 23) plus the 6
attention layers' f32 K / V (12 KiB per token); `state_save` writes it
as `NHS1`. A middle `memory_seq_rm` is refused (the scan state cannot
be cut); checkpoints work. The `model-nemotron-h-tiny` build runs a
tiny random model of the same design (`MEM*EM*E`, hidden 256, 16
experts top-6) against MLX goldens (`tools/model_layer/nemotron_h/`).

Cogito-V2-671B is a separate (DeepSeek-V3) architecture — MLA
attention, not the qwen3_5_moe linear/full mix. Its shape lives in
`variants.rs` under the same feature mechanism.

### OLMoE-1B-7B

`olmoe` architecture: every layer is plain GQA full attention
(`FULL_ATTN_INTERVAL=1`, no linear attention, no MTP) followed by a
routed MoE with no shared expert. It differs from the Qwen GQA path
in four `Variant` flags rather than new layer kinds:

| Flag / constant     | Qwen3.x            | OLMoE                                   |
| ------------------- | ------------------ | --------------------------------------- |
| `attn_output_gate`  | `true` (2× q_proj) | `false` — q_proj is `[q_dim, hidden]`   |
| `qk_norm`           | `PerHead`          | `Full` — one RMSNorm over all of q / k  |
| `gqa_rotary_dim`    | 64 (partial)       | 128 (full head_dim)                     |
| `norm_topk_prob`    | `true`             | `false` — top-k softmax probs as-is     |
| `shared_expert_gate`| `SigmoidGate`      | `None` (no shared expert loaded)        |
| `RMS_NORM_EPS`      | 1e-6               | 1e-5                                    |
| `ROPE_THETA`        | 1e7                | 1e4                                     |

| Parameter             | OLMoE-1B-7B |
| --------------------- | ----------- |
| `HIDDEN_DIM`          | 2048        |
| `NUM_LAYERS`          | 16          |
| `NUM_ATTN_HEADS`      | 16          |
| `NUM_KV_HEADS`        | 16          |
| `HEAD_DIM`            | 128         |
| `NUM_EXPERTS`         | 64          |
| `NUM_EXPERTS_PER_TOK` | 8           |
| `MOE_INTERMEDIATE`    | 1024        |
| `VOCAB_SIZE`          | 50304       |
| `EXPERT_SIZE` (bytes) | 3538944     |

head_dim 128 uses the `attn_sdpa_causal_flash_va_hd128` instance of
the batched flash SDPA kernel (unfolded only; heads_per_kv is 1).

## Adding a new variant

1. Pull the shape constants from the model's HuggingFace
   `config.json`.
2. Confirm the architecture. The `qwen3_5_moe` family drops in by
   constants alone; a different architecture (e.g. plain `qwen3_moe`
   without SSM, or a new MLA model) needs kernel work.
3. Add a `model-your-name` feature in `crates/streammoe/Cargo.toml` and
   a matching shape block in `src/riir/variants.rs`.
4. Run the model-prep pipeline in `scripts/` against your
   MLX-converted weights (or the family's converter in
   `tools/model_layer/<family>/`).
5. Build with the new feature and run the oracle suites against it.
