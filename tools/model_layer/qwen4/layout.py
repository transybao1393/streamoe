#!/usr/bin/env python3
"""The Qwen4 (`qwen4_moe`) MLX checkpoint layout, and how it maps onto
the Qwen3.8-Flash-Next layout the engine and the reference read.

    python3 -I layout.py --config <mlx config.json> [--index <index.json>]
                         [--headers <headers.json>]

prints the size of every part and checks the derived names (and, with
`--headers`, every dtype and shape) against the checkpoint.

Qwen4 is the Flash-Next architecture: transformers' `qwen4_moe`
classes are `qwen4_exp`'s, unchanged (`modular_qwen4_moe.py` in
transformers 5.27.1 only subclasses them). The math is the one
`../qwen3_8_flash_next/reference.py` ports. What differs is the MLX
checkpoint, written by mlx-lm's `qwen4_exp` port (ml-explore/mlx-lm
PR #2141, the build `mlx-community/Qwen4-35B-A3B-4bit`), against
mlx-vlm's layout of the Flash-Next build:

- names: `model.*` and `lm_head.*` (no `language_model.` prefix);
- every Gated Residual with a combine (`attn_hyper_connection`,
  `mlp_hyper_connection`) fuses `block_inject_weight` [hc, hc*H] into
  `input_mix_weight_down` as its LAST hc rows ([R + hc, hc*H]:
  mlx-lm's `_merge_linears(down, block_inject)`, one matmul for both);
  the final `hyper_connection_mixer` (no combine) keeps [R, hc*H];
- `Qwen4ExpTextRMSNorm` gains are stored with the 1 added (mlx-lm
  folds `1 + w` into `q_layernorm`, `k_layernorm`, `q_norm`,
  `k_norm`, `hc_norm`, `norm_key`, `norm_query`, `norm_conv`); the
  Gated DeltaNet's `linear_attn.norm` is a plain gain either way;
- the router `mlp.gate` is unquantized BF16 [E, H] (mlx-vlm: 8-bit
  group 64); `shared_expert_gate` is 4-bit like everything else;
- one quantization for all quantized tensors: 4-bit affine group 64;
- the n-gram table is one table per head, `ple.ple_embedding
  .ngram_embedding.{h}` [vocab_h, D / heads] (vocab_h the head's prime,
  unpadded), not `split_ngram_parts` padded shards; head h's rows are
  rows `offset_h ..` of transformers' single padded table;
- no `layer_multipliers` / `ngram_heads_offsets` /
  `ngram_heads_vocab_sizes` buffers (mlx-lm checks them against the
  config and drops them; `NgramHasher` recomputes them);
- no MTP (`mtp.*` dropped); the vision tower (`model.vision_tower.*`)
  is present and skipped.
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
Q38 = os.path.join(os.path.dirname(HERE), "qwen3_8_flash_next")
sys.path.insert(0, Q38)
import mlx_io  # noqa: E402
import schema as q38schema  # noqa: E402

MODEL_TYPE = "qwen4_moe"
# mlx-lm's `_FOLD_ONE`: norms stored as `1 + w`.
FOLDED_NORMS = ("q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight",
                "hc_norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight")
SKIP_PREFIXES = ("model.vision_tower.", "vision_tower.", "mtp.", "model.mtp.")


def is_folded_norm(name):
    return name.endswith(FOLDED_NORMS)


def text_config(cfg):
    return q38schema.text_config(cfg)


def quant(cfg):
    """(bits, group_size) of every quantized tensor."""
    q = cfg.get("quantization") or cfg.get("quantization_config") or {}
    for k, v in q.items():
        if isinstance(v, dict):
            raise ValueError(f"per-tensor quantization override {k}: not expected in the qwen4 layout")
    return int(q.get("bits", 4)), int(q.get("group_size", 64))


T = q38schema.T


def tensors(cfg):
    """Every text tensor of the Qwen4 MLX checkpoint (MLX base names).
    kind: "q" quantized (shape unquantized), "bf16"; role: resident /
    expert / ngram. `T.base` is the checkpoint name."""
    tc = text_config(cfg)
    H, V = tc["hidden_size"], tc["vocab_size"]
    hc, R = tc["hc_count"], tc["hc_lowrank"]
    HH = hc * H
    out = []

    def add(base, shape, kind, role="resident"):
        out.append(T(base, shape, kind, role))

    def gated_residual(p, combine=True):
        add(p + ".hc_norm.weight", [HH], "bf16")
        add(p + ".input_mix_weight_down", [R + (hc if combine else 0), HH], "q")
        add(p + ".input_mix_weight_up", [HH, R], "q")

    add("model.embed_tokens", [V, H], "q")
    gated_residual("model.hyper_connection_mixer", combine=False)
    nk, nv = tc["linear_num_key_heads"], tc["linear_num_value_heads"]
    dk, dv = tc["linear_key_head_dim"], tc["linear_value_head_dim"]
    conv_dim = 2 * nk * dk + nv * dv
    nh, nkv, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    ni, nik, idd = tc["indexer_n_heads"], tc["indexer_kv_heads"], tc["indexer_head_dim"]
    E, I, Is = tc["num_experts"], tc["moe_intermediate_size"], tc["shared_expert_intermediate_size"]
    ple = q38schema.ple_layers(tc)
    for i, lt in enumerate(tc["layer_types"]):
        p = f"model.layers.{i}."
        gated_residual(p + "attn_hyper_connection")
        gated_residual(p + "mlp_hyper_connection")
        if lt == "linear_attention":
            a = p + "linear_attn."
            add(a + "A_log", [nv], "bf16")
            add(a + "conv1d.weight", [conv_dim, tc["linear_conv_kernel_dim"], 1], "bf16")
            add(a + "dt_bias", [nv], "bf16")
            add(a + "in_proj_a", [nv, H], "q")
            add(a + "in_proj_b", [nv, H], "q")
            add(a + "in_proj_qkv", [conv_dim, H], "q")
            add(a + "in_proj_z", [nv * dv, H], "q")
            add(a + "norm.weight", [dv], "bf16")
            add(a + "out_proj", [H, nv * dv], "q")
        else:
            a = p + "self_attn."
            add(a + "q_proj", [nh * hd * 2, H], "q")
            add(a + "k_proj", [nkv * hd, H], "q")
            add(a + "v_proj", [nkv * hd, H], "q")
            add(a + "o_proj", [H, nh * hd], "q")
            add(a + "q_norm.weight", [hd], "bf16")
            add(a + "k_norm.weight", [hd], "bf16")
            add(a + "indexer.index_qk_proj", [(ni + nik) * idd, H], "q")
            add(a + "indexer.q_layernorm.weight", [idd], "bf16")
            add(a + "indexer.k_layernorm.weight", [idd], "bf16")
        mp = p + "mlp."
        add(mp + "gate.weight", [E, H], "bf16")
        add(mp + "shared_expert_gate", [1, H], "q")
        add(mp + "shared_expert.gate_proj", [Is, H], "q")
        add(mp + "shared_expert.up_proj", [Is, H], "q")
        add(mp + "shared_expert.down_proj", [H, Is], "q")
        add(mp + "switch_mlp.gate_proj", [E, I, H], "q", "expert")
        add(mp + "switch_mlp.up_proj", [E, I, H], "q", "expert")
        add(mp + "switch_mlp.down_proj", [E, H, I], "q", "expert")
        if i in ple:
            pp = p + "ple."
            D = tc["ple_embed_dim"]
            heads = (tc["ngram_size"] - 1) * tc["heads_per_ngram"]
            add(pp + "conv1d.weight", [HH, tc["ple_conv_kernel_size"], 1], "bf16")
            add(pp + "key_proj", [HH, D], "q")
            add(pp + "value_proj", [H, D], "q")
            add(pp + "norm_conv.weight", [HH], "bf16")
            add(pp + "norm_key.weight", [HH], "bf16")
            add(pp + "norm_query.weight", [HH], "bf16")
            sizes, _, _, _ = q38schema.ngram_vocab(tc, ple.index(i))
            for h, s in enumerate(sizes):
                add(pp + f"ple_embedding.ngram_embedding.{h}", [s, D // heads], "q", "ngram")
    add("lm_head", [V, H], "q")
    return out


def stored(cfg, t):
    """[(MLX name, safetensors dtype, stored shape)] of a logical tensor."""
    if t.kind == "bf16":
        return [(t.base, "BF16", t.shape)]
    bits, g = quant(cfg)
    *lead, n_in = t.shape
    assert n_in % g == 0 and (n_in * bits) % 32 == 0, f"{t.base}: in {n_in} vs group {g}"
    return [(t.base + ".weight", "U32", lead + [n_in * bits // 32]),
            (t.base + ".scales", "BF16", lead + [n_in // g]),
            (t.base + ".biases", "BF16", lead + [n_in // g])]


def is_skipped(name):
    return name.startswith(SKIP_PREFIXES)


def check_index(cfg, weight_map):
    want = {n for t in tensors(cfg) for n, _, _ in stored(cfg, t)}
    have = {n for n in weight_map if not is_skipped(n)}
    return sorted(want - have), sorted(have - want)


def check_headers(cfg, headers):
    """headers: {name: {dtype, shape}} of every tensor. Returns mismatches."""
    bad = []
    for t in tensors(cfg):
        for n, dt, shape in stored(cfg, t):
            h = headers.get(n)
            if h is None:
                bad.append(f"{n}: missing")
            elif h["dtype"] != dt or list(h["shape"]) != list(shape):
                bad.append(f"{n}: {h['dtype']} {h['shape']}, derived {dt} {shape}")
    return bad


# --- the Flash-Next view -------------------------------------------------------

def unfold_norm(v_bf16):
    """BF16 bits of `1 + w` -> BF16 bits of `w`, and whether `1 + w`
    comes back exactly (in f32, as the engine and the reference add the
    1 back)."""
    v = mlx_io.bf16_to_f32(v_bf16)
    w = mlx_io.f32_to_bf16(v - np.float32(1.0))
    exact = bool(np.array_equal(mlx_io.bf16_to_f32(w) + np.float32(1.0), v))
    return w, exact


def split_rows(arr, R):
    """A fused [R + hc, ...] tensor -> (mix down [R, ...], block inject [hc, ...])."""
    return arr[:R], arr[R:]


def ngram_constants(tc, ple_layer_index=0):
    """(layer_multipliers, head sizes, head offsets, total, padded) as
    transformers derives them (`_build_layer_multipliers`, the per-head
    primes)."""
    sizes, offsets, total, padded = q38schema.ngram_vocab(tc, ple_layer_index)
    return build_layer_multipliers(tc["vocab_size"], tc["ngram_size"], ple_layer_index,
                                   tc.get("seed", 1234)), sizes, offsets, total, padded


_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15


def _splitmix64(v):
    v = (v + _GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def build_layer_multipliers(unigram_vocab_size, ngram_size, ple_layer_index, seed):
    """transformers' `_build_layer_multipliers` (verbatim math)."""
    max_long = (1 << 63) - 1
    half_bound = max(1, (max_long // max(unigram_vocab_size, 1)) // 2)
    base_seed = seed + 10007 * ple_layer_index
    return [2 * (_splitmix64((base_seed + _GAMMA * (i + 1)) & _MASK64) % half_bound) + 1
            for i in range(ngram_size)]


def size_report(cfg, expert_align=16384):
    tc = text_config(cfg)
    by = {"resident": 0, "expert": 0, "ngram": 0}
    for t in tensors(cfg):
        by[t.role] += sum(q38schema.nbytes(d, s) for _, d, s in stored(cfg, t))
    bits, g = quant(cfg)
    H, I = tc["hidden_size"], tc["moe_intermediate_size"]
    es = 3 * (I * H * bits // 8 + 2 * 2 * I * (H // g))
    stride = q38schema.round_up(es, expert_align) if expert_align else es
    L, E = tc["num_hidden_layers"], tc["num_experts"]
    m, sizes, _, total, padded = ngram_constants(tc)
    heads = len(sizes)
    D = tc["ple_embed_dim"] // heads
    rb = D * bits // 8 + 4 * (D // g)
    gib = 2 ** 30
    return "\n".join([
        f"quantization: {bits}-bit group {g}; router BF16",
        f"expert blob: {es} B, stride {stride} B; {L} x {E} -> {L * E * stride / gib:.2f} GiB",
        f"resident: {by['resident'] / gib:.3f} GiB",
        f"n-gram: {heads} heads, sizes {sizes[0]}..{sizes[-1]}, total {total} rows (padded {padded}), "
        f"dim {D}, {rb} B/row -> MFNG {(4096 + padded * rb) / gib:.2f} GiB; multipliers {m}",
        f"total: {(by['resident'] + L * E * stride + 4096 + padded * rb) / gib:.2f} GiB",
    ])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--index")
    ap.add_argument("--headers", help="JSON {name: {dtype, shape}} of every tensor (shard headers)")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    print(size_report(cfg))
    fail = False
    if a.index:
        missing, extra = check_index(cfg, json.load(open(a.index))["weight_map"])
        print(f"index check: {len(missing)} missing, {len(extra)} extra")
        for n in missing[:10] + extra[:10]:
            print("  ", n)
        fail |= bool(missing or extra)
    if a.headers:
        bad = check_headers(cfg, json.load(open(a.headers)))
        print(f"header check: {len(bad)} mismatches")
        for b in bad[:10]:
            print("  ", b)
        fail |= bool(bad)
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
