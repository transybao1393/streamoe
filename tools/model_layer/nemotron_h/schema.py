#!/usr/bin/env python3
"""Tensor schema of Nemotron-H (`model_type: nemotron_h`) in MLX and in streamoe.

    python3 -I schema.py --config <config.json> [--index <model.safetensors.index.json>]

prints every size (source, converted, per expert) and, with --index,
checks that the index holds exactly the tensors the config implies.
NumPy is not needed here.

Stage 1 is the 30B-A3B layout (NVIDIA-Nemotron-3-Nano-30B-A3B,
Nemotron-Cascade, 3.5 Lightning-30B-A3B): a hybrid stack of Mamba-2
(`M`), routed-MoE (`E`) and attention (`*`) blocks given by
`hybrid_override_pattern`. Every block is `x + mixer(rms_norm(x))`;
there is no separate MLP. Not supported yet (check_supported stops):
dense MLP blocks (`-`), the latent MoE of Super / Ultra
(`moe_latent_size`), group-limited routing (`n_group > 1`), biases on
the projections.

MLX layout (`mlx-community/NVIDIA-Nemotron-3-Nano-30B-A3B-4bit`).
Quantized tensors are three entries, `<base>.weight` (U32, codes
packed low bits first), `<base>.scales` and `<base>.biases` (BF16, one
per group of the input axis):

    backbone.embeddings                       q  [V, H]
    lm_head                                   q  [V, H]   (absent if tied)
    backbone.norm_f.weight                       [H]
    backbone.layers.{i}.norm.weight              [H]
    Mamba-2 (M), mixer.:
      in_proj                                 q  [I + C + nh, H]   rows [z (I) | xBC (C) | dt (nh)]
      conv1d.weight                              [C, K, 1]  depthwise; conv1d.bias [C]
      A_log                                      [nh]  F32
      D, dt_bias                                 [nh]
      norm.weight                                [I]   gated RMS norm per group of I / ng
      out_proj                                q  [H, I]
    attention (*), mixer.:
      q_proj q [nq*hd, H]; k_proj, v_proj q [nkv*hd, H]; o_proj q [H, nq*hd]   (no RoPE)
    MoE (E), mixer.:
      gate.weight                                [E, H]  BF16, unquantized (the router)
      gate.e_score_correction_bias               [E]     F32
      shared_experts.up_proj q [S, H]; down_proj q [H, S]   ReLU^2
      switch_mlp.fc1 q [E, MI, H]; fc2 q [E, H, MI]         ReLU^2, no gate

with I = mamba_num_heads * mamba_head_dim, C = I + 2 * n_groups *
ssm_state_size.

streamoe layout: `backbone.embeddings` -> `model.embed_tokens`,
`backbone.norm_f` -> `model.norm`, `backbone.layers.{i}.norm` ->
`model.layers.{i}.input_layernorm` (what the open-time variant probe
reads), `backbone.layers.{i}.mixer.*` -> `model.layers.{i}.mixer.*`.
`in_proj` stays fused (the engine reads its z / xBC / dt columns at
offsets). The conv weight becomes F32 `[C, K]`; conv bias, A_log, D,
dt_bias and the correction bias are F32 (exact from BF16); the norms
and the router stay BF16. Routed experts of the MoE layers go to
root/packed_experts/layer_XX.bin (XX the absolute layer index; no file
for the other layers), expert e at e * expert_size: [fc1 w|s|b, fc2
w|s|b] (two blocks: `EXPERT_BLOCKS` = 2 in the engine).
"""

import argparse
import json
import sys
from collections import namedtuple

# kind: "q" quantized, "f" float (dtype = source dtype), "e" routed-expert component.
Tensor = namedtuple("Tensor", "base kind shape bits group dtype")

MODEL_TYPE = "nemotron_h"
EXPERT_PROJ = ("fc1", "fc2")
# Unquantized engine tensors stored F32 (the rest stay BF16).
F32_SUFFIXES = (".conv1d.weight", ".conv1d.bias", ".A_log", ".D", ".dt_bias", ".e_score_correction_bias")


def text_config(cfg):
    return cfg.get("text_config", cfg)


def pattern(cfg):
    tc = text_config(cfg)
    p = tc.get("hybrid_override_pattern")
    if p is None:
        m = {"full_attention": "*", "attention": "*", "linear_attention": "M", "mamba": "M", "moe": "E",
             "mlp": "-"}
        p = [m[t] for t in (tc.get("layers_block_type") or tc.get("layer_types"))]
    return list(p)


def dims(cfg):
    tc = text_config(cfg)
    pat = pattern(cfg)
    H = tc["hidden_size"]
    nh, mhd = tc["mamba_num_heads"], tc["mamba_head_dim"]
    ng, ds = tc["n_groups"], tc["ssm_state_size"]
    I = nh * mhd
    C = I + 2 * ng * ds
    nq = tc["num_attention_heads"]
    return {
        "H": H, "L": len(pat), "V": tc["vocab_size"], "pattern": pat,
        "nq": nq, "nkv": tc["num_key_value_heads"], "hd": tc.get("head_dim") or H // nq,
        "mh": nh, "mhd": mhd, "ng": ng, "ds": ds, "K": tc["conv_kernel"], "I": I, "C": C,
        "proj": I + C + nh,
        "E": tc["n_routed_experts"], "topk": tc["num_experts_per_tok"],
        "MI": tc["moe_intermediate_size"], "S": tc["moe_shared_expert_intermediate_size"],
        "tied": bool(cfg.get("tie_word_embeddings", tc.get("tie_word_embeddings", False))),
    }


def moe_layers(cfg):
    return [i for i, c in enumerate(pattern(cfg)) if c == "E"]


def check_supported(cfg):
    tc = text_config(cfg)
    bad = []
    if tc.get("model_type", cfg.get("model_type")) != MODEL_TYPE:
        bad.append(f"model_type {tc.get('model_type')!r}, expected {MODEL_TYPE!r}")
        return bad
    pat = pattern(cfg)
    if set(pat) - set("ME*"):
        bad.append(f"layer kinds {sorted(set(pat) - set('ME*'))} (only M, E, * are supported)")
    if tc.get("moe_latent_size"):
        bad.append("latent MoE (moe_latent_size): Nemotron-H Super / Ultra, stage 2")
    if (tc.get("n_group") or 1) > 1 and tc.get("topk_group") != tc.get("n_group"):
        bad.append("group-limited routing (n_group > 1)")
    for k in ("mamba_proj_bias", "attention_bias", "mlp_bias", "use_bias"):
        if tc.get(k):
            bad.append(f"{k} true")
    if not tc.get("use_conv_bias", True):
        bad.append("use_conv_bias false")
    if (tc.get("n_shared_experts") or 0) != 1:
        bad.append(f"n_shared_experts {tc.get('n_shared_experts')} (expected 1)")
    lim = tc.get("time_step_limit")
    if lim is not None and (float(lim[0]) != 0.0 or float(lim[1]) != float("inf")):
        bad.append(f"time_step_limit {lim} (the engine clips to [0, inf))")
    if not tc.get("norm_topk_prob", True):
        bad.append("norm_topk_prob false")
    d = dims(cfg)
    if d["mh"] % d["ng"] or d["I"] % d["ng"]:
        bad.append("mamba heads / groups do not divide")
    if d["ds"] % 32:
        bad.append(f"ssm_state_size {d['ds']} (the kernel needs a multiple of 32)")
    if d["K"] != 4:
        bad.append(f"conv_kernel {d['K']} (the kernel is 4-tap)")
    return bad


def quant(cfg):
    return cfg.get("quantization") or cfg.get("quantization_config") or {}


def bits_group(cfg, base):
    q = quant(cfg)
    o = q.get(base)
    if isinstance(o, dict):
        return int(o["bits"]), int(o["group_size"])
    return int(q.get("bits", 4)), int(q.get("group_size", 64))


def mlx_tensors(cfg):
    """Every tensor of the MLX checkpoint (quantized ones as one entry)."""
    d = dims(cfg)
    H = d["H"]
    out = []

    def q(base, shape, kind="q"):
        b, g = bits_group(cfg, base)
        out.append(Tensor(base, kind, list(shape), b, g, None))

    def f(base, shape, dtype="BF16"):
        out.append(Tensor(base, "f", list(shape), None, None, dtype))

    q("backbone.embeddings", [d["V"], H])
    if not d["tied"]:
        q("lm_head", [d["V"], H])
    f("backbone.norm_f.weight", [H])
    for i, kind in enumerate(d["pattern"]):
        p = f"backbone.layers.{i}."
        f(p + "norm.weight", [H])
        m = p + "mixer."
        if kind == "M":
            q(m + "in_proj", [d["proj"], H])
            f(m + "conv1d.weight", [d["C"], d["K"], 1])
            f(m + "conv1d.bias", [d["C"]])
            f(m + "A_log", [d["mh"]], "F32")
            f(m + "D", [d["mh"]])
            f(m + "dt_bias", [d["mh"]])
            f(m + "norm.weight", [d["I"]])
            q(m + "out_proj", [H, d["I"]])
        elif kind == "*":
            q(m + "q_proj", [d["nq"] * d["hd"], H])
            q(m + "k_proj", [d["nkv"] * d["hd"], H])
            q(m + "v_proj", [d["nkv"] * d["hd"], H])
            q(m + "o_proj", [H, d["nq"] * d["hd"]])
        elif kind == "E":
            f(m + "gate.weight", [d["E"], H])
            f(m + "gate.e_score_correction_bias", [d["E"]], "F32")
            q(m + "shared_experts.up_proj", [d["S"], H])
            q(m + "shared_experts.down_proj", [H, d["S"]])
            q(m + "switch_mlp.fc1", [d["E"], d["MI"], H], "e")
            q(m + "switch_mlp.fc2", [d["E"], H, d["MI"]], "e")
    return out


def q_entries(t):
    """(name, dtype, shape) of the safetensors entries of a quantized tensor."""
    *lead, n_in = t.shape
    assert n_in % t.group == 0 and (n_in * t.bits) % 32 == 0, f"{t.base}: in {n_in} vs group {t.group}"
    return [(t.base + ".weight", "U32", lead + [n_in * t.bits // 32]),
            (t.base + ".scales", "BF16", lead + [n_in // t.group]),
            (t.base + ".biases", "BF16", lead + [n_in // t.group])]


def entries(t):
    if t.kind in ("q", "e"):
        return q_entries(t)
    return [(t.base, t.dtype, t.shape)]


def nbytes(dtype, shape):
    n = {"U32": 4, "F32": 4, "BF16": 2, "F16": 2}[dtype]
    for s in shape:
        n *= s
    return n


def engine_name(src):
    """streamoe tensor name of an MLX source entry name."""
    if src.startswith("backbone.embeddings."):
        return "model.embed_tokens." + src[len("backbone.embeddings."):]
    if src == "backbone.norm_f.weight":
        return "model.norm.weight"
    if src.startswith("backbone.layers."):
        rest = src[len("backbone.layers."):]
        i, tail = rest.split(".", 1)
        if tail == "norm.weight":
            return f"model.layers.{i}.input_layernorm.weight"
        return f"model.layers.{i}.{tail}"
    return src


def engine_dtype_shape(src, dt, shape):
    if src.endswith(F32_SUFFIXES):
        if src.endswith(".conv1d.weight"):
            return "F32", shape[:2]
        return "F32", shape
    return dt, shape


def engine_tensors(cfg):
    """Every tensor the converter writes to model_weights.bin, as
    (name, dtype, shape, bits, group, source name), in manifest order.
    Experts are separate (expert_layout)."""
    d = dims(cfg)
    out = []
    for t in mlx_tensors(cfg):
        if t.kind == "e":
            continue
        for name, dt, shape in entries(t):
            edt, eshape = engine_dtype_shape(name, dt, shape)
            q = dt == "U32"
            out.append((engine_name(name), edt, eshape, t.bits if q else None, t.group if q else None, name))
    if d["tied"]:
        for name, dt, shape, b, g, src in list(out):
            if name.startswith("model.embed_tokens."):
                out.append(("lm_head." + name.split(".")[-1], dt, shape, b, g, None))
    return sorted(out, key=lambda x: x[0])


def expert_layout(cfg):
    """Component list ({name, offset, size, dtype, shape}) and expert size."""
    d = dims(cfg)
    comps, off = [], 0
    layer = moe_layers(cfg)[0]
    for p in EXPERT_PROJ:
        base = f"backbone.layers.{layer}.mixer.switch_mlp.{p}"
        b, g = bits_group(cfg, base)
        shape = [d["MI"], d["H"]] if p == "fc1" else [d["H"], d["MI"]]
        for name, dt, sh in q_entries(Tensor(base, "e", shape, b, g, None)):
            sz = nbytes(dt, sh)
            comps.append({"name": f"{p}.{name.rsplit('.', 1)[1]}", "offset": off, "size": sz,
                          "dtype": dt, "shape": sh})
            off += sz
    return comps, off


def check_index(cfg, weight_map):
    """Names the config implies vs the index: (missing, unexpected)."""
    want = {name for t in mlx_tensors(cfg) for name, _, _ in entries(t)}
    have = set(weight_map)
    unexpected = sorted(n for n in have - want if not n.startswith("mtp."))
    return sorted(want - have), unexpected


def report(cfg):
    d = dims(cfg)
    src = sum(nbytes(dt, sh) for t in mlx_tensors(cfg) for _, dt, sh in entries(t))
    res = sum(nbytes(dt, sh) for _, dt, sh, _, _, _ in engine_tensors(cfg))
    _, esz = expert_layout(cfg)
    nm = len(moe_layers(cfg))
    exp = esz * d["E"] * nm
    G = 1 << 30
    pat = "".join(d["pattern"])
    return "\n".join([
        f"layers {d['L']} ({pat.count('M')} Mamba-2, {nm} MoE, {pat.count('*')} attention), "
        f"hidden {d['H']}, experts {d['E']} top-{d['topk']}, vocab {d['V']}",
        f"source tensors: {src / G:.2f} GiB ({src:,} B)",
        f"artifacts/model_weights.bin: {res / G:.3f} GiB ({res:,} B, before 64 B alignment)",
        f"expert: {esz:,} B; per layer file {esz * d['E'] / G:.3f} GiB; all experts {exp / G:.2f} GiB",
        f"converted total: {(res + exp) / G:.2f} GiB",
    ])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--index")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    bad = check_supported(cfg)
    for b in bad:
        print("unsupported:", b)
    if bad:
        sys.exit(1)
    print(report(cfg))
    if a.index:
        wm = json.load(open(a.index))["weight_map"]
        missing, extra = check_index(cfg, wm)
        print(f"index: {len(wm)} entries, missing {len(missing)}, unexpected {len(extra)}")
        for n in missing[:10]:
            print("  missing", n)
        for n in extra[:10]:
            print("  unexpected", n)
        if missing or extra:
            sys.exit(1)


if __name__ == "__main__":
    main()
