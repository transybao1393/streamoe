#!/usr/bin/env python3
"""Make a tiny random-weight Nemotron-H in the MLX 4-bit layout, and its
golden outputs from the MLX reference (reference.py). Needs MLX and
mlx-lm (~/models/mlx-venv/bin/python).

    ~/models/mlx-venv/bin/python -I make_tiny.py --out DIR [--seed 7] [--name tiny]

The shapes are the `model-nemotron-h-tiny` build's
(crates/streammoe/src/riir/variants.rs and
model_layer/nemotron_h/config.rs; keep the three in step): hidden 256,
8 layers `MEM*EM*E` (3 Mamba-2, 3 MoE, 2 attention), the real per-head
dims (Mamba-2 heads of 64 with a 128-wide state and 4-tap conv,
attention heads of 128, NoPE), 8 Mamba heads in 2 groups, 4 / 2
attention heads, 16 experts top-6 (the real top-k) of width 128 with a
256-wide shared expert, the sigmoid router with a correction bias,
renormalized and scaled by 2.5, vocab 1024.

Writes, under DIR/<name>/:

    mlx-4bit/   config.json, 3 shards + index (one expert component in
                another shard than its layer's others), tokenizer.json
    goldens.safetensors, goldens.json
                q4.p{i}.{input_ids, prefill_logits, decode_tokens, decode_logits}:
                the reference on the 4-bit weights dequantized in f32;
                decode_logits[k] are the logits after feeding
                decode_tokens[k], decode_tokens[0] the argmax of the
                last prefill row.

Then `python3 -I convert.py --source DIR/tiny/mlx-4bit --out DIR/tiny/streammoe`
and point `STREAMMOE_NH_TINY` at DIR/tiny for the `model-nemotron-h-tiny`
tests. The prompts (7, 40 and 300 tokens) cross the reference's 256-token
SSD step and the engine's prefill chunks.
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reference  # noqa: E402
import schema  # noqa: E402

mlx_io = reference.mlx_io

V = 1024
EOS = 1023
BOS = 1022
DECODE = 6

TINY = {
    "architectures": ["NemotronHForCausalLM"],
    "model_type": "nemotron_h",
    "vocab_size": V,
    "hidden_size": 256,
    "intermediate_size": 512,
    "max_position_embeddings": 4096,
    "hybrid_override_pattern": "MEM*EM*E",
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "attention_bias": False,
    "mamba_num_heads": 8,
    "mamba_head_dim": 64,
    "mamba_proj_bias": False,
    "ssm_state_size": 128,
    "conv_kernel": 4,
    "n_groups": 2,
    "chunk_size": 128,
    "mlp_bias": False,
    "use_bias": False,
    "use_conv_bias": True,
    "layer_norm_epsilon": 1e-5,
    "n_routed_experts": 16,
    "num_experts_per_tok": 6,
    "moe_intermediate_size": 128,
    "moe_shared_expert_intermediate_size": 256,
    "n_shared_experts": 1,
    "n_group": 1,
    "topk_group": 1,
    "norm_topk_prob": True,
    "routed_scaling_factor": 2.5,
    "time_step_limit": [0.0, float("inf")],
    "rope_theta": 10000,
    "tie_word_embeddings": False,
    "bos_token_id": BOS,
    "eos_token_id": EOS,
    "pad_token_id": 0,
}


def prompts(seed):
    rng = np.random.RandomState(1000 + seed)
    return [
        [17, 512, 3, 999, 64, 64, 128],
        [int(x) for x in rng.randint(0, V - 2, size=40)],
        [int(x) for x in rng.randint(0, V - 2, size=300)],
    ]


def tiny_config(quantized):
    cfg = dict(TINY)
    if quantized:
        cfg["quantization"] = {"group_size": 64, "bits": 4, "mode": "affine"}
        cfg["quantization_config"] = dict(cfg["quantization"])
    return cfg


def random_weights(cfg, seed):
    """{MLX name (quantized ones by base): float32, BF16-exact}."""
    rng = np.random.RandomState(seed)
    d = schema.dims(cfg)
    out = {}
    for t in schema.mlx_tensors(cfg):
        n, shape = t.base, t.shape
        if t.kind in ("q", "e"):
            std = 1.0 / np.sqrt(shape[-1])
            if n.endswith("embeddings"):
                std = 1.0
            w = rng.randn(*shape) * std
        elif n.endswith("gate.weight"):
            w = rng.randn(*shape) * 3.0 / np.sqrt(shape[-1])    # spread the router scores
        elif n.endswith("e_score_correction_bias"):
            w = 0.2 * rng.randn(*shape)
        elif n.endswith("norm.weight") or n.endswith("norm_f.weight"):
            w = 1.0 + 0.1 * rng.randn(*shape)
        elif n.endswith("conv1d.weight"):
            w = rng.randn(*shape) * 0.4
        elif n.endswith("conv1d.bias"):
            w = 0.1 * rng.randn(*shape)
        elif n.endswith("A_log"):
            w = np.log(rng.uniform(1.0, 16.0, size=shape))
        elif n.endswith("dt_bias"):
            dt = np.exp(rng.uniform(np.log(0.01), np.log(0.5), size=shape))
            w = dt + np.log(-np.expm1(-dt))                     # softplus^-1
        elif n.endswith(".D"):
            w = 1.0 + 0.2 * rng.randn(*shape)
        else:
            raise ValueError(f"no init for {n}")
        out[n] = mlx_io.round_bf16(w.astype(np.float32))
    assert d["L"] == len(TINY["hybrid_override_pattern"])
    return out


def quantized(cfg, w):
    bits, g = 4, 64
    res = {}
    for t in schema.mlx_tensors(cfg):
        a = w[t.base]
        if t.kind in ("q", "e"):
            q, s, b = mlx_io.affine_quantize(a, g, bits)
            res[t.base + ".weight"] = ("U32", q)
            res[t.base + ".scales"] = ("BF16", s)
            res[t.base + ".biases"] = ("BF16", b)
        elif t.dtype == "F32":
            res[t.base] = ("F32", a)
        else:
            res[t.base] = ("BF16", mlx_io.f32_to_bf16(a))
    return res


def write_sharded(out_dir, tensors, n_shards=3, force_last=()):
    """MLX-style shards + index. Names containing one of `force_last`
    go to the last shard, so a layer's expert components span two."""
    names = sorted(tensors)
    size = lambda n: tensors[n][1].nbytes
    budget = sum(size(n) for n in names) / n_shards
    assign, acc, shard = {}, 0, 0
    for n in names:
        if any(f in n for f in force_last):
            assign[n] = n_shards - 1
            continue
        if acc > budget * (shard + 1) and shard < n_shards - 1:
            shard += 1
        assign[n] = shard
        acc += size(n)
    weight_map = {}
    for s in range(n_shards):
        fname = f"model-{s + 1:05d}-of-{n_shards:05d}.safetensors"
        part = {n: tensors[n] for n in names if assign[n] == s}
        mlx_io.write_safetensors(os.path.join(out_dir, fname), part, metadata={"format": "mlx"})
        weight_map.update({n: fname for n in part})
    json.dump({"metadata": {"total_size": sum(size(n) for n in names)}, "weight_map": weight_map},
              open(os.path.join(out_dir, "model.safetensors.index.json"), "w"), indent=1)


def tiny_tokenizer():
    vocab = {f"t{i}": i for i in range(V - 2)}
    added = [{"id": BOS, "content": "<|bos|>", "special": True}, {"id": EOS, "content": "<|eos|>", "special": True}]
    return {"version": "1.0", "added_tokens": added, "model": {"type": "BPE", "vocab": vocab, "merges": []}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="tiny")
    ap.add_argument("--seed", type=int, default=7)  # 7: widest routing margin of seeds 0-8
    a = ap.parse_args()
    root = os.path.join(os.path.expanduser(a.out), a.name)
    cfg = tiny_config(True)
    w = random_weights(cfg, a.seed)
    d4 = os.path.join(root, "mlx-4bit")
    os.makedirs(d4, exist_ok=True)
    json.dump(cfg, open(os.path.join(d4, "config.json"), "w"), indent=1)
    write_sharded(d4, quantized(cfg, w), force_last=("layers.1.mixer.switch_mlp.fc2",))
    json.dump(tiny_tokenizer(), open(os.path.join(d4, "tokenizer.json"), "w"))
    wm = json.load(open(os.path.join(d4, "model.safetensors.index.json")))["weight_map"]
    missing, extra = schema.check_index(cfg, wm)
    assert not missing and not extra, (missing[:5], extra[:5])

    margins = reference.record_routing()
    model, _ = reference.load(d4)
    ps = prompts(a.seed)
    goldens, meta = {}, {"config": cfg, "prompts": ps, "decode_steps": DECODE, "prompt_stats": [],
                         "notes": "decode_logits[k] are the logits after feeding decode_tokens[k]; "
                                  "decode_tokens[0] is the argmax of prefill_logits[-1]. MLX nemotron_h "
                                  "(mlx_lm 0.32.2) in float32 on the 4-bit weights dequantized."}
    for i, ids in enumerate(ps):
        margins.clear()
        pl, toks, dl = reference.run_greedy(model, ids, DECODE)
        route = min(margins)
        full = reference.recompute(model, ids + toks)
        rows = np.concatenate([pl, dl])
        diff = float(np.abs(full - rows).max() / np.abs(rows).max())
        top2 = np.sort(rows, axis=-1)[:, -2:]
        meta["prompt_stats"].append({"tokens": len(ids), "route_margin": route,
                                     "cache_vs_recompute_rel": diff,
                                     "argmax_margin": float((top2[:, 1] - top2[:, 0]).min())})
        k = lambda f: f"q4.p{i}.{f}"
        goldens[k("input_ids")] = np.array(ids, np.int64)
        goldens[k("prefill_logits")] = pl.astype(np.float32)
        goldens[k("decode_tokens")] = np.array(toks, np.int64)
        goldens[k("decode_logits")] = dl.astype(np.float32)
        print(f"prompt {i} ({len(ids)} tokens): routing margin {route:.2e}, cache (chunked prefill + "
              f"steps) vs recompute rel {diff:.2e}, decode {toks}")
    mlx_io.write_safetensors(os.path.join(root, "goldens.safetensors"), goldens)
    json.dump(meta, open(os.path.join(root, "goldens.json"), "w"), indent=1)
    print(f"wrote {root}")


if __name__ == "__main__":
    main()
