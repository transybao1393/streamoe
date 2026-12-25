#!/usr/bin/env python3
"""The pure-torch Qwen4 reference: `../qwen3_8_flash_next/reference.py`
(the transformers `qwen4_exp` text model, which `qwen4_moe` reuses
unchanged) loaded from a checkpoint in the Qwen4 MLX layout
(`layout.py`). Needs torch; no transformers.

    python3 -I reference.py <mlx dir> --prompt 1,2,3 --decode 4

`load_mlx(dir)` turns the Qwen4 layout back into transformers' names
and values: quantized tensors dequantized in float32 (group 64), the
fused mix-down rows split into `input_mix_weight_down` (first R) and
`block_inject_weight` (last hc), folded norms unfolded (`v - 1` in
f32, so the model's `1 + w` gives `v` back exactly), the BF16 router
as `mlp.gate.weight`, the per-head n-gram tables concatenated in head
order and zero-padded to the padded vocabulary (head h at its
transformers offset). Works on unquantized copies too (BF16 / F32,
quantized tensors stored as `.weight` only).

Checked against the official code: transformers 5.27.1's
`models/qwen4_moe/modular_qwen4_moe.py` subclasses the `qwen4_exp`
classes without changes; `qwen4_exp`'s math there matches the 5.8
copy reference.py ports, except refactors with the same result (the
QSA indexer's block selection rewritten around
`prepare_compression_groups` / `select_compression_indices` — the
same complete-block mean keys at the block's first position, ReLU
head-sum scores, `budget / ratio` blocks plus the partial tail block;
the causal conv taking a `dilation`; grouped value heads repeated
inside the delta rule instead of before it).
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import layout  # noqa: E402  (puts ../qwen3_8_flash_next on sys.path)
import mlx_io  # noqa: E402
import reference as q38ref  # noqa: E402  (../qwen3_8_flash_next/reference.py)


def hf_state_dict(cfg, get, dtype=torch.float32):
    tc = layout.text_config(cfg)
    bits, g = layout.quant(cfg)
    R = tc["hc_lowrank"]
    sd = {}
    for t in layout.tensors(cfg):
        if t.kind == "q":
            try:
                w = mlx_io.affine_dequantize(get(t.base + ".weight"), get(t.base + ".scales"),
                                             get(t.base + ".biases"), g, bits)
            except KeyError:
                w = get(t.base + ".weight")
                w = mlx_io.bf16_to_f32(w) if w.dtype == np.uint16 else w.astype(np.float32)
            name = t.base + ".weight"
        else:
            w = get(t.base)
            w = mlx_io.bf16_to_f32(w) if w.dtype == np.uint16 else w.astype(np.float32)
            name = t.base
        if layout.is_folded_norm(name):
            w = w - np.float32(1.0)
        if name.endswith("conv1d.weight"):
            w = np.ascontiguousarray(np.swapaxes(w, 1, 2))          # [C, K, 1] -> [C, 1, K]
        if name.endswith("_hyper_connection.input_mix_weight_down.weight"):
            down, inject = layout.split_rows(w, R)
            sd[name] = down
            sd[name.replace("input_mix_weight_down", "block_inject_weight")] = inject
            continue
        sd[name] = w
    out = {n: w for n, w in sd.items() if ".mlp.switch_mlp." not in n and ".ngram_embedding." not in n}
    for i in range(tc["num_hidden_layers"]):
        p = f"model.layers.{i}.mlp."
        gate, up, down = (sd[p + f"switch_mlp.{n}.weight"] for n in ("gate_proj", "up_proj", "down_proj"))
        out[p + "experts.gate_up_proj"] = np.concatenate([gate, up], axis=1)
        out[p + "experts.down_proj"] = down
    ple = layout.q38schema.ple_layers(tc)
    for li in ple:
        p = f"model.layers.{li}.ple.ple_embedding."
        mults, sizes, offsets, _, padded = layout.ngram_constants(tc, ple.index(li))
        heads = [sd[p + f"ngram_embedding.{h}.weight"] for h in range(len(sizes))]
        table = np.zeros((padded, heads[0].shape[1]), np.float32)
        for h, (s, o) in enumerate(zip(sizes, offsets)):
            assert heads[h].shape[0] == s
            table[o:o + s] = heads[h]
        out[p + "ngram_embedding.weight"] = table
        # The buffers the checkpoint dropped, from layout.py's port;
        # build_model compares them with the module's own.
        out[p + "layer_multipliers"] = np.array(mults, np.int64)
        out[p + "ngram_heads_vocab_sizes"] = np.array(sizes, np.int64)
        out[p + "ngram_heads_offsets"] = np.array(offsets, np.int64)
    return {k: (torch.from_numpy(np.ascontiguousarray(v)).to(dtype) if v.dtype != np.int64
                else torch.from_numpy(v)) for k, v in out.items()}


def load_mlx(model_dir, dtype=torch.float32):
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    if cfg.get("model_type") != layout.MODEL_TYPE:
        raise ValueError(f"model_type {cfg.get('model_type')!r}, expected {layout.MODEL_TYPE!r}")
    sd = hf_state_dict(cfg, q38ref.mlx_getter(model_dir), dtype)
    return q38ref.build_model(cfg, sd, dtype)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir")
    ap.add_argument("--prompt", default="1,2,3,4")
    ap.add_argument("--decode", type=int, default=4)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    model = load_mlx(a.model_dir)
    ids = torch.tensor([[int(x) for x in a.prompt.split(",")]], dtype=torch.long)
    pl, toks, _ = model.generate_greedy(ids, a.decode)
    print("prefill argmax:", pl.argmax(-1).tolist())
    print("greedy:", toks)


if __name__ == "__main__":
    main()
