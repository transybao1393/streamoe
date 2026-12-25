#!/usr/bin/env python3
"""The MLX reference for Nemotron-H: mlx-lm's own `nemotron_h` model
(mlx_lm 0.32.2, `mlx_lm/models/nemotron_h.py` + `ssm.py`), with the
checkpoint's weights dequantized to float32 and run in float32. Needs
MLX and mlx-lm (e.g. ~/models/mlx-venv/bin/python); NumPy for the
files.

    ~/models/mlx-venv/bin/python -I reference.py <mlx dir> --prompt 1,2,3 --decode 4

`load(dir)` builds `nemotron_h.Model` from config.json and loads every
tensor of the shards: quantized ones dequantized in f32 (affine, the
config's group / bits), the rest promoted to f32. The prefill runs
through the cache like `mlx_lm generate` (its Mamba-2 layers take the
chunked SSD form, `ssm_attn`, 256 tokens per step; decode takes the
one-step Metal kernel), and `run_greedy` feeds the argmax token back.
`recompute` runs the whole sequence without a cache (chunked SSD all
the way), which checks the two SSM forms against each other.

Routing margins: `record_routing()` wraps `MoEGate` so the gap between
the k-th and (k+1)-th biased score of every token and layer is kept;
a tiny model whose gaps are near rounding noise would make the engine's
expert choice differ from the reference for no fault of either.
"""

import argparse
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import schema  # noqa: E402

import mlx.core as mx  # noqa: E402
from mlx_lm.models import nemotron_h  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mlx_io = _load("nh_mlx_io", os.path.join(HERE, "..", "qwen3_next", "mlx_io.py"))


def shard_files(model_dir):
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(idx):
        return sorted(set(json.load(open(idx))["weight_map"].values()))
    return ["model.safetensors"]


def f32_weights(model_dir, cfg):
    """{mlx-lm parameter name: float32 np.ndarray}."""
    raw = {}
    for f in shard_files(model_dir):
        sf = mlx_io.SafeFile(os.path.join(model_dir, f))
        for n in sf.names():
            raw[n] = (sf.dtype(n), sf.array(n))
    out = {}
    for t in schema.mlx_tensors(cfg):
        if t.kind in ("q", "e"):
            w = raw[t.base + ".weight"]
            if (t.base + ".scales") in raw:
                a = mlx_io.affine_dequantize(w[1], raw[t.base + ".scales"][1], raw[t.base + ".biases"][1],
                                             t.group, t.bits)
            else:
                a = mlx_io.bf16_to_f32(w[1]) if w[0] == "BF16" else w[1].astype(np.float32)
            out[t.base + ".weight"] = a
        else:
            dt, a = raw[t.base]
            out[t.base] = mlx_io.bf16_to_f32(a) if dt == "BF16" else a.astype(np.float32)
    return out


def load(model_dir):
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    tc = schema.text_config(cfg)
    args = nemotron_h.ModelArgs.from_dict(tc)
    model = nemotron_h.Model(args)
    w = f32_weights(model_dir, cfg)
    w = model.sanitize({k: mx.array(v) for k, v in w.items()})
    model.load_weights(list(w.items()), strict=True)
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    return model, cfg


_MARGINS = []


def record_routing():
    """Keep every token's top-k score gap (see the module doc)."""
    orig = nemotron_h.MoEGate.__call__

    def call(self, x):
        s = mx.sigmoid(x.astype(mx.float32) @ self.weight.T.astype(mx.float32)) + self.e_score_correction_bias
        srt = np.sort(np.array(s.reshape(-1, s.shape[-1])), axis=-1)[:, ::-1]
        _MARGINS.append(float((srt[:, self.top_k - 1] - srt[:, self.top_k]).min()))
        return orig(self, x)

    nemotron_h.MoEGate.__call__ = call
    return _MARGINS


def run_greedy(model, ids, decode):
    """(prefill logits [T, V], decode tokens [decode], decode logits
    [decode, V]): decode logits k are after feeding token k, token 0
    the argmax of the last prefill row."""
    cache = model.make_cache()
    pl = model(mx.array([ids]), cache=cache)[0].astype(mx.float32)
    mx.eval(pl)
    toks, dl = [], []
    tok = int(mx.argmax(pl[-1]).item())
    for _ in range(decode):
        toks.append(tok)
        l = model(mx.array([[tok]]), cache=cache)[0, -1].astype(mx.float32)
        mx.eval(l)
        dl.append(np.array(l))
        tok = int(mx.argmax(l).item())
    return np.array(pl), toks, np.stack(dl) if dl else np.zeros((0, pl.shape[-1]), np.float32)


def recompute(model, ids):
    """Logits of every position, the whole sequence at once, no cache."""
    out = model(mx.array([ids]))[0].astype(mx.float32)
    mx.eval(out)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir")
    ap.add_argument("--prompt", default="1,2,3,4")
    ap.add_argument("--decode", type=int, default=4)
    a = ap.parse_args()
    model, _ = load(a.model_dir)
    ids = [int(x) for x in a.prompt.split(",")]
    pl, toks, dl = run_greedy(model, ids, a.decode)
    full = recompute(model, ids + toks)
    rows = np.concatenate([pl, dl])
    print("prefill argmax:", pl.argmax(-1).tolist())
    print("greedy:", toks)
    print(f"cache vs recompute max |diff| {np.abs(full - rows).max():.2e}")


if __name__ == "__main__":
    main()
