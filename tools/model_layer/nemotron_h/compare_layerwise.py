#!/usr/bin/env python3
"""Layer-by-layer MLX reference for the real NVIDIA-Nemotron-3-Nano-30B-A3B,
from the streammoe files (the mlx-4bit safetensors were deleted after
conversion; the converter copies the 4-bit codes, scales and biases byte for
byte, so these are the checkpoint's own weights).

    nhdump <model dir> ids.txt 8 engine.bin 4      # the engine, cap 4 GiB (nhdump/)
    ~/models/mlx-venv/bin/python -I compare_layerwise.py <model dir> ids.txt engine.bin 8 [--out ref.npy]

ids.txt: the prompt ids, comma-separated (what nhdump read); engine.bin:
nhdump's rows ([prompt rows][decode rows][eval_prompt last row], f32 x
vocab); the decode tokens are re-derived from the engine rows (argmax), so
the reference runs teacher-forced over prompt + engine decode.

Each layer is mlx-lm's own `NemotronHBlock` (mlx_lm/models/nemotron_h.py)
in float32, built and loaded one at a time (weights dequantized with
`mx.dequantize`, f32 scales / biases), run over the whole sequence with no
cache (chunked SSD scan, causal attention), then freed. MoE layers use
mlx-lm's norm, router (`MoEGate`: sigmoid + correction bias, top 6,
normalized, x2.5) and shared expert; the routed experts are read from
root/packed_experts/layer_XX.bin only for the experts the router picked,
dequantized one at a time: fc2(relu(fc1 x)^2) times the router weight.
The LM head is dequantized 8,192 rows at a time. Peak memory ~1.5 GiB.
"""

import argparse
import json
import os
import resource
import sys
import time

import numpy as np

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import nemotron_h
from mlx_lm.models.base import create_attention_mask

GROUP, BITS = 64, 4


def bf16(u16):
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


class Weights:
    def __init__(self, model_dir):
        a = os.path.join(model_dir, "artifacts")
        self.man = json.load(open(os.path.join(a, "model_weights.json")))["tensors"]
        self.mm = np.memmap(os.path.join(a, "model_weights.bin"), dtype=np.uint8, mode="r")
        self.edir = os.path.join(model_dir, "root", "packed_experts")

    def raw(self, name):
        t = self.man[name]
        dt = {"U32": np.uint32, "F32": np.float32, "BF16": np.uint16}[t["dtype"]]
        return np.frombuffer(self.mm[t["offset"]:t["offset"] + t["size"]], dtype=dt).reshape(t["shape"])

    def f32(self, name):
        t = self.man[name]
        a = self.raw(name)
        return mx.array(bf16(a) if t["dtype"] == "BF16" else np.array(a, dtype=np.float32))

    def deq(self, base, rows=None):
        w, s, b = (self.raw(base + x) for x in (".weight", ".scales", ".biases"))
        if rows is not None:
            w, s, b = w[rows], s[rows], b[rows]
        return mx.dequantize(mx.array(np.ascontiguousarray(w)), mx.array(bf16(s)), mx.array(bf16(b)),
                             group_size=GROUP, bits=BITS)


def expert(w, layer, e, H, MI):
    """fc1 [MI, H], fc2 [H, MI] of expert e, f32 (schema.expert_layout)."""
    sz = MI * H // 2 + 2 * MI * (H // GROUP) * 2 + H * MI // 2 + 2 * H * (MI // GROUP) * 2
    with open(os.path.join(w.edir, f"layer_{layer:02d}.bin"), "rb") as f:
        f.seek(e * sz)
        buf = f.read(sz)
    o = 0

    def take(n, dt, shape):
        nonlocal o
        a = np.frombuffer(buf[o:o + n], dtype=dt).reshape(shape)
        o += n
        return a

    out = []
    for (r, c) in ((MI, H), (H, MI)):
        q = take(r * c // 2, np.uint32, (r, c // 8))
        s = take(r * (c // GROUP) * 2, np.uint16, (r, c // GROUP))
        b = take(r * (c // GROUP) * 2, np.uint16, (r, c // GROUP))
        out.append(mx.dequantize(mx.array(q), mx.array(bf16(s)), mx.array(bf16(b)), group_size=GROUP, bits=BITS))
    assert o == sz
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir")
    ap.add_argument("ids")
    ap.add_argument("engine_bin")
    ap.add_argument("n_decode", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.time()
    mx.set_cache_limit(256 << 20)
    cfg =json.load(open(os.path.join(a.model_dir, "mlx-4bit", "config.json")))
    args = nemotron_h.ModelArgs.from_dict(cfg)
    H, MI, V = args.hidden_size, args.moe_intermediate_size, args.vocab_size
    w = Weights(a.model_dir)
    ids = [int(x) for x in open(a.ids).read().strip().split(",")]
    eng = np.fromfile(a.engine_bin, dtype=np.float32).reshape(-1, V)
    n_p = len(ids)
    assert eng.shape[0] == n_p + a.n_decode + 1, eng.shape
    dec = [int(eng[n_p - 1 + k].argmax()) for k in range(a.n_decode)]
    seq = ids + dec
    T = len(seq)
    x = w.deq("model.embed_tokens", rows=np.array(seq))[None]  # [1, T, H]
    mx.eval(x)
    pat = args.hybrid_override_pattern
    for i, kind in enumerate(pat):
        p = f"model.layers.{i}."
        if kind == "E":
            # NemotronHBlock would allocate the stacked SwitchMLP (2 x 2.5 GB
            # f32, lazily); build the block's parts but the routed experts.
            blk = nn.Module()
            blk.norm = nn.RMSNorm(H, eps=args.layer_norm_epsilon)
            blk.mixer = nn.Module()
            blk.mixer.gate = nemotron_h.MoEGate(args)
            blk.mixer.shared_experts = nemotron_h.NemotronHMLP(args, args.moe_shared_expert_intermediate_size)
        else:
            blk = nemotron_h.NemotronHBlock(args, kind)
        ws = [("norm.weight", w.f32(p + "input_layernorm.weight"))]
        m = p + "mixer."
        if kind == "M":
            ws += [("mixer.in_proj.weight", w.deq(m + "in_proj")), ("mixer.out_proj.weight", w.deq(m + "out_proj")),
                   ("mixer.conv1d.weight", w.f32(m + "conv1d.weight")[..., None]),
                   ("mixer.conv1d.bias", w.f32(m + "conv1d.bias"))]
            ws += [(f"mixer.{n}", w.f32(m + n)) for n in ("A_log", "D", "dt_bias", "norm.weight")]
        elif kind == "*":
            ws += [(f"mixer.{n}.weight", w.deq(m + n)) for n in ("q_proj", "k_proj", "v_proj", "o_proj")]
        elif kind == "E":
            ws += [("mixer.gate.weight", w.f32(m + "gate.weight")),
                   ("mixer.gate.e_score_correction_bias", w.f32(m + "gate.e_score_correction_bias")),
                   ("mixer.shared_experts.up_proj.weight", w.deq(m + "shared_experts.up_proj")),
                   ("mixer.shared_experts.down_proj.weight", w.deq(m + "shared_experts.down_proj"))]
        blk.load_weights(ws, strict=True)
        blk.set_dtype(mx.float32)
        if kind == "M":
            x = blk(x, mask=None, cache=None)
        elif kind == "*":
            x = blk(x, mask=create_attention_mask(x, None), cache=None)
        else:
            h = blk.norm(x)
            inds, scores = blk.mixer.gate(h)
            y = blk.mixer.shared_experts(h)
            mx.eval(h, inds, scores, y)
            hn, ind, sc = np.array(h[0]), np.array(inds[0]), np.array(scores[0])
            routed = np.zeros((T, H), np.float32)
            for e in np.unique(ind):
                rows, ks = np.nonzero(ind == e)
                w1, w2 = expert(w, i, int(e), H, MI)
                hx = mx.array(hn[rows])
                o = mx.square(nn.relu(hx @ w1.T)) @ w2.T
                routed[rows] += sc[rows, ks][:, None] * np.array(o)
            x = x + y + mx.array(routed)[None]
        mx.eval(x)
        del blk
        mx.clear_cache()
        print(f"[ref] layer {i:2d} {kind} done {time.time() - t0:5.1f} s, |x| max {float(mx.abs(x).max()):.3f}",
              flush=True)
    nf = nn.RMSNorm(H, eps=args.layer_norm_epsilon)
    nf.load_weights([("weight", w.f32("model.norm.weight"))])
    xn = nf(x[0])
    logits = np.zeros((T, V), np.float32)
    for r0 in range(0, V, 8192):
        wl = w.deq("lm_head", rows=np.arange(r0, min(V, r0 + 8192)))
        logits[:, r0:r0 + wl.shape[0]] = np.array(xn @ wl.T)
        del wl
        mx.clear_cache()
    if a.out:
        np.save(a.out, logits)
    # Compare: engine rows 0..T-1 are the token-by-token rows of seq; the
    # last engine row is eval_prompt's last prompt row.
    def stats(e, r):
        cos = float(e @ r / (np.linalg.norm(e) * np.linalg.norm(r)))
        rel = float(np.abs(e - r).max() / np.abs(r).max())
        t5e, t5r = set(np.argsort(-e)[:5]), set(np.argsort(-r)[:5])
        return cos, rel, int(e.argmax()) == int(r.argmax()), len(t5e & t5r)
    rows = []
    for k in range(T):
        rows.append(stats(eng[k], logits[k]))
    cos = np.array([r[0] for r in rows]); rel = np.array([r[1] for r in rows])
    top1 = sum(r[2] for r in rows); top5 = np.mean([r[3] for r in rows])
    print(f"[cmp] {T} rows ({n_p} prompt + {a.n_decode} decode, token by token): cosine min {cos.min():.6f} "
          f"mean {cos.mean():.6f}; rel err max {rel.max():.3e} median {np.median(rel):.3e}; "
          f"top-1 agree {top1}/{T}; top-5 overlap mean {top5:.2f}/5")
    for k in range(T):
        c, r_, t1, t5 = rows[k]
        tag = "decode" if k >= n_p else "prompt"
        print(f"  row {k:3d} {tag} tok {seq[k]:6d} cos {c:.6f} rel {r_:.3e} top1 {'=' if t1 else 'X'} "
              f"eng {int(eng[k].argmax())} ref {int(logits[k].argmax())} top5 {t5}")
    c, r_, t1, t5 = stats(eng[-1], logits[n_p - 1])
    print(f"[cmp] eval_prompt last row vs ref: cos {c:.6f} rel {r_:.3e} top1 {'same' if t1 else 'DIFF'} top5 {t5}")
    ref_greedy = [int(logits[n_p - 1 + k].argmax()) for k in range(a.n_decode)]
    print(f"[cmp] engine greedy {dec}\n[cmp] ref argmax (teacher-forced) {ref_greedy}")
    print(f"[ref] peak rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30:.2f} GiB, "
          f"MLX peak {mx.get_peak_memory() / 2**30:.2f} GiB, "
          f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
