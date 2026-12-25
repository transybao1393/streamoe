#!/usr/bin/env python3
"""Make a tiny random-weight Qwen4 in the exact Qwen4 MLX layout, and
its golden outputs from the reference. Needs torch.

    python3 -I make_tiny.py --out DIR [--seed 7] [--name tiny]

The Flash-Next tiny engine model (`../qwen3_8_flash_next/make_tiny.py
--shapes engine`: hidden 256, 4 layers = 3 Gated DeltaNet + 1 QSA,
the kernels' head dims, 8 experts top 3, QSA budget 8) at the shapes
group-64 quantization allows: `hc_lowrank` 64, `ple_embed_dim` 256
(4 n-gram heads of 64), the n-gram vocabulary padded to 512. These
are the `model-qwen4-tiny` build's consts
(crates/streammoe/src/riir/model_layer/qwen3_8_flash_next/config.rs);
keep the two in step. The text config's `eos_token_id` is 1022 (the
tiny `eos_token_2`), as Qwen4's is its `eos_token_2` (248044).

The weights are drawn as for Flash-Next (same init), then written in
Qwen4's layout (layout.py): no prefix, block-inject rows fused under
the mix-down rows, `1 + w` norms stored with the 1 added (BF16-rounded
like mlx-lm's fold), BF16 router, 4-bit group 64 everywhere else,
per-head n-gram tables, no n-gram buffers.

Writes, under DIR/<name>/:

    bf16/, f32/   config.json, model.safetensors   unquantized copies
    mlx-4bit/     config.json, 3 shards + index, tokenizer.json
    goldens.safetensors, goldens.json   as ../qwen3_8_flash_next/make_tiny.py
                  (variants bf16 and q4; q4 is what the engine must match)

Then `python3 -I convert.py --source DIR/tiny/mlx-4bit --out DIR/tiny/streammoe`
and point `STREAMMOE_Q38_TINY` at DIR/tiny for the `model-qwen4-tiny` tests.
"""

import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import layout  # noqa: E402
import mlx_io  # noqa: E402
import schema as q38schema  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


q38tiny = _load("q38_make_tiny", os.path.join(layout.Q38, "make_tiny.py"))
q4ref = _load("q4_reference", os.path.join(HERE, "reference.py"))

V = q38tiny.V
EOS_NGRAM = 1022          # text_config.eos_token_id = the tiny eos_token_2
IM_END = 1023             # the other eos id: not an n-gram reset

QWEN4_TINY = {"hc_lowrank": 64, "ple_embed_dim": 256, "make_ngram_vocab_size_divisible_by": 512,
              "model_type": "qwen4_moe_text", "eos_token_id": EOS_NGRAM, "bos_token_id": EOS_NGRAM}

PROMPTS = [
    # 20 tokens: past the 8-token QSA budget, so blocks are selected.
    [17, 512, 3, 999, 64, 64, 128, 700, 5, 6, 901, 33, 250, 251, 12, 800, 77, 431, 2, 1000],
    # The n-gram EOS inside: the history restarts after it.
    [40, 41, EOS_NGRAM, 42, 43, 44, 45],
    # One token: shorter than the n-gram context (EOS padding).
    [321],
    # The other eos id inside: an ordinary token for the n-grams.
    [5, 10, 15, 20, IM_END, 30, 35, 40, 45, 50, 55, 60, 65],
]


def tiny_text_config():
    tc = q38tiny.tiny_text_config("engine")
    tc.update(QWEN4_TINY)
    return tc


def tiny_config(quantized):
    cfg = {"architectures": ["Qwen4MoeForConditionalGeneration"], "eos_token_id": [IM_END, EOS_NGRAM],
           "model_type": layout.MODEL_TYPE, "language_model_only": True, "tie_word_embeddings": False,
           "text_config": tiny_text_config()}
    if quantized:
        cfg["quantization"] = {"group_size": 64, "bits": 4, "mode": "affine"}
        cfg["quantization_config"] = dict(cfg["quantization"])
    return cfg


def to_qwen4(cfg, w):
    """Flash-Next-layout random weights (q38 MLX base names, from
    q38tiny.random_weights) -> {Qwen4 MLX base name: float32 array}."""
    tc = layout.text_config(cfg)
    pre = q38schema.PREFIX
    out = {}
    for name, a in w.items():
        if a.dtype == np.int64:
            continue                                   # n-gram buffers: not in the Qwen4 layout
        n = name[len(pre):]
        if ".ngram_embedding.shards." in n or n.endswith(".block_inject_weight"):
            continue
        if n.endswith("_hyper_connection.input_mix_weight_down"):
            inject = w[pre + n.replace("input_mix_weight_down", "block_inject_weight")]
            a = np.concatenate([a, inject], axis=0)    # mlx-lm: down rows, then block inject
        if n.endswith(".mlp.gate"):
            n += ".weight"                             # unquantized BF16 router
        if layout.is_folded_norm(n):
            a = mlx_io.round_bf16(np.float32(1.0) + a)  # stored as 1 + w, in BF16
        out[n] = a
    ple = q38schema.ple_layers(tc)
    for li in ple:
        p = f"model.layers.{li}.ple.ple_embedding.ngram_embedding."
        parts = [w[pre + p + f"shards.{s}"] for s in range(tc["split_ngram_parts"])]
        table = np.concatenate(parts, axis=0)
        _, sizes, offsets, _, padded = layout.ngram_constants(tc, ple.index(li))
        assert table.shape[0] == padded
        for h, (s, o) in enumerate(zip(sizes, offsets)):
            out[p + str(h)] = table[o:o + s]
    want = {t.base for t in layout.tensors(cfg)}
    assert set(out) == want, (sorted(set(out) - want)[:5], sorted(want - set(out))[:5])
    return out


def unquantized(cfg, w, dtype):
    res = {}
    for t in layout.tensors(cfg):
        name = t.base + ".weight" if t.kind == "q" else t.base
        a = w[t.base]
        res[name] = ("BF16", mlx_io.f32_to_bf16(a)) if dtype == "BF16" else ("F32", a)
    return res


def quantized(cfg, w):
    bits, g = layout.quant(cfg)
    res = {}
    for t in layout.tensors(cfg):
        a = w[t.base]
        if t.kind == "q":
            q, s, b = mlx_io.affine_quantize(a, g, bits)
            res[t.base + ".weight"] = ("U32", q)
            res[t.base + ".scales"] = ("BF16", s)
            res[t.base + ".biases"] = ("BF16", b)
        else:
            res[t.base] = ("BF16", mlx_io.f32_to_bf16(a))
    for t in layout.tensors(cfg):
        for n, dt, shape in layout.stored(cfg, t):
            assert res[n][0] == dt and list(res[n][1].shape) == shape, (n, res[n][0], res[n][1].shape, dt, shape)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="tiny")
    ap.add_argument("--seed", type=int, default=7)  # 7: widest router margin of seeds 0-7
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    root = os.path.join(os.path.expanduser(a.out), a.name)
    cfg_u, cfg_q = tiny_config(False), tiny_config(True)
    tc = layout.text_config(cfg_u)
    # Draw in the Flash-Next layout (q38 names), then re-lay.
    w = to_qwen4(cfg_u, q38tiny.random_weights(cfg_u, a.seed))

    # transformers' multipliers (q38 reference, torch) == layout's port.
    m, *_ = layout.ngram_constants(tc)
    assert m == q38tiny.reference._build_layer_multipliers(tc["vocab_size"], tc["ngram_size"], 0, tc["seed"]).tolist()

    for sub, dt in (("bf16", "BF16"), ("f32", "F32")):
        d = os.path.join(root, sub)
        os.makedirs(d, exist_ok=True)
        json.dump(cfg_u, open(os.path.join(d, "config.json"), "w"), indent=1)
        mlx_io.write_safetensors(os.path.join(d, "model.safetensors"), unquantized(cfg_u, w, dt),
                                 metadata={"format": "mlx"})
    d4 = os.path.join(root, "mlx-4bit")
    os.makedirs(d4, exist_ok=True)
    json.dump(cfg_q, open(os.path.join(d4, "config.json"), "w"), indent=1)
    q38tiny.write_sharded(d4, quantized(cfg_q, w), force_last=("layers.0.mlp.switch_mlp.up_proj",))
    json.dump(q38tiny.tiny_tokenizer(), open(os.path.join(d4, "tokenizer.json"), "w"))
    wm = json.load(open(os.path.join(d4, "model.safetensors.index.json")))["weight_map"]
    missing, extra = layout.check_index(cfg_q, wm)
    assert not missing and not extra, (missing[:5], extra[:5])

    q38tiny.PROMPTS[:] = PROMPTS
    meta = {"config": tc, "prompts": PROMPTS, "decode_steps": q38tiny.DECODE, "variants": {},
            "notes": "Qwen4 layout (tools/model_layer/qwen4). decode_logits[k] are the logits after feeding "
                     "decode_tokens[k]; decode_tokens[0] is the argmax of prefill_logits[-1]. Compute in "
                     "float32; q4 = MLX weights dequantized in f32."}
    goldens = {}
    models = {"bf16": q4ref.load_mlx(os.path.join(root, "bf16")), "q4": q4ref.load_mlx(d4)}
    m32 = q4ref.load_mlx(os.path.join(root, "f32"))
    for (k, p1), (_, p2) in zip(models["bf16"].state_dict().items(), m32.state_dict().items()):
        assert torch.equal(p1, p2), k
    # The unfolded norms give the drawn `1 + w` back exactly.
    sd = models["bf16"].state_dict()
    for name, arr in w.items():
        if layout.is_folded_norm(name):
            assert torch.equal(sd[name] + 1.0, torch.from_numpy(mlx_io.round_bf16(arr))), name
    for v, model in models.items():
        worst = q38tiny.run_goldens(model, v, goldens, meta, tc)
        print(f"{v}: cache vs recompute max |diff| {worst:.2e}; margins {meta['variants'][v]}")
    mlx_io.write_safetensors(os.path.join(root, "goldens.safetensors"), goldens)
    json.dump(meta, open(os.path.join(root, "goldens.json"), "w"), indent=1)
    q = goldens["q4.p0.prefill_logits"][1]
    b = goldens["bf16.p0.prefill_logits"][1]
    print(f"q4 vs bf16 prompt 0 logits: max |diff| {np.abs(q - b).max():.3f}, "
          f"argmax agree {(q.argmax(-1) == b.argmax(-1)).mean():.2f}")
    print(f"wrote {root}")


if __name__ == "__main__":
    main()
