#!/usr/bin/env python3
"""Capture MLX's top-K logits over a decode run, for the Rust decode
regression test (crates/streammoe/tests/mlx_regression.rs,
`mlx_decode_regression_a3b`).

A prompt of `--prompt-tokens` tokens (the start of `--text`, raw text,
no chat template) is prefilled, then `--steps` tokens are fed one at a
time with the KV cache, each the greedy choice of the step before. The
fixture records the prompt, the fed tokens, and the top-K after the
prompt (step 0) and after each fed token, so the test can feed the same
tokens to streammoe and compare every step on its own (teacher forcing:
a different choice at one step does not change the next step's input).

`--dtype float32` casts the model's floating-point arrays (norms,
quantization scales and biases, everything but the packed quantized
weights) to float32 before the run, so the activations, the caches and
the logits are float32. With the checkpoint's own dtype (bf16 for a3b)
every logit sits on the bf16 grid (steps of 0.125 from 16 up), too
coarse for the ties at rank 20. The script counts the written logits
that are on the bf16 grid and stops if a float32 run has more than 1%
there.

Output format: plain text.

    # variant=<slug> prompt_tokens=<N> steps=<S> top=<K> vocab=<V> dtype=<model|float32> logits=<dtype> on_bf16_grid=<n>/<total>
    # prompt=<id,id,...>
    # fed=<id,id,...>
    # step | rank | token_id | logit
    0|0|33075|18.000000
    ...

Usage (needs a host that holds the whole MLX checkpoint in RAM, ~19 GiB
for a3b 4-bit):

    uv run --with mlx --with mlx-lm python3 generate_decode_goldens.py \\
        --model /path/to/mlx-4bit --variant qwen3-6-35b-a3b --dtype float32 \\
        --text ../../docs/technical.md \\
        --out ../../crates/streammoe/tests/fixtures/mlx_decode_golden_qwen3-6-35b-a3b.txt
"""
import argparse

import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from mlx.utils import tree_flatten, tree_map


def top(logits, k):
    last = np.asarray(logits[0, -1].astype(mx.float32))
    order = np.argsort(last)[::-1][:k]
    return last, [(int(t), float(last[int(t)])) for t in order]


def cast_floats(model, dtype):
    """Cast every floating-point parameter to `dtype`; integer arrays (the
    packed quantized weights) stay as they are. Returns (cast, kept)."""
    n = {"cast": 0, "kept": 0}

    def f(x):
        if mx.issubdtype(x.dtype, mx.floating):
            n["cast"] += x.dtype != dtype
            return x.astype(dtype)
        n["kept"] += 1
        return x

    model.update(tree_map(f, model.parameters()))
    left = {str(v.dtype) for _, v in tree_flatten(model.parameters()) if mx.issubdtype(v.dtype, mx.floating)}
    if left != {str(dtype)}:
        raise SystemExit(f"[golden] after the cast the floating-point parameters are {sorted(left)}")
    return n["cast"], n["kept"]


def on_bf16_grid(v):
    """Whether float32 `v` is exactly a bfloat16 value (low 16 bits zero)."""
    return (np.array([v], dtype=np.float32).view(np.uint32)[0] & 0xFFFF) == 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="MLX model directory")
    p.add_argument("--variant", required=True, help="variant slug (e.g. qwen3-6-35b-a3b)")
    p.add_argument("--text", required=True, help="a text file; its first --prompt-tokens tokens are the prompt")
    p.add_argument("--prompt-tokens", type=int, default=1100)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--top", type=int, default=40)
    p.add_argument("--dtype", choices=["model", "float32"], default="model",
                   help="float32: cast the floating-point arrays first [the checkpoint's own]")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    print(f"[golden] loading {a.model}", flush=True)
    model, tokenizer = load(a.model)
    if a.dtype == "float32":
        cast, kept = cast_floats(model, mx.float32)
        print(f"[golden] cast {cast} floating-point arrays to float32, {kept} integer arrays unchanged", flush=True)
    ids = tokenizer.encode(open(a.text, encoding="utf-8").read(), add_special_tokens=False)
    if len(ids) < a.prompt_tokens:
        raise SystemExit(f"[golden] {a.text} has {len(ids)} tokens, fewer than {a.prompt_tokens}")
    prompt = ids[: a.prompt_tokens]

    cache = make_prompt_cache(model)
    logits = model(mx.array([prompt]), cache=cache)
    mx.eval(logits)
    logits_dtype = str(logits.dtype).replace("mlx.core.", "")
    if a.dtype == "float32" and logits.dtype != mx.float32:
        raise SystemExit(f"[golden] logits are {logits_dtype} after the cast")
    last, rows = top(logits, a.top)
    vocab = int(last.shape[-1])
    steps, fed = [rows], []
    for s in range(a.steps):
        tok = rows[0][0]
        fed.append(tok)
        logits = model(mx.array([[tok]]), cache=cache)
        mx.eval(logits)
        _, rows = top(logits, a.top)
        steps.append(rows)
    print(f"[golden] prompt {len(prompt)} tokens, fed {len(fed)}: {tokenizer.decode(fed)!r}", flush=True)
    values = [v for rows in steps for _, v in rows]
    grid = sum(on_bf16_grid(v) for v in values)
    print(f"[golden] logits {logits_dtype}; {grid} of {len(values)} written logits on the bf16 grid", flush=True)
    if a.dtype == "float32" and grid > len(values) // 100:
        raise SystemExit("[golden] a float32 run with logits on the bf16 grid: the cast did not reach the logits")

    with open(a.out, "w") as f:
        f.write(f"# variant={a.variant} prompt_tokens={len(prompt)} steps={len(fed)} top={a.top} vocab={vocab} "
                f"dtype={a.dtype} logits={logits_dtype} on_bf16_grid={grid}/{len(values)}\n")
        f.write(f"# prompt={','.join(map(str, prompt))}\n")
        f.write(f"# fed={','.join(map(str, fed))}\n")
        f.write("# step | rank | token_id | logit\n")
        for s, rows in enumerate(steps):
            for rank, (tok, logit) in enumerate(rows):
                f.write(f"{s}|{rank}|{tok}|{logit:.6f}\n")
    print(f"[golden] wrote {a.out} ({len(steps)} steps x {a.top})", flush=True)


if __name__ == "__main__":
    main()
