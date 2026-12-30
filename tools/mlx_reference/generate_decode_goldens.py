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

Output format: plain text.

    # variant=<slug> prompt_tokens=<N> steps=<S> top=<K> vocab=<V>
    # prompt=<id,id,...>
    # fed=<id,id,...>
    # step | rank | token_id | logit
    0|0|33075|18.000000
    ...

Usage (needs a host that holds the whole MLX checkpoint in RAM, ~19 GiB
for a3b 4-bit):

    uv run --with mlx --with mlx-lm python3 generate_decode_goldens.py \\
        --model /path/to/mlx-4bit --variant qwen3-6-35b-a3b \\
        --text ../../docs/technical.md \\
        --out ../../crates/streammoe/tests/fixtures/mlx_decode_golden_qwen3-6-35b-a3b.txt
"""
import argparse

import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache


def top(logits, k):
    last = np.asarray(logits[0, -1].astype(mx.float32))
    order = np.argsort(last)[::-1][:k]
    return last, [(int(t), float(last[int(t)])) for t in order]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="MLX model directory")
    p.add_argument("--variant", required=True, help="variant slug (e.g. qwen3-6-35b-a3b)")
    p.add_argument("--text", required=True, help="a text file; its first --prompt-tokens tokens are the prompt")
    p.add_argument("--prompt-tokens", type=int, default=1100)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--top", type=int, default=40)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    print(f"[golden] loading {a.model}", flush=True)
    model, tokenizer = load(a.model)
    ids = tokenizer.encode(open(a.text, encoding="utf-8").read(), add_special_tokens=False)
    if len(ids) < a.prompt_tokens:
        raise SystemExit(f"[golden] {a.text} has {len(ids)} tokens, fewer than {a.prompt_tokens}")
    prompt = ids[: a.prompt_tokens]

    cache = make_prompt_cache(model)
    logits = model(mx.array([prompt]), cache=cache)
    mx.eval(logits)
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

    with open(a.out, "w") as f:
        f.write(f"# variant={a.variant} prompt_tokens={len(prompt)} steps={len(fed)} top={a.top} vocab={vocab}\n")
        f.write(f"# prompt={','.join(map(str, prompt))}\n")
        f.write(f"# fed={','.join(map(str, fed))}\n")
        f.write("# step | rank | token_id | logit\n")
        for s, rows in enumerate(steps):
            for rank, (tok, logit) in enumerate(rows):
                f.write(f"{s}|{rank}|{tok}|{logit:.6f}\n")
    print(f"[golden] wrote {a.out} ({len(steps)} steps x {a.top})", flush=True)


if __name__ == "__main__":
    main()
