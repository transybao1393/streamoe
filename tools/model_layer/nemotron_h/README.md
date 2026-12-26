# Nemotron-H tools

Tools for the `nemotron_h` family (NVIDIA's Mamba-2 / MoE / attention
hybrid), whose engine is `crates/streammoe/src/riir/model_layer/nemotron_h/`.
Stage 1 is the 30B-A3B layout: NVIDIA-Nemotron-3-Nano-30B-A3B,
Nemotron-Cascade and Nemotron 3.5 Lightning-30B-A3B. The latent-MoE
Super / Ultra (stage 2) are refused by `schema.py` for now.

| File | |
| --- | --- |
| `schema.py` | the checkpoint's tensors, the MLX → engine name map, the supported-config check (`python3 -I schema.py --config C [--index I]` prints the plan) |
| `convert.py` | MLX 4-bit → streamoe layout, one shard at a time, resumable, `--delete-source` |
| `reference.py` | mlx-lm's own `nemotron_h` model in f32 (needs `~/models/mlx-venv`) |
| `make_tiny.py` | a tiny random-weight model of the same design and its MLX goldens |
| `compare_layerwise.py` | the real model's logits in MLX, one layer at a time from the converted files (~2 GiB), against `nhdump`'s |
| `nhdump/` | a small binary that writes the engine's logits for a token list (every row token by token, greedy decode, `eval_prompt`'s last row) |

## Compare the real model with MLX

The source safetensors are gone after `convert.py --delete-source`, and
`reference.py` would need ~120 GB at full size, so `compare_layerwise.py`
reads the converted files (the 4-bit codes, scales and biases are the
checkpoint's, byte for byte) and runs mlx-lm's own `NemotronHBlock`s in
f32 one at a time; MoE layers use mlx-lm's norm, router and shared expert
and dequantize only the experts the router picked. Peak 1.1 GiB for 42
tokens, 2.0 GiB for 1,051.

```bash
cargo build --release --manifest-path tools/model_layer/nemotron_h/nhdump/Cargo.toml
M=~/models/nemotron-h-30b-a3b                      # ids.txt: comma-separated token ids
tools/model_layer/nemotron_h/nhdump/target/release/nhdump $M ids.txt 8 engine.bin 4
~/models/mlx-venv/bin/python -I tools/model_layer/nemotron_h/compare_layerwise.py $M ids.txt engine.bin 8
```

## Convert the real model

```bash
M=/Volumes/YourSSD/models/nemotron-h-30b-a3b
python3 -I tools/get_model.py nh --dir "$M"          # download + convert, peak disk 21.8 GiB, final 16.9 GiB
# or by hand:
hf download mlx-community/NVIDIA-Nemotron-3-Nano-30B-A3B-4bit --local-dir "$M/mlx-4bit"   # 16.6 GiB
python3 -I tools/model_layer/nemotron_h/convert.py --source "$M/mlx-4bit" --out "$M" --delete-source
```

Output: `artifacts/model_weights.bin` (1.17 GiB: embeddings, norms,
Mamba-2 and attention projections, the BF16 routers, shared experts,
`lm_head`), `artifacts/vocab.bin`, and `root/packed_experts/layer_XX.bin`
for the 23 MoE layers only (128 experts of 5,612,544 B, 0.67 GiB a
layer). No packed 3-bit: the engine's expert path is 4-bit.

## Tests on the tiny model

```bash
T=tmp/nemotron-h
~/models/mlx-venv/bin/python -I tools/model_layer/nemotron_h/make_tiny.py --out $T     # 8.7 MB
python3 -I tools/model_layer/nemotron_h/convert.py --source $T/tiny/mlx-4bit --out $T/tiny/streammoe
STREAMMOE_NH_TINY=$PWD/$T/tiny cargo test -p streammoe --features model-nemotron-h-tiny --lib nemotron_h
STREAMMOE_NH_TINY=$PWD/$T/tiny cargo test -p streammoe --features model-nemotron-h-tiny --test nemotron_h_engine
```

The goldens are MLX's prefill (chunked SSD scan) and greedy decode
(one-step kernel) on the 4-bit weights dequantized in f32;
`goldens.json` records each prompt's smallest routing margin. The
default seed (7) was picked for a wide margin: with random weights a
margin near 1e-5 lets rounding flip an expert.

`reference.py` dequantizes every weight to f32, so on the real model
it needs ~120 GB: compare real-model logits on a machine that holds
them, or with mlx-lm's quantized model (`mlx_lm.load`, ~18 GB of
unified memory).
