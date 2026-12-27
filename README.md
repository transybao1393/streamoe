<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/logo-dark.svg">
    <img src="docs/media/logo.svg" width="128" height="128"
         alt="streamoe logo: three stacked layers, the memory tiers: cold SSD at the bottom, warm SSD in the middle, hot RAM on top">
  </picture>
</p>

<h1 align="center">streamoe</h1>

<p align="center">
  <b>Big models. Small machines. Hard limits.</b><br>
  Mixture-of-Experts inference for Apple Silicon that streams experts from SSD
  through warm and hot tiers, inside a memory cap you set.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/platform-macOS%20%C2%B7%20Apple%20Silicon-111111?logo=apple&logoColor=white" alt="Platform: macOS on Apple Silicon">
  <img src="https://img.shields.io/badge/rust-1.89%2B-b7410e?logo=rust&logoColor=white" alt="Rust 1.89 or newer">
  <img src="https://img.shields.io/badge/GPU-Metal-0f9d8f" alt="GPU: Metal">
  <img src="https://img.shields.io/badge/version-0.2.0--beta.4-4f535b" alt="Version 0.2.0-beta.4">
  <img src="https://img.shields.io/badge/35B%20model-in%204%20GiB%20RAM-14b8a6" alt="A 35B model in 4 GiB of RAM">
  <a href="LICENSE.md"><img src="https://img.shields.io/badge/license-PolyForm%20NC%20%2B%20MIT-6b7079" alt="License: PolyForm Noncommercial 1.0.0, with MIT for upstream code"></a>
</p>

streamoe runs large Mixture-of-Experts language models on a Mac with
Apple Silicon, inside a memory limit you choose. You set a cap; streamoe
keeps the most-used experts in RAM, streams the rest from the SSD, and
never uses more memory than the cap allows. A 35-billion-parameter
model that is 19 GiB on disk runs in **4 GiB of RAM** at about 10 tokens
per second, and answers questions about images. In the same 4 GiB,
NVIDIA's Nemotron-3-Nano reads a 32K-token document in 1.5 minutes and
a 128K-token one in under 10, and asking again about the same document
takes seconds ([long prompts](#long-prompts)).

It comes with `streammoe-serve`, a local server with an
OpenAI-compatible API, so tools that talk to OpenAI or llama.cpp's
`llama-server` (the `openai` package, Open WebUI, editors, agent
frameworks) work with it unchanged, including JSON output that follows
a schema and tool calling. From Rust, `Session` does the same in a few
lines ([use it from Rust](#use-it-from-rust)).

<p align="center">
  <img src="docs/media/chat-image.gif" width="800"
       alt="tools/chat: an image is attached, the vision encoder runs, then Qwen3.6-35B-A3B describes it and counts three red dots at 9.6 tok/s inside a 4 GiB cap">
  <br>
  <sub>The chat page with Qwen3.6-35B-A3B under a 4 GiB cap, on an M3 Pro with other apps running, recorded in real time</sub>
</p>

How it works, what is tested, and every measurement (speed per model
and cap, comparisons with MLX and llama.cpp, quality of 3-bit experts):
**[Technical details](docs/technical.md)**.

## Contents

- [Requirements](#requirements)
- [Install](#install)
- [Get a model](#get-a-model)
- [Run the server](#run-the-server)
- [Use it](#use-it)
- [Choose a memory cap](#choose-a-memory-cap)
- [Long prompts](#long-prompts)
- [The chat page](#the-chat-page)
- [Other models](#other-models)
- [Use it from Rust](#use-it-from-rust)
- [Troubleshooting](#troubleshooting)
- [Technical details](#technical-details)
- [Provenance](#provenance)
- [License](#license)
- [Acknowledgements](#acknowledgements)

## Requirements

- A Mac with Apple Silicon (M1 or newer) and macOS. 16 GB of RAM is
  plenty for the 35B model; the model itself runs in 3–6 GiB.
- Free disk: about 40 GiB for Qwen3.6-35B-A3B (the download plus the
  converted copy; the download can be deleted afterwards). The larger
  models are in [Other models](#other-models); an external SSD works.
- Python 3 with NumPy, to download and convert a model once.
- [Rust](https://rustup.rs) 1.89 or newer, only to build the server
  yourself; releases from 0.2.0-beta.5 on have prebuilt servers.

## Install

```bash
git clone https://github.com/transybao1393/streamoe && cd streamoe
pip3 install numpy
scripts/check_test_host.sh        # CPU, RAM, free memory and disk on this Mac

python3 -I tools/get_model.py a3b --bin
~/.streammoe/a3b/bin/streammoe-serve --model ~/models/qwen3-6-35b-a3b --cap-gib 4
```

`tools/get_model.py` checks the free disk, downloads Qwen3.6-35B-A3B
(19 GiB, every file checked against Hugging Face's SHA-256), converts
it into `~/models/qwen3-6-35b-a3b` and deletes the download, keeping
the tokenizer. `--bin` installs the prebuilt `streammoe-serve` for
that model from the latest release. If you stop it, run it again: it
continues where it stopped. Options: `--3bit` (packed 3-bit experts:
faster, 13.1 GiB more disk), `--vision` (images on the chat page),
`--dir` (another disk), `--dry-run` (show the plan), `--list` (the
models).

To build the server yourself instead of `--bin` (needs Rust):

```bash
cargo install --path tools/serve --locked     # into ~/.cargo/bin
```

Each build serves one model family; for the others see
[Other models](#other-models).

## Get a model

`tools/get_model.py` above does all of this. By hand: download
Qwen3.6-35B-A3B (19 GiB) and convert it. Conversion takes about 20
seconds and under 0.3 GiB of RAM:

```bash
M=~/models/qwen3-6-35b-a3b
pip3 install "huggingface_hub[cli]"
hf download mlx-community/Qwen3.6-35B-A3B-4bit --local-dir $M/mlx-4bit

python3 -I scripts/extract_weights.py --model $M/mlx-4bit --output $M/artifacts
python3 -I scripts/export_vocab.py $M/mlx-4bit/tokenizer.json $M/artifacts/vocab.bin
python3 -I tools/gen_expert_index.py --mlx-path $M/mlx-4bit --out $M/expert_index.json
python3 -I scripts/repack_experts.py --index $M/expert_index.json --output-dir $M/root/packed_experts
```

Optional extras:

```bash
# Images (for the chat page)
python3 -I tools/export_vision.py --model $M/mlx-4bit --out $M/artifacts

# Packed 3-bit experts: faster, slightly lower quality, 13.1 GiB more disk
python3 -I tools/requant_experts.py $M/root --out 3=$M/root-3bit-nibble
python3 -I tools/pack_experts.py $M/root-3bit-nibble $M/root-3bit && rm -r $M/root-3bit-nibble

# A checksum of every file, to check a copy later (expert_checksums.py check $M/root)
python3 -I tools/expert_checksums.py write $M/root --artifacts $M/artifacts
```

## Run the server

```bash
streammoe-serve --model ~/models/qwen3-6-35b-a3b --cap-gib 4
```

The model opens in a few seconds, and the server listens on
`http://127.0.0.1:8080/v1`. `--cap auto` picks a cap from the memory
that is free right now. Common flags:

| Flag | What it does |
| --- | --- |
| `--cap-gib N` / `--cap auto` | the hard memory limit, in GiB |
| `--precision 3` | use the packed 3-bit experts (`root-3bit/`) |
| `-np N` | serve up to N requests at once (1–4); more wait in a queue |
| `-c N` | context length per request slot (default 8192) |
| `--port N`, `--host ADDR` | where to listen (default `127.0.0.1:8080`) |
| `--api-key KEY` | require `Authorization: Bearer KEY` |
| `--think` | thinking on by default (a request can switch it) |
| `--no-banner` | skip the startup logo |

Every flag and endpoint: [`docs/serve.md`](docs/serve.md). The server
binds to 127.0.0.1 only unless you pass `--host`; use `--api-key` if
you open it to a network.

## Use it

**curl:**

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Name three primary colors."}],
  "max_tokens": 60}'
```

Add `"stream": true` (and `curl -N`) to get the answer token by token.

**Python**, with the `openai` package (`pip3 install openai`):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
for chunk in client.chat.completions.create(
        model="qwen3-6-35b-a3b", stream=True,
        messages=[{"role": "user", "content": "Explain photosynthesis in two sentences."}]):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

**Open WebUI** or another OpenAI-compatible app: add a connection with
the base URL `http://127.0.0.1:8080/v1` and any key (or your
`--api-key`). From a Docker container, use
`http://host.docker.internal:8080/v1` and start the server with
`--host 0.0.0.0 --api-key KEY`.

Supported: chat and text completions, streaming, temperature, top-p,
top-k, min-p, seed, stop strings, presence and frequency penalties,
thinking on or off per request, JSON output that follows a schema
(`response_format`, [structured output](docs/serve.md#structured-output)),
tool calling (`tools`, `tool_choice`, `parallel_tool_calls`, streamed
or not, in each model's own call format: [tool calling](docs/serve.md#tool-calling)),
`/v1/models`, `/health`, `/tokenize`,
`/slots` and Prometheus `/metrics`. A continued conversation reuses
what the server already computed, so only the new message is
processed. Not supported yet: grammars other than JSON, tool calls on
Qwen3-Next builds, images and embeddings through the API.

## Choose a memory cap

Pick a cap below the free memory `scripts/check_test_host.sh` reports,
with about 1.5 GiB to spare, or let `--cap auto` do it. The cap covers
everything the engine uses: weights, the context, buffers and the
expert cache. If the plan doesn't fit, the server refuses to start
instead of pushing your Mac into swap.

- **3 GiB** is the smallest cap that works well for Qwen3.6-35B-A3B.
- **Every extra GiB is faster**: it goes to the cache of experts kept
  in RAM, so fewer are read from the SSD.
- **Packed 3-bit experts** (`--precision 3`) are faster at the same cap.
- **Serving several requests at once** (`-np`) shares the same cap: it
  keeps answers fair between users, but total speed stays about the
  same.

Speed at each cap, per model: [Technical details](docs/technical.md#models).

## Long prompts

For a long document, a codebase or a long chat, start the server with
a context that holds the prompt and the answer, and keep one slot:

```bash
streammoe-serve --model ~/models/nemotron-h-30b-a3b --cap-gib 4 -c 33000
```

- **The context comes out of the cap.** Its memory is planned at
  start (the `[budget]` line shows it as `kv=`) and taken from the
  expert cache, so a longer `-c` leaves fewer experts in RAM. If it
  does not fit, the server refuses to start.
- **Nemotron-3-Nano suits long prompts best.** Only 6 of its 52 layers
  are attention layers, so the context costs 12 KiB per token (0.4 GiB
  at 32K, 1.5 GiB at 128K); the Mamba-2 layers keep a fixed 48 MiB
  state. `--kv f16` halves the context's memory with the same answers,
  `--kv turbo4` cuts it to about a third; either leaves more experts
  in RAM. A 128K context fits a 4 GiB cap in every format.
- **Only the first read of a long prompt is slow.** The server keeps
  what it already read ([prompt cache](docs/serve.md#prompt-cache)):
  a new question about the same document, or the next turn of a chat,
  reads only the new text. Put the long part first and the changing
  question at the end. With Nemotron the server also saves a
  checkpoint every 4,096 tokens, so an edit in the middle of a
  document reads again only from the checkpoint before it.
- **Keep long prompts across restarts** with `--cache-dir DIR`: the
  server saves a long prompt's state to disk (about 420 MiB at 32K)
  and loads it again in a fraction of a second
  ([prompt cache on disk](docs/serve.md#prompt-cache-on-disk)).
- **Very long contexts slow down.** Attention grows with the
  context: at 128K a first read takes about 10 minutes and answers
  come at about 7 tok/s, against 10 tok/s at 8K
  ([details](docs/technical.md#running-nemotron-3-nano-30b-a3b-in-46-gib)).

NVIDIA-Nemotron-3-Nano-30B-A3B, a document with a passphrase hidden
in the middle:

| Prompt | First read | Passphrase found | Answer speed | Same document, new question |
| --- | --- | --- | --- | --- |
| 8K tokens | 25 s (315 tok/s) | yes | 9.9 tok/s | 3.9 s |
| 32K tokens | 1 min 35 s (336 tok/s) | yes | 9.2 tok/s | 4.0 s |
| 128K tokens | 9 min 41 s (220 tok/s) | yes | 6.9 tok/s | 4.8 s |

*Setup: M3 Pro 18 GB with other apps open, model on the internal SSD,
`streammoe-serve` with one slot, `--cap-gib 4`, `-c 33000`, greedy,
one run, 2026-12-27; the 128K row with `-c 131500` and `--kv f16`
(passphrase 50% deep; found at 10% and 90% too in earlier runs). Answer speed is the 117–118-token answer to the new
question; more runs and the setup in
[Technical details](docs/technical.md#running-nemotron-3-nano-30b-a3b-in-46-gib).*

## The chat page

A local web page for trying a model by hand, with image input, a
4-bit / 3-bit switch and live speed and memory after every answer:

```bash
cd tools/chat && cargo run --release -- --model ~/models/qwen3-6-35b-a3b --cap-gib 4 --n-ctx 8192
# open http://127.0.0.1:8077
```

<p align="center"><img src="docs/media/chat-text.gif" width="800" alt="tools/chat answering a text question under a 4 GiB cap"></p>

Things to try: restart with `--cap-gib 3`, then `6`, and ask the same
question; attach a photo (after the optional image step); switch to
3-bit experts; `--max-chats 2` for one chat per browser tab. Options:
[`docs/chat-page.md`](docs/chat-page.md).

## Other models

The larger models stream most of their experts from disk, so an
external SSD works. `tools/get_model.py` sets up each of them in one
command, with the feature name from the table below:

```bash
python3 -I tools/get_model.py qcn --3bit --bin            # download, convert, 3-bit, prebuilt server
~/.streammoe/qcn/bin/streammoe-serve --model ~/models/qwen3-coder-next --cap-gib 6 --precision 3
python3 -I tools/get_model.py qnext --dir "/Volumes/YourSSD/models/qwen3-next-80b-a3b"   # on an external SSD
```

The Qwen3-Next, Qwen4, Flash-Next and Nemotron-H downloads are converted one
shard at a time, so the peak disk is the converted model plus one
shard. `--3bit` is available for `a3b`, `qcn` and `qnext`. The steps
it runs are in the blocks below. To build the server for a model
yourself, use its feature:

```bash
cargo install --path tools/serve --locked --no-default-features --features qnext --root ~/.streammoe/qnext
~/.streammoe/qnext/bin/streammoe-serve --model "$M" --cap-gib 6 --precision 3
```

`--root` keeps each model's build separate, since every build is
called `streammoe-serve`. The chat page takes the same features:
`cd tools/chat && cargo run --release --no-default-features --features qnext -- …`.

| Model | Feature | Disk | Suggested cap | Speed | Images |
| --- | --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | `a3b` (default) | 38 GiB (+13.1 for 3-bit) | 3–6 GiB | 10–14 tok/s at 4–6 GiB | yes |
| Qwen3-Coder-Next | `qcn` | 42 GiB (+31.5 for 3-bit) | 4–9 GiB | 8.7 tok/s at 6 GiB (3-bit) | no |
| Qwen3-Next-80B-A3B | `qnext` | 42 GiB (+31.5 for 3-bit) | 6–9 GiB | 6.3 tok/s at 6 GiB, 8.5 at 9 GiB (3-bit, external SSD) | no |
| Qwen4-35B-A3B (experimental) | `q4` | 30 GiB | 4–6 GiB | 4.9–6.6 tok/s at 4–6 GiB | no |
| NVIDIA-Nemotron-3-Nano-30B-A3B (experimental) | `nh` | 17 GiB | 4–6 GiB | 8.5–10.8 tok/s at 4–6 GiB | no |
| Qwen3.8-Flash-Next | `q38` | 103 GiB (+56 for 3-bit) | 6–7 GiB | 1.5 tok/s at 6 GiB (3-bit, external SSD) | not yet |
| Qwen3.5-397B-A17B | `a17b` | 208 GiB | 9 GiB or more | 0.5 tok/s at 9 GiB (external SSD) | not yet |

Speeds are decode tokens per second on an M3 Pro with 18 GB of RAM and other apps open, model on the internal SSD unless noted. A bigger cap, a faster disk or a faster Mac is faster. Every run, with its setup: [Technical details](docs/technical.md#models).

### Check a model

[`tools/model_check/`](tools/model_check/README.md) has one script per model family. Each builds the server for its model, starts it under the cap and checks short answers, structured output, tool calling, a long document with a hidden passphrase and a multi-turn chat, with the peak memory under the cap:

```bash
python3 tools/model_check/qwen3_6.py                          # Qwen3.6-35B-A3B at 4 GiB
python3 tools/model_check/nemotron_h.py --checks long --long 8000,32000
python3 tools/model_check/qwen4.py --compare tmp/model_check/qwen4-…   # which answers changed since that run
```

Setup: M3 Pro, 18 GB RAM, other apps open, models on the internal SSD, greedy, 2026-12-27.

| Model | Cap | Checks passed | Peak memory | Decode |
| --- | --- | --- | --- | --- |
| NVIDIA-Nemotron-3-Nano-30B-A3B | 4 GiB | 26 of 26 | 3.67 GiB | 6.6–11.6 tok/s |
| Qwen3.6-35B-A3B | 4 GiB | 24 of 24 | 3.68 GiB | 4.2–6.7 tok/s |
| Qwen4-35B-A3B | 6 GiB | 25 of 25 | 5.74 GiB | 6.3–8.6 tok/s |

Qwen3.6 and Qwen4 read a long document again for a new question; Nemotron-H reuses it (its prefix checkpoint is on by default, `--prefix-checkpoint` turns it on for the others).

Qwen3-30B-A3B is not supported yet (it needs its own variant).

<details>
<summary><b>Qwen3-Next-80B-A3B</b>: download and convert</summary>

```bash
M="/Volumes/YourSSD/models/qwen3-next-80b-a3b"
hf download mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit --local-dir "$M/mlx-4bit"   # 44.8 GB
python3 -I tools/model_layer/qwen3_next/convert.py --source "$M/mlx-4bit" --out "$M"   # add --delete-source to drop shards as they're verified

# optional: packed 3-bit experts (31.5 GiB more disk, much faster at the same cap)
python3 -I tools/requant_experts.py "$M/root" --layers 48 --out 3="$M/root-3bit-nibble"
python3 -I tools/pack_experts.py "$M/root-3bit-nibble" "$M/root-3bit" && rm -r "$M/root-3bit-nibble"
```

Chat page: `cd tools/chat && cargo run --release --no-default-features --features qnext -- --model "$M" --cap-gib 6 --n-ctx 4096 --no-vision --no-prefill-while-typing --precision 3`.

If `hf` stalls after the last byte or leaves a corrupt partial file,
download each shard with `curl -C -` and check its SHA-256 against the
`x-linked-etag` header. This is the Instruct build: it has no images
and no thinking mode.

</details>

<details>
<summary><b>Qwen3-Coder-Next</b>: download and convert</summary>

The coding model of the Qwen3-Next family: the same shapes and converter as Qwen3-Next-80B-A3B, with its own RoPE base, so it needs its own build (`--features qcn`). A build for another model refuses to open it.

```bash
M=~/models/qwen3-coder-next
hf download mlx-community/Qwen3-Coder-Next-4bit --local-dir "$M/mlx-4bit"   # 44.8 GB
python3 -I tools/model_layer/qwen3_next/convert.py --source "$M/mlx-4bit" --out "$M"

# optional: packed 3-bit experts (31.5 GiB more disk)
python3 -I tools/requant_experts.py "$M/root" --layers 48 --out 3="$M/root-3bit-nibble"
python3 -I tools/pack_experts.py "$M/root-3bit-nibble" "$M/root-3bit" && rm -r "$M/root-3bit-nibble"

cargo install --path tools/serve --locked --no-default-features --features qcn --root ~/.streammoe/qcn
~/.streammoe/qcn/bin/streammoe-serve --model "$M" --cap-gib 6
```

After converting, the `*.safetensors` shards in `mlx-4bit/` can be deleted; keep `tokenizer.json` and the config there. On a tight disk, run the two 3-bit steps one layer at a time with `--only N`. Tool calls are not supported by the server yet, so agent tools get plain chat only.

</details>

<details>
<summary><b>Qwen4-35B-A3B</b> (experimental): download and convert</summary>

Qwen4 has Qwen3.8-Flash-Next's layer design at the 35B-A3B size, so it runs the Flash-Next code path with its own build (`--features q4`), its own converter and its own chat template (a reasoning-effort system turn, tools in it, `tool` turns for results). Answers are correct, but it is slower than Qwen3.6-35B-A3B: its layers cost more GPU work per token. Packed 3-bit experts are not supported for it yet.

```bash
M=~/models/qwen4-35b-a3b
hf download mlx-community/Qwen4-35B-A3B-4bit --local-dir "$M/mlx-4bit"   # 30 GiB
python3 -I tools/model_layer/qwen4/convert.py --source "$M/mlx-4bit" --out "$M"   # add --delete-source to drop shards as they're verified

cargo install --path tools/serve --locked --no-default-features --features q4 --root ~/.streammoe/q4
~/.streammoe/q4/bin/streammoe-serve --model "$M" --cap-gib 6
```

After converting, the `*.safetensors` shards in `mlx-4bit/` can be deleted; keep `tokenizer.json` and the config there. Not supported yet: images and packed 3-bit experts.

</details>

<details>
<summary><b>NVIDIA-Nemotron-3-Nano-30B-A3B</b> (experimental): download and convert</summary>

NVIDIA's hybrid model (`nemotron_h`): 23 Mamba-2 layers, 23 MoE layers (128 experts, 6 per token) and 6 attention layers. It has its own engine (`--features nh`) and converter; the same build should open Nemotron-Cascade and Nemotron 3.5 Lightning-30B-A3B, which share the layout, but only Nemotron-3-Nano has been set up. The engine matches the MLX reference on a tiny random-weight model of the same design and on the real model (layer by layer, 1,093 rows: the same top token on every row, cosine 1.000000 in the latest run; [how](tools/model_layer/nemotron_h/README.md#compare-the-real-model-with-mlx)). The real model decodes 8.5–9.2 tok/s in a 4 GiB cap and 8.9–10.8 in 6 GiB from the internal SSD, with correct answers, and prefills 8K–32K-token prompts at 315–336 tok/s in 4 GiB and a 128K-token prompt at 220 tok/s, with its own attention kernels that serve the 16 query heads of each KV head together; `streammoe-serve` reuses a long prompt whose last few hundred tokens change ([details](docs/technical.md#running-nemotron-3-nano-30b-a3b-in-46-gib)).

```bash
M=~/models/nemotron-h-30b-a3b
hf download mlx-community/NVIDIA-Nemotron-3-Nano-30B-A3B-4bit --local-dir "$M/mlx-4bit"   # 16.6 GiB
python3 -I tools/model_layer/nemotron_h/convert.py --source "$M/mlx-4bit" --out "$M"   # add --delete-source to drop shards as they're verified

cargo install --path tools/serve --locked --no-default-features --features nh --root ~/.streammoe/nh
~/.streammoe/nh/bin/streammoe-serve --model "$M" --cap-gib 6
```

After converting, the `*.safetensors` shards in `mlx-4bit/` can be deleted; keep `tokenizer.json` and the config there. Not supported yet: packed 3-bit experts, several chats at once, speculative decoding, prefill while typing, KV caches other than F32, and expert prefetch (experts are read when the router picks them). There is no prebuilt server for it (`--bin`).

</details>

<details>
<summary><b>Qwen3.8-Flash-Next</b>: download and convert, one shard at a time</summary>

```bash
M="/Volumes/YourSSD/models/qwen3-8-flash-next"
# 22 shards, ~5 GiB each: download one, convert it, delete it; peak disk = output + one shard
hf download mlx-community/Qwen3.8-Flash-Next-4bit --exclude "*.safetensors" --local-dir mlx-4bit
hf download mlx-community/Qwen3.8-Flash-Next-4bit model-00001-of-00022.safetensors --local-dir mlx-4bit
python3 -I tools/model_layer/qwen3_8_flash_next/convert.py --source mlx-4bit --out "$M" --delete-source
# … repeat for each shard; the last run writes the manifests
```

Download and conversion take about an hour. Packed 3-bit experts:
`tools/model_layer/qwen3_8_flash_next/README.md`. Chat page:
`cd tools/chat && cargo run --release --no-default-features --features q38 -- --model "$M" --cap-gib 7 --n-ctx 4096 --no-vision --no-prefill-while-typing`.

Not supported yet: images, several chats at once, prefill while
typing, and KV caches other than F32.

</details>

<details>
<summary><b>Qwen3.5-397B-A17B</b>: download and convert</summary>

The 397B is the same model family as Qwen3.6-35B-A3B, so it converts
with the same four steps as in [Get a model](#get-a-model), from
`mlx-community/Qwen3.5-397B-A17B-4bit` (208 GiB). It needs a cap of at
least 9 GiB and is slow on an 18 GB Mac (well under 1 token per
second): each token reads hundreds of experts from the SSD.

</details>

## Use it from Rust

The simplest way is `Session` in the `streammoe-chat-core` crate
([crates/streammoe-chat-core](crates/streammoe-chat-core/README.md)): a
conversation on a model, with what the server does around the engine
(chat template, prefix reuse across turns, checkpoints along long
prompts, an optional prompt cache on disk, sampling, stop strings, the
reasoning split, structured output, cancellation). Depend on the
engine with exactly one model feature and on the chat crate with
`engine`:

```toml
[dependencies]
streammoe = { path = "../streamoe/crates/streammoe", features = ["model-nemotron-h-30b-a3b"] }
streammoe-chat-core = { path = "../streamoe/crates/streammoe-chat-core", features = ["engine"] }
```

```rust
use streammoe_chat_core::session::{Params, Session, SessionConfig};
use streammoe_chat_core::template::{Message, Role};

let mut s = Session::open(model_dir, SessionConfig { cap_gib: Some(4.0), n_ctx: 8192, ..Default::default() })?;
let mut messages = vec![Message::new(Role::User, "What is the capital of France?")];
let out = s.chat(&messages, &Params { temperature: 0.7, ..Default::default() }, |delta| print!("{delta}"))?;
// out.text, out.reasoning, out.finish, out.prompt_tokens, out.cached_tokens, out.completion_tokens, timings
messages.push(Message::new(Role::Assistant, out.text));
messages.push(Message::new(Role::User, "And of Italy?"));
s.chat(&messages, &Params::greedy(), |delta| print!("{delta}"))?; // prefills only the new turn
```

`Params::format` takes a JSON-schema grammar for structured output;
`Params::tools` (with `tool_choice`) lets the model call functions, which
come back in `out.tool_calls`;
`on_delta` returning `Flow::Stop` (or setting `Params::cancel`) ends an
answer. `cargo run --release -p streammoe-chat-core --features nh
--example chat -- ~/models/nemotron-h-30b-a3b --cap 4` is a terminal
chat on it.

Underneath is the engine, the `streammoe` crate. Pick exactly one
model feature, then open a model under a cap:

```rust
use streammoe::{Ctx, OpenConfig};

let cfg = OpenConfig { mem_cap: Some(4 << 30), n_ctx: 4096, ..OpenConfig::default() };
let mut ctx = Ctx::open_with(&weights, &manifest, &vocab, &experts_root, false, &cfg)?;
ctx.eval_prompt(&prompt_tokens, 0, 0, &mut logits)?;
ctx.eval_token(next_token, prompt_tokens.len(), 0, &mut logits)?;
```

`eval_prompt`, `eval_token`, `state_save` and `state_load` are the
public surface; `tools/chat` and `tools/serve` are complete examples.
The chat-level code (chat templates, tokenizer loading, sampling, stop
strings, prompt-lookup drafting, prefix reuse, the prompt cache on
disk, and the per-slot `Sequence` and per-request `Answer` that
streammoe-serve runs) needs no model feature without `engine`.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| The server stops at open with `OverBudget` | The cap is too small for the plan. Raise `--cap-gib`, lower `-c` or `-np`, or use `--kv f16` |
| `--cap auto` refuses to start | Less than about 4 GiB is free. Close apps, or set a smaller `--cap-gib` yourself |
| Answers are slow | Raise the cap, use `--precision 3`, or keep the model on the internal SSD |
| The first word takes long on a big prompt | Prompts are processed layer by layer and read every expert once; it is much faster from the internal SSD |
| A model file was copied or moved and answers look wrong | `python3 -I tools/expert_checksums.py check $M/root` (after `write` once) |
| You want to know a model works end to end on your Mac | Run its script in [`tools/model_check/`](tools/model_check/README.md): short answers, JSON, tools, a long document, a chat, memory under the cap |
| Another app slows down while it runs | The cap keeps streamoe inside its limit, but the SSD and GPU are shared; lower `-np` or the cap |

Open issues and known traps: [`docs/known-issues.md`](docs/known-issues.md).

## Technical details

- **[Technical details](docs/technical.md)**: the design (AEGIS), what
  state each part is in, every measurement per model, the comparisons
  with MLX and llama.cpp, and the roadmap.
- [`docs/architecture.md`](docs/architecture.md): the memory plan, hot
  tier and per-layer timeline.
- [`docs/benchmarks.md`](docs/benchmarks.md): test setup, per-prompt
  numbers and the tok/s simulator.
- [`docs/status.md`](docs/status.md): how each part is tested.
- [`docs/serve.md`](docs/serve.md) and [`docs/chat-page.md`](docs/chat-page.md):
  the server and the chat page in full.
- [`CHANGELOG.md`](CHANGELOG.md): changes per version.

streamoe is in beta (`0.2.0-beta.4`): APIs may still change before
0.2.0.

## Provenance

streamoe is built on [mdegans/moeflux](https://github.com/mdegans/moeflux)
(history up to moeflux `0.1.0-pre.4`, commit `a36ae3b`, is upstream's
work), itself a Rust rewrite of
[danveloper/flash-moe](https://github.com/danveloper/flash-moe). The
revamp began on the author's fork,
[transybao1393/moeflux](https://github.com/transybao1393/moeflux),
published under MIT up to commit `7d73350`; development continues
here. The Metal streaming-experts kernels were authored by **Claude
Opus 4.6** (Anthropic) for flash-moe and carry over. streamoe adds the
memory contract, the tiering, the speculation that never changes the
output, vision, more model families (Qwen3-Next, Qwen4, Nemotron-H with
its own Mamba-2 and attention kernels) and its own chat library
(`streammoe-chat-core`: templates, sampling, prompt reuse and caching,
structured output, tool calling, `Session`), written for streamoe
rather than taken from another project.

## License

streamoe is licensed in two parts; [`NOTICE`](NOTICE) has the exact
boundary.

- **MIT** ([`LICENSE-MIT`](LICENSE-MIT)) — everything in the repository
  as of commit `7d73350`: the flash-moe and moeflux code it was built
  on, and the streamoe work published under MIT up to that commit on
  [transybao1393/moeflux](https://github.com/transybao1393/moeflux). Also
  `crates/streammoe-metal/` (vendored MLX and llama.cpp kernels; see its
  own `NOTICE`). Check out `7d73350` for the MIT-only code.
- **PolyForm Noncommercial 1.0.0** ([`LICENSE.md`](LICENSE.md)) — every change
  after `7d73350`, starting with vision input, and all future work.

**Free:** personal study, research, experiments, hobby projects, and
use by schools, universities, public research organizations, charities
and government bodies.

**Commercial use** of the current tree — inside a product or service,
or for work done for a business — needs a commercial license. Contact
[@transybao1393](https://github.com/transybao1393).

streamoe is source-available, not open source in the OSI sense. See
also [`CONTRIBUTORS.md`](CONTRIBUTORS.md).

## Acknowledgements

- **@danveloper** — for building the thing the hard way, writing it
  up, and publishing everything openly. moeflux started as flash-moe
  and git history reflects that.
- **@mdegans** — for moeflux, the Rust rewrite streamoe builds on.
- **[transybao1393/moeflux](https://github.com/transybao1393/moeflux)**
  — the author's moeflux fork, where the revamp began: the memory cap,
  `F_NOCACHE` streaming and hot tier, the layer-range pipeline, KV
  formats, decode attention threads and the chat page were built and
  published there under MIT (up to commit `7d73350`) before development
  moved to streamoe.
- **Claude Opus 4.6** — for the Metal streaming-experts kernels and
  the architecture that made all of this run.
- **Anthropic** — for making Claude available to do work like this in
  the first place.
