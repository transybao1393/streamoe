# Device benchmark runbook

How to collect the same numbers on every Mac, for the paper's
cross-device tables. Run every step on each device and send back its
results folder. Every device runs the same commit, model files,
prompts and settings, so the rows can share one table.

| Device | Name to use (`D`) |
| --- | --- |
| Mac Studio, M4 Max, 36 GB | `m4max-studio-36` |
| Mac mini, M4 Pro, 48 GB | `m4pro-mbp-48` (first listed as a MacBook Pro; the name is kept so the result folders match) |
| Mac mini, 32 GB | `mini-32` |

`tools/device_bench.py info` records each Mac's exact chip, core
counts, RAM and SSD, so the names above only label the folders.

**Time per device:** about 3–4 hours for steps 1–6 (the downloads, 19
and 21 GiB, take most of it), plus 1–2 hours for each optional model in
step 7.
**Disk:** about 80 GiB free on the internal SSD. The model, its packed
3-bit copy and the kept MLX download take 54 GiB at peak (53 GiB
after), and the llama.cpp GGUF takes 21 GiB. Step 7 needs about 20 GiB
more per model.

## What we collect

| Number | Step | Why |
| --- | --- | --- |
| Chip, CPU / GPU cores, RAM, SSD model, macOS | 3 | the table's device column |
| SSD read speed: sequential, and random single experts with 1 and 6 readers | 3 | decode under a cap is bounded by these reads |
| Decode tok/s, hot-tier hits, disk MiB per token, first-token time and peak memory, at caps 3–20 GiB, 4-bit and packed 3-bit experts | 4 | the main figure: speed against the cap, per device |
| Hashes of the answers at every cap | 4 | the output must not change with the cap or the device |
| The full model check at 4 GiB (JSON, tools, multi-turn, 32K-token recall) | 5 | correctness under the cap on every device |
| MLX and llama.cpp with the whole model in RAM | 6 | the uncapped baselines on the same Mac |

## 0. Before every session

- **Power:** turn off Low Power Mode (System Settings → Energy).
- **Quit everything else:** browsers, IDEs, Docker, sync clients
  (Dropbox, iCloud Drive uploads), Time Machine (`sudo tmutil disable`
  for the session, `sudo tmutil enable` afterwards). Nothing else may use the
  Mac while a step runs.
- **Spotlight:** keep it from indexing the model folder:
  `sudo mdutil -i off ~/models` (or add the folder to Spotlight's
  Privacy list).
- **Stay awake:** run each long step under `caffeinate -i`, as shown below.
- **Services:** stop servers and background jobs (local LLM servers,
  databases, crawlers, gateways). Runs taken with them up go in
  `notes.txt` and can't go in the paper's tables.

## 1. Install (once per device)

Needs [Homebrew](https://brew.sh).

```bash
xcode-select --install                  # if git / clang are missing
curl https://sh.rustup.rs -sSf | sh     # Rust 1.89 or newer
source ~/.cargo/env                     # or open a new terminal
brew install python cmake               # Python 3.10+; cmake builds llama.cpp for step 6

# One Python environment for every script here
/opt/homebrew/bin/python3 -m venv ~/streammoe-venv
source ~/streammoe-venv/bin/activate
pip install numpy jsonschema mlx-lm     # mlx-lm also installs the `hf` downloader

git clone https://github.com/transybao1393/streamoe ~/streamoe
cd ~/streamoe
# the commit that last changed this runbook or its script
git checkout $(git log -1 --format=%h -- docs/device-bench.md tools/device_bench.py)
```

Use the same commit on every device. `device.json` records it, along
with a "dirty" flag if the tree has local changes.

**Use the environment, not the Mac's own Python.** The scripts run as
`python3 -I`, which ignores packages that `pip3` put in the user
folder. With macOS's Python 3.9, numpy is then missing, and pip
installs an mlx-lm too old for this model (0.29; Qwen3.6 needs 0.32 or
newer).

**In every new terminal**, run these first (set `D` from the table):

```bash
cd ~/streamoe && source ~/streammoe-venv/bin/activate
D=m4max-studio-36; R=~/streammoe-results/$D; mkdir -p $R
```

## 2. Get the model (once per device)

```bash
caffeinate -i python3 -I tools/get_model.py a3b --3bit --keep-source
```

This downloads Qwen3.6-35B-A3B (`mlx-community/Qwen3.6-35B-A3B-4bit`,
19 GiB, SHA-256 checked) into `~/models/qwen3-6-35b-a3b`, converts it,
and builds the packed 3-bit experts. `--keep-source` keeps the MLX
shards in `mlx-4bit/`, which the MLX baseline in step 6 loads. A
rerun after a failure resumes where it stopped.

## 3. Host check, device info, SSD

```bash
STREAMMOE_SMOKE_ARTIFACTS=~/models/qwen3-6-35b-a3b/artifacts \
STREAMMOE_SMOKE_ROOT=~/models/qwen3-6-35b-a3b/root \
  scripts/check_test_host.sh | tee $R/host-check.txt

python3 -I tools/device_bench.py info --out $R
python3 -I tools/device_bench.py ssd  --out $R
```

`ssd` reads the expert files the way the engine does (`F_NOCACHE`). It
reads 2 GiB sequentially with 1 reader and another 2 GiB with 6, then
2,000 random single experts (1.7 MiB each) with 1 reader and 2,000
different ones with 6. `F_NOCACHE` still returns pages that are
already cached, so before each pass the script evicts the files from
the page cache (`msync` `MS_INVALIDATE`, no sudo) and records the
fraction still cached (`*_cached_at_start`, which should be 0). It
takes under a minute and writes `ssd.json`.

## 4. Cap sweep (the main figure)

```bash
caffeinate -i python3 -I tools/device_bench.py sweep --out $R \
  --caps 3,4,5,6,8,12,16,20 --precisions 4,3 --reps 5 2>&1 | tee -a $R/sweep.txt
```

The 80 runs go in random order (`--order fixed` for the old order),
so heat or a background job spreads over every cap instead of landing
on the last ones. Each row also records the free memory and load
average before its run, which shows a run that something else
disturbed.

For each precision (4-bit, packed 3-bit), cap and repeat, the sweep
starts a fresh `streammoe-serve` with these settings:

- `--cap-gib CAP --precision P -c 4096 --kv f32 --temp 0`;
- the default prefetch (6) and cross-layer guess, thinking off.

It sends the three standard prompts (Photosynthesis, JavaScript,
Hiking; at most 120 tokens each, greedy, streamed) and records each
answer's speed, hits, disk reads, text and hash, plus the server's peak
footprint and budget plan.

- **Skipped caps:** a cap is skipped if free + inactive memory is
  under cap + 1.3 GiB. At 16 GiB all packed 3-bit experts fit in RAM;
  at 20 GiB all 4-bit ones do. The larger caps may not fit on the
  32 GB Mac mini. The skip is logged and is a valid result.
- **Guard:** it stops a server past cap + 1 GiB, or if swap grows by
  0.25 GiB.
- **Output:** one JSON line per run in `$R/sweep.jsonl`, and one
  summary line per run on screen.
- **Interrupted?** Rerun the same command. Finished runs are kept and
  skipped.
- **Time:** about 1–2 minutes per run, so 2–3 hours for 80 runs.

## 5. Full model check at 4 GiB

```bash
caffeinate -i python3 -I tools/model_check/qwen3_6.py --cap 4 \
  --checks short,json,tools,multi,long --long 8000,32000 \
  --out $R/check-a3b-4 2>&1 | tee $R/check-a3b-4.txt
```

Every line must be `OK`. The last line gives the peak footprint, which
must be under 4 GiB. The 32K-token recall prompt prefills in a few
minutes. On a failure, keep the folder: it has every answer and the
server log.

## 6. Uncapped baselines: MLX and llama.cpp

Both run with the whole model in RAM (about 19–21 GiB). Quit
everything else first. On the 32 GB Mac mini, check the free memory first:
`vm_stat` pages free + inactive × 16 KiB should be at least 24 GiB.
If a baseline doesn't load or swaps, write that in `$R/notes.txt`. That
is a result too: the model doesn't fit uncapped on that Mac.

**MLX**, the same weights streammoe converts from. Run each of the
three prompts once and save the output:

```bash
M=~/models/qwen3-6-35b-a3b/mlx-4bit
for p in "Explain photosynthesis to a ten-year-old in one paragraph." \
         "Write a JavaScript function that checks whether a string is a palindrome." \
         "Give me a short packing list for a weekend hiking trip."; do
  mlx_lm.generate --model $M --prompt "$p" --max-tokens 120 --temp 0 \
    --chat-template-config '{"enable_thinking": false}' 2>&1
done | tee $R/mlx.txt
pip show mlx-lm | head -2 >> $R/notes.txt
```

Each run prints `Prompt: … tokens-per-sec`, `Generation: N tokens,
X tokens-per-sec` and `Peak memory`. Thinking is off, as in the
streammoe runs.

**llama.cpp**, with the 4-bit GGUF of the same model from unsloth
(`Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, 20.6 GiB), pinned to one revision
so every device uses the same file:

```bash
caffeinate -i hf download unsloth/Qwen3.6-35B-A3B-GGUF Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  --revision a483e9e6cbd595906af30beda3187c2663a1118c --local-dir ~/models/gguf
G=~/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
git clone --depth 1 --branch b12774 https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp                                # tag b12774 = commit 171527522, the same on every Mac
cmake -B build -DGGML_METAL=ON -DLLAMA_CURL=OFF && cmake --build build -j --target llama-bench
cd ~/streamoe
/usr/bin/time -l ~/llama.cpp/build/bin/llama-bench -m $G -p 512 -n 128 -r 5 2>&1 | tee $R/llamacpp.txt
```

`llama-bench` prints its build (`build: 171527522 (12774)`) at the
end; it must be that one on every Mac. Don't use a Homebrew
`llama-bench`: Homebrew installs whatever is newest that day.

`llama-bench` prints `pp512` (prefill) and `tg128` (decode) tok/s.
`/usr/bin/time -l` adds `maximum resident set size`, the memory it used.

## 7. Optional: the other model families

These run only if time and disk allow (about 20 GiB each). Same
sweep, with fewer caps:

```bash
python3 -I tools/get_model.py nh
caffeinate -i python3 -I tools/device_bench.py sweep --out $R --feature nh \
  --caps 3,4,6,8 --precisions 4 --reps 5 2>&1 | tee -a $R/sweep.txt
caffeinate -i python3 -I tools/model_check/nemotron_h.py --cap 4 \
  --checks short,json,tools,multi,long --long 8000,32000,128000 \
  --out $R/check-nh-4 2>&1 | tee $R/check-nh-4.txt

python3 -I tools/get_model.py q4
caffeinate -i python3 -I tools/device_bench.py sweep --out $R --feature q4 \
  --caps 5,6,8,12 --precisions 4 --reps 5 2>&1 | tee -a $R/sweep.txt
```

The Nemotron-H 128K-token recall needs about 10 minutes of prefill.

## 8. Send the results

```bash
rm -f $R/streammoe-serve-*              # the built servers, not needed
cd ~/streammoe-results && tar czf $D.tgz $D
```

Send `$D.tgz`. It holds:

- `device.json`, `ssd.json`, `host-check.txt`;
- `sweep.jsonl` and `sweep.txt`, plus one server log per run;
- the `check-*` folders;
- `mlx.txt`, `llamacpp.txt` and `notes.txt`.

## Rules while it runs

- **One heavy step at a time.** The scripts take `tmp/locks/model.lock`
  and `build.lock`, so a second run waits instead of colliding.
- **Don't use the Mac during steps 4–6.** Other programs change the
  speed and the free memory.
- **Report surprises in `notes.txt`:** swap growth, a guard stop, the
  fan at full speed, an update or backup that ran anyway.
- **Never raise the caps past what the host can spare.** A cap above free
  memory makes macOS swap, which is slower than a small cap and
  says nothing about the engine.
