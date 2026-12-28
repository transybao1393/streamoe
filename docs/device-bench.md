# Device benchmark runbook

How to collect the same numbers on every Mac, for the paper's
cross-device tables. Run every step on each device and send back its
results folder. Every device runs the same commit, model files,
prompts and settings, so the rows can share one table.

| Device | Name to use (`D`) |
| --- | --- |
| Mac Studio, M4 Max, 32 GB | `m4max-studio-32` |
| MacBook Pro, M4 Pro, 48 GB | `m4pro-mbp-48` |
| Mac mini, 36 GB | `mini-36` |

`tools/device_bench.py info` records each Mac's exact chip, core
counts, RAM and SSD, so the names above only label the folders.

**Time per device:** about 3–4 hours for steps 1–6 (the download takes
most of it), plus 1–2 hours for each optional model in step 7.
**Disk:** about 60 GiB free on the internal SSD. The model, its 3-bit
copy and the kept MLX download are about 45 GiB, plus a GGUF for the
llama.cpp baseline.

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

- **Power:** plug in the MacBook Pro. Turn off Low Power Mode in
  System Settings → Battery (Energy Saver on the desktops).
- **Quit everything else:** browsers, IDEs, Docker, sync clients
  (Dropbox, iCloud Drive uploads), Time Machine (`tmutil disable` for
  the session, `tmutil enable` afterwards). Nothing else may use the
  Mac while a step runs.
- **Spotlight:** keep it from indexing the model folder:
  `sudo mdutil -i off ~/models` (or add the folder to Spotlight's
  Privacy list).
- **Stay awake:** run each long step under `caffeinate -i`, as shown below.
- **Thermals:** the Mac mini and Mac Studio need nothing special. Keep the
  MacBook Pro open, on a hard surface.

## 1. Install (once per device)

```bash
xcode-select --install                  # if git / clang are missing
curl https://sh.rustup.rs -sSf | sh     # Rust 1.89 or newer
pip3 install numpy jsonschema mlx-lm    # mlx-lm only for step 6
brew install llama.cpp                  # only for step 6

git clone https://github.com/transybao1393/streamoe ~/streamoe
cd ~/streamoe
# the commit that last changed this runbook or its script
git checkout $(git log -1 --format=%h -- docs/device-bench.md tools/device_bench.py)
```

Use the same commit on every device. `device.json` records it, along
with a "dirty" flag if the tree has local changes.

## 2. Get the model (once per device)

```bash
cd ~/streamoe
caffeinate -i python3 -I tools/get_model.py a3b --3bit --keep-source
```

This downloads Qwen3.6-35B-A3B (`mlx-community/Qwen3.6-35B-A3B-4bit`,
19 GiB, SHA-256 checked) into `~/models/qwen3-6-35b-a3b`, converts it,
and builds the packed 3-bit experts. `--keep-source` keeps the MLX
shards in `mlx-4bit/`, which the MLX baseline in step 6 loads. A
rerun after a failure resumes where it stopped.

## 3. Host check, device info, SSD

```bash
cd ~/streamoe
D=m4max-studio-32                           # this device's name from the table
R=~/streammoe-results/$D; mkdir -p $R

STREAMMOE_SMOKE_ARTIFACTS=~/models/qwen3-6-35b-a3b/artifacts \
STREAMMOE_SMOKE_ROOT=~/models/qwen3-6-35b-a3b/root \
  scripts/check_test_host.sh | tee $R/host-check.txt

python3 -I tools/device_bench.py info --out $R
python3 -I tools/device_bench.py ssd  --out $R
```

`ssd` reads the expert files the way the engine does (`F_NOCACHE`,
which bypasses the page cache). It reads 2 GiB sequentially with 1 reader and 2 GiB with 6, then
2,000 random single experts (1.7 MiB each) with 1 reader and with 6.
It takes under a minute and writes `ssd.json`.

## 4. Cap sweep (the main figure)

```bash
caffeinate -i python3 -I tools/device_bench.py sweep --out $R \
  --caps 3,4,5,6,8,12,16,20 --precisions 4,3 --reps 2 2>&1 | tee -a $R/sweep.txt
```

For each precision (4-bit, packed 3-bit), cap and repeat, the sweep
starts a fresh `streammoe-serve` with these settings:

- `--cap-gib CAP --precision P -c 4096 --kv f32 --temp 0`;
- the default prefetch (6) and cross-layer guess, thinking off.

It sends the three standard prompts (Photosynthesis, JavaScript,
Hiking; at most 120 tokens each, greedy, streamed) and records each
answer's speed, hits, disk reads and hash, plus the server's peak
footprint and budget plan.

- **Skipped caps:** a cap is skipped if free + inactive memory is
  under cap + 1.3 GiB. At 16 GiB all packed 3-bit experts fit in RAM;
  at 20 GiB all 4-bit ones do. The larger caps may not fit on the
  32 GB Mac. The skip is logged and is a valid result.
- **Guard:** it stops a server past cap + 1 GiB, or if swap grows by
  0.25 GiB.
- **Output:** one JSON line per run in `$R/sweep.jsonl`, and one
  summary line per run on screen.
- **Interrupted?** Rerun the same command. Finished runs are kept and
  skipped.
- **Time:** about 1–2 minutes per run, so about an hour for 32 runs.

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
everything else first. On the 32 GB Mac, check that
`python3 -I tools/device_bench.py info --out $R` reports at least
24 GiB `free_inactive_gib`.

**MLX**, the same weights streammoe converts from. Run each of the
three prompts once and save the output:

```bash
M=~/models/qwen3-6-35b-a3b/mlx-4bit
for p in "Explain photosynthesis to a ten-year-old in one paragraph." \
         "Write a JavaScript function that checks whether a string is a palindrome." \
         "Give me a short packing list for a weekend hiking trip."; do
  mlx_lm.generate --model $M --prompt "$p" --max-tokens 120 --temp 0 2>&1
done | tee $R/mlx.txt
```

Each run prints `Prompt: … tokens-per-sec`, `Generation: N tokens,
X tokens-per-sec` and `Peak memory`. If `mlx_lm.generate --help` lists a
chat-template option, turn thinking off (`enable_thinking: false`),
so the answers match the streammoe runs. Note in `$R/notes.txt` whether
it was on. Also note the version: `pip3 show mlx-lm | head -2 >> $R/notes.txt`.

**llama.cpp**, with a 4-bit GGUF of the same model (Q4_K_M). Note
the exact file name and its Hugging Face repo in `$R/notes.txt`, and use
the same file on every device:

```bash
G=~/models/gguf/Qwen3.6-35B-A3B-Q4_K_M.gguf
/usr/bin/time -l llama-bench -m $G -p 512 -n 128 -r 3 2>&1 | tee $R/llamacpp.txt
llama-cli --version 2>&1 | head -2 >> $R/notes.txt
```

`llama-bench` prints `pp512` (prefill) and `tg128` (decode) tok/s.
`/usr/bin/time -l` adds `maximum resident set size`, the memory it used.

## 7. Optional: the other model families

These run only if time and disk allow (about 20 GiB each). Same
sweep, with fewer caps:

```bash
python3 -I tools/get_model.py nh
caffeinate -i python3 -I tools/device_bench.py sweep --out $R --feature nh \
  --caps 3,4,6,8 --precisions 4 --reps 2 2>&1 | tee -a $R/sweep.txt
caffeinate -i python3 -I tools/model_check/nemotron_h.py --cap 4 \
  --checks short,json,tools,multi,long --long 8000,32000,128000 \
  --out $R/check-nh-4 2>&1 | tee $R/check-nh-4.txt

python3 -I tools/get_model.py q4
caffeinate -i python3 -I tools/device_bench.py sweep --out $R --feature q4 \
  --caps 5,6,8,12 --precisions 4 --reps 2 2>&1 | tee -a $R/sweep.txt
```

The Nemotron-H 128K-token recall needs about 10 minutes of prefill.

## 8. Send the results

```bash
cd ~/streammoe-results && tar czf $D.tgz $D
```

Send `$D.tgz`. It holds:

- `device.json`, `ssd.json`, `host-check.txt`;
- `sweep.jsonl` and `sweep.txt`, plus one server log per run;
- the `check-*` folders;
- `mlx.txt`, `llamacpp.txt` and `notes.txt`.

The `streammoe-serve-*` binaries in it can be deleted first, to make
the archive smaller.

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
