# Device benchmark, round 2: what to remeasure

Round 2 has two parts:

- **Part 1, now (Studio only):** checks that decide what goes into the
  frozen commit: the GPU clock during decode (ours and MLX), option C's
  memory checks, and the 4–20 GiB curve idle and under a light GPU
  load. These run on the branch `option-c`.
- **Part 2, at the tag:** a short Studio pilot, then the full remeasure
  on all Macs (sections A–I below). It waits until we send the tag.

## Part 1: before the tag

About 5 hours in all, in this order:

| Step | What | Time |
| --- | --- | --- |
| 1.0 | Setup and idle canary | 10 min |
| 1.1 | GPU clock at 20 GiB, ours and MLX (powermetrics) | 15 min |
| 1.2 | Option C memory checks | 1.5 h |
| 1.3 | The 4–20 GiB curve, idle and GPU load interleaved | 3 h |
| 1.4 | Send | 2 min |

1.1 goes first: it is the shortest and decides the most. Send its
files (1.4) as soon as it is done, then go on with 1.2.

### 1.0 Setup

Do section A first: services stopped, browsers and IDEs quit, Time
Machine and Spotlight off, Low Power Mode off, on power.

The Python environment is conda now, not the venv from round 1. Once:

```bash
conda create -n streammoe python=3.12 -y
conda activate streammoe
pip install numpy jsonschema mlx-lm
```

In every new terminal, activate it and check it. The second command
must print `ok`, and the third a path inside the conda env:

```bash
conda activate streammoe
python3 -I -c "import numpy, jsonschema, mlx_lm; print('ok')"
which python3
```

Then get the code, write the commit `git log` prints in `notes.txt`,
and take the idle canary (once per Mac):

```bash
cd ~/streamoe
git fetch && git checkout option-c && git pull
git log -1 --format='%h %s'
D=m4max-studio-36; R=~/streammoe-results/$D-p1; mkdir -p $R
python3 -I tools/device_bench.py canary --out $R
```

### 1.1 GPU clock at 20 GiB, ours and MLX

At 20 GiB every expert is in RAM, so decode does not wait for the disk.
This compares the GPU clock and the GPU state the power manager asks
for during decode, in our engine and in MLX. On the M3 Pro our decode
spends most of its time at the lowest clocks, and a light GPU load
raised the clock and cut the non-I/O time in every round, consistent
with the clock costing time there. On the M4 Max Studio (2026-12-29)
ours ran near the top clock too (median 1466 MHz, MLX 1578) and was
still 2.9x slower than MLX, so the clock does not explain the gap
there.

Both engines answer the same two long list prompts (count to 3000;
the multiplication tables to 30 x 30) with 1500 tokens each, greedy,
the end-of-answer tokens held off with a -100 logit bias so every
answer runs the full 1500. That is about 20 s of decode per answer or
more, so many powermetrics samples (one a second). The decode window
is timed inside each process, first token to last, less a second at
each end. `power` fails if an arm has fewer than 30 samples.

In a second terminal, start powermetrics and leave it running until
the MLX runs are done:

```bash
sudo powermetrics --samplers cpu_power,gpu_power -i 1000 -o ~/powermetrics-clock.txt
```

Then, in the first terminal:

```bash
caffeinate -i python3 -I tools/device_bench.py sweep --out $R/clock --caps 20 --precisions 4 --reps 3 \
  --long-decode 1500 --anchor '' 2>&1 | tee $R/clock.txt
caffeinate -i python3 -I tools/device_bench.py mlx-decode --out $R/clock \
  --mlx-model ~/models/qwen3-6-35b-a3b/mlx-4bit --reps 3 --long-decode 1500 2>&1 | tee $R/clock-mlx.txt
pip show mlx-lm | head -2 >> $R/notes.txt
```

No line may say `SHORT ANSWER`. Stop powermetrics (Ctrl-C in the
second terminal), then:

```bash
cp ~/powermetrics-clock.txt $R/
python3 -I tools/device_bench.py power --out $R/clock --powermetrics $R/powermetrics-clock.txt \
  --mlx $R/clock/mlx-decode.jsonl 2>&1 | tee $R/clock-power.txt
```

The `cp` puts the raw powermetrics file in `$R`, so it goes in the
archive; send it even if `power` fails. `clock-power.txt` has, for our
decode and MLX's: clocks and power, the share of decode time at each
GPU clock, the requested GPU states, and our runs per round and per
prompt. About 15 minutes. Now do 1.4 once and send `$D-p1.tgz`, then go
on with 1.2.

### 1.2 Option C memory checks

The Studio had the most unplanned memory at open (+0.19 to +0.23 GiB,
up to +0.32 at peak). Each check logs the unplanned memory at open, the
footprint at open, the peak, and the growth from open to peak. It fails
when the growth is more than 256 MiB (64 MiB of the 320 MiB reserve
left; it was 192 of 256 before 2026-12-29). On the M3 Pro one full
suite once grew 184 MiB and 75 MiB when repeated, so the suite at 4 GiB, 4-bit runs 5 times, with the
footprint logged every 50 ms (`footprint.csv` in each folder: time,
MiB, the peak so far, the check group running) to show where any
growth happens; a spike shorter than 50 ms shows as a step in the
peak.

The full suite 5 times at 4 GiB 4-bit, then the other precision and cap
pairs (`bits:cap`) once each, then parallel requests (`-np 2`) at each.
At 3 GiB the full suite runs with turbo4 KV: the 33,500-token context
needs 1.28 GiB of F32 KV, and the plan (3.36 GiB) does not fit the cap
(Studio, 2026-12-29). With turbo4 it passed on the M3 Pro (27 of 27,
growth 91 MiB, peak 2.78 GiB).

```bash
FULL=(--checks short,json,tools,multi,long,cancel --long 8000,32000 --footprint-log-ms 50)
for i in 1 2 3 4 5; do
  caffeinate -i python3 -I tools/model_check/qwen3_6.py --cap 4 --serve-args "--precision 4" "${FULL[@]}" \
    --out $R/check-4-bit-4-run$i 2>&1 | tee $R/check-4-bit-4-run$i.txt
done
caffeinate -i python3 -I tools/model_check/qwen3_6.py --cap 4 --serve-args "--precision 3" "${FULL[@]}" \
  --out $R/check-3-bit-4 2>&1 | tee $R/check-3-bit-4.txt
for bits in 4 3; do
  caffeinate -i python3 -I tools/model_check/qwen3_6.py --cap 3 --serve-args "--precision $bits --kv turbo4" "${FULL[@]}" \
    --out $R/check-$bits-bit-3-turbo4 2>&1 | tee $R/check-$bits-bit-3-turbo4.txt
done
for cfg in 4:4 4:3 3:4 3:3; do
  bits=${cfg%%:*}; cap=${cfg#*:}
  caffeinate -i python3 -I tools/model_check/qwen3_6.py --cap $cap --serve-args "--precision $bits -np 2" \
    --checks parallel --footprint-log-ms 50 --out $R/check-$bits-bit-$cap-np2 2>&1 | tee $R/check-$bits-bit-$cap-np2.txt
done
grep -h "\[check\]" $R/check-*.txt
```

About 1.5 hours: each full suite about 8 minutes (most of it reading
the 32K prompt twice), each `-np 2` check about 2. Every line must be
`OK`, and each `[check] memory:` line shows the growth. If `-np 2` does
not open at a cap (the server says the plan does not fit), that is a
valid result: write it in `notes.txt`.

### 1.3 The 4–20 GiB curve, idle and GPU load interleaved

Each config runs twice back to back, idle and with a light GPU load (a
small kernel every 2 ms), which of the two goes first alternating, so
both conditions see the same state of the Mac. The anchor runs idle.

```bash
caffeinate -i python3 -I tools/device_bench.py anchor --out $R/curve 2>&1 | tee $R/curve.txt
caffeinate -i python3 -I tools/device_bench.py sweep --out $R/curve --caps 4,6,8,12,16,20 \
  --precisions 4 --reps 5 --gpu-load 2>&1 | tee -a $R/curve.txt
python3 -I tools/device_bench.py summary --out $R/curve | tee $R/curve-summary.txt
```

`anchor` makes 5 runs of 4-bit at 4 GiB (about 10 minutes) and saves
their median non-I/O time. If they spread more than 10% it stops and
saves nothing: find what else is running before going on. During the
sweep the anchor runs again every 10 configs. If one is more than 10%
off, the runs since the last good anchor are repeated (twice at most).
If it is still off, the sweep stops with a message. Its data stays,
marked unstable. Fix the cause and run the same command again. The
sweep is 60 runs plus the anchors, about 3 hours. `curve-summary.txt`
ends with the GPU-load run against the idle run per cap, paired by
rep.

### 1.4 Send

```bash
(cd ~/streammoe-results && tar czf $D-p1.tgz $D-p1)
```

Send it after 1.1, and again when everything is done.

## Part 1b: decode attention (step A2), one session

The new CPU decode attention (`7fec2fe`) serves the 8 query heads of a
KV head together on NEON; on the M3 Pro one layer runs 5–9× faster.
This session measures it on the Studio against `871c010` (the build of
Part 1): at 20 GiB, where the Studio trace put long answers' slowdown
in attention, and at 4 GiB after 8K and 32K prompts. It also checks
decode against MLX token by token, and takes one GPU timeline of the
new build. The new build also skips the expert-read pool when a layer
has no misses (step A, ~40 µs a layer at 100% hits), so the short
answers at 20 GiB get a third arm, `a2` (`7fec2fe`, before step A).

| Step | What | Time |
| --- | --- | --- |
| 1b.0 | Setup, three builds | 10 min |
| 1b.1 | 20 GiB short answers, 5 rounds of 3 arms | 5 min |
| 1b.2 | 20 GiB 1500-token answers, 5 pairs | 13 min |
| 1b.3 | GPU timeline, new build, 20 GiB, 1500-token answers | 3 min |
| 1b.4 | Decode against MLX (builds the test first) | 10 min |
| 1b.5 | 4 GiB after 8K and 32K prompts, 3 pairs | 24 min |
| 1b.6 | Send | 1 min |

About an hour in all. If the session must stay near 30 minutes, run
1b.0–1b.4, send (1b.6), and run 1b.5 in a later session: it is the
longest and the M3 Pro already measured it (4.2 → 6.7 tok/s after 8K,
1.7 → 4.3–5.3 after 32K).

### 1b.0 Setup

Section A as in Part 1: services stopped, browsers and IDEs quit, Time
Machine and Spotlight off, Low Power Mode off, on power. Then:

```bash
conda activate streammoe
cd ~/streamoe
git fetch && git checkout option-c && git pull
D=m4max-studio-36; R=~/streammoe-results/$D-a2; mkdir -p $R
git log -1 --format='%h %s' | tee $R/notes.txt
git worktree add ~/streamoe-871c010 871c010
git worktree add ~/streamoe-7fec2fe 7fec2fe
for w in ~/streamoe-871c010 ~/streamoe-7fec2fe ~/streamoe; do
  cargo build --release --manifest-path $w/tools/serve/Cargo.toml --no-default-features --features a3b || break
done
cp ~/streamoe-871c010/tools/serve/target/release/streammoe-serve $R/serve-old
cp ~/streamoe-7fec2fe/tools/serve/target/release/streammoe-serve $R/serve-a2
cp tools/serve/target/release/streammoe-serve $R/serve-new
ls -l $R/serve-old $R/serve-a2 $R/serve-new
```

The three builds must all be there before going on. The arms name
their server with `BIN=` (an `ab` arm is `name=BIN=path`, arms
separated by `;`, the whole list in double quotes):

```bash
A2="old=BIN=$R/serve-old;new=BIN=$R/serve-new"
A3="old=BIN=$R/serve-old;a2=BIN=$R/serve-a2;new=BIN=$R/serve-new"
```

`ab-summary --ref old` pairs every arm with `old` by round. `--ref`
takes the arm's name without the load (`old`, not `old-idle`); an
unknown name is an error.

### 1b.1 Short answers at 20 GiB

```bash
caffeinate -i python3 -I tools/device_bench.py ab --out $R/short-20 --bin $R/serve-new --caps 20 --precisions 4 \
  --reps 5 --arms "$A3" 2>&1 | tee $R/short-20.txt
python3 -I tools/device_bench.py ab-summary --out $R/short-20 --ref old 2>&1 | tee -a $R/short-20.txt
```

### 1b.2 1500-token answers at 20 GiB

```bash
caffeinate -i python3 -I tools/device_bench.py ab --out $R/long-20 --bin $R/serve-new --caps 20 --precisions 4 \
  --reps 5 --long-decode 1500 --arms "$A2" 2>&1 | tee $R/long-20.txt
python3 -I tools/device_bench.py ab-summary --out $R/long-20 --ref old 2>&1 | tee -a $R/long-20.txt
```

Both summaries must end with `answers identical across arms: True`.

### 1b.3 GPU timeline of the new build

The same setup as the trace of Part 1 (20 GiB, 1500-token answers),
for the late-token attention gap (`full_attn.cmd1` → `cmd2_3`):

```bash
mkdir -p $R/trace
STREAMMOE_GPU_TIMING=$R/trace/gpu-timeline.txt caffeinate -i python3 -I tools/device_bench.py sweep \
  --out $R/trace --bin $R/serve-new --caps 20 --precisions 4 --reps 1 --long-decode 1500 --anchor '' \
  2>&1 | tee $R/trace.txt
python3 -I tools/gpu_timing_report.py $R/trace/gpu-timeline.txt > $R/trace/report.txt
```

Tracing slows decode a little: the tok/s of this run is not a result,
the timeline is.

### 1b.4 Decode against MLX

MLX prefills a 1,100-token prompt (the start of `docs/technical.md`)
and then takes 64 tokens one at a time, each its own greedy choice;
the fixture keeps its top 40 after the prompt and after each token.
The Rust test feeds the same tokens to streammoe at a 4 GiB cap and
checks every step: MLX's argmax (unless MLX's top two are within 0.1)
and at least 19 of its top 20. It runs twice, with the CPU decode
attention (the new kernel) and with the GPU one.

```bash
python3 -I tools/mlx_reference/generate_decode_goldens.py --model ~/models/qwen3-6-35b-a3b/mlx-4bit \
  --variant qwen3-6-35b-a3b --text docs/technical.md \
  --out crates/streammoe/tests/fixtures/mlx_decode_golden_qwen3-6-35b-a3b.txt 2>&1 | tee $R/mlx-decode-golden.txt
cp crates/streammoe/tests/fixtures/mlx_decode_golden_qwen3-6-35b-a3b.txt $R/
export STREAMMOE_SMOKE_ARTIFACTS=~/models/qwen3-6-35b-a3b/artifacts STREAMMOE_SMOKE_ROOT=~/models/qwen3-6-35b-a3b/root
for sdpa in cpu gpu; do
  STREAMMOE_TEST_CAP_GIB=4 STREAMMOE_DECODE_SDPA=$sdpa cargo test --release -p streammoe \
    --features model-qwen3-6-35b-a3b --test mlx_regression mlx_decode_regression_a3b -- --ignored --nocapture \
    2>&1 | tee $R/mlx-decode-$sdpa.txt
done
```

Each test file ends with a line `[decode] 65 steps, lowest top-20
overlap N` and `test result: ok` or the steps that failed. Send the
fixture either way: it goes into the repository.

### 1b.5 After 8K and 32K prompts at 4 GiB

Three pairs, the order alternating:

```bash
ctx() {
  caffeinate -i python3 -I tools/model_check/qwen3_6.py --bin $R/serve-$1 --cap 4 --serve-args "--precision 4" \
    --checks long --long 8000,32000 --out $R/ctx-$1-r$2 2>&1 | tee $R/ctx-$1-r$2.txt
}
ctx old 1; ctx new 1
ctx new 2; ctx old 2
ctx old 3; ctx new 3
grep -h "long/" $R/ctx-old-r1.txt $R/ctx-new-r1.txt $R/ctx-new-r2.txt $R/ctx-old-r2.txt \
  $R/ctx-old-r3.txt $R/ctx-new-r3.txt | tee $R/ctx-summary.txt
```

### 1b.6 Send

```bash
git worktree remove ~/streamoe-871c010; git worktree remove ~/streamoe-7fec2fe
(cd ~/streammoe-results && tar czf $D-a2.tgz --exclude "$D-a2/serve-old" --exclude "$D-a2/serve-a2" \
  --exclude "$D-a2/serve-new" $D-a2)
```

## Part 1b, follow-up: decode against a float32 MLX fixture

Run this before Part 1c; the tag waits for it. In 1b.4 the decode check
failed at steps 14, 24, 39, 40, 41, 44 and 60, the same with both
decode attentions. The fixture's logits were bf16, though: all 2,600
of them sit on the bf16 grid (steps of 0.125 from 16 up), so MLX's
rank 20 is full of ties and the old rule (19 of MLX's top 20) cannot
tell a tie from a real difference. This session makes the fixture
again with every floating-point array of the MLX model cast to float32
(the quantized weights unchanged), then runs the new check on the new
build and on `871c010`, to see whether any difference left is old or
new.

The new check, per step: our argmax's MLX logit must be within a
tolerance of MLX's top-1, and each token of our top 20 must have an MLX
logit within the tolerance of MLX's rank-20 logit. Each step also
prints `need` (the tolerance that step would pass with) and the largest
|ours − MLX| over MLX's top 40. The tolerance is provisional (0.05);
it will be set from this session's numbers.

| Step | What | Time |
| --- | --- | --- |
| f.0 | Setup, the `871c010` worktree | 5 min |
| f.1 | MLX fixture, float32 | 4 min |
| f.2 | New build: CPU and GPU decode attention | 5 min |
| f.3 | `871c010`: one build, the same two runs | 10 min |
| f.4 | Send | 1 min |

Each step records the host state (the canary, `pmset -g therm`, power,
load, free memory) before and after in `$R/host.jsonl`.

### f.0 Setup

Section A as in Part 1. Then:

```bash
conda activate streammoe
cd ~/streamoe
git fetch && git checkout option-c && git pull
D=m4max-studio-36; R=~/streammoe-results/$D-f32; mkdir -p $R
git log -1 --format='%h %s' | tee $R/notes.txt
git worktree add ~/streamoe-871c010 871c010
cp crates/streammoe/tests/mlx_regression.rs ~/streamoe-871c010/crates/streammoe/tests/
export STREAMMOE_SMOKE_ARTIFACTS=~/models/qwen3-6-35b-a3b/artifacts STREAMMOE_SMOKE_ROOT=~/models/qwen3-6-35b-a3b/root
F=crates/streammoe/tests/fixtures/mlx_decode_golden_qwen3-6-35b-a3b.txt
[ -f $F ] && mv $F $R/mlx_decode_golden_bf16.txt
hs() { python3 -I -c 'import json,sys; sys.path.insert(0, "tools/model_check"); import common
print(json.dumps({"step": sys.argv[1], **common.host_state(common.build_canary())}))' "$1" | tee -a $R/host.jsonl; }
```

### f.1 MLX fixture, float32

```bash
hs f.1-before
python3 -I tools/mlx_reference/generate_decode_goldens.py --model ~/models/qwen3-6-35b-a3b/mlx-4bit \
  --variant qwen3-6-35b-a3b --dtype float32 --text docs/technical.md --out $F 2>&1 | tee $R/mlx-decode-golden.txt
hs f.1-after
head -1 $F; cp $F $R/
```

The header line must end in `dtype=float32 logits=float32
on_bf16_grid=0/2600` (or a handful, not hundreds); the script stops
by itself above 1%. The fed tokens can differ from the bf16 fixture's:
that is expected.

### f.2 New build

```bash
for sdpa in cpu gpu; do
  hs f.2-$sdpa-before
  STREAMMOE_TEST_CAP_GIB=4 STREAMMOE_DECODE_SDPA=$sdpa cargo test --release -p streammoe \
    --features model-qwen3-6-35b-a3b --test mlx_regression mlx_decode_regression_a3b -- --ignored --nocapture \
    2>&1 | tee $R/mlx-decode-new-$sdpa.txt
  hs f.2-$sdpa-after
done
```

### f.3 `871c010`

The same test file and fixture, on the build of Part 1:

```bash
cp $F ~/streamoe-871c010/$F
for sdpa in cpu gpu; do
  hs f.3-$sdpa-before
  (cd ~/streamoe-871c010 && STREAMMOE_TEST_CAP_GIB=4 STREAMMOE_DECODE_SDPA=$sdpa cargo test --release -p streammoe \
    --features model-qwen3-6-35b-a3b --test mlx_regression mlx_decode_regression_a3b -- --ignored --nocapture) \
    2>&1 | tee $R/mlx-decode-old-$sdpa.txt
  hs f.3-$sdpa-after
done
```

A failing step is printed with `FAIL` and doesn't stop the run; each
file ends with `[decode] 65 steps, tolerance 0.05: largest need ...;
max |d| over MLX's top 40: median ..., 90% ..., max ...`, then `test
result`. Send the four files either way.

### f.4 Send

```bash
git worktree remove --force ~/streamoe-871c010   # --force: the copied test file and fixture
(cd ~/streammoe-results && tar czf $D-f32.tgz $D-f32)
```

The fixture in `$R` goes into the repository; the one under
`crates/streammoe/tests/fixtures/` can stay, untracked, until then.

## Part 2: at the tag

The first round (commit c465776) can't go in the paper as it is:

- **Prefetch:** decode read about twice the expert bytes it needed (the
  cross-layer prefetch bug, `docs/known-issues.md`), so every capped
  number is low.
- **Hot tier:** it is now sized from the memory measured at open, so
  each cap holds a slightly different number of experts.
- **The runs themselves:** each config ran twice in a fixed order,
  with some services still running, and llama.cpp builds differed
  between the Macs.

This round redoes the measurements on all three Macs with the fixed
build. The model files from round 1 stay; nothing is downloaded again
except llama.cpp's source.

| Device | Name to use now (`D`) | Round 1 folder |
| --- | --- | --- |
| Mac Studio, M4 Max, 36 GB | `m4max-studio-36` | `m4max-studio-36` |
| Mac mini, M4 Pro, 48 GB | `m4pro-mini-48` | `m4pro-mbp-48` (the old name was wrong: it is a Mac mini, Mac16,11) |
| Mac mini, M4, 32 GB | `mini-32` | `mini-32` |

**Time per Mac (Part 2):** about 4–5 hours; the Studio about 8 (pilot,
prefetch widths, step F).

The steps refer to `docs/device-bench.md` (the runbook) for details.

## A. Before you start

Follow the runbook's step 0 strictly this time. Results taken with
other programs running can't go in the tables:

- Stop every service and background job: local LLM servers, chat apps,
  gateways, databases, sync clients. Round 1 on the Studio had a
  personal chat app (about 20 GB) and a gateway running.
- Quit browsers and IDEs.
- Turn off Time Machine (`sudo tmutil disable`) and Spotlight for the
  models (`sudo mdutil -i off ~/models`).
- Turn off Low Power Mode, and keep the Mac on power.
- Write anything that ran anyway in `$R/notes.txt`.

Check that nothing large is left (the largest processes, RSS in KiB):

```bash
ps -Ao rss,comm -r | head -8
```

## B. Update the code

`TAG` is the tag we send, the same commit on every Mac; `D` comes from
the table above:

```bash
conda activate streammoe && cd ~/streamoe
git fetch --tags && git checkout TAG
git log -1 --format='%h %s'
D=m4max-studio-36; R=~/streammoe-results/$D-r2; mkdir -p $R
```

The sweep builds `streammoe-serve` itself. Leave the round 1 folders
as they are; this round writes to `$D-r2`.

## C. Device info and SSD (runbook step 3)

```bash
python3 -I tools/device_bench.py info --out $R
python3 -I tools/device_bench.py ssd  --out $R
```

The SSD test is fixed. Each pass now reads its own data and starts
from an empty page cache. In `ssd.json`, every `*_cached_at_start`
should be 0.

## C2. Idle canary and anchor value (once per Mac at the tag)

```bash
python3 -I tools/device_bench.py canary --out $R
caffeinate -i python3 -I tools/device_bench.py anchor --out $R 2>&1 | tee $R/anchor.txt
```

`anchor` runs 4-bit at 4 GiB 5 times and saves the median non-I/O time
in `$R/anchor-ref.json`. If the runs spread more than 10%, it saves
nothing and stops: find what else is running first. The sweep checks
an anchor run against this value every 10 runs (see Part 1.3).

## C3. Studio only: pilot, before the other Macs start

```bash
for cfg in 4:4 4:20 3:4 3:16; do
  caffeinate -i python3 -I tools/device_bench.py sweep --out $R/pilot --caps ${cfg#*:} \
    --precisions ${cfg%%:*} --reps 5 --anchor-ref $R/anchor-ref.json 2>&1 | tee -a $R/pilot.txt
done
python3 -I tools/device_bench.py summary --out $R/pilot | tee $R/pilot-summary.txt
```

Then MLX 5 times (section H's loop with `1 2 3 4 5`). Send
`pilot-summary.txt`, `pilot.txt` and `mlx.txt` before starting
anything else. The other Macs start only after we confirm: no
`REGRESSION` line (server-only time under 2 ms per token), no run
dropped without a clear reason, and I/O wait and the rest shown for
every row.

## D. Cap sweep (runbook step 4), 5 runs in random order

```bash
caffeinate -i python3 -I tools/device_bench.py sweep --out $R \
  --caps 3,4,5,6,8,12,16,20 --precisions 4,3 --reps 5 2>&1 | tee -a $R/sweep.txt
```

If the sweep stops on an unstable anchor, fix the cause and run the
same command again: it repeats only the runs that are missing or
marked.

There are 80 runs in random order, taking 2–3 hours. Each row now
saves the full answer text and the free memory and load average
before its run. On the 32 GB mini the 16 and 20 GiB caps may be
skipped for lack of free memory. That is a valid result.

## E. Studio and M4 mini: prefetch width, caps 4 and 8

Is 6 (the default) the fastest number of experts to read ahead? Five
widths, 5 rounds each, the order rotated each round:

```bash
ARMS='p6=ARGS=--prefetch 6;p0=ARGS=--prefetch 0;p2=ARGS=--prefetch 2;p4=ARGS=--prefetch 4;p8=ARGS=--prefetch 8'
for cap in 4 8; do
  for bits in 4 3; do
    caffeinate -i python3 -I tools/device_bench.py ab --out $R/prefetch-$bits-bit-$cap --caps $cap \
      --precisions $bits --reps 5 --arms "$ARMS" 2>&1 | tee -a $R/prefetch.txt
    python3 -I tools/device_bench.py ab-summary --out $R/prefetch-$bits-bit-$cap --ref p6 \
      | tee $R/prefetch-$bits-bit-$cap-summary.txt
  done
done
```

These are 100 runs, about 2.5 hours. The M4 Pro mini skips this step.

## F. Studio only: where the time goes with everything in RAM

This is review point 12. At 20 GiB with 4-bit experts, nothing is read
from disk, and streammoe (28 tok/s) is about 4× slower than MLX
(118 tok/s). A GPU timeline shows how each token's ~36 ms splits into
GPU busy time, GPU idle time and CPU time.

```bash
mkdir -p $R/profile
STREAMMOE_GPU_TIMING=$R/profile/gpu-timeline.txt caffeinate -i python3 -I tools/device_bench.py sweep \
  --out $R/profile --bin $R/streammoe-serve-a3b --caps 20 --precisions 4 --reps 1 2>&1 | tee $R/profile.txt
python3 -I tools/gpu_timing_report.py $R/profile/gpu-timeline.txt > $R/profile/report.txt
```

Tracing slows decode a little. The tok/s in this run is not a
result; the report is.

## G. Model check at 4 GiB (runbook step 5)

Run it again: the hot tier is now sized differently, and the cap must
still hold.

```bash
caffeinate -i python3 -I tools/model_check/qwen3_6.py --cap 4 \
  --checks short,json,tools,multi,long,cancel --long 8000,32000 \
  --out $R/check-a3b-4 2>&1 | tee $R/check-a3b-4.txt
```

Every line must be `OK`, with the peak under 4 GiB and the growth
from open to peak (the `[check] memory:` line) under 192 MiB.

## H. Baselines (runbook step 6), one llama.cpp everywhere

- **llama.cpp:** build tag `b12774` from source, as the runbook now
  shows, and run `llama-bench` with `-r 5`. Round 1 used three
  different Homebrew builds (12774, 12110, 12359). Check that the last
  line of `llamacpp.txt` says `build: 171527522 (12774)`.
- **MLX:** run the runbook's loop 3 times, so there are 3 runs per
  prompt:

  ```bash
  M=~/models/qwen3-6-35b-a3b/mlx-4bit
  for i in 1 2 3; do
    for p in "Explain photosynthesis to a ten-year-old in one paragraph." \
             "Write a JavaScript function that checks whether a string is a palindrome." \
             "Give me a short packing list for a weekend hiking trip."; do
      mlx_lm.generate --model $M --prompt "$p" --max-tokens 120 --temp 0 \
        --chat-template-config '{"enable_thinking": false}' 2>&1
    done
  done | tee $R/mlx.txt
  pip show mlx-lm | head -2 >> $R/notes.txt
  ```

On the 32 GB mini, check free memory first, as the runbook says.

## I. Send

```bash
find $R -name 'streammoe-serve-*' -type f -delete
(cd ~/streammoe-results && tar czf $D-r2.tgz $D-r2)
```

Send `$D-r2.tgz`, with `notes.txt` saying what (if anything) ran
besides the benchmark.

## Not needed on these Macs

- **Optional families (runbook step 7):** skip them this round unless
  there is time left. If you do run them, use `--reps 5`.
- **Downloads:** the model and the GGUF from round 1 are reused.
- **M3 Pro (review point 9):** remeasured on the development Mac at
  the same commit.
