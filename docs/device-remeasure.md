# Device benchmark, round 2: what to remeasure

Round 2 has two parts:

- **Part 1, now (Studio only):** checks that decide what
  goes into the frozen commit: option C's memory checks and the
  Studio's 4–20 GiB curve. These run on the branch
  `option-c`.
- **Part 2, at the tag:** a short Studio pilot, then the full remeasure
  on all Macs (sections A–I below). It waits until we send the tag.

## Part 1: before the tag

### 1.0 Setup

Do section A first: services stopped, browsers and IDEs quit, Time
Machine and Spotlight off, Low Power Mode off, on power. Then:

```bash
cd ~/streamoe && source ~/streammoe-venv/bin/activate
git fetch && git checkout option-c && git pull
git log -1 --format='%h %s'                       # write it in notes.txt
D=m4max-studio-36; R=~/streammoe-results/$D-p1; mkdir -p $R
python3 -I tools/device_bench.py canary --out $R  # idle canary, once per Mac
```

### 1.1 Studio only: option C memory checks

The Studio had the most unplanned memory at open (+0.19 to +0.23 GiB,
up to +0.32 at peak). Each check logs the unplanned memory at open, the
footprint at open, the peak, and the growth from open to peak. It fails
when the growth is 192 MiB or more (64 MiB of the 256 MiB reserve left).

```bash
for cap in 3 4; do
  for bits in 4 3; do
    caffeinate -i python3 -I tools/model_check/qwen3_6.py --cap $cap --serve-args "--precision $bits" \
      --checks short,json,tools,multi,long,cancel --long 8000,32000 \
      --out $R/check-$bits-bit-$cap 2>&1 | tee $R/check-$bits-bit-$cap.txt
    caffeinate -i python3 -I tools/model_check/qwen3_6.py --cap $cap --serve-args "--precision $bits -np 2" \
      --checks parallel --out $R/check-$bits-bit-$cap-np2 2>&1 | tee $R/check-$bits-bit-$cap-np2.txt
  done
done
grep -h "\[check\]" $R/check-*.txt
```

About 2 hours. Every line must be `OK`, and each `[check] memory:` line
shows the growth. If `-np 2` does not open at a cap (the server says the
plan does not fit), that is a valid result: write it in `notes.txt`.

### 1.2 Studio only: the 4–20 GiB curve with C

Two conditions, each in its own folder with its own anchor value:
idle, and with a light GPU load (a small kernel every 2 ms) running the
whole time.

```bash
caffeinate -i python3 -I tools/device_bench.py anchor --out $R/curve-idle 2>&1 | tee $R/curve-idle.txt
caffeinate -i python3 -I tools/device_bench.py sweep --out $R/curve-idle --caps 4,5,6,8,12,16,20 \
  --precisions 4,3 --reps 5 2>&1 | tee -a $R/curve-idle.txt

tools/chat/target/release/gpu_canary --load 36000 &   # light GPU load, up to 10 h
caffeinate -i python3 -I tools/device_bench.py anchor --out $R/curve-gpuload 2>&1 | tee $R/curve-gpuload.txt
caffeinate -i python3 -I tools/device_bench.py sweep --out $R/curve-gpuload --caps 4,5,6,8,12,16,20 \
  --precisions 4,3 --reps 5 2>&1 | tee -a $R/curve-gpuload.txt
kill %1
```

`anchor` makes 5 runs of 4-bit at 4 GiB and saves their median non-I/O
time. If they spread more than 10% it stops and saves nothing: find what
else is running before going on. During the sweep the anchor runs again
every 10 runs. If one is more than 10% off, the runs since the last good
anchor are repeated (twice at most). If it is still off, the sweep stops
with a message. Its data stays, marked unstable. Fix the cause and run
the same command again. Each condition takes about 3 hours.

### 1.3 Send

```bash
cd ~/streammoe-results && tar czf $D-p1.tgz $D-p1
```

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

Check that nothing large is left:

```bash
ps -Ao rss,comm -r | head -8            # the largest processes, RSS in KiB
```

## B. Update the code

```bash
cd ~/streamoe && source ~/streammoe-venv/bin/activate
git fetch --tags && git checkout TAG     # the tag we send; the same commit on every Mac
git log -1 --format='%h %s'
D=m4max-studio-36; R=~/streammoe-results/$D-r2; mkdir -p $R   # D from the table above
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
an anchor run against this value every 10 runs (see Part 1.2).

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
rm -f $R/streammoe-serve-* $R/*/streammoe-serve-*
cd ~/streammoe-results && tar czf $D-r2.tgz $D-r2
```

Send `$D-r2.tgz`, with `notes.txt` saying what (if anything) ran
besides the benchmark.

## Not needed on these Macs

- **Optional families (runbook step 7):** skip them this round unless
  there is time left. If you do run them, use `--reps 5`.
- **Downloads:** the model and the GGUF from round 1 are reused.
- **M3 Pro (review point 9):** remeasured on the development Mac at
  the same commit.
