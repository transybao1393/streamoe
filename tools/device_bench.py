#!/usr/bin/env python3
"""Collect the per-device numbers: the Mac, its SSD, and decode speed
over a range of memory caps. Directions: docs/device-bench.md.

    python3 -I tools/device_bench.py info  --out DIR
    python3 -I tools/device_bench.py ssd   --out DIR [--model M]
    python3 -I tools/device_bench.py sweep --out DIR [--model M] [--feature a3b]
                                           [--caps 3,4,5,6,8,12,16,20] [--reps 5]
                                           [--precisions 4,3] [--order random|fixed]

`info` writes device.json (chip, RAM, GPU cores, macOS, SSD, power,
commit). `ssd` reads the model's expert files with F_NOCACHE, the way
the engine does: sequential 8 MiB blocks and random single experts, each
with 1 and 6 readers at once (the default prefetch). Every pass reads
its own data and starts from an emptied page cache (msync
MS_INVALIDATE, no sudo); the cached fraction is recorded per pass. `sweep` starts a
fresh `streammoe-serve` per (precision, cap, rep), in random order by
default, sends the three
standard prompts greedy (docs/benchmarks.md), and records per prompt
the decode tok/s, time to first token, hot-tier hits, disk MiB per
token and the answer (text and hash), plus the server's peak footprint,
budget plan, and the free memory and load average before the run. A cap the host can't hold (free + inactive < cap + 1.3
GiB) is skipped and logged. Results are appended to DIR/sweep.jsonl,
so an interrupted sweep can rerun with the missing caps.

Python 3.9+, standard library only. Uses tools/model_check/common.py
for the build, the locks and the memory guard.
"""

import argparse
import concurrent.futures
import ctypes
import fcntl
import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools" / "model_check"))
import common  # noqa: E402

GIB = 1 << 30
MIB = 1 << 20
F_NOCACHE = 48  # <sys/fcntl.h>

# The standard prompts and token limit (docs/benchmarks.md, Test setup).
PROMPTS = [
    ("photosynthesis", "Explain photosynthesis to a ten-year-old in one paragraph."),
    ("javascript", "Write a JavaScript function that checks whether a string is a palindrome."),
    ("hiking", "Give me a short packing list for a weekend hiking trip."),
]
MAX_TOKENS = 120
# Long answers for clock and power captures (`--long-decode N`): N tokens
# of decode is many powermetrics samples (one a second). Lists, so the
# model does not stop early.
LONG_PROMPTS = [
    ("count", "Count from 1 to 3000, writing each number in digits on its own line. "
              "Do not skip any number and do not stop early."),
    ("times", "Write out the multiplication tables from 1 x 1 up to 30 x 30, one equation per line "
              "in the form '7 x 8 = 56'. Do not skip any line and do not stop early."),
]
MODELS = {"a3b": "~/models/qwen3-6-35b-a3b", "nh": "~/models/nemotron-h-30b-a3b",
          "q4": "~/models/qwen4-35b-a3b"}


def sh(*cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.stdout.strip()


# --- info ---------------------------------------------------------------


def info(a):
    hw = sh("system_profiler", "SPHardwareDataType")
    gpu = sh("system_profiler", "SPDisplaysDataType")
    model = Path(os.path.expanduser(a.model or MODELS["a3b"]))
    disk = sh("diskutil", "info", sh("df", str(model if model.exists() else Path.home())).splitlines()[-1].split()[0])
    field = lambda text, key: (re.search(rf"^\s*{key}:\s*(.+)$", text, re.M) or [None, None])[1]
    d = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "model_name": field(hw, "Model Name"),
        "model_id": sh("sysctl", "-n", "hw.model"),
        "chip": field(hw, "Chip"),
        "cpu_cores": field(hw, "Total Number of Cores"),
        "perf_cores": sh("sysctl", "-n", "hw.perflevel0.physicalcpu"),
        "eff_cores": sh("sysctl", "-n", "hw.perflevel1.physicalcpu"),
        "gpu_cores": field(gpu, "Total Number of Cores"),
        "ram_gb": int(sh("sysctl", "-n", "hw.memsize")) / 1e9,
        "macos": sh("sw_vers", "-productVersion") + " (" + sh("sw_vers", "-buildVersion") + ")",
        "model_dir": str(model),
        "disk_device": field(disk, "Device / Media Name"),
        "nvme_model": field(sh("system_profiler", "SPNVMeDataType"), "Model"),
        "disk_capacity": field(sh("system_profiler", "SPNVMeDataType"), "Capacity"),
        "disk_protocol": field(disk, "Protocol"),
        "disk_internal": field(disk, "Device Location"),
        "disk_solid_state": field(disk, "Solid State"),
        "free_inactive_gib": round(common.free_gib(), 2),
        "swap_used_gib": round(common.swap_used(), 2),
        "power": sh("pmset", "-g", "batt").splitlines()[0] if sh("pmset", "-g", "batt") else None,
        "low_power_mode": "lowpowermode 1" in sh("pmset", "-g").replace("  ", " "),
        "commit": sh("git", "-C", str(REPO), "rev-parse", "--short", "HEAD"),
        "dirty": bool(sh("git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no")),
        "rustc": sh("rustc", "--version"),
    }
    (a.out / "device.json").write_text(json.dumps(d, indent=1))
    print(json.dumps(d, indent=1))


# --- ssd ----------------------------------------------------------------


def open_nocache(path):
    fd = os.open(path, os.O_RDONLY)
    fcntl.fcntl(fd, F_NOCACHE, 1)
    return fd


LIBC = ctypes.CDLL(None, use_errno=True)
LIBC.mmap.restype = ctypes.c_void_p
LIBC.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
LIBC.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
LIBC.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
PROT_READ, MAP_SHARED, MS_INVALIDATE = 1, 1, 2


def page_cache(files, drop):
    """The fraction of `files` in the page cache (mincore); with `drop`,
    first evict their clean pages (msync MS_INVALIDATE, no sudo).
    F_NOCACHE reads still hit pages that are already cached."""
    page, held, total = os.sysconf("SC_PAGE_SIZE"), 0, 0
    for f in files:
        size = f.stat().st_size
        fd = os.open(f, os.O_RDONLY)
        addr = LIBC.mmap(None, size, PROT_READ, MAP_SHARED, fd, 0)
        os.close(fd)
        if addr in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), f"mmap {f}")
        if drop:
            LIBC.msync(addr, size, MS_INVALIDATE)
        n = (size + page - 1) // page
        vec = ctypes.create_string_buffer(n)
        LIBC.mincore(addr, size, vec)
        held += sum(b & 1 for b in vec.raw)
        total += n
        LIBC.munmap(addr, size)
    return held / total


def ssd(a):
    root = Path(os.path.expanduser(a.model or MODELS["a3b"])) / "root" / "packed_experts"
    files = sorted(root.glob("layer_*.bin"))
    if not files:
        sys.exit(f"no layer files in {root}")
    size = files[0].stat().st_size
    expert = size // a.experts
    res = {"files": len(files), "layer_bytes": size, "expert_bytes": expert,
           "cached_before": round(page_cache(files, drop=False), 3)}
    fds = [open_nocache(f) for f in files]

    def timed(name, readers, n, jobs):
        """One pass from an emptied page cache; `jobs` are (fd, offset)."""
        res[f"{name}_cached_at_start"] = round(page_cache(files, drop=True), 3)
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(readers) as ex:
            got = sum(ex.map(lambda j: len(os.pread(j[0], n, j[1])), jobs))
        dt = time.time() - t0
        res[f"{name}_gb_s"] = round(got / dt / 1e9, 2)
        return dt

    # Sequential: 8 MiB blocks, 2 GiB with 1 reader, another 2 GiB with 6.
    blocks = [(fd, off) for fd in fds for off in range(0, size, 8 * MIB)]
    half = 2 * GIB // (8 * MIB)
    timed("seq_1", 1, 8 * MIB, blocks[:half])
    timed("seq_6", 6, 8 * MIB, blocks[half:2 * half])

    # Random single experts, 1 and 6 readers (prefetch 6): 2000 distinct
    # experts per pass, none shared between the passes.
    slots = [(fd, e * expert) for fd in fds for e in range(a.experts)]
    random.Random(1).shuffle(slots)
    for i, readers in enumerate((1, 6)):
        jobs = slots[i * 2000:(i + 1) * 2000]
        dt = timed(f"rand_{readers}", readers, expert, jobs)
        res[f"rand_{readers}_ms_per_expert"] = round(dt / len(jobs) * 1e3 * readers, 3)
    for fd in fds:
        os.close(fd)
    res["cached_after"] = round(page_cache(files, drop=True), 3)
    (a.out / "ssd.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# --- sweep --------------------------------------------------------------


def metrics(port):
    text = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10).read().decode()
    out = {}
    for name in ("memory_peak_bytes", "memory_bytes", "memory_cap_bytes", "hot_tier_capacity",
                 "hot_tier_resident", "hot_tier_hit_ratio", "decode_disk_mib_per_token"):
        m = re.search(rf"^\S*{name}\s+(\S+)", text, re.M)
        out[name] = float(m.group(1)) if m else None
    return out


def stop_ids(model):
    """The ids of the tokens that end an answer, from the model's
    tokenizer.json (in it or its mlx-4bit/, as chat-core finds it)."""
    for f in (Path(model) / "mlx-4bit/tokenizer.json", Path(model) / "tokenizer.json"):
        if f.exists():
            added = json.loads(f.read_text())["added_tokens"]
            return sorted(t["id"] for t in added if t["content"] in ("<|im_end|>", "<|endoftext|>", "</s>"))
    sys.exit(f"[bench] no tokenizer.json in {model} or its mlx-4bit/")


def ask(port, text, max_tokens=MAX_TOKENS, ban=()):
    """One greedy streamed request: (answer, time to first token, timings).
    `ban`: token ids given a -100 logit bias, so the answer runs to
    max_tokens."""
    body = {"messages": [{"role": "user", "content": text}], "temperature": 0,
            "logit_bias": {str(t): -100 for t in ban},
            "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0, first, content, timings = time.time(), None, "", {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            timings = ev.get("timings") or timings
            for ch in ev.get("choices", []):
                piece = (ch.get("delta") or {}).get("content")
                if piece:
                    first = first or time.time() - t0
                    content += piece
    return content, first, timings


# What the drop rule compares. The canary's CPU check is recorded but
# not used: it varies ±8% on an idle Mac (2026-12-28).
CANARY_KEYS = ("lm_head_decode", "layer_decode")


def build_canary():
    """tools/chat's gpu_canary (no model): a fixed GPU / CPU check."""
    cmd = ["cargo", "build", "--release", "--manifest-path", str(REPO / "tools/chat/Cargo.toml"), "--bin", "gpu_canary"]
    with common.Lock("build", "device_bench gpu_canary"):
        env = {**os.environ, "CARGO_BUILD_JOBS": os.environ.get("CARGO_BUILD_JOBS", "4")}
        r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"[bench] gpu_canary build failed:\n{r.stderr[-3000:]}")
    return REPO / "tools/chat/target/release/gpu_canary"


def host_state(canary):
    """The canary's line, `pmset -g therm`, and the GPU's active
    frequency when `sudo powermetrics` runs without a password."""
    st = {"t": time.strftime("%H:%M:%S"), "load_avg": [round(x, 2) for x in os.getloadavg()]}
    try:
        r = subprocess.run([str(canary)], capture_output=True, text=True, timeout=60)
        st["canary"] = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as e:  # noqa: BLE001 - recorded, the run goes on
        st["canary"] = None
        st["canary_error"] = f"{type(e).__name__}: {e}"
    r = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True)
    st["therm"] = " ".join(l.strip() for l in r.stdout.splitlines() if l.strip() and "No " not in l) or "none"
    r = subprocess.run(["sudo", "-n", "powermetrics", "--samplers", "gpu_power", "-n", "1", "-i", "500"],
                       capture_output=True, text=True)
    m = re.search(r"GPU HW active frequency: (\d+) MHz", r.stdout)
    st["gpu_mhz"] = int(m.group(1)) if m else None
    return st


def spin_split(log):
    """Per request, from the server's cumulative `[spin]` lines: (ns spent
    spinning, waits ended while spinning, waits that blocked)."""
    rows = [tuple(int(v) for v in re.findall(r"=(\d+)", l))
            for l in log.read_text(errors="replace").splitlines() if l.startswith("[spin] ")]
    prev, out = (0, 0, 0), []
    for r in rows:
        out.append(tuple(b - a for a, b in zip(prev, r)))
        prev = r
    return out


def io_split(log):
    """Per request, from the server's `[io] pre` / `[io] post` rows
    (STREAMMOE_SERVE_IO_CSV): decode tokens, engine decode ms and I/O
    wait ms."""
    head, rows = None, []
    for line in log.read_text(errors="replace").splitlines():
        f = line.split()
        if line.startswith("[io] header"):
            head = f[2].split(",")
        elif line.startswith(("[io] pre", "[io] post")) and head:
            rows.append(dict(zip(head, (float(x) if x else 0.0 for x in f[2].split(",")))))
    out = []
    for pre, post in zip(rows[::2], rows[1::2]):
        n = post["decode_tokens"] - pre["decode_tokens"]
        out.append((n, (post["decode_ns"] - pre["decode_ns"]) / 1e6, (post["io_wait_ns"] - pre["io_wait_ns"]) / 1e6))
    return out


def anchor_rest(row):
    """An anchor run's engine non-I/O ms per token (total over prompts)."""
    try:
        return round(split_ms(row)[3], 1)
    except (KeyError, ZeroDivisionError, TypeError):
        return None


def head_commit():
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True)
    return r.stdout.strip() or None


def anchor_ref(a):
    """The Mac's saved anchor value for this commit (`anchor`), or exit."""
    f = Path(a.anchor_ref) if a.anchor_ref else a.out / "anchor-ref.json"
    if not f.exists():
        sys.exit(f"[bench] no anchor value at {f}: run `device_bench.py anchor --out DIR` first "
                 "(5 anchor runs, services stopped)")
    ref = json.loads(f.read_text())
    if ref.get("commit") != head_commit():
        sys.exit(f"[bench] the anchor value is for commit {ref.get('commit')}, this is {head_commit()}: "
                 "take it again at this commit")
    return ref


def anchor(a):
    """The Mac's anchor value, once per commit: 5 anchor runs (services
    stopped), the median engine non-I/O ms per token saved in
    DIR/anchor-ref.json. A spread over `--anchor-tol` saves nothing."""
    model = Path(os.path.expanduser(a.model or MODELS.get(a.feature, MODELS["a3b"])))
    binary = Path(a.bin) if a.bin else common.build(a.feature)
    prec, cap = (int(a.anchor.split(":")[0]), float(a.anchor.split(":")[1]))
    canary = None if a.no_canary else build_canary()
    base = None if a.no_canary else baseline(a, canary)
    rows = a.out / "anchor-runs.jsonl"
    rests = []
    for k in range(1, 6):
        print(f"[bench] anchor run {k} of 5", flush=True)
        rests.append(anchor_rest(run(a, binary, model, a.feature, prec, cap, 200 + k, rows, canary, base)))
    if None in rests:
        sys.exit(f"[bench] an anchor run failed ({rests}); see {rows} and the server logs")
    med = statistics.median(rests)
    spread = (max(rests) - min(rests)) / med
    print(f"[bench] anchor rest ms/token: {', '.join(f'{x:.1f}' for x in rests)} (median {med:.1f}, "
          f"spread {spread * 100:.0f}%)", flush=True)
    if spread > a.anchor_tol:
        sys.exit(f"[bench] the anchor runs spread {spread * 100:.0f}% (> {a.anchor_tol * 100:.0f}%): "
                 "the Mac is not steady. Find what runs before the sweep; nothing was saved.")
    ref = {"rest_ms": round(med, 1), "runs": rests, "precision": prec, "cap": cap, "commit": head_commit(),
           "taken": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (a.out / "anchor-ref.json").write_text(json.dumps(ref, indent=1) + "\n")
    print(f"[bench] saved {a.out / 'anchor-ref.json'}", flush=True)


def mark_dropped(rows, runs, why):
    """Mark the given (prec, cap, rep, started) runs dropped in sweep.jsonl."""
    keys = {tuple(j[:4]) for j in runs}
    lines = []
    for line in rows.read_text().splitlines():
        r = json.loads(line)
        if (r["precision"], r["cap"], r["rep"], r["started"]) in keys and not r.get("dropped"):
            r["dropped"] = why
        lines.append(json.dumps(r))
    rows.write_text("\n".join(lines) + "\n")


def canary_off(st, base, tol):
    """Which canary numbers are more than `tol` off the idle baseline."""
    c = (st or {}).get("canary")
    if not c:
        return ["no canary"]
    return [f"{k} {c[k]:.3g} vs {base[k]:.3g}" for k in CANARY_KEYS if abs(c[k] / base[k] - 1) > tol]


def canary_median(canary):
    runs = [host_state(canary)["canary"] for _ in range(5)]
    runs = [r for r in runs if r]
    if not runs:
        sys.exit("[bench] gpu_canary gave no result")
    base = {k: sorted(r[k] for r in runs)[len(runs) // 2] for k in runs[0]}
    base["runs"] = runs
    base["taken"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    return base


def canary(a):
    """The Mac's idle baseline (`canary --out DIR`): median of 5 canaries
    on an idle Mac, in DIR/idle-canary.json. Take it once per Mac; each
    sweep is checked against it (`sweep --idle FILE`)."""
    base = canary_median(build_canary())
    (a.out / "idle-canary.json").write_text(json.dumps(base, indent=1) + "\n")
    print(json.dumps({k: base[k] for k in CANARY_KEYS}))


def baseline(a, canary):
    """The sweep's starting canary, kept in DIR/canary-baseline.json so an
    interrupted sweep keeps the same reference. With `--idle FILE` (the
    Mac's idle baseline) a start more than `--canary-tol` off it stops
    the sweep, and runs are compared with the idle baseline."""
    f = a.out / "canary-baseline.json"
    if f.exists():
        start = json.loads(f.read_text())
    else:
        start = canary_median(canary)
        f.write_text(json.dumps(start, indent=1) + "\n")
    print(f"[bench] starting canary: {json.dumps({k: start[k] for k in CANARY_KEYS})}", flush=True)
    if not a.idle:
        return start
    idle = json.loads(Path(a.idle).read_text())
    off = canary_off({"canary": start}, idle, a.canary_tol)
    if off:
        f.unlink()
        sys.exit(f"[bench] the Mac is not as fast as when idle ({'; '.join(off)}): "
                 "find what runs (Activity Monitor, GPU History) and start again")
    return idle


def sweep(a):
    feature = a.feature
    model = Path(os.path.expanduser(a.model or MODELS.get(feature, MODELS["a3b"])))
    binary = Path(a.bin) if a.bin else common.build(feature)
    if not a.bin:  # the build path is shared by every feature: keep this one
        keep = a.out / f"streammoe-serve-{feature}"
        keep.write_bytes(binary.read_bytes())
        keep.chmod(0o755)
        binary = keep
    canary = None if a.no_canary else build_canary()
    base = None if a.no_canary else baseline(a, canary)
    rows = a.out / "sweep.jsonl"
    done = set()
    if rows.exists():
        for line in rows.read_text().splitlines():
            r = json.loads(line)
            if not r.get("dropped"):
                done.add((r["feature"], r["precision"], r["cap"], r["rep"], r.get("load", "idle")))
    precisions = [int(p) for p in a.precisions.split(",")]
    if 3 in precisions and not (model / "root-3bit").exists():
        print(f"[bench] no {model}/root-3bit: skipping 3-bit (get_model.py --3bit makes it)")
        precisions.remove(3)
    caps = [float(c) for c in a.caps.split(",")]
    jobs = [(prec, cap, rep) for prec in precisions for cap in caps for rep in range(1, a.reps + 1)]
    # Random order by default, so a slow drift (heat, a background job)
    # spreads over every config instead of landing on the last caps.
    if a.order == "random":
        random.Random(a.seed).shuffle(jobs)
    # The anchor: one fixed config (`--anchor PREC:CAP`) run first and
    # then after every `--anchor-every` runs, as rep 101, 102, … Its
    # engine non-I/O time is compared with the Mac's saved value
    # (`--anchor-ref`); more than `--anchor-tol` off repeats the runs
    # since the last good anchor. `summary` shows its drift.
    if a.anchor:
        ap_, ac_ = a.anchor.split(":")
        anchor = (int(ap_), float(ac_))
        with_anchor, k = [], 0
        for i, job in enumerate(jobs):
            if i % a.anchor_every == 0:
                k += 1
                with_anchor.append((*anchor, 100 + k))
            with_anchor.append(job)
        k += 1
        jobs = with_anchor + [(*anchor, 100 + k)]
        # A resumed sweep starts with a fresh anchor (rep 1001, 1002, …):
        # the runs it repeats need one before them.
        if done:
            n = 1 + sum(1 for f, p_, c_, r_, l_ in done if r_ > 1000)
            jobs.insert(0, (*anchor, 1000 + n))
    regressions = 0
    ref = anchor_ref(a) if a.anchor else None
    loader = build_canary() if a.gpu_load else None
    since, redone = [], 0  # runs since the last good anchor; blocks repeated
    queue = list(jobs)
    i = 0
    while queue:
        prec, cap, rep = queue.pop(0)
        i += 1
        # With `--gpu-load` every config runs twice back to back, idle and
        # under gpu_canary's light GPU load, the first of the two
        # alternating; the anchor runs idle only.
        loads = ["idle"]
        if a.gpu_load and rep <= 100:
            loads = ["idle", "gpu"] if i % 2 else ["gpu", "idle"]
        loads = [l for l in loads if (feature, prec, cap, rep, l) not in done]
        if not loads:
            continue
        free = common.free_gib()
        for _ in range(6):  # the last server's memory takes a moment to return
            if free >= cap + 1.3:
                break
            time.sleep(10)
            free = common.free_gib()
        if free < cap + 1.3:
            print(f"[bench] {i}/{len(jobs)} {prec}-bit cap {cap:g} r{rep}: skipped, "
                  f"free + inactive {free:.1f} < {cap + 1.3:.1f} GiB")
            continue
        print(f"[bench] run {i} of {len(jobs)}", flush=True)
        for load in loads:
            if a.gpu_load:
                print(f"[bench] {load}", flush=True)
            hog = subprocess.Popen([loader, "--load", "36000"], stderr=subprocess.DEVNULL) if load == "gpu" else None
            try:
                # A run whose canary is off the idle baseline, before or
                # after, is kept but marked dropped, and repeated (at most
                # 2 more times). Runs are never picked by their tok/s.
                # Under the GPU load the canary is off by design: no check.
                for attempt in range(3):
                    row = run(a, binary, model, feature, prec, cap, rep, rows,
                              None if hog else canary, base, load if a.gpu_load else None)
                    if not row.get("dropped"):
                        break
                    print(f"[bench] dropped ({row['dropped']}); repeating", flush=True)
                    time.sleep(30)
            finally:
                if hog:
                    hog.kill()
                    hog.wait()
            regressions += bool(row.get("server_overhead_over"))
            if rep <= 100:
                since.append((prec, cap, rep, row["started"], row.get("load", "idle")))
        if rep <= 100:
            continue
        # An anchor: its non-I/O time against the Mac's saved value.
        rest = anchor_rest(row)
        off = rest is None or abs(rest / ref["rest_ms"] - 1) > a.anchor_tol
        if off and since and redone < a.anchor_retries:
            redone += 1
            print(f"[bench] anchor rest {rest} ms vs saved {ref['rest_ms']} ms: "
                  f"repeating the {len(since)} run(s) since the last good anchor", flush=True)
            mark_dropped(rows, since, f"anchor rest {rest} ms vs {ref['rest_ms']} ms")
            for j in since:
                done.discard((feature, *j[:3], j[4]))
            again = list(dict.fromkeys(j[:3] for j in since))
            queue = again + [(prec, cap, rep + 50)] + queue
            since = []
        elif off and since:
            # Still off after the repeats: keep the data, mark the block
            # unstable and stop.
            mark_dropped(rows, since, f"unstable: anchor rest {rest} ms vs {ref['rest_ms']} ms after "
                                      f"{a.anchor_retries} repeats")
            sys.exit(f"[bench] STOPPED: the anchor is still {rest} ms vs the saved {ref['rest_ms']} ms after "
                     f"{a.anchor_retries} repeats. The last {len(since)} run(s) are kept in {rows}, marked "
                     "unstable. Find what changed on the Mac (Activity Monitor, heat, power), then rerun "
                     "the same command: it repeats the unstable runs.")
        elif off:
            sys.exit(f"[bench] STOPPED: the first anchor is {rest} ms vs the saved {ref['rest_ms']} ms. "
                     "The Mac is not as it was when the anchor value was taken.")
        else:
            since, redone = [], 0
    if regressions:
        sys.exit(f"[bench] {regressions} run(s) over the server-only limit ({a.server_limit_ms} ms/token)")


def run(a, binary, model, feature, prec, cap, rep, rows, canary=None, base=None, load=None):
    log = a.out / f"serve-{feature}-{prec}bit-{cap:g}-r{rep}{'-' + load if load else ''}.log"
    extra = ["--precision", str(prec), "--kv", "f32", "--temp", "0", *a.serve_args.split()]
    row = {"feature": feature, "precision": prec, "cap": cap, "rep": rep, "free_gib_before": round(common.free_gib(), 2),
           "load_avg_before": [round(x, 2) for x in os.getloadavg()], "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if load:
        row["load"] = load
    if canary:
        row["host_before"] = host_state(canary)
    os.environ["STREAMMOE_SERVE_IO_CSV"] = "1"  # the engine's own decode time, per request
    with common.Lock("model", f"device_bench {feature} {prec}-bit cap {cap}"):
        t0 = time.time()
        srv = common.Server(binary, model, cap, a.ctx, a.port, extra, log)
        try:
            if not srv.wait_ready():
                row["error"] = srv.killed or "the server did not start (see the log)"
            else:
                row["open_s"] = round(time.time() - t0, 1)
                row["prompts"] = []
                long_n = getattr(a, "long_decode", 0)
                for name, text in (LONG_PROMPTS if long_n else PROMPTS):
                    t_send = time.time()
                    content, first, t = ask(a.port, text, long_n or MAX_TOKENS, stop_ids(model) if long_n else ())
                    if long_n and (t.get("predicted_n") or 0) < 0.9 * long_n:
                        print(f"[bench] SHORT ANSWER: {name} stopped at {t.get('predicted_n')} of {long_n} tokens",
                              flush=True)
                    row["prompts"].append({
                        "t_send": round(t_send, 2), "t_done": round(time.time(), 2),
                        "name": name, "tok_s": t.get("predicted_per_second"), "tokens": t.get("predicted_n"),
                        "prompt_tokens": t.get("prompt_n"), "prompt_tok_s": t.get("prompt_per_second"),
                        "first_token_s": round(first, 3) if first else None,
                        "hot_hit_rate": t.get("hot_hit_rate"), "disk_mib_per_token": t.get("disk_mib_per_token"),
                        "answer_sha": hashlib.sha256(content.encode()).hexdigest()[:16],
                        "answer": content,
                    })
                row["metrics"] = metrics(a.port)
        except Exception as e:  # keep the row; the log has the details
            row["error"] = f"{type(e).__name__}: {e}"
        finally:
            srv.stop()
    if canary:
        row["host_after"] = host_state(canary)
        off = canary_off(row["host_before"], base, a.canary_tol) + canary_off(row["host_after"], base, a.canary_tol)
        if off:
            row["dropped"] = "canary: " + "; ".join(off)
    # Server-only time per token: the server's decode time less the
    # engine's (sampling, text, streaming). A few ms at most; more is a
    # server regression (2026-12-28: a vocabulary copy per token cost
    # 16-27 ms).
    if "prompts" in row:
        spins = spin_split(log)
        for p, (n, eng, io), sp in zip(row["prompts"], io_split(log), spins or [None] * len(row["prompts"])):
            if sp and n:
                p["spin_ms_per_token"] = round(sp[0] / 1e6 / n, 2)
                p["spin_waits_done"], p["spin_waits_blocked"] = sp[1], sp[2]
            if n and p["tokens"] and p["tok_s"]:
                server_ms = p["tokens"] / p["tok_s"] * 1e3
                p["engine_ms_per_token"] = round(eng / n, 2)
                p["io_wait_ms_per_token"] = round(io / n, 2)
                p["server_only_ms_per_token"] = round((server_ms - eng) / n, 2)
        over = [p["server_only_ms_per_token"] for p in row["prompts"]
                if p.get("server_only_ms_per_token", 0) > a.server_limit_ms]
        if over:
            row["server_overhead_over"] = over
    plan = re.search(r"\[budget\] cap .*", log.read_text(errors="replace"))
    row["plan"] = plan.group(0) if plan else None
    row["guard"] = srv.killed
    with rows.open("a") as f:
        f.write(json.dumps(row) + "\n")
    if "prompts" in row:
        ps = row["prompts"]
        m = row["metrics"]
        hits = " / ".join(f"{(p['hot_hit_rate'] or 0) * 100:.0f}" for p in ps)
        disk = " / ".join(f"{p['disk_mib_per_token'] or 0:.0f}" for p in ps)
        tok = sum(p["tokens"] or 0 for p in ps) / max(1e-9, sum((p["tokens"] or 0) / (p["tok_s"] or 1e9) for p in ps))
        only = " / ".join(f"{p.get('server_only_ms_per_token', 0):.1f}" for p in ps)
        print(f"[bench] {feature} {prec}-bit cap {cap:g} r{rep}: {tok:.2f} tok/s, "
              f"hits {hits}%, disk {disk} MiB/tok, server-only {only} ms/tok, "
              f"peak {(m['memory_peak_bytes'] or 0) / GIB:.2f} GiB", flush=True)
        if row.get("server_overhead_over"):
            print(f"[bench] REGRESSION: server-only time {row['server_overhead_over']} ms/token "
                  f"> {a.server_limit_ms} ms", flush=True)
    else:
        print(f"[bench] {feature} {prec}-bit cap {cap:g} r{rep}: FAILED: {row.get('error')}", flush=True)
    return row


def ab(a):
    """Paired A/B with one server binary: `--arms 'off=;spin500=STREAMMOE_SPIN_WAIT_US=500'`
    (name=ENV=VALUE,…; empty for none; `ARGS=…` adds server arguments,
    e.g. `p0=ARGS=--prefetch 0`, `BIN=…` another streammoe-serve build,
    e.g. `old=BIN=/tmp/serve-old`) at one precision and cap, each arm
    idle and, with `--cpu-load`, under 2 × `yes`, with `--gpu-load` under
    gpu_canary's light GPU load; `--reps` rounds, the arm order rotated
    each round. Rows in DIR/<arm>-<load>/sweep.jsonl;
    `ab-summary` pairs them by round."""
    model = Path(os.path.expanduser(a.model or MODELS.get(a.feature, MODELS["a3b"])))
    binary = Path(a.bin) if a.bin else common.build(a.feature)
    canary = None if a.no_canary else build_canary()
    base = None if a.no_canary else baseline(a, canary)
    loader = build_canary() if a.gpu_load else None
    loads = ["idle"] + (["cpu"] if a.cpu_load else []) + (["gpu"] if a.gpu_load else [])
    arms = []
    for spec in a.arms.split(";"):
        name, _, env = spec.partition("=")
        envs = dict(e.split("=", 1) for e in env.split(",") if e)
        for load in loads:
            arms.append((f"{name}-{load}", envs, load))
    keys = {k for _, e, _ in arms for k in e if k not in ("ARGS", "BIN")}
    prec, cap = int(a.precisions.split(",")[0]), float(a.caps.split(",")[0])
    for r in range(1, a.reps + 1):
        k = (r - 1) % len(arms)
        for name, envs, load in arms[k:] + arms[:k]:
            out = a.out / name
            out.mkdir(parents=True, exist_ok=True)
            rows = out / "sweep.jsonl"
            if rows.exists() and any(json.loads(l)["rep"] == r and not json.loads(l).get("dropped")
                                     for l in rows.read_text().splitlines()):
                continue
            for key in keys:
                os.environ.pop(key, None)
            os.environ.update({k: v for k, v in envs.items() if k not in ("ARGS", "BIN")})
            hogs = [subprocess.Popen(["yes"], stdout=subprocess.DEVNULL) for _ in range(2)] if load == "cpu" else []
            if load == "gpu":
                hogs = [subprocess.Popen([loader, "--load", "36000"], stderr=subprocess.DEVNULL)]
            try:
                print(f"[ab] round {r} of {a.reps}: {name}", flush=True)
                ns = argparse.Namespace(**{**vars(a), "out": out,
                                           "serve_args": f"{a.serve_args} {envs.get('ARGS', '')}".strip()})
                run(ns, Path(envs["BIN"]) if "BIN" in envs else binary, model, a.feature, prec, cap, r, rows, canary, base)
            finally:
                for h in hogs:
                    h.kill()
    for key in keys:
        os.environ.pop(key, None)


def split_ms(r):
    """(server, engine, I/O wait, rest, server-only) ms per token over a
    run's prompts: total time / total tokens."""
    ps = r["prompts"]
    n = sum(p["tokens"] for p in ps)
    srv = sum(p["tokens"] / p["tok_s"] * 1e3 for p in ps) / n
    eng = sum(p["engine_ms_per_token"] * p["tokens"] for p in ps) / n
    io = sum(p["io_wait_ms_per_token"] * p["tokens"] for p in ps) / n
    return srv, eng, io, eng - io, srv - eng


def ab_summary(a):
    """Each arm against the first, paired by round (both runs kept)."""
    arms = sorted(d.name for d in a.out.iterdir() if (d / "sweep.jsonl").exists())
    data = {}
    for arm in arms:
        for line in (a.out / arm / "sweep.jsonl").read_text().splitlines():
            r = json.loads(line)
            if "prompts" in r and not r.get("dropped"):
                data[(arm, r["rep"])] = r
    print("| Arm | Rounds | Server ms/token | Engine | I/O wait | Rest | Server-only | Answers |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for arm in arms:
        v = [split_ms(r) for (x, _), r in sorted(data.items()) if x == arm]
        ans = {tuple(p["answer_sha"] for p in r["prompts"]) for (x, _), r in data.items() if x == arm}
        print(f"| {arm} | {len(v)} | " + " | ".join(f"{statistics.median(c):.1f}" for c in zip(*v)) + f" | {len(ans)} set(s) |")
    print()
    for load in sorted({x.rsplit("-", 1)[1] for x in arms}):
        group = [x for x in arms if x.endswith("-" + load)]
        ref = next((x for x in group if x == f"{a.ref}-{load}"), None)
        if ref is None:
            sys.exit(f"[bench] no arm {a.ref!r} under load {load} (arms: {', '.join(group)}); "
                     "pass --ref with an arm's name without the load, e.g. --ref old")
        for arm in group:
            if arm == ref:
                continue
            pairs = [(split_ms(data[(ref, n)]), split_ms(data[(arm, n)])) for (x, n) in sorted(data)
                     if x == arm and (ref, n) in data]
            d = lambda i: ", ".join(f"{b[i] - p[i]:+.1f}" for p, b in pairs)
            gain = [(p[0] - b[0]) / p[0] * 100 for p, b in pairs]
            print(f"{arm} vs {ref}, {len(pairs)} pairs: server {d(0)}; I/O wait {d(2)}; rest {d(3)}; "
                  f"gain {min(gain):+.1f}% to {max(gain):+.1f}% (median {statistics.median(gain):+.1f}%)")
    allans = {tuple(p["answer_sha"] for p in r["prompts"]) for r in data.values()}
    print(f"\nanswers identical across arms: {len(allans) == 1}")


PM_FIELDS = {
    "p_mhz": None,  # from the P cluster(s), below
    "e_mhz": r"E-Cluster HW active frequency: ([\d.]+) MHz",
    "gpu_mhz": r"GPU HW active frequency: ([\d.]+) MHz",
    "gpu_active_pct": r"GPU HW active residency: +([\d.]+)%",
    "cpu_mw": r"^CPU Power: ([\d.]+) mW",
    "gpu_mw": r"^GPU Power: ([\d.]+) mW",
    "package_mw": r"Combined Power \(CPU \+ GPU \+ ANE\): ([\d.]+) mW",
}


def powermetrics_samples(path):
    """(end time, {field: value}) per sample of a `powermetrics -i 1000` text file."""
    out = []
    for block in path.read_text(errors="replace").split("*** Sampled system activity (")[1:]:
        head = block.split(")", 1)[0]
        t = time.mktime(time.strptime(head.rsplit(" ", 1)[0], "%a %b %d %H:%M:%S %Y"))
        vals = {}
        for k, pat in PM_FIELDS.items():
            m = pat and re.search(pat, block, re.M)
            if m:
                vals[k] = float(m.group(1))
        # P cores: one P-Cluster (M3 Pro) or P0- / P1-Cluster (M4 Max);
        # the mean clock weighted by each cluster's active time
        pc = [(float(f), float(r)) for f, r in re.findall(
            r"^P\d*-Cluster HW active frequency: ([\d.]+) MHz\nP\d*-Cluster HW active residency: +([\d.]+)%",
            block, re.M)]
        if sum(r for _, r in pc) > 0:
            vals["p_mhz"] = sum(f * r for f, r in pc) / sum(r for _, r in pc)
        # % of the sample's time at each GPU clock (repeated labels summed)
        # and in each state the power manager asked for
        m = re.search(r"GPU HW active residency: +[\d.]+% \((.*)\)", block)
        if m:
            res = {}
            for mhz, pct in re.findall(r"(\d+) MHz: +([\d.]+)%", m.group(1)):
                res[int(mhz)] = res.get(int(mhz), 0) + float(pct)
            vals["gpu_res"] = res
        m = re.search(r"GPU SW requested state: \((.*)\)", block)
        if m:
            vals["gpu_req"] = {f"P{n}": float(pct) for n, pct in re.findall(r"P(\d+) : +([\d.]+)%", m.group(1))}
        out.append((t, vals))
    return out


def decode_window(p):
    """(start, end) of a prompt's decode: its first token to its end,
    less a second at each end (powermetrics samples once a second)."""
    return p["t_send"] + (p.get("first_token_s") or 0) + 1, p["t_done"] - 1


def pm_median(samples, windows, k):
    # a sample covers the second before its time stamp
    v = [s[k] for t, s in samples if k in s and any(s0 <= t - 1 and t <= s1 for s0, s1 in windows)]
    return statistics.median(v) if v else None


def mlx_windows(path):
    """Decode windows from `mlx-decode`'s rows (first to last token, timed
    inside the process), less a second at each end."""
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return [(r["t_first"] + 1, r["t_last"] - 1) for r in rows]


def mlx_decode(a):
    """MLX's decode for `power --mlx`: the long prompts (`--long-decode`,
    default 1500 tokens) `--reps` times with mlx_lm.stream_generate,
    greedy, thinking off; the times of the first and last token, taken in
    this process, as rows in DIR/mlx-decode.jsonl. Needs mlx-lm in this
    Python."""
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    n = a.long_decode or 1500
    model, tok = load(os.path.expanduser(a.mlx_model))
    # the same -100 bias on the end-of-answer tokens as our long runs
    ban = sorted(set(stop_ids(os.path.expanduser(a.mlx_model))) | set(tok.eos_token_ids))
    bias = None
    rows, short = a.out / "mlx-decode.jsonl", []
    for rep in range(1, a.reps + 1):
        for name, text in LONG_PROMPTS:
            prompt = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                             enable_thinking=False)
            t_first = t_last = None
            last = None
            def no_end(tokens, logits):
                nonlocal bias
                if bias is None:
                    b = [0.0] * logits.shape[-1]
                    for t in ban:
                        b[t] = -100.0
                    bias = mx.array(b, dtype=logits.dtype)
                return logits + bias
            for r in stream_generate(model, tok, prompt, max_tokens=n, sampler=make_sampler(temp=0.0),
                                     logits_processors=[no_end]):
                t_last = time.time()
                t_first = t_first or t_last
                last = r
            row = {"rep": rep, "name": name, "t_first": round(t_first, 3), "t_last": round(t_last, 3),
                   "tokens": last.generation_tokens, "tok_s": round(last.generation_tps, 2),
                   "peak_gib": round(last.peak_memory, 2), "finish": last.finish_reason}
            with rows.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[mlx] r{rep} {name}: {row['tokens']} tokens, {row['tok_s']} tok/s, "
                  f"decode {t_last - t_first:.1f} s", flush=True)
            if row["tokens"] < 0.9 * n:
                short.append(f"r{rep} {name} {row['tokens']}")
    if short:
        sys.exit(f"[mlx] SHORT ANSWERS (< 90% of {n} tokens): {', '.join(short)}")


def power(a):
    """CPU / GPU clocks and power per arm: the `powermetrics` samples
    (`--powermetrics FILE`, matched by their own time stamps) that fall
    inside each arm's decode (first token to end of every prompt under
    DIR), medians; with the spin time per token where the server logged
    it; with `--mlx FILE`, MLX's decode as one more arm. Then the GPU
    clock histogram and requested states per arm, and the clock and
    power per arm and round next to the run's times."""
    samples = powermetrics_samples(Path(os.path.expanduser(a.powermetrics)))
    per_round, per_prompt, hist = [], [], []
    print(f"| Arm | Samples | P-cluster MHz | E-cluster MHz | GPU MHz | GPU active % | CPU mW | GPU mW | Package mW | Spin ms/token |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for rows in sorted(a.out.glob("*/sweep.jsonl")) + sorted(a.out.glob("sweep.jsonl")):
        windows, spin = [], []
        name = rows.parent.name if rows.parent != a.out else a.out.name
        for line in rows.read_text().splitlines():
            r = json.loads(line)
            w = [decode_window(p) for p in r.get("prompts", []) if "t_send" in p]
            windows += w
            spin += [p["spin_ms_per_token"] for p in r.get("prompts", []) if "spin_ms_per_token" in p]
            for p in r.get("prompts", []):
                if "t_send" in p and "engine_ms_per_token" in p:
                    pw = [decode_window(p)]
                    per_prompt.append((p["name"], r["rep"], name, pw[0][0], 1e3 / p["tok_s"], p["io_wait_ms_per_token"],
                                       p["engine_ms_per_token"] - p["io_wait_ms_per_token"],
                                       [pm_median(samples, pw, k) for k in ("gpu_mhz", "gpu_mw", "package_mw")]))
            if w and "engine_ms_per_token" in r["prompts"][0]:
                per_round.append((r["rep"], name, split_ms(r), [pm_median(samples, w, k)
                                                                for k in ("gpu_mhz", "gpu_mw", "package_mw")]))
        got = [v for t, v in samples if any(s0 <= t - 1 and t <= s1 for s0, s1 in windows)]
        hist.append((name, got))
        med = lambda k: (f"{statistics.median(v[k] for v in got if k in v):.0f}"
                         if any(k in v for v in got) else "–")
        print(f"| {name} | {len(got)} | " + " | ".join(med(k) for k in PM_FIELDS)
              + (f" | {statistics.median(spin):.2f} |" if spin else " | – |"))
    if a.mlx:
        w = mlx_windows(Path(os.path.expanduser(a.mlx)))
        got = [v for t, v in samples if any(s0 <= t - 1 and t <= s1 for s0, s1 in w)]
        hist.append(("mlx", got))
        med = lambda k: (f"{statistics.median(v[k] for v in got if k in v):.0f}"
                         if any(k in v for v in got) else "–")
        print(f"| mlx ({len(w)} answers) | {len(got)} | " + " | ".join(med(k) for k in PM_FIELDS) + " | – |")
    # mean % of decode time at each GPU clock, idle, and per requested state
    mhz = sorted({f for _, got in hist for v in got for f in v.get("gpu_res", {})})
    req = sorted({k for _, got in hist for v in got for k in v.get("gpu_req", {})}, key=lambda k: int(k[1:]))
    mean = lambda got, key, k: statistics.mean(v[key].get(k, 0) for v in got if key in v) if any(key in v for v in got) else 0
    print("\nGPU clock, % of decode time:\n")
    print("| Arm | " + " | ".join(f"{f}" for f in mhz) + " | idle |")
    print("| --- |" + " --- |" * (len(mhz) + 1))
    for name, got in hist:
        idle = 100 - statistics.mean(v["gpu_active_pct"] for v in got if "gpu_active_pct" in v) if got else 0
        print(f"| {name} | " + " | ".join(f"{mean(got, 'gpu_res', f):.0f}" for f in mhz) + f" | {idle:.0f} |")
    print("\nGPU state the power manager requested, % of decode time:\n")
    print("| Arm | " + " | ".join(req) + " |")
    print("| --- |" + " --- |" * len(req))
    for name, got in hist:
        print(f"| {name} | " + " | ".join(f"{mean(got, 'gpu_req', k):.0f}" for k in req) + " |")
    print("\n| Round | Arm | Total ms/token | I/O wait | Rest | GPU MHz | GPU mW | Package mW |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    fmt = lambda v: f"{v:.0f}" if v is not None else "–"
    for rep, name, (srv, _, io, rest, _), pm in sorted(per_round):
        print(f"| {rep} | {name} | {srv:.1f} | {io:.1f} | {rest:.1f} | " + " | ".join(fmt(v) for v in pm) + " |")
    # prompts differ in length and routing: compare one prompt across arms
    print("\n| Prompt | Round | Arm | Decode from | Total ms/token | I/O wait | Rest | GPU MHz | GPU mW | Package mW |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for pr, rep, name, t0, srv, io, rest, pm in sorted(per_prompt, key=lambda x: (x[0], x[1], x[3])):
        print(f"| {pr} | {rep} | {name} | {time.strftime('%H:%M:%S', time.localtime(t0))} | {srv:.1f} | {io:.1f} | "
              f"{rest:.1f} | " + " | ".join(fmt(v) for v in pm) + " |")
    few = [f"{name} {len(got)}" for name, got in hist if len(got) < a.min_samples]
    if few:
        sys.exit(f"[power] FAILED: fewer than {a.min_samples} powermetrics samples in the decode of: "
                 f"{', '.join(few)}. Was powermetrics running, with -i 1000, for the whole capture?")


def run_tok_s(r):
    ps = r["prompts"]
    return sum(p["tokens"] for p in ps) / sum(p["tokens"] / p["tok_s"] for p in ps)


def print_anchor(feat, prec, cap, rows):
    """The anchor config's non-I/O ms per token in session order: the
    host's drift."""
    ok = [r for r in sorted(rows, key=lambda r: r["started"]) if anchor_rest(r) is not None]
    if not ok:
        return
    rest = [anchor_rest(r) for r in ok]
    med = statistics.median(rest)
    print(f"Anchor {feat} {prec}-bit {cap:g} GiB, rest ms/token of {len(ok)} runs in session order: "
          + ", ".join(f"{t:.1f}" for t in rest)
          + f" (median {med:.1f}, spread {(max(rest) - min(rest)) / med * 100:.0f}%)\n")


def summary(a):
    """Per (feature, precision, cap): kept runs, median and spread of the
    three-prompt tok/s, hits and disk; how many runs were dropped."""
    rows = [json.loads(l) for l in (a.out / "sweep.jsonl").read_text().splitlines()]
    groups = {}
    for r in rows:
        groups.setdefault((r["feature"], r["precision"], r["cap"], r.get("load", "idle")), []).append(r)
    anchors = []
    print("| Model | Bits | Cap GiB | Load | Runs kept | Dropped | tok/s median | min–max | sd | Hits | Disk MiB/token | Peak GiB |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for (feat, prec, cap, load), rs in sorted(groups.items()):
        anchors += [((feat, prec, cap), r) for r in rs if r["rep"] > 100]
        rs = [r for r in rs if r["rep"] <= 100]
        if not rs:
            continue
        kept = [r for r in rs if "prompts" in r and not r.get("dropped")]
        tok, hits, disk = [], [], []
        for r in kept:
            ps = r["prompts"]
            tok.append(sum(p["tokens"] for p in ps) / sum(p["tokens"] / p["tok_s"] for p in ps))
            hits.append(sum(p["hot_hit_rate"] or 0 for p in ps) / len(ps))
            disk.append(sum(p["disk_mib_per_token"] or 0 for p in ps) / len(ps))
        if not tok:
            print(f"| {feat} | {prec} | {cap:g} | {load} | 0 | {len(rs)} | | | | | | |")
            continue
        sd = statistics.stdev(tok) if len(tok) > 1 else 0.0
        peak = max((r["metrics"]["memory_peak_bytes"] or 0) / GIB for r in kept)
        print(f"| {feat} | {prec} | {cap:g} | {load} | {len(kept)} | {len(rs) - len(kept)} | {statistics.median(tok):.2f} | "
              f"{min(tok):.2f}–{max(tok):.2f} | {sd:.2f} | {statistics.median(hits) * 100:.0f}% | "
              f"{statistics.median(disk):.0f} | {peak:.2f} |")
    print()
    # `sweep --gpu-load`: the GPU-load run against the idle run of the
    # same config and rep, medians of the paired differences
    ok = lambda r: "prompts" in r and not r.get("dropped") and "engine_ms_per_token" in r["prompts"][0]
    pairs = {}
    for r in rows:
        if r["rep"] <= 100 and ok(r):
            pairs.setdefault((r["feature"], r["precision"], r["cap"], r["rep"]), {})[r.get("load", "idle")] = r
    paired = {}
    for (feat, prec, cap, rep), p in pairs.items():
        if "idle" in p and "gpu" in p:
            i, g = split_ms(p["idle"]), split_ms(p["gpu"])
            paired.setdefault((feat, prec, cap), []).append((g[0] - i[0], g[2] - i[2], g[3] - i[3], (g[0] - i[0]) / i[0]))
    if paired:
        print("GPU load minus idle, paired by rep (ms/token, medians):\n")
        print("| Model | Bits | Cap GiB | Pairs | Total | Faster in | I/O wait | Rest | Total % |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for (feat, prec, cap), d in sorted(paired.items()):
            med = lambda k: statistics.median(x[k] for x in d)
            print(f"| {feat} | {prec} | {cap:g} | {len(d)} | {med(0):+.1f} | {sum(x[0] < 0 for x in d)} of {len(d)} | "
                  f"{med(1):+.1f} | {med(2):+.1f} | {med(3) * 100:+.1f}% |")
        print()
    for key in sorted({k for k, _ in anchors}):
        print_anchor(*key, [r for k, r in anchors if k == key])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["info", "ssd", "canary", "anchor", "sweep", "summary", "ab", "ab-summary", "power",
                                     "mlx-decode"])
    ap.add_argument("--out", required=True, type=Path, help="results folder (created)")
    ap.add_argument("--model", help="model folder [~/models/qwen3-6-35b-a3b for a3b]")
    ap.add_argument("--feature", default="a3b", help="build feature: a3b, nh, q4 [a3b]")
    ap.add_argument("--bin", help="a built streammoe-serve with the feature (skips the build)")
    ap.add_argument("--caps", default="3,4,5,6,8,12,16,20", help="caps in GiB, low to high")
    ap.add_argument("--precisions", default="4,3")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--order", choices=["random", "fixed"], default="random",
                    help="run order of the (precision, cap, rep) jobs [random]")
    ap.add_argument("--seed", type=int, default=1, help="seed of the random order [1]")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--serve-args", default="", help="extra streammoe-serve arguments")
    ap.add_argument("--experts", type=int, default=256, help="experts per layer file (ssd) [256]")
    ap.add_argument("--canary-tol", type=float, default=0.10,
                    help="drop and repeat a run whose canary is this far off the idle baseline [0.10]")
    ap.add_argument("--no-canary", action="store_true", help="skip the canary (and the rejection rule)")
    ap.add_argument("--idle", help="the Mac's idle baseline (idle-canary.json from `canary`)")
    ap.add_argument("--anchor", default="4:4", help="anchor config PREC:CAP, run through the session; '' for none [4:4]")
    ap.add_argument("--anchor-every", type=int, default=10, help="runs between anchor runs [10]")
    ap.add_argument("--anchor-ref", help="the Mac's anchor value for this commit (`anchor` writes "
                    "anchor-ref.json); sweep needs it unless --anchor ''")
    ap.add_argument("--anchor-tol", type=float, default=0.10,
                    help="repeat the runs since the last good anchor if an anchor's rest is this far off [0.10]")
    ap.add_argument("--anchor-retries", type=int, default=2, help="repeats per block of runs [2]")
    ap.add_argument("--arms", default="off=", help="ab: name=ENV=VALUE,…;name2=… [off=]")
    ap.add_argument("--cpu-load", action="store_true", help="ab: also run every arm under 2 x yes")
    ap.add_argument("--gpu-load", action="store_true",
                    help="ab: also run every arm under gpu_canary --load; sweep: run every config idle and "
                         "under the load, back to back")
    ap.add_argument("--powermetrics", default="~/powermetrics-spin.txt", help="power: the powermetrics text file")
    ap.add_argument("--mlx", help="power: mlx-decode's mlx-decode.jsonl, as one more arm")
    ap.add_argument("--mlx-model", help="mlx-decode: the MLX model folder")
    ap.add_argument("--long-decode", type=int, default=0,
                    help="sweep / ab / mlx-decode: the long prompts with this many tokens [off; mlx-decode 1500]")
    ap.add_argument("--min-samples", type=int, default=30,
                    help="power: fail if an arm has fewer powermetrics samples than this [30]")
    ap.add_argument("--ref", default="off", help="ab-summary: the arm the others are paired with [off]")
    ap.add_argument("--server-limit-ms", type=float, default=2.0,
                    help="fail the sweep if the server adds more than this per token to the engine [2]")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"info": info, "ssd": ssd, "canary": canary, "anchor": anchor, "sweep": sweep, "summary": summary,
     "ab": ab, "ab-summary": ab_summary, "power": power, "mlx-decode": mlx_decode}[a.what](a)


if __name__ == "__main__":
    main()
