#!/usr/bin/env python3
"""Collect the per-device numbers: the Mac, its SSD, and decode speed
over a range of memory caps. Directions: docs/device-bench.md.

    python3 -I tools/device_bench.py info  --out DIR
    python3 -I tools/device_bench.py ssd   --out DIR [--model M]
    python3 -I tools/device_bench.py sweep --out DIR [--model M] [--feature a3b]
                                           [--caps 3,4,5,6,8,12,16,20] [--reps 2]
                                           [--precisions 4,3]

`info` writes device.json (chip, RAM, GPU cores, macOS, SSD, power,
commit). `ssd` reads the model's expert files with F_NOCACHE, the way
the engine does: sequential 8 MiB blocks and random single experts, each
with 1 and 6 readers at once (the default prefetch). Every pass reads
its own data and starts from an emptied page cache (msync
MS_INVALIDATE, no sudo); the cached fraction is recorded per pass. `sweep` starts a
fresh `streammoe-serve` per (precision, cap, rep), sends the three
standard prompts greedy (docs/benchmarks.md), and records per prompt
the decode tok/s, time to first token, hot-tier hits, disk MiB per
token and a hash of the answer, plus the server's peak footprint and
budget plan. A cap the host can't hold (free + inactive < cap + 1.3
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


def ask(port, text):
    """One greedy streamed request: (answer, time to first token, timings)."""
    body = {"messages": [{"role": "user", "content": text}], "temperature": 0,
            "max_tokens": MAX_TOKENS, "stream": True, "stream_options": {"include_usage": True}}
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


def sweep(a):
    feature = a.feature
    model = Path(os.path.expanduser(a.model or MODELS.get(feature, MODELS["a3b"])))
    binary = Path(a.bin) if a.bin else common.build(feature)
    if not a.bin:  # the build path is shared by every feature: keep this one
        keep = a.out / f"streammoe-serve-{feature}"
        keep.write_bytes(binary.read_bytes())
        keep.chmod(0o755)
        binary = keep
    rows = a.out / "sweep.jsonl"
    done = set()
    if rows.exists():
        for line in rows.read_text().splitlines():
            r = json.loads(line)
            done.add((r["feature"], r["precision"], r["cap"], r["rep"]))
    precisions = [int(p) for p in a.precisions.split(",")]
    caps = [float(c) for c in a.caps.split(",")]
    for prec in precisions:
        if prec == 3 and not (model / "root-3bit").exists():
            print(f"[bench] no {model}/root-3bit: skipping 3-bit (get_model.py --3bit makes it)")
            continue
        for cap in caps:
            for rep in range(1, a.reps + 1):
                key = (feature, prec, cap, rep)
                if key in done:
                    continue
                free = common.free_gib()
                for _ in range(6):  # the last server's memory takes a moment to return
                    if free >= cap + 1.3:
                        break
                    time.sleep(10)
                    free = common.free_gib()
                if free < cap + 1.3:
                    print(f"[bench] {prec}-bit cap {cap}: skipped, free + inactive {free:.1f} < {cap + 1.3:.1f} GiB")
                    break
                run(a, binary, model, feature, prec, cap, rep, rows)


def run(a, binary, model, feature, prec, cap, rep, rows):
    log = a.out / f"serve-{feature}-{prec}bit-{cap:g}-r{rep}.log"
    extra = ["--precision", str(prec), "--kv", "f32", "--temp", "0", *a.serve_args.split()]
    row = {"feature": feature, "precision": prec, "cap": cap, "rep": rep, "free_gib_before": round(common.free_gib(), 2)}
    with common.Lock("model", f"device_bench {feature} {prec}-bit cap {cap}"):
        t0 = time.time()
        srv = common.Server(binary, model, cap, a.ctx, a.port, extra, log)
        try:
            if not srv.wait_ready():
                row["error"] = srv.killed or "the server did not start (see the log)"
            else:
                row["open_s"] = round(time.time() - t0, 1)
                row["prompts"] = []
                for name, text in PROMPTS:
                    content, first, t = ask(a.port, text)
                    row["prompts"].append({
                        "name": name, "tok_s": t.get("predicted_per_second"), "tokens": t.get("predicted_n"),
                        "prompt_tokens": t.get("prompt_n"), "prompt_tok_s": t.get("prompt_per_second"),
                        "first_token_s": round(first, 3) if first else None,
                        "hot_hit_rate": t.get("hot_hit_rate"), "disk_mib_per_token": t.get("disk_mib_per_token"),
                        "answer_sha": hashlib.sha256(content.encode()).hexdigest()[:16],
                    })
                row["metrics"] = metrics(a.port)
        except Exception as e:  # keep the row; the log has the details
            row["error"] = f"{type(e).__name__}: {e}"
        finally:
            srv.stop()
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
        print(f"[bench] {feature} {prec}-bit cap {cap:g} r{rep}: {tok:.2f} tok/s, "
              f"hits {hits}%, disk {disk} MiB/tok, "
              f"peak {(m['memory_peak_bytes'] or 0) / GIB:.2f} GiB", flush=True)
    else:
        print(f"[bench] {feature} {prec}-bit cap {cap:g} r{rep}: FAILED: {row.get('error')}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["info", "ssd", "sweep"])
    ap.add_argument("--out", required=True, type=Path, help="results folder (created)")
    ap.add_argument("--model", help="model folder [~/models/qwen3-6-35b-a3b for a3b]")
    ap.add_argument("--feature", default="a3b", help="build feature: a3b, nh, q4 [a3b]")
    ap.add_argument("--bin", help="a built streammoe-serve with the feature (skips the build)")
    ap.add_argument("--caps", default="3,4,5,6,8,12,16,20", help="caps in GiB, low to high")
    ap.add_argument("--precisions", default="4,3")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--serve-args", default="", help="extra streammoe-serve arguments")
    ap.add_argument("--experts", type=int, default=256, help="experts per layer file (ssd) [256]")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"info": info, "ssd": ssd, "sweep": sweep}[a.what](a)


if __name__ == "__main__":
    main()
