#!/usr/bin/env python3
"""Download and convert a model for streammoe in one command, and
optionally install the matching prebuilt `streammoe-serve`.

    python3 -I tools/get_model.py MODEL [--dir DIR] [--3bit] [--vision]
                                  [--keep-source] [--bin] [--dry-run]

MODEL is the build feature: a3b, qcn, qnext, q4, q38, nh, a17b
(`--list` prints them). Steps:

1. Check free disk against the plan (peak and final size) and stop if
   it does not fit.
2. Download the MLX 4-bit build from Hugging Face file by file:
   resumable, each file's size checked and each weight file's SHA-256
   checked against Hugging Face's.
3. Convert. The Qwen3-Next, Qwen4, Flash-Next and Nemotron-H
   converters take one shard at a time, so each shard is deleted once converted and peak
   disk is the output plus one shard. Qwen3.6 / Qwen3.5 need every
   shard at once; the shards are deleted at the end.
4. `--3bit`: packed 3-bit experts, one layer at a time.
5. `--bin`: download `streammoe-serve` for this model from the latest
   GitHub release into ~/.streammoe/MODEL/bin (SHA-256 checked).

Rerunning after a failure continues where it stopped: finished
downloads are kept and the converters resume. The tokenizer and
config stay in DIR/mlx-4bit (the server reads tokenizer.json there).
Python 3 with NumPy; no Hugging Face CLI needed. HF_TOKEN is used if
set.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GITHUB = "transybao1393/streamoe"
GIB = 1 << 30

# convert: "per_shard" (converter takes the shards present so far and
# resumes) or "a3b" (the four Qwen3.5 / 3.6 scripts, all shards at once).
# layers: MoE layers, for the per-layer 3-bit steps (None: no 3-bit).
MODELS = {
    "a3b": dict(name="Qwen3.6-35B-A3B", hf="mlx-community/Qwen3.6-35B-A3B-4bit",
                dir="qwen3-6-35b-a3b", convert="a3b", layers=40, vision=True, cap=4),
    "qcn": dict(name="Qwen3-Coder-Next", hf="mlx-community/Qwen3-Coder-Next-4bit",
                dir="qwen3-coder-next", convert="per_shard",
                script="tools/model_layer/qwen3_next/convert.py", layers=48, cap=6),
    "qnext": dict(name="Qwen3-Next-80B-A3B", hf="mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit",
                  dir="qwen3-next-80b-a3b", convert="per_shard",
                  script="tools/model_layer/qwen3_next/convert.py", layers=48, cap=6),
    "q4": dict(name="Qwen4-35B-A3B (experimental)", hf="mlx-community/Qwen4-35B-A3B-4bit",
               dir="qwen4-35b-a3b", convert="per_shard",
               script="tools/model_layer/qwen4/convert.py", layers=None, cap=6),
    "q38": dict(name="Qwen3.8-Flash-Next", hf="mlx-community/Qwen3.8-Flash-Next-4bit",
                dir="qwen3-8-flash-next", convert="per_shard",
                script="tools/model_layer/qwen3_8_flash_next/convert.py", layers=None, cap=7),
    # No --3bit: the engine's per-expert matvec and the packed 3-bit
    # gather kernel do not meet (3-bit packing exists only at group 32,
    # this model is group 64, and the Nemotron-H expert path is 4-bit).
    "nh": dict(name="NVIDIA-Nemotron-3-Nano-30B-A3B (experimental)",
               hf="mlx-community/NVIDIA-Nemotron-3-Nano-30B-A3B-4bit",
               dir="nemotron-h-30b-a3b", convert="per_shard",
               script="tools/model_layer/nemotron_h/convert.py", layers=None, cap=6),
    "a17b": dict(name="Qwen3.5-397B-A17B", hf="mlx-community/Qwen3.5-397B-A17B-4bit",
                 dir="qwen3-5-397b-a17b", convert="a3b", layers=None, cap=9),
}

# Converted size and packed 3-bit size, as fractions of the download
# (measured: a3b 38 GiB total for 19 GiB, +13.1 GiB 3-bit; qcn +31.5 for 42).
OUT_RATIO = 1.02
THREE_BIT_RATIO = 0.75


def log(msg):
    print(f"[get_model] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def gib(n):
    return f"{n / GIB:.1f} GiB"


def request(url, headers=None):
    h = dict(headers or {})
    tok = os.environ.get("HF_TOKEN")
    if tok and "huggingface.co" in url:
        h["Authorization"] = f"Bearer {tok}"
    h.setdefault("User-Agent", "streammoe-get-model")
    return urllib.request.Request(url, headers=h)


def get_json(url):
    with urllib.request.urlopen(request(url), timeout=60) as r:
        return json.load(r)


def hf_files(repo):
    """[(path, size, sha256 or None)] for the repo's main branch."""
    tree = get_json(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=1")
    out = []
    for e in tree:
        if e.get("type") != "file" or e["path"].startswith("."):
            continue
        lfs = e.get("lfs") or {}
        out.append((e["path"], e.get("size") or lfs.get("size", 0), lfs.get("oid")))
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download(url, dest, size, oid, tries=8):
    """Resumable download of one file; checks size and SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, tries + 1):
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        if have < size:
            try:
                hdr = {"Range": f"bytes={have}-"} if have else {}
                with urllib.request.urlopen(request(url, hdr), timeout=60) as r:
                    if have and r.status != 206:
                        have = 0  # server ignored the range: start over
                    with open(part, "ab" if have else "wb") as f:
                        last = time.time()
                        while True:
                            b = r.read(8 << 20)
                            if not b:
                                break
                            f.write(b)
                            have += len(b)
                            if time.time() - last > 30:
                                log(f"  {dest.name}: {gib(have)} / {gib(size)}")
                                last = time.time()
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                log(f"  {dest.name}: {e}; retry {attempt}/{tries}")
                time.sleep(min(60, 5 * attempt))
                continue
        if part.stat().st_size != size:
            continue
        if oid and sha256(part) != oid:
            log(f"  {dest.name}: SHA-256 mismatch, downloading again")
            part.unlink()
            continue
        part.rename(dest)
        return
    sys.exit(f"[get_model] {dest.name}: download failed after {tries} tries")


def is_shard(path):
    return path.endswith(".safetensors")


def run(cmd):
    log("$ " + " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True, cwd=REPO)


def py(script, *args):
    run([sys.executable, "-I", REPO / script, *args])


def plan_disk(m, files, args):
    total = sum(s for p, s, _ in files)
    shards = [s for p, s, _ in files if is_shard(p)]
    out = total * OUT_RATIO
    if m["convert"] == "per_shard":
        peak = out + (max(shards) if shards else 0)
    else:
        peak = total + out
    final = out + (total - sum(shards) if not args.keep_source else total)
    if args.three_bit:
        extra = total * THREE_BIT_RATIO
        # per layer: the packed 3-bit copy grows while one 4-bit-layout layer exists
        peak = max(peak, final + extra + max(shards, default=0) / 4)
        final += extra
    return total, peak, final


def convert_a3b(d, src):
    py("scripts/extract_weights.py", "--model", src, "--output", d / "artifacts")
    py("scripts/export_vocab.py", src / "tokenizer.json", d / "artifacts" / "vocab.bin")
    py("tools/gen_expert_index.py", "--mlx-path", src, "--out", d / "expert_index.json")
    py("scripts/repack_experts.py", "--index", d / "expert_index.json",
       "--output-dir", d / "root" / "packed_experts")


def make_3bit(d, layers):
    nib, packed = d / "root-3bit-nibble", d / "root-3bit"
    for layer in range(layers):
        done = packed / "packed_experts" / f"layer_{layer:02d}.bin"
        if done.exists() and not (nib / "packed_experts" / f"layer_{layer:02d}.bin").exists():
            continue
        py("tools/requant_experts.py", d / "root", "--layers", str(layers),
           "--only", str(layer), "--out", f"3={nib}")
        py("tools/pack_experts.py", nib, packed, "--only", str(layer))
        (nib / "packed_experts" / f"layer_{layer:02d}.bin").unlink(missing_ok=True)
        log(f"3-bit layer {layer + 1}/{layers} done")
    shutil.rmtree(nib, ignore_errors=True)


def install_bin(key, dry):
    asset = f"streammoe-serve-{key}-macos-arm64.tar.gz"
    rels = get_json(f"https://api.github.com/repos/{GITHUB}/releases?per_page=20")
    for rel in rels:
        urls = {a["name"]: a["browser_download_url"] for a in rel.get("assets", [])}
        if asset in urls and asset + ".sha256" in urls:
            break
    else:
        log(f"no prebuilt {asset} in the releases; build it instead:")
        print(f"  cargo install --path tools/serve --locked --no-default-features "
              f"--features {key} --root ~/.streammoe/{key}")
        return None
    dest = Path.home() / ".streammoe" / key / "bin"
    log(f"streammoe-serve for {key} from {rel['tag_name']} -> {dest}")
    if dry:
        return dest / "streammoe-serve"
    tmp = dest.parent / "download"
    tmp.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(request(urls[asset + ".sha256"]), timeout=60) as r:
        want = r.read().decode().split()[0]
    tgz = tmp / asset
    with urllib.request.urlopen(request(urls[asset]), timeout=300) as r, open(tgz, "wb") as f:
        shutil.copyfileobj(r, f)
    if sha256(tgz) != want:
        sys.exit(f"[get_model] {asset}: SHA-256 mismatch; not installed")
    with tarfile.open(tgz) as t:
        member = next(x for x in t.getmembers() if x.isfile() and x.name.endswith("/streammoe-serve"))
        dest.mkdir(parents=True, exist_ok=True)
        with t.extractfile(member) as s, open(dest / "streammoe-serve", "wb") as o:
            shutil.copyfileobj(s, o)
    os.chmod(dest / "streammoe-serve", 0o755)
    shutil.rmtree(tmp)
    return dest / "streammoe-serve"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model", nargs="?", help="build feature: " + ", ".join(MODELS))
    ap.add_argument("--list", action="store_true", help="list the models")
    ap.add_argument("--dir", help="where the model goes (default ~/models/<name>)")
    ap.add_argument("--3bit", dest="three_bit", action="store_true",
                    help="also make packed 3-bit experts (faster, more disk)")
    ap.add_argument("--vision", action="store_true", help="export the vision tower (a3b only)")
    ap.add_argument("--keep-source", action="store_true", help="keep the downloaded weight shards")
    ap.add_argument("--bin", action="store_true", help="install the prebuilt streammoe-serve too")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    args = ap.parse_args()

    if args.list or not args.model:
        for k, m in MODELS.items():
            print(f"  {k:6} {m['name']:30} {m['hf']}")
        return
    if args.model not in MODELS:
        sys.exit(f"[get_model] unknown model {args.model!r}; one of: {', '.join(MODELS)}")
    key, m = args.model, MODELS[args.model]
    if args.three_bit and not m["layers"]:
        sys.exit(f"[get_model] --3bit is not supported here for {m['name']}")
    if args.vision and not m.get("vision"):
        sys.exit(f"[get_model] --vision: {m['name']} has no image support")

    d = Path(args.dir).expanduser() if args.dir else Path.home() / "models" / m["dir"]
    src = d / "mlx-4bit"
    files = hf_files(m["hf"])
    total, peak, final = plan_disk(m, files, args)
    have = sum((src / p).stat().st_size for p, _, _ in files if (src / p).exists())
    probe = d
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    need = peak - have
    log(f"{m['name']} from {m['hf']} into {d}")
    log(f"download {gib(total)} ({gib(have)} already here); peak disk {gib(peak)}, "
        f"final {gib(final)}; free {gib(free)}")
    if (d / ".get_model_done").exists():
        log("already converted")
    elif need + 2 * GIB > free:
        sys.exit(f"[get_model] not enough disk: need about {gib(need + 2 * GIB)} more, "
                 f"{gib(free)} free. Free space or use --dir on another disk.")
    if args.dry_run:
        if args.bin:
            install_bin(key, True)
        return
    d.mkdir(parents=True, exist_ok=True)

    base = f"https://huggingface.co/{m['hf']}/resolve/main/"
    small = [f for f in files if not is_shard(f[0])]
    shards = sorted(f for f in files if is_shard(f[0]))
    for p, s, oid in small:
        if not (src / p).exists():
            download(base + p, src / p, s, oid)
    log(f"{len(small)} small files ok")

    state = d / ".get_model_done"
    if not state.exists():
        if m["convert"] == "per_shard":
            sp = d / ".convert_state.json"
            done = set(json.loads(sp.read_text())["done"]) if sp.exists() else set()
            for i, (p, s, oid) in enumerate(shards, 1):
                if p in done:
                    continue
                log(f"shard {i}/{len(shards)}: {p} ({gib(s)})")
                if not (src / p).exists():
                    download(base + p, src / p, s, oid)
                py(m["script"], "--source", src, "--out", d,
                   *([] if args.keep_source else ["--delete-source"]))
        else:
            for i, (p, s, oid) in enumerate(shards, 1):
                if not (src / p).exists():
                    log(f"shard {i}/{len(shards)}: {p} ({gib(s)})")
                    download(base + p, src / p, s, oid)
            convert_a3b(d, src)
            if args.vision:
                py("tools/export_vision.py", "--model", src, "--out", d / "artifacts")
            if not args.keep_source:
                for p, _, _ in shards:
                    (src / p).unlink(missing_ok=True)
        state.write_text(m["hf"] + "\n")
        log("converted")
    elif args.vision:
        log("already converted; --vision needs the shards, rerun with a fresh --dir")

    if args.three_bit:
        make_3bit(d, m["layers"])

    serve = install_bin(key, False) if args.bin else None
    cmd = serve or "streammoe-serve"
    log(f"done: {gib(sum(f.stat().st_size for f in d.rglob('*') if f.is_file()))} in {d}")
    print(f"\nRun it:\n  {cmd} --model {d} --cap-gib {m['cap']}"
          + (" --precision 3" if args.three_bit else "")
          + ("" if serve else f"\n  (a streammoe-serve built with --features {key})"))


if __name__ == "__main__":
    main()
