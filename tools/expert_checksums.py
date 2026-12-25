"""SHA-256 of a converted model's files, written once, checked later.

  write  hash every file and save <root>/packed_experts/checksums.json
  check  re-hash and compare (after a copy, a move to another disk, or
         when answers look wrong)

  python3 -I tools/expert_checksums.py write ROOT [--artifacts ART]
  python3 -I tools/expert_checksums.py check ROOT

ROOT holds packed_experts/ (e.g. .../qwen3-next-80b-a3b/root-3bit).
--artifacts also covers the non-expert files (model_weights.bin, vocab
and so on), stored by path relative to ROOT's parent.

The engine reads checksums.json at open and compares only the file
sizes, which is free; a truncated or partly copied layer file fails
open. The full hash is this tool's job: it reads every byte (about the
disk's read speed), bypassing the page cache so it does not take the
shared host's memory.
"""
import argparse
import fcntl
import hashlib
import json
import os
import sys
import time

F_NOCACHE = 48
CHUNK = 8 << 20
NAME = "checksums.json"
GIB = 1 << 30


def sha256(path):
    h = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.fcntl(fd, F_NOCACHE, 1)
        while True:
            b = os.read(fd, CHUNK)
            if not b:
                break
            h.update(b)
    finally:
        os.close(fd)
    return h.hexdigest()


def targets(root, artifacts):
    sub = os.path.join(root, "packed_experts")
    files = sorted(
        os.path.join(sub, f) for f in os.listdir(sub) if f.startswith("layer_") and f.endswith(".bin"))
    if artifacts:
        files += sorted(
            os.path.join(artifacts, f) for f in os.listdir(artifacts)
            if os.path.isfile(os.path.join(artifacts, f)))
    return files


def key(root, path):
    """Layer files by name; other files relative to ROOT's parent."""
    sub = os.path.join(root, "packed_experts")
    if os.path.dirname(path) == sub:
        return os.path.basename(path)
    return os.path.relpath(path, os.path.dirname(os.path.abspath(root)))


def hash_all(root, files):
    total = sum(os.path.getsize(f) for f in files)
    done, t0, out = 0, time.time(), {}
    for f in files:
        n = os.path.getsize(f)
        out[key(root, f)] = {"bytes": n, "sha256": sha256(f)}
        done += n
        dt = max(time.time() - t0, 1e-9)
        print(f"\r  {done / GIB:6.2f} / {total / GIB:.2f} GiB  {done / dt / (1 << 20):5.0f} MiB/s",
              end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return out


def cmd_write(a):
    files = targets(a.root, a.artifacts)
    if not files:
        sys.exit(f"no layer files under {a.root}/packed_experts")
    doc = {"algo": "sha256", "files": hash_all(a.root, files)}
    path = os.path.join(a.root, "packed_experts", NAME)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=1)
    os.rename(tmp, path)
    print(f"wrote {path}: {len(files)} files")


def cmd_check(a):
    path = os.path.join(a.root, "packed_experts", NAME)
    with open(path) as f:
        doc = json.load(f)
    parent = os.path.dirname(os.path.abspath(a.root))
    bad = 0
    files = []
    for k, want in doc["files"].items():
        p = os.path.join(a.root, "packed_experts", k) if "/" not in k else os.path.join(parent, k)
        if not os.path.exists(p):
            print(f"  MISSING {k}")
            bad += 1
        elif os.path.getsize(p) != want["bytes"]:
            print(f"  SIZE    {k}: {os.path.getsize(p)} bytes, want {want['bytes']}")
            bad += 1
        else:
            files.append((k, p, want))
    got = hash_all(a.root, [p for _, p, _ in files])
    for k, p, want in files:
        if got[key(a.root, p)]["sha256"] != want["sha256"]:
            print(f"  HASH    {k}: differs")
            bad += 1
    print(f"{len(doc['files'])} files: {'all match' if bad == 0 else f'{bad} bad'}")
    return bad == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("root")
    w.add_argument("--artifacts", help="also hash the files in this directory")
    w.set_defaults(fn=cmd_write)
    c = sub.add_parser("check")
    c.add_argument("root")
    c.set_defaults(fn=cmd_check)
    a = ap.parse_args()
    if a.fn(a) is False:
        sys.exit(1)


if __name__ == "__main__":
    main()
