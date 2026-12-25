#!/usr/bin/env python3
"""Convert an MLX Nemotron-H (30B-A3B layout) checkpoint into streamoe's layout.

    python3 -I convert.py --source <mlx dir> --out <dir> [--delete-source]

The output is what the `model-nemotron-h-30b-a3b` build's family engine
(crates/streammoe/src/riir/model_layer/nemotron_h/) reads; schema.py
has the full tensor list and the name mapping. The converter

- renames `backbone.*` to the `model.*` names the engine reads
  (`backbone.layers.{i}.norm` -> `model.layers.{i}.input_layernorm`);
- stores the conv weight as F32 `[C, K]`, and the conv bias, A_log, D,
  dt_bias and the router's correction bias as F32 (BF16 promotes
  exactly); norms and the BF16 router are copied as they are, quantized
  tensors byte for byte (nothing is requantized);
- packs the routed experts of every MoE layer into
  root/packed_experts/layer_XX.bin (XX the absolute layer index; the
  Mamba-2 and attention layers have no file), expert e at
  e * expert_size: [fc1 w|s|b, fc2 w|s|b].

It works one source shard at a time, so the source never has to be on
disk whole: the output layout is planned from config.json +
model.safetensors.index.json, the output files are preallocated, and
each shard's tensors are written to their planned places, read back and
compared (SHA-256), before the next shard. Shards may arrive one by
one: rerun after each; done shards are recorded in
<out>/.convert_state.json and skipped. `--delete-source` deletes each
shard once it is verified (peak disk: the output plus one shard). Once
every shard is done the last run writes the manifest, layout.json and
vocab.bin.

Output (<out>):

    artifacts/model_weights.bin   non-expert tensors, 64 B aligned
    artifacts/model_weights.json  {"tensors": {name: {offset, size, shape, dtype[, bits, group_size]}},
                                   "config": {...}}
    artifacts/vocab.bin           scripts/export_vocab.py, if the source has tokenizer.json
    root/packed_experts/layer_XX.bin, layout.json

NumPy only; runs under `python3 -I`.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import schema  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# The safetensors / affine-quantization helpers are the Qwen3-Next tools'.
mlx_io = _load("nh_mlx_io", os.path.join(HERE, "..", "qwen3_next", "mlx_io.py"))

ALIGN = 64
STATE = ".convert_state.json"


class Plan:
    """Where every source tensor goes."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.d = d = schema.dims(cfg)
        self.L, self.E = d["L"], d["E"]
        self.moe = schema.moe_layers(cfg)
        self.resident = {}
        self.source = {}
        off = 0
        for name, dt, shape, bits, group, src in schema.engine_tensors(cfg):
            size = schema.nbytes(dt, shape)
            off += (-off) % ALIGN
            e = {"offset": off, "size": size, "shape": shape, "dtype": dt}
            if bits is not None:
                e["bits"], e["group_size"] = bits, group
            self.resident[name] = e
            if src is not None:
                self.source[src] = ("copy", name)
            off += size
        self.weights_size = off
        self.components, self.expert_size = schema.expert_layout(cfg)
        self.comp_by_name = {c["name"]: c for c in self.components}
        for t in schema.mlx_tensors(cfg):
            if t.kind != "e":
                continue
            layer = int(t.base.split(".layers.")[1].split(".")[0])
            for name, _, _ in schema.entries(t):
                self.source[name] = ("expert", (layer, name.split(".switch_mlp.")[1]))
        self.src_meta = {name: (dt, shape) for t in schema.mlx_tensors(cfg) for name, dt, shape in schema.entries(t)}

    def fingerprint(self):
        h = hashlib.sha256(json.dumps([sorted(self.resident.items()), self.expert_size, self.moe],
                                      sort_keys=True, default=str).encode())
        return h.hexdigest()[:16]


def layer_path(out, l):
    return out / "root" / "packed_experts" / f"layer_{l:02d}.bin"


def prealloc(path, size):
    if not path.exists() or path.stat().st_size != size:
        with open(path, "wb") as f:
            f.truncate(size)


def to_f32(arr, dt):
    return mlx_io.bf16_to_f32(arr) if dt == "BF16" else arr.astype(np.float32)


def output_bytes(name, sf, plan):
    """(engine name, bytes) for one resident source tensor."""
    oname = plan.source[name][1]
    e = plan.resident[oname]
    dt = sf.dtype(name)
    if e["dtype"] == "U32":
        return oname, bytes(sf.raw(name))
    arr = sf.array(name)
    if e["dtype"] == "F32":
        f = to_f32(arr, dt).reshape(e["shape"])
        return oname, np.ascontiguousarray(f, np.float32).tobytes()
    if dt == "BF16":
        return oname, np.ascontiguousarray(arr).tobytes()
    return oname, mlx_io.f32_to_bf16(arr.astype(np.float32)).tobytes()


def shape_ok(name, sshape, shape):
    if sshape == shape:
        return True
    # A conv weight in transformers' [C, 1, K] order (mlx-lm's sanitize moves it).
    return name.endswith("conv1d.weight") and sshape == [shape[0], 1, shape[1]]


def process_shard(path, plan, out):
    sf = mlx_io.SafeFile(path)
    fname = os.path.basename(path)
    n_res = n_exp = 0
    expect = {}            # output key -> sha256 of the bytes written
    with open(out / "artifacts" / "model_weights.bin", "r+b") as fw:
        for name in sf.names():
            if name.startswith("mtp."):
                continue
            if name not in plan.source:
                sys.exit(f"error: {name} in {fname} is not in the plan (config / schema mismatch)")
            dt, shape = plan.src_meta[name]
            sdt, sshape = sf.dtype(name), sf.shape(name)
            ok_dt = sdt == dt or (dt in ("BF16", "F32") and sdt in ("BF16", "F32", "F16"))
            if not ok_dt or not shape_ok(name, sshape, shape):
                sys.exit(f"error: {name}: {sdt} {sshape} in {fname}, planned {dt} {shape}")
            kind, info = plan.source[name]
            if kind == "expert":
                layer, comp = info
                c = plan.comp_by_name[comp]
                raw = sf.raw(name)
                h = hashlib.sha256()
                with open(layer_path(out, layer), "r+b") as fe:
                    for e in range(plan.E):
                        blob = raw[e * c["size"]:(e + 1) * c["size"]].tobytes()
                        fe.seek(e * plan.expert_size + c["offset"])
                        fe.write(blob)
                        h.update(blob)
                expect[f"expert:{layer}:{comp}"] = h.hexdigest()
                n_exp += 1
                continue
            if name.endswith("conv1d.weight") and sshape != shape:
                arr = np.ascontiguousarray(np.swapaxes(sf.array(name), 1, 2))
                oname = plan.source[name][1]
                data = np.ascontiguousarray(to_f32(arr, sdt).reshape(plan.resident[oname]["shape"])).tobytes()
            else:
                oname, data = output_bytes(name, sf, plan)
            e = plan.resident[oname]
            if len(data) != e["size"]:
                sys.exit(f"error: {oname}: {len(data)} B, planned {e['size']}")
            fw.seek(e["offset"])
            fw.write(data)
            expect[oname] = hashlib.sha256(data).hexdigest()
            n_res += 1
    with open(out / "artifacts" / "model_weights.bin", "rb") as fw:
        for key, digest in expect.items():
            if key.startswith("expert:"):
                _, layer, comp = key.split(":")
                c = plan.comp_by_name[comp]
                h = hashlib.sha256()
                with open(layer_path(out, int(layer)), "rb") as fe:
                    for e in range(plan.E):
                        fe.seek(e * plan.expert_size + c["offset"])
                        h.update(fe.read(c["size"]))
                got = h.hexdigest()
            else:
                e = plan.resident[key]
                fw.seek(e["offset"])
                got = hashlib.sha256(fw.read(e["size"])).hexdigest()
            if got != digest:
                sys.exit(f"error: readback mismatch for {key}")
    sf.close()
    return n_res, n_exp


def manifest_config(cfg):
    tc = schema.text_config(cfg)
    q = schema.quant(cfg)
    d = schema.dims(cfg)
    return {
        "model_type": schema.MODEL_TYPE,
        "hidden_size": d["H"], "num_hidden_layers": d["L"], "vocab_size": d["V"],
        "hybrid_override_pattern": "".join(d["pattern"]),
        "num_attention_heads": d["nq"], "num_key_value_heads": d["nkv"], "head_dim": d["hd"],
        "mamba_num_heads": d["mh"], "mamba_head_dim": d["mhd"], "n_groups": d["ng"],
        "ssm_state_size": d["ds"], "conv_kernel": d["K"],
        "n_routed_experts": d["E"], "num_experts_per_tok": d["topk"],
        "moe_intermediate_size": d["MI"], "moe_shared_expert_intermediate_size": d["S"],
        "routed_scaling_factor": tc.get("routed_scaling_factor", 1.0),
        "norm_topk_prob": tc.get("norm_topk_prob", True),
        "layer_norm_epsilon": tc.get("layer_norm_epsilon", tc.get("norm_eps", 1e-5)),
        # NoPE: the attention layers apply no rotary embedding; the
        # value is the config's, checked by the open-time probe.
        "rope_theta": tc.get("rope_theta", 10000.0),
        "default_bits": q.get("bits", 4), "default_group_size": q.get("group_size", 64),
        "tie_word_embeddings": d["tied"],
    }


def finalize(source, out, cfg, plan):
    d = plan.d
    if d["tied"]:
        with open(out / "artifacts" / "model_weights.bin", "r+b") as fw:
            for suf in (".weight", ".scales", ".biases"):
                s, t = plan.resident["model.embed_tokens" + suf], plan.resident["lm_head" + suf]
                fw.seek(s["offset"])
                data = fw.read(s["size"])
                fw.seek(t["offset"])
                fw.write(data)
    manifest = {"model": str(source), "num_tensors": len(plan.resident), "tensors": plan.resident,
                "config": manifest_config(cfg)}
    (out / "artifacts" / "model_weights.json").write_text(json.dumps(manifest, indent=1))
    (out / "root" / "packed_experts" / "layout.json").write_text(json.dumps({
        "expert_size": plan.expert_size, "expert_stride": plan.expert_size, "num_layers": plan.L,
        "moe_layers": plan.moe, "num_experts": plan.E, "components": plan.components}, indent=1))
    tok = source / "tokenizer.json"
    if tok.exists():
        script = Path(__file__).resolve().parents[3] / "scripts" / "export_vocab.py"
        subprocess.run([sys.executable, "-I", str(script), str(tok), str(out / "artifacts" / "vocab.bin")],
                       check=True)
    else:
        print("note: no tokenizer.json in the source; vocab.bin not written")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="MLX directory (config.json + index + the shards present so far)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--delete-source", action="store_true", help="delete each shard after it is verified")
    a = ap.parse_args()
    source, out = Path(a.source).expanduser(), Path(a.out).expanduser()
    cfg = json.loads((source / "config.json").read_text())
    bad = schema.check_supported(cfg)
    if bad:
        sys.exit("error: unsupported config: " + "; ".join(bad))
    idx = source / "model.safetensors.index.json"
    if idx.exists():
        wm = json.loads(idx.read_text())["weight_map"]
    else:
        wm = {n: "model.safetensors" for n in mlx_io.SafeFile(source / "model.safetensors").names()}
    missing, extra = schema.check_index(cfg, wm)
    if missing or extra:
        sys.exit(f"error: index does not match the config: missing {missing[:5]}, extra {extra[:5]}")
    plan = Plan(cfg)
    (out / "artifacts").mkdir(parents=True, exist_ok=True)
    (out / "root" / "packed_experts").mkdir(parents=True, exist_ok=True)
    sp = out / STATE
    state = json.loads(sp.read_text()) if sp.exists() else {}
    fp = plan.fingerprint()
    if state and state.get("plan") != fp:
        sys.exit(f"error: {sp} is from a different plan; remove {out} and start again")
    state = state or {"plan": fp, "done": []}
    prealloc(out / "artifacts" / "model_weights.bin", plan.weights_size)
    for l in plan.moe:
        prealloc(layer_path(out, l), plan.E * plan.expert_size)
    files = sorted(set(wm.values()))
    todo = [f for f in files if f not in state["done"] and (source / f).exists()]
    t0 = time.time()
    for f in todo:
        t1 = time.time()
        n_res, n_exp = process_shard(source / f, plan, out)
        state["done"].append(f)
        sp.write_text(json.dumps(state))
        if a.delete_source:
            os.remove(source / f)
        print(f"{f}: {n_res} resident + {n_exp} expert tensors written and read back, "
              f"{time.time() - t1:.1f}s{' (deleted)' if a.delete_source else ''}", flush=True)
    left = [f for f in files if f not in state["done"]]
    if left:
        print(f"{len(left)} of {len(files)} shards still to convert (e.g. {left[0]}); rerun when they are present")
        return
    finalize(source, out, cfg, plan)
    exp = len(plan.moe) * plan.E * plan.expert_size
    print(f"done: model_weights.bin {plan.weights_size / 2**30:.3f} GiB, experts {len(plan.moe)} x {plan.E} x "
          f"{plan.expert_size:,} B = {exp / 2**30:.2f} GiB, {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
