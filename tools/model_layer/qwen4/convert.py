#!/usr/bin/env python3
"""Convert the MLX 4-bit Qwen4 checkpoint (`qwen4_moe`, e.g.
`mlx-community/Qwen4-35B-A3B-4bit`) into streammoe's Qwen3.8-Flash-Next
layout, which the `model-qwen4-35b-a3b` build reads.

    python3 -I convert.py --source <mlx dir> --out <dir> [--expert-align 16384]
                          [--delete-source] [--only SHARD ...]

NumPy only. Works one source shard at a time like
`../qwen3_8_flash_next/convert.py` (same outputs, same resumable state
file, same read-back of every tensor before the next shard); the
whole plan comes from config.json + the index (layout.py derives every
tensor's dtype and shape, and the shard headers are checked against
it). What it does differently — the Qwen4 layout, layout.py's doc:

- names are kept (`model.*`, `lm_head.*`: already the manifest's);
- each fused `{attn,mlp}_hyper_connection.input_mix_weight_down`
  [R + hc, hc*H] (weight, scales and biases) is split by rows into
  `input_mix_weight_down` [R, ...] and `block_inject_weight` [hc, ...]
  (quantization groups run along the input axis, so the rows are the
  two matrices' codes unchanged);
- the folded norms (`1 + w` stored) are written as `w` = bf16(v - 1),
  and the converter fails unless `1 + w` gives every stored v back
  exactly in f32 (the engine adds the 1 in f32);
- the BF16 router `mlp.gate.weight` is written as is (BF16, no
  scales: the engine runs it as a BF16 matvec);
- the n-gram tables `ngram_embedding.{h}` go into the MFNG row table
  at head h's offset (rows offset_h .. offset_h + vocab_h); the
  padding rows up to the padded vocabulary stay zero (never indexed);
- `layer_multipliers`, `ngram_heads_vocab_sizes` and
  `ngram_heads_offsets` are computed (transformers' formulas,
  layout.py) and written to model_weights.bin and the MFNG header;
- `linear_attn.A_log` BF16 -> F32, as for Flash-Next.

Output (<out>): artifacts/model_weights.{bin,json} (+ vocab.bin when the
source has tokenizer.json), root/packed_experts/layer_XX.bin +
layout.json, root/ngram.mfng, expert_index.json. The manifest's
`config` has `rope_theta`, which `RsCtx::open` checks.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import layout  # noqa: E402
import mlx_io  # noqa: E402
import ngram_layout  # noqa: E402
import schema as q38schema  # noqa: E402

ALIGN = 64
STATE = ".convert_state.json"
FUSED = ("attn_hyper_connection.input_mix_weight_down.", "mlp_hyper_connection.input_mix_weight_down.")


class Plan:
    """Where every source tensor goes."""

    def __init__(self, cfg, expert_align):
        self.cfg = cfg
        self.tc = tc = layout.text_config(cfg)
        self.bits, self.group = layout.quant(cfg)
        self.R, self.hc = tc["hc_lowrank"], tc["hc_count"]
        self.L, self.E = tc["num_hidden_layers"], tc["num_experts"]
        self.resident = {}     # output name -> entry
        self.src = {}          # source name -> [(op, output names...)]
        self.source = {}       # source name -> (dtype, shape)
        self.expert = {}       # source name -> (layer, component)
        self.ngram = {}        # source name -> (head, component)
        self.consts = {}       # output name -> int64 values
        off = 0

        def place(name, dtype, shape, bits=None):
            nonlocal off
            size = q38schema.nbytes(dtype, shape)
            off += (-off) % ALIGN
            e = {"offset": off, "size": size, "shape": list(shape), "dtype": dtype}
            if bits is not None:
                e["bits"], e["group_size"] = bits, self.group
            self.resident[name] = e
            off += size

        for t in layout.tensors(cfg):
            for name, dt, shape in layout.stored(cfg, t):
                self.source[name] = (dt, shape)
                comp = name.rsplit(".", 1)[1]
                if t.role == "expert":
                    layer = int(name.split(".layers.")[1].split(".")[0])
                    self.expert[name] = (layer, name.split(".switch_mlp.")[1])
                    continue
                if t.role == "ngram":
                    self.ngram[name] = (int(name.split(".ngram_embedding.")[1].split(".")[0]), comp)
                    continue
                bits = self.bits if dt == "U32" else None
                if any(f in name for f in FUSED):
                    assert shape[0] == self.R + self.hc, name
                    inject = name.replace("input_mix_weight_down", "block_inject_weight")
                    place(name, dt, [self.R] + shape[1:], bits)
                    place(inject, dt, [self.hc] + shape[1:], bits)
                    self.src[name] = ("rows", name, inject)
                elif name.endswith(".linear_attn.A_log") and dt == "BF16":
                    place(name, "F32", shape)
                    self.src[name] = ("f32", name)
                elif layout.is_folded_norm(name):
                    assert dt == "BF16", name
                    place(name, dt, shape)
                    self.src[name] = ("unfold", name)
                else:
                    place(name, dt, shape, bits)
                    self.src[name] = ("copy", name)
        ple = q38schema.ple_layers(tc)
        assert len(ple) == 1, "one PLE layer supported (the MFNG file holds one table)"
        self.ple_layer = ple[0]
        m, sizes, offsets, total, padded = layout.ngram_constants(tc, 0)
        self.ngram_sizes, self.ngram_offsets, self.ngram_rows = sizes, offsets, padded
        self.multipliers = m
        pre = f"model.layers.{self.ple_layer}.ple.ple_embedding."
        for b, v in (("layer_multipliers", m), ("ngram_heads_vocab_sizes", sizes),
                     ("ngram_heads_offsets", offsets)):
            place(pre + b, "I64", [len(v)])
            self.consts[pre + b] = v
        heads = len(sizes)
        self.ngram_dim = tc["ple_embed_dim"] // heads
        self.weights_size = off
        # Expert blob: (gate, up, down) x (weight, scales, biases), q38's order.
        self.components, coff = [], 0
        for proj in ("gate_proj", "up_proj", "down_proj"):
            for c in ("weight", "scales", "biases"):
                n = f"model.layers.0.mlp.switch_mlp.{proj}.{c}"
                dt, shape = self.source[n]
                per = shape[1:]
                nb = q38schema.nbytes(dt, per)
                self.components.append({"name": f"{proj}.{c}", "offset": coff, "size": nb, "dtype": dt,
                                        "shape": per})
                coff += nb
        self.comp_by_name = {c["name"]: c for c in self.components}
        self.expert_size = coff
        self.expert_stride = q38schema.round_up(coff, expert_align) if expert_align else coff

    def fingerprint(self):
        h = hashlib.sha256(json.dumps([sorted(self.resident.items()), self.expert_stride, self.ngram_rows],
                                      sort_keys=True, default=str).encode())
        return h.hexdigest()[:16]


class Outputs:
    def __init__(self, out, plan):
        self.plan = plan
        self.art = out / "artifacts"
        self.pk = out / "root" / "packed_experts"
        self.art.mkdir(parents=True, exist_ok=True)
        self.pk.mkdir(parents=True, exist_ok=True)
        self.weights = self.art / "model_weights.bin"
        self._prealloc(self.weights, plan.weights_size)
        for l in range(plan.L):
            self._prealloc(self.layer_path(l), plan.E * plan.expert_stride)
        self.mfng = ngram_layout.MfngWriter(str(out / "root" / "ngram.mfng"), plan.ngram_rows,
                                            plan.ngram_dim, plan.group, 1)

    @staticmethod
    def _prealloc(path, size):
        if not path.exists() or path.stat().st_size != size:
            with open(path, "wb") as f:
                f.truncate(size)

    def layer_path(self, l):
        return self.pk / f"layer_{l:02d}.bin"


def outputs_of(plan, name, raw, dt):
    """[(output name, bytes)] for a resident source tensor."""
    op = plan.src[name]
    if op[0] == "copy":
        return [(op[1], bytes(raw))]
    if op[0] == "f32":
        return [(op[1], mlx_io.bf16_to_f32(np.frombuffer(bytes(raw), np.uint16)).tobytes())]
    if op[0] == "unfold":
        w, exact = layout.unfold_norm(np.frombuffer(bytes(raw), np.uint16))
        if not exact:
            sys.exit(f"error: {name}: bf16(v - 1) + 1 != v for some entries; the unfolded gain is not exact")
        return [(op[1], w.tobytes())]
    if op[0] == "rows":
        _, shape = plan.source[name]
        a = np.frombuffer(bytes(raw), np.uint8).reshape(shape[0], -1)
        down, inject = layout.split_rows(a, plan.R)
        return [(op[1], down.tobytes()), (op[2], inject.tobytes())]
    raise AssertionError(op)


def process_shard(path, plan, outs, state):
    sf = mlx_io.SafeFile(path)
    fname = os.path.basename(path)
    n_res = n_exp = n_ng = 0
    heads = {}
    with open(outs.weights, "r+b") as fw:
        for name in sf.names():
            if layout.is_skipped(name):
                continue
            if name not in plan.source:
                sys.exit(f"error: {name} in {fname} is not in the plan (config / layout mismatch)")
            dt, shape = sf.dtype(name), sf.shape(name)
            if [dt, shape] != list(plan.source[name]):
                sys.exit(f"error: {name}: {dt} {shape} in {fname}, planned {plan.source[name]}")
            off, nb = sf.span(name)
            state["source_spans"][name] = [fname, off, nb, shape]
            if name in plan.src:
                for out, data in outputs_of(plan, name, sf.raw(name), dt):
                    e = plan.resident[out]
                    assert len(data) == e["size"], out
                    fw.seek(e["offset"])
                    fw.write(data)
                n_res += 1
            elif name in plan.expert:
                layer, comp = plan.expert[name]
                c = plan.comp_by_name[comp]
                raw = sf.raw(name)
                with open(outs.layer_path(layer), "r+b") as fe:
                    for e in range(plan.E):
                        fe.seek(e * plan.expert_stride + c["offset"])
                        fe.write(raw[e * c["size"]:(e + 1) * c["size"]].tobytes())
                n_exp += 1
            elif name in plan.ngram:
                h, comp = plan.ngram[name]
                heads.setdefault(h, {})[comp] = name
                n_ng += 1
    for h, comps in sorted(heads.items()):
        row0, rows = plan.ngram_offsets[h], plan.ngram_sizes[h]
        if len(comps) == 3:
            outs.mfng.put_rows(row0, *(sf.raw(comps[c]).reshape(rows, -1) for c in ("weight", "scales", "biases")))
        else:
            for c, name in comps.items():
                outs.mfng.put_rows_component(row0, c, sf.raw(name))
        for c in comps:
            state["ngram_parts"][f"{h}.{c}"] = fname
    verify_shard(sf, plan, outs)
    sf.close()
    return n_res, n_exp, n_ng


def verify_shard(sf, plan, outs):
    """Read every tensor of `sf` back from the output and compare bytes."""
    with open(outs.weights, "rb") as fw:
        for name in sf.names():
            if layout.is_skipped(name):
                continue
            if name in plan.src:
                for out, data in outputs_of(plan, name, sf.raw(name), sf.dtype(name)):
                    e = plan.resident[out]
                    fw.seek(e["offset"])
                    if fw.read(e["size"]) != data:
                        sys.exit(f"error: readback mismatch for {out} (from {name})")
            elif name in plan.expert:
                layer, comp = plan.expert[name]
                c = plan.comp_by_name[comp]
                raw = sf.raw(name)
                with open(outs.layer_path(layer), "rb") as fe:
                    for e in range(plan.E):
                        fe.seek(e * plan.expert_stride + c["offset"])
                        if fe.read(c["size"]) != raw[e * c["size"]:(e + 1) * c["size"]].tobytes():
                            sys.exit(f"error: readback mismatch for {name} expert {e}")
            elif name in plan.ngram:
                h, comp = plan.ngram[name]
                got = outs.mfng.read_rows(plan.ngram_offsets[h], plan.ngram_sizes[h], comp)
                if got.tobytes() != sf.raw(name).tobytes():
                    sys.exit(f"error: readback mismatch for {name}")


def manifest_config(cfg, plan):
    tc = plan.tc
    rp = tc.get("rope_parameters") or {}
    return {
        "model_type": layout.MODEL_TYPE,
        "hidden_size": tc["hidden_size"], "num_hidden_layers": tc["num_hidden_layers"],
        "num_attention_heads": tc["num_attention_heads"], "num_key_value_heads": tc["num_key_value_heads"],
        "head_dim": tc["head_dim"], "vocab_size": tc["vocab_size"], "rms_norm_eps": tc.get("rms_norm_eps", 1e-6),
        "num_experts": tc["num_experts"], "num_experts_per_tok": tc["num_experts_per_tok"],
        "moe_intermediate_size": tc["moe_intermediate_size"],
        "shared_expert_intermediate_size": tc["shared_expert_intermediate_size"],
        "full_attention_interval": tc.get("full_attention_interval", 4),
        "linear_num_value_heads": tc["linear_num_value_heads"], "linear_num_key_heads": tc["linear_num_key_heads"],
        "linear_key_head_dim": tc["linear_key_head_dim"], "linear_value_head_dim": tc["linear_value_head_dim"],
        "linear_conv_kernel_dim": tc["linear_conv_kernel_dim"],
        "partial_rotary_factor": rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)),
        "rope_theta": rp.get("rope_theta", tc.get("rope_theta", 10000000.0)),
        "default_bits": plan.bits, "default_group_size": plan.group,
        "router": "bf16",
        "layer_types": tc["layer_types"],
        "source_layout": "qwen4 (mlx-lm): block-inject rows split off input_mix_weight_down, "
                         "folded norms unfolded to w, per-head n-gram tables in ngram.mfng",
        "text_config": tc,
    }


def finalize(source, out, cfg, plan, outs, state):
    with open(outs.weights, "r+b") as fw:
        for name, vals in plan.consts.items():
            e = plan.resident[name]
            fw.seek(e["offset"])
            fw.write(np.array(vals, np.int64).tobytes())
    manifest = {"model": str(source), "num_tensors": len(plan.resident), "tensors": plan.resident,
                "config": manifest_config(cfg, plan), "ngram_file": "root/ngram.mfng"}
    (outs.art / "model_weights.json").write_text(json.dumps(manifest, indent=1))
    (outs.pk / "layout.json").write_text(json.dumps({
        "expert_size": plan.expert_size, "expert_stride": plan.expert_stride, "num_layers": plan.L,
        "num_experts": plan.E, "bits": plan.bits, "group_size": plan.group,
        "components": plan.components}, indent=1))
    want = {f"{h}.{c}" for h in range(len(plan.ngram_sizes)) for c in ("weight", "scales", "biases")}
    if set(state["ngram_parts"]) != want:
        sys.exit(f"error: n-gram parts missing: {sorted(want - set(state['ngram_parts']))[:5]}")
    outs.mfng.write_header(plan.multipliers, plan.ngram_sizes, plan.ngram_offsets, plan.tc["ngram_size"])
    hdr, _ = ngram_layout.read_mfng(str(out / "root" / "ngram.mfng"))
    assert hdr["n_rows"] == plan.ngram_rows and hdr["group_size"] == plan.group and hdr["dim"] == plan.ngram_dim
    reads = {}
    for name, (layer, comp) in plan.expert.items():
        fname, off, nb, shape = state["source_spans"][name]
        reads.setdefault(str(layer), {})[comp] = {
            "file": fname, "abs_offset": off, "expert_stride": nb // plan.E, "expert_size": nb // plan.E,
            "total_size": nb, "shape": shape}
    (out / "expert_index.json").write_text(json.dumps({"model_path": str(source), "expert_reads": reads}, indent=1))
    tok = source / "tokenizer.json"
    if tok.exists():
        script = Path(__file__).resolve().parents[3] / "scripts" / "export_vocab.py"
        subprocess.run([sys.executable, "-I", str(script), str(tok), str(outs.art / "vocab.bin")], check=True)
    else:
        print("note: no tokenizer.json in the source; vocab.bin not written")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="MLX directory (config.json + index + shards present so far)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expert-align", type=int, default=16384)
    ap.add_argument("--delete-source", action="store_true", help="delete each shard after it is verified")
    ap.add_argument("--only", nargs="*", help="process only these shard files")
    a = ap.parse_args()
    source, out = Path(a.source).expanduser(), Path(a.out).expanduser()
    cfg = json.loads((source / "config.json").read_text())
    if cfg.get("model_type") != layout.MODEL_TYPE:
        sys.exit(f"error: model_type {cfg.get('model_type')!r}, expected {layout.MODEL_TYPE!r}")
    wm = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    missing, extra = layout.check_index(cfg, wm)
    if missing or extra:
        sys.exit(f"error: index does not match the config: missing {missing[:5]}, extra {extra[:5]}")
    plan = Plan(cfg, a.expert_align)
    out.mkdir(parents=True, exist_ok=True)
    sp = out / STATE
    state = json.loads(sp.read_text()) if sp.exists() else {}
    if state and state.get("plan") != plan.fingerprint():
        sys.exit(f"error: {sp} is from a different plan; remove {out} and start again")
    state = state or {"plan": plan.fingerprint(), "done": [], "source_spans": {}, "ngram_parts": {}}
    outs = Outputs(out, plan)
    files = sorted(set(wm.values()))
    todo = [f for f in files if f not in state["done"] and (source / f).exists()
            and (not a.only or f in a.only)]
    t0 = time.time()
    for f in todo:
        t1 = time.time()
        n = process_shard(source / f, plan, outs, state)
        state["done"].append(f)
        sp.write_text(json.dumps(state))
        if a.delete_source:
            os.remove(source / f)
        print(f"{f}: {n[0]} resident, {n[1]} expert, {n[2]} n-gram tensors, verified, "
              f"{time.time() - t1:.1f}s{' (deleted)' if a.delete_source else ''}", flush=True)
    left = [f for f in files if f not in state["done"]]
    if left:
        print(f"{len(left)} of {len(files)} shards still to convert (e.g. {left[0]}); rerun when they are present")
        return
    finalize(source, out, cfg, plan, outs, state)
    print(f"done: weights {plan.weights_size / 2**30:.3f} GiB, experts {plan.L} x {plan.E} x "
          f"{plan.expert_stride} B, n-gram {plan.ngram_rows} rows x {outs.mfng.rb} B, "
          f"in {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
