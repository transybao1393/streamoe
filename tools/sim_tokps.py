#!/usr/bin/env python3
"""Predict decode tok/s and disk MiB per token for a setup before running it.

A per-token, per-layer timeline of streammoe's decode under a cap:

    H  RAM hot tier: approximate LFU with popularity decay, as
       riir/io/hot_tier.rs (counters halved every 4096 picks; a read is
       admitted if hotter than the coldest of 8 sampled slots not bound
       this token; every disk read is offered)
    P  prefetch: N non-hot experts guessed for layer l, read from the
       top of layer l (qwen3_5_moe path: they overlap its attention +
       router) or as soon as layer l-1's reads land (Flash-Next: they
       also overlap layer l-1's expert compute)
    D  demand misses A \\ (H ∪ P), read after layer l's router: on the
       critical path
    W  warm tier: listed experts are read from the internal SSD, the
       rest from the external SSD; each disk has its own queue and the
       two run in parallel, so a layer waits for the later of them

Per layer: router done at t + α·c, demand reads queue behind whatever
each disk still has in flight, the layer's experts start once all of
its reads (demand and prefetch) have landed, then (1-α)·c + per-read
and per-hit CPU costs. A disk is Q parallel FIFO servers: one read
alone runs at about the one-read-at-a-time speed bw1(s) (interpolated
from the table), several in flight share the disk's peak, with
Q = round(peak / bw1(s)) and each server at peak / Q. The peak is what
`calibrate` fits.

Routing: a STREAMMOE_ROUTING_TRACE file (`<phase> <token> <layer> e0 …`)
or synthetic Zipf routing (per layer, expert of popularity rank r drawn
with weight 1/(r+1)^skew, top-k without replacement). The guess ranks
experts by popularity + part ρ of the token's own routing noise + fresh
noise, ρ set so its top-k holds `--guess-acc` of the router's top-k
(guess_rho); as in the engine, the hot experts among its top 16 are
dropped and the first N left are read.

    python3 -I tools/sim_tokps.py predict --model qnext --bits 3 --hot 2570 \\
        --prefetch 4 --calib tmp/sim_calib_qnext3.json
    python3 -I tools/sim_tokps.py calibrate server.log --out tmp/sim_calib.json
    python3 -I tools/sim_tokps.py validate

Needs NumPy (on this host /opt/anaconda3/bin/python3 has it under -I).
"""

import argparse
import json
import math
import random
import struct
import sys
from pathlib import Path

import numpy as np

MIB = 1 << 20
GIB = 1 << 30

# Model presets. `skew`, `compute` and `peak` are the fitted defaults
# (calibrate on the chat logs named; docs/benchmarks.md, Simulator); a
# --calib file or flags override them.
PRESETS = {
    # Fitted by hand to docs/benchmarks.md (4 GiB 4-bit, 2026-10-28
    # build: 64% hits, 61 of ~80 prefetched experts used, 33–44 ms disk
    # wait, 51–72 ms outside it); no chat log yet.
    "a3b": dict(layers=40, experts=256, k=8, size={4: 1769472, 3: 1376256},
                names=("Qwen3.6-35B-A3B",), disk="internal", skew=1.22, guess_acc=0.85,
                compute=dict(c0=58.0, c_read=0.0, c_hit=0.0)),
    # `calibrate` on tmp/qwen3-next/{server,defaults-check}.log (3-bit,
    # 6 GiB, prefetch off, 766 tokens); guess accuracy from the docs.
    "qnext": dict(layers=48, experts=512, k=10, size={4: 1769472, 3: 1376256},
                  names=("Qwen3-Next",), disk="external", skew=1.68, guess_acc=0.85,
                  peak=dict(external=2.40), compute=dict(c0=28.7, c_read=0.397, c_hit=0.0)),
    # `calibrate` on tmp/q38-3bit/server{,9}.log (3-bit, 6 and 9 GiB,
    # cross guess, prefetch 4, 153 tokens).
    "flash-next": dict(layers=48, experts=512, k=10, size={4: 3072000, 3: 2457600},
                       names=("Qwen3.8-Flash-Next",), disk="external", pf_early=True,
                       # Q38Engine looks up the hot tier only for picks the
                       # prefetch did not bring: its hit rate excludes them.
                       hits_excl_prefetch=True, skew=1.25, guess_acc=0.62,
                       peak=dict(external=1.50), compute=dict(c0=161.1, c_read=1.194, c_hit=0.0)),
    # Not calibrated: shapes only, compute a guess.
    "a17b": dict(layers=60, experts=512, k=10, size={4: 7077888},
                 names=("Qwen3.5-397B",), disk="external", skew=1.2, guess_acc=0.85,
                 compute=dict(c0=150.0, c_read=0.4, c_hit=0.0)),
}

# One read at a time, F_NOCACHE: (read size MiB, GB/s).
DISKS = {
    "internal": [(1.7, 2.5), (2.3, 3.5), (8.0, 4.7)],
    "external": [(1.7, 1.0), (2.3, 1.35), (8.0, 2.1)],
}
# Peak GB/s with several reads in flight, when no calibration says
# otherwise: internal 4.4 at decode sizes (known-issues, Measuring),
# external 2.6 for expert-sized random reads at queue depth 8 (fio,
# benchmarks.md, From an external SSD).
PEAK = {"internal": 4.4, "external": 2.6}

DECAY_EVERY = 4096
VICTIM_SAMPLES = 8
MAX_K = 16  # guess candidates ranked (moe/expert_forward.rs)


def parse_curve(s):
    return [tuple(float(x) for x in p.split(":")) for p in s.split(",")]


def disk_servers(size, curve, peak):
    """(servers, ms per read on one server) for reads of `size` bytes.
    One-read speeds are clamped outside the table (below 1.7 MiB: the
    1.7 MiB speed)."""
    xs, ys = zip(*curve)
    bw1 = float(np.interp(size / MIB, xs, ys))
    q = max(1, round(peak / bw1))
    return q, size / (peak / q * 1e6)


# ---------------------------------------------------------------- hot tier

class HotTier:
    """riir/io/hot_tier.rs: fixed slots, decayed counters, sampled-LFU
    admission, slots bound this token never evicted."""

    def __init__(self, cap, layers, experts, decay=DECAY_EVERY, seed=1):
        self.cap, self.E, self.decay = cap, experts, decay
        self.counts = np.zeros(layers * experts, np.int64)
        self.res = np.zeros((layers, experts), bool)
        self.owner, self.slot, self.bound = [], {}, []
        self.picks, self.epoch = 0, 0
        self.rng = random.Random(seed)

    def begin_epoch(self):
        self.epoch += 1

    def record(self, l, es):
        self.counts[l * self.E + np.asarray(es)] += 1
        before = self.picks
        self.picks += len(es)
        h = self.picks // self.decay - before // self.decay
        if h:
            self.counts >>= h

    def bind(self, l, es):
        for e in es:
            self.bound[self.slot[(l, e)]] = self.epoch

    def offer(self, l, e):
        if self.cap == 0 or self.res[l, e]:
            return
        cand = self.counts[l * self.E + e]
        if len(self.owner) < self.cap:
            s = len(self.owner)
            self.owner.append(None)
            self.bound.append(-1)
        else:
            best = None
            for _ in range(VICTIM_SAMPLES):
                s = self.rng.randrange(self.cap)
                if self.bound[s] == self.epoch:
                    continue
                ol, oe = self.owner[s]
                c = self.counts[ol * self.E + oe]
                if best is None or c < best[1]:
                    best = (s, c)
            if best is None or cand <= best[1]:
                return
            s = best[0]
            old = self.owner[s]
            self.res[old] = False
            del self.slot[old]
        self.owner[s] = (l, e)
        self.slot[(l, e)] = s
        self.res[l, e] = True


# ---------------------------------------------------------------- routing

class Zipf:
    """Synthetic routing: per layer a random popularity order, weights
    1/(rank+1)^skew, top-k without replacement (Gumbel-top-k). `stick`
    adds that many nats to the previous token's picks (token-to-token
    locality; 0 = independent tokens)."""

    def __init__(self, layers, experts, k, skew, stick=0.0, seed=0):
        self.rng = np.random.default_rng(seed)
        self.k, self.stick = k, stick
        ranks = np.argsort(self.rng.random((layers, experts)), axis=1)
        self.logw = -skew * np.log1p(ranks.astype(np.float64))  # expert -> log weight
        self.prev = None

    def popularity(self):
        return self.logw

    def __iter__(self):
        while True:
            key = self.logw + self.rng.gumbel(size=self.logw.shape)
            if self.stick and self.prev is not None:
                np.put_along_axis(key, self.prev, np.take_along_axis(key, self.prev, 1) + self.stick, 1)
            picks = np.argpartition(-key, self.k, axis=1)[:, : self.k]
            self.prev = picks
            yield "d", picks, key


def load_trace(paths, layers):
    """Tokens from STREAMMOE_ROUTING_TRACE files, as (phase, picks[L,k])."""
    toks = []
    for path in paths:
        cur, cur_t = {}, None
        for line in Path(path).read_text().split("\n"):
            head = line.partition(":")[0].split()
            if len(head) < 4:
                continue
            t, l = int(head[1]), int(head[2])
            if cur_t is not None and t != cur_t:
                toks.append(cur_phase_rows(cur, layers))
                cur = {}
            cur_t = t
            cur[l] = (head[0], [int(x) for x in head[3:]])
        if cur:
            toks.append(cur_phase_rows(cur, layers))
    return [t for t in toks if t is not None]


def cur_phase_rows(cur, layers):
    if len(cur) != layers:
        return None
    phase = cur[0][0]
    return phase, np.array([cur[l][1] for l in range(layers)]), None


# ---------------------------------------------------------------- guess

def guess_rho(logw, k, acc, rng, keyed):
    """How much of the token's own routing signal the guess sees, ρ in
    [0, 1], so its top-k holds `acc` of the router's picks (bisection
    on a Monte Carlo estimate).

    keyed (synthetic routing): the router ranks log popularity + the
    token's Gumbel draw g; the guess ranks log popularity + ρ·g +
    (1 − ρ)·g' with g' fresh. Popularity is fully known to the guess, so
    its misses fall on the unpopular (rarely hot) picks, and its wrong
    guesses are popular experts the hot tier often already holds.
    Unkeyed (a trace, picks only): log popularity + g' + ρ/(1 − ρ) on
    the true picks."""
    if acc <= 0:
        return None
    reps = max(1, 2000 // logw.shape[0])
    lw = np.repeat(logw, reps, axis=0)
    key = lw + rng.gumbel(size=lw.shape)
    picks = np.argpartition(-key, k, axis=1)[:, :k]
    z = rng.gumbel(size=lw.shape)
    lo, hi = 0.0, 1.0
    for _ in range(30):
        rho = (lo + hi) / 2
        sc = guess_scores(lw, key, z, picks, rho, keyed)
        top = np.argpartition(-sc, k, axis=1)[:, :k]
        got = (np.sort(top, 1)[:, :, None] == picks[:, None, :]).any(2).mean()
        lo, hi = (rho, hi) if got < acc else (lo, rho)
    return (lo + hi) / 2


def guess_scores(logw, key, z, picks, rho, keyed):
    if keyed:
        return logw + rho * (key - logw) + (1 - rho) * z
    s = logw + z
    np.put_along_axis(s, picks, np.take_along_axis(s, picks, 1) + rho / max(1 - rho, 1e-6), 1)
    return s


# ---------------------------------------------------------------- timeline

class Timeline:
    """Per-layer clock; per disk, Q parallel FIFO servers."""

    def __init__(self, p):
        self.p = p
        self.servers = {}
        for d in ("internal", "external"):
            q, ms = disk_servers(p.size, p.curves[d], p.peak[d])
            self.servers[d] = ([0.0] * q, ms)
        self.t = 0.0
        self.pf_done = 0.0  # when this layer's prefetch has landed

    def _enqueue(self, at, nreads):
        end = at
        for d, n in nreads.items():
            free, ms = self.servers[d]
            for _ in range(n):
                i = min(range(len(free)), key=free.__getitem__)
                free[i] = max(free[i], at) + ms
                end = max(end, free[i])
        return end

    def layer(self, c_pre, c_post, demand, prefetch, next_prefetch):
        """Advance one layer (read counts per disk); returns the ms spent
        waiting on reads. `prefetch` is issued at the top of this layer
        (the qwen3_5_moe path), `next_prefetch` as soon as this layer's
        reads land (Flash-Next, early cross guess)."""
        if any(prefetch.values()):
            self.pf_done = max(self.pf_done, self._enqueue(self.t, prefetch))
        r = self.t + c_pre
        ready = max(r, self.pf_done, self._enqueue(r, demand))
        self.pf_done = self._enqueue(ready, next_prefetch)
        self.t = ready + c_post
        return ready - r


def run_timeline(p, per_layer):
    """per_layer: per token, a list of L dicts with demand / prefetch
    reads per disk, reads and hits. Returns mean (forward ms, io wait ms)
    over the tokens."""
    tl = Timeline(p)
    fw = io = 0.0
    n = 0
    L = p.layers
    for tok in per_layer:
        t0, wait = tl.t, 0.0
        c_tok = p.compute["c0"] / L
        zero = {"internal": 0, "external": 0}
        for l, row in enumerate(tok):
            nxt = tok[l + 1]["prefetch"] if l + 1 < L and p.pf_early else zero
            now = zero if p.pf_early else row["prefetch"]
            post = (1 - p.alpha) * c_tok + p.compute["c_read"] * row["reads"] + p.compute["c_hit"] * row["hits"]
            wait += tl.layer(p.alpha * c_tok, post, row["demand"], now, nxt)
        fw += tl.t - t0
        io += wait
        n += 1
    return fw / n, io / n


# ---------------------------------------------------------------- full sim

def simulate(p, routing, tokens, warmup, seed=0):
    """Replay routing through hot tier + guess + warm tier, then the
    timeline. Returns a dict of per-token means."""
    rng = np.random.default_rng(seed + 7)
    L, E, k = p.layers, p.experts, p.k
    hot = HotTier(p.hot, L, E, p.decay, seed + 1)
    keyed = not getattr(p, "trace", False)
    rho = guess_rho(p.logw, k, p.guess_acc, rng, keyed) if p.prefetch else None
    warm = p.warm  # bool[L, E] on the internal disk, or None
    main = p.disk
    other = "internal" if main == "external" else "external"
    size = p.size
    rows_all, stats = [], dict(hot=0, picks=0, lookups=0, demand=0, prefetch=0, pf_hits=0,
                               bytes_internal=0.0, bytes_external=0.0)
    it = iter(routing)
    measured = 0
    while measured < tokens:
        try:
            phase, picks, key = next(it)
        except StopIteration:
            break
        decode = phase == "d"
        count = decode and warmup <= 0
        if decode and warmup > 0:
            warmup -= 1
        hot.begin_epoch()
        # Guess for every layer from the residency at the token's start
        # (a layer's guess is made one layer earlier; admissions in
        # between are second order).
        pf_sets = [()] * L
        if rho is not None and decode:
            # The engine ranks the guess's top N (the prefetch width), drops
            # the hot ones and reads what is left (cross_pool); builds from
            # 2026-11-07 (db49d01) to the fix ranked MAX_K (16) and read
            # the first N left (pool 16).
            s = guess_scores(p.logw, key, rng.gumbel(size=(L, E)), picks, rho, keyed)
            cand = np.argsort(-s, axis=1)[:, : max(p.pool, p.prefetch)]
            for l in range(p.first_pf_layer, L):
                pf_sets[l] = [int(e) for e in cand[l] if not hot.res[l, e]][: p.prefetch]
        rows = []
        for l in range(L):
            es = [int(e) for e in picks[l]]
            pf = set(pf_sets[l])
            hits = [e for e in es if hot.res[l, e]]
            hot.bind(l, hits)
            hs = set(hits)
            dem = [e for e in es if e not in hs and e not in pf]
            pf_hit = sum(1 for e in es if e in pf and e not in hs)
            hot.record(l, es)

            def split(lst):
                b = {main: 0, other: 0}
                for e in lst:
                    b["internal" if warm is not None and warm[l, e] else main] += 1
                return b

            row = dict(demand=split(dem), prefetch=split(pf), reads=len(dem), hits=len(hits))
            rows.append(row)
            for e in list(pf) + dem:
                hot.offer(l, e)
            if count:
                stats["hot"] += len(hits)
                stats["picks"] += len(es)
                stats["lookups"] += len(es) - pf_hit if p.hits_excl_prefetch else len(es)
                stats["demand"] += len(dem)
                stats["prefetch"] += len(pf)
                stats["pf_hits"] += pf_hit
                for d in ("internal", "external"):
                    stats["bytes_" + d] += (row["demand"][d] + row["prefetch"][d]) * size
        if count:
            rows_all.append(rows)
            measured += 1
    if not rows_all:
        sys.exit("no decode tokens to measure (trace too short for --warmup?)")
    n = len(rows_all)
    fw, io = run_timeline(p, rows_all)
    ms = fw + p.extra_ms
    return dict(tokens=n, ms_per_token=ms, tok_s=1000 / ms, forward_ms=fw, io_wait_ms=io,
                compute_ms=fw - io, hot_hit_rate=stats["hot"] / max(stats["lookups"], 1),
                hot_share=stats["hot"] / stats["picks"],
                demand_reads=stats["demand"] / n, prefetch_reads=stats["prefetch"] / n,
                prefetch_hits=stats["pf_hits"] / n,
                disk_mib_internal=stats["bytes_internal"] / n / MIB,
                disk_mib_external=stats["bytes_external"] / n / MIB,
                disk_mib_per_tok=(stats["bytes_internal"] + stats["bytes_external"]) / n / MIB)


# ---------------------------------------------------------------- params

class Params:
    pass


def build_params(a, calib=None):
    pr = PRESETS[a.model]
    p = Params()
    p.layers, p.experts, p.k = pr["layers"], pr["experts"], pr["k"]
    if a.bits not in pr["size"]:
        sys.exit(f"{a.model}: no {a.bits}-bit experts")
    p.size = a.expert_bytes or pr["size"][a.bits]
    p.disk = a.disk or pr["disk"]
    p.curves = {"internal": parse_curve(a.disk_internal) if a.disk_internal else DISKS["internal"],
                "external": parse_curve(a.disk_external) if a.disk_external else DISKS["external"]}
    c = calib or {}
    p.compute = dict(pr["compute"], **c.get("compute", {}))
    for key in ("c0", "c_read", "c_hit"):
        v = getattr(a, key, None)
        if v is not None:
            p.compute[key] = v
    p.peak = dict(PEAK, **pr.get("peak", {}))
    p.peak.update(c.get("peak", {}))
    if a.peak_internal is not None:
        p.peak["internal"] = a.peak_internal
    if a.peak_external is not None:
        p.peak["external"] = a.peak_external
    p.skew = a.skew if a.skew is not None else c.get("skew", pr["skew"])
    p.extra_ms = a.extra_ms if a.extra_ms is not None else c.get("extra_ms", 0.0)
    p.alpha = a.alpha
    p.decay = a.decay
    if a.hot_gib is not None:
        p.hot = int(a.hot_gib * GIB // p.size)
    else:
        p.hot = a.hot or 0
    p.prefetch = a.prefetch
    p.guess_acc = a.guess_acc if a.guess_acc is not None else c.get("guess_acc", pr.get("guess_acc", 0.85))
    p.pool = a.guess_pool if a.guess_pool is not None else a.prefetch
    p.first_pf_layer = 1
    p.pf_early = pr.get("pf_early", False)
    p.hits_excl_prefetch = pr.get("hits_excl_prefetch", False)
    p.warm = None
    return p


def warm_set(a, p, popularity):
    """bool[L, E] of experts read from the internal disk, or None."""
    if a.warm_index:
        idx = json.loads(Path(a.warm_index).read_text())
        w = np.zeros((p.layers, p.experts), bool)
        for l, e in idx["slots"]:
            w[l, e] = True
        return w
    if a.warm_gib is None:
        return None
    if a.profile:
        b = Path(a.profile).read_bytes()
        if b[:4] != b"MFHP":
            sys.exit(f"{a.profile}: not a profile file")
        nl, ne = struct.unpack_from("<II", b, 4)
        if (nl, ne) != (p.layers, p.experts):
            sys.exit(f"{a.profile}: shape {nl}x{ne}, model {p.layers}x{p.experts}")
        score = np.frombuffer(b, np.uint32, nl * ne, 12).astype(np.float64).reshape(nl, ne)
    else:
        score = popularity  # synthetic: the true popularity; trace: pick counts
    n = int(a.warm_gib * GIB // (-(-p.size // 16384) * 16384))
    flat = np.argsort(-score, axis=None, kind="stable")[:n]
    w = np.zeros(p.layers * p.experts, bool)
    w[flat] = True
    return w.reshape(p.layers, p.experts)


def routing_for(a, p, seed=0):
    if a.trace:
        toks = load_trace(a.trace, p.layers)
        counts = np.zeros((p.layers, p.experts))
        for _, pk, _ in toks:
            np.add.at(counts, (np.arange(p.layers)[:, None], pk), 1)
        return toks, counts
    z = Zipf(p.layers, p.experts, p.k, p.skew, a.stick, seed)
    return z, z.popularity()


def predict(p, a, seed=0):
    routing, pop = routing_for(a, p, seed)
    p.logw = pop if not a.trace else np.log1p(pop)
    p.trace = bool(a.trace)
    p.warm = warm_set(a, p, pop)
    return simulate(p, routing, a.tokens, a.warmup, seed)


# ---------------------------------------------------------------- calibrate

def parse_logs(paths):
    """[chat] lines: each done event with the open config before it."""
    out, cfg = [], {}
    for path in paths:
        for line in Path(path).read_text(errors="replace").split("\n"):
            if not line.startswith("[chat] {"):
                continue
            body = line[len("[chat] "):]
            try:
                obj, _ = json.JSONDecoder().raw_decode(body)
            except json.JSONDecodeError:
                continue
            if "model" in obj and "prefetch_experts" in obj:
                cfg = obj
            elif "io" in obj and obj.get("tokens", 0) > 0 and cfg:
                out.append((dict(cfg), obj, str(path)))
    return out


def model_key(name):
    for key, pr in PRESETS.items():
        if any(n in name for n in pr["names"]):
            return key
    sys.exit(f"unknown model {name!r}; presets: {', '.join(PRESETS)}")


def spread(total, layers, first=0):
    """`total` reads (fractional, per token) as integers over layers
    first..L-1, as evenly as possible; 8 tokens so fractions average."""
    toks = []
    acc = 0.0
    per = total / (layers - first)
    for _ in range(8):
        row = [0] * layers
        for l in range(first, layers):
            acc += per
            row[l] = int(acc)
            acc -= row[l]
        toks.append(row)
    return toks


def log_hits(p, ev):
    """Hot-tier hits per token from a log line's hit rate."""
    lookups = p.layers * p.k
    if p.hits_excl_prefetch:
        lookups -= ev["io"].get("prefetch_hits", 0.0)
    return (ev.get("hot") or {}).get("hit_rate", 0.0) * lookups


def replay_counts(p, ev):
    """Timeline for a log line's measured per-token counts, spread evenly
    over the layers."""
    io, L = ev["io"], p.layers
    fast = ev.get("fast_share") or 0.0
    hits = log_hits(p, ev)
    main = p.disk
    other = "internal" if main == "external" else "external"
    dem = spread(io["demand_reads"] * (1 - fast), L)
    dem_fast = spread(io["demand_reads"] * fast, L)
    pf = spread(io["prefetch_reads"] * (1 - fast), L, 1)
    pf_fast = spread(io["prefetch_reads"] * fast, L, 1)
    toks = []
    for t in range(8):
        rows = []
        for l in range(L):
            d = {main: dem[t][l], other: 0}
            q = {main: pf[t][l], other: 0}
            d["internal"] += dem_fast[t][l]
            q["internal"] += pf_fast[t][l]
            rows.append(dict(demand=d, prefetch=q, reads=dem[t][l] + dem_fast[t][l],
                             hits=hits / L))
        toks.append(rows)
    return run_timeline(p, toks * 2)


def calibrate(a):
    evs = parse_logs(a.logs)
    if not evs:
        sys.exit("no [chat] done events with an open line before them")
    groups = {}
    for cfg, ev, path in evs:
        groups.setdefault((model_key(cfg["model"]), cfg.get("precision", 4)), []).append((cfg, ev, path))
    if a.model and a.bits:
        groups = {k: v for k, v in groups.items() if k == (a.model, a.bits)}
    results = []
    for (mk, bits), rows in groups.items():
        a.model, a.bits = mk, bits
        p = build_params(a)
        w = np.array([ev["tokens"] for _, ev, _ in rows], float)
        # Compute: forward − io wait = c0 + c_read·demand reads + c_hit·hits
        # (prefetch reads run on pool threads, off the forward's CPU).
        y = np.array([ev["io"]["forward_ms"] - ev["io"]["io_wait_ms"] for _, ev, _ in rows])
        reads = np.array([ev["io"]["demand_reads"] for _, ev, _ in rows])
        hits = np.array([log_hits(p, ev) for _, ev, _ in rows])
        # Reads and hits are nearly collinear (hits ≈ L·k − reads with
        # prefetch off), so try the richest model first and keep the
        # first fit with no negative term.
        terms = {"c_read": reads, "c_hit": hits}
        tries = [["c_read", "c_hit"], ["c_read"], ["c_hit"], []]
        if len(rows) < 5 or abs(np.corrcoef(reads, hits)[0, 1]) > 0.9:
            tries = tries[1:]
        if len(rows) < 3:
            tries = [[]]
        for extra_terms in tries:
            names = ["c0"] + extra_terms
            X = np.stack([np.ones_like(y)] + [terms[t] for t in extra_terms], 1) * np.sqrt(w)[:, None]
            coef = np.linalg.lstsq(X, y * np.sqrt(w), rcond=None)[0]
            if np.all(coef >= 0):
                break
        comp = dict(c0=0.0, c_read=0.0, c_hit=0.0)
        for n_, v in zip(names, coef):
            comp[n_] = float(v)
        # Per-token time outside forward (sampling, streaming).
        extra = float(np.average([max(0.0, 1000 / ev["tok_s"] - ev["io"]["forward_ms"]) for _, ev, _ in rows], weights=w))
        # Disk factor: match the measured io wait.
        disk = "internal" if p.disk == "internal" else "external"

        def err(f):
            p.peak = dict(p.peak, **{disk: f})
            p.compute = comp
            e = 0.0
            for (_, ev, _), wi in zip(rows, w):
                _, io = replay_counts(p, ev)
                e += wi * (math.log(max(io, 1e-3)) - math.log(max(ev["io"]["io_wait_ms"], 1e-3))) ** 2
            return e

        # Grid, not a bracket search: the server count is an integer, so
        # the error has steps.
        grid = np.arange(0.5, 12.0, 0.05)
        f = float(grid[int(np.argmin([err(g) for g in grid]))])
        p.peak[disk] = f
        # Zipf skew to the hot-tier hit rate and, with the cross guess
        # on, its accuracy to the share of prefetched experts used; per
        # open config, alternating twice.
        skews, sw, accs, aw = [], [], [], []
        for cap, grp in group_by(rows, lambda r: (r[1]["hot"]["capacity"], r[0]["prefetch_experts"],
                                                  r[0].get("prefetch_guess"))).items():
            tw = [ev["tokens"] for _, ev, _ in grp]
            hr = np.average([ev["hot"]["hit_rate"] for _, ev, _ in grp], weights=tw)
            prec = np.average([ev["io"]["prefetch_hits"] / max(ev["io"]["prefetch_reads"], 1e-9)
                               for _, ev, _ in grp], weights=tw)
            p.hot, p.prefetch = cap[0], cap[1]
            cross = cap[2] == "CrossLayer"
            p.pool = a.guess_pool if a.guess_pool is not None else p.prefetch
            p.guess_acc = p.guess_acc if cross else 0.17
            fit_acc = cross and p.prefetch > 0 and a.guess_acc is None
            for _ in range(2 if fit_acc else 1):
                p.skew = bisect(lambda v: setattr(p, "skew", v) or predict_quiet(p, a, 100, 40)["hot_hit_rate"],
                                hr, 0.2, 2.5)
                if fit_acc:
                    p.guess_acc = bisect(lambda v: setattr(p, "guess_acc", v) or precision(predict_quiet(p, a, 100, 40)),
                                         prec, 0.05, 0.99)
            skews.append(p.skew)
            sw.append(sum(tw))
            if fit_acc:
                accs.append(p.guess_acc)
                aw.append(sum(tw))
        skew = float(np.average(skews, weights=sw))
        acc = float(np.average(accs, weights=aw)) if accs else None
        table = []
        for cfg, ev, path in rows:
            fw, io = replay_counts(p, ev)
            table.append(dict(log=path, tokens=ev["tokens"], cap=cfg.get("cap_gib"),
                              measured=dict(forward_ms=ev["io"]["forward_ms"], io_wait_ms=ev["io"]["io_wait_ms"],
                                            tok_s=ev["tok_s"]),
                              replay=dict(forward_ms=fw, io_wait_ms=io, tok_s=1000 / (fw + extra))))
        out = dict(model=mk, bits=bits, disk=p.disk, compute=comp, peak={disk: f}, skew=skew,
                   **({"guess_acc": acc} if acc is not None else {}),
                   extra_ms=extra, fit=table)
        results.append(out)
        print(f"## {mk} {bits}-bit, {len(rows)} turns, {int(w.sum())} tokens\n")
        print(f"compute ms/token = {comp['c0']:.1f} + {comp['c_read']:.3f}·demand reads + {comp['c_hit']:.3f}·hot hits; "
              f"{disk} disk peak {f:.2f} GB/s; Zipf skew {skew:.2f}; {f"guess accuracy {acc:.2f}; " if acc is not None else ""}extra {extra:.1f} ms/token\n")
        print("| Turn | Tokens | Cap | forward ms meas / replay | io wait ms meas / replay | tok/s meas / replay |")
        print("| --- | --- | --- | --- | --- | --- |")
        for i, t in enumerate(table):
            m, r = t["measured"], t["replay"]
            print(f"| {i} | {t['tokens']} | {t['cap']} | {m['forward_ms']:.0f} / {r['forward_ms']:.0f} | "
                  f"{m['io_wait_ms']:.0f} / {r['io_wait_ms']:.0f} | {m['tok_s']:.2f} / {r['tok_s']:.2f} |")
        print()
    if a.out:
        data = results[0] if len(results) == 1 else results
        Path(a.out).write_text(json.dumps(data, indent=1) + "\n")
        print(f"wrote {a.out}")


def bisect(fn, target, lo, hi, n=10):
    """v in [lo, hi] with fn(v) ≈ target, fn increasing."""
    for _ in range(n):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fn(mid) < target else (lo, mid)
    return (lo + hi) / 2


def precision(r):
    return r["prefetch_hits"] / max(r["prefetch_reads"], 1e-9)


def group_by(rows, key):
    g = {}
    for r in rows:
        g.setdefault(key(r), []).append(r)
    return g


def predict_quiet(p, a, tokens, warmup, seed=0):
    z = Zipf(p.layers, p.experts, p.k, p.skew, a.stick, seed)
    p.logw, p.warm, p.trace = z.popularity(), None, False
    return simulate(p, z, tokens, warmup, seed)


def load_calib(path, model, bits):
    data = json.loads(Path(path).read_text())
    for c in data if isinstance(data, list) else [data]:
        if c["model"] == model and c["bits"] == bits:
            return c
    sys.exit(f"{path}: no calibration for {model} {bits}-bit")


# ---------------------------------------------------------------- validate

# Known runs (README, docs/benchmarks.md, design-notes, known-issues).
KNOWN = [
    dict(name="Qwen3-Next 3-bit, 6 GiB, cross guess + prefetch 4", model="qnext", bits=3, hot=2387 + 183,
         prefetch=4, tok_s=6.23, mib=255, hits=0.77,
         note="design-notes median; reads and hits from its replay (159 prefetch + 35 demand per token)"),
    dict(name="Qwen3-Next 3-bit, 6 GiB, prefetch off", model="qnext", bits=3, hot=2387 + 183,
         prefetch=0, tok_s=4.77, mib=165, note="design-notes median (6.32 in another session); 126 demand reads"),
    dict(name="Qwen3-Next 3-bit, 9 GiB, prefetch off", model="qnext", bits=3, hot=4727 + 183,
         prefetch=0, tok_s=8.54, note="README cap table"),
    dict(name="Qwen3-Next 4-bit, 6 GiB, cross + prefetch 4", model="qnext", bits=4, hot=1743 + 132,
         prefetch=4, tok_s=4.44, note="design-notes median"),
    dict(name="Flash-Next 3-bit, 6 GiB, cross + prefetch 4", model="flash-next", bits=3, hot=762,
         prefetch=4, tok_s=1.55, mib=844, hits=0.58, note="README 1.55; chat log 844 MiB/tok, 58% hits"),
    dict(name="Flash-Next 4-bit, 6 GiB, cross + prefetch 4", model="flash-next", bits=4, hot=683,
         prefetch=4, tok_s=1.46, note="README / design-notes median"),
    dict(name="a3b 4-bit, 4 GiB, cross + prefetch 6, internal SSD", model="a3b", bits=4, hot=637 + 375,
         prefetch=6, pool=6, tok_s=10.2, mib=226, hits=0.64, note="benchmarks 2026-10-28, mean of 3 prompts"),
    dict(name="a3b 4-bit, 6 GiB, cross + prefetch 6, internal SSD", model="a3b", bits=4, hot=1851 + 375,
         prefetch=6, pool=6, tok_s=12.8, mib=123, hits=0.81, note="benchmarks 2026-10-28"),
]


def validate(a):
    """Predict each known run with the defaults; where the run's hit rate
    is known, again with the Zipf skew fitted to it, which separates the
    routing model's error from the timeline's."""
    print("| Run | Predicted tok/s | With its hit rate | Measured tok/s | Error (matched) | "
          "Pred MiB/tok | Meas MiB/tok | Pred hits | Meas hits | Pred io wait ms |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for run in KNOWN:
        a.model, a.bits, a.hot, a.prefetch = run["model"], run["bits"], run["hot"], run["prefetch"]
        a.guess_pool = run.get("pool", MAX_K)
        calib = None
        if a.calib_dir:
            f = Path(a.calib_dir) / f"sim_calib_{run['model']}{run['bits']}.json"
            if f.exists():
                calib = json.loads(f.read_text())
        p = build_params(a, calib)
        r = predict(p, a)
        first = r["tok_s"]
        err = f"{first / run['tok_s'] - 1:+.0%}"
        matched = "—"
        if "hits" in run:
            p.skew = bisect(lambda v: setattr(p, "skew", v) or predict_quiet(p, a, 100, 40)["hot_hit_rate"],
                            run["hits"], 0.2, 2.5)
            r = predict(p, a)
            matched = f"{r['tok_s']:.2f} (skew {p.skew:.2f})"
            err += f" ({r['tok_s'] / run['tok_s'] - 1:+.0%})"
        mib = f"{run['mib']}" if "mib" in run else "—"
        hits = f"{run['hits']:.0%}" if "hits" in run else "—"
        print(f"| {run['name']} | {first:.2f} | {matched} | {run['tok_s']:.2f} | "
              f"{err} | {r['disk_mib_per_tok']:.0f} | {mib} | {r['hot_hit_rate']:.0%} | {hits} | {r['io_wait_ms']:.0f} |")


# ---------------------------------------------------------------- main

def add_common(ap):
    ap.add_argument("--model", choices=sorted(PRESETS))
    ap.add_argument("--bits", type=int, default=4, choices=(3, 4))
    ap.add_argument("--expert-bytes", type=int, help="override the preset's expert size")
    ap.add_argument("--disk", choices=("internal", "external"), help="where the expert files are")
    ap.add_argument("--disk-internal", help="read speed curve 'MiB:GB/s,…' (one read at a time)")
    ap.add_argument("--disk-external", help="read speed curve 'MiB:GB/s,…'")
    ap.add_argument("--peak-internal", type=float, help="GB/s with reads in flight (default 4.4)")
    ap.add_argument("--peak-external", type=float, help="GB/s with reads in flight (default 2.6, or fitted)")
    ap.add_argument("--c0", type=float, help="compute ms per token outside reads (GPU + CPU)")
    ap.add_argument("--c-read", dest="c_read", type=float, help="CPU ms per demand read (on the critical path)")
    ap.add_argument("--c-hit", dest="c_hit", type=float, help="CPU ms per hot-tier hit (copy into staging)")
    ap.add_argument("--extra-ms", type=float, help="ms per token outside forward (sampling, streaming)")
    ap.add_argument("--alpha", type=float, default=0.5, help="share of a layer's compute before its router")
    ap.add_argument("--hot", type=int, help="hot-tier slots during decode (lent slots included)")
    ap.add_argument("--hot-gib", type=float, help="hot tier in GiB instead of slots")
    ap.add_argument("--decay", type=int, default=DECAY_EVERY, help="halve counters every N picks")
    ap.add_argument("--prefetch", type=int, default=0, help="experts read ahead per layer")
    ap.add_argument("--guess-acc", type=float,
                    help="share of the guess's top-k the router picks (Qwen3-Next cross guess: 0.85; "
                         "default: the calibration's or the preset's)")
    ap.add_argument("--guess-pool", type=int,
                    help="guess candidates ranked before hot ones are dropped (default and engine: the "
                         "prefetch width; builds from db49d01, 2026-11-07, to the fix: 16)")
    ap.add_argument("--skew", type=float, help="Zipf skew of the synthetic routing")
    ap.add_argument("--stick", type=float, default=0.0, help="nats added to the previous token's picks")
    ap.add_argument("--trace", nargs="+", help="STREAMMOE_ROUTING_TRACE files instead of Zipf routing")
    ap.add_argument("--warm-index", help="warm_experts/index.json: those experts read from the internal SSD")
    ap.add_argument("--warm-gib", type=float, help="warm tier budget: top experts of --profile (or the routing)")
    ap.add_argument("--profile", help="MFHP disk-read profile for --warm-gib")
    ap.add_argument("--tokens", type=int, default=200, help="decode tokens measured")
    ap.add_argument("--warmup", type=int, default=60, help="decode tokens before measuring")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("predict", help="simulate one setup")
    add_common(pp)
    pp.add_argument("--calib", help="calibration JSON from `calibrate`")
    pp.add_argument("--json", action="store_true")
    pc = sub.add_parser("calibrate", help="fit compute, disk factor and skew to chat server logs")
    add_common(pc)
    pc.add_argument("logs", nargs="+")
    pc.add_argument("--out", help="write the calibration JSON here")
    pv = sub.add_parser("validate", help="predict the known runs")
    add_common(pv)
    pv.add_argument("--calib-dir", help="use sim_calib_<model><bits>.json files from here")
    a = ap.parse_args()
    if a.cmd == "calibrate":
        a.bits = a.bits if a.model else None
        return calibrate(a)
    if a.cmd == "validate":
        return validate(a)
    if not a.model:
        sys.exit("--model is required")
    calib = load_calib(a.calib, a.model, a.bits) if a.calib else None
    p = build_params(a, calib)
    r = predict(p, a)
    if a.json:
        print(json.dumps(r, indent=1))
        return
    print(f"{a.model} {a.bits}-bit, {p.size / MIB:.2f} MiB experts on the {p.disk} SSD, hot tier {p.hot} slots "
          f"({p.hot * p.size / GIB:.2f} GiB), prefetch {p.prefetch}, skew {p.skew:.2f}, {r['tokens']} tokens")
    print(f"  {r['ms_per_token']:.1f} ms/token = {r['tok_s']:.2f} tok/s  (compute {r['compute_ms']:.1f}, "
          f"io wait {r['io_wait_ms']:.1f})")
    print(f"  disk {r['disk_mib_per_tok']:.0f} MiB/token (internal {r['disk_mib_internal']:.0f}, "
          f"external {r['disk_mib_external']:.0f}); demand {r['demand_reads']:.1f}, prefetch "
          f"{r['prefetch_reads']:.1f} reads ({r['prefetch_hits']:.1f} used); hot-tier hits {r['hot_hit_rate']:.1%}")


if __name__ == "__main__":
    main()
