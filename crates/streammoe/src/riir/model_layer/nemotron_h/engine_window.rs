//! Layer-major prefill ([`NhEngine::forward_window`]): a window of
//! several prefill chunks runs layer by layer, so each MoE layer reads
//! its experts once per window instead of once per chunk.
//!
//! The window's residual stream lives in `hw` (`[W, H]`); every layer
//! walks the window's chunks in order through the pass buffers (a
//! chunk's rows copied into `h`, run, copied back), so the Mamba conv /
//! scan state and the attention K / V carry from chunk to chunk inside
//! the layer. A MoE layer:
//!
//! 1. the router logits of every chunk (one command buffer), `ow` zeroed;
//! 2. while those run, the first group of experts is read: the experts
//!    are cut, by id, into groups of at most half the staging's slots
//!    of hot-tier misses (hot experts bound in place); the reads do not
//!    wait for the routing (a window of more than one chunk picks
//!    nearly every expert; an unpicked one is read for nothing);
//! 3. routed on the host (one wait), the window's buckets uploaded;
//! 4. group by group: the group's rows over the whole window gathered
//!    from `hw` and normed, each expert's rows run as one GEMM (in
//!    pieces of at most a chunk's rows), scattered into `ow`; group
//!    `g + 1` is read into the other half of the staging while the GPU
//!    runs group `g`;
//! 5. the shared expert per chunk, `h += ow + shared`.
//!
//! Same chunks and the same order of every sum (each token's expert
//! terms in ascending expert id, then the shared expert, then the
//! residual) as chunk by chunk, and the GEMM (`qmm_t`, 32-row tiles)
//! gives a row the same result whatever the other rows: the result is
//! bit-identical to [`NhEngine::forward_chunk`] over the same chunks.

use rayon::prelude::*;

use super::*;

/// Command-buffer bookkeeping of one window: which commits used which
/// half of the staging, and how far the queue is known complete.
struct Pipe {
    /// Commits so far (their sequence numbers are `0 .. commits`).
    commits: u64,
    /// Every commit below this has completed.
    done: u64,
    /// The last commit that read each staging half.
    half_use: [Option<u64>; 2],
    /// The half the next group's experts go to.
    next: usize,
}

impl<B: NhExec> NhEngine<B> {
    fn w_commit(&self, b: &B, steps: &mut Vec<Step>, label: &'static str, p: &mut Pipe) -> Result<()> {
        if steps.is_empty() {
            return Ok(());
        }
        let r = run_steps_nowait(b, &self.fam, steps, label);
        steps.clear();
        r?;
        p.commits += 1;
        Ok(())
    }

    /// Wait until commit `seq` has completed.
    fn w_wait(&self, b: &B, seq: u64, p: &mut Pipe) -> Result<()> {
        if seq < p.done {
            return Ok(());
        }
        b.wait_pending((p.commits - (seq + 1)) as usize)?;
        p.done = seq + 1;
        Ok(())
    }

    fn w_wait_all(&self, b: &B, p: &mut Pipe) -> Result<()> {
        b.wait_pending(0)?;
        p.done = p.commits;
        Ok(())
    }

    /// `h` ← rows `s .. s + m` of `hw`, then `normed` = rms_norm(h) · w_l.
    fn w_load(&self, wb: &WinBufs, l: usize, s: usize, m: usize, steps: &mut Vec<Step>) {
        let hd = self.cfg.hidden;
        let bu = &self.bufs;
        steps.push(Step::F(FamOp::Copy { dst: bu.h, dst_off: 0, src: wb.hw, src_off: (s * hd) as u32, n: (m * hd) as u32 }));
        steps.push(Step::G(Op::RmsNormBf16NTokens {
            label: "nh.norm",
            x: t(bu.h),
            weight_off: self.w.layers[l].norm,
            out: t(bu.normed),
            dim: hd as u32,
            n_tokens: m as u32,
            eps: self.cfg.eps,
        }));
    }

    /// Rows `s .. s + m` of `hw` ← `h`.
    fn w_store(&self, wb: &WinBufs, s: usize, m: usize, steps: &mut Vec<Step>) {
        let hd = self.cfg.hidden;
        steps.push(Step::F(FamOp::Copy { dst: wb.hw, dst_off: (s * hd) as u32, src: self.bufs.h, src_off: 0, n: (m * hd) as u32 }));
    }

    /// One pass of `tokens` (more than one chunk, at most the window)
    /// layer by layer; the last token's logits into `logits` when given.
    pub(super) fn forward_window(
        &mut self,
        b: &mut B,
        wf: &WeightFile,
        experts: &ExpertFiles,
        io_pool: &rayon::ThreadPool,
        tokens: &[i32],
        logits: Option<&mut [f32]>,
    ) -> Result<()> {
        let n = tokens.len();
        let wb = self.win.ok_or_else(|| NhEngineError::Other("no layer-major window buffers".into()))?;
        if n > self.window {
            return Err(NhEngineError::Other(format!("window of {n} tokens, buffers hold {}", self.window)));
        }
        if self.pos + n > self.n_ctx {
            return Err(NhEngineError::Other(format!("context full ({} tokens)", self.n_ctx)));
        }
        tmark("nh.window");
        if std::mem::take(&mut self.rewind_pending) {
            self.kv_written_from(self.pos);
        }
        // The last pass ended waiting on the queue. One epoch for the
        // whole window: every hot slot bound in it stays pinned.
        experts.begin_epoch();
        let hot = experts.hot_tier();
        if let Some(h) = hot {
            // Picks arrive layer by layer for the whole window.
            h.hold_decay();
        }
        let base = self.pos;
        let r = self.window_layers(b, wf, experts, io_pool, tokens, logits, wb);
        if let Some(h) = hot {
            h.release_decay();
        }
        if r.is_err() {
            // Leave nothing in flight; the position stays where it was
            // (the state is partly advanced: reset or restore to use it).
            let _ = b.wait_pending(0);
            self.pos = base;
            return r;
        }
        self.pos = base + n;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn window_layers(
        &mut self,
        b: &mut B,
        wf: &WeightFile,
        experts: &ExpertFiles,
        io_pool: &rayon::ThreadPool,
        tokens: &[i32],
        logits: Option<&mut [f32]>,
        wb: WinBufs,
    ) -> Result<()> {
        let n = tokens.len();
        let c = self.cfg.clone();
        let hd = c.hidden;
        let cs = self.chunk;
        let chunks: Vec<(usize, usize)> = (0..n).step_by(cs).map(|s| (s, cs.min(n - s))).collect();
        // Embeddings straight into `hw` (nothing in flight).
        let mut emb = vec![0.0f32; cs * hd];
        for &(s, m) in &chunks {
            for (&tok, row) in tokens[s..s + m].iter().zip(emb.chunks_mut(hd)) {
                embed_lookup(wf, tok, row).map_err(|e| NhEngineError::Other(format!("embedding: {e}")))?;
            }
            b.pool_mut()
                .upload_at(wb.hw, s * hd * 4, bytemuck::cast_slice(&emb[..m * hd]))
                .map_err(|e| NhEngineError::Other(format!("upload: {e}")))?;
        }
        drop(emb);
        let base = self.pos;
        let mut p = Pipe { commits: 0, done: 0, half_use: [None; 2], next: 0 };
        let mut steps = Vec::new();
        for l in 0..c.layers.len() {
            match &self.w.layers[l].mixer {
                Mixer::Moe(_) => self.moe_window(b, l, &chunks, &wb, experts, io_pool, &mut steps, &mut p)?,
                Mixer::Mamba(m) => {
                    for &(s, mm) in &chunks {
                        self.w_load(&wb, l, s, mm, &mut steps);
                        self.mamba_steps(m, l, mm as u32, &mut steps);
                        self.w_store(&wb, s, mm, &mut steps);
                    }
                    self.w_commit(b, &mut steps, "nh.w.mamba", &mut p)?;
                }
                Mixer::Attn(_) => {
                    for &(s, mm) in &chunks {
                        // `attn_steps` appends K / V at `self.pos`.
                        self.pos = base + s;
                        let Mixer::Attn(a) = &self.w.layers[l].mixer else { unreachable!() };
                        self.w_load(&wb, l, s, mm, &mut steps);
                        self.attn_steps(a, l, mm as u32, &mut steps);
                        self.w_store(&wb, s, mm, &mut steps);
                    }
                    self.pos = base;
                    self.w_commit(b, &mut steps, "nh.w.attn", &mut p)?;
                }
            }
        }
        if logits.is_some() {
            let bu = &self.bufs;
            steps.push(Step::F(FamOp::Copy { dst: bu.h, dst_off: 0, src: wb.hw, src_off: ((n - 1) * hd) as u32, n: hd as u32 }));
            steps.push(Step::G(Op::RmsNormBf16NTokens {
                label: "nh.norm_f",
                x: t(bu.h),
                weight_off: self.w.final_norm,
                out: t(bu.normed),
                dim: hd as u32,
                n_tokens: 1,
                eps: c.eps,
            }));
            steps.push(matvec("nh.lm_head", self.w.lm_head, bu.normed, bu.logits, hd, c.vocab, 1));
        }
        self.w_commit(b, &mut steps, "nh.w.tail", &mut p)?;
        self.w_wait_all(b, &mut p)?;
        if let Some(out) = logits {
            let v = download(b, self.bufs.logits, c.vocab)?;
            out.copy_from_slice(&v);
        }
        Ok(())
    }

    /// Read the hot-tier misses `ids` (by group order: miss `j` to slot
    /// `j` of the half) of layer `l` into staging half `half`, once the
    /// GPU work that last read that half has completed.
    #[allow(clippy::too_many_arguments)]
    fn w_read(
        &self,
        b: &mut B,
        l: usize,
        ids: &[Option<usize>],
        half: usize,
        half_slots: usize,
        experts: &ExpertFiles,
        io_pool: &rayon::ThreadPool,
        p: &mut Pipe,
    ) -> Result<()> {
        if ids.iter().all(Option::is_none) {
            return Ok(());
        }
        if let Some(seq) = p.half_use[half] {
            self.w_wait(b, seq, p)?;
        }
        let es = self.expert_size;
        let disk = B::BINDS_EXT && experts.hot_tier().is_some();
        let at = half * half_slots * es;
        tmark("io_start");
        let read = b
            .pool_mut()
            .with_bytes_mut(self.bufs.staging, |s: &mut [u8]| -> std::result::Result<(), ExpertIoError> {
                io_pool.install(|| {
                    s[at..at + ids.len() * es].par_chunks_mut(es).zip(ids.par_iter()).try_for_each(|(dst, e)| match *e {
                        None => Ok(()),
                        // Looked up already: a miss.
                        Some(e) if disk => experts.read_expert_disk_as(ReadKind::Prefill, l, e, dst),
                        Some(e) => experts.read_expert_as(ReadKind::Prefill, l, e, dst),
                    })
                })
            })
            .map_err(|e| NhEngineError::Other(format!("staging: {e}")))?;
        read?;
        tmark("io_end");
        Ok(())
    }

    /// The MoE block of layer `l` over the window's `chunks` (see the
    /// module docs).
    #[allow(clippy::too_many_arguments)]
    fn moe_window(
        &mut self,
        b: &mut B,
        l: usize,
        chunks: &[(usize, usize)],
        wb: &WinBufs,
        experts: &ExpertFiles,
        io_pool: &rayon::ThreadPool,
        steps: &mut Vec<Step>,
        p: &mut Pipe,
    ) -> Result<()> {
        let c = self.cfg.clone();
        let (h, k, ne, si) = (c.hidden, c.top_k, c.num_experts, c.shared_intermediate);
        let n: usize = chunks.iter().map(|&(_, m)| m).sum();
        let Mixer::Moe(mw) = &self.w.layers[l].mixer else { unreachable!("layer {l} is MoE") };
        let (router, bias, s_up_w, s_down_w) = (mw.router, mw.bias.clone(), mw.up, mw.down);
        // 1. Router logits of every chunk; `ow` zeroed.
        steps.push(Step::G(Op::ZeroBuffer { label: "nh.w.out_zero", buf: t(wb.ow), n_bytes: (n * h * 4) as u32 }));
        for &(s, m) in chunks {
            self.w_load(wb, l, s, m, steps);
            steps.push(Step::G(Op::MatvecNTokens {
                label: "nh.moe.router",
                weight: router,
                input: t(self.bufs.normed),
                input_off: 0,
                output: t(wb.rw),
                output_off: (s * ne * 4) as u64,
                in_dim: h as u32,
                out_dim: ne as u32,
                n_tokens: m as u32,
            }));
        }
        self.w_commit(b, steps, "nh.w.moe.router", p)?;
        // 2. Groups of experts by id, at most `half` misses each; the
        // first group's reads run with the router.
        let halves = if self.slots >= 2 { 2 } else { 1 };
        let half = self.slots / halves;
        let hot = if B::BINDS_EXT { experts.hot_tier() } else { None };
        let mut hot_at: Vec<Option<(u32, u64)>> = vec![None; ne];
        if let Some(hot) = hot {
            for (e, at) in hot_at.iter_mut().enumerate() {
                if let Some((buf, off)) = hot.lookup(l, e) {
                    *at = Some((b.fam_ext(&self.fam, buf), off));
                }
            }
        }
        // `groups[g]`: expert id range; `slot[e]`: its slot in its
        // group's half (misses only).
        let mut groups: Vec<std::ops::Range<usize>> = Vec::new();
        let mut slot = vec![usize::MAX; ne];
        let (mut start, mut miss) = (0, 0);
        for e in 0..ne {
            if hot_at[e].is_none() {
                if miss == half {
                    groups.push(start..e);
                    (start, miss) = (e, 0);
                }
                slot[e] = miss;
                miss += 1;
            }
        }
        groups.push(start..ne);
        let misses = |g: &std::ops::Range<usize>, picked: Option<&[u32]>| -> Vec<Option<usize>> {
            g.clone()
                .filter(|&e| hot_at[e].is_none())
                .map(|e| picked.map_or(true, |pk| pk[e] > 0).then_some(e))
                .collect()
        };
        let h0 = p.next;
        self.w_read(b, l, &misses(&groups[0], None), h0, half, experts, io_pool, p)?;
        // 3. Route on the host; the window's buckets (rows by expert,
        // then by token) uploaded once.
        self.w_wait_all(b, p)?;
        let logits = download(b, wb.rw, n * ne)?;
        let (mut idx, mut wts) = (vec![0i32; n * k], vec![0.0f32; n * k]);
        route_sigmoid(&logits, &bias, n, k, c.routed_scaling, &mut idx, &mut wts);
        drop(logits);
        let bk = build_expert_buckets(&idx, &wts, n, k, ne);
        drop((idx, wts));
        let nb = bk.expert_ids.len();
        let total = bk.offsets[nb] as usize;
        {
            let pool = b.pool_mut();
            pool.upload_at(wb.tok, 0, bytemuck::cast_slice(&bk.token_idx[..total]))
                .and_then(|_| pool.upload_at(wb.wts, 0, bytemuck::cast_slice(&bk.weights[..total])))
                .map_err(|e| NhEngineError::Other(format!("upload: {e}")))?;
        }
        let mut picked = vec![0u32; ne];
        for (bi, &e) in bk.expert_ids.iter().enumerate() {
            let cnt = bk.offsets[bi + 1] - bk.offsets[bi];
            picked[e as usize] = cnt;
            experts.record_pick(l, e as usize, cnt);
            if hot_at[e as usize].is_some() {
                experts.counters().record_prefill_hot(l, 1);
            }
        }
        // 4. Group by group; group g + 1 read while group g runs. A
        // group's rows go through the pass buffers in pieces of at most
        // a chunk's rows: gathered from `hw`, normed (per row, as the
        // chunk's `normed` rows), each expert's rows as one GEMM (an
        // expert cut by a piece's end runs in two), scattered into `ow`.
        let es = self.expert_size;
        let cap = (self.max_chunk * k) as u32;
        let mut cur = h0;
        for (gi, g) in groups.iter().enumerate() {
            if gi > 0 {
                cur = p.next;
                self.w_read(b, l, &misses(g, Some(&picked)), cur, half, experts, io_pool, p)?;
            }
            let bu = &self.bufs;
            let ids = &bk.expert_ids;
            let b0 = ids.partition_point(|&e| (e as usize) < g.start);
            let b1 = ids.partition_point(|&e| (e as usize) < g.end);
            let (r0, r1) = (bk.offsets[b0], bk.offsets[b1]);
            let mut bi = b0;
            let mut p0 = r0;
            while p0 < r1 {
                let p1 = (p0 + cap).min(r1);
                let rows = p1 - p0;
                steps.push(Step::F(FamOp::GatherRowsAt { src: wb.hw, idx: wb.tok, idx_off: p0, dst: bu.b_out, width: h as u32, n_rows: rows }));
                steps.push(Step::G(Op::RmsNormBf16NTokens {
                    label: "nh.norm",
                    x: t(bu.b_out),
                    weight_off: self.w.layers[l].norm,
                    out: t(bu.b_in),
                    dim: h as u32,
                    n_tokens: rows,
                    eps: c.eps,
                }));
                // The buckets this piece holds, their rows relative to p0
                // (`bi` is the first bucket ending past p0).
                while bi < b1 && bk.offsets[bi] < p1 {
                    let e = ids[bi] as usize;
                    let rel = [bk.offsets[bi].max(p0) - p0, bk.offsets[bi + 1].min(p1) - p0];
                    let (src, off) = match hot_at[e] {
                        Some((x, off)) => (ExpertSrc::Ext(x), off),
                        None => (ExpertSrc::Pool(bu.staging), ((cur * half + slot[e]) * es) as u64),
                    };
                    self.expert_steps(&rel, 0, src, off, steps);
                    if bk.offsets[bi + 1] > p1 {
                        break; // cut: its rest opens the next piece
                    }
                    bi += 1;
                }
                steps.push(Step::F(FamOp::ScatterAddAt {
                    src: bu.b_out,
                    idx: wb.tok,
                    wts: wb.wts,
                    idx_off: p0,
                    dst: wb.ow,
                    dst_row: 0,
                    width: h as u32,
                    n_rows: rows,
                }));
                p0 = p1;
            }
            self.w_commit(b, steps, "nh.w.moe.experts", p)?;
            p.half_use[cur] = Some(p.commits.saturating_sub(1));
            p.next = (cur + 1) % halves;
        }
        // 5. Shared expert; h += ow + shared.
        let bu = &self.bufs;
        for &(s, m) in chunks {
            let (nt, nh) = (m as u32, (m * h) as u32);
            self.w_load(wb, l, s, m, steps);
            steps.push(matvec("nh.moe.shared_up", s_up_w, bu.normed, bu.s_up, h, si, nt));
            steps.push(Step::F(FamOp::Relu2 { v: bu.s_up, off: 0, n: nt * si as u32 }));
            steps.push(matvec("nh.moe.shared_down", s_down_w, bu.s_up, bu.s_down, si, h, nt));
            steps.push(Step::F(FamOp::Copy { dst: bu.out_sum, dst_off: 0, src: wb.ow, src_off: (s * h) as u32, n: nh }));
            steps.push(Step::F(FamOp::Add { dst: bu.out_sum, src: bu.s_down, n: nh }));
            steps.push(Step::F(FamOp::Add { dst: bu.h, src: bu.out_sum, n: nh }));
            self.w_store(wb, s, m, steps);
        }
        self.w_commit(b, steps, "nh.w.moe.shared", p)?;
        Ok(())
    }
}
