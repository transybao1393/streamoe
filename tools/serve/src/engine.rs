//! The engine thread: owns the `Ctx`, keeps `--parallel` request slots
//! (each its own KV cache and linear-attention state), and runs the
//! requests HTTP threads send it over a channel.
//!
//! Scheduling, as in `tools/chat`'s `--max-chats` loop: between decode
//! steps the thread takes new requests (FIFO) onto idle slots and
//! prefills them (the running ones pause meanwhile), then decodes one
//! token of every running request in one `Ctx::eval_requests` pass.
//! Each answer is token for token what it would be alone. A request
//! that finds every slot busy waits in the queue; one whose client went
//! away is dropped from the queue, or stops decoding and frees its slot.
//!
//! Prompt cache: a slot keeps its tokens after a request ends. A new
//! request goes to the idle slot whose cached tokens are the longest
//! prefix of its prompt, and only the rest is prefilled. The
//! linear-attention recurrence cannot be cut back to an earlier
//! position (docs/known-issues.md), so a slot is reused only when all
//! its tokens match; otherwise it starts over from 0. With `-np 1` the
//! slot also keeps a checkpoint at the end of its last prompt
//! (`Ctx::checkpoint_pos`, one buffer planned under the cap) with that
//! prompt's last logits: a request that repeats the prompt, or extends
//! it but not the answer (a regenerated answer, a reply to a thinking
//! answer whose reasoning the client dropped), restores it instead of
//! prefilling from 0. With `--prefix-checkpoint` (default for
//! Nemotron-H, whose checkpoints hold no K / V rows) a second one sits
//! at `reuse::prefix_point`, 64–320 tokens before the prompt's end on a
//! 256-token boundary: a prompt that differs from the last one only in
//! its tail (a new question after the same long document, an edited
//! last message) restores it and prefills the tail only.
//!
//! With `--checkpoint-every N` (default 4096 for Nemotron-H) a long
//! prefill also checkpoints every `reuse::interval_plan` stride tokens, as
//! many as the plan holds under the cap: a prompt edited anywhere
//! restores the latest checkpoint at or before its first changed token
//! (restoring drops the ones past it: the prefill overwrites their K /
//! V rows). With `--cache-dir` the slot's state at the prefix point is
//! also saved to disk (`streammoe_chat_core::cache`) and a later request (also
//! after a restart) starting with those tokens loads it instead of
//! prefilling them. The planning (which slot, how much it reuses, where
//! to checkpoint, which checkpoint to drop) is `streammoe_chat_core::reuse`;
//! this file runs it on the `Ctx`.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use streammoe::{Ctx, ExpertIoStats, ReqId, StageInput, StageOutput};

use streammoe_chat_core::cache::DiskCache;
use streammoe_chat_core::constrain::Constraint;
use streammoe_chat_core::lookup::{Drafter, Guard, argmax};
use streammoe_chat_core::reuse::{CACHE_MIN, Ckpts, DISK_MARGIN, Reuse, SlotView, choose_slot, prefix_point, split_points,
                                 victim};
use streammoe_chat_core::sampler::{self, Params, Rng};
use streammoe_chat_core::stop::{self, Scan};
use streammoe_chat_core::tok::Tok;

use crate::api::{ApiError, Timings};
use crate::status::{Hot, Io, SlotStatus, Status};

/// What the engine tells a request's HTTP thread.
pub enum Event {
    /// The next piece of the answer's text.
    Text(String),
    /// The answer ended: `stop` (end of answer or a stop string) or
    /// `length` (`max_tokens` or the context).
    Done { finish: &'static str, timings: Timings },
    Error(ApiError),
}

/// A request, tokenized and validated by its HTTP thread.
pub struct Job {
    pub prompt: Vec<i32>,
    pub params: Params,
    /// At most `n_ctx - prompt.len()`.
    pub max_tokens: usize,
    pub stop: Vec<String>,
    /// `response_format`: the answer's grammar state (`None`: free text).
    pub constraint: Option<Constraint>,
    pub events: mpsc::Sender<Event>,
    /// Set by the HTTP thread when its client goes away.
    pub cancel: Arc<AtomicBool>,
}

struct Slot {
    req: ReqId,
    /// Tokens evaluated into the slot's KV cache.
    history: Vec<i32>,
    /// `-np 1`: the checkpoints' positions and, at a prompt's end, the
    /// logits after it, oldest first.
    ckpts: Vec<(usize, Option<Vec<f32>>)>,
    busy: bool,
    used: u64,
    last: Option<Timings>,
}

/// A request from its prefill to its end.
struct Active {
    k: usize,
    job: Job,
    logits: Vec<f32>,
    generated: Vec<i32>,
    counts: HashMap<i32, u32>,
    /// Bytes of the decoded answer already sent.
    sent: usize,
    rng: Rng,
    /// Set once the answer ended; `next_token` then returns `None`.
    finish: Option<&'static str>,
    /// The answer ended at a stop string (its text is cut there).
    cut: bool,
    n_cached: usize,
    prefill_ms: f64,
    t1: Instant,
    st_pre: ExpertIoStats,
    spec: Option<Drafter>,
    constraint: Option<Constraint>,
}

pub struct Engine {
    pub ctx: Ctx,
    tok: Arc<Tok>,
    slots: Vec<Slot>,
    /// `-np 1`: checkpoint each prompt (`max_checkpoints` 1).
    ckpt_on: bool,
    /// `-np 1`: also checkpoint at [`prefix_point`] (`max_checkpoints` 2).
    prefix_on: bool,
    /// `-np 1`: interval checkpoints' stride (0: none).
    stride: usize,
    /// Checkpoints the context holds (`max_checkpoints`).
    max_ckpts: usize,
    /// `--cache-dir` (`-np 1`).
    cache: Option<DiskCache>,
    /// `--spec`: speculative decoding for plain greedy requests.
    spec: Option<Guard>,
    status: Arc<Mutex<Status>>,
    tick: u64,
    vocab: usize,
    io_at: Instant,
    multi: Vec<f32>,
    spec_rows: Vec<f32>,
}

impl Engine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(ctx: Ctx, tok: Arc<Tok>, parallel: usize, ckpts: Ckpts, cache: Option<DiskCache>,
               spec: Option<Guard>, status: Arc<Mutex<Status>>) -> Self {
        let Ckpts { end: ckpt_on, prefix: prefix_on, interval, stride } = ckpts;
        let vocab = ctx.n_vocab();
        let slots = (0..parallel).map(|i| Slot {
            req: ReqId(i as u64), history: Vec::new(), ckpts: Vec::new(), busy: false, used: 0, last: None,
        }).collect();
        let prefix_on = ckpt_on && prefix_on;
        let stride = if ckpt_on && interval > 0 { stride } else { 0 };
        let max_ckpts = ckpt_on as usize + prefix_on as usize + if stride > 0 { interval } else { 0 };
        let cache = cache.filter(|_| parallel == 1);
        let mut e = Self { ctx, tok, slots, ckpt_on, prefix_on, stride, max_ckpts, cache, spec, status, tick: 0, vocab,
                           io_at: Instant::now(), multi: vec![0.0; parallel * vocab], spec_rows: Vec::new() };
        e.publish(0, true);
        e
    }

    /// Serve jobs until every sender is gone.
    pub fn run(&mut self, rx: mpsc::Receiver<Job>) {
        let mut queue: VecDeque<Job> = VecDeque::new();
        let mut active: Vec<Active> = Vec::new();
        loop {
            if active.is_empty() && queue.is_empty() {
                match rx.recv() {
                    Ok(j) => queue.push_back(j),
                    Err(_) => return,
                }
            }
            queue.extend(rx.try_iter());
            queue.retain(|j| {
                let gone = j.cancel.load(Ordering::Relaxed);
                if gone {
                    eprintln!("[serve] a queued request's client went away");
                }
                !gone
            });
            while !queue.is_empty() && self.slots.iter().any(|s| !s.busy) {
                let j = queue.pop_front().expect("not empty");
                if let Some(a) = self.admit(j) {
                    active.push(a);
                }
                self.publish(queue.len(), false);
            }
            self.publish(queue.len(), false);
            if !active.is_empty() {
                self.step(&mut active);
            }
        }
    }

    fn view(&self) -> Vec<SlotView<'_>> {
        self.slots.iter().map(|s| SlotView {
            busy: s.busy, history: &s.history, ckpts: s.ckpts.iter().map(|c| (c.0, c.1.is_some())).collect(),
            used: s.used,
        }).collect()
    }

    /// Empty slot `k`. The default request clears; another request
    /// gives its slot back and takes it again, which resets it (nothing
    /// is allocated). Either way its checkpoint goes.
    fn reset(&mut self, k: usize) {
        let s = &mut self.slots[k];
        if s.req == ReqId::DEFAULT {
            self.ctx.memory_clear();
        } else {
            self.ctx.drop_request(s.req);
            self.ctx.admit_request(s.req).expect("re-admit a just released slot");
        }
        s.history.clear();
        s.ckpts.clear();
    }

    /// Checkpoint slot 0 at its current end, with `logits` (the row
    /// after it) at a prompt's end. A full slot first drops its
    /// [`victim`], in the context too.
    fn checkpoint(&mut self, logits: Option<&[f32]>) {
        let max = self.max_ckpts;
        let n = self.slots[0].history.len();
        let s = &mut self.slots[0];
        s.ckpts.retain(|c| c.0 != n);
        if s.ckpts.len() >= max {
            let at: Vec<usize> = s.ckpts.iter().map(|c| c.0).collect();
            if let Some(i) = victim(&at, self.stride) {
                self.ctx.forget_pos(s.ckpts.remove(i).0 as i32);
            }
        }
        match self.ctx.checkpoint_pos(n as i32) {
            Ok(()) => {
                if s.ckpts.len() >= max {
                    s.ckpts.remove(0);
                }
                s.ckpts.push((n, logits.map(<[f32]>::to_vec)));
            }
            Err(e) => {
                eprintln!("[serve] checkpoint at {n} failed: {e}");
                self.ctx.forget_pos(n as i32);
            }
        }
    }

    /// Evaluate `toks` at slot `k`'s next positions.
    fn eval(&mut self, k: usize, toks: &[i32], out: StageOutput<'_>) -> Result<(), streammoe::Error> {
        let s = &mut self.slots[k];
        let start = s.history.len();
        if s.req != ReqId::DEFAULT {
            // One token is `eval_token`'s path, several `eval_prompt`'s.
            self.ctx.eval_request(s.req, StageInput::Tokens(toks), start, out)?;
        } else {
            match out {
                StageOutput::Logits(l) if toks.len() == 1 => self.ctx.eval_token(toks[0], start, 0, l)?,
                StageOutput::Logits(l) => self.ctx.eval_prompt(toks, start, 0, l)?,
                o => self.ctx.eval_stage(StageInput::Tokens(toks), start, o)?,
            }
        }
        s.history.extend(toks);
        Ok(())
    }

    /// Put `job` on a slot and prefill what the slot does not hold.
    /// `None` if it ended there (its client was told why).
    fn admit(&mut self, mut job: Job) -> Option<Active> {
        let (k, reuse) = choose_slot(&self.view(), &job.prompt).expect("an idle slot");
        let mut logits = vec![0f32; self.vocab];
        let mut disk_ms = None;
        let n_cached = match self.disk_load(k, &job.prompt, reuse.len()) {
            Some((n, ms)) => {
                disk_ms = Some(ms);
                n
            }
            None => match reuse {
            Reuse::Whole(n) => n,
            Reuse::Ckpt(p) => match self.ctx.restore_to(p as i32) {
                Ok(()) => {
                    let s = &mut self.slots[k];
                    s.history.truncate(p);
                    // The context dropped the ones past `p`.
                    s.ckpts.retain(|c| c.0 <= p);
                    if job.prompt.len() == p {
                        let c = s.ckpts.iter().find(|c| c.0 == p).expect("checkpoint");
                        logits.copy_from_slice(c.1.as_ref().expect("reuse_of: logits kept"));
                    }
                    p
                }
                Err(e) => {
                    eprintln!("[serve] slot {k}: restoring the checkpoint at {p} failed ({e}); prefilling from 0");
                    self.reset(k);
                    0
                }
            },
            Reuse::Fresh => {
                if !self.slots[k].history.is_empty() || !self.slots[k].ckpts.is_empty() {
                    self.reset(k);
                }
                0
            }
        }};
        self.tick += 1;
        self.slots[k].busy = true;
        self.slots[k].used = self.tick;
        let st_pre = self.ctx.expert_io_stats();
        let t0 = Instant::now();
        let n = job.prompt.len();
        if n > n_cached {
            // Up to each interval checkpoint, the prefix checkpoint and
            // the disk save point, then the rest.
            let ckpt_here = self.ckpt_on && k == 0;
            let b = prefix_point(n);
            let pre = b.filter(|_| self.prefix_on && k == 0);
            let save = b.filter(|&b| self.cache.is_some() && k == 0 && b >= CACHE_MIN);
            let stride = if k == 0 { self.stride } else { 0 };
            let mut a = n_cached;
            for z in split_points(n_cached, n, stride, &[pre, save]) {
                let piece = job.prompt[a..z].to_vec();
                a = z;
                if let Err(e) = self.eval(k, &piece, StageOutput::Logits(&mut logits)) {
                    self.reset(k);
                    self.slots[k].busy = false;
                    let _ = job.events.send(Event::Error(ApiError::new(500, "server_error",
                        format!("prefill failed: {e} (slot reset)"))));
                    return None;
                }
                if ckpt_here && (z == n || Some(z) == pre || (stride > 0 && z % stride == 0)) {
                    self.checkpoint((z == n).then_some(&logits[..]));
                }
                if Some(z) == save {
                    self.disk_save(z);
                }
            }
        }
        let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
        let how = match (disk_ms, reuse) {
            (Some(ms), _) => format!("disk, loaded in {ms:.0} ms"),
            (None, Reuse::Fresh) => "new".into(),
            (None, Reuse::Whole(_)) => "cache".into(),
            (None, Reuse::Ckpt(_)) => "checkpoint".into(),
        };
        eprintln!("[serve] slot {k}: prompt {n} tok, {n_cached} reused ({how}), {} prefilled in {prefill_ms:.0} ms",
                  n - n_cached);
        // A constrained answer is not drafted: a draft is checked
        // against the plain argmax, not the masked one.
        let constraint = job.constraint.take();
        let spec = match self.spec {
            Some(g) if job.params.is_plain_greedy() && self.slots.len() == 1 && constraint.is_none() => {
                Some(Drafter::new(3, Some(g)))
            }
            _ => None,
        };
        let rng = job.params.seed.map_or_else(Rng::from_time, Rng::seeded);
        Some(Active {
            k, job, logits, generated: Vec::new(), counts: HashMap::new(), sent: 0, rng, finish: None, cut: false,
            n_cached, prefill_ms, t1: Instant::now(), st_pre, spec, constraint,
        })
    }

    /// `--cache-dir`: load the longest saved prefix of `prompt` onto
    /// slot `k` (0) if it beats the `have` tokens the slot can reuse by
    /// more than [`DISK_MARGIN`]; its length and the load time. A load
    /// that fails leaves the slot empty.
    fn disk_load(&mut self, k: usize, prompt: &[i32], have: usize) -> Option<(usize, f64)> {
        let cache = self.cache.as_mut().filter(|_| k == 0)?;
        let hit = cache.lookup(prompt).filter(|h| h.n > have + DISK_MARGIN)?;
        let t = Instant::now();
        let ctx = &mut self.ctx;
        let r = cache.load(hit, |r, len| ctx.state_read(r, len));
        let s = &mut self.slots[k];
        s.history.clear();
        s.ckpts.clear();
        if let Err(e) = r {
            eprintln!("[serve] cache: loading {} tokens failed ({e}); prefilling", hit.n);
            self.reset(k);
            return None;
        }
        let ms = t.elapsed().as_secs_f64() * 1e3;
        s.history.extend_from_slice(&prompt[..hit.n]);
        if self.ckpt_on {
            self.checkpoint(None);
        }
        Some((hit.n, ms))
    }

    /// `--cache-dir`: save slot 0's state (its first `n` tokens).
    fn disk_save(&mut self, n: usize) {
        let Some(cache) = self.cache.as_mut() else { return };
        let toks = &self.slots[0].history[..n];
        let t = Instant::now();
        let len = self.ctx.state_size() as u64;
        let ctx = &mut self.ctx;
        match cache.save(toks, len, |w| ctx.state_write(w)) {
            Ok(true) => eprintln!("[serve] cache: saved {n} tokens ({:.0} MiB) in {:.0} ms; {} files, {:.2} GiB",
                                  len as f64 / (1u64 << 20) as f64, t.elapsed().as_secs_f64() * 1e3, cache.len(),
                                  cache.total_bytes() as f64 / (1u64 << 30) as f64),
            Ok(false) => {}
            Err(e) => eprintln!("[serve] cache: saving {n} tokens failed: {e}"),
        }
    }

    fn send(&self, a: &mut Active, ev: Event) {
        if a.job.events.send(ev).is_err() {
            a.job.cancel.store(true, Ordering::Relaxed);
        }
    }

    /// The request's next token from its logits, its text streamed to
    /// the client; `None` once the answer ended (end of answer, a stop
    /// string, `max_tokens`, or the client went away). The token must
    /// then be evaluated.
    fn next_token(&mut self, a: &mut Active) -> Option<i32> {
        if a.finish.is_some() {
            return None;
        }
        if a.job.cancel.load(Ordering::Relaxed) {
            a.finish = Some("cancelled");
            return None;
        }
        if a.generated.len() >= a.job.max_tokens {
            a.finish = Some("length");
            return None;
        }
        if let Some(c) = &mut a.constraint {
            c.apply(&mut a.logits);
        }
        let tok = sampler::sample(&mut a.logits, &a.job.params, &a.counts, &mut a.rng);
        if tok == self.tok.im_end || tok == self.tok.eos {
            a.finish = Some("stop");
            return None;
        }
        if let Some(c) = &mut a.constraint {
            if let Err(e) = c.accept(tok) {
                // Cannot happen: the mask allowed it.
                eprintln!("[serve] slot {}: {e}; answer ended", a.k);
                a.finish = Some("stop");
                return None;
            }
        }
        a.generated.push(tok);
        *a.counts.entry(tok).or_insert(0) += 1;
        let text = self.tok.decode(&a.generated).unwrap_or_default();
        match stop::scan(&text, a.sent, &a.job.stop) {
            Scan::Stop(at) => {
                if at > a.sent {
                    let piece = text[a.sent..at].to_string();
                    self.send(a, Event::Text(piece));
                }
                a.sent = at;
                a.cut = true;
                a.finish = Some("stop");
                None
            }
            Scan::Emit(end) => {
                if end > a.sent {
                    let piece = text[a.sent..end].to_string();
                    a.sent = end;
                    self.send(a, Event::Text(piece));
                }
                // The value is complete: end now, without evaluating
                // the token only an end token could follow.
                if a.constraint.as_ref().is_some_and(Constraint::must_end) {
                    a.finish = Some("stop");
                    return None;
                }
                Some(tok)
            }
        }
    }

    /// End the request: send the rest of its text and its stats; the
    /// slot keeps its tokens for the next request.
    fn finish(&mut self, mut a: Active) {
        let finish = a.finish.unwrap_or("stop");
        if !a.cut {
            let text = self.tok.decode(&a.generated).unwrap_or_default();
            if text.len() > a.sent {
                let piece = text[a.sent..].to_string();
                self.send(&mut a, Event::Text(piece));
            }
        }
        let st = self.ctx.expert_io_stats();
        let p = &a.st_pre;
        if std::env::var_os("STREAMMOE_SERVE_IO_CSV").is_some() {
            eprintln!("[io] header {}", ExpertIoStats::CSV_HEADER);
            eprintln!("[io] pre {}", p.csv_row());
            eprintln!("[io] post {}", st.csv_row());
        }
        let dec = st.decode_tokens - p.decode_tokens;
        let disk = st.demand.bytes + st.prefetch.bytes - p.demand.bytes - p.prefetch.bytes;
        let hot = st.hot.zip(p.hot).map(|(h, h0)| {
            let (hits, misses) = (h.hits - h0.hits, h.misses - h0.misses);
            hits as f64 / (hits + misses).max(1) as f64
        });
        let t = Timings {
            prompt_n: a.job.prompt.len(),
            cache_n: a.n_cached,
            prompt_ms: a.prefill_ms,
            predicted_n: a.generated.len(),
            predicted_ms: a.t1.elapsed().as_secs_f64() * 1e3,
            slot: a.k,
            disk_mib_per_token: (dec > 0).then(|| disk as f64 / dec as f64 / (1u64 << 20) as f64),
            hot_hit_rate: hot,
            constrain: a.constraint.as_ref().map(Constraint::stats),
        };
        let s = &mut self.slots[a.k];
        s.busy = false;
        self.tick += 1;
        s.used = self.tick;
        s.last = Some(t.clone());
        let tok_s = t.predicted_n as f64 / (t.predicted_ms / 1e3).max(1e-9);
        let mut spec = a.spec.as_ref().map_or(String::new(), |d| format!(", spec {} of {} drafts kept", d.accepted, d.drafted));
        if let Some(c) = &t.constrain {
            spec += &format!(", response_format mask {:.2} ms/token (max {:.2}, {} of {} walked)",
                             c.total_ms / c.steps.max(1) as f64, c.max_ms, c.walks, c.steps);
        }
        eprintln!("[serve] slot {}: {finish}, {} tok at {tok_s:.2} tok/s, disk {} MiB/tok, hot hits {}{spec}",
                  a.k, t.predicted_n, t.disk_mib_per_token.map_or("-".into(), |d| format!("{d:.0}")),
                  t.hot_hit_rate.map_or("-".into(), |h| format!("{:.0}%", h * 100.0)));
        {
            let mut st = self.status.lock().unwrap();
            st.requests += 1;
            st.prompt_tokens += t.prompt_n as u64;
            st.prompt_tokens_cached += t.cache_n as u64;
            st.prompt_ms += t.prompt_ms;
            st.predicted_tokens += t.predicted_n as u64;
            st.predicted_ms += t.predicted_ms;
        }
        let finish = if finish == "cancelled" { "stop" } else { finish };
        self.send(&mut a, Event::Done { finish, timings: t });
        self.publish(0, true);
    }

    /// A decode step failed: reset the request's slot and tell its
    /// client.
    fn abort(&mut self, mut a: Active, e: String) {
        self.reset(a.k);
        self.slots[a.k].busy = false;
        self.send(&mut a, Event::Error(ApiError::new(500, "server_error", format!("decode failed: {e} (slot reset)"))));
    }

    /// One decode step over every running request: one token each, in
    /// one `eval_requests` pass when there are several (or a verify
    /// pass with `--spec`). Finished requests are ended and dropped.
    fn step(&mut self, active: &mut Vec<Active>) {
        let mut batch: Vec<Active> = Vec::new();
        let mut toks = Vec::new();
        for mut a in active.drain(..) {
            match self.next_token(&mut a) {
                Some(tok) => {
                    toks.push(tok);
                    batch.push(a);
                }
                None => self.finish(a),
            }
        }
        let n = batch.len();
        let r = if n == 1 {
            let a = &mut batch[0];
            if a.spec.is_some() {
                self.spec_eval(a, toks[0])
            } else {
                let k = a.k;
                self.eval(k, &toks, StageOutput::Logits(&mut a.logits))
            }
        } else if n > 1 {
            let vocab = self.vocab;
            let reqs: Vec<(ReqId, i32, usize)> = batch.iter().zip(&toks)
                .map(|(a, &tok)| (self.slots[a.k].req, tok, self.slots[a.k].history.len())).collect();
            let rows = &mut self.multi[..n * vocab];
            let r = self.ctx.eval_requests(&reqs, rows);
            if r.is_ok() {
                for ((a, &tok), row) in batch.iter_mut().zip(&toks).zip(rows.chunks(vocab)) {
                    a.logits.copy_from_slice(row);
                    self.slots[a.k].history.push(tok);
                }
            }
            r
        } else {
            Ok(())
        };
        if let Err(e) = r {
            let e = e.to_string();
            for a in batch {
                self.abort(a, e.clone());
            }
            return;
        }
        active.extend(batch);
    }

    /// `--spec` (`tools/chat/src/spec.rs`): evaluate `tok` and, when the
    /// prompt lookup drafts, up to three tokens after it in one
    /// `eval_tokens` pass; keep the drafts greedy decoding agrees with
    /// (each through `next_token`, so streamed and stop-checked) and
    /// rewind the rest. Token for token the plain greedy answer.
    fn spec_eval(&mut self, a: &mut Active, tok: i32) -> Result<(), streammoe::Error> {
        let k = a.k;
        let mut hist = self.slots[k].history.clone();
        hist.push(tok);
        let room = a.job.max_tokens.saturating_sub(a.generated.len());
        let draft = a.spec.as_mut().expect("drafter").draft(&hist, room);
        if draft.is_empty() {
            return self.eval(k, &[tok], StageOutput::Logits(&mut a.logits));
        }
        let vocab = self.vocab;
        let mut input = vec![tok];
        input.extend_from_slice(&draft);
        let mut rows = std::mem::take(&mut self.spec_rows);
        rows.resize(input.len() * vocab, 0.0);
        let start = self.slots[k].history.len();
        let r = self.ctx.eval_tokens(&input, start, &mut rows).map(|()| {
            // Row j holds the logits after input[j]; input[j + 1] is
            // draft[j], kept while it is what greedy sampling picks.
            let mut keep = 1;
            loop {
                let j = keep - 1;
                let row = &rows[j * vocab..(j + 1) * vocab];
                a.logits.copy_from_slice(row);
                if j == draft.len() || argmax(row) != draft[j] {
                    break;
                }
                if self.next_token(a).is_none() {
                    break;
                }
                keep += 1;
            }
            keep
        });
        self.spec_rows = rows;
        let keep = r?;
        self.ctx.rewind_tokens(keep)?;
        self.slots[k].history.extend_from_slice(&input[..keep]);
        a.spec.as_mut().expect("drafter").verified(draft.len(), keep - 1);
        Ok(())
    }

    /// Publish slot states (and, at most once a second or when
    /// `force`d, the expert-I/O counters) for the HTTP threads.
    fn publish(&mut self, queued: usize, force: bool) {
        let io = (force || self.io_at.elapsed().as_secs_f64() >= 1.0).then(|| {
            self.io_at = Instant::now();
            let st = self.ctx.expert_io_stats();
            Io {
                decode_tokens: st.decode_tokens,
                decode_disk_bytes: st.demand.bytes + st.prefetch.bytes,
                prefill_disk_bytes: st.prefill.bytes,
                fast_dir_bytes: st.fast_dir_bytes,
                hot: st.hot.map(|h| Hot { hits: h.hits, misses: h.misses, resident: h.resident as u64,
                                         capacity: h.capacity as u64 }),
            }
        });
        let slots = self.slots.iter().map(|s| SlotStatus {
            busy: s.busy, tokens_cached: s.history.len(), checkpoint: s.ckpts.iter().map(|c| c.0).max(),
            last: s.last.clone(),
        }).collect();
        let mut st = self.status.lock().unwrap();
        st.slots = slots;
        st.queued = queued;
        if let Some(io) = io {
            st.io = io;
        }
    }
}
