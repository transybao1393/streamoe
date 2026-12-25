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
//! prefilling from 0.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use streammoe::{Ctx, ExpertIoStats, ReqId, StageInput, StageOutput};

use crate::api::{ApiError, Timings};
use crate::lookup::{Drafter, Guard, argmax};
use crate::sampler::{self, Params, Rng};
use crate::status::{Hot, Io, SlotStatus, Status};
use crate::stop::{self, Scan};
use crate::tok::Tok;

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
    pub events: mpsc::Sender<Event>,
    /// Set by the HTTP thread when its client goes away.
    pub cancel: Arc<AtomicBool>,
}

/// How much of a prompt a slot already holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reuse {
    /// Nothing: start from 0.
    Fresh,
    /// All the slot's tokens, this many; the prompt is longer.
    Whole(usize),
    /// Restore the slot's checkpoint at this position (`-np 1`).
    Ckpt(usize),
}

impl Reuse {
    pub fn len(self) -> usize {
        match self {
            Reuse::Fresh => 0,
            Reuse::Whole(n) | Reuse::Ckpt(n) => n,
        }
    }
}

/// What slot selection looks at.
pub struct SlotView<'a> {
    pub busy: bool,
    pub history: &'a [i32],
    pub ckpt: Option<usize>,
    /// When the slot was last used (larger is later).
    pub used: u64,
}

/// What `prompt` can reuse of a slot. All its tokens when they are a
/// prefix of a longer prompt (the prompt's last token must still be
/// evaluated for its logits); else its checkpoint, when the prompt
/// starts with the checkpointed tokens (equal length too: the
/// checkpoint keeps its logits).
pub fn reuse_of(s: &SlotView, prompt: &[i32]) -> Reuse {
    let h = s.history;
    if !h.is_empty() && prompt.len() > h.len() && prompt.starts_with(h) {
        return Reuse::Whole(h.len());
    }
    match s.ckpt {
        Some(p) if p > 0 && p <= h.len() && prompt.len() >= p && prompt[..p] == h[..p] => Reuse::Ckpt(p),
        _ => Reuse::Fresh,
    }
}

/// The idle slot for `prompt`: the longest reusable prefix; else an
/// empty slot; else the one idle longest (its tokens are dropped).
/// `None` when every slot is busy.
pub fn choose_slot(slots: &[SlotView], prompt: &[i32]) -> Option<(usize, Reuse)> {
    let idle = || slots.iter().enumerate().filter(|(_, s)| !s.busy);
    let best = idle().map(|(k, s)| (k, reuse_of(s, prompt))).max_by_key(|&(k, r)| (r.len(), std::cmp::Reverse(k)));
    match best {
        Some((k, r)) if r.len() > 0 => Some((k, r)),
        None => None,
        Some(_) => idle().find(|(_, s)| s.history.is_empty()).or_else(|| idle().min_by_key(|(_, s)| s.used))
            .map(|(k, _)| (k, Reuse::Fresh)),
    }
}

struct Slot {
    req: ReqId,
    /// Tokens evaluated into the slot's KV cache.
    history: Vec<i32>,
    /// `-np 1`: the checkpoint's position and the logits after it.
    ckpt: Option<(usize, Vec<f32>)>,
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
}

pub struct Engine {
    pub ctx: Ctx,
    tok: Arc<Tok>,
    slots: Vec<Slot>,
    /// `-np 1`: checkpoint each prompt (`max_checkpoints` 1).
    ckpt_on: bool,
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
    pub fn new(ctx: Ctx, tok: Arc<Tok>, parallel: usize, ckpt_on: bool, spec: Option<Guard>,
               status: Arc<Mutex<Status>>) -> Self {
        let vocab = ctx.n_vocab();
        let slots = (0..parallel).map(|i| Slot {
            req: ReqId(i as u64), history: Vec::new(), ckpt: None, busy: false, used: 0, last: None,
        }).collect();
        let mut e = Self { ctx, tok, slots, ckpt_on, spec, status, tick: 0, vocab, io_at: Instant::now(),
                           multi: vec![0.0; parallel * vocab], spec_rows: Vec::new() };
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
            busy: s.busy, history: &s.history, ckpt: s.ckpt.as_ref().map(|c| c.0), used: s.used,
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
        s.ckpt = None;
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
    fn admit(&mut self, job: Job) -> Option<Active> {
        let (k, reuse) = choose_slot(&self.view(), &job.prompt).expect("an idle slot");
        let mut logits = vec![0f32; self.vocab];
        let n_cached = match reuse {
            Reuse::Whole(n) => n,
            Reuse::Ckpt(p) => match self.ctx.restore_to(p as i32) {
                Ok(()) => {
                    let s = &mut self.slots[k];
                    s.history.truncate(p);
                    if job.prompt.len() == p {
                        logits.copy_from_slice(&s.ckpt.as_ref().expect("checkpoint").1);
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
                if !self.slots[k].history.is_empty() || self.slots[k].ckpt.is_some() {
                    self.reset(k);
                }
                0
            }
        };
        self.tick += 1;
        self.slots[k].busy = true;
        self.slots[k].used = self.tick;
        let st_pre = self.ctx.expert_io_stats();
        let t0 = Instant::now();
        let n = job.prompt.len();
        if n > n_cached {
            let suffix = job.prompt[n_cached..].to_vec();
            if let Err(e) = self.eval(k, &suffix, StageOutput::Logits(&mut logits)) {
                self.reset(k);
                self.slots[k].busy = false;
                let _ = job.events.send(Event::Error(ApiError::new(500, "server_error",
                    format!("prefill failed: {e} (slot reset)"))));
                return None;
            }
            if self.ckpt_on && k == 0 {
                match self.ctx.checkpoint_pos(n as i32) {
                    Ok(()) => self.slots[k].ckpt = Some((n, logits.clone())),
                    Err(e) => {
                        eprintln!("[serve] checkpoint at {n} failed: {e}");
                        if let Some((p, _)) = self.slots[k].ckpt.take() {
                            self.ctx.forget_pos(p as i32);
                        }
                    }
                }
            }
        }
        let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!("[serve] slot {k}: prompt {n} tok, {} reused ({}), {} prefilled in {prefill_ms:.0} ms",
                  n_cached, match reuse { Reuse::Fresh => "new", Reuse::Whole(_) => "cache", Reuse::Ckpt(_) => "checkpoint" },
                  n - n_cached);
        let spec = match self.spec {
            Some(g) if job.params.is_plain_greedy() && self.slots.len() == 1 => Some(Drafter::new(3, Some(g))),
            _ => None,
        };
        let rng = job.params.seed.map_or_else(Rng::from_time, Rng::seeded);
        Some(Active {
            k, job, logits, generated: Vec::new(), counts: HashMap::new(), sent: 0, rng, finish: None, cut: false,
            n_cached, prefill_ms, t1: Instant::now(), st_pre, spec,
        })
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
        let tok = sampler::sample(&mut a.logits, &a.job.params, &a.counts, &mut a.rng);
        if tok == self.tok.im_end || tok == self.tok.eos {
            a.finish = Some("stop");
            return None;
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
        };
        let s = &mut self.slots[a.k];
        s.busy = false;
        self.tick += 1;
        s.used = self.tick;
        s.last = Some(t.clone());
        let tok_s = t.predicted_n as f64 / (t.predicted_ms / 1e3).max(1e-9);
        let spec = a.spec.as_ref().map_or(String::new(), |d| format!(", spec {} of {} drafts kept", d.accepted, d.drafted));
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
            busy: s.busy, tokens_cached: s.history.len(), checkpoint: s.ckpt.as_ref().map(|c| c.0), last: s.last.clone(),
        }).collect();
        let mut st = self.status.lock().unwrap();
        st.slots = slots;
        st.queued = queued;
        if let Some(io) = io {
            st.io = io;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v<'a>(busy: bool, history: &'a [i32], ckpt: Option<usize>, used: u64) -> SlotView<'a> {
        SlotView { busy, history, ckpt, used }
    }

    #[test]
    fn whole_prefix_reuse_needs_a_longer_prompt() {
        let h = [1, 2, 3];
        assert_eq!(reuse_of(&v(false, &h, None, 0), &[1, 2, 3, 4]), Reuse::Whole(3));
        // Same prompt: its last token's logits are not kept.
        assert_eq!(reuse_of(&v(false, &h, None, 0), &[1, 2, 3]), Reuse::Fresh);
        // Diverges: the recurrence can't be cut back, so start over.
        assert_eq!(reuse_of(&v(false, &h, None, 0), &[1, 2, 9, 4]), Reuse::Fresh);
        assert_eq!(reuse_of(&v(false, &[], None, 0), &[1]), Reuse::Fresh);
    }

    #[test]
    fn checkpoint_reuse() {
        // Prompt [1 2 3] checkpointed at 3, then the answer 7 8.
        let h = [1, 2, 3, 7, 8];
        let s = v(false, &h, Some(3), 0);
        // The same prompt again: restore, no prefill.
        assert_eq!(reuse_of(&s, &[1, 2, 3]), Reuse::Ckpt(3));
        // A different answer in the history: restore, prefill the rest.
        assert_eq!(reuse_of(&s, &[1, 2, 3, 9, 9]), Reuse::Ckpt(3));
        // The whole history still wins when it matches.
        assert_eq!(reuse_of(&s, &[1, 2, 3, 7, 8, 5]), Reuse::Whole(5));
        // The checkpoint's prefix differs.
        assert_eq!(reuse_of(&s, &[1, 2, 4, 7]), Reuse::Fresh);
    }

    #[test]
    fn longest_prefix_slot_wins() {
        let (a, b, c) = ([1, 2], [1, 2, 3, 4], [5, 6]);
        let slots = [v(false, &a, None, 3), v(false, &b, None, 1), v(false, &c, None, 2)];
        assert_eq!(choose_slot(&slots, &[1, 2, 3, 4, 5]), Some((1, Reuse::Whole(4))));
        assert_eq!(choose_slot(&slots, &[1, 2, 9]), Some((0, Reuse::Whole(2))));
        assert_eq!(choose_slot(&slots, &[5, 6, 7]), Some((2, Reuse::Whole(2))));
        // A busy slot is never picked, even with the longest prefix.
        let slots = [v(false, &a, None, 3), v(true, &b, None, 1)];
        assert_eq!(choose_slot(&slots, &[1, 2, 3, 4, 5]), Some((0, Reuse::Whole(2))));
    }

    #[test]
    fn no_reuse_takes_an_empty_slot_then_the_least_recently_used() {
        let (a, b) = ([1, 2], [3, 4]);
        let slots = [v(false, &a, None, 5), v(false, &[], None, 9), v(false, &b, None, 2)];
        assert_eq!(choose_slot(&slots, &[7, 7]), Some((1, Reuse::Fresh)));
        let slots = [v(false, &a, None, 5), v(false, &b, None, 2)];
        assert_eq!(choose_slot(&slots, &[7, 7]), Some((1, Reuse::Fresh)));
        let slots = [v(true, &a, None, 5), v(true, &b, None, 2)];
        assert_eq!(choose_slot(&slots, &[7, 7]), None);
    }
}
