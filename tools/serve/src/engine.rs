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
//! running it on the `Ctx` (restore, prefill split at the checkpoints,
//! disk load and save) is each slot's `streammoe_chat_core::sequence::Sequence`,
//! and each request's decode bookkeeping (sampling, stop strings,
//! `max_tokens`, `response_format`, cancellation) its
//! `streammoe_chat_core::answer::Answer`. This file schedules them and
//! runs the decode passes.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use streammoe::{Ctx, ExpertIoStats, ReqId};

use streammoe_chat_core::answer::{Answer, Finish};
use streammoe_chat_core::cache::DiskCache;
use streammoe_chat_core::constrain::{Constraint, Grammar, Vocab};
use streammoe_chat_core::lookup::{Drafter, Guard, argmax};
use streammoe_chat_core::reuse::{Ckpts, SlotView, choose_slot};
use streammoe_chat_core::sampler::Params;
use streammoe_chat_core::sequence::Sequence;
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
    /// `tool_choice: auto`: the call grammar, the vocabulary, and
    /// whether the answer starts in a think block (`Answer::tool_trigger`).
    pub trigger: Option<(Arc<Grammar>, Arc<Vocab>, bool)>,
    pub events: mpsc::Sender<Event>,
    /// Set by the HTTP thread when its client goes away.
    pub cancel: Arc<AtomicBool>,
}

/// A request slot: its sequence (tokens, `-np 1` checkpoints and disk
/// cache) and its scheduling state.
struct Slot {
    seq: Sequence,
    busy: bool,
    used: u64,
    last: Option<Timings>,
}

/// A request from its prefill to its end.
struct Active {
    k: usize,
    prompt_n: usize,
    events: mpsc::Sender<Event>,
    logits: Vec<f32>,
    /// Sampling, stop strings, `max_tokens`, the constraint, the
    /// drafter; its cancel flag is the job's.
    answer: Answer,
    n_cached: usize,
    prefill_ms: f64,
    t1: Instant,
    st_pre: ExpertIoStats,
}

pub struct Engine {
    pub ctx: Ctx,
    tok: Arc<Tok>,
    slots: Vec<Slot>,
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
    /// `ckpts` and `cache` go to slot 0, the one sequence that keeps
    /// checkpoints and a disk cache (`-np 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(ctx: Ctx, tok: Arc<Tok>, parallel: usize, ckpts: Ckpts, cache: Option<DiskCache>,
               spec: Option<Guard>, status: Arc<Mutex<Status>>) -> Self {
        let vocab = ctx.n_vocab();
        let mut cache = cache.filter(|_| parallel == 1);
        let slots = (0..parallel).map(|i| Slot {
            seq: Sequence::new(i as u64, ckpts, cache.take(), Some("[serve]".into())), busy: false, used: 0, last: None,
        }).collect();
        let mut e = Self { ctx, tok, slots, spec, status, tick: 0, vocab, io_at: Instant::now(),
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
        self.slots.iter().map(|s| s.seq.view(s.busy, s.used)).collect()
    }

    /// Put `job` on a slot and prefill what the slot does not hold
    /// (`Sequence::prepare`, then `Sequence::prefill`). `None` if it
    /// ended there (its client was told why).
    fn admit(&mut self, job: Job) -> Option<Active> {
        let (k, reuse) = choose_slot(&self.view(), &job.prompt).expect("an idle slot");
        let mut logits = vec![0f32; self.vocab];
        let p = self.slots[k].seq.prepare(&mut self.ctx, &job.prompt, reuse, &mut logits);
        self.tick += 1;
        self.slots[k].busy = true;
        self.slots[k].used = self.tick;
        let st_pre = self.ctx.expert_io_stats();
        let t0 = Instant::now();
        let n = job.prompt.len();
        if let Err(e) = self.slots[k].seq.prefill(&mut self.ctx, &job.prompt, &mut logits) {
            self.slots[k].busy = false;
            let _ = job.events.send(Event::Error(ApiError::new(500, "server_error",
                format!("prefill failed: {e} (slot reset)"))));
            return None;
        }
        let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
        let n_cached = p.n_cached;
        eprintln!("[serve] slot {k}: prompt {n} tok, {n_cached} reused ({}), {} prefilled in {prefill_ms:.0} ms",
                  p.how, n - n_cached);
        let Job { params, max_tokens, stop, constraint, trigger, events, cancel, .. } = job;
        // A constrained answer is not drafted: a draft is checked
        // against the plain argmax, not the masked one (a tool call's
        // grammar may start mid-answer).
        let spec = match self.spec {
            Some(g) if params.is_plain_greedy() && self.slots.len() == 1 && constraint.is_none()
                && trigger.is_none() => {
                Some(Drafter::new(3, Some(g)))
            }
            _ => None,
        };
        let mut answer = Answer::new(params, max_tokens, stop, constraint, Some(cancel));
        if let Some((g, v, think)) = trigger {
            answer.tool_trigger(g, v, think);
        }
        answer.spec = spec;
        Some(Active { k, prompt_n: n, events, logits, answer, n_cached, prefill_ms, t1: Instant::now(), st_pre })
    }

    fn send(&self, a: &mut Active, ev: Event) {
        if a.events.send(ev).is_err() {
            a.answer.cancel();
        }
    }

    /// The request's next token from its logits, its text streamed to
    /// the client; `None` once the answer ended (end of answer, a stop
    /// string, `max_tokens`, or the client went away). The token must
    /// then be evaluated.
    fn next_token(&mut self, a: &mut Active) -> Option<i32> {
        let n = a.answer.next(&*self.tok, &mut a.logits);
        if let Some(e) = a.answer.take_refused() {
            // Cannot happen: the mask allowed it.
            eprintln!("[serve] slot {}: {e}; answer ended", a.k);
        }
        if !n.text.is_empty() {
            self.send(a, Event::Text(n.text));
        }
        n.token
    }

    /// End the request: send the rest of its text and its stats; the
    /// slot keeps its tokens for the next request.
    fn finish(&mut self, mut a: Active) {
        let finish = a.answer.finish().unwrap_or(Finish::Stop);
        let rest = a.answer.rest(&*self.tok);
        if !rest.is_empty() {
            self.send(&mut a, Event::Text(rest));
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
            prompt_n: a.prompt_n,
            cache_n: a.n_cached,
            prompt_ms: a.prefill_ms,
            predicted_n: a.answer.generated().len(),
            predicted_ms: a.t1.elapsed().as_secs_f64() * 1e3,
            slot: a.k,
            disk_mib_per_token: (dec > 0).then(|| disk as f64 / dec as f64 / (1u64 << 20) as f64),
            hot_hit_rate: hot,
            constrain: a.answer.constraint().map(Constraint::stats),
        };
        let s = &mut self.slots[a.k];
        s.busy = false;
        self.tick += 1;
        s.used = self.tick;
        s.last = Some(t.clone());
        let tok_s = t.predicted_n as f64 / (t.predicted_ms / 1e3).max(1e-9);
        let mut spec = a.answer.spec.as_ref()
            .map_or(String::new(), |d| format!(", spec {} of {} drafts kept", d.accepted, d.drafted));
        if let Some(c) = &t.constrain {
            spec += &format!(", response_format mask {:.2} ms/token (max {:.2}, {} of {} walked)",
                             c.total_ms / c.steps.max(1) as f64, c.max_ms, c.walks, c.steps);
        }
        let finish = finish.as_str();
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
        self.slots[a.k].seq.reset(&mut self.ctx);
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
            if a.answer.spec.is_some() {
                self.spec_eval(a, toks[0])
            } else {
                self.slots[a.k].seq.eval(&mut self.ctx, &toks, &mut a.logits)
            }
        } else if n > 1 {
            let vocab = self.vocab;
            let reqs: Vec<(ReqId, i32, usize)> = batch.iter().zip(&toks)
                .map(|(a, &tok)| {
                    let seq = &self.slots[a.k].seq;
                    (ReqId(seq.id()), tok, seq.history().len())
                }).collect();
            let rows = &mut self.multi[..n * vocab];
            let r = self.ctx.eval_requests(&reqs, rows);
            if r.is_ok() {
                for ((a, &tok), row) in batch.iter_mut().zip(&toks).zip(rows.chunks(vocab)) {
                    a.logits.copy_from_slice(row);
                    self.slots[a.k].seq.push_evaluated(&[tok]);
                }
            }
            r.map_err(|e| e.to_string())
        } else {
            Ok(())
        };
        if let Err(e) = r {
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
    fn spec_eval(&mut self, a: &mut Active, tok: i32) -> Result<(), String> {
        let k = a.k;
        let mut hist = self.slots[k].seq.history().to_vec();
        hist.push(tok);
        let room = a.answer.room();
        let draft = a.answer.spec.as_mut().expect("drafter").draft(&hist, room);
        if draft.is_empty() {
            return self.slots[k].seq.eval(&mut self.ctx, &[tok], &mut a.logits);
        }
        let vocab = self.vocab;
        let mut input = vec![tok];
        input.extend_from_slice(&draft);
        let mut rows = std::mem::take(&mut self.spec_rows);
        rows.resize(input.len() * vocab, 0.0);
        let start = self.slots[k].seq.history().len();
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
        let keep = r.map_err(|e| e.to_string())?;
        self.ctx.rewind_tokens(keep).map_err(|e| e.to_string())?;
        self.slots[k].seq.push_evaluated(&input[..keep]);
        a.answer.spec.as_mut().expect("drafter").verified(draft.len(), keep - 1);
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
            busy: s.busy, tokens_cached: s.seq.history().len(), checkpoint: s.seq.checkpoints().max(),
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
