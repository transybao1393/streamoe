//! Cross-layer expert prefetch for Nemotron-H decode.
//!
//! The MoE layers sit between Mamba / attention layers, so a decode
//! token's MoE layer `l` can guess the next MoE layer `l'`'s experts:
//! `l'`'s norm and router run on `l`'s input residual in `l`'s router
//! command buffer ([`super::engine::NhEngine`]), and once `l`'s own
//! misses are read the strongest guesses not in the hot tier are read
//! into spare staging slots while the GPU runs `l`'s experts and the
//! mixer layer between. At `l'` the routed experts found there are used
//! (waiting for a read still in flight); the rest are read as before.
//! Same bytes in the same kernels, so the logits do not change.
//! (Starting the reads right after `l`'s routing, alongside its own
//! misses, was slower: they delay the misses on the critical path.)
//!
//! # Soundness
//!
//! A read runs on the I/O pool with a raw pointer into the staging
//! (a pool buffer, allocated once with the engine) and into the
//! caller's [`ExpertFiles`]. Sound because every set's slots are
//! disjoint from the demand slots and from the other set's; a set is
//! drained before its slots are written again, and the engine drains
//! both sets before a pass returns ([`NhPrefetch::drain_all`], also on
//! drop), so the `ExpertFiles` outlives every read and no prefill pass
//! (which uses the whole staging) overlaps one. The GPU binds a slot
//! only after its read completed ([`NhPrefetch::wait`]).

use std::sync::mpsc::{channel, Receiver};

use crate::riir::io::expert_io::ExpertFiles;
use crate::riir::io::io_stats::ReadKind;

/// `STREAMMOE_NH_PREFETCH=<n>`: experts per MoE layer read ahead in
/// decode (0 = off), overriding `OpenConfig::prefetch_experts` /
/// `prefetch_guess`.
pub fn env_override() -> Option<usize> {
    std::env::var("STREAMMOE_NH_PREFETCH").ok().and_then(|v| v.parse().ok())
}

/// A routed expert against the read-ahead set ([`NhPrefetch::lookup`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ahead {
    /// Not read ahead (or its read failed): read it now.
    No,
    /// Still being read: entry `i`, for [`NhPrefetch::wait`].
    Pending(usize),
    /// In staging slot `s`.
    Ready(usize),
}

struct InFlight {
    layer: usize,
    /// Expert ids read, slot `base + i` for entry `i`.
    experts: Vec<usize>,
    base: usize,
    /// Per entry: `None` in flight, `Some(ok)` done.
    done: Vec<Option<bool>>,
    pending: usize,
    rx: Receiver<(usize, bool)>,
}

impl InFlight {
    fn recv_one(&mut self) {
        match self.rx.recv() {
            Ok((i, ok)) => {
                self.done[i] = Some(ok);
                self.pending -= 1;
            }
            Err(_) => {
                for d in self.done.iter_mut().filter(|d| d.is_none()) {
                    *d = Some(false);
                }
                self.pending = 0;
            }
        }
    }

    fn drain(&mut self) {
        while self.pending > 0 {
            self.recv_one();
        }
    }
}

/// Two sets of read-ahead slots (by MoE layer parity), each `max`
/// experts.
pub struct NhPrefetch {
    /// Experts read ahead per MoE layer; 0 = off.
    pub max: usize,
    sets: [Option<InFlight>; 2],
    /// The last guess (`layer`, its top-k), scored at that layer.
    pub guess: Option<(usize, Vec<i32>)>,
}

struct SendPtr(usize);
// SAFETY: see the module docs.
unsafe impl Send for SendPtr {}

impl NhPrefetch {
    pub fn new(max: usize) -> Self {
        Self { max, sets: [None, None], guess: None }
    }

    /// Read `experts` of `layer` into slots `base ..` of the staging at
    /// `staging` (`expert_size` bytes a slot) on `pool`, after draining
    /// what set `set` still had in flight. `sync`: wait for them here
    /// (the CPU backend, whose buffers are not shared memory).
    #[allow(clippy::too_many_arguments)]
    pub fn issue(
        &mut self,
        set: usize,
        layer: usize,
        experts: Vec<usize>,
        base: usize,
        staging: *mut u8,
        expert_size: usize,
        files: &ExpertFiles,
        pool: &rayon::ThreadPool,
        sync: bool,
    ) {
        if let Some(mut f) = self.sets[set].take() {
            f.drain();
        }
        if experts.is_empty() {
            return;
        }
        let (tx, rx) = channel();
        for (i, &e) in experts.iter().enumerate() {
            let tx = tx.clone();
            let dst = SendPtr(staging as usize + (base + i) * expert_size);
            let ef = SendPtr(files as *const ExpertFiles as usize);
            pool.spawn(move || {
                let (dst, ef) = (dst, ef);
                // SAFETY: a slot of its own in a live staging; the
                // files outlive the read (module docs).
                let out = unsafe { std::slice::from_raw_parts_mut(dst.0 as *mut u8, expert_size) };
                let files = unsafe { &*(ef.0 as *const ExpertFiles) };
                let ok = files.read_expert_disk_as(ReadKind::Prefetch, layer, e, out).is_ok();
                let _ = tx.send((i, ok));
            });
        }
        let n = experts.len();
        let mut f = InFlight { layer, experts, base, done: vec![None; n], pending: n, rx };
        if sync {
            f.drain();
        }
        self.sets[set] = Some(f);
    }

    /// Where expert `e` of `layer` stands in set `set`, without
    /// blocking.
    pub fn lookup(&mut self, set: usize, layer: usize, e: usize) -> Ahead {
        let Some(f) = self.sets[set].as_mut().filter(|f| f.layer == layer) else { return Ahead::No };
        let Some(i) = f.experts.iter().position(|&x| x == e) else { return Ahead::No };
        while f.pending > 0 {
            match f.rx.try_recv() {
                Ok((j, ok)) => {
                    f.done[j] = Some(ok);
                    f.pending -= 1;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => f.recv_one(),
            }
        }
        match f.done[i] {
            None => Ahead::Pending(i),
            Some(true) => Ahead::Ready(f.base + i),
            Some(false) => Ahead::No,
        }
    }

    /// Wait for entry `i` of set `set` ([`Ahead::Pending`]): its slot,
    /// or `None` if the read failed.
    pub fn wait(&mut self, set: usize, i: usize) -> Option<usize> {
        let f = self.sets[set].as_mut()?;
        while f.done[i].is_none() {
            f.recv_one();
        }
        (f.done[i] == Some(true)).then_some(f.base + i)
    }

    /// Wait out every read in flight.
    pub fn drain_all(&mut self) {
        for s in self.sets.iter_mut() {
            if let Some(f) = s.as_mut() {
                f.drain();
            }
        }
        self.sets = [None, None];
    }
}

impl Drop for NhPrefetch {
    fn drop(&mut self) {
        self.drain_all();
    }
}
