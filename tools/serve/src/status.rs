//! What the engine thread publishes for `/slots`, `/metrics` and
//! `/health`, so they answer while requests decode.

use std::fmt::Write;

use serde_json::{Value, json};

use crate::api::Timings;

#[derive(Clone, Default)]
pub struct SlotStatus {
    pub busy: bool,
    /// Tokens in the slot's KV cache.
    pub tokens_cached: usize,
    /// Position of the slot's prompt checkpoint (`-np 1`).
    pub checkpoint: Option<usize>,
    /// The last request that finished on this slot.
    pub last: Option<Timings>,
}

/// Engine-wide expert-I/O counters since open (the hot tier's seed
/// reads at open left out).
#[derive(Clone, Default)]
pub struct Io {
    pub decode_tokens: u64,
    /// Demand + prefetch bytes: what decode read from disk.
    pub decode_disk_bytes: u64,
    pub prefill_disk_bytes: u64,
    pub fast_dir_bytes: u64,
    pub hot: Option<Hot>,
}

#[derive(Clone, Default)]
pub struct Hot {
    pub hits: u64,
    pub misses: u64,
    pub resident: u64,
    pub capacity: u64,
}

#[derive(Default)]
pub struct Status {
    /// The model is open and requests are served.
    pub ready: bool,
    pub slots: Vec<SlotStatus>,
    /// Requests waiting for a slot.
    pub queued: usize,
    pub requests: u64,
    pub prompt_tokens: u64,
    pub prompt_tokens_cached: u64,
    pub prompt_ms: f64,
    pub predicted_tokens: u64,
    pub predicted_ms: f64,
    pub io: Io,
    pub mem_cap: Option<u64>,
}

impl Status {
    /// `GET /slots`.
    pub fn slots_json(&self, n_ctx: usize) -> Value {
        Value::Array(self.slots.iter().enumerate().map(|(i, s)| json!({
            "id": i,
            "busy": s.busy,
            "n_ctx": n_ctx,
            "tokens_cached": s.tokens_cached,
            "checkpoint": s.checkpoint,
            "tok_s": s.last.as_ref().map(|t| t.predicted_n as f64 / (t.predicted_ms / 1e3).max(1e-9)),
            "last": s.last.as_ref().map(Timings::to_json),
        })).collect())
    }

    /// `GET /metrics`: Prometheus text. `footprint` is the process's
    /// (current, peak) memory, `host_free` the host's reclaimable.
    pub fn metrics(&self, footprint: Option<(u64, u64)>, host_free: Option<u64>) -> String {
        let mut s = String::new();
        let mut m = |name: &str, kind: &str, help: &str, v: f64| {
            let _ = write!(s, "# HELP streammoe:{name} {help}\n# TYPE streammoe:{name} {kind}\nstreammoe:{name} {v}\n");
        };
        m("requests_total", "counter", "Requests finished.", self.requests as f64);
        m("prompt_tokens_total", "counter", "Prompt tokens of finished requests.", self.prompt_tokens as f64);
        m("prompt_tokens_cached_total", "counter", "Prompt tokens reused from a slot's KV cache.",
          self.prompt_tokens_cached as f64);
        m("tokens_predicted_total", "counter", "Tokens generated.", self.predicted_tokens as f64);
        let new = self.prompt_tokens - self.prompt_tokens_cached;
        m("prompt_tokens_seconds", "gauge", "Average prefill speed, tokens/s.",
          new as f64 / (self.prompt_ms / 1e3).max(1e-9));
        m("predicted_tokens_seconds", "gauge", "Average decode speed per request, tokens/s.",
          self.predicted_tokens as f64 / (self.predicted_ms / 1e3).max(1e-9));
        let last = self.slots.iter().filter_map(|s| s.last.as_ref())
            .map(|t| t.predicted_n as f64 / (t.predicted_ms / 1e3).max(1e-9)).fold(0.0, f64::max);
        m("last_tokens_seconds", "gauge", "Best decode speed among the slots' last requests, tokens/s.", last);
        m("requests_processing", "gauge", "Requests decoding.", self.slots.iter().filter(|s| s.busy).count() as f64);
        m("requests_deferred", "gauge", "Requests waiting for a slot.", self.queued as f64);
        let io = &self.io;
        m("decode_disk_mib_per_token", "gauge", "Expert MiB read from disk per decode token since open.",
          io.decode_disk_bytes as f64 / io.decode_tokens.max(1) as f64 / (1u64 << 20) as f64);
        m("prefill_disk_bytes_total", "counter", "Expert bytes prefill read from disk.", io.prefill_disk_bytes as f64);
        m("fast_dir_bytes_total", "counter", "Expert bytes read from --fast-dir.", io.fast_dir_bytes as f64);
        if let Some(h) = &io.hot {
            m("hot_tier_hit_ratio", "gauge", "Hot-tier hits / (hits + misses) since open.",
              h.hits as f64 / (h.hits + h.misses).max(1) as f64);
            m("hot_tier_resident", "gauge", "Experts held in the hot tier.", h.resident as f64);
            m("hot_tier_capacity", "gauge", "Hot-tier capacity, experts.", h.capacity as f64);
        }
        if let Some((cur, peak)) = footprint {
            m("memory_bytes", "gauge", "Process memory (phys_footprint).", cur as f64);
            m("memory_peak_bytes", "gauge", "Peak process memory.", peak as f64);
        }
        if let Some(c) = self.mem_cap {
            m("memory_cap_bytes", "gauge", "The hard memory cap (--cap-gib).", c as f64);
            if let Some((cur, _)) = footprint {
                m("memory_cap_ratio", "gauge", "Process memory / cap.", cur as f64 / c as f64);
            }
        }
        if let Some(f) = host_free {
            m("host_reclaimable_bytes", "gauge", "Host memory free without swapping.", f as f64);
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_text_format() {
        let st = Status {
            requests: 2, predicted_tokens: 30, predicted_ms: 3000.0,
            slots: vec![SlotStatus::default()], mem_cap: Some(4 << 30),
            io: Io { decode_tokens: 30, decode_disk_bytes: 30 << 20, hot: Some(Hot { hits: 3, misses: 1, ..Hot::default() }),
                     ..Io::default() },
            ..Status::default()
        };
        let t = st.metrics(Some((2 << 30, 3 << 30)), None);
        for line in ["streammoe:requests_total 2", "streammoe:predicted_tokens_seconds 10",
                     "streammoe:decode_disk_mib_per_token 1", "streammoe:hot_tier_hit_ratio 0.75",
                     "streammoe:memory_cap_ratio 0.5", "# TYPE streammoe:requests_total counter"] {
            assert!(t.lines().any(|l| l == line), "{line} missing:\n{t}");
        }
        let v = st.slots_json(4096);
        assert_eq!(v[0]["busy"], false);
        assert_eq!(v[0]["n_ctx"], 4096);
    }
}
