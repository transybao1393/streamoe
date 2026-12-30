//! Decode chain (prototype B): the GPU router `moe_route_chain`
//! against the CPU router `moe_router_cpu`.
//!
//! The chain hands the expert dispatch the GPU's ids and weights, so
//! the ids must be the CPU's in the same slot order, and the weights
//! equal up to the softmax's reduction order. The combine params
//! layout (weights, zeros, shared-gate score at [16]) is checked too.
//!
//! - `route_chain_matches_cpu_synthetic`: random logits plus near
//!   ties; no model.
//! - `route_chain_matches_cpu_recorded` (`#[ignore]`): real router
//!   inputs, dumped by a decode run with `STREAMMOE_GATE_DUMP=<path>`
//!   and passed in `STREAMMOE_GATE_DUMP_IN=<path>`. Any id difference
//!   is reported with the CPU probabilities around the cut, and must
//!   come from a tie within float rounding there.

use metal::{Buffer, MTLResourceOptions, NSUInteger};
use streammoe::riir::MetalContext;
use streammoe::riir::moe::chain::encode_route_chain;
use streammoe::riir::moe::moe_router::{moe_router_cpu, softmax};
use streammoe::riir::variants::VARIANT;

fn buf(metal: &MetalContext, bytes: usize) -> Buffer {
    metal.device().new_buffer(bytes as NSUInteger, MTLResourceOptions::StorageModeShared)
}

/// GPU routing of one record: `(ids, params[18])`.
fn gpu_route(metal: &mut MetalContext, logits: &[f32], shared_gate: f32, k: usize) -> (Vec<i32>, Vec<f32>) {
    let l = buf(metal, logits.len() * 4);
    let g = buf(metal, 4);
    let ids = buf(metal, 64 * 4);
    let params = buf(metal, 64 * 4);
    unsafe {
        std::ptr::copy_nonoverlapping(logits.as_ptr(), l.contents() as *mut f32, logits.len());
        *(g.contents() as *mut f32) = shared_gate;
        std::ptr::write_bytes(params.contents() as *mut u8, 0xff, 64 * 4);
    }
    let queue = metal.queue_clone();
    let cmdbuf = queue.new_command_buffer();
    encode_route_chain(metal, cmdbuf, &l, &g, &ids, &params, k as u32, VARIANT.norm_topk_prob).expect("encode");
    cmdbuf.commit();
    cmdbuf.wait_until_completed();
    unsafe {
        (
            std::slice::from_raw_parts(ids.contents() as *const i32, k).to_vec(),
            std::slice::from_raw_parts(params.contents() as *const f32, 18).to_vec(),
        )
    }
}

struct Outcome {
    records: usize,
    same_order: usize,
    max_w_diff: f32,
    /// Records whose ids differ: (record, cpu ids, gpu ids, gap between
    /// the CPU's k-th and (k+1)-th probability).
    diffs: Vec<(usize, Vec<i32>, Vec<i32>, f32)>,
}

fn compare(metal: &mut MetalContext, records: &[(Vec<f32>, f32)], k: usize) -> Outcome {
    let mut out = Outcome { records: records.len(), same_order: 0, max_w_diff: 0.0, diffs: Vec::new() };
    for (r, (logits, sg)) in records.iter().enumerate() {
        let mut scores = logits.clone();
        let mut ci = vec![0i32; k];
        let mut cw = vec![0f32; k];
        moe_router_cpu(&mut scores, k, &mut ci, &mut cw).expect("cpu router");
        let (gi, gp) = gpu_route(metal, logits, *sg, k);
        assert_eq!(gp[16], *sg, "record {r}: shared-gate score");
        assert!(gp[k..16].iter().chain(&gp[17..18]).all(|&x| x == 0.0), "record {r}: params not zeroed: {gp:?}");
        if gi == ci {
            out.same_order += 1;
            for s in 0..k {
                out.max_w_diff = out.max_w_diff.max((gp[s] - cw[s]).abs());
            }
        } else {
            let mut p = logits.clone();
            softmax(&mut p).unwrap();
            p.sort_by(|a, b| b.total_cmp(a));
            out.diffs.push((r, ci, gi, p[k - 1] - p[k]));
        }
    }
    out
}

fn report(name: &str, o: &Outcome) {
    eprintln!(
        "[{name}] {} records: {} same ids in the same slots, max weight diff {:.3e}, {} differ",
        o.records,
        o.same_order,
        o.max_w_diff,
        o.diffs.len()
    );
    for (r, ci, gi, gap) in o.diffs.iter().take(20) {
        eprintln!("  record {r}: cpu {ci:?} gpu {gi:?}, k-th/(k+1)-th prob gap {gap:.3e}");
    }
}

/// xorshift; uniform in [-1, 1).
struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

#[test]
fn route_chain_matches_cpu_synthetic() {
    let v = VARIANT;
    let (n, k) = (v.num_experts, v.num_experts_per_tok);
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut records = Vec::new();
    for i in 0..200 {
        let scale = [0.5f32, 2.0, 6.0][i % 3];
        let logits: Vec<f32> = (0..n).map(|_| rng.f() * scale).collect();
        records.push((logits, rng.f() * 4.0));
    }
    // Exact ties across the cut: the CPU keeps the earlier expert.
    for i in 0..20 {
        let mut logits: Vec<f32> = (0..n).map(|_| rng.f() - 3.0).collect();
        for s in 0..k + 2 {
            logits[(i * 7 + s * 13) % n] = if s < k - 1 { 2.0 + s as f32 } else { 1.0 };
        }
        records.push((logits, 0.0));
    }
    let mut metal = MetalContext::new().expect("Metal");
    let o = compare(&mut metal, &records, k);
    report("synthetic", &o);
    assert!(o.diffs.is_empty(), "GPU routing differs from the CPU's on synthetic logits");
    assert!(o.max_w_diff <= 1e-6, "weights differ by {:.3e}", o.max_w_diff);
}

#[test]
#[ignore = "needs STREAMMOE_GATE_DUMP_IN=<dump from a decode run with STREAMMOE_GATE_DUMP>"]
fn route_chain_matches_cpu_recorded() {
    let v = VARIANT;
    let (n, k) = (v.num_experts, v.num_experts_per_tok);
    let Some(path) = std::env::var_os("STREAMMOE_GATE_DUMP_IN") else {
        eprintln!("[recorded] STREAMMOE_GATE_DUMP_IN unset; skipping");
        return;
    };
    let bytes = std::fs::read(&path).expect("read dump");
    let rec = (n + 1) * 4;
    assert_eq!(bytes.len() % rec, 0, "dump is not whole records of {} f32s", n + 1);
    let records: Vec<(Vec<f32>, f32)> = bytes
        .chunks_exact(rec)
        .map(|c| {
            let f: Vec<f32> = c.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            (f[..n].to_vec(), f[n])
        })
        .collect();
    let mut metal = MetalContext::new().expect("Metal");
    let o = compare(&mut metal, &records, k);
    report("recorded", &o);
    assert!(o.max_w_diff <= 1e-6, "weights differ by {:.3e}", o.max_w_diff);
    // A different pick is acceptable only at a tie the two softmaxes
    // round differently: CPU k-th and (k+1)-th within 1e-6.
    for (r, _, _, gap) in &o.diffs {
        assert!(*gap <= 1e-6, "record {r}: ids differ with a gap of {gap:.3e} at the cut");
    }
}
