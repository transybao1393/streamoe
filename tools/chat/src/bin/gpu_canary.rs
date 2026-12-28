//! gpu_canary — a fixed, short GPU and CPU check, run before and after
//! each benchmark run to tell a disturbed or slowed host from an engine
//! change. No model files; synthetic 4-bit weights at a3b shapes.
//!
//!   gpu_canary                  one JSON line, about 3 s
//!   gpu_canary --load SECS      light constant GPU load for SECS (a
//!                               short spin kernel every 2 ms), for
//!                               testing the GPU slow state
//!
//! The line holds medians in ms:
//! - `lm_head_busy`: the LM-head matvec (248320 × 2048, 4-bit), batched
//!   back to back, so the GPU stays busy: its peak speed.
//! - `lm_head_decode`: the same matvec after decode's load pattern
//!   (40 × (8 qkv-sized matvecs, then 1 ms of CPU work) per token).
//!   `tests/matvec_decode_bench.rs` showed this pattern slows every
//!   kernel 3–4× when the GPU's clock drops between short bursts.
//! - `layer_decode`: one layer's command buffer (8 qkv-sized matvecs)
//!   in that pattern.
//! - `token_wall`: wall time of one such token.
//! - `cpu`: an argmax over 248320 floats, 200 times (CPU speed).

use std::time::{Duration, Instant};

use metal::{Buffer, CommandBufferRef, ComputePipelineState, MTLResourceOptions, MTLSize, NSUInteger};
use streammoe::riir::backend::gpu::gpu_timing::{gpu_span, host_now};
use streammoe::riir::MetalContext;

const GROUP: u32 = 64;

struct Mat {
    out_dim: u32,
    in_dim: u32,
    buf: Buffer,
    s_off: u64,
    b_off: u64,
}

fn shared(metal: &MetalContext, bytes: usize) -> Buffer {
    metal.device().new_buffer(bytes.max(16) as NSUInteger, MTLResourceOptions::StorageModeShared)
}

/// Random packed weights, bf16 scales and biases near 0 (the values
/// don't matter, only the bytes read).
fn mat(metal: &MetalContext, seed: &mut u64, out_dim: u32, in_dim: u32) -> Mat {
    let (o, i) = (out_dim as usize, in_dim as usize);
    let w = o * i / 2;
    let s = o * (i / GROUP as usize) * 2;
    let s_off = w.next_multiple_of(16);
    let b_off = (s_off + s).next_multiple_of(16);
    let buf = shared(metal, b_off + s);
    let p = buf.contents() as *mut u32;
    for k in 0..w / 4 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        unsafe { *p.add(k) = *seed as u32 };
    }
    let h = buf.contents() as *mut u8;
    for off in [s_off, b_off] {
        let q = unsafe { h.add(off) } as *mut u16;
        for k in 0..s / 2 {
            unsafe { *q.add(k) = 0x3c00 }; // bf16 ≈ 0.0078
        }
    }
    Mat { out_dim, in_dim, buf, s_off: s_off as u64, b_off: b_off as u64 }
}

fn encode(cmd: &CommandBufferRef, pso: &ComputePipelineState, m: &Mat, x: &Buffer, out: &Buffer) {
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(pso);
    enc.set_buffer(0, Some(&m.buf), 0);
    enc.set_buffer(1, Some(&m.buf), m.s_off);
    enc.set_buffer(2, Some(&m.buf), m.b_off);
    enc.set_buffer(3, Some(x), 0);
    enc.set_buffer(4, Some(out), 0);
    enc.set_bytes(5, 4, (&m.out_dim as *const u32).cast());
    enc.set_bytes(6, 4, (&m.in_dim as *const u32).cast());
    enc.set_bytes(7, 4, (&GROUP as *const u32).cast());
    enc.dispatch_thread_groups(MTLSize::new(m.out_dim.div_ceil(8) as u64, 1, 1), MTLSize::new(256, 1, 1));
    enc.end_encoding();
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn spin_lib(metal: &MetalContext) -> ComputePipelineState {
    let src = "#include <metal_stdlib>\nusing namespace metal;\n\
        kernel void spin(device uint* o [[buffer(0)]], constant uint& n [[buffer(1)]], uint t [[thread_position_in_grid]]) {\n\
            uint a = t; for (uint i = 0; i < n; i++) { a = a * 1664525u + 1013904223u; } o[t] = a; }";
    let lib = metal.device().new_library_with_source(src, &metal::CompileOptions::new()).expect("spin kernel");
    metal.device().new_compute_pipeline_state_with_function(&lib.get_function("spin", None).unwrap()).unwrap()
}

/// A light, steady GPU load: one small spin kernel, then 2 ms asleep.
fn load(metal: &MetalContext, secs: f64) {
    let pso = spin_lib(metal);
    let sink = shared(metal, 64 * 4);
    let iters: u32 = 20_000;
    let t0 = Instant::now();
    let mut n = 0u64;
    while t0.elapsed().as_secs_f64() < secs {
        let c = metal.queue().new_command_buffer();
        let enc = c.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&sink), 0);
        enc.set_bytes(1, 4, (&iters as *const u32).cast());
        enc.dispatch_thread_groups(MTLSize::new(2, 1, 1), MTLSize::new(32, 1, 1));
        enc.end_encoding();
        c.commit();
        c.wait_until_completed();
        n += 1;
        std::thread::sleep(Duration::from_millis(2));
    }
    eprintln!("[canary] load: {n} spin kernels in {secs} s");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut metal = MetalContext::new().expect("Metal");
    if let Some(i) = args.iter().position(|a| a == "--load") {
        let secs = args.get(i + 1).and_then(|v| v.parse().ok()).expect("--load SECS");
        return load(&metal, secs);
    }
    let pso = metal.pipeline("dequant_matvec_4bit_v3").expect("v3").to_owned();
    let mut seed = 0x5eed_c0de_u64;
    let head = mat(&metal, &mut seed, 248_320, 2048);
    let layer = mat(&metal, &mut seed, 12_288, 2048);
    let x = shared(&metal, 2048 * 4);
    let out = shared(&metal, 248_320 * 4);

    // Busy: 8 LM heads per command buffer, 9 buffers back to back.
    let mut busy = Vec::new();
    for _ in 0..9 {
        let cmd = metal.queue().new_command_buffer();
        for _ in 0..8 {
            encode(cmd, &pso, &head, &x, &out);
        }
        cmd.commit();
        cmd.wait_until_completed();
        let (s, e) = gpu_span(cmd);
        busy.push((e - s) * 1e3 / 8.0);
    }

    // Decode pattern: 40 × (8 qkv matvecs, 1 ms CPU), then the LM head.
    let spin = |us: f64| {
        let t = host_now();
        while (host_now() - t) * 1e6 < us {}
    };
    let (mut head_ms, mut layer_ms, mut wall) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..12 {
        let t0 = host_now();
        for _ in 0..40 {
            let cmd = metal.queue().new_command_buffer();
            for _ in 0..8 {
                encode(cmd, &pso, &layer, &x, &out);
            }
            cmd.commit();
            cmd.wait_until_completed();
            let (s, e) = gpu_span(cmd);
            layer_ms.push((e - s) * 1e3);
            spin(1000.0);
        }
        let cmd = metal.queue().new_command_buffer();
        encode(cmd, &pso, &head, &x, &out);
        cmd.commit();
        cmd.wait_until_completed();
        let (s, e) = gpu_span(cmd);
        head_ms.push((e - s) * 1e3);
        wall.push((host_now() - t0) * 1e3);
    }

    // CPU: argmax over a vocab-sized row.
    let row: Vec<f32> = (0..248_320u32).map(|i| ((i.wrapping_mul(2_654_435_761)) >> 8) as f32).collect();
    let mut cpu = Vec::new();
    for _ in 0..5 {
        let t = Instant::now();
        let mut best = 0usize;
        for _ in 0..200 {
            best = (0..row.len()).fold(0, |b, i| if row[i] > row[b] { i } else { b });
        }
        std::hint::black_box(best);
        cpu.push(t.elapsed().as_secs_f64() * 1e3);
    }

    println!(
        "{{\"lm_head_busy\": {:.3}, \"lm_head_decode\": {:.3}, \"layer_decode\": {:.4}, \"token_wall\": {:.2}, \"cpu\": {:.2}}}",
        median(&mut busy[1..]),
        median(&mut head_ms[2..]),
        median(&mut layer_ms[80..]),
        median(&mut wall[2..]),
        median(&mut cpu),
    );
}
