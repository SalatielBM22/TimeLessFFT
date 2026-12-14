// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! RFFT schedule ablation (#37 H-D3b): RFFT `Deterministic` schedule vs forced `native-rfft` (via Wisdom),
//! same binary, 4 independently allocated plans per case (D, N, D', N'), forward_aos (or backward_aos with `--backward`),
//! 31 Fisher-Yates rounds, median BCa 95% CI of paired per-round ratios.
#[path = "../../fdl_cmac/src/stats.rs"]
mod stats;
use stats::{Rng, median_bca};
use std::hint::black_box;
use std::time::Instant;
use timeless_fft::{Complex, Float, FloatSimdSealed, PlanMode, Rfft, Wisdom, detect_level};

fn plan<F: Float + FloatSimdSealed>(order: usize, native: bool) -> Rfft<F> {
    let level = detect_level();
    if !native {
        return Rfft::<F>::with_plan(order, level, PlanMode::Deterministic, None);
    }
    let fp = Wisdom::new().arch_fingerprint().to_string();
    let ty = if F::IS_F32 { "f32" } else { "f64" };
    let text = format!("timeless-fft-wisdom-v1\narch {fp}\nrfft {ty} {order} 128 native-rfft\n");
    let mut w = Wisdom::from_text(&text).expect("wisdom");
    Rfft::<F>::with_plan(order, level, PlanMode::Deterministic, Some(&mut w))
}

fn case<F: Float + FloatSimdSealed>(order: usize, rounds: usize, target_s: f64) {
    let n = 1usize << order;
    let x: Vec<F> = (0..n)
        .map(|i| F::from_f64(((i * 7919) % 1000) as f64 / 500.0 - 1.0))
        .collect();
    let mut plans: Vec<(Rfft<F>, Vec<Complex<F>>)> = [false, true, false, true]
        .iter()
        .map(|&nat| {
            (
                plan::<F>(order, nat),
                vec![Complex::new(F::ZERO, F::ZERO); n / 2 + 1],
            )
        })
        .collect();
    let names: Vec<&str> = plans.iter().map(|p| p.0.selected_schedule_name()).collect();
    let backward = std::env::args().any(|a| a == "--backward");
    let mut spec = vec![Complex::new(F::ZERO, F::ZERO); n / 2 + 1];
    plans[0].0.forward_aos(&x, &mut spec);
    let mut y = vec![F::ZERO; n];
    let mut run = |i: usize, reps: usize| {
        let (r, out) = &mut plans[i];
        let t0 = Instant::now();
        for _ in 0..reps {
            if backward {
                r.backward_aos(black_box(&spec), black_box(&mut y));
            } else {
                r.forward_aos(black_box(&x), black_box(out));
            }
        }
        t0.elapsed().as_secs_f64() / reps as f64
    };
    for i in 0..4 {
        run(i, 3);
    }
    let reps = ((target_s / run(0, 8)).ceil() as usize).max(1);
    let mut t: [Vec<f64>; 4] = Default::default();
    let seed = (order as u64) << 8 | F::IS_F32 as u64;
    let mut rng = Rng::new(seed);
    let mut idx = [0usize, 1, 2, 3];
    for _ in 0..rounds {
        rng.shuffle(&mut idx);
        for &i in &idx {
            t[i].push(run(i, reps));
        }
    }
    let r = |a: usize, b: usize| -> Vec<f64> { (0..rounds).map(|k| t[a][k] / t[b][k]).collect() };
    let (sp, lo, hi) = median_bca(&[r(0, 1), r(2, 3)].concat(), seed);
    let band = [r(2, 0), r(3, 1)]
        .iter()
        .map(|v| {
            let (_, l, h) = median_bca(v, seed ^ 7);
            (h - 1.0).max(1.0 - l)
        })
        .fold(0.0f64, f64::max);
    let flops = 2.5 * n as f64 * order as f64;
    let gf = |i: usize| flops / median_bca(&t[i], 1).0 / 1e9;
    let verdict = if lo - 1.0 > band {
        "NATIVE_WINS"
    } else if 1.0 - hi > band {
        "DEFAULT_WINS"
    } else {
        "SAME"
    };
    println!(
        "{},{n},{},{},{:.3},{:.3},{sp:.4},{lo:.4},{hi:.4},{band:.4},{verdict}",
        if F::IS_F32 { "f32" } else { "f64" },
        names[0],
        names[1],
        gf(0),
        gf(1)
    );
}

fn main() {
    println!(
        "# level={:?}; ratio = default_time / native_time (>1: native faster)",
        detect_level()
    );
    println!(
        "precision,n,default_sched,forced_sched,default_gflops,native_gflops,ratio,lo,hi,aa_band,verdict"
    );
    for order in [13usize, 14, 15, 16] {
        case::<f64>(order, 31, 10e-3);
    }
    for order in [14usize, 15, 16] {
        case::<f32>(order, 31, 10e-3);
    }
}
