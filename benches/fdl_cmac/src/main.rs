// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Multi-partition FDL complex multiply-accumulate benchmark (issue #52).
//!
//! Per `(precision, N, P)` case, two independently allocated FDLs `A` and `B` each run
//! `for p in 0..P { zconvolve_accumulate(X[p], H[p], acc, s) }` with `s = 2 / N` (`gen`,
//! general kernel) and `s = 1` (`unit`, 4-FMA kernel; timing does not depend on whether `H`
//! was pre-scaled, so both share one buffer set and the pair isolates the kernel). Each
//! round runs the four `(FDL, s)` variants in Fisher-Yates order. Paired per-round ratios
//! `gen / unit` (both FDLs) and `B / A` (A/A band) get median BCa 95% CIs; a case is `GAIN`
//! (`LOSS`) only when the speedup CI clears the A/A band.
//!
//! usage: `fdl_cmac [--rounds 31] [--ms 4]` (pin with `taskset`).

mod stats;

use std::hint::black_box;
use std::time::Instant;

use stats::{Rng, median_bca};
use timeless_fft::{Float, FloatSimdSealed, Rfft, detect_level};

type Runner = Box<dyn FnMut(usize, bool) -> f64>;

fn signal<F: Float>(n: usize, seed: u64) -> Vec<F> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            F::from_f64(((s >> 11) as f64) / ((1u64 << 52) as f64) - 1.0)
        })
        .collect()
}

/// One FDL with its own plan and buffers; `runner(blocks, unit)` returns seconds per block.
fn fdl<F: Float + FloatSimdSealed>(order: usize, parts: usize) -> Runner {
    let n = 1usize << order;
    let mut rfft = Rfft::<F>::new(order);
    let scale = F::from_f64(2.0 / n as f64);
    let mut x = vec![F::ZERO; parts * n];
    let mut h = vec![F::ZERO; parts * n];
    for (p, (xp, hp)) in x.chunks_exact_mut(n).zip(h.chunks_exact_mut(n)).enumerate() {
        rfft.forward_unordered(&signal::<F>(n, 2 * p as u64), xp);
        rfft.forward_unordered(&signal::<F>(n, 2 * p as u64 + 1), hp);
    }
    let mut acc = vec![F::ZERO; n];
    Box::new(move |blocks, unit| {
        let s = if unit { F::from_f64(1.0) } else { scale };
        acc.fill(F::ZERO);
        let t0 = Instant::now();
        for _ in 0..blocks {
            for (xp, hp) in x.chunks_exact(n).zip(h.chunks_exact(n)) {
                rfft.zconvolve_accumulate(black_box(xp), black_box(hp), &mut acc, s);
            }
            black_box(&mut acc);
        }
        t0.elapsed().as_secs_f64() / blocks as f64
    })
}

fn variants<F: Float + FloatSimdSealed>(order: usize, parts: usize) -> [Runner; 2] {
    [fdl::<F>(order, parts), fdl::<F>(order, parts)]
}

fn run_case(label: &str, order: usize, parts: usize, v: &mut [Runner; 2], cfg: (usize, f64)) {
    let (rounds, target_s) = cfg;
    v.iter_mut().for_each(|r| {
        r(2, false);
        r(2, true);
    });
    let blocks = ((target_s / v[0](4, false)).ceil() as usize).max(1);
    let mut t: [Vec<f64>; 4] = Default::default();
    let seed = ((order as u64) << 32) ^ ((parts as u64) << 8) ^ label.len() as u64;
    let mut rng = Rng::new(seed);
    let mut idx = [0usize, 1, 2, 3];
    for _ in 0..rounds {
        rng.shuffle(&mut idx);
        for &i in &idx {
            t[i].push(v[i / 2](blocks, i % 2 == 1));
        }
    }
    // t[0] = A gen, t[1] = A unit, t[2] = B gen, t[3] = B unit
    let ratio =
        |a: usize, b: usize| -> Vec<f64> { (0..rounds).map(|r| t[a][r] / t[b][r]).collect() };
    let (sp, sp_lo, sp_hi) = median_bca(&[ratio(0, 1), ratio(2, 3)].concat(), seed);
    let (_, ga_lo, ga_hi) = median_bca(&ratio(2, 0), seed ^ 1);
    let (_, ua_lo, ua_hi) = median_bca(&ratio(3, 1), seed ^ 2);
    let band = [ga_hi - 1.0, 1.0 - ga_lo, ua_hi - 1.0, 1.0 - ua_lo]
        .into_iter()
        .fold(0.0f64, f64::max);
    let verdict = if sp_lo - 1.0 > band {
        "GAIN"
    } else if 1.0 - sp_hi > band {
        "LOSS"
    } else {
        "NEUTRAL"
    };
    let med_ns = |i: usize| median_bca(&t[i], seed ^ 3).0 * 1e9;
    println!(
        "{label},{},{parts},{:.0},{:.0},{sp:.4},{sp_lo:.4},{sp_hi:.4},{:.4},{verdict}",
        1usize << order,
        med_ns(0),
        med_ns(1),
        band,
    );
}

fn arg<T: std::str::FromStr>(args: &[String], name: &str) -> Option<T> {
    let i = args.iter().position(|a| a == name)?;
    args.get(i + 1)?.parse().ok()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let rounds = arg(&args, "--rounds").unwrap_or(31usize);
    let target_s = arg(&args, "--ms").unwrap_or(4.0f64) * 1e-3;
    println!(
        "# level={:?} rounds={rounds} target_ms={}",
        detect_level(),
        target_s * 1e3
    );
    println!("precision,n,partitions,gen_ns,unit_ns,speedup,speedup_lo,speedup_hi,aa_band,verdict");
    for order in [9usize, 11, 13, 14] {
        for parts in [16usize, 32, 64, 128] {
            run_case(
                "f32",
                order,
                parts,
                &mut variants::<f32>(order, parts),
                (rounds, target_s),
            );
            run_case(
                "f64",
                order,
                parts,
                &mut variants::<f64>(order, parts),
                (rounds, target_s),
            );
        }
    }
}
