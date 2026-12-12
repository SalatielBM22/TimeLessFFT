// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Short, bounded runtime measurement for [`crate::PlanMode::Measure`].
//!
//! Runs interleaved warmup + timed rounds on temporary buffers discarded before
//! returning, staying within a `< ~20 ms` wall-clock budget per plan.

use alloc::vec;
use alloc::vec::Vec;
use core::hint::black_box;
use fearless_simd::Level;
use std::time::{Duration, Instant};

use crate::api::FloatSimdSealed;
use crate::api::cfft::Cfft;
use crate::api::rfft::Rfft;
use crate::plan::tuning::ArchTuning;
use crate::plan::wisdom::{CfftSchedule, RfftSchedule};
use crate::simd::level_uses_256;
use crate::types::{Complex, Float};

const MEASURE_BUDGET: Duration = Duration::from_millis(18);
const MAX_ROUNDS: usize = 7;
const MIN_ROUNDS: usize = 3;

fn median_nanos(samples: &mut [u128]) -> u128 {
    samples.sort_unstable();
    let n = samples.len();
    if n == 0 {
        return u128::MAX;
    }
    if n % 2 == 1 {
        samples[n / 2]
    } else {
        samples[n / 2 - 1] / 2 + samples[n / 2] / 2
    }
}

fn cfft_candidates<F: Float>(order: usize, level: Level) -> &'static [CfftSchedule] {
    if !level_uses_256(level) {
        return &[];
    }
    if cfg!(target_arch = "x86_64") && F::IS_F32 && order == 6 {
        return &[CfftSchedule::Order6Interleaved, CfftSchedule::Order6AoSoA];
    }
    if cfg!(target_arch = "x86_64")
        && ((!F::IS_F32 && (12..=15).contains(&order)) || (F::IS_F32 && (13..=15).contains(&order)))
    {
        return &[
            CfftSchedule::Stockham256 { quad_pad: true },
            CfftSchedule::Stockham256 { quad_pad: false },
            CfftSchedule::Bailey256 { batch: 1 },
            CfftSchedule::Bailey256 { batch: 2 },
        ];
    }
    if order >= 16 {
        return &[
            CfftSchedule::Bailey256 { batch: 1 },
            CfftSchedule::Bailey256 { batch: 2 },
        ];
    }
    &[]
}

fn inner_iters_for_order(order: usize) -> usize {
    match order {
        0..=8 => 64,
        9..=11 => 16,
        12..=13 => 4,
        14..=15 => 2,
        _ => 1,
    }
}

/// Measures candidate CFFT schedules and returns the lowest-median winner.
pub(crate) fn measure_cfft_schedule<F: Float + FloatSimdSealed>(
    order: usize,
    level: Level,
    base_tuning: ArchTuning,
) -> CfftSchedule {
    let candidates = cfft_candidates::<F>(order, level);
    if candidates.len() < 2 {
        return CfftSchedule::Default;
    }

    let mut plans: Vec<(CfftSchedule, Cfft<F>)> = Vec::with_capacity(candidates.len());
    for &cand in candidates {
        let tuning = cand.apply_to_tuning::<F>(order, base_tuning);
        if let Ok(plan) = Cfft::<F>::try_from_tuning(order, level, tuning, cand) {
            plans.push((cand, plan));
        }
    }
    if plans.len() < 2 {
        return CfftSchedule::Default;
    }

    let n = 1usize << order;
    let mut input = Vec::with_capacity(n);
    for i in 0..n {
        let re = F::from_f64(((i.wrapping_mul(17) & 255) as f64 - 128.0) * (1.0 / 256.0));
        let im = F::from_f64(((i.wrapping_mul(31) & 255) as f64 - 128.0) * (1.0 / 256.0));
        input.push(Complex::new(re, im));
    }
    let mut output = vec![Complex::new(F::ZERO, F::ZERO); n];

    // Warmup every candidate once.
    for (_, plan) in &mut plans {
        plan.forward_aos(&input, &mut output);
        black_box(&output);
    }

    let iters = inner_iters_for_order(order);
    let mut timings: Vec<Vec<u128>> = vec![Vec::with_capacity(MAX_ROUNDS); plans.len()];
    let start_total = Instant::now();

    for round in 0..MAX_ROUNDS {
        if round >= MIN_ROUNDS && start_total.elapsed() >= MEASURE_BUDGET {
            break;
        }
        // Rotate starting index across rounds to reduce ordering bias.
        let k = plans.len();
        for step in 0..k {
            let idx = (step + round) % k;
            let t0 = Instant::now();
            for _ in 0..iters {
                plans[idx]
                    .1
                    .forward_aos(black_box(&input), black_box(&mut output));
            }
            let dt = t0.elapsed().as_nanos();
            timings[idx].push(dt);
        }
    }

    let mut best_idx = 0usize;
    let mut best_med = u128::MAX;
    for (idx, samples) in timings.iter_mut().enumerate() {
        let med = median_nanos(samples);
        if med < best_med {
            best_med = med;
            best_idx = idx;
        }
    }
    plans[best_idx].0
}

/// Measures candidate RFFT schedules (`NativeRfft` vs `CfftBacked`) for `order = 12..=16`.
pub(crate) fn measure_rfft_schedule<F: Float + FloatSimdSealed>(
    order: usize,
    level: Level,
    base_tuning: ArchTuning,
) -> RfftSchedule {
    if !(12..=16).contains(&order) {
        return RfftSchedule::Default;
    }

    let candidates = [RfftSchedule::NativeRfft, RfftSchedule::CfftBacked];
    let mut plans: Vec<(RfftSchedule, Rfft<F>)> = Vec::with_capacity(candidates.len());
    for cand in candidates {
        if let Ok(plan) = Rfft::<F>::try_from_schedule(order, level, base_tuning, cand) {
            plans.push((cand, plan));
        }
    }
    if plans.len() < 2 {
        return RfftSchedule::Default;
    }

    let n = 1usize << order;
    let mut input = Vec::with_capacity(n);
    for i in 0..n {
        input.push(F::from_f64(
            ((i.wrapping_mul(29) & 255) as f64 - 128.0) * (1.0 / 256.0),
        ));
    }
    let mut output = vec![Complex::new(F::ZERO, F::ZERO); n / 2 + 1];

    for (_, plan) in &mut plans {
        plan.forward_aos(&input, &mut output);
        black_box(&output);
    }

    let iters = inner_iters_for_order(order);
    let mut timings: Vec<Vec<u128>> = vec![Vec::with_capacity(MAX_ROUNDS); plans.len()];
    let start_total = Instant::now();

    for round in 0..MAX_ROUNDS {
        if round >= MIN_ROUNDS && start_total.elapsed() >= MEASURE_BUDGET {
            break;
        }
        let k = plans.len();
        for step in 0..k {
            let idx = (step + round) % k;
            let t0 = Instant::now();
            for _ in 0..iters {
                plans[idx]
                    .1
                    .forward_aos(black_box(&input), black_box(&mut output));
            }
            let dt = t0.elapsed().as_nanos();
            timings[idx].push(dt);
        }
    }

    let mut best_idx = 0usize;
    let mut best_med = u128::MAX;
    for (idx, samples) in timings.iter_mut().enumerate() {
        let med = median_nanos(samples);
        if med < best_med {
            best_med = med;
            best_idx = idx;
        }
    }
    plans[best_idx].0
}
