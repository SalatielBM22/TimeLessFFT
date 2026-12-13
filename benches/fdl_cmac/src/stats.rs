// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! SplitMix64 Fisher-Yates RNG and median BCa 95% bootstrap CI (Efron 1987, B = 2000),
//! copied from `benches/compare_rs` so this harness builds without the C/C++ FFI stack.

pub const BOOTSTRAP_B: usize = 2000;

/// Deterministic SplitMix64 PRNG for Fisher-Yates interleaving and BCa bootstrap.
#[derive(Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Standard normal CDF Phi(x) via Abramowitz & Stegun 7.1.26 (< 1.5e-7 error).
fn norm_cdf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let z = x.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-z * z).exp();
    0.5 * (1.0 + sign * y)
}

/// Standard normal quantile Phi^{-1}(p) via Acklam's rational approximation (< 1.15e-9 error).
fn norm_inv(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383_577_518_672_69e2,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

fn sorted_median(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// `(median, ci95_low, ci95_high)` of `samples` via the BCa bootstrap of the median.
pub fn median_bca(samples: &[f64], seed: u64) -> (f64, f64, f64) {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let median = sorted_median(&sorted);
    if n < 3 {
        return (median, sorted[0], sorted[n - 1]);
    }
    let mut rng = Rng::new(seed ^ 0xB007_57A9_CAFE_BABE);
    let mut boot = Vec::with_capacity(BOOTSTRAP_B);
    let mut sample = vec![0.0f64; n];
    for _ in 0..BOOTSTRAP_B {
        for slot in &mut sample {
            *slot = samples[rng.next_usize(n)];
        }
        sample.sort_by(|a, b| a.total_cmp(b));
        boot.push(sorted_median(&sample));
    }
    boot.sort_by(|a, b| a.total_cmp(b));
    let less = boot.iter().filter(|&&v| v < median).count() as f64;
    let eq = boot.iter().filter(|&&v| v == median).count() as f64;
    let b = BOOTSTRAP_B as f64;
    let z0 = norm_inv(((less + 0.5 * eq) / b).clamp(0.5 / b, 1.0 - 0.5 / b));

    // Jackknife acceleration.
    let jack: Vec<f64> = (0..n)
        .map(|i| {
            let sub: Vec<f64> = sorted
                .iter()
                .enumerate()
                .filter_map(|(j, &v)| (j != i).then_some(v))
                .collect();
            sorted_median(&sub)
        })
        .collect();
    let j_mean = jack.iter().sum::<f64>() / n as f64;
    let (num, den2) = jack.iter().fold((0.0, 0.0), |(s3, s2), &jv| {
        let d = j_mean - jv;
        (s3 + d * d * d, s2 + d * d)
    });
    let accel = if den2 > 1e-30 {
        num / (6.0 * den2.powf(1.5))
    } else {
        0.0
    };

    const Z: f64 = 1.959_963_984_540_054;
    let bca_q = |z: f64, fallback: f64| {
        let denom = 1.0 - accel * (z0 + z);
        if denom.abs() < 1e-9 || !denom.is_finite() {
            fallback
        } else {
            norm_cdf(z0 + (z0 + z) / denom).clamp(0.0, 1.0)
        }
    };
    let lo = sorted_quantile(&boot, bca_q(-Z, 0.025)).min(median);
    let hi = sorted_quantile(&boot, bca_q(Z, 0.975)).max(median);
    (median, lo, hi)
}
