// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Multi-partition FDL complex multiply-accumulate (issue #52):
//! - unit-scale (`scaling == 1.0`, pre-scaled IR) 4-FMA fast path vs. general `scaling = 2 / N`
//!   on the unordered and the ordered SoA layouts, checked against a direct `f64` circular
//!   convolution sum;
//! - ordered SoA DC / Nyquist isolation from `NaN` / `Inf` in unused imaginary slots;
//! - slice-length validation.
//!
//! Covers `order = 1..=16`, `f32`/`f64`, `detect_level()`, `Level::baseline()`, and
//! `Level::Sse4_2` on `x86_64`.

use fearless_simd::Level;
use timeless_fft::{FftError, Float, FloatSimdSealed, Rfft, detect_level};

const PARTITIONS: usize = 3;

fn test_levels() -> Vec<Level> {
    let base = vec![detect_level(), Level::baseline()];
    #[cfg(target_arch = "x86_64")]
    if let Some(sse42) = detect_level().as_sse4_2() {
        return [base, vec![Level::Sse4_2(sse42)]].concat();
    }
    base
}

fn gen_real_signal<F: Float>(n: usize, seed: u64) -> Vec<F> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            F::from_f64(2.0 * u - 1.0)
        })
        .collect()
}

fn eps<F: Float>() -> f64 {
    if F::IS_F32 {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    }
}

fn rel_l2<F: Float>(a: &[F], b: &[F]) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let d = x.to_f64() - y.to_f64();
        num += d * d;
        den += y.to_f64() * y.to_f64();
    }
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

/// `sum_p x_p (*) h_p` (circular, length `n`) in `f64`.
fn direct_fdl(xs: &[Vec<f64>], hs: &[Vec<f64>], n: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; n];
    for (x, h) in xs.iter().zip(hs) {
        for (i, yi) in y.iter_mut().enumerate() {
            *yi += (0..n).map(|j| x[j] * h[(i + n - j) & (n - 1)]).sum::<f64>();
        }
    }
    y
}

struct Fdl<F> {
    xs: Vec<Vec<F>>,
    hs: Vec<Vec<F>>,
    scale: F,
}

fn fdl_inputs<F: Float>(order: usize) -> Fdl<F> {
    let n = 1usize << order;
    let xs = (0..PARTITIONS)
        .map(|p| gen_real_signal::<F>(n, 0x5200 + (order * 8 + p) as u64))
        .collect();
    let hs = (0..PARTITIONS)
        .map(|p| gen_real_signal::<F>(n, 0x5280 + (order * 8 + p) as u64))
        .collect();
    let scale = F::from_f64(2.0 / n as f64);
    Fdl { xs, hs, scale }
}

fn check_against_direct<F: Float>(fdl: &Fdl<F>, y: &[F], what: &str, order: usize, level: Level) {
    let n = 1usize << order;
    let to64 = |v: &Vec<F>| v.iter().map(|x| x.to_f64()).collect::<Vec<_>>();
    let xs: Vec<_> = fdl.xs.iter().map(to64).collect();
    let hs: Vec<_> = fdl.hs.iter().map(to64).collect();
    let y_ref: Vec<F> = direct_fdl(&xs, &hs, n)
        .into_iter()
        .map(F::from_f64)
        .collect();
    let err = rel_l2(y, &y_ref);
    let tol = 128.0 * eps::<F>() * (order.max(1) as f64).sqrt();
    assert!(
        err <= tol,
        "{what} vs direct: order={order} level={level:?} err={err:.3e} tol={tol:.3e}"
    );
}

fn verify_unordered<F: Float + FloatSimdSealed>(order: usize, level: Level) {
    let n = 1usize << order;
    let fdl = fdl_inputs::<F>(order);
    let mut rfft = Rfft::<F>::with_level(order, level);
    let (mut acc_unit, mut acc_gen) = (vec![F::ZERO; n], vec![F::ZERO; n]);
    let (mut a, mut b) = (vec![F::ZERO; n], vec![F::ZERO; n]);
    for (x, h) in fdl.xs.iter().zip(&fdl.hs) {
        rfft.forward_unordered(x, &mut a);
        rfft.forward_unordered(h, &mut b);
        rfft.zconvolve_accumulate(&a, &b, &mut acc_gen, fdl.scale);
        let b_pre: Vec<F> = b.iter().map(|&v| v * fdl.scale).collect();
        rfft.zconvolve_accumulate(&a, &b_pre, &mut acc_unit, F::from_f64(1.0));
    }
    let err = rel_l2(&acc_unit, &acc_gen);
    let tol = 16.0 * eps::<F>();
    assert!(
        err <= tol,
        "unordered unit vs general: order={order} level={level:?} err={err:.3e} tol={tol:.3e}"
    );
    if order <= 10 {
        let mut y = vec![F::ZERO; n];
        rfft.backward_unordered(&acc_unit, &mut y);
        check_against_direct(&fdl, &y, "unordered unit-scale FDL", order, level);
    }
}

fn verify_ordered_soa<F: Float + FloatSimdSealed>(order: usize, level: Level) {
    let n = 1usize << order;
    let len = n / 2 + 1;
    let fdl = fdl_inputs::<F>(order);
    let mut rfft = Rfft::<F>::with_level(order, level);
    let zeros = || vec![F::ZERO; len];
    let (mut unit_re, mut unit_im, mut gen_re, mut gen_im) = (zeros(), zeros(), zeros(), zeros());
    let (mut a_re, mut a_im, mut b_re, mut b_im) = (zeros(), zeros(), zeros(), zeros());
    for (x, h) in fdl.xs.iter().zip(&fdl.hs) {
        rfft.forward_soa(x, &mut a_re, &mut a_im);
        rfft.forward_soa(h, &mut b_re, &mut b_im);
        rfft.zconvolve_accumulate_soa(
            &a_re,
            &a_im,
            &b_re,
            &b_im,
            &mut gen_re,
            &mut gen_im,
            fdl.scale,
        );
        let pre = |v: &[F]| v.iter().map(|&s| s * fdl.scale).collect::<Vec<F>>();
        let (bs_re, bs_im) = (pre(&b_re), pre(&b_im));
        rfft.zconvolve_accumulate_soa(
            &a_re,
            &a_im,
            &bs_re,
            &bs_im,
            &mut unit_re,
            &mut unit_im,
            F::from_f64(1.0),
        );
    }
    let cat = |re: &[F], im: &[F]| [re, im].concat();
    let err = rel_l2(&cat(&unit_re, &unit_im), &cat(&gen_re, &gen_im));
    let tol = 16.0 * eps::<F>();
    assert!(
        err <= tol,
        "ordered SoA unit vs general: order={order} level={level:?} err={err:.3e} tol={tol:.3e}"
    );
    if order <= 10 {
        let mut y = vec![F::ZERO; n];
        rfft.backward_soa(&unit_re, &unit_im, &mut y);
        check_against_direct(&fdl, &y, "ordered SoA unit-scale FDL", order, level);
    }
}

fn verify_nonfinite_isolation<F: Float + FloatSimdSealed>(order: usize, level: Level) {
    let n = 1usize << order;
    let half = n / 2;
    let fdl = fdl_inputs::<F>(order);
    let mut rfft = Rfft::<F>::with_level(order, level);
    let mut a = (vec![F::ZERO; half + 1], vec![F::ZERO; half + 1]);
    let mut b = (vec![F::ZERO; half + 1], vec![F::ZERO; half + 1]);
    rfft.forward_soa(&fdl.xs[0], &mut a.0, &mut a.1);
    rfft.forward_soa(&fdl.hs[0], &mut b.0, &mut b.1);

    for scaling in [F::from_f64(1.0), fdl.scale] {
        let mut clean = (vec![F::ZERO; half + 1], vec![F::ZERO; half + 1]);
        rfft.zconvolve_accumulate_soa(&a.0, &a.1, &b.0, &b.1, &mut clean.0, &mut clean.1, scaling);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY].map(F::from_f64) {
            let (mut pa, mut pb) = (a.1.clone(), b.1.clone());
            for k in [0, half] {
                pa[k] = bad;
                pb[k] = bad;
            }
            let mut acc = (vec![F::ZERO; half + 1], vec![F::ZERO; half + 1]);
            acc.1[0] = bad;
            acc.1[half] = bad;
            rfft.zconvolve_accumulate_soa(&a.0, &pa, &b.0, &pb, &mut acc.0, &mut acc.1, scaling);
            let same = |x: &[F], y: &[F]| x.iter().zip(y).all(|(p, q)| p.to_f64() == q.to_f64());
            assert!(
                same(&acc.0, &clean.0) && same(&acc.1, &clean.1),
                "non-finite DC/Nyquist imag leaked: order={order} level={level:?}"
            );
            assert!(acc.1[0].to_f64() == 0.0 && acc.1[half].to_f64() == 0.0);
        }
    }
}

#[test]
fn unordered_unit_scale_fast_path_matches_general_orders_1_to_16() {
    for level in test_levels() {
        for order in 1..=16 {
            verify_unordered::<f32>(order, level);
            verify_unordered::<f64>(order, level);
        }
    }
}

#[test]
fn ordered_soa_cmac_unit_and_general_orders_1_to_16() {
    for level in test_levels() {
        for order in 1..=16 {
            verify_ordered_soa::<f32>(order, level);
            verify_ordered_soa::<f64>(order, level);
        }
    }
}

#[test]
fn ordered_soa_cmac_ignores_nonfinite_dc_nyquist_imag() {
    for level in test_levels() {
        for order in 1..=16 {
            verify_nonfinite_isolation::<f32>(order, level);
            verify_nonfinite_isolation::<f64>(order, level);
        }
    }
}

#[test]
fn ordered_soa_cmac_rejects_short_slices() {
    let rfft = Rfft::<f32>::new(6);
    let len = rfft.spectrum_size();
    let ok = vec![0.0f32; len];
    let short = vec![0.0f32; len - 1];
    let names = ["a_re", "a_im", "b_re", "b_im", "acc_re", "acc_im"];
    for (bad, name) in names.iter().enumerate() {
        let pick = |i: usize| if i == bad { short.clone() } else { ok.clone() };
        let (mut acc_re, mut acc_im) = (pick(4), pick(5));
        let err = rfft
            .try_zconvolve_accumulate_soa(
                &pick(0),
                &pick(1),
                &pick(2),
                &pick(3),
                &mut acc_re,
                &mut acc_im,
                1.0,
            )
            .unwrap_err();
        assert_eq!(
            err,
            FftError::LengthMismatch {
                buffer: name,
                expected: len,
                actual: len - 1,
            }
        );
    }
}
