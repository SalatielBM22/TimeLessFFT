// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22
//
// O(N log N) algebraic FFT verifier based on:
// - F. Ergün (1995), "Testing multivariate linear functions: Overcoming the generator bottleneck"
//   (linearity, unit impulse, and circular shift identities — uniquely characterizing the DFT).
// - J. C. Schatzman (1996), "Accuracy of the Discrete Fourier Transform and the Fast Fourier Transform"
//   (RMS relative error bound O(eps * sqrt(log2 N))).

use core::f64::consts::TAU;
use timeless_fft::{Cfft, Complex, Rfft};

/// Deterministic SplitMix64 PRNG (zero external dependencies).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_signed(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        let u = (bits as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }
}

/// 5 BMOA stress families for real/complex signals.
#[derive(Clone, Copy, Debug)]
enum StressFamily {
    Broadband,
    ImpulseShifted,
    Multitone,
    StepRampDc,
    HighDynamicRange,
}

const FAMILIES: [StressFamily; 5] = [
    StressFamily::Broadband,
    StressFamily::ImpulseShifted,
    StressFamily::Multitone,
    StressFamily::StepRampDc,
    StressFamily::HighDynamicRange,
];

fn gen_real_signal(n: usize, family: StressFamily, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    match family {
        StressFamily::Broadband => (0..n).map(|_| rng.next_signed()).collect(),
        StressFamily::ImpulseShifted => {
            let mut v = vec![0.0; n];
            let pos = (rng.next_u64() as usize) % n;
            v[pos] = 1.0;
            v[(pos + n / 3 + 1) % n] = -0.75;
            v
        }
        StressFamily::Multitone => {
            let nf = n as f64;
            (0..n)
                .map(|i| {
                    let t = (i as f64) / nf;
                    0.7 * (TAU * 1.0 * t + 0.2).sin()
                        + 0.4 * (TAU * ((n / 4).max(1) as f64) * t - 0.5).cos()
                        - 0.25 * (TAU * ((n / 3).max(1) as f64) * t + 1.1).sin()
                })
                .collect()
        }
        StressFamily::StepRampDc => {
            let half = n / 2;
            (0..n)
                .map(|i| {
                    let base = if i < half { 1.5 } else { -0.5 };
                    base + (i as f64) / (n as f64)
                })
                .collect()
        }
        StressFamily::HighDynamicRange => (0..n)
            .map(|i| match i % 4 {
                0 => 1e3 * rng.next_signed(),
                1 => 1e-3 * rng.next_signed(),
                2 => 1e-6 * rng.next_signed(),
                _ => rng.next_signed(),
            })
            .collect(),
    }
}

fn gen_complex_signal(n: usize, family: StressFamily, seed: u64) -> Vec<Complex<f64>> {
    let re = gen_real_signal(n, family, seed);
    let im = gen_real_signal(n, family, seed ^ 0xA5A5_5A5A_1234_5678);
    re.into_iter()
        .zip(im)
        .map(|(r, i)| Complex::new(r, i))
        .collect()
}

fn rms_rel_err_complex(dut: &[Complex<f64>], reference: &[Complex<f64>]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (a, b) in dut.iter().zip(reference.iter()) {
        let dr = a.re - b.re;
        let di = a.im - b.im;
        num += dr * dr + di * di;
        den += b.re * b.re + b.im * b.im;
    }
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

fn rms_rel_err_real(dut: &[f64], reference: &[f64]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&a, &b) in dut.iter().zip(reference.iter()) {
        let d = a - b;
        num += d * d;
        den += b * b;
    }
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

/// Schatzman (1996) O(eps * sqrt(log2 N)) calibrated RMS threshold.
fn schatzman_tol_f32(order: usize, factor: f64) -> f64 {
    let eps = f32::EPSILON as f64;
    factor * eps * (order.max(1) as f64).sqrt()
}

fn schatzman_tol_f64(order: usize, factor: f64) -> f64 {
    let eps = f64::EPSILON;
    factor * eps * (order.max(1) as f64).sqrt()
}

fn verify_cfft_ergun_f32(order: usize, families: &[StressFamily]) {
    let n = 1usize << order;
    let mut fft = Cfft::<f32>::new(order);
    let tol = schatzman_tol_f32(order, 24.0);

    // 1. Unit impulse: FFT(delta_0) == 1
    let mut delta = vec![Complex::new(0.0f32, 0.0); n];
    delta[0] = Complex::new(1.0, 0.0);
    let mut out_delta = vec![Complex::default(); n];
    fft.forward_aos(&delta, &mut out_delta);
    let dut_d: Vec<Complex<f64>> = out_delta
        .iter()
        .map(|z| Complex::new(z.re as f64, z.im as f64))
        .collect();
    let ref_d = vec![Complex::new(1.0f64, 0.0); n];
    let err_imp = rms_rel_err_complex(&dut_d, &ref_d);
    assert!(
        err_imp <= tol,
        "Cfft<f32> N={n} impulse err={err_imp:.3e} > {tol:.3e}"
    );

    // 2. Linearity + 3. Circular Shift across 5 BMOA stress families
    let alpha = 0.731_25f32;
    let beta = -1.187_5f32;
    let mut fx = vec![Complex::default(); n];
    let mut fy = vec![Complex::default(); n];
    let mut fxy = vec![Complex::default(); n];
    let mut fshift = vec![Complex::default(); n];

    for (fi, &family) in families.iter().enumerate() {
        let x64 = gen_complex_signal(n, family, 0x1000 + (order as u64) * 31 + fi as u64);
        let y64 = gen_complex_signal(n, family, 0x2000 + (order as u64) * 37 + fi as u64);
        let x: Vec<Complex<f32>> = x64
            .iter()
            .map(|z| Complex::new(z.re as f32, z.im as f32))
            .collect();
        let y: Vec<Complex<f32>> = y64
            .iter()
            .map(|z| Complex::new(z.re as f32, z.im as f32))
            .collect();
        let xy: Vec<Complex<f32>> = x
            .iter()
            .zip(y.iter())
            .map(|(a, b)| Complex::new(alpha * a.re + beta * b.re, alpha * a.im + beta * b.im))
            .collect();

        fft.forward_aos(&x, &mut fx);
        fft.forward_aos(&y, &mut fy);
        fft.forward_aos(&xy, &mut fxy);

        let dut_lin: Vec<Complex<f64>> = fxy
            .iter()
            .map(|z| Complex::new(z.re as f64, z.im as f64))
            .collect();
        let ref_lin: Vec<Complex<f64>> = fx
            .iter()
            .zip(fy.iter())
            .map(|(a, b)| {
                Complex::new(
                    (alpha as f64) * (a.re as f64) + (beta as f64) * (b.re as f64),
                    (alpha as f64) * (a.im as f64) + (beta as f64) * (b.im as f64),
                )
            })
            .collect();
        let err_lin = rms_rel_err_complex(&dut_lin, &ref_lin);
        assert!(
            err_lin <= tol,
            "Cfft<f32> N={n} {family:?} linearity err={err_lin:.3e} > {tol:.3e}"
        );

        // Circular shift by +1: x_shift[j] = x[(j + n - 1) % n]
        // DFT(x_shift)[k] = exp(-i * 2*pi * k / N) * DFT(x)[k]
        let mut x_shift = vec![Complex::default(); n];
        for j in 0..n {
            x_shift[j] = x[(j + n - 1) % n];
        }
        fft.forward_aos(&x_shift, &mut fshift);

        let dut_sh: Vec<Complex<f64>> = fshift
            .iter()
            .map(|z| Complex::new(z.re as f64, z.im as f64))
            .collect();
        let ref_sh: Vec<Complex<f64>> = fx
            .iter()
            .enumerate()
            .map(|(k, a)| {
                let ang = -TAU * (k as f64) / (n as f64);
                let (s, c) = ang.sin_cos();
                let (ar, ai) = (a.re as f64, a.im as f64);
                Complex::new(ar * c - ai * s, ar * s + ai * c)
            })
            .collect();
        let err_sh = rms_rel_err_complex(&dut_sh, &ref_sh);
        assert!(
            err_sh <= tol,
            "Cfft<f32> N={n} {family:?} shift err={err_sh:.3e} > {tol:.3e}"
        );
    }
}

fn verify_cfft_ergun_f64(order: usize, families: &[StressFamily]) {
    let n = 1usize << order;
    let mut fft = Cfft::<f64>::new(order);
    let tol = schatzman_tol_f64(order, 24.0);

    let mut delta = vec![Complex::new(0.0f64, 0.0); n];
    delta[0] = Complex::new(1.0, 0.0);
    let mut out_delta = vec![Complex::default(); n];
    fft.forward_aos(&delta, &mut out_delta);
    let ref_d = vec![Complex::new(1.0f64, 0.0); n];
    let err_imp = rms_rel_err_complex(&out_delta, &ref_d);
    assert!(
        err_imp <= tol,
        "Cfft<f64> N={n} impulse err={err_imp:.3e} > {tol:.3e}"
    );

    let alpha = 0.731_25f64;
    let beta = -1.187_5f64;
    let mut fx = vec![Complex::default(); n];
    let mut fy = vec![Complex::default(); n];
    let mut fxy = vec![Complex::default(); n];
    let mut fshift = vec![Complex::default(); n];

    for (fi, &family) in families.iter().enumerate() {
        let x = gen_complex_signal(n, family, 0x3000 + (order as u64) * 41 + fi as u64);
        let y = gen_complex_signal(n, family, 0x4000 + (order as u64) * 43 + fi as u64);
        let xy: Vec<Complex<f64>> = x
            .iter()
            .zip(y.iter())
            .map(|(a, b)| Complex::new(alpha * a.re + beta * b.re, alpha * a.im + beta * b.im))
            .collect();

        fft.forward_aos(&x, &mut fx);
        fft.forward_aos(&y, &mut fy);
        fft.forward_aos(&xy, &mut fxy);

        let ref_lin: Vec<Complex<f64>> = fx
            .iter()
            .zip(fy.iter())
            .map(|(a, b)| Complex::new(alpha * a.re + beta * b.re, alpha * a.im + beta * b.im))
            .collect();
        let err_lin = rms_rel_err_complex(&fxy, &ref_lin);
        assert!(
            err_lin <= tol,
            "Cfft<f64> N={n} {family:?} linearity err={err_lin:.3e} > {tol:.3e}"
        );

        let mut x_shift = vec![Complex::default(); n];
        for j in 0..n {
            x_shift[j] = x[(j + n - 1) % n];
        }
        fft.forward_aos(&x_shift, &mut fshift);

        let ref_sh: Vec<Complex<f64>> = fx
            .iter()
            .enumerate()
            .map(|(k, a)| {
                let ang = -TAU * (k as f64) / (n as f64);
                let (s, c) = ang.sin_cos();
                Complex::new(a.re * c - a.im * s, a.re * s + a.im * c)
            })
            .collect();
        let err_sh = rms_rel_err_complex(&fshift, &ref_sh);
        assert!(
            err_sh <= tol,
            "Cfft<f64> N={n} {family:?} shift err={err_sh:.3e} > {tol:.3e}"
        );
    }
}

fn verify_rfft_ergun_f32(order: usize, families: &[StressFamily]) {
    let n = 1usize << order;
    let spec_len = n / 2 + 1;
    let mut rfft = Rfft::<f32>::new(order);
    let tol = schatzman_tol_f32(order, 28.0);

    // 1. Unit impulse: RFFT(delta_0) == 1
    let mut delta = vec![0.0f32; n];
    delta[0] = 1.0;
    let mut out_delta = vec![Complex::default(); spec_len];
    rfft.forward_aos(&delta, &mut out_delta);
    let dut_d: Vec<Complex<f64>> = out_delta
        .iter()
        .map(|z| Complex::new(z.re as f64, z.im as f64))
        .collect();
    let ref_d = vec![Complex::new(1.0f64, 0.0); spec_len];
    let err_imp = rms_rel_err_complex(&dut_d, &ref_d);
    assert!(
        err_imp <= tol,
        "Rfft<f32> N={n} impulse err={err_imp:.3e} > {tol:.3e}"
    );

    let alpha = 0.625f32;
    let beta = -1.375f32;
    let mut fx = vec![Complex::default(); spec_len];
    let mut fy = vec![Complex::default(); spec_len];
    let mut fxy = vec![Complex::default(); spec_len];
    let mut fshift = vec![Complex::default(); spec_len];

    // Buffers for unordered + zconvolve_accumulate
    let mut ux = vec![0.0f32; n];
    let mut uh = vec![0.0f32; n];
    let mut uacc = vec![0.0f32; n];
    let mut y_conv = vec![0.0f32; n];
    let scale = 2.0f32 / (n as f32);

    for (fi, &family) in families.iter().enumerate() {
        let x64 = gen_real_signal(n, family, 0x5000 + (order as u64) * 53 + fi as u64);
        let y64 = gen_real_signal(n, family, 0x6000 + (order as u64) * 59 + fi as u64);
        let x: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
        let y: Vec<f32> = y64.iter().map(|&v| v as f32).collect();
        let xy: Vec<f32> = x
            .iter()
            .zip(y.iter())
            .map(|(&a, &b)| alpha * a + beta * b)
            .collect();

        // 2. Linearity (ordered)
        rfft.forward_aos(&x, &mut fx);
        rfft.forward_aos(&y, &mut fy);
        rfft.forward_aos(&xy, &mut fxy);
        let dut_lin: Vec<Complex<f64>> = fxy
            .iter()
            .map(|z| Complex::new(z.re as f64, z.im as f64))
            .collect();
        let ref_lin: Vec<Complex<f64>> = fx
            .iter()
            .zip(fy.iter())
            .map(|(a, b)| {
                Complex::new(
                    (alpha as f64) * (a.re as f64) + (beta as f64) * (b.re as f64),
                    (alpha as f64) * (a.im as f64) + (beta as f64) * (b.im as f64),
                )
            })
            .collect();
        let err_lin = rms_rel_err_complex(&dut_lin, &ref_lin);
        assert!(
            err_lin <= tol,
            "Rfft<f32> N={n} {family:?} linearity err={err_lin:.3e} > {tol:.3e}"
        );

        // 3. Circular shift (ordered)
        let mut x_shift = vec![0.0f32; n];
        for j in 0..n {
            x_shift[j] = x[(j + n - 1) % n];
        }
        rfft.forward_aos(&x_shift, &mut fshift);
        let dut_sh: Vec<Complex<f64>> = fshift
            .iter()
            .map(|z| Complex::new(z.re as f64, z.im as f64))
            .collect();
        let ref_sh: Vec<Complex<f64>> = fx
            .iter()
            .enumerate()
            .map(|(k, a)| {
                let ang = -TAU * (k as f64) / (n as f64);
                let (s, c) = ang.sin_cos();
                let (ar, ai) = (a.re as f64, a.im as f64);
                Complex::new(ar * c - ai * s, ar * s + ai * c)
            })
            .collect();
        let err_sh = rms_rel_err_complex(&dut_sh, &ref_sh);
        assert!(
            err_sh <= tol,
            "Rfft<f32> N={n} {family:?} shift err={err_sh:.3e} > {tol:.3e}"
        );

        // 4. Unordered circular convolution + multi-partition UPOLS/FDL accumulation:
        //    sum_{p=0..3} (x_p * (g_p * delta_{m_p})) == sum_p g_p * shift_{m_p}(x_p)
        uacc.fill(0.0);
        let mut expected = vec![0.0f64; n];
        let shifts = [0usize, (n / 3) % n, (n * 5 / 7 + 1) % n];
        let gains = [1.0f32, -0.5f32, 0.25f32];
        let parts: [&[f32]; 3] = [&x, &y, &xy];
        for p in 0..3 {
            let m = shifts[p];
            let g = gains[p];
            let mut h = vec![0.0f32; n];
            h[m] = g;
            rfft.forward_unordered(parts[p], &mut ux);
            rfft.forward_unordered(&h, &mut uh);
            rfft.zconvolve_accumulate(&ux, &uh, &mut uacc, scale);
            for j in 0..n {
                expected[j] += (g as f64) * (parts[p][(j + n - m) % n] as f64);
            }
        }
        rfft.backward_unordered(&uacc, &mut y_conv);
        let dut_conv: Vec<f64> = y_conv.iter().map(|&v| v as f64).collect();
        let err_conv = rms_rel_err_real(&dut_conv, &expected);
        assert!(
            err_conv <= tol * 1.5,
            "Rfft<f32> N={n} {family:?} unordered zconvolve_accumulate err={err_conv:.3e} > {:.3e}",
            tol * 1.5
        );
    }
}

fn verify_rfft_ergun_f64(order: usize, families: &[StressFamily]) {
    let n = 1usize << order;
    let spec_len = n / 2 + 1;
    let mut rfft = Rfft::<f64>::new(order);
    let tol = schatzman_tol_f64(order, 28.0);

    // 1. Unit impulse
    let mut delta = vec![0.0f64; n];
    delta[0] = 1.0;
    let mut out_delta = vec![Complex::default(); spec_len];
    rfft.forward_aos(&delta, &mut out_delta);
    let ref_d = vec![Complex::new(1.0f64, 0.0); spec_len];
    let err_imp = rms_rel_err_complex(&out_delta, &ref_d);
    assert!(
        err_imp <= tol,
        "Rfft<f64> N={n} impulse err={err_imp:.3e} > {tol:.3e}"
    );

    let alpha = 0.625f64;
    let beta = -1.375f64;
    let mut fx = vec![Complex::default(); spec_len];
    let mut fy = vec![Complex::default(); spec_len];
    let mut fxy = vec![Complex::default(); spec_len];
    let mut fshift = vec![Complex::default(); spec_len];

    let mut ux = vec![0.0f64; n];
    let mut uh = vec![0.0f64; n];
    let mut uacc = vec![0.0f64; n];
    let mut y_conv = vec![0.0f64; n];
    let scale = 2.0f64 / (n as f64);

    for (fi, &family) in families.iter().enumerate() {
        let x = gen_real_signal(n, family, 0x7000 + (order as u64) * 61 + fi as u64);
        let y = gen_real_signal(n, family, 0x8000 + (order as u64) * 67 + fi as u64);
        let xy: Vec<f64> = x
            .iter()
            .zip(y.iter())
            .map(|(&a, &b)| alpha * a + beta * b)
            .collect();

        // 2. Linearity
        rfft.forward_aos(&x, &mut fx);
        rfft.forward_aos(&y, &mut fy);
        rfft.forward_aos(&xy, &mut fxy);
        let ref_lin: Vec<Complex<f64>> = fx
            .iter()
            .zip(fy.iter())
            .map(|(a, b)| Complex::new(alpha * a.re + beta * b.re, alpha * a.im + beta * b.im))
            .collect();
        let err_lin = rms_rel_err_complex(&fxy, &ref_lin);
        assert!(
            err_lin <= tol,
            "Rfft<f64> N={n} {family:?} linearity err={err_lin:.3e} > {tol:.3e}"
        );

        // 3. Circular shift
        let mut x_shift = vec![0.0f64; n];
        for j in 0..n {
            x_shift[j] = x[(j + n - 1) % n];
        }
        rfft.forward_aos(&x_shift, &mut fshift);
        let ref_sh: Vec<Complex<f64>> = fx
            .iter()
            .enumerate()
            .map(|(k, a)| {
                let ang = -TAU * (k as f64) / (n as f64);
                let (s, c) = ang.sin_cos();
                Complex::new(a.re * c - a.im * s, a.re * s + a.im * c)
            })
            .collect();
        let err_sh = rms_rel_err_complex(&fshift, &ref_sh);
        assert!(
            err_sh <= tol,
            "Rfft<f64> N={n} {family:?} shift err={err_sh:.3e} > {tol:.3e}"
        );

        // 4. Unordered circular convolution + multi-partition UPOLS/FDL accumulation
        uacc.fill(0.0);
        let mut expected = vec![0.0f64; n];
        let shifts = [0usize, (n / 3) % n, (n * 5 / 7 + 1) % n];
        let gains = [1.0f64, -0.5f64, 0.25f64];
        let parts: [&[f64]; 3] = [&x, &y, &xy];
        for p in 0..3 {
            let m = shifts[p];
            let g = gains[p];
            let mut h = vec![0.0f64; n];
            h[m] = g;
            rfft.forward_unordered(parts[p], &mut ux);
            rfft.forward_unordered(&h, &mut uh);
            rfft.zconvolve_accumulate(&ux, &uh, &mut uacc, scale);
            for j in 0..n {
                expected[j] += g * parts[p][(j + n - m) % n];
            }
        }
        rfft.backward_unordered(&uacc, &mut y_conv);
        let err_conv = rms_rel_err_real(&y_conv, &expected);
        assert!(
            err_conv <= tol * 1.5,
            "Rfft<f64> N={n} {family:?} unordered zconvolve_accumulate err={err_conv:.3e} > {:.3e}",
            tol * 1.5
        );
    }
}

#[test]
fn ergun_cfft_all_orders_f32() {
    for order in 1..=16 {
        verify_cfft_ergun_f32(order, &FAMILIES);
    }
}

#[test]
fn ergun_cfft_all_orders_f64() {
    for order in 1..=16 {
        verify_cfft_ergun_f64(order, &FAMILIES);
    }
}

#[test]
fn ergun_rfft_and_unordered_all_orders_f32() {
    for order in 1..=16 {
        verify_rfft_ergun_f32(order, &FAMILIES);
    }
}

#[test]
fn ergun_rfft_and_unordered_all_orders_f64() {
    for order in 1..=16 {
        verify_rfft_ergun_f64(order, &FAMILIES);
    }
}

const LARGE_FAMILIES: [StressFamily; 2] = [StressFamily::Broadband, StressFamily::HighDynamicRange];

/// Verifies bit-exact forward DFT on dyadic tones `k in {0, N/4, N/2, 3N/4}`
/// where all complex twiddles lie in `{?1, ?i}` and zero rounding occurs.
fn verify_dyadic_bit_exact_cfft_f32(order: usize) {
    let n = 1usize << order;
    let mut fft = Cfft::<f32>::new(order);
    let mut inp = vec![Complex::default(); n];
    let mut out = vec![Complex::default(); n];
    for &k in &[0usize, n / 4, n / 2, 3 * (n / 4)] {
        let q = (k * 4) / n;
        for (idx, slot) in inp.iter_mut().enumerate() {
            let phase = (q * idx) & 3;
            *slot = match phase {
                0 => Complex::new(1.0, 0.0),
                1 => Complex::new(0.0, 1.0),
                2 => Complex::new(-1.0, 0.0),
                _ => Complex::new(0.0, -1.0),
            };
        }
        fft.forward_aos(&inp, &mut out);
        for (bin, z) in out.iter().enumerate() {
            let expected = if bin == k { n as f32 } else { 0.0f32 };
            assert_eq!(z.re, expected, "Cfft<f32> dyadic N={n} k={k} bin={bin} re");
            assert_eq!(z.im, 0.0f32, "Cfft<f32> dyadic N={n} k={k} bin={bin} im");
        }
    }
}

fn verify_dyadic_bit_exact_cfft_f64(order: usize) {
    let n = 1usize << order;
    let mut fft = Cfft::<f64>::new(order);
    let mut inp = vec![Complex::default(); n];
    let mut out = vec![Complex::default(); n];
    for &k in &[0usize, n / 4, n / 2, 3 * (n / 4)] {
        let q = (k * 4) / n;
        for (idx, slot) in inp.iter_mut().enumerate() {
            let phase = (q * idx) & 3;
            *slot = match phase {
                0 => Complex::new(1.0, 0.0),
                1 => Complex::new(0.0, 1.0),
                2 => Complex::new(-1.0, 0.0),
                _ => Complex::new(0.0, -1.0),
            };
        }
        fft.forward_aos(&inp, &mut out);
        for (bin, z) in out.iter().enumerate() {
            let expected = if bin == k { n as f64 } else { 0.0f64 };
            assert_eq!(z.re, expected, "Cfft<f64> dyadic N={n} k={k} bin={bin} re");
            assert_eq!(z.im, 0.0f64, "Cfft<f64> dyadic N={n} k={k} bin={bin} im");
        }
    }
}

fn verify_dyadic_bit_exact_rfft_f64(order: usize) {
    let n = 1usize << order;
    let mut rfft = Rfft::<f64>::new(order);
    let mut inp = vec![0.0f64; n];
    let mut out = vec![Complex::default(); rfft.spectrum_size()];
    for &k in &[0usize, n / 4, n / 2] {
        let q = (k * 4) / n;
        for (idx, slot) in inp.iter_mut().enumerate() {
            let phase = (q * idx) & 3;
            *slot = match phase {
                0 => 1.0,
                1 | 3 => 0.0,
                _ => -1.0,
            };
        }
        rfft.forward_aos(&inp, &mut out);
        let amp = if k == 0 || k == n / 2 {
            n as f64
        } else {
            (n / 2) as f64
        };
        for (bin, z) in out.iter().enumerate() {
            let expected = if bin == k { amp } else { 0.0f64 };
            assert_eq!(z.re, expected, "Rfft<f64> dyadic N={n} k={k} bin={bin} re");
            assert_eq!(z.im, 0.0f64, "Rfft<f64> dyadic N={n} k={k} bin={bin} im");
        }
    }
}

#[test]
fn ergun_and_dyadic_orders_17_18() {
    for order in 17..=18 {
        verify_cfft_ergun_f32(order, &LARGE_FAMILIES);
        verify_cfft_ergun_f64(order, &LARGE_FAMILIES);
        verify_rfft_ergun_f32(order, &LARGE_FAMILIES);
        verify_rfft_ergun_f64(order, &LARGE_FAMILIES);
        verify_dyadic_bit_exact_cfft_f32(order);
        verify_dyadic_bit_exact_cfft_f64(order);
        verify_dyadic_bit_exact_rfft_f64(order);
    }
}

#[cfg(not(debug_assertions))]
#[test]
fn ergun_and_dyadic_orders_19_20_release() {
    for order in 19..=20 {
        verify_cfft_ergun_f32(order, &LARGE_FAMILIES);
        verify_cfft_ergun_f64(order, &LARGE_FAMILIES);
        verify_rfft_ergun_f32(order, &LARGE_FAMILIES);
        verify_rfft_ergun_f64(order, &LARGE_FAMILIES);
        verify_dyadic_bit_exact_cfft_f32(order);
        verify_dyadic_bit_exact_cfft_f64(order);
        verify_dyadic_bit_exact_rfft_f64(order);
    }
}
