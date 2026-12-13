// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use std::f64::consts::TAU;
use timeless_fft::{Cfft, Complex, Level, Rfft};

#[path = "golden/mpmath_golden.rs"]
mod mpmath_golden;

fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = ((*seed >> 11) as f64) / ((1u64 << 53) as f64);
    bits * 2.0 - 1.0
}

fn dft_ref(input: &[Complex<f64>], forward: bool) -> Vec<Complex<f64>> {
    let n = input.len();
    let sign = if forward { -1.0 } else { 1.0 };
    let mut out = vec![Complex::new(0.0, 0.0); n];
    for (k, slot) in out.iter_mut().enumerate() {
        let mut sr = 0.0;
        let mut si = 0.0;
        for (j, x) in input.iter().enumerate() {
            let angle = sign * TAU * ((k * j) as f64) / (n as f64);
            let (s, c) = angle.sin_cos();
            sr += x.re * c - x.im * s;
            si += x.re * s + x.im * c;
        }
        *slot = Complex::new(sr, si);
    }
    out
}

fn max_err_c64(a: &[Complex<f64>], b: &[Complex<f64>]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x.re - y.re).abs().max((x.im - y.im).abs()))
        .fold(0.0, f64::max)
}

fn max_err_c32(a: &[Complex<f32>], b: &[Complex<f64>]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x.re as f64 - y.re).abs().max((x.im as f64 - y.im).abs()))
        .fold(0.0, f64::max)
}

#[test]
fn test_cfft_f64_vs_dft_all_layouts() {
    let mut seed = 0x1234_5678_9abc_def0;
    for order in 0..=9 {
        let n = 1usize << order;
        let inp: Vec<Complex<f64>> = (0..n)
            .map(|_| Complex::new(lcg(&mut seed), lcg(&mut seed)))
            .collect();
        let in_re: Vec<f64> = inp.iter().map(|c| c.re).collect();
        let in_im: Vec<f64> = inp.iter().map(|c| c.im).collect();

        let ref_fwd = dft_ref(&inp, true);
        let ref_bwd = dft_ref(&inp, false);

        let mut fft = Cfft::<f64>::new(order);
        let tol = 1e-11 * (n as f64).max(1.0);

        let mut out = vec![Complex::default(); n];
        fft.forward_aos(&inp, &mut out);
        assert!(
            max_err_c64(&out, &ref_fwd) < tol,
            "f64 fwd AoS->AoS order {order}"
        );
        fft.backward_aos(&inp, &mut out);
        assert!(
            max_err_c64(&out, &ref_bwd) < tol,
            "f64 bwd AoS->AoS order {order}"
        );

        let mut out_re = vec![0.0; n];
        let mut out_im = vec![0.0; n];
        fft.forward_aos_to_soa(&inp, &mut out_re, &mut out_im);
        let out_c: Vec<_> = out_re
            .iter()
            .zip(&out_im)
            .map(|(&r, &i)| Complex::new(r, i))
            .collect();
        assert!(
            max_err_c64(&out_c, &ref_fwd) < tol,
            "f64 fwd AoS->SoA order {order}"
        );

        fft.forward_soa_to_aos(&in_re, &in_im, &mut out);
        assert!(
            max_err_c64(&out, &ref_fwd) < tol,
            "f64 fwd SoA->AoS order {order}"
        );

        fft.backward_soa(&in_re, &in_im, &mut out_re, &mut out_im);
        let out_c: Vec<_> = out_re
            .iter()
            .zip(&out_im)
            .map(|(&r, &i)| Complex::new(r, i))
            .collect();
        assert!(
            max_err_c64(&out_c, &ref_bwd) < tol,
            "f64 bwd SoA->SoA order {order}"
        );
    }
}

#[test]
fn test_cfft_f32_vs_dft_all_layouts() {
    let mut seed = 0xfeed_face_cafe_beef;
    for order in 0..=9 {
        let n = 1usize << order;
        let inp64: Vec<Complex<f64>> = (0..n)
            .map(|_| Complex::new(lcg(&mut seed), lcg(&mut seed)))
            .collect();
        let inp: Vec<Complex<f32>> = inp64
            .iter()
            .map(|c| Complex::new(c.re as f32, c.im as f32))
            .collect();
        let in_re: Vec<f32> = inp.iter().map(|c| c.re).collect();
        let in_im: Vec<f32> = inp.iter().map(|c| c.im).collect();

        let ref_fwd = dft_ref(&inp64, true);
        let ref_bwd = dft_ref(&inp64, false);

        let mut fft = Cfft::<f32>::new(order);
        let tol = 2e-4 * (n as f64).sqrt().max(1.0);

        let mut out = vec![Complex::default(); n];
        fft.forward_aos(&inp, &mut out);
        assert!(
            max_err_c32(&out, &ref_fwd) < tol,
            "f32 fwd AoS->AoS order {order}"
        );
        fft.backward_aos(&inp, &mut out);
        assert!(
            max_err_c32(&out, &ref_bwd) < tol,
            "f32 bwd AoS->AoS order {order}"
        );

        let mut out_re = vec![0.0f32; n];
        let mut out_im = vec![0.0f32; n];
        fft.forward_soa(&in_re, &in_im, &mut out_re, &mut out_im);
        let out_c: Vec<_> = out_re
            .iter()
            .zip(&out_im)
            .map(|(&r, &i)| Complex::new(r, i))
            .collect();
        assert!(
            max_err_c32(&out_c, &ref_fwd) < tol,
            "f32 fwd SoA->SoA order {order}"
        );

        fft.backward_soa_to_aos(&in_re, &in_im, &mut out);
        assert!(
            max_err_c32(&out, &ref_bwd) < tol,
            "f32 bwd SoA->AoS order {order}"
        );
    }
}

#[test]
fn test_cfft_large_hybrid_roundtrip_and_sinusoid() {
    let mut seed = 0xdead_beef_0001_0002;
    for order in 10..=15 {
        let n = 1usize << order;

        {
            let inp: Vec<Complex<f64>> = (0..n)
                .map(|_| Complex::new(lcg(&mut seed), lcg(&mut seed)))
                .collect();
            let mut fft = Cfft::<f64>::new(order);
            let mut freq = vec![Complex::default(); n];
            let mut back = vec![Complex::default(); n];
            fft.forward_aos(&inp, &mut freq);
            fft.backward_aos(&freq, &mut back);

            let scale = 1.0 / (n as f64);
            let err = inp
                .iter()
                .zip(&back)
                .map(|(a, b)| (a.re - b.re * scale).abs().max((a.im - b.im * scale).abs()))
                .fold(0.0, f64::max);
            assert!(err < 1e-11, "f64 hybrid roundtrip order {order}: err={err}");

            let k = 13usize;
            let mut sr = 0.0;
            let mut si = 0.0;
            for (j, x) in inp.iter().enumerate() {
                let angle = -TAU * ((k * j) as f64) / (n as f64);
                let (s, c) = angle.sin_cos();
                sr += x.re * c - x.im * s;
                si += x.re * s + x.im * c;
            }
            let bin_err = (freq[k].re - sr).abs().max((freq[k].im - si).abs());
            assert!(
                bin_err < 1e-9,
                "f64 hybrid bin {k} order {order}: err={bin_err}"
            );
        }

        {
            let inp: Vec<Complex<f32>> = (0..n)
                .map(|_| Complex::new(lcg(&mut seed) as f32, lcg(&mut seed) as f32))
                .collect();
            let mut fft = Cfft::<f32>::new(order);
            let mut freq = vec![Complex::default(); n];
            let mut back = vec![Complex::default(); n];
            fft.forward_aos(&inp, &mut freq);
            fft.backward_aos(&freq, &mut back);

            let scale = 1.0 / (n as f32);
            let err = inp
                .iter()
                .zip(&back)
                .map(|(a, b)| (a.re - b.re * scale).abs().max((a.im - b.im * scale).abs()))
                .fold(0.0f32, f32::max);
            assert!(err < 1e-4, "f32 hybrid roundtrip order {order}: err={err}");

            if order == 14 {
                let mut fft_fb = Cfft::<f32>::with_level(order, Level::baseline());
                let mut freq_fb = vec![Complex::default(); n];
                fft_fb.forward_aos(&inp, &mut freq_fb);
                let diff = freq
                    .iter()
                    .zip(&freq_fb)
                    .map(|(a, b)| (a.re - b.re).abs().max((a.im - b.im).abs()))
                    .fold(0.0f32, f32::max);
                assert!(
                    diff < 1e-3,
                    "f32 neon vs fallback order {order}: diff={diff}"
                );
            }
        }
    }
}

#[test]
fn test_rfft_forward_backward_sqr_mag_and_convolve() {
    let mut seed = 0x0bad_c0de_1337_4242;
    for order in 1..=9 {
        let n = 1usize << order;
        let bins = n / 2 + 1;

        let x64: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
        let h64: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
        let x_c64: Vec<Complex<f64>> = x64.iter().map(|&v| Complex::new(v, 0.0)).collect();
        let ref_spec = &dft_ref(&x_c64, true)[..bins];

        {
            let mut rfft = Rfft::<f64>::new(order);
            let mut out_aos = vec![Complex::default(); bins];
            rfft.forward_aos(&x64, &mut out_aos);
            let tol = 1e-11 * (n as f64);
            assert!(
                max_err_c64(&out_aos, ref_spec) < tol,
                "rfft f64 fwd AoS order {order}"
            );

            let mut out_re = vec![0.0; bins];
            let mut out_im = vec![0.0; bins];
            rfft.forward_soa(&x64, &mut out_re, &mut out_im);
            let out_soa: Vec<_> = out_re
                .iter()
                .zip(&out_im)
                .map(|(&r, &i)| Complex::new(r, i))
                .collect();
            assert!(
                max_err_c64(&out_soa, ref_spec) < tol,
                "rfft f64 fwd SoA order {order}"
            );

            let mut rec = vec![0.0; n];
            rfft.backward_aos(&out_aos, &mut rec);
            let scale = 1.0 / ((n / 2) as f64);
            let err = x64
                .iter()
                .zip(&rec)
                .map(|(a, b)| (a - b * scale).abs())
                .fold(0.0, f64::max);
            assert!(err < 1e-11, "rfft f64 bwd AoS order {order}: err={err}");

            rfft.backward_soa(&out_re, &out_im, &mut rec);
            let err = x64
                .iter()
                .zip(&rec)
                .map(|(a, b)| (a - b * scale).abs())
                .fold(0.0, f64::max);
            assert!(err < 1e-11, "rfft f64 bwd SoA order {order}: err={err}");

            let mut sqr = vec![0.0; bins];
            rfft.forward_sqr_mag(&x64, &mut sqr);
            let sqr_err = sqr
                .iter()
                .zip(ref_spec)
                .map(|(&s, c)| (s - (c.re * c.re + c.im * c.im)).abs())
                .fold(0.0, f64::max);
            assert!(
                sqr_err < 1e-10 * (n as f64) * (n as f64),
                "rfft f64 sqr_mag order {order}: err={sqr_err}"
            );

            let mut h_spec = vec![Complex::default(); bins];
            rfft.forward_aos(&h64, &mut h_spec);
            let mut conv_out = vec![0.0; n];
            rfft.convolve_aos(&x64, &h_spec, &mut conv_out);

            let mut ref_conv = vec![0.0; n];
            for i in 0..n {
                let mut acc = 0.0;
                for j in 0..n {
                    acc += x64[j] * h64[(i + n - j) % n];
                }
                ref_conv[i] = acc * ((n / 2) as f64);
            }
            let conv_err = conv_out
                .iter()
                .zip(&ref_conv)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(
                conv_err < 1e-9 * (n as f64) * (n as f64),
                "rfft f64 convolve_aos order {order}: err={conv_err}"
            );

            let real_spec: Vec<f64> = h_spec.iter().map(|c| c.re).collect();
            let real_spec_c: Vec<Complex<f64>> =
                real_spec.iter().map(|&r| Complex::new(r, 0.0)).collect();
            let mut conv_real = vec![0.0; n];
            let mut conv_cmp = vec![0.0; n];
            rfft.convolve_real(&x64, &real_spec, &mut conv_real);
            rfft.convolve_aos(&x64, &real_spec_c, &mut conv_cmp);
            let r_err = conv_real
                .iter()
                .zip(&conv_cmp)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(
                r_err < 1e-10 * (n as f64),
                "rfft f64 convolve_real order {order}: err={r_err}"
            );
        }

        {
            let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
            let mut rfft = Rfft::<f32>::new(order);
            let mut out_aos = vec![Complex::default(); bins];
            rfft.forward_aos(&x32, &mut out_aos);
            let tol = 2e-4 * (n as f64).sqrt().max(1.0);
            assert!(
                max_err_c32(&out_aos, ref_spec) < tol,
                "rfft f32 fwd AoS order {order}"
            );

            let mut rec = vec![0.0f32; n];
            rfft.backward_aos(&out_aos, &mut rec);
            let scale = 1.0 / ((n / 2) as f32);
            let err = x32
                .iter()
                .zip(&rec)
                .map(|(a, b)| (a - b * scale).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 1e-4, "rfft f32 bwd AoS order {order}: err={err}");
        }
    }
}

#[test]
fn test_rfft_large_hybrid_roundtrip() {
    let mut seed = 0x55aa_ff00_1234_9999;
    for order in 13..=15 {
        let n = 1usize << order;
        let bins = n / 2 + 1;
        let x: Vec<f32> = (0..n).map(|_| lcg(&mut seed) as f32).collect();
        let mut rfft = Rfft::<f32>::new(order);
        let mut spec = vec![Complex::default(); bins];
        let mut rec = vec![0.0f32; n];
        rfft.forward_aos(&x, &mut spec);
        rfft.backward_aos(&spec, &mut rec);
        let scale = 1.0 / ((n / 2) as f32);
        let err = x
            .iter()
            .zip(&rec)
            .map(|(a, b)| (a - b * scale).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-4, "rfft f32 hybrid order {order}: err={err}");
    }
}

#[test]
fn test_bailey_order16_roundtrip_parseval_and_metrology() {
    // 1. Metrological SNR against >=128-bit (169-bit) `mpmath` golden reference vectors
    //    (never validating `f64` against an `f64` oracle).
    type GoldenCase = (usize, &'static [(u64, u64)], &'static [(u64, u64)]);
    let golden_cases: &[GoldenCase] = &[
        (
            6,
            mpmath_golden::CFFT_F64_N64_IN_BITS,
            mpmath_golden::CFFT_F64_N64_REF_BITS,
        ),
        (
            7,
            mpmath_golden::CFFT_F64_N128_IN_BITS,
            mpmath_golden::CFFT_F64_N128_REF_BITS,
        ),
        (
            8,
            mpmath_golden::CFFT_F64_N256_IN_BITS,
            mpmath_golden::CFFT_F64_N256_REF_BITS,
        ),
        (
            9,
            mpmath_golden::CFFT_F64_N512_IN_BITS,
            mpmath_golden::CFFT_F64_N512_REF_BITS,
        ),
        (
            10,
            mpmath_golden::CFFT_F64_N1024_IN_BITS,
            mpmath_golden::CFFT_F64_N1024_REF_BITS,
        ),
    ];

    for &(order, in_bits, ref_bits) in golden_cases {
        let n = 1usize << order;
        let x64: Vec<Complex<f64>> = in_bits
            .iter()
            .map(|&(r, i)| Complex::new(f64::from_bits(r), f64::from_bits(i)))
            .collect();
        let ref64: Vec<Complex<f64>> = ref_bits
            .iter()
            .map(|&(r, i)| Complex::new(f64::from_bits(r), f64::from_bits(i)))
            .collect();

        // f32 against 169-bit mpmath reference (quantized to f64)
        let x32: Vec<Complex<f32>> = x64
            .iter()
            .map(|c| Complex::new(c.re as f32, c.im as f32))
            .collect();
        let mut c32 = Cfft::<f32>::new(order);
        let mut out32 = vec![Complex::default(); n];
        c32.forward_aos(&x32, &mut out32);

        let mut sig32 = 0.0f64;
        let mut err32 = 0.0f64;
        let mut in_e32 = 0.0f64;
        let mut out_e32 = 0.0f64;
        for i in 0..n {
            let dr = out32[i].re as f64 - ref64[i].re;
            let di = out32[i].im as f64 - ref64[i].im;
            err32 += dr * dr + di * di;
            sig32 += ref64[i].re * ref64[i].re + ref64[i].im * ref64[i].im;
            in_e32 += (x32[i].re as f64).powi(2) + (x32[i].im as f64).powi(2);
            out_e32 += (out32[i].re as f64).powi(2) + (out32[i].im as f64).powi(2);
        }
        let snr32 = 10.0 * (sig32 / err32.max(1e-300)).log10();
        let pars32 = ((out_e32 / n as f64) - in_e32).abs() / in_e32;
        assert!(snr32 > 130.0, "f32 SNR too low at N={n}: {snr32:.2} dB");
        assert!(pars32 < 1e-6, "f32 Parseval error at N={n}: {pars32:.2e}");

        // f64 against 169-bit mpmath golden reference (> 305 dB)
        let mut c64 = Cfft::<f64>::new(order);
        let mut out64 = vec![Complex::default(); n];
        c64.forward_aos(&x64, &mut out64);

        let mut sig64 = 0.0f64;
        let mut err64 = 0.0f64;
        let mut in_e64 = 0.0f64;
        let mut out_e64 = 0.0f64;
        for i in 0..n {
            let dr = out64[i].re - ref64[i].re;
            let di = out64[i].im - ref64[i].im;
            err64 += dr * dr + di * di;
            sig64 += ref64[i].re * ref64[i].re + ref64[i].im * ref64[i].im;
            in_e64 += x64[i].re.powi(2) + x64[i].im.powi(2);
            out_e64 += out64[i].re.powi(2) + out64[i].im.powi(2);
        }
        let snr64 = 10.0 * (sig64 / err64.max(1e-320)).log10();
        let pars64 = ((out_e64 / n as f64) - in_e64).abs() / in_e64;
        assert!(snr64 > 305.0, "f64 SNR too low at N={n}: {snr64:.2} dB");
        assert!(pars64 < 1e-14, "f64 Parseval error at N={n}: {pars64:.2e}");
    }

    // 2. Bailey 4-Step Batched AoSoA verification at order = 16 (N = 65536) for f32 & f64
    let order = 16usize;
    let n = 1usize << order;
    let tone_bin = 1237usize;
    let x32: Vec<Complex<f32>> = (0..n)
        .map(|i| {
            let ang = 2.0 * core::f64::consts::PI * (tone_bin as f64) * (i as f64) / (n as f64);
            Complex::new(ang.cos() as f32, ang.sin() as f32)
        })
        .collect();
    let mut c32 = Cfft::<f32>::new(order);
    let mut spec32 = vec![Complex::default(); n];
    let mut rec32 = vec![Complex::default(); n];
    c32.forward_aos(&x32, &mut spec32);
    assert!((spec32[tone_bin].re - n as f32).abs() < 1e-1);
    assert!(spec32[tone_bin].im.abs() < 1e-1);
    c32.backward_aos(&spec32, &mut rec32);
    let inv_n32 = 1.0f32 / (n as f32);
    let max_rt32 = x32
        .iter()
        .zip(&rec32)
        .map(|(a, b)| {
            (a.re - b.re * inv_n32)
                .abs()
                .max((a.im - b.im * inv_n32).abs())
        })
        .fold(0.0f32, f32::max);
    assert!(
        max_rt32 < 1e-5,
        "Bailey f32 N=65536 roundtrip err={max_rt32}"
    );

    let x64: Vec<Complex<f64>> = (0..n)
        .map(|i| {
            let ang = 2.0 * core::f64::consts::PI * (tone_bin as f64) * (i as f64) / (n as f64);
            Complex::new(ang.cos(), ang.sin())
        })
        .collect();
    let mut c64 = Cfft::<f64>::new(order);
    let mut spec64 = vec![Complex::default(); n];
    let mut rec64 = vec![Complex::default(); n];
    c64.forward_aos(&x64, &mut spec64);
    assert!((spec64[tone_bin].re - n as f64).abs() < 1e-6);
    assert!(spec64[tone_bin].im.abs() < 1e-6);
    c64.backward_aos(&spec64, &mut rec64);
    let inv_n64 = 1.0f64 / (n as f64);
    let max_rt64 = x64
        .iter()
        .zip(&rec64)
        .map(|(a, b)| {
            (a.re - b.re * inv_n64)
                .abs()
                .max((a.im - b.im * inv_n64).abs())
        })
        .fold(0.0f64, f64::max);
    assert!(
        max_rt64 < 1e-12,
        "Bailey f64 N=65536 roundtrip err={max_rt64}"
    );
}

#[test]
fn test_edge_cases_zero_impulse_subnormal_high_amplitude_and_hermitian() {
    // 1. Zero signal: exact 0.0 output (no NaN/Inf/div-by-zero) across Cfft & Rfft (f32/f64).
    for &order in &[0usize, 1, 2, 3, 4, 5, 6, 8, 10, 14, 16] {
        let n = 1usize << order;
        let z32 = vec![Complex::new(0.0f32, 0.0f32); n];
        let mut out32 = vec![Complex::new(1.0f32, 1.0f32); n];
        let mut c32 = Cfft::<f32>::new(order);
        c32.forward_aos(&z32, &mut out32);
        assert!(
            out32.iter().all(|c| c.re == 0.0 && c.im == 0.0),
            "Cfft<f32> zero signal non-zero at order {order}"
        );

        let z64 = vec![Complex::new(0.0f64, 0.0f64); n];
        let mut out64 = vec![Complex::new(1.0f64, 1.0f64); n];
        let mut c64 = Cfft::<f64>::new(order);
        c64.forward_aos(&z64, &mut out64);
        assert!(
            out64.iter().all(|c| c.re == 0.0 && c.im == 0.0),
            "Cfft<f64> zero signal non-zero at order {order}"
        );

        if order >= 1 {
            let bins = n / 2 + 1;
            let rz32 = vec![0.0f32; n];
            let mut rout32 = vec![Complex::new(1.0f32, 1.0f32); bins];
            let mut r32 = Rfft::<f32>::new(order);
            r32.forward_aos(&rz32, &mut rout32);
            assert!(
                rout32.iter().all(|c| c.re == 0.0 && c.im == 0.0),
                "Rfft<f32> zero signal non-zero at order {order}"
            );

            let rz64 = vec![0.0f64; n];
            let mut rout64 = vec![Complex::new(1.0f64, 1.0f64); bins];
            let mut r64 = Rfft::<f64>::new(order);
            r64.forward_aos(&rz64, &mut rout64);
            assert!(
                rout64.iter().all(|c| c.re == 0.0 && c.im == 0.0),
                "Rfft<f64> zero signal non-zero at order {order}"
            );
        }
    }

    // 2. Shifted unit impulse delta[n - n0]: exact analytical DFT X[k] = exp(-i*2*pi*k*n0/N).
    for &order in &[1usize, 3, 5, 6, 8, 10, 12] {
        let n = 1usize << order;
        let n0 = (n / 3).max(1) % n;
        let mut x64 = vec![0.0f64; n];
        x64[n0] = 1.0;
        let mut r64 = Rfft::<f64>::new(order);
        let bins = r64.spectrum_size();
        let mut spec64 = vec![Complex::default(); bins];
        r64.forward_aos(&x64, &mut spec64);
        assert_eq!(spec64[0].im, 0.0, "Rfft<f64> Im(DC) != 0 at order {order}");
        assert_eq!(
            spec64[bins - 1].im,
            0.0,
            "Rfft<f64> Im(Nyquist) != 0 at order {order}"
        );
        for (k, c) in spec64.iter().enumerate() {
            let ang = -TAU * ((k * n0) as f64) / (n as f64);
            let (s, co) = ang.sin_cos();
            let err = (c.re - co).abs().max((c.im - s).abs());
            assert!(
                err < 1e-12,
                "Rfft<f64> impulse order {order} bin {k}: err={err}"
            );
        }
    }

    // 3. Near-subnormal (1e-30 f32, 1e-290 f64) & high-amplitude (1e15 f32, 1e140 f64) scaling invariance.
    for &order in &[6usize, 10, 16] {
        let n = 1usize << order;
        let mut seed = 0x1122_3344_5566_7788u64;
        let base: Vec<Complex<f64>> = (0..n)
            .map(|_| Complex::new(lcg(&mut seed), lcg(&mut seed)))
            .collect();

        for &scale32 in &[1e-30f32, 1e15f32] {
            let x32: Vec<Complex<f32>> = base
                .iter()
                .map(|c| Complex::new(c.re as f32 * scale32, c.im as f32 * scale32))
                .collect();
            let mut fft = Cfft::<f32>::new(order);
            let mut freq = vec![Complex::default(); n];
            let mut rt = vec![Complex::default(); n];
            fft.forward_aos(&x32, &mut freq);
            assert!(
                freq.iter().all(|c| c.re.is_finite() && c.im.is_finite()),
                "f32 non-finite at scale={scale32:e} order={order}"
            );
            fft.backward_aos(&freq, &mut rt);
            let inv_n = 1.0f32 / (n as f32);
            let max_rel = x32
                .iter()
                .zip(&rt)
                .map(|(a, b)| (a.re - b.re * inv_n).abs().max((a.im - b.im * inv_n).abs()))
                .fold(0.0f32, f32::max)
                / scale32;
            assert!(
                max_rel < 1e-4,
                "f32 scale={scale32:e} order={order} roundtrip rel={max_rel}"
            );
        }

        for &scale64 in &[1e-290f64, 1e140f64] {
            let x64: Vec<Complex<f64>> = base
                .iter()
                .map(|c| Complex::new(c.re * scale64, c.im * scale64))
                .collect();
            let mut fft = Cfft::<f64>::new(order);
            let mut freq = vec![Complex::default(); n];
            let mut rt = vec![Complex::default(); n];
            fft.forward_aos(&x64, &mut freq);
            assert!(
                freq.iter().all(|c| c.re.is_finite() && c.im.is_finite()),
                "f64 non-finite at scale={scale64:e} order={order}"
            );
            fft.backward_aos(&freq, &mut rt);
            let inv_n = 1.0f64 / (n as f64);
            let max_rel = x64
                .iter()
                .zip(&rt)
                .map(|(a, b)| (a.re - b.re * inv_n).abs().max((a.im - b.im * inv_n).abs()))
                .fold(0.0f64, f64::max)
                / scale64;
            assert!(
                max_rel < 1e-11,
                "f64 scale={scale64:e} order={order} roundtrip rel={max_rel}"
            );
        }
    }
}

#[test]
fn test_missing_api_surfaces_convolve_soa_backward_aos_to_soa_and_rfft_bailey() {
    let mut seed = 0x9988_7766_5544_3322u64;

    // 1. Cfft::backward_aos_to_soa across orders 0..=10 (f32 and f64).
    for order in 0..=10 {
        let n = 1usize << order;
        let inp64: Vec<Complex<f64>> = (0..n)
            .map(|_| Complex::new(lcg(&mut seed), lcg(&mut seed)))
            .collect();
        let mut fft64 = Cfft::<f64>::new(order);
        let mut out_aos = vec![Complex::default(); n];
        let mut out_re = vec![0.0f64; n];
        let mut out_im = vec![0.0f64; n];
        fft64.backward_aos(&inp64, &mut out_aos);
        fft64.backward_aos_to_soa(&inp64, &mut out_re, &mut out_im);
        for i in 0..n {
            assert!(
                (out_aos[i].re - out_re[i]).abs() < 1e-12
                    && (out_aos[i].im - out_im[i]).abs() < 1e-12,
                "f64 backward_aos_to_soa mismatch at order {order} idx {i}"
            );
        }

        let inp32: Vec<Complex<f32>> = inp64
            .iter()
            .map(|c| Complex::new(c.re as f32, c.im as f32))
            .collect();
        let mut fft32 = Cfft::<f32>::new(order);
        let mut out_aos32 = vec![Complex::default(); n];
        let mut out_re32 = vec![0.0f32; n];
        let mut out_im32 = vec![0.0f32; n];
        fft32.backward_aos(&inp32, &mut out_aos32);
        fft32.backward_aos_to_soa(&inp32, &mut out_re32, &mut out_im32);
        for i in 0..n {
            assert!(
                (out_aos32[i].re - out_re32[i]).abs() < 1e-5
                    && (out_aos32[i].im - out_im32[i]).abs() < 1e-5,
                "f32 backward_aos_to_soa mismatch at order {order} idx {i}"
            );
        }
    }

    // 2. Rfft::convolve_soa parity with convolve_aos across orders 1..=10 (f32 and f64).
    for order in 1..=10 {
        let n = 1usize << order;
        let bins = n / 2 + 1;
        let x64: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
        let h64: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();

        let mut r64 = Rfft::<f64>::new(order);
        let mut h_aos = vec![Complex::default(); bins];
        let mut h_re = vec![0.0f64; bins];
        let mut h_im = vec![0.0f64; bins];
        r64.forward_aos(&h64, &mut h_aos);
        r64.forward_soa(&h64, &mut h_re, &mut h_im);

        let mut y_aos = vec![0.0f64; n];
        let mut y_soa = vec![0.0f64; n];
        r64.convolve_aos(&x64, &h_aos, &mut y_aos);
        r64.convolve_soa(&x64, &h_re, &h_im, &mut y_soa);
        let err64 = y_aos
            .iter()
            .zip(&y_soa)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            err64 < 1e-10 * (n as f64),
            "Rfft<f64> convolve_soa vs aos order {order}: err={err64}"
        );

        let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
        let h32: Vec<f32> = h64.iter().map(|&v| v as f32).collect();
        let mut r32 = Rfft::<f32>::new(order);
        let mut h_aos32 = vec![Complex::default(); bins];
        let mut h_re32 = vec![0.0f32; bins];
        let mut h_im32 = vec![0.0f32; bins];
        r32.forward_aos(&h32, &mut h_aos32);
        r32.forward_soa(&h32, &mut h_re32, &mut h_im32);

        let mut y_aos32 = vec![0.0f32; n];
        let mut y_soa32 = vec![0.0f32; n];
        r32.convolve_aos(&x32, &h_aos32, &mut y_aos32);
        r32.convolve_soa(&x32, &h_re32, &h_im32, &mut y_soa32);
        let err32 = y_aos32
            .iter()
            .zip(&y_soa32)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err32 < 1e-3 * (n as f32),
            "Rfft<f32> convolve_soa vs aos order {order}: err={err32}"
        );
    }

    // 3. Rfft Bailey regime (order = 16, 17) roundtrip + Hermitian symmetry (f32 and f64).
    for &order in &[16usize, 17] {
        let n = 1usize << order;
        let bins = n / 2 + 1;
        let x32: Vec<f32> = (0..n).map(|_| lcg(&mut seed) as f32).collect();
        let mut r32 = Rfft::<f32>::new(order);
        let mut spec32 = vec![Complex::default(); bins];
        let mut rec32 = vec![0.0f32; n];
        r32.forward_aos(&x32, &mut spec32);
        assert_eq!(spec32[0].im, 0.0, "Rfft<f32> Im(DC) != 0 at order {order}");
        assert_eq!(
            spec32[bins - 1].im,
            0.0,
            "Rfft<f32> Im(Nyquist) != 0 at order {order}"
        );
        r32.backward_aos(&spec32, &mut rec32);
        let scale32 = 1.0f32 / ((n / 2) as f32);
        let err32 = x32
            .iter()
            .zip(&rec32)
            .map(|(a, b)| (a - b * scale32).abs())
            .fold(0.0f32, f32::max);
        assert!(err32 < 1e-4, "Rfft<f32> Bailey order {order}: err={err32}");

        let x64: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
        let mut r64 = Rfft::<f64>::new(order);
        let mut spec64 = vec![Complex::default(); bins];
        let mut rec64 = vec![0.0f64; n];
        r64.forward_aos(&x64, &mut spec64);
        assert_eq!(spec64[0].im, 0.0, "Rfft<f64> Im(DC) != 0 at order {order}");
        assert_eq!(
            spec64[bins - 1].im,
            0.0,
            "Rfft<f64> Im(Nyquist) != 0 at order {order}"
        );
        r64.backward_aos(&spec64, &mut rec64);
        let scale64 = 1.0f64 / ((n / 2) as f64);
        let err64 = x64
            .iter()
            .zip(&rec64)
            .map(|(a, b)| (a - b * scale64).abs())
            .fold(0.0f64, f64::max);
        assert!(err64 < 1e-11, "Rfft<f64> Bailey order {order}: err={err64}");
    }

    // 4. Cross-ISA parity: Level::baseline() vs detect_level() across Stockham, Hybrid, Bailey.
    for &order in &[4usize, 5, 6, 7, 10, 14, 15, 16] {
        let n = 1usize << order;
        let x64: Vec<Complex<f64>> = (0..n)
            .map(|_| Complex::new(lcg(&mut seed), lcg(&mut seed)))
            .collect();
        let mut c_simd = Cfft::<f64>::new(order);
        let mut c_fb = Cfft::<f64>::with_level(order, Level::baseline());
        let mut out_simd = vec![Complex::default(); n];
        let mut out_fb = vec![Complex::default(); n];
        c_simd.forward_aos(&x64, &mut out_simd);
        c_fb.forward_aos(&x64, &mut out_fb);
        let diff = max_err_c64(&out_simd, &out_fb);
        assert!(
            diff < 1e-10 * (n as f64).sqrt(),
            "Cfft<f64> SIMD vs Fallback mismatch at order {order}: diff={diff}"
        );

        let rx32: Vec<f32> = (0..n).map(|_| lcg(&mut seed) as f32).collect();
        let bins = n / 2 + 1;
        let mut r_simd = Rfft::<f32>::new(order);
        let mut r_fb = Rfft::<f32>::with_level(order, Level::baseline());
        let mut ro_simd = vec![Complex::default(); bins];
        let mut ro_fb = vec![Complex::default(); bins];
        r_simd.forward_aos(&rx32, &mut ro_simd);
        r_fb.forward_aos(&rx32, &mut ro_fb);
        let rdiff = ro_simd
            .iter()
            .zip(&ro_fb)
            .map(|(a, b)| (a.re - b.re).abs().max((a.im - b.im).abs()))
            .fold(0.0f32, f32::max);
        assert!(
            rdiff < 1e-3 * (n as f32).sqrt(),
            "Rfft<f32> SIMD vs Fallback mismatch at order {order}: diff={rdiff}"
        );
    }
}

#[test]
fn test_adversarial_subnormal_and_algebraic_invariants() {
    use std::time::Instant;

    // 1. Adversarial true f32 subnormals (|x| < 1.17549435e-38) without mutating FTZ/DAZ.
    let subnormals = [
        f32::from_bits(1),  // smallest positive subnormal (~1.401e-45)
        -f32::from_bits(1), // smallest negative subnormal
        1.0e-40_f32,        // mid subnormal
        -1.0e-40_f32,
        f32::from_bits(0x7fff), // ~4.59e-41
        0.0_f32,
        -0.0_f32,
        f32::from_bits(0x007f_ffff), // largest subnormal (~1.1754942e-38)
    ];

    for &order in &[6usize, 9, 12] {
        let n = 1usize << order;
        let bins = n / 2 + 1;

        let sub_c: Vec<Complex<f32>> = (0..n)
            .map(|k| {
                Complex::new(
                    subnormals[k % subnormals.len()],
                    subnormals[(k + 3) % subnormals.len()],
                )
            })
            .collect();
        let norm_c: Vec<Complex<f32>> = (0..n)
            .map(|k| Complex::new(((k as f32) * 0.13).sin(), ((k as f32) * 0.07).cos()))
            .collect();

        let mut cfft = Cfft::<f32>::new(order);
        let mut out_sub = vec![Complex::default(); n];
        let mut out_norm = vec![Complex::default(); n];

        // Warmup
        cfft.forward_aos(&norm_c, &mut out_norm);
        cfft.forward_aos(&sub_c, &mut out_sub);

        let t0 = Instant::now();
        for _ in 0..8 {
            cfft.forward_aos(&norm_c, &mut out_norm);
        }
        let dt_norm = t0.elapsed().as_nanos().max(1);

        let t1 = Instant::now();
        for _ in 0..8 {
            cfft.forward_aos(&sub_c, &mut out_sub);
        }
        let dt_sub = t1.elapsed().as_nanos();

        assert!(
            out_sub.iter().all(|c| c.re.is_finite() && c.im.is_finite()),
            "Cfft<f32> produced NaN/Inf on true subnormals at order {order}"
        );
        // Guard against extreme x86/ARM microcode assist latency explosion (>50x).
        assert!(
            dt_sub < dt_norm * 50 + 5_000_000,
            "Anomalous subnormal latency spike at order {order}: sub={dt_sub}ns vs norm={dt_norm}ns"
        );

        let sub_r: Vec<f32> = (0..n).map(|k| subnormals[k % subnormals.len()]).collect();
        let mut rfft = Rfft::<f32>::new(order);
        let mut r_spec = vec![Complex::default(); bins];
        let mut r_rec = vec![0.0f32; n];
        rfft.forward_aos(&sub_r, &mut r_spec);
        rfft.backward_aos(&r_spec, &mut r_rec);
        assert!(
            r_spec.iter().all(|c| c.re.is_finite() && c.im.is_finite())
                && r_rec.iter().all(|x| x.is_finite()),
            "Rfft<f32> produced NaN/Inf on true subnormals at order {order}"
        );
    }

    // 2. Algebraic invariants: linearity, Parseval, and round-trip across AoS/Interleaved/SoA.
    let mut seed = 0x5EED_CAFE_BABE_1234_u64;
    for &order in &[6usize, 9, 12] {
        let n = 1usize << order;
        let x: Vec<Complex<f32>> = (0..n)
            .map(|_| Complex::new(lcg(&mut seed) as f32, lcg(&mut seed) as f32))
            .collect();
        let y: Vec<Complex<f32>> = (0..n)
            .map(|_| Complex::new(lcg(&mut seed) as f32, lcg(&mut seed) as f32))
            .collect();
        let alpha = 1.375_f32;
        let beta = -0.625_f32;
        let comb: Vec<Complex<f32>> = x
            .iter()
            .zip(&y)
            .map(|(a, b)| Complex::new(alpha * a.re + beta * b.re, alpha * a.im + beta * b.im))
            .collect();

        let mut cfft = Cfft::<f32>::new(order);
        let mut fx = vec![Complex::default(); n];
        let mut fy = vec![Complex::default(); n];
        let mut fcomb = vec![Complex::default(); n];
        let mut rec = vec![Complex::default(); n];

        cfft.forward_aos(&x, &mut fx);
        cfft.forward_aos(&y, &mut fy);
        cfft.forward_aos(&comb, &mut fcomb);
        cfft.backward_aos(&fx, &mut rec);

        // Linearity: ||F(a*x + b*y) - (a*F(x) + b*F(y))||_2 / ||F(a*x + b*y)||_2 < 1e-6
        let (lin_err_sq, lin_ref_sq) = fcomb.iter().zip(fx.iter().zip(&fy)).fold(
            (0.0_f64, 0.0_f64),
            |(e, r), (fc, (a, b))| {
                let er = fc.re as f64 - (alpha as f64 * a.re as f64 + beta as f64 * b.re as f64);
                let ei = fc.im as f64 - (alpha as f64 * a.im as f64 + beta as f64 * b.im as f64);
                (
                    e + er * er + ei * ei,
                    r + (fc.re as f64).powi(2) + (fc.im as f64).powi(2),
                )
            },
        );
        let lin_rel = (lin_err_sq / lin_ref_sq).sqrt();
        assert!(
            lin_rel < 1e-6,
            "Cfft<f32> linearity failed at order {order}: rel={lin_rel}"
        );

        // Parseval: |sum |X[k]|^2 / N - sum |x[n]|^2| / sum |x[n]|^2 < 1e-5
        let time_e: f64 = x
            .iter()
            .map(|c| (c.re as f64).powi(2) + (c.im as f64).powi(2))
            .sum();
        let freq_e: f64 = fx
            .iter()
            .map(|c| (c.re as f64).powi(2) + (c.im as f64).powi(2))
            .sum::<f64>()
            / (n as f64);
        let parseval_rel = (time_e - freq_e).abs() / time_e;
        assert!(
            parseval_rel < 1e-5,
            "Cfft<f32> Parseval failed at order {order}: rel={parseval_rel}"
        );

        // Round-trip: ||rec/N - x||_2 / ||x||_2 < 1e-5
        let inv_n = 1.0_f64 / (n as f64);
        let rt_err_sq: f64 = x
            .iter()
            .zip(&rec)
            .map(|(a, b)| {
                let dr = a.re as f64 - b.re as f64 * inv_n;
                let di = a.im as f64 - b.im as f64 * inv_n;
                dr * dr + di * di
            })
            .sum();
        let rt_rel = (rt_err_sq / time_e).sqrt();
        assert!(
            rt_rel < 1e-5,
            "Cfft<f32> round-trip failed at order {order}: rel={rt_rel}"
        );
    }
}

#[test]
fn test_rfft_convolve_ignores_unused_dc_and_nyquist_imag_nan_inf() {
    for &order in &[4usize, 6, 8, 16] {
        let n = 1usize << order;
        let bins = n / 2 + 1;

        // f32: AoS and SoA
        let x32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut r32 = Rfft::<f32>::new(order);
        let h_clean = vec![Complex::new(1.0f32, 0.0f32); bins];
        let mut out_clean = vec![0.0f32; n];
        r32.convolve_aos(&x32, &h_clean, &mut out_clean);

        for &bad_im in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut h_aos = h_clean.clone();
            h_aos[0].im = bad_im;
            h_aos[bins - 1].im = bad_im;
            let mut out_aos = vec![0.0f32; n];
            r32.convolve_aos(&x32, &h_aos, &mut out_aos);
            assert!(
                out_aos.iter().all(|v| v.is_finite()),
                "Rfft<f32> convolve_aos order={order} poisoned by DC/Nyq Im={bad_im}"
            );
            let max_d = out_clean
                .iter()
                .zip(&out_aos)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_d == 0.0,
                "Rfft<f32> convolve_aos order={order} diverged for DC/Nyq Im={bad_im}: max_d={max_d}"
            );

            let h_re = vec![1.0f32; bins];
            let mut h_im = vec![0.0f32; bins];
            h_im[0] = bad_im;
            h_im[bins - 1] = bad_im;
            let mut out_soa = vec![0.0f32; n];
            r32.convolve_soa(&x32, &h_re, &h_im, &mut out_soa);
            assert!(
                out_soa.iter().all(|v| v.is_finite()),
                "Rfft<f32> convolve_soa order={order} poisoned by DC/Nyq Im={bad_im}"
            );
            let max_ds = out_clean
                .iter()
                .zip(&out_soa)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_ds == 0.0,
                "Rfft<f32> convolve_soa order={order} diverged for DC/Nyq Im={bad_im}: max_ds={max_ds}"
            );
        }

        // f64: AoS and SoA
        let x64: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin()).collect();
        let mut r64 = Rfft::<f64>::new(order);
        let h64_clean = vec![Complex::new(1.0f64, 0.0f64); bins];
        let mut out64_clean = vec![0.0f64; n];
        r64.convolve_aos(&x64, &h64_clean, &mut out64_clean);

        for &bad_im in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut h_aos = h64_clean.clone();
            h_aos[0].im = bad_im;
            h_aos[bins - 1].im = bad_im;
            let mut out_aos = vec![0.0f64; n];
            r64.convolve_aos(&x64, &h_aos, &mut out_aos);
            assert!(
                out_aos.iter().all(|v| v.is_finite()),
                "Rfft<f64> convolve_aos order={order} poisoned by DC/Nyq Im={bad_im}"
            );

            let h_re = vec![1.0f64; bins];
            let mut h_im = vec![0.0f64; bins];
            h_im[0] = bad_im;
            h_im[bins - 1] = bad_im;
            let mut out_soa = vec![0.0f64; n];
            r64.convolve_soa(&x64, &h_re, &h_im, &mut out_soa);
            assert!(
                out_soa.iter().all(|v| v.is_finite()),
                "Rfft<f64> convolve_soa order={order} poisoned by DC/Nyq Im={bad_im}"
            );
        }
    }
}
