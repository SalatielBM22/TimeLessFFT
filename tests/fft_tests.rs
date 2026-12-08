use std::f64::consts::TAU;
use zldsp_fft::{Cfft, Complex, Level, Rfft};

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
