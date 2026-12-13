// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Integration tests for `*_normalized` backward transforms and the bidirectional
//! `UnorderedSpectrum<F>` <-> ordered Hermitian spectrum bridge across `order = 1..=16`,
//! `f32`/`f64`, and multiple SIMD levels (`detect_level()`, `Level::baseline()`, and
//! `Level::Sse4_2` on `x86_64`).

use fearless_simd::Level;
use timeless_fft::{Cfft, Complex, FftError, Float, FloatSimdSealed, Rfft, detect_level};

fn test_levels() -> Vec<Level> {
    #[cfg(target_arch = "x86_64")]
    {
        let mut levels = vec![detect_level(), Level::baseline()];
        if let Some(sse42) = detect_level().as_sse4_2() {
            levels.push(Level::Sse4_2(sse42));
        }
        levels
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        vec![detect_level(), Level::baseline()]
    }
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

fn gen_complex_signal<F: Float>(n: usize, seed: u64) -> Vec<Complex<F>> {
    let vals = gen_real_signal::<F>(2 * n, seed);
    (0..n)
        .map(|i| Complex::new(vals[2 * i], vals[2 * i + 1]))
        .collect()
}

fn schatzman_tol<F: Float>(order: usize) -> f64 {
    let eps = if core::mem::size_of::<F>() == 4 {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    };
    // O(eps * sqrt(log2 N)) with conservative factor for forward+backward round-trip
    32.0 * eps * ((order.max(1) as f64).sqrt())
}

fn rel_l2_real<F: Float>(a: &[F], b: &[F]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x.to_f64() - y.to_f64();
        num += d * d;
        let yf = y.to_f64();
        den += yf * yf;
    }
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

fn rel_l2_complex<F: Float>(a: &[Complex<F>], b: &[Complex<F>]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dr = x.re.to_f64() - y.re.to_f64();
        let di = x.im.to_f64() - y.im.to_f64();
        num += dr * dr + di * di;
        let yr = y.re.to_f64();
        let yi = y.im.to_f64();
        den += yr * yr + yi * yi;
    }
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

fn verify_cfft_normalized<F: Float + FloatSimdSealed>(order: usize, level: Level) {
    let n = 1usize << order;
    let tol = schatzman_tol::<F>(order);
    let mut fft = Cfft::<F>::with_level(order, level);

    let x_aos = gen_complex_signal::<F>(n, 0x1100 + order as u64);
    let x_re: Vec<F> = x_aos.iter().map(|c| c.re).collect();
    let x_im: Vec<F> = x_aos.iter().map(|c| c.im).collect();

    // 1. AoS -> AoS
    let mut freq_aos = vec![Complex::new(F::ZERO, F::ZERO); n];
    let mut rec_aos = vec![Complex::new(F::ZERO, F::ZERO); n];
    fft.forward_aos(&x_aos, &mut freq_aos);
    fft.backward_aos_normalized(&freq_aos, &mut rec_aos);
    let err = rel_l2_complex(&rec_aos, &x_aos);
    assert!(
        err <= tol,
        "CFFT AoS normalized round-trip failed: order={order} level={level:?} err={err:.3e} tol={tol:.3e}"
    );

    // 2. SoA -> SoA
    let mut f_re = vec![F::ZERO; n];
    let mut f_im = vec![F::ZERO; n];
    let mut r_re = vec![F::ZERO; n];
    let mut r_im = vec![F::ZERO; n];
    fft.forward_soa(&x_re, &x_im, &mut f_re, &mut f_im);
    fft.backward_soa_normalized(&f_re, &f_im, &mut r_re, &mut r_im);
    let rec_soa: Vec<Complex<F>> = r_re
        .iter()
        .zip(r_im.iter())
        .map(|(&r, &i)| Complex::new(r, i))
        .collect();
    let err_soa = rel_l2_complex(&rec_soa, &x_aos);
    assert!(
        err_soa <= tol,
        "CFFT SoA normalized round-trip failed: order={order} level={level:?} err={err_soa:.3e}"
    );

    // 3. AoS -> SoA
    fft.backward_aos_to_soa_normalized(&freq_aos, &mut r_re, &mut r_im);
    let rec_a2s: Vec<Complex<F>> = r_re
        .iter()
        .zip(r_im.iter())
        .map(|(&r, &i)| Complex::new(r, i))
        .collect();
    assert!(rel_l2_complex(&rec_a2s, &x_aos) <= tol);

    // 4. SoA -> AoS
    fft.backward_soa_to_aos_normalized(&f_re, &f_im, &mut rec_aos);
    assert!(rel_l2_complex(&rec_aos, &x_aos) <= tol);
}

fn verify_rfft_normalized_and_bridge<F: Float + FloatSimdSealed>(order: usize, level: Level) {
    let n = 1usize << order;
    let spec_len = n / 2 + 1;
    let tol = schatzman_tol::<F>(order);
    let bridge_tol = if core::mem::size_of::<F>() == 4 {
        1e-6f64
    } else {
        1e-14f64
    };

    let mut rfft = Rfft::<F>::with_level(order, level);
    let x = gen_real_signal::<F>(n, 0x2200 + order as u64);

    // 1. Ordered AoS round-trip
    let mut spec_aos = vec![Complex::new(F::ZERO, F::ZERO); spec_len];
    let mut rec_aos = vec![F::ZERO; n];
    rfft.forward_aos(&x, &mut spec_aos);
    rfft.backward_aos_normalized(&spec_aos, &mut rec_aos);
    let err_aos = rel_l2_real(&rec_aos, &x);
    assert!(
        err_aos <= tol,
        "RFFT AoS normalized failed: order={order} level={level:?} err={err_aos:.3e} tol={tol:.3e}"
    );

    // 2. Ordered SoA round-trip
    let mut spec_re = vec![F::ZERO; spec_len];
    let mut spec_im = vec![F::ZERO; spec_len];
    let mut rec_soa = vec![F::ZERO; n];
    rfft.forward_soa(&x, &mut spec_re, &mut spec_im);
    rfft.backward_soa_normalized(&spec_re, &spec_im, &mut rec_soa);
    let err_soa = rel_l2_real(&rec_soa, &x);
    assert!(
        err_soa <= tol,
        "RFFT SoA normalized failed: order={order} level={level:?} err={err_soa:.3e}"
    );

    // 3. Unordered (raw & typed) round-trip
    let mut unord_raw = vec![F::ZERO; n];
    let mut rec_u = vec![F::ZERO; n];
    rfft.forward_unordered(&x, &mut unord_raw);
    rfft.backward_unordered_normalized(&unord_raw, &mut rec_u);
    assert!(rel_l2_real(&rec_u, &x) <= tol);

    let mut spec_u = rfft.alloc_unordered_spectrum();
    rfft.try_forward_unordered_into(&x, &mut spec_u).unwrap();
    rfft.try_backward_unordered_from_normalized(&spec_u, &mut rec_u)
        .unwrap();
    assert!(rel_l2_real(&rec_u, &x) <= tol);

    // 4. Bridge: unordered -> ordered AoS & SoA matches forward_aos / forward_soa
    let mut bridged_aos = vec![Complex::new(F::ZERO, F::ZERO); spec_len];
    rfft.try_unordered_to_ordered_aos(&spec_u, &mut bridged_aos)
        .unwrap();
    let err_b_aos = rel_l2_complex(&bridged_aos, &spec_aos);
    assert!(
        err_b_aos < bridge_tol,
        "unordered->ordered AoS mismatch: order={order} level={level:?} err={err_b_aos:.3e}"
    );

    let mut bridged_re = vec![F::ZERO; spec_len];
    let mut bridged_im = vec![F::ZERO; spec_len];
    rfft.try_unordered_to_ordered_soa(&spec_u, &mut bridged_re, &mut bridged_im)
        .unwrap();
    let bridged_soa_c: Vec<Complex<F>> = bridged_re
        .iter()
        .zip(bridged_im.iter())
        .map(|(&r, &i)| Complex::new(r, i))
        .collect();
    let err_b_soa = rel_l2_complex(&bridged_soa_c, &spec_aos);
    assert!(
        err_b_soa < bridge_tol,
        "unordered->ordered SoA mismatch: order={order} level={level:?} err={err_b_soa:.3e}"
    );

    // 5. Bridge: ordered AoS/SoA -> unordered -> backward_unordered_from_normalized == backward_aos_normalized
    let mut from_aos = rfft.alloc_unordered_spectrum();
    rfft.try_ordered_aos_to_unordered(&spec_aos, &mut from_aos)
        .unwrap();
    let mut rec_from_aos = vec![F::ZERO; n];
    rfft.try_backward_unordered_from_normalized(&from_aos, &mut rec_from_aos)
        .unwrap();
    assert!(
        rel_l2_real(&rec_from_aos, &rec_aos) <= tol,
        "ordered AoS->unordered->backward failed: order={order} level={level:?}"
    );

    let mut from_soa = rfft.alloc_unordered_spectrum();
    rfft.try_ordered_soa_to_unordered(&spec_re, &spec_im, &mut from_soa)
        .unwrap();
    let mut rec_from_soa = vec![F::ZERO; n];
    rfft.try_backward_unordered_from_normalized(&from_soa, &mut rec_from_soa)
        .unwrap();
    assert!(
        rel_l2_real(&rec_from_soa, &rec_soa) <= tol,
        "ordered SoA->unordered->backward failed: order={order} level={level:?}"
    );

    // 6. Spectral convolution: ordered H -> unordered -> zconvolve_accumulate_typed == direct circular conv
    if order <= 10 {
        let h = gen_real_signal::<F>(n, 0x3300 + order as u64);
        let mut h_ordered = vec![Complex::new(F::ZERO, F::ZERO); spec_len];
        rfft.forward_aos(&h, &mut h_ordered);

        let mut h_u = rfft.alloc_unordered_spectrum();
        rfft.try_ordered_aos_to_unordered(&h_ordered, &mut h_u)
            .unwrap();

        let mut acc = rfft.alloc_unordered_spectrum();
        let scale = F::from_f64(2.0 / (n as f64));
        rfft.try_zconvolve_accumulate_typed(&spec_u, &h_u, &mut acc, scale)
            .unwrap();
        let mut y_fft = vec![F::ZERO; n];
        rfft.try_backward_unordered_from(&acc, &mut y_fft).unwrap();

        // Direct O(N^2) circular convolution reference
        let mut y_ref = vec![0.0f64; n];
        for i in 0..n {
            let mut sum = 0.0f64;
            for j in 0..n {
                sum += x[j].to_f64() * h[(i + n - j) & (n - 1)].to_f64();
            }
            y_ref[i] = sum;
        }
        let y_ref_f: Vec<F> = y_ref.iter().map(|&v| F::from_f64(v)).collect();
        let conv_err = rel_l2_real(&y_fft, &y_ref_f);
        assert!(
            conv_err <= tol * 4.0,
            "bridge spectral convolution mismatch: order={order} level={level:?} err={conv_err:.3e}"
        );
    }
}

#[test]
fn cfft_normalized_roundtrip_orders_1_to_16_f32_f64() {
    for level in test_levels() {
        for order in 1..=16 {
            verify_cfft_normalized::<f32>(order, level);
            verify_cfft_normalized::<f64>(order, level);
        }
    }
}

#[test]
fn rfft_normalized_and_unordered_bridge_orders_1_to_16_f32_f64() {
    for level in test_levels() {
        for order in 1..=16 {
            verify_rfft_normalized_and_bridge::<f32>(order, level);
            verify_rfft_normalized_and_bridge::<f64>(order, level);
        }
    }
}

#[test]
fn bridge_and_normalized_error_validation() {
    let level = detect_level();
    let mut rfft8 = Rfft::<f32>::with_level(8, level);
    let rfft7 = Rfft::<f32>::with_level(7, level);
    let rfft8_base = Rfft::<f32>::with_level(8, Level::baseline());

    let spec7 = rfft7.alloc_unordered_spectrum();
    let mut spec7_mut = rfft7.alloc_unordered_spectrum();
    let mut out_aos = vec![Complex::new(0.0f32, 0.0f32); rfft8.spectrum_size()];
    let mut out_re = vec![0.0f32; rfft8.spectrum_size()];
    let mut out_im = vec![0.0f32; rfft8.spectrum_size()];
    let mut out_time = vec![0.0f32; rfft8.size()];

    // Wrong order -> IncompatibleSpectrum
    assert!(matches!(
        rfft8.try_unordered_to_ordered_aos(&spec7, &mut out_aos),
        Err(FftError::IncompatibleSpectrum {
            expected_order: 8,
            actual_order: 7,
            ..
        })
    ));
    assert!(matches!(
        rfft8.try_ordered_aos_to_unordered(&out_aos, &mut spec7_mut),
        Err(FftError::IncompatibleSpectrum {
            expected_order: 8,
            actual_order: 7,
            ..
        })
    ));
    assert!(matches!(
        rfft8.try_unordered_to_ordered_soa(&spec7, &mut out_re, &mut out_im),
        Err(FftError::IncompatibleSpectrum {
            expected_order: 8,
            actual_order: 7,
            ..
        })
    ));
    assert!(matches!(
        rfft8.try_ordered_soa_to_unordered(&out_re, &out_im, &mut spec7_mut),
        Err(FftError::IncompatibleSpectrum {
            expected_order: 8,
            actual_order: 7,
            ..
        })
    ));
    assert!(matches!(
        rfft8.try_backward_unordered_from_normalized(&spec7, &mut out_time),
        Err(FftError::IncompatibleSpectrum {
            expected_order: 8,
            actual_order: 7,
            ..
        })
    ));

    // Different SIMD layout (if host has SIMD beyond baseline) -> IncompatibleSpectrum
    if format!("{level:?}") != format!("{:?}", Level::baseline()) {
        let spec_base = rfft8_base.alloc_unordered_spectrum();
        assert!(matches!(
            rfft8.try_unordered_to_ordered_aos(&spec_base, &mut out_aos),
            Err(FftError::IncompatibleSpectrum { .. })
        ));
    }

    // Wrong slice lengths -> LengthMismatch
    let mut spec8 = rfft8.alloc_unordered_spectrum();
    let mut short_aos = vec![Complex::new(0.0f32, 0.0f32); rfft8.spectrum_size() - 1];
    let mut short_re = vec![0.0f32; rfft8.spectrum_size() - 1];
    let mut short_time = vec![0.0f32; rfft8.size() - 1];
    assert!(matches!(
        rfft8.try_unordered_to_ordered_aos(&spec8, &mut short_aos),
        Err(FftError::LengthMismatch { .. })
    ));
    assert!(matches!(
        rfft8.try_ordered_aos_to_unordered(&short_aos, &mut spec8),
        Err(FftError::LengthMismatch { .. })
    ));
    assert!(matches!(
        rfft8.try_unordered_to_ordered_soa(&spec8, &mut short_re, &mut out_im),
        Err(FftError::LengthMismatch { .. })
    ));
    assert!(matches!(
        rfft8.try_ordered_soa_to_unordered(&out_re, &short_re, &mut spec8),
        Err(FftError::LengthMismatch { .. })
    ));
    assert!(matches!(
        rfft8.try_backward_aos_normalized(&out_aos, &mut short_time),
        Err(FftError::LengthMismatch { .. })
    ));
    assert!(matches!(
        rfft8.try_backward_unordered_from_normalized(&spec8, &mut short_time),
        Err(FftError::LengthMismatch { .. })
    ));

    let mut cfft6 = Cfft::<f32>::with_level(6, level);
    let in_c = vec![Complex::new(0.0f32, 0.0f32); 64];
    let mut short_c = vec![Complex::new(0.0f32, 0.0f32); 63];
    assert!(matches!(
        cfft6.try_backward_aos_normalized(&in_c, &mut short_c),
        Err(FftError::LengthMismatch { .. })
    ));
}
