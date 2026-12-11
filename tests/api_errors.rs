// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use timeless_fft::{Cfft, Complex, FftError, Level, MAX_FFT_ORDER, Rfft};

#[test]
fn test_invalid_order_cfft_and_rfft() {
    for bad in [MAX_FFT_ORDER + 1, 64, usize::MAX] {
        assert_eq!(
            Cfft::<f32>::try_new(bad).err(),
            Some(FftError::InvalidOrder {
                order: bad,
                min: 0,
                max: MAX_FFT_ORDER,
            })
        );
        assert_eq!(
            Cfft::<f64>::try_with_level(bad, Level::baseline()).err(),
            Some(FftError::InvalidOrder {
                order: bad,
                min: 0,
                max: MAX_FFT_ORDER,
            })
        );
        assert_eq!(
            Rfft::<f32>::try_new(bad).err(),
            Some(FftError::InvalidOrder {
                order: bad,
                min: 1,
                max: MAX_FFT_ORDER,
            })
        );
    }

    // Order 0 is valid for Cfft (N = 1) but invalid for Rfft (requires N >= 2).
    assert!(Cfft::<f32>::try_new(0).is_ok());
    assert_eq!(
        Rfft::<f32>::try_new(0).err(),
        Some(FftError::InvalidOrder {
            order: 0,
            min: 1,
            max: MAX_FFT_ORDER,
        })
    );
    assert_eq!(
        Rfft::<f64>::try_with_level(0, Level::baseline()).err(),
        Some(FftError::InvalidOrder {
            order: 0,
            min: 1,
            max: MAX_FFT_ORDER,
        })
    );
}

#[test]
fn test_cfft_length_mismatch_all_methods() {
    let mut fft = Cfft::<f32>::try_new(6).expect("valid order");
    let n = fft.size();
    let short_c = vec![Complex::default(); n - 1];
    let ok_c = vec![Complex::default(); n];
    let mut short_c_mut = vec![Complex::default(); n - 1];
    let mut ok_c_mut = vec![Complex::default(); n];
    let short_f = vec![0.0f32; n - 1];
    let ok_f = vec![0.0f32; n];
    let mut short_f_mut = vec![0.0f32; n - 1];
    let mut ok_f_mut = vec![0.0f32; n];

    assert_eq!(
        fft.try_forward_aos(&short_c, &mut ok_c_mut),
        Err(FftError::LengthMismatch {
            buffer: "input",
            expected: n,
            actual: n - 1
        })
    );
    assert_eq!(
        fft.try_forward_aos(&ok_c, &mut short_c_mut),
        Err(FftError::LengthMismatch {
            buffer: "output",
            expected: n,
            actual: n - 1
        })
    );
    assert_eq!(
        fft.try_backward_aos(&short_c, &mut ok_c_mut),
        Err(FftError::LengthMismatch {
            buffer: "input",
            expected: n,
            actual: n - 1
        })
    );
    assert_eq!(
        fft.try_backward_aos(&ok_c, &mut short_c_mut),
        Err(FftError::LengthMismatch {
            buffer: "output",
            expected: n,
            actual: n - 1
        })
    );

    assert_eq!(
        fft.try_forward_aos_to_soa(&short_c, &mut ok_f_mut, &mut vec![0.0; n]),
        Err(FftError::LengthMismatch {
            buffer: "input",
            expected: n,
            actual: n - 1
        })
    );
    assert_eq!(
        fft.try_forward_aos_to_soa(&ok_c, &mut short_f_mut, &mut ok_f_mut),
        Err(FftError::LengthMismatch {
            buffer: "out_re",
            expected: n,
            actual: n - 1
        })
    );
    assert_eq!(
        fft.try_forward_aos_to_soa(&ok_c, &mut ok_f_mut, &mut short_f_mut),
        Err(FftError::LengthMismatch {
            buffer: "out_im",
            expected: n,
            actual: n - 1
        })
    );
    assert_eq!(
        fft.try_backward_aos_to_soa(&ok_c, &mut ok_f_mut, &mut short_f_mut),
        Err(FftError::LengthMismatch {
            buffer: "out_im",
            expected: n,
            actual: n - 1
        })
    );

    assert_eq!(
        fft.try_forward_soa_to_aos(&short_f, &ok_f, &mut ok_c_mut),
        Err(FftError::LengthMismatch {
            buffer: "in_re",
            expected: n,
            actual: n - 1
        })
    );
    assert_eq!(
        fft.try_forward_soa_to_aos(&ok_f, &short_f, &mut ok_c_mut),
        Err(FftError::LengthMismatch {
            buffer: "in_im",
            expected: n,
            actual: n - 1
        })
    );
    assert_eq!(
        fft.try_backward_soa_to_aos(&ok_f, &ok_f, &mut short_c_mut),
        Err(FftError::LengthMismatch {
            buffer: "output",
            expected: n,
            actual: n - 1
        })
    );

    assert_eq!(
        fft.try_forward_soa(&short_f, &ok_f, &mut ok_f_mut, &mut vec![0.0; n]),
        Err(FftError::LengthMismatch {
            buffer: "in_re",
            expected: n,
            actual: n - 1
        })
    );
    assert_eq!(
        fft.try_backward_soa(&ok_f, &ok_f, &mut ok_f_mut, &mut short_f_mut),
        Err(FftError::LengthMismatch {
            buffer: "out_im",
            expected: n,
            actual: n - 1
        })
    );

    // Valid calls succeed
    assert!(fft.try_forward_aos(&ok_c, &mut ok_c_mut).is_ok());
    assert!(fft.try_backward_aos(&ok_c, &mut ok_c_mut).is_ok());
}

#[test]
fn test_rfft_length_mismatch_all_methods() {
    let mut rfft = Rfft::<f64>::try_new(7).expect("valid order");
    let n = rfft.size();
    let bins = rfft.spectrum_size();

    let short_n = vec![0.0f64; n - 1];
    let ok_n = vec![0.0f64; n];
    let mut short_n_mut = vec![0.0f64; n - 1];
    let mut ok_n_mut = vec![0.0f64; n];

    let short_bins = vec![0.0f64; bins - 1];
    let ok_bins = vec![0.0f64; bins];
    let mut short_bins_mut = vec![0.0f64; bins - 1];
    let mut ok_bins_mut = vec![0.0f64; bins];

    let short_spec = vec![Complex::default(); bins - 1];
    let ok_spec = vec![Complex::default(); bins];
    let mut short_spec_mut = vec![Complex::default(); bins - 1];
    let mut ok_spec_mut = vec![Complex::default(); bins];

    assert_eq!(
        rfft.try_forward_aos(&short_n, &mut ok_spec_mut),
        Err(FftError::LengthMismatch {
            buffer: "input",
            expected: n,
            actual: n - 1
        })
    );
    assert_eq!(
        rfft.try_forward_aos(&ok_n, &mut short_spec_mut),
        Err(FftError::LengthMismatch {
            buffer: "output",
            expected: bins,
            actual: bins - 1
        })
    );
    assert_eq!(
        rfft.try_forward_soa(&ok_n, &mut short_bins_mut, &mut ok_bins_mut),
        Err(FftError::LengthMismatch {
            buffer: "out_re",
            expected: bins,
            actual: bins - 1
        })
    );
    assert_eq!(
        rfft.try_backward_aos(&short_spec, &mut ok_n_mut),
        Err(FftError::LengthMismatch {
            buffer: "input",
            expected: bins,
            actual: bins - 1
        })
    );
    assert_eq!(
        rfft.try_backward_soa(&ok_bins, &short_bins, &mut ok_n_mut),
        Err(FftError::LengthMismatch {
            buffer: "in_im",
            expected: bins,
            actual: bins - 1
        })
    );
    assert_eq!(
        rfft.try_forward_sqr_mag(&ok_n, &mut short_bins_mut),
        Err(FftError::LengthMismatch {
            buffer: "output",
            expected: bins,
            actual: bins - 1
        })
    );
    assert_eq!(
        rfft.try_convolve_aos(&ok_n, &short_spec, &mut ok_n_mut),
        Err(FftError::LengthMismatch {
            buffer: "spectrum",
            expected: bins,
            actual: bins - 1
        })
    );
    assert_eq!(
        rfft.try_convolve_soa(&ok_n, &ok_bins, &short_bins, &mut ok_n_mut),
        Err(FftError::LengthMismatch {
            buffer: "spec_im",
            expected: bins,
            actual: bins - 1
        })
    );
    assert_eq!(
        rfft.try_convolve_real(&ok_n, &ok_bins, &mut short_n_mut),
        Err(FftError::LengthMismatch {
            buffer: "output",
            expected: n,
            actual: n - 1
        })
    );
    assert_eq!(
        rfft.try_forward_unordered(&short_n, &mut ok_n_mut),
        Err(FftError::LengthMismatch {
            buffer: "input",
            expected: n,
            actual: n - 1
        })
    );
    assert_eq!(
        rfft.try_backward_unordered(&ok_n, &mut short_n_mut),
        Err(FftError::LengthMismatch {
            buffer: "output",
            expected: n,
            actual: n - 1
        })
    );
    assert_eq!(
        rfft.try_zconvolve_accumulate(&ok_n, &short_n, &mut ok_n_mut, 1.0),
        Err(FftError::LengthMismatch {
            buffer: "dft_b",
            expected: n,
            actual: n - 1
        })
    );

    assert!(rfft.try_forward_aos(&ok_n, &mut ok_spec_mut).is_ok());
    assert!(rfft.try_backward_aos(&ok_spec, &mut ok_n_mut).is_ok());
}

#[test]
fn test_error_display_and_core_error_trait() {
    fn assert_core_error<E: core::error::Error>(e: &E) {
        let _ = format!("{e}");
    }

    let err = FftError::InvalidOrder {
        order: 99,
        min: 1,
        max: MAX_FFT_ORDER,
    };
    assert_core_error(&err);
    assert!(format!("{err}").contains("invalid FFT order 99"));
}

#[test]
fn test_unordered_spectrum_roundtrip_and_circular_convolution() {
    let mut rfft = Rfft::<f32>::try_new(8).expect("valid order");
    let n = rfft.size();

    let mut dft_a = rfft.alloc_unordered_spectrum();
    let mut dft_b = rfft.alloc_unordered_spectrum();
    let mut acc = rfft.alloc_unordered_spectrum();

    assert_eq!(dft_a.order(), 8);
    assert_eq!(dft_a.size(), n);
    assert_eq!(dft_a.len(), n);
    assert!(!dft_a.is_empty());
    assert_eq!(dft_a.as_slice().len(), n);
    assert_eq!(dft_a.as_mut_slice().len(), n);

    let a: Vec<f32> = (0..n).map(|i| if i < 16 { 1.0 } else { 0.0 }).collect();
    let mut b = vec![0.0f32; n];
    b[0] = 0.5;
    b[4] = 0.5;
    let mut out = vec![0.0f32; n];

    rfft.try_forward_unordered_into(&a, &mut dft_a).unwrap();
    rfft.try_forward_unordered_into(&b, &mut dft_b).unwrap();
    acc.clear();
    rfft.try_zconvolve_accumulate_typed(&dft_a, &dft_b, &mut acc, 2.0 / n as f32)
        .unwrap();
    rfft.try_backward_unordered_from(&acc, &mut out).unwrap();

    assert!((out[0] - 0.5).abs() < 1e-5);
    assert!((out[4] - 1.0).abs() < 1e-5);
    assert!((out[16] - 0.5).abs() < 1e-5);
    assert!(out[20].abs() < 1e-5);

    // f64 round-trip check
    let mut rfft64 = Rfft::<f64>::try_new(7).unwrap();
    let n64 = rfft64.size();
    let sig: Vec<f64> = (0..n64).map(|i| (i as f64 * 0.13).sin()).collect();
    let mut spec = rfft64.alloc_unordered_spectrum();
    let mut rt = vec![0.0f64; n64];
    rfft64.try_forward_unordered_into(&sig, &mut spec).unwrap();
    rfft64.try_backward_unordered_from(&spec, &mut rt).unwrap();
    let scale = 2.0 / n64 as f64;
    for (&x, &y) in sig.iter().zip(rt.iter()) {
        assert!((x - y * scale).abs() < 1e-12);
    }
}

#[test]
fn test_unordered_spectrum_incompatible_order_and_level() {
    let mut rfft8 = Rfft::<f32>::try_new(8).unwrap();
    let rfft9 = Rfft::<f32>::try_new(9).unwrap();

    let mut spec8 = rfft8.alloc_unordered_spectrum();
    let spec8_b = rfft8.alloc_unordered_spectrum();
    let mut spec9 = rfft9.alloc_unordered_spectrum();
    let inp8 = vec![0.0f32; rfft8.size()];
    let mut out8 = vec![0.0f32; rfft8.size()];

    assert!(matches!(
        rfft8.try_forward_unordered_into(&inp8, &mut spec9),
        Err(FftError::IncompatibleSpectrum {
            expected_order: 8,
            actual_order: 9,
            ..
        })
    ));
    assert!(matches!(
        rfft8.try_backward_unordered_from(&spec9, &mut out8),
        Err(FftError::IncompatibleSpectrum {
            expected_order: 8,
            actual_order: 9,
            ..
        })
    ));
    assert!(matches!(
        rfft8.try_zconvolve_accumulate_typed(&spec9, &spec8_b, &mut spec8, 1.0),
        Err(FftError::IncompatibleSpectrum {
            expected_order: 8,
            actual_order: 9,
            ..
        })
    ));
    assert!(matches!(
        rfft8.try_zconvolve_accumulate_typed(&spec8_b, &spec9, &mut spec8, 1.0),
        Err(FftError::IncompatibleSpectrum {
            expected_order: 8,
            actual_order: 9,
            ..
        })
    ));
    assert!(matches!(
        rfft8.try_zconvolve_accumulate_typed(&spec8_b, &spec8_b, &mut spec9, 1.0),
        Err(FftError::IncompatibleSpectrum {
            expected_order: 8,
            actual_order: 9,
            ..
        })
    ));

    // Incompatible SIMD level vs scalar fallback (when host supports SIMD)
    let fallback_level = Level::baseline();
    if rfft8.level().is_fallback() != fallback_level.is_fallback() {
        let rfft8_fb = Rfft::<f32>::try_with_level(8, fallback_level).unwrap();
        let spec8_fb = rfft8_fb.alloc_unordered_spectrum();
        assert!(matches!(
            rfft8.try_backward_unordered_from(&spec8_fb, &mut out8),
            Err(FftError::IncompatibleSpectrum {
                expected_order: 8,
                actual_order: 8,
                expected_layout,
                actual_layout,
            }) if expected_layout != actual_layout
        ));
    }
}
