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
