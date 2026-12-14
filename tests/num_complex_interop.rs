// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Interleaved and `num-complex` zero-copy entrypoints (#42): bit-exact parity with the `*_aos`
//! methods for `Cfft` (`order = 0..=16`) and `Rfft` (`order = 1..=16`), `f32`/`f64`,
//! `detect_level()`, `Level::baseline()` and `Level::Sse4_2` on `x86_64`; the
//! `UnorderedSpectrum` bridge; DC/Nyquist `NaN`/`Inf` isolation; length errors; `Complex` helpers.

use fearless_simd::Level;
use timeless_fft::{Cfft, Complex, FftError, Float, FloatSimdSealed, Rfft, detect_level};

fn test_levels() -> Vec<Level> {
    #[allow(unused_mut)]
    let mut levels = vec![detect_level(), Level::baseline()];
    #[cfg(target_arch = "x86_64")]
    if let Some(sse42) = detect_level().as_sse4_2() {
        levels.push(Level::Sse4_2(sse42));
    }
    levels
}

fn signal<F: Float>(n: usize, seed: u64) -> Vec<F> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            F::from_f64(2.0 * ((s >> 11) as f64) / ((1u64 << 53) as f64) - 1.0)
        })
        .collect()
}

fn bits<F: Float>(v: &[F]) -> Vec<u64> {
    v.iter().map(|x| x.to_f64().to_bits()).collect()
}

fn flat<F: Float>(v: &[Complex<F>]) -> Vec<F> {
    v.iter().flat_map(|c| [c.re, c.im]).collect()
}

fn pairs<F: Float>(v: &[F]) -> Vec<Complex<F>> {
    v.as_chunks::<2>()
        .0
        .iter()
        .map(|&[re, im]| Complex::new(re, im))
        .collect()
}

#[cfg(feature = "num-complex")]
fn nc_flat<F: Float>(v: &[num_complex::Complex<F>]) -> Vec<F> {
    v.iter().flat_map(|c| [c.re, c.im]).collect()
}

fn cfft_parity<F: Float + FloatSimdSealed>(order: usize, level: Level) {
    let n = 1usize << order;
    let mut plan = Cfft::<F>::with_level(order, level);
    let x_il = signal::<F>(2 * n, order as u64);
    let x_aos = pairs(&x_il);
    let ctx = format!("Cfft order={order} level={level:?}");

    let mut y_aos = vec![Complex::default(); n];
    let mut y_il = vec![F::ZERO; 2 * n];
    plan.forward_aos(&x_aos, &mut y_aos);
    plan.forward_interleaved(&x_il, &mut y_il);
    assert_eq!(bits(&y_il), bits(&flat(&y_aos)), "{ctx} forward");

    let mut z_aos = vec![Complex::default(); n];
    let mut z_il = vec![F::ZERO; 2 * n];
    plan.backward_aos(&y_aos, &mut z_aos);
    plan.backward_interleaved(&y_il, &mut z_il);
    assert_eq!(bits(&z_il), bits(&flat(&z_aos)), "{ctx} backward");
    plan.backward_aos_normalized(&y_aos, &mut z_aos);
    plan.backward_interleaved_normalized(&y_il, &mut z_il);
    assert_eq!(
        bits(&z_il),
        bits(&flat(&z_aos)),
        "{ctx} backward normalized"
    );

    #[cfg(feature = "num-complex")]
    {
        let x_nc: Vec<_> = x_aos
            .iter()
            .map(|c| num_complex::Complex::new(c.re, c.im))
            .collect();
        let mut y_nc = vec![num_complex::Complex::new(F::ZERO, F::ZERO); n];
        let mut z_nc = y_nc.clone();
        plan.forward_num_complex(&x_nc, &mut y_nc);
        assert_eq!(
            bits(&nc_flat(&y_nc)),
            bits(&y_il),
            "{ctx} forward num_complex"
        );
        plan.backward_num_complex(&y_nc, &mut z_nc);
        plan.backward_interleaved(&y_il, &mut z_il);
        assert_eq!(
            bits(&nc_flat(&z_nc)),
            bits(&z_il),
            "{ctx} backward num_complex"
        );
        plan.backward_num_complex_normalized(&y_nc, &mut z_nc);
        plan.backward_interleaved_normalized(&y_il, &mut z_il);
        assert_eq!(
            bits(&nc_flat(&z_nc)),
            bits(&z_il),
            "{ctx} normalized num_complex"
        );
    }
}

fn rfft_parity<F: Float + FloatSimdSealed>(order: usize, level: Level) {
    let n = 1usize << order;
    let spec = n / 2 + 1;
    let mut plan = Rfft::<F>::with_level(order, level);
    let x = signal::<F>(n, 7 + order as u64);
    let ctx = format!("Rfft order={order} level={level:?}");

    let mut y_aos = vec![Complex::default(); spec];
    let mut y_il = vec![F::ZERO; 2 * spec];
    plan.forward_aos(&x, &mut y_aos);
    plan.forward_interleaved(&x, &mut y_il);
    assert_eq!(bits(&y_il), bits(&flat(&y_aos)), "{ctx} forward");
    assert!(
        y_il[1] == F::ZERO && y_il[2 * spec - 1] == F::ZERO,
        "{ctx} DC/Nyquist imag"
    );

    let mut z_aos = vec![F::ZERO; n];
    let mut z_il = vec![F::ZERO; n];
    plan.backward_aos(&y_aos, &mut z_aos);
    plan.backward_interleaved(&y_il, &mut z_il);
    assert_eq!(bits(&z_il), bits(&z_aos), "{ctx} backward");
    plan.backward_aos_normalized(&y_aos, &mut z_aos);
    plan.backward_interleaved_normalized(&y_il, &mut z_il);
    assert_eq!(bits(&z_il), bits(&z_aos), "{ctx} backward normalized");

    // DC/Nyquist imaginary slots are ignored on read: NaN/Inf never reach the output.
    let mut poisoned = y_il.clone();
    poisoned[1] = F::from_f64(f64::NAN);
    poisoned[2 * spec - 1] = F::from_f64(f64::INFINITY);
    let mut z_p = vec![F::ZERO; n];
    plan.backward_interleaved_normalized(&poisoned, &mut z_p);
    assert_eq!(
        bits(&z_p),
        bits(&z_il),
        "{ctx} DC/Nyquist NaN/Inf isolation"
    );

    #[cfg(feature = "num-complex")]
    {
        let mut y_nc = vec![num_complex::Complex::new(F::ZERO, F::ZERO); spec];
        plan.forward_num_complex(&x, &mut y_nc);
        assert_eq!(
            bits(&nc_flat(&y_nc)),
            bits(&y_il),
            "{ctx} forward num_complex"
        );
        let mut z_nc = vec![F::ZERO; n];
        plan.backward_num_complex(&y_nc, &mut z_nc);
        plan.backward_interleaved(&y_il, &mut z_il);
        assert_eq!(bits(&z_nc), bits(&z_il), "{ctx} backward num_complex");
        y_nc[0].im = F::from_f64(f64::NEG_INFINITY);
        y_nc[spec - 1].im = F::from_f64(f64::NAN);
        plan.backward_num_complex_normalized(&y_nc, &mut z_nc);
        plan.backward_interleaved_normalized(&y_il, &mut z_il);
        assert_eq!(
            bits(&z_nc),
            bits(&z_il),
            "{ctx} num_complex NaN/Inf isolation"
        );

        // UnorderedSpectrum bridge <-> num_complex matches the AoS bridge bit for bit.
        let mut u = plan.alloc_unordered_spectrum();
        plan.try_forward_unordered_into(&x, &mut u).unwrap();
        let mut o_aos = vec![Complex::default(); spec];
        let mut o_nc = vec![num_complex::Complex::new(F::ZERO, F::ZERO); spec];
        plan.try_unordered_to_ordered_aos(&u, &mut o_aos).unwrap();
        plan.try_unordered_to_ordered_num_complex(&u, &mut o_nc)
            .unwrap();
        assert_eq!(
            bits(&nc_flat(&o_nc)),
            bits(&flat(&o_aos)),
            "{ctx} unordered->num_complex"
        );

        let mut from_aos = plan.alloc_unordered_spectrum();
        let mut from_nc = plan.alloc_unordered_spectrum();
        plan.try_ordered_aos_to_unordered(&y_aos, &mut from_aos)
            .unwrap();
        // `y_nc` carries NaN/-Inf in DC/Nyquist imag: ignored by the bridge.
        plan.try_ordered_num_complex_to_unordered(&y_nc, &mut from_nc)
            .unwrap();
        plan.try_unordered_to_ordered_aos(&from_aos, &mut o_aos)
            .unwrap();
        let mut o_aos2 = vec![Complex::default(); spec];
        plan.try_unordered_to_ordered_aos(&from_nc, &mut o_aos2)
            .unwrap();
        assert_eq!(
            bits(&flat(&o_aos2)),
            bits(&flat(&o_aos)),
            "{ctx} num_complex->unordered"
        );
    }
}

#[test]
fn cfft_interleaved_and_num_complex_match_aos_orders_0_to_16() {
    for level in test_levels() {
        for order in 0..=16 {
            cfft_parity::<f32>(order, level);
            cfft_parity::<f64>(order, level);
        }
    }
}

#[test]
fn rfft_interleaved_and_num_complex_match_aos_orders_1_to_16() {
    for level in test_levels() {
        for order in 1..=16 {
            rfft_parity::<f32>(order, level);
            rfft_parity::<f64>(order, level);
        }
    }
}

#[test]
fn interleaved_length_errors() {
    let mut c = Cfft::<f32>::new(4);
    let mut r = Rfft::<f64>::new(4);
    let short = FftError::LengthMismatch {
        buffer: "input",
        expected: 32,
        actual: 31,
    };
    assert_eq!(
        c.try_forward_interleaved(&[0.0; 31], &mut [0.0; 32]),
        Err(short)
    );
    assert_eq!(
        c.try_backward_interleaved(&[0.0; 32], &mut [0.0; 30]),
        Err(FftError::LengthMismatch {
            buffer: "output",
            expected: 32,
            actual: 30
        })
    );
    assert_eq!(
        r.try_forward_interleaved(&[0.0; 16], &mut [0.0; 17]),
        Err(FftError::LengthMismatch {
            buffer: "output",
            expected: 18,
            actual: 17
        })
    );
    assert_eq!(
        r.try_backward_interleaved(&[0.0; 17], &mut [0.0; 16]),
        Err(FftError::LengthMismatch {
            buffer: "input",
            expected: 18,
            actual: 17
        })
    );
    // Longer buffers are accepted; only the prefix is touched.
    let mut out = [9.0f32; 40];
    c.try_forward_interleaved(&[0.0; 33], &mut out).unwrap();
    assert!(out[..32].iter().all(|&v| v == 0.0) && out[32..].iter().all(|&v| v == 9.0));
}

#[cfg(feature = "num-complex")]
#[test]
fn num_complex_length_and_spectrum_errors() {
    use num_complex::Complex as Nc;
    let mut c = Cfft::<f64>::new(3);
    let mut r = Rfft::<f32>::new(5);
    let z64 = Nc::new(0.0f64, 0.0);
    let z32 = Nc::new(0.0f32, 0.0);
    assert_eq!(
        c.try_forward_num_complex(&[z64; 7], &mut [z64; 8]),
        Err(FftError::LengthMismatch {
            buffer: "input",
            expected: 8,
            actual: 7
        })
    );
    assert_eq!(
        r.try_forward_num_complex(&[0.0; 32], &mut [z32; 16]),
        Err(FftError::LengthMismatch {
            buffer: "output",
            expected: 17,
            actual: 16
        })
    );
    assert_eq!(
        r.try_backward_num_complex(&[z32; 17], &mut [0.0; 31]),
        Err(FftError::LengthMismatch {
            buffer: "output",
            expected: 32,
            actual: 31
        })
    );
    let other = Rfft::<f32>::new(6);
    let foreign = other.alloc_unordered_spectrum();
    assert!(matches!(
        r.try_unordered_to_ordered_num_complex(&foreign, &mut [z32; 17]),
        Err(FftError::IncompatibleSpectrum {
            expected_order: 5,
            actual_order: 6,
            ..
        })
    ));
    let mut own = r.alloc_unordered_spectrum();
    assert_eq!(
        r.try_ordered_num_complex_to_unordered(&[z32; 16], &mut own),
        Err(FftError::LengthMismatch {
            buffer: "input",
            expected: 17,
            actual: 16
        })
    );
    assert!(matches!(
        r.try_ordered_num_complex_to_unordered(&[z32; 17], &mut other.alloc_unordered_spectrum()),
        Err(FftError::IncompatibleSpectrum { .. })
    ));
}

#[test]
fn complex_helpers_and_conversions() {
    let z = Complex::new(3.0f64, -4.0);
    assert_eq!(z.conj(), Complex::new(3.0, 4.0));
    assert_eq!(z.mul_i(), Complex::new(4.0, 3.0));
    assert_eq!(z.mul_neg_i(), Complex::new(-4.0, -3.0));
    assert_eq!(z.mul_i().mul_neg_i(), z);
    assert_eq!(z.mul_i().mul_i(), Complex::new(-3.0, 4.0));
    assert_eq!(z.norm_sqr(), 25.0);
    assert_eq!(Complex::new(1.5f32, 2.5).norm_sqr(), 8.5);
    assert_eq!(Complex::from([1.0f32, 2.0]), Complex::new(1.0, 2.0));
    assert_eq!(Complex::from((1.0f64, 2.0)), Complex::new(1.0, 2.0));
    assert_eq!(<[f32; 2]>::from(Complex::new(1.0f32, 2.0)), [1.0, 2.0]);
    assert_eq!(<(f64, f64)>::from(Complex::new(1.0f64, 2.0)), (1.0, 2.0));
    #[cfg(feature = "num-complex")]
    {
        let n = num_complex::Complex::new(5.0f32, -6.0);
        assert_eq!(Complex::from(n), Complex::new(5.0, -6.0));
        assert_eq!(
            num_complex::Complex::from(Complex::new(5.0f64, -6.0)),
            num_complex::Complex::new(5.0, -6.0)
        );
        assert_eq!(Complex::from(n).conj().norm_sqr(), n.norm_sqr());
    }
}
