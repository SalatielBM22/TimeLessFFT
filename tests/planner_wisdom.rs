// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Integration tests for Etapa 3: microarchitecture-aware planner, `PlanMode`,
//! `Wisdom` serialization/isolation, and numerical equivalence of all candidate schedules.

use timeless_fft::{Cfft, Complex, FftError, Level, PlanMode, Rfft, Wisdom, detect_level};

fn active_simd_width_bits(level: Level) -> u16 {
    // Matches `src/plan/wisdom.rs::level_width_bits`: `v0.1.0` caps vector width at 256-bit
    // even on AVX-512 hosts.
    if level.is_fallback() {
        64
    } else {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if level.as_avx2().is_some() || level.as_avx512().is_some() {
                256
            } else {
                128
            }
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            let _ = level;
            128
        }
    }
}

fn gen_complex_f32(n: usize) -> Vec<Complex<f32>> {
    (0..n)
        .map(|i| {
            let t = i as f64 * 0.137;
            Complex::new(
                (t.sin() + 0.3 * (3.0 * t).cos()) as f32,
                (t.cos() - 0.2 * (5.0 * t).sin()) as f32,
            )
        })
        .collect()
}

fn gen_complex_f64(n: usize) -> Vec<Complex<f64>> {
    (0..n)
        .map(|i| {
            let t = i as f64 * 0.137;
            Complex::new(
                t.sin() + 0.3 * (3.0 * t).cos(),
                t.cos() - 0.2 * (5.0 * t).sin(),
            )
        })
        .collect()
}

fn gen_real_f32(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let t = i as f64 * 0.193;
            (t.sin() + 0.4 * (2.7 * t).cos() - 0.15 * (7.1 * t).sin()) as f32
        })
        .collect()
}

fn gen_real_f64(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let t = i as f64 * 0.193;
            t.sin() + 0.4 * (2.7 * t).cos() - 0.15 * (7.1 * t).sin()
        })
        .collect()
}

fn rel_l2_complex_f32(a: &[Complex<f32>], b: &[Complex<f32>]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let dr = f64::from(x.re) - f64::from(y.re);
        let di = f64::from(x.im) - f64::from(y.im);
        num += dr * dr + di * di;
        den += f64::from(x.re) * f64::from(x.re) + f64::from(x.im) * f64::from(x.im);
    }
    (num / den.max(1e-30)).sqrt()
}

fn rel_l2_complex_f64(a: &[Complex<f64>], b: &[Complex<f64>]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let dr = x.re - y.re;
        let di = x.im - y.im;
        num += dr * dr + di * di;
        den += x.re * x.re + x.im * x.im;
    }
    (num / den.max(1e-30)).sqrt()
}

fn rel_l2_real_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        num += d * d;
        den += x * x;
    }
    (num / den.max(1e-30)).sqrt()
}

#[test]
fn wisdom_roundtrip_and_validation() {
    let w0 = Wisdom::new();
    let fp = w0.arch_fingerprint().to_string();
    assert!(!fp.is_empty());
    assert!(w0.matches_current_host());

    let text = format!(
        "# comment line\n\ntimeless-fft-wisdom-v1\narch {fp}\ncfft f32 6 256 order6-interleaved\ncfft f64 12 256 bailey256-b2\nrfft f64 13 256 native-rfft\n"
    );
    let parsed = Wisdom::from_text(&text).expect("valid wisdom must parse");
    assert_eq!(parsed.len(), 3);
    assert!(parsed.matches_current_host());
    let serialized = parsed.to_text();
    let reparsed = Wisdom::from_text(&serialized).expect("round-trip must parse");
    assert_eq!(parsed, reparsed);

    let bad_cases = [
        "",
        "timeless-fft-wisdom-v99\narch x86_64:amd-zen1:l1=32k:l2=512k\n",
        "timeless-fft-wisdom-v1\ncfft f32 6 256 order6-aosoa\n",
        "timeless-fft-wisdom-v1\narch x\narch y\n",
        "timeless-fft-wisdom-v1\narch x\ncfft f32 6 256\n",
        "timeless-fft-wisdom-v1\narch x\ndct f32 6 256 default\n",
        "timeless-fft-wisdom-v1\narch x\ncfft f16 6 256 default\n",
        "timeless-fft-wisdom-v1\narch x\ncfft f32 99 256 default\n",
        "timeless-fft-wisdom-v1\narch x\nrfft f32 0 256 default\n",
        "timeless-fft-wisdom-v1\narch x\ncfft f32 6 1024 default\n",
        "timeless-fft-wisdom-v1\narch x\ncfft f32 6 256 unknown-sched\n",
        "timeless-fft-wisdom-v1\narch x\nrfft f32 12 256 stockham256-pad\n",
        "timeless-fft-wisdom-v1\narch x\ncfft f32 4 256 bailey256-b1\n",
        "timeless-fft-wisdom-v1\narch x\ncfft f64 7 256 bailey256-b2\n",
        "timeless-fft-wisdom-v1\narch x\ncfft f32 8 256 order6-interleaved\n",
        "timeless-fft-wisdom-v1\narch x\ncfft f32 5 256 order6-aosoa\n",
        "timeless-fft-wisdom-v1\narch x\ncfft f64 6 256 order6-interleaved\n",
        "timeless-fft-wisdom-v1\narch x\ncfft f32 6 128 order6-interleaved\n",
        "timeless-fft-wisdom-v1\narch x\ncfft f32 6 128 order6-aosoa\n",
        "timeless-fft-wisdom-v1\narch x\ncfft f32 12 128 bailey256-b1\n",
        "timeless-fft-wisdom-v1\narch x\ncfft f32 12 128 stockham256-pad\n",
        "timeless-fft-wisdom-v1\narch x\ncfft f32 5 256 stockham256-pad\n",
        "timeless-fft-wisdom-v1\narch x\nrfft f32 1 128 native-rfft\n",
        "timeless-fft-wisdom-v1\narch x\nrfft f64 5 256 native-rfft\n",
    ];
    for bad in bad_cases {
        let err = Wisdom::from_text(bad).expect_err("malformed wisdom must fail");
        assert!(
            matches!(err, FftError::InvalidWisdom { .. }),
            "got {err:?} for {bad:?}"
        );
    }
}

#[test]
fn wisdom_cross_cpu_isolation() {
    let foreign_text = "timeless-fft-wisdom-v1\narch sparc64:foreign-cpu:l1=16k:l2=128k\ncfft f32 6 256 order6-aosoa\nrfft f64 13 256 cfft-backed\n";
    let mut foreign = Wisdom::from_text(foreign_text).expect("foreign wisdom must parse cleanly");
    assert!(!foreign.matches_current_host());
    assert_eq!(foreign.len(), 2);

    let level = detect_level();
    let det_cfft = Cfft::<f32>::try_with_plan(6, level, PlanMode::Deterministic, None).unwrap();
    let iso_cfft =
        Cfft::<f32>::try_with_plan(6, level, PlanMode::Deterministic, Some(&mut foreign)).unwrap();
    assert_eq!(
        det_cfft.selected_schedule_name(),
        iso_cfft.selected_schedule_name()
    );

    let det_rfft = Rfft::<f64>::try_with_plan(13, level, PlanMode::Deterministic, None).unwrap();
    let iso_rfft =
        Rfft::<f64>::try_with_plan(13, level, PlanMode::Deterministic, Some(&mut foreign)).unwrap();
    assert_eq!(
        det_rfft.selected_schedule_name(),
        iso_rfft.selected_schedule_name()
    );
}

fn make_host_wisdom(entries: &[&str]) -> Wisdom {
    let fp = Wisdom::new().arch_fingerprint().to_string();
    let mut s = format!("timeless-fft-wisdom-v1\narch {fp}\n");
    for e in entries {
        s.push_str(e);
        s.push('\n');
    }
    Wisdom::from_text(&s).unwrap()
}

#[test]
fn all_cfft_candidate_schedules_numerically_equivalent() {
    let level = detect_level();
    let width = active_simd_width_bits(level);
    if width < 256 {
        // 256-bit CFFT candidate schedules (order6-interleaved, stockham256-*, bailey256-*)
        // only apply on >= 256-bit SIMD targets; verify deterministic fallback still works cleanly.
        let mut w = make_host_wisdom(&[&format!("cfft f32 6 {width} default")]);
        let mut p =
            Cfft::<f32>::try_with_plan(6, level, PlanMode::Deterministic, Some(&mut w)).unwrap();
        let input = gen_complex_f32(64);
        let mut fwd = vec![Complex::default(); 64];
        p.forward_aos(&input, &mut fwd);
        return;
    }

    // CFFT f32 order 6: interleaved vs AoSoA
    {
        let input = gen_complex_f32(64);
        let mut ref_plan = Cfft::<f32>::try_with_level(6, level).unwrap();
        let mut ref_fwd = vec![Complex::default(); 64];
        ref_plan.forward_aos(&input, &mut ref_fwd);

        for sched in ["order6-interleaved", "order6-aosoa"] {
            let mut w = make_host_wisdom(&[&format!("cfft f32 6 {width} {sched}")]);
            let mut p = Cfft::<f32>::try_with_plan(6, level, PlanMode::Deterministic, Some(&mut w))
                .unwrap();
            assert_eq!(p.selected_schedule_name(), sched);
            let mut fwd = vec![Complex::default(); 64];
            let mut bwd = vec![Complex::default(); 64];
            p.forward_aos(&input, &mut fwd);
            p.backward_aos(&fwd, &mut bwd);
            assert!(
                rel_l2_complex_f32(&fwd, &ref_fwd) < 2e-6,
                "order6 {sched} fwd mismatch"
            );
            let inv = 1.0 / 64.0f32;
            let scaled: Vec<_> = bwd
                .iter()
                .map(|c| Complex::new(c.re * inv, c.im * inv))
                .collect();
            assert!(
                rel_l2_complex_f32(&scaled, &input) < 2e-6,
                "order6 {sched} bwd mismatch"
            );
        }
    }

    // CFFT f64 orders 12..=15: Stockham (pad/nopad) + Bailey (b1/b2)
    for order in 12..=15 {
        let n = 1usize << order;
        let input = gen_complex_f64(n);
        let mut ref_plan = Cfft::<f64>::try_with_level(order, level).unwrap();
        let mut ref_fwd = vec![Complex::default(); n];
        ref_plan.forward_aos(&input, &mut ref_fwd);

        for sched in [
            "stockham256-pad",
            "stockham256-nopad",
            "bailey256-b1",
            "bailey256-b2",
        ] {
            let mut w = make_host_wisdom(&[&format!("cfft f64 {order} {width} {sched}")]);
            let mut p =
                Cfft::<f64>::try_with_plan(order, level, PlanMode::Deterministic, Some(&mut w))
                    .unwrap();
            assert_eq!(p.selected_schedule_name(), sched);
            let mut fwd = vec![Complex::default(); n];
            let mut bwd = vec![Complex::default(); n];
            p.forward_aos(&input, &mut fwd);
            p.backward_aos(&fwd, &mut bwd);
            assert!(
                rel_l2_complex_f64(&fwd, &ref_fwd) < 1e-12,
                "f64 ord={order} {sched} fwd"
            );
            let inv = 1.0 / n as f64;
            let scaled: Vec<_> = bwd
                .iter()
                .map(|c| Complex::new(c.re * inv, c.im * inv))
                .collect();
            assert!(
                rel_l2_complex_f64(&scaled, &input) < 1e-12,
                "f64 ord={order} {sched} bwd"
            );
        }
    }

    // CFFT f32 orders 13..=16: Stockham/Bailey candidates
    for order in 13..=16 {
        let n = 1usize << order;
        let input = gen_complex_f32(n);
        let mut ref_plan = Cfft::<f32>::try_with_level(order, level).unwrap();
        let mut ref_fwd = vec![Complex::default(); n];
        ref_plan.forward_aos(&input, &mut ref_fwd);

        let scheds: &[&str] = if order <= 15 {
            &[
                "stockham256-pad",
                "stockham256-nopad",
                "bailey256-b1",
                "bailey256-b2",
            ]
        } else {
            &["bailey256-b1", "bailey256-b2"]
        };
        for &sched in scheds {
            let mut w = make_host_wisdom(&[&format!("cfft f32 {order} {width} {sched}")]);
            let mut p =
                Cfft::<f32>::try_with_plan(order, level, PlanMode::Deterministic, Some(&mut w))
                    .unwrap();
            assert_eq!(p.selected_schedule_name(), sched);
            let mut fwd = vec![Complex::default(); n];
            p.forward_aos(&input, &mut fwd);
            assert!(
                rel_l2_complex_f32(&fwd, &ref_fwd) < 5e-6,
                "f32 ord={order} {sched} fwd"
            );
        }
    }
}

#[test]
fn all_rfft_candidate_schedules_numerically_equivalent() {
    let level = detect_level();
    let width = active_simd_width_bits(level);

    // Include order = 7 (N = 128) to exercise the fused rfft_codelets.rs cfft-backed path
    // alongside native-rfft across all SIMD widths (including 128-bit NEON and SSE4.2).
    for &order in &[7usize, 12, 13, 14, 15, 16] {
        let n = 1usize << order;
        let spec_len = n / 2 + 1;

        // f64
        let in64 = gen_real_f64(n);
        let mut w_nat = make_host_wisdom(&[&format!("rfft f64 {order} {width} native-rfft")]);
        let mut w_cfft = make_host_wisdom(&[&format!("rfft f64 {order} {width} cfft-backed")]);
        let mut p_nat =
            Rfft::<f64>::try_with_plan(order, level, PlanMode::Deterministic, Some(&mut w_nat))
                .unwrap();
        let mut p_cfft =
            Rfft::<f64>::try_with_plan(order, level, PlanMode::Deterministic, Some(&mut w_cfft))
                .unwrap();
        assert_eq!(p_nat.selected_schedule_name(), "native-rfft");
        assert_eq!(p_cfft.selected_schedule_name(), "cfft-backed");
        let mut s_nat = vec![Complex::default(); spec_len];
        let mut s_cfft = vec![Complex::default(); spec_len];
        p_nat.forward_aos(&in64, &mut s_nat);
        p_cfft.forward_aos(&in64, &mut s_cfft);
        assert!(
            rel_l2_complex_f64(&s_nat, &s_cfft) < 1e-12,
            "rfft f64 ord={order} fwd"
        );
        let mut b_nat = vec![0.0f64; n];
        let mut b_cfft = vec![0.0f64; n];
        p_nat.backward_aos(&s_nat, &mut b_nat);
        p_cfft.backward_aos(&s_cfft, &mut b_cfft);
        assert!(
            rel_l2_real_f64(&b_nat, &b_cfft) < 1e-12,
            "rfft f64 ord={order} bwd"
        );

        // f32
        let in32 = gen_real_f32(n);
        let mut w_nat32 = make_host_wisdom(&[&format!("rfft f32 {order} {width} native-rfft")]);
        let mut w_cfft32 = make_host_wisdom(&[&format!("rfft f32 {order} {width} cfft-backed")]);
        let mut p_nat32 =
            Rfft::<f32>::try_with_plan(order, level, PlanMode::Deterministic, Some(&mut w_nat32))
                .unwrap();
        let mut p_cfft32 =
            Rfft::<f32>::try_with_plan(order, level, PlanMode::Deterministic, Some(&mut w_cfft32))
                .unwrap();
        assert_eq!(p_nat32.selected_schedule_name(), "native-rfft");
        assert_eq!(p_cfft32.selected_schedule_name(), "cfft-backed");
        let mut s_nat32 = vec![Complex::default(); spec_len];
        let mut s_cfft32 = vec![Complex::default(); spec_len];
        p_nat32.forward_aos(&in32, &mut s_nat32);
        p_cfft32.forward_aos(&in32, &mut s_cfft32);
        assert!(
            rel_l2_complex_f32(&s_nat32, &s_cfft32) < 5e-6,
            "rfft f32 ord={order} fwd"
        );
    }
}

#[cfg(feature = "std")]
#[test]
fn measure_populates_and_reuses_wisdom() {
    let level = detect_level();
    let mut wisdom = Wisdom::new();

    let c6 = Cfft::<f32>::try_with_plan(6, level, PlanMode::Measure, Some(&mut wisdom)).unwrap();
    let c12 = Cfft::<f64>::try_with_plan(12, level, PlanMode::Measure, Some(&mut wisdom)).unwrap();
    let r13 = Rfft::<f64>::try_with_plan(13, level, PlanMode::Measure, Some(&mut wisdom)).unwrap();

    assert_eq!(wisdom.len(), 3);
    let text = wisdom.to_text();
    let mut reloaded = Wisdom::from_text(&text).unwrap();

    let c6_re =
        Cfft::<f32>::try_with_plan(6, level, PlanMode::Deterministic, Some(&mut reloaded)).unwrap();
    let c12_re =
        Cfft::<f64>::try_with_plan(12, level, PlanMode::Deterministic, Some(&mut reloaded))
            .unwrap();
    let r13_re =
        Rfft::<f64>::try_with_plan(13, level, PlanMode::Deterministic, Some(&mut reloaded))
            .unwrap();

    assert_eq!(c6.selected_schedule_name(), c6_re.selected_schedule_name());
    assert_eq!(
        c12.selected_schedule_name(),
        c12_re.selected_schedule_name()
    );
    assert_eq!(
        r13.selected_schedule_name(),
        r13_re.selected_schedule_name()
    );
}
