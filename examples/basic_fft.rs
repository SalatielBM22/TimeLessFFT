// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Demonstrates `Cfft<f32>` (AoS & SoA) and `Rfft<f64>` (AoS) on a prime-frequency
//! 997 Hz test tone at 48 kHz, verifying peak bin detection, round-trip accuracy,
//! and Parseval energy conservation.

use core::f64::consts::TAU;
use timeless_fft::{Cfft, Complex, Rfft};

fn main() {
    let order = 10;
    let n = 1usize << order; // 1024
    let fs = 48_000.0_f64;
    let freq_hz = 997.0_f64; // AES17 prime tone

    // --- 1. Complex FFT (f32): AoS + SoA ---
    let mut cfft = Cfft::<f32>::new(order);
    let mut in_aos = Vec::with_capacity(n);
    let mut in_re = Vec::with_capacity(n);
    let mut in_im = Vec::with_capacity(n);
    for i in 0..n {
        let phase = TAU * freq_hz * (i as f64) / fs;
        let re = phase.cos() as f32;
        let im = phase.sin() as f32;
        in_aos.push(Complex::new(re, im));
        in_re.push(re);
        in_im.push(im);
    }

    let mut spec_aos = vec![Complex::default(); n];
    let mut spec_re = vec![0.0_f32; n];
    let mut spec_im = vec![0.0_f32; n];
    let mut roundtrip_c = vec![Complex::default(); n];

    cfft.forward_aos(&in_aos, &mut spec_aos);
    cfft.forward_soa(&in_re, &in_im, &mut spec_re, &mut spec_im);
    cfft.backward_aos(&spec_aos, &mut roundtrip_c);

    let (peak_bin_c, _) = spec_aos
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            (a.re * a.re + a.im * a.im)
                .partial_cmp(&(b.re * b.re + b.im * b.im))
                .unwrap()
        })
        .unwrap();

    let max_soa_diff = spec_aos
        .iter()
        .zip(spec_re.iter().zip(spec_im.iter()))
        .map(|(c, (&r, &i))| (c.re - r).abs().max((c.im - i).abs()))
        .fold(0.0_f32, f32::max);

    let inv_n = 1.0 / n as f32;
    let max_rt_err_c = in_aos
        .iter()
        .zip(roundtrip_c.iter())
        .map(|(a, b)| (a.re - b.re * inv_n).abs().max((a.im - b.im * inv_n).abs()))
        .fold(0.0_f32, f32::max);

    let e_time_c: f64 = in_aos
        .iter()
        .map(|c| (c.re as f64).powi(2) + (c.im as f64).powi(2))
        .sum();
    let e_freq_c: f64 = spec_aos
        .iter()
        .map(|c| (c.re as f64).powi(2) + (c.im as f64).powi(2))
        .sum::<f64>()
        / n as f64;
    let parseval_c = (e_freq_c - e_time_c).abs() / e_time_c;

    println!("=== Cfft<f32> (N = {n}, fs = {fs:.0} Hz, tone = {freq_hz:.0} Hz) ===");
    println!(
        "Peak bin: {peak_bin_c} ({:.2} Hz)",
        peak_bin_c as f64 * fs / n as f64
    );
    println!("AoS vs SoA max diff: {max_soa_diff:.3e}");
    println!("Round-trip max err:  {max_rt_err_c:.3e}");
    println!("Parseval rel err:    {parseval_c:.3e}");

    // --- 2. Real FFT (f64): AoS ---
    let mut rfft = Rfft::<f64>::new(order);
    let real_in: Vec<f64> = (0..n)
        .map(|i| (TAU * freq_hz * (i as f64) / fs).sin())
        .collect();
    let mut spec_r = vec![Complex::default(); rfft.spectrum_size()];
    let mut roundtrip_r = vec![0.0_f64; n];

    rfft.forward_aos(&real_in, &mut spec_r);
    rfft.backward_aos(&spec_r, &mut roundtrip_r);

    let (peak_bin_r, _) = spec_r
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            (a.re * a.re + a.im * a.im)
                .partial_cmp(&(b.re * b.re + b.im * b.im))
                .unwrap()
        })
        .unwrap();

    // Rfft::backward_aos scales by N / 2
    let rfft_scale = 2.0 / n as f64;
    let max_rt_err_r = real_in
        .iter()
        .zip(roundtrip_r.iter())
        .map(|(&a, &b)| (a - b * rfft_scale).abs())
        .fold(0.0_f64, f64::max);

    let e_time_r: f64 = real_in.iter().map(|&x| x * x).sum();
    let half = n / 2;
    let e_freq_r: f64 = spec_r
        .iter()
        .enumerate()
        .map(|(k, c)| {
            let weight = if k == 0 || k == half { 1.0 } else { 2.0 };
            weight * (c.re * c.re + c.im * c.im)
        })
        .sum::<f64>()
        / n as f64;
    let parseval_r = (e_freq_r - e_time_r).abs() / e_time_r;

    println!("\n=== Rfft<f64> (N = {n}, fs = {fs:.0} Hz, tone = {freq_hz:.0} Hz) ===");
    println!(
        "Peak bin: {peak_bin_r} ({:.2} Hz)",
        peak_bin_r as f64 * fs / n as f64
    );
    println!("Round-trip max err:  {max_rt_err_r:.3e}");
    println!("Parseval rel err:    {parseval_r:.3e}");

    assert_eq!(peak_bin_c, 21);
    assert_eq!(peak_bin_r, 21);
    assert!(max_rt_err_c < 1e-5);
    assert!(parseval_c < 1e-5);
    assert!(max_rt_err_r < 1e-13);
    assert!(parseval_r < 1e-14);
}
