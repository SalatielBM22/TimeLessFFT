// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Real-time spectrum analyzer using a periodic Hann window and
//! `Rfft::forward_sqr_mag` in `f32`, converting bins to calibrated dBFS
//! (with coherent gain compensation) and reporting detected multi-tone peaks.

use core::f32::consts::TAU;
use timeless_fft::Rfft;

fn main() {
    let order = 11;
    let n = 1usize << order; // 2048
    let fs = 48_000.0_f32;
    let mut rfft = Rfft::<f32>::new(order);

    // Multi-tone test signal: (frequency_hz, amplitude_dbfs)
    let tones = [
        (997.0_f32, 0.0_f32),
        (3_001.0_f32, -12.0_f32),
        (9_973.0_f32, -24.0_f32),
    ];
    let mut signal = vec![0.0_f32; n];
    for &(freq, dbfs) in &tones {
        let amp = 10.0_f32.powf(dbfs / 20.0);
        for (i, s) in signal.iter_mut().enumerate() {
            *s += amp * (TAU * freq * (i as f32) / fs).sin();
        }
    }

    // Periodic Hann window + coherent gain (CG = (1/N) * sum(w))
    let mut windowed = vec![0.0_f32; n];
    let mut win_sum = 0.0_f32;
    for (i, (&x, out)) in signal.iter().zip(windowed.iter_mut()).enumerate() {
        let w = 0.5 * (1.0 - (TAU * i as f32 / n as f32).cos());
        win_sum += w;
        *out = x * w;
    }
    let coherent_gain = win_sum / n as f32;

    // Compute squared magnitudes of the N/2 + 1 Hermitian bins
    let spec_len = rfft.spectrum_size();
    let mut sqr_mag = vec![0.0_f32; spec_len];
    rfft.forward_sqr_mag(&windowed, &mut sqr_mag);

    // Convert squared magnitude to calibrated peak-sine dBFS
    let half = n / 2;
    let denom = n as f32 * coherent_gain;
    let mut mag_dbfs = vec![-140.0_f32; spec_len];
    for (k, (&p, out_db)) in sqr_mag.iter().zip(mag_dbfs.iter_mut()).enumerate() {
        let one_sided = if k == 0 || k == half { 1.0 } else { 2.0 };
        let amp = one_sided * p.sqrt() / denom;
        *out_db = if amp > 1e-7 {
            20.0 * amp.log10()
        } else {
            -140.0
        };
    }

    println!(
        "=== Spectrum Analyzer (N = {n}, fs = {fs:.0} Hz, Hann window, CG = {coherent_gain:.4}) ==="
    );
    println!("{:>6}  {:>10}  {:>10}", "Bin", "Freq (Hz)", "Level (dBFS)");
    let mut detected = 0usize;
    for k in 1..(spec_len - 1) {
        if mag_dbfs[k] > -40.0 && mag_dbfs[k] > mag_dbfs[k - 1] && mag_dbfs[k] >= mag_dbfs[k + 1] {
            let bin_hz = k as f32 * fs / n as f32;
            println!("{:>6}  {:>10.2}  {:>10.2}", k, bin_hz, mag_dbfs[k]);
            detected += 1;
        }
    }
    assert_eq!(detected, tones.len());
}
