// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Real-time Uniformly Partitioned Overlap-Save (UPOLS / FDL) convolution using
//! the fallible, plan-tagged [`UnorderedSpectrum`] API:
//! `Rfft::alloc_unordered_spectrum`, `try_forward_unordered_into`,
//! `try_zconvolve_accumulate_typed`, and `try_backward_unordered_from`.
//!
//! Zero heap allocations occur inside the block-processing loop.

use core::f32::consts::TAU;
use timeless_fft::{FftError, Rfft};

fn main() -> Result<(), FftError> {
    let block_size = 256;
    let fft_order = 9; // N = 512 = 2 * block_size
    let fft_size = 1usize << fft_order;
    let num_partitions = 4; // IR length = 1024 samples
    let ir_len = block_size * num_partitions;
    let num_blocks = 16;
    let signal_len = block_size * num_blocks;

    let mut rfft = Rfft::<f32>::try_new(fft_order)?;
    let scaling = 2.0 / fft_size as f32; // backward_unordered(forward_unordered(x)) == (N/2) * x

    // Synthetic exponentially decaying impulse response (reverb-like tail)
    let ir: Vec<f32> = (0..ir_len)
        .map(|i| {
            let decay = (-4.5 * i as f32 / ir_len as f32).exp();
            let carrier = (TAU * 31.0 * i as f32 / ir_len as f32).cos();
            0.25 * decay * carrier
        })
        .collect();

    // Multi-component input signal
    let input: Vec<f32> = (0..signal_len)
        .map(|i| {
            let t = i as f32 / 48_000.0;
            0.6 * (TAU * 440.0 * t).sin() + 0.4 * (TAU * 1_997.0 * t).cos()
        })
        .collect();

    // Pre-transform each IR partition once into plan-tagged unordered spectra
    let mut ir_spectra: Vec<_> = (0..num_partitions)
        .map(|_| rfft.alloc_unordered_spectrum())
        .collect();
    let mut pad_buf = vec![0.0_f32; fft_size];
    for (p, ir_spec) in ir_spectra.iter_mut().enumerate() {
        pad_buf.fill(0.0);
        pad_buf[..block_size].copy_from_slice(&ir[p * block_size..(p + 1) * block_size]);
        rfft.try_forward_unordered_into(&pad_buf, ir_spec)?;
    }

    // Pre-allocate real-time state (Frequency-Domain Delay Line + scratch buffers)
    let mut fdl: Vec<_> = (0..num_partitions)
        .map(|_| rfft.alloc_unordered_spectrum())
        .collect();
    let mut fdl_head = 0usize;
    let mut overlap_in = vec![0.0_f32; fft_size];
    let mut accum = rfft.alloc_unordered_spectrum();
    let mut time_out = vec![0.0_f32; fft_size];
    let mut output = vec![0.0_f32; signal_len];

    // --- Real-time processing loop (zero heap allocations) ---
    for blk in 0..num_blocks {
        // Overlap-Save shift: keep previous B samples in [0..B], copy new B samples into [B..2B]
        overlap_in.copy_within(block_size..fft_size, 0);
        let blk_start = blk * block_size;
        overlap_in[block_size..fft_size].copy_from_slice(&input[blk_start..blk_start + block_size]);

        // Forward unordered RFFT directly into current FDL slot
        rfft.try_forward_unordered_into(&overlap_in, &mut fdl[fdl_head])?;

        // Multiply-accumulate across all partitions in plan-checked unordered layout
        accum.clear();
        for (p, ir_spec) in ir_spectra.iter().enumerate() {
            let slot = (fdl_head + num_partitions - p) % num_partitions;
            rfft.try_zconvolve_accumulate_typed(&fdl[slot], ir_spec, &mut accum, scaling)?;
        }

        // Inverse unordered RFFT; second half [B..2B] is alias-free linear convolution
        rfft.try_backward_unordered_from(&accum, &mut time_out)?;
        output[blk_start..blk_start + block_size].copy_from_slice(&time_out[block_size..fft_size]);

        fdl_head = (fdl_head + 1) % num_partitions;
    }

    // Verify against direct time-domain linear convolution
    let mut ref_out = vec![0.0_f64; signal_len];
    for (n, ref_sample) in ref_out.iter_mut().enumerate() {
        let mut sum = 0.0_f64;
        let max_k = n.min(ir_len - 1);
        for k in 0..=max_k {
            sum += input[n - k] as f64 * ir[k] as f64;
        }
        *ref_sample = sum;
    }

    let mut sq_err = 0.0_f64;
    let mut sq_ref = 0.0_f64;
    let mut max_abs_err = 0.0_f64;
    for (&y, &r) in output.iter().zip(ref_out.iter()) {
        let e = (y as f64 - r).abs();
        max_abs_err = max_abs_err.max(e);
        sq_err += e * e;
        sq_ref += r * r;
    }
    let rms_err = (sq_err / signal_len as f64).sqrt();
    let snr_db = 10.0 * (sq_ref / sq_err.max(1e-30)).log10();

    println!(
        "UPOLS Partitioned Convolution (B = {block_size}, N = {fft_size}, P = {num_partitions}, IR = {ir_len} taps)"
    );
    println!("RMS error vs direct time-domain: {rms_err:.3e}");
    println!("Max abs error:                   {max_abs_err:.3e}");
    println!("Measured SNR:                    {snr_db:.2} dB");

    assert!(rms_err < 1e-5);
    assert!(snr_db > 115.0);
    Ok(())
}
