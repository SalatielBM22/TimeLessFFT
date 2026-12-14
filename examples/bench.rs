// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use std::env;
use std::hint::black_box;
use std::time::Instant;
use timeless_fft::{Cfft, Complex, Float, FloatSimdSealed, Rfft, detect_level};

fn median_secs(rounds: usize, mut f: impl FnMut()) -> f64 {
    let mut times = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64());
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times[rounds / 2]
}

fn bench_cfft_f32(order: usize, iters: usize) -> (f64, f64) {
    let n = 1usize << order;
    let mut fft = Cfft::<f32>::new(order);
    let inp: Vec<Complex<f32>> = (0..n)
        .map(|i| Complex::new(((i as f32) * 0.013).sin(), ((i as f32) * 0.029).cos()))
        .collect();
    let mut out = vec![Complex::default(); n];

    for _ in 0..8 {
        fft.forward_aos(black_box(&inp), black_box(&mut out));
    }

    let round_iters = (iters / 5).max(8);
    let secs = median_secs(5, || {
        for _ in 0..round_iters {
            fft.forward_aos(black_box(&inp), black_box(&mut out));
        }
    });
    let us = (secs / round_iters as f64) * 1e6;
    let mflops = (5.0 * (n as f64) * (order as f64) * (round_iters as f64)) / (secs * 1e6);
    (us, mflops)
}

fn bench_cfft_f64(order: usize, iters: usize) -> (f64, f64) {
    let n = 1usize << order;
    let mut fft = Cfft::<f64>::new(order);
    let inp: Vec<Complex<f64>> = (0..n)
        .map(|i| Complex::new(((i as f64) * 0.013).sin(), ((i as f64) * 0.029).cos()))
        .collect();
    let mut out = vec![Complex::default(); n];

    for _ in 0..8 {
        fft.forward_aos(black_box(&inp), black_box(&mut out));
    }

    let round_iters = (iters / 5).max(8);
    let secs = median_secs(5, || {
        for _ in 0..round_iters {
            fft.forward_aos(black_box(&inp), black_box(&mut out));
        }
    });
    let us = (secs / round_iters as f64) * 1e6;
    let mflops = (5.0 * (n as f64) * (order as f64) * (round_iters as f64)) / (secs * 1e6);
    (us, mflops)
}

fn bench_rfft_f32(order: usize, iters: usize) -> (f64, f64) {
    let n = 1usize << order;
    let mut rfft = Rfft::<f32>::new(order);
    let inp: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.017).sin()).collect();
    let mut out = vec![Complex::default(); rfft.spectrum_size()];

    for _ in 0..8 {
        rfft.forward_aos(black_box(&inp), black_box(&mut out));
    }

    let round_iters = (iters / 5).max(8);
    let secs = median_secs(5, || {
        for _ in 0..round_iters {
            rfft.forward_aos(black_box(&inp), black_box(&mut out));
        }
    });
    let us = (secs / round_iters as f64) * 1e6;
    let mflops = (2.5 * (n as f64) * (order as f64) * (round_iters as f64)) / (secs * 1e6);
    (us, mflops)
}

fn bench_rfft_f64(order: usize, iters: usize) -> (f64, f64) {
    let n = 1usize << order;
    let mut rfft = Rfft::<f64>::new(order);
    let inp: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.017).sin()).collect();
    let mut out = vec![Complex::default(); rfft.spectrum_size()];

    for _ in 0..8 {
        rfft.forward_aos(black_box(&inp), black_box(&mut out));
    }

    let round_iters = (iters / 5).max(8);
    let secs = median_secs(5, || {
        for _ in 0..round_iters {
            rfft.forward_aos(black_box(&inp), black_box(&mut out));
        }
    });
    let us = (secs / round_iters as f64) * 1e6;
    let mflops = (2.5 * (n as f64) * (order as f64) * (round_iters as f64)) / (secs * 1e6);
    (us, mflops)
}

/// Instantiate the interleaved / `num-complex` entrypoints (#42) for the asm audit.
fn interleaved_audit<F: Float + FloatSimdSealed>(order: usize) {
    let n = 1usize << order;
    let x = vec![F::HALF; 2 * n];
    let (mut y, mut z) = (vec![F::ZERO; 2 * n], vec![F::ZERO; 2 * n]);
    let mut c = Cfft::<F>::new(order);
    c.forward_interleaved(black_box(&x), black_box(&mut y));
    c.backward_interleaved_normalized(black_box(&y), black_box(&mut z));
    let mut r = Rfft::<F>::new(order);
    r.forward_interleaved(black_box(&x[..n]), black_box(&mut y[..n + 2]));
    r.backward_interleaved_normalized(black_box(&y[..n + 2]), black_box(&mut z[..n]));
    #[cfg(feature = "num-complex")]
    {
        let mut s = vec![num_complex::Complex::new(F::ZERO, F::ZERO); n / 2 + 1];
        r.forward_num_complex(black_box(&x[..n]), black_box(&mut s));
        r.backward_num_complex(black_box(&s), black_box(&mut z[..n]));
    }
    black_box((&y, &z));
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "--interleaved-audit") {
        for order in [4usize, 6, 7, 8, 9, 10, 12, 14, 16] {
            interleaved_audit::<f32>(order);
            interleaved_audit::<f64>(order);
        }
        return;
    }
    if args.iter().any(|a| a == "--unordered-audit") {
        for &order in &[6usize, 8, 9, 10] {
            let n = 1usize << order;
            let mut r32 = Rfft::<f32>::new(order);
            let x32 = vec![0.5f32; n];
            let mut u32a = vec![0.0f32; n];
            let mut u32b = vec![0.0f32; n];
            let mut u32c = vec![0.0f32; n];
            let mut y32 = vec![0.0f32; n];
            r32.forward_unordered(black_box(&x32), black_box(&mut u32a));
            r32.forward_unordered(black_box(&x32), black_box(&mut u32b));
            r32.zconvolve_accumulate(
                black_box(&u32a),
                black_box(&u32b),
                black_box(&mut u32c),
                2.0 / (n as f32),
            );
            r32.backward_unordered(black_box(&u32c), black_box(&mut y32));

            let mut r64 = Rfft::<f64>::new(order);
            let x64 = vec![0.5f64; n];
            let mut u64a = vec![0.0f64; n];
            let mut u64b = vec![0.0f64; n];
            let mut u64c = vec![0.0f64; n];
            let mut y64 = vec![0.0f64; n];
            r64.forward_unordered(black_box(&x64), black_box(&mut u64a));
            r64.forward_unordered(black_box(&x64), black_box(&mut u64b));
            r64.zconvolve_accumulate(
                black_box(&u64a),
                black_box(&u64b),
                black_box(&mut u64c),
                2.0 / (n as f64),
            );
            r64.backward_unordered(black_box(&u64c), black_box(&mut y64));

            // Unit-scale 4-FMA paths (#52): unordered + ordered SoA CMAC
            r32.zconvolve_accumulate(&u32a, &u32b, black_box(&mut u32c), black_box(1.0));
            r64.zconvolve_accumulate(&u64a, &u64b, black_box(&mut u64c), black_box(1.0));
            let h = n / 2 + 1;
            let (s32, s64) = (vec![0.25f32; h], vec![0.25f64; h]);
            let (mut c32r, mut c32i) = (vec![0.0f32; h], vec![0.0f32; h]);
            let (mut c64r, mut c64i) = (vec![0.0f64; h], vec![0.0f64; h]);
            r32.zconvolve_accumulate_soa(
                black_box(&s32),
                &s32,
                &s32,
                &s32,
                &mut c32r,
                black_box(&mut c32i),
                black_box(1.0),
            );
            r64.zconvolve_accumulate_soa(
                black_box(&s64),
                &s64,
                &s64,
                &s64,
                &mut c64r,
                black_box(&mut c64i),
                black_box(1.0),
            );
            black_box((&c32r, &c32i, &c64r, &c64i));
        }
        return;
    }
    let csv_mode = args.get(1).is_some_and(|a| a == "--csv");
    let runner = args.get(2).map(String::as_str).unwrap_or("local");
    let cpu = args.get(3).map(String::as_str).unwrap_or("unknown");
    let level = format!("{:?}", detect_level());

    let cases = [
        (6, 50_000),
        (7, 30_000),
        (8, 15_000),
        (9, 8_000),
        (10, 4_000),
        (11, 2_000),
        (12, 1_000),
        (13, 500),
        (14, 250),
        (15, 120),
        (16, 40),
    ];

    if csv_mode {
        println!("runner,cpu,simd_level,domain,dtype,N,median_us,mflops");
        for &(order, iters) in &cases {
            let n = 1usize << order;
            let (c32_us, c32_mf) = bench_cfft_f32(order, iters);
            let (c64_us, c64_mf) = bench_cfft_f64(order, iters);
            let (r32_us, r32_mf) = bench_rfft_f32(order, iters);
            let (r64_us, r64_mf) = bench_rfft_f64(order, iters);
            println!("{runner},{cpu},{level},CFFT,f32,{n},{c32_us:.4},{c32_mf:.2}");
            println!("{runner},{cpu},{level},CFFT,f64,{n},{c64_us:.4},{c64_mf:.2}");
            println!("{runner},{cpu},{level},RFFT,f32,{n},{r32_us:.4},{r32_mf:.2}");
            println!("{runner},{cpu},{level},RFFT,f64,{n},{r64_us:.4},{r64_mf:.2}");
        }
        return;
    }

    println!("TimeLessFFT (timeless-fft) benchmark (SIMD level: {level})");
    println!(
        "{:>6} | {:>18} | {:>18} | {:>18} | {:>18}",
        "N", "CFFT f32", "CFFT f64", "RFFT f32", "RFFT f64"
    );
    println!("{}", "-".repeat(90));
    for &(order, iters) in &cases {
        let n = 1usize << order;
        let (c32_us, c32_mf) = bench_cfft_f32(order, iters);
        let (c64_us, c64_mf) = bench_cfft_f64(order, iters);
        let (r32_us, r32_mf) = bench_rfft_f32(order, iters);
        let (r64_us, r64_mf) = bench_rfft_f64(order, iters);
        println!(
            "{n:>6} | {c32_us:>7.2}us {c32_mf:>6.0}MF | {c64_us:>7.2}us {c64_mf:>6.0}MF | {r32_us:>7.2}us {r32_mf:>6.0}MF | {r64_us:>7.2}us {r64_mf:>6.0}MF"
        );
    }
}
