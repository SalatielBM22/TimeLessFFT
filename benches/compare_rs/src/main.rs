// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use microfft::Complex32;
use realfft::RealFftPlanner;
use std::hint::black_box;
use std::time::Instant;
use timeless_fft::{Cfft, Complex, Rfft};

fn measure_rounds(rounds: usize, mut f: impl FnMut()) -> (f64, f64) {
    let mut times = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64());
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let med = times[rounds / 2];
    let p95 = times[((rounds - 1) as f64 * 0.95) as usize];
    (med, p95)
}

fn bench_timeless_cfft_f32(order: usize, iters: usize) {
    let n = 1usize << order;
    let mut fft = Cfft::<f32>::new(order);
    let inp: Vec<Complex<f32>> = (0..n)
        .map(|i| Complex::new(((i as f32) * 0.013).sin(), ((i as f32) * 0.029).cos()))
        .collect();
    let mut out = vec![Complex::default(); n];
    for _ in 0..8 {
        fft.forward_aos(black_box(&inp), black_box(&mut out));
    }
    let rounds = 11;
    let round_iters = (iters / rounds).max(8);
    let (med_s, p95_s) = measure_rounds(rounds, || {
        for _ in 0..round_iters {
            fft.forward_aos(black_box(&inp), black_box(&mut out));
        }
    });
    let med_us = (med_s / round_iters as f64) * 1e6;
    let p95_us = (p95_s / round_iters as f64) * 1e6;
    let mflops = (5.0 * (n as f64) * (order as f64) * (round_iters as f64)) / (med_s * 1e6);
    println!("timeless_fft,CFFT,f32,{n},{med_us:.4},{p95_us:.4},{mflops:.2},PASS");
}

fn bench_timeless_cfft_f64(order: usize, iters: usize) {
    let n = 1usize << order;
    let mut fft = Cfft::<f64>::new(order);
    let inp: Vec<Complex<f64>> = (0..n)
        .map(|i| Complex::new(((i as f64) * 0.013).sin(), ((i as f64) * 0.029).cos()))
        .collect();
    let mut out = vec![Complex::default(); n];
    for _ in 0..8 {
        fft.forward_aos(black_box(&inp), black_box(&mut out));
    }
    let rounds = 11;
    let round_iters = (iters / rounds).max(8);
    let (med_s, p95_s) = measure_rounds(rounds, || {
        for _ in 0..round_iters {
            fft.forward_aos(black_box(&inp), black_box(&mut out));
        }
    });
    let med_us = (med_s / round_iters as f64) * 1e6;
    let p95_us = (p95_s / round_iters as f64) * 1e6;
    let mflops = (5.0 * (n as f64) * (order as f64) * (round_iters as f64)) / (med_s * 1e6);
    println!("timeless_fft,CFFT,f64,{n},{med_us:.4},{p95_us:.4},{mflops:.2},PASS");
}

fn bench_timeless_rfft_f32(order: usize, iters: usize) {
    let n = 1usize << order;
    let mut rfft = Rfft::<f32>::new(order);
    let inp: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.017).sin()).collect();
    let mut out = vec![Complex::default(); rfft.spectrum_size()];
    for _ in 0..8 {
        rfft.forward_aos(black_box(&inp), black_box(&mut out));
    }
    let rounds = 11;
    let round_iters = (iters / rounds).max(8);
    let (med_s, p95_s) = measure_rounds(rounds, || {
        for _ in 0..round_iters {
            rfft.forward_aos(black_box(&inp), black_box(&mut out));
        }
    });
    let med_us = (med_s / round_iters as f64) * 1e6;
    let p95_us = (p95_s / round_iters as f64) * 1e6;
    let mflops = (2.5 * (n as f64) * (order as f64) * (round_iters as f64)) / (med_s * 1e6);
    println!("timeless_fft,RFFT,f32,{n},{med_us:.4},{p95_us:.4},{mflops:.2},PASS");
}

fn bench_timeless_rfft_f64(order: usize, iters: usize) {
    let n = 1usize << order;
    let mut rfft = Rfft::<f64>::new(order);
    let inp: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.017).sin()).collect();
    let mut out = vec![Complex::default(); rfft.spectrum_size()];
    for _ in 0..8 {
        rfft.forward_aos(black_box(&inp), black_box(&mut out));
    }
    let rounds = 11;
    let round_iters = (iters / rounds).max(8);
    let (med_s, p95_s) = measure_rounds(rounds, || {
        for _ in 0..round_iters {
            rfft.forward_aos(black_box(&inp), black_box(&mut out));
        }
    });
    let med_us = (med_s / round_iters as f64) * 1e6;
    let p95_us = (p95_s / round_iters as f64) * 1e6;
    let mflops = (2.5 * (n as f64) * (order as f64) * (round_iters as f64)) / (med_s * 1e6);
    println!("timeless_fft,RFFT,f64,{n},{med_us:.4},{p95_us:.4},{mflops:.2},PASS");
}

macro_rules! bench_micro_cfft {
    ($order:expr, $n:expr, $func:path, $iters:expr) => {{
        let inp: Vec<Complex32> = (0..$n)
            .map(|i| Complex32::new(((i as f32) * 0.013).sin(), ((i as f32) * 0.029).cos()))
            .collect();
        let mut work = vec![Complex32::new(0.0, 0.0); $n];
        for _ in 0..4 {
            work.copy_from_slice(&inp);
            let arr: &mut [Complex32; $n] = work.as_mut_slice().try_into().unwrap();
            black_box($func(arr));
        }
        let rounds = 11;
        let round_iters = ($iters / rounds).max(4);
        let (med_s, p95_s) = measure_rounds(rounds, || {
            for _ in 0..round_iters {
                work.copy_from_slice(black_box(&inp));
                let arr: &mut [Complex32; $n] = work.as_mut_slice().try_into().unwrap();
                black_box($func(arr));
            }
        });
        let med_us = (med_s / round_iters as f64) * 1e6;
        let p95_us = (p95_s / round_iters as f64) * 1e6;
        let mflops = (5.0 * ($n as f64) * ($order as f64) * (round_iters as f64)) / (med_s * 1e6);
        println!(
            "microfft_scalar,CFFT,f32,{},{med_us:.4},{p95_us:.4},{mflops:.2},PASS",
            $n
        );
    }};
}

macro_rules! bench_micro_rfft {
    ($order:expr, $n:expr, $func:path, $iters:expr) => {{
        let inp: Vec<f32> = (0..$n).map(|i| ((i as f32) * 0.017).sin()).collect();
        let mut work = vec![0.0f32; $n];
        for _ in 0..4 {
            work.copy_from_slice(&inp);
            let arr: &mut [f32; $n] = work.as_mut_slice().try_into().unwrap();
            black_box($func(arr));
        }
        let rounds = 11;
        let round_iters = ($iters / rounds).max(4);
        let (med_s, p95_s) = measure_rounds(rounds, || {
            for _ in 0..round_iters {
                work.copy_from_slice(black_box(&inp));
                let arr: &mut [f32; $n] = work.as_mut_slice().try_into().unwrap();
                black_box($func(arr));
            }
        });
        let med_us = (med_s / round_iters as f64) * 1e6;
        let p95_us = (p95_s / round_iters as f64) * 1e6;
        let mflops = (2.5 * ($n as f64) * ($order as f64) * (round_iters as f64)) / (med_s * 1e6);
        println!(
            "microfft_scalar,RFFT,f32,{},{med_us:.4},{p95_us:.4},{mflops:.2},PASS",
            $n
        );
    }};
}

fn bench_realfft_rfft_f32(order: usize, iters: usize) {
    let n = 1usize << order;
    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(n);
    let inp: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.017).sin()).collect();
    let mut work = vec![0.0f32; n];
    let mut out = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    for _ in 0..8 {
        work.copy_from_slice(&inp);
        r2c.process_with_scratch(
            black_box(&mut work),
            black_box(&mut out),
            black_box(&mut scratch),
        )
        .unwrap();
    }
    let rounds = 11;
    let round_iters = (iters / rounds).max(8);
    let (med_s, p95_s) = measure_rounds(rounds, || {
        for _ in 0..round_iters {
            work.copy_from_slice(black_box(&inp));
            r2c.process_with_scratch(
                black_box(&mut work),
                black_box(&mut out),
                black_box(&mut scratch),
            )
            .unwrap();
        }
    });
    let med_us = (med_s / round_iters as f64) * 1e6;
    let p95_us = (p95_s / round_iters as f64) * 1e6;
    let mflops = (2.5 * (n as f64) * (order as f64) * (round_iters as f64)) / (med_s * 1e6);
    println!("realfft,RFFT,f32,{n},{med_us:.4},{p95_us:.4},{mflops:.2},PASS");
}

fn bench_realfft_rfft_f64(order: usize, iters: usize) {
    let n = 1usize << order;
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(n);
    let inp: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.017).sin()).collect();
    let mut work = vec![0.0f64; n];
    let mut out = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    for _ in 0..8 {
        work.copy_from_slice(&inp);
        r2c.process_with_scratch(
            black_box(&mut work),
            black_box(&mut out),
            black_box(&mut scratch),
        )
        .unwrap();
    }
    let rounds = 11;
    let round_iters = (iters / rounds).max(8);
    let (med_s, p95_s) = measure_rounds(rounds, || {
        for _ in 0..round_iters {
            work.copy_from_slice(black_box(&inp));
            r2c.process_with_scratch(
                black_box(&mut work),
                black_box(&mut out),
                black_box(&mut scratch),
            )
            .unwrap();
        }
    });
    let med_us = (med_s / round_iters as f64) * 1e6;
    let p95_us = (p95_s / round_iters as f64) * 1e6;
    let mflops = (2.5 * (n as f64) * (order as f64) * (round_iters as f64)) / (med_s * 1e6);
    println!("realfft,RFFT,f64,{n},{med_us:.4},{p95_us:.4},{mflops:.2},PASS");
}

fn main() {
    for order in 6..=16 {
        let n = 1usize << order;
        let iters = (400_000 / n).clamp(33, 20_000);
        bench_timeless_cfft_f32(order, iters);
        bench_timeless_cfft_f64(order, iters);
        bench_timeless_rfft_f32(order, iters);
        bench_timeless_rfft_f64(order, iters);
        bench_realfft_rfft_f32(order, iters);
        bench_realfft_rfft_f64(order, iters);
    }

    bench_micro_cfft!(6, 64, microfft::complex::cfft_64, 10_000);
    bench_micro_cfft!(7, 128, microfft::complex::cfft_128, 5_000);
    bench_micro_cfft!(8, 256, microfft::complex::cfft_256, 2_500);
    bench_micro_cfft!(9, 512, microfft::complex::cfft_512, 1_200);
    bench_micro_cfft!(10, 1024, microfft::complex::cfft_1024, 600);
    bench_micro_cfft!(11, 2048, microfft::complex::cfft_2048, 300);
    bench_micro_cfft!(12, 4096, microfft::complex::cfft_4096, 150);

    bench_micro_rfft!(6, 64, microfft::real::rfft_64, 10_000);
    bench_micro_rfft!(7, 128, microfft::real::rfft_128, 5_000);
    bench_micro_rfft!(8, 256, microfft::real::rfft_256, 2_500);
    bench_micro_rfft!(9, 512, microfft::real::rfft_512, 1_200);
    bench_micro_rfft!(10, 1024, microfft::real::rfft_1024, 600);
    bench_micro_rfft!(11, 2048, microfft::real::rfft_2048, 300);
    bench_micro_rfft!(12, 4096, microfft::real::rfft_4096, 150);
}
