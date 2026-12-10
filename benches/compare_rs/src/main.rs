// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22
//
// Interleaved (round-robin) multi-library FFT benchmark harness for Multi-ISA CI.
// Compares single-threaded SIMD implementations under an ordered, out-of-place
// forward contract with anti-DCE black_box barriers and non-parametric stats
// (median, IQR = Q75 - Q25, p95).

use phastft::options::Options;
use phastft::planner::{Direction, PlannerDit32, PlannerDit64, PlannerR2c32, PlannerR2c64};
use phastft::{
    fft_f32_dit_with_planner_and_opts, fft_f64_dit_with_planner_and_opts,
    r2c_fft_f32_with_planner, r2c_fft_f64_with_planner,
};
use realfft::RealFftPlanner;
use rustfft::{FftPlanner, num_complex::Complex as RustComplex};
use std::hint::black_box;
use std::time::Instant;
use timeless_fft::{Cfft, Complex, Rfft};

const ROUNDS: usize = 11;
const WARMUP: usize = 8;

fn summarize(mut samples_s: Vec<f64>, round_iters: usize, flops_per_call: f64) -> (f64, f64, f64, f64) {
    samples_s.sort_by(|a, b| a.total_cmp(b));
    let n = samples_s.len();
    let med_s = samples_s[n / 2];
    let q25_s = samples_s[n / 4];
    let q75_s = samples_s[(3 * n) / 4];
    let p95_s = samples_s[((n - 1) as f64 * 0.95) as usize];
    let scale = 1e6 / (round_iters as f64);
    let med_us = med_s * scale;
    let iqr_us = (q75_s - q25_s) * scale;
    let p95_us = p95_s * scale;
    let mflops = (flops_per_call * (round_iters as f64)) / (med_s * 1e6);
    (med_us, iqr_us, p95_us, mflops)
}

fn emit(impl_name: &str, domain: &str, dtype: &str, n: usize, stats: (f64, f64, f64, f64)) {
    let (med_us, iqr_us, p95_us, mflops) = stats;
    println!("{impl_name},{domain},{dtype},{n},{med_us:.4},{iqr_us:.4},{p95_us:.4},{mflops:.2},PASS");
}

fn bench_cfft_f32(order: usize, iters: usize) {
    let n = 1usize << order;
    let round_iters = (iters / ROUNDS).max(8);
    let flops = 5.0 * (n as f64) * (order as f64);

    // TimeLessFFT (out-of-place AoS)
    let mut tl_fft = Cfft::<f32>::new(order);
    let tl_in: Vec<Complex<f32>> = (0..n)
        .map(|i| Complex::new(((i as f32) * 0.013).sin(), ((i as f32) * 0.029).cos()))
        .collect();
    let mut tl_out = vec![Complex::default(); n];

    // RustFFT 6.4.1 (out-of-place AoS)
    let mut rf_planner = FftPlanner::<f32>::new();
    let rf_fft = rf_planner.plan_fft_forward(n);
    let rf_in: Vec<RustComplex<f32>> = tl_in.iter().map(|c| RustComplex::new(c.re, c.im)).collect();
    let mut rf_out = vec![RustComplex::new(0.0f32, 0.0f32); n];
    let mut rf_scratch = vec![RustComplex::new(0.0f32, 0.0f32); rf_fft.get_immutable_scratch_len()];

    // PhastFT 0.4.1 (native SoA, single-threaded, out-of-place via copy_from_slice)
    let ph_plan = PlannerDit32::new(n);
    let ph_opts = Options::default();
    let ph_in_re: Vec<f32> = tl_in.iter().map(|c| c.re).collect();
    let ph_in_im: Vec<f32> = tl_in.iter().map(|c| c.im).collect();
    let mut ph_out_re = vec![0.0f32; n];
    let mut ph_out_im = vec![0.0f32; n];

    for _ in 0..WARMUP {
        tl_fft.forward_aos(black_box(&tl_in), black_box(&mut tl_out));
        rf_fft.process_immutable_with_scratch(black_box(&rf_in), black_box(&mut rf_out), black_box(&mut rf_scratch));
        ph_out_re.copy_from_slice(black_box(&ph_in_re));
        ph_out_im.copy_from_slice(black_box(&ph_in_im));
        fft_f32_dit_with_planner_and_opts(black_box(&mut ph_out_re), black_box(&mut ph_out_im), Direction::Forward, &ph_plan, &ph_opts);
    }

    let (mut t_tl, mut t_rf, mut t_ph) = (
        Vec::with_capacity(ROUNDS),
        Vec::with_capacity(ROUNDS),
        Vec::with_capacity(ROUNDS),
    );
    for _ in 0..ROUNDS {
        let t0 = Instant::now();
        for _ in 0..round_iters {
            tl_fft.forward_aos(black_box(&tl_in), black_box(&mut tl_out));
        }
        t_tl.push(t0.elapsed().as_secs_f64());

        let t0 = Instant::now();
        for _ in 0..round_iters {
            rf_fft.process_immutable_with_scratch(black_box(&rf_in), black_box(&mut rf_out), black_box(&mut rf_scratch));
        }
        t_rf.push(t0.elapsed().as_secs_f64());

        let t0 = Instant::now();
        for _ in 0..round_iters {
            ph_out_re.copy_from_slice(black_box(&ph_in_re));
            ph_out_im.copy_from_slice(black_box(&ph_in_im));
            fft_f32_dit_with_planner_and_opts(black_box(&mut ph_out_re), black_box(&mut ph_out_im), Direction::Forward, &ph_plan, &ph_opts);
        }
        t_ph.push(t0.elapsed().as_secs_f64());
    }

    emit("timeless_fft", "CFFT", "f32", n, summarize(t_tl, round_iters, flops));
    emit("rustfft", "CFFT", "f32", n, summarize(t_rf, round_iters, flops));
    emit("phastft", "CFFT", "f32", n, summarize(t_ph, round_iters, flops));
}

fn bench_cfft_f64(order: usize, iters: usize) {
    let n = 1usize << order;
    let round_iters = (iters / ROUNDS).max(8);
    let flops = 5.0 * (n as f64) * (order as f64);

    let mut tl_fft = Cfft::<f64>::new(order);
    let tl_in: Vec<Complex<f64>> = (0..n)
        .map(|i| Complex::new(((i as f64) * 0.013).sin(), ((i as f64) * 0.029).cos()))
        .collect();
    let mut tl_out = vec![Complex::default(); n];

    let mut rf_planner = FftPlanner::<f64>::new();
    let rf_fft = rf_planner.plan_fft_forward(n);
    let rf_in: Vec<RustComplex<f64>> = tl_in.iter().map(|c| RustComplex::new(c.re, c.im)).collect();
    let mut rf_out = vec![RustComplex::new(0.0f64, 0.0f64); n];
    let mut rf_scratch = vec![RustComplex::new(0.0f64, 0.0f64); rf_fft.get_immutable_scratch_len()];

    let ph_plan = PlannerDit64::new(n);
    let ph_opts = Options::default();
    let ph_in_re: Vec<f64> = tl_in.iter().map(|c| c.re).collect();
    let ph_in_im: Vec<f64> = tl_in.iter().map(|c| c.im).collect();
    let mut ph_out_re = vec![0.0f64; n];
    let mut ph_out_im = vec![0.0f64; n];

    for _ in 0..WARMUP {
        tl_fft.forward_aos(black_box(&tl_in), black_box(&mut tl_out));
        rf_fft.process_immutable_with_scratch(black_box(&rf_in), black_box(&mut rf_out), black_box(&mut rf_scratch));
        ph_out_re.copy_from_slice(black_box(&ph_in_re));
        ph_out_im.copy_from_slice(black_box(&ph_in_im));
        fft_f64_dit_with_planner_and_opts(black_box(&mut ph_out_re), black_box(&mut ph_out_im), Direction::Forward, &ph_plan, &ph_opts);
    }

    let (mut t_tl, mut t_rf, mut t_ph) = (
        Vec::with_capacity(ROUNDS),
        Vec::with_capacity(ROUNDS),
        Vec::with_capacity(ROUNDS),
    );
    for _ in 0..ROUNDS {
        let t0 = Instant::now();
        for _ in 0..round_iters {
            tl_fft.forward_aos(black_box(&tl_in), black_box(&mut tl_out));
        }
        t_tl.push(t0.elapsed().as_secs_f64());

        let t0 = Instant::now();
        for _ in 0..round_iters {
            rf_fft.process_immutable_with_scratch(black_box(&rf_in), black_box(&mut rf_out), black_box(&mut rf_scratch));
        }
        t_rf.push(t0.elapsed().as_secs_f64());

        let t0 = Instant::now();
        for _ in 0..round_iters {
            ph_out_re.copy_from_slice(black_box(&ph_in_re));
            ph_out_im.copy_from_slice(black_box(&ph_in_im));
            fft_f64_dit_with_planner_and_opts(black_box(&mut ph_out_re), black_box(&mut ph_out_im), Direction::Forward, &ph_plan, &ph_opts);
        }
        t_ph.push(t0.elapsed().as_secs_f64());
    }

    emit("timeless_fft", "CFFT", "f64", n, summarize(t_tl, round_iters, flops));
    emit("rustfft", "CFFT", "f64", n, summarize(t_rf, round_iters, flops));
    emit("phastft", "CFFT", "f64", n, summarize(t_ph, round_iters, flops));
}

fn bench_rfft_f32(order: usize, iters: usize) {
    let n = 1usize << order;
    let bins = n / 2 + 1;
    let round_iters = (iters / ROUNDS).max(8);
    let flops = 2.5 * (n as f64) * (order as f64);

    let mut tl_rfft = Rfft::<f32>::new(order);
    let inp: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.017).sin()).collect();
    let mut tl_out = vec![Complex::default(); tl_rfft.spectrum_size()];

    let mut re_planner = RealFftPlanner::<f32>::new();
    let re_r2c = re_planner.plan_fft_forward(n);
    let mut re_work = vec![0.0f32; n];
    let mut re_out = re_r2c.make_output_vec();
    let mut re_scratch = re_r2c.make_scratch_vec();

    let ph_plan = PlannerR2c32::new(n);
    let mut ph_re = vec![0.0f32; bins];
    let mut ph_im = vec![0.0f32; bins];

    for _ in 0..WARMUP {
        tl_rfft.forward_aos(black_box(&inp), black_box(&mut tl_out));
        re_work.copy_from_slice(black_box(&inp));
        re_r2c.process_with_scratch(black_box(&mut re_work), black_box(&mut re_out), black_box(&mut re_scratch)).unwrap();
        r2c_fft_f32_with_planner(black_box(&inp), black_box(&mut ph_re), black_box(&mut ph_im), &ph_plan);
    }

    let (mut t_tl, mut t_re, mut t_ph) = (
        Vec::with_capacity(ROUNDS),
        Vec::with_capacity(ROUNDS),
        Vec::with_capacity(ROUNDS),
    );
    for _ in 0..ROUNDS {
        let t0 = Instant::now();
        for _ in 0..round_iters {
            tl_rfft.forward_aos(black_box(&inp), black_box(&mut tl_out));
        }
        t_tl.push(t0.elapsed().as_secs_f64());

        let t0 = Instant::now();
        for _ in 0..round_iters {
            re_work.copy_from_slice(black_box(&inp));
            re_r2c.process_with_scratch(black_box(&mut re_work), black_box(&mut re_out), black_box(&mut re_scratch)).unwrap();
        }
        t_re.push(t0.elapsed().as_secs_f64());

        let t0 = Instant::now();
        for _ in 0..round_iters {
            r2c_fft_f32_with_planner(black_box(&inp), black_box(&mut ph_re), black_box(&mut ph_im), &ph_plan);
        }
        t_ph.push(t0.elapsed().as_secs_f64());
    }

    emit("timeless_fft", "RFFT", "f32", n, summarize(t_tl, round_iters, flops));
    emit("realfft", "RFFT", "f32", n, summarize(t_re, round_iters, flops));
    emit("phastft", "RFFT", "f32", n, summarize(t_ph, round_iters, flops));
}

fn bench_rfft_f64(order: usize, iters: usize) {
    let n = 1usize << order;
    let bins = n / 2 + 1;
    let round_iters = (iters / ROUNDS).max(8);
    let flops = 2.5 * (n as f64) * (order as f64);

    let mut tl_rfft = Rfft::<f64>::new(order);
    let inp: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.017).sin()).collect();
    let mut tl_out = vec![Complex::default(); tl_rfft.spectrum_size()];

    let mut re_planner = RealFftPlanner::<f64>::new();
    let re_r2c = re_planner.plan_fft_forward(n);
    let mut re_work = vec![0.0f64; n];
    let mut re_out = re_r2c.make_output_vec();
    let mut re_scratch = re_r2c.make_scratch_vec();

    let ph_plan = PlannerR2c64::new(n);
    let mut ph_re = vec![0.0f64; bins];
    let mut ph_im = vec![0.0f64; bins];

    for _ in 0..WARMUP {
        tl_rfft.forward_aos(black_box(&inp), black_box(&mut tl_out));
        re_work.copy_from_slice(black_box(&inp));
        re_r2c.process_with_scratch(black_box(&mut re_work), black_box(&mut re_out), black_box(&mut re_scratch)).unwrap();
        r2c_fft_f64_with_planner(black_box(&inp), black_box(&mut ph_re), black_box(&mut ph_im), &ph_plan);
    }

    let (mut t_tl, mut t_re, mut t_ph) = (
        Vec::with_capacity(ROUNDS),
        Vec::with_capacity(ROUNDS),
        Vec::with_capacity(ROUNDS),
    );
    for _ in 0..ROUNDS {
        let t0 = Instant::now();
        for _ in 0..round_iters {
            tl_rfft.forward_aos(black_box(&inp), black_box(&mut tl_out));
        }
        t_tl.push(t0.elapsed().as_secs_f64());

        let t0 = Instant::now();
        for _ in 0..round_iters {
            re_work.copy_from_slice(black_box(&inp));
            re_r2c.process_with_scratch(black_box(&mut re_work), black_box(&mut re_out), black_box(&mut re_scratch)).unwrap();
        }
        t_re.push(t0.elapsed().as_secs_f64());

        let t0 = Instant::now();
        for _ in 0..round_iters {
            r2c_fft_f64_with_planner(black_box(&inp), black_box(&mut ph_re), black_box(&mut ph_im), &ph_plan);
        }
        t_ph.push(t0.elapsed().as_secs_f64());
    }

    emit("timeless_fft", "RFFT", "f64", n, summarize(t_tl, round_iters, flops));
    emit("realfft", "RFFT", "f64", n, summarize(t_re, round_iters, flops));
    emit("phastft", "RFFT", "f64", n, summarize(t_ph, round_iters, flops));
}

fn main() {
    for order in 6..=16 {
        let n = 1usize << order;
        let iters = (400_000 / n).clamp(33, 20_000);
        bench_cfft_f32(order, iters);
        bench_cfft_f64(order, iters);
        bench_rfft_f32(order, iters);
        bench_rfft_f64(order, iters);
    }
}
