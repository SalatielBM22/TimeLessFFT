use std::hint::black_box;
use std::time::Instant;
use zldsp_fft::{Cfft, Complex, Rfft, detect_level};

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

    let t0 = Instant::now();
    for _ in 0..iters {
        fft.forward_aos(black_box(&inp), black_box(&mut out));
    }
    let secs = t0.elapsed().as_secs_f64();
    let us = (secs / iters as f64) * 1e6;
    let mflops = (5.0 * (n as f64) * (order as f64) * (iters as f64)) / (secs * 1e6);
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

    let t0 = Instant::now();
    for _ in 0..iters {
        fft.forward_aos(black_box(&inp), black_box(&mut out));
    }
    let secs = t0.elapsed().as_secs_f64();
    let us = (secs / iters as f64) * 1e6;
    let mflops = (5.0 * (n as f64) * (order as f64) * (iters as f64)) / (secs * 1e6);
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

    let t0 = Instant::now();
    for _ in 0..iters {
        rfft.forward_aos(black_box(&inp), black_box(&mut out));
    }
    let secs = t0.elapsed().as_secs_f64();
    let us = (secs / iters as f64) * 1e6;
    let mflops = (2.5 * (n as f64) * (order as f64) * (iters as f64)) / (secs * 1e6);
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

    let t0 = Instant::now();
    for _ in 0..iters {
        rfft.forward_aos(black_box(&inp), black_box(&mut out));
    }
    let secs = t0.elapsed().as_secs_f64();
    let us = (secs / iters as f64) * 1e6;
    let mflops = (2.5 * (n as f64) * (order as f64) * (iters as f64)) / (secs * 1e6);
    (us, mflops)
}

fn main() {
    println!("zldsp-fft benchmark (SIMD level: {:?})", detect_level());
    println!(
        "{:>6} | {:>18} | {:>18} | {:>18} | {:>18}",
        "N", "CFFT f32", "CFFT f64", "RFFT f32", "RFFT f64"
    );
    println!("{}", "-".repeat(90));
    for order in 6..=15 {
        let n = 1usize << order;
        let iters = (400_000 / n).clamp(64, 20_000);
        let (c32_us, c32_mf) = bench_cfft_f32(order, iters);
        let (c64_us, c64_mf) = bench_cfft_f64(order, iters);
        let (r32_us, r32_mf) = bench_rfft_f32(order, iters);
        let (r64_us, r64_mf) = bench_rfft_f64(order, iters);
        println!(
            "{:>6} | {:>7.2}us {:>6.0}MF | {:>7.2}us {:>6.0}MF | {:>7.2}us {:>6.0}MF | {:>7.2}us {:>6.0}MF",
            n, c32_us, c32_mf, c64_us, c64_mf, r32_us, r32_mf, r64_us, r64_mf
        );
    }
}
