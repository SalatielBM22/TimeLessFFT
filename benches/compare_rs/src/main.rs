// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22
//
// Unified, statistically rigorous multi-library FFT benchmark harness:
// - Global Fisher-Yates randomized per-round interleaving across all Rust, C,
//   and C++ implementations inside a single process (shared thermal/DVFS state).
// - Built-in A/A noise-floor band (`timeless_fft_aa` vs `timeless_fft`).
// - Pre-timing numerical equivalence gate (real SNR in dB, >= 115 dB f32 / >= 290 dB f64).
// - Non-parametric statistics (median, IQR, BCa 95% bootstrap CI with B=2000).
// - Optional per-call tail latency sampling (`--latency-samples K`).

use phastft::options::Options;
use phastft::planner::{Direction, PlannerDit32, PlannerDit64, PlannerR2c32, PlannerR2c64};
use phastft::{
    fft_f32_dit_with_planner_and_opts, fft_f64_dit_with_planner_and_opts, r2c_fft_f32_with_planner,
    r2c_fft_f64_with_planner,
};
use realfft::RealFftPlanner;
use rustfft::{FftPlanner, num_complex::Complex as RustComplex};
use std::hint::black_box;
use std::process::ExitCode;
use std::time::Instant;
use timeless_fft::{Cfft, Complex, Rfft};

const DEFAULT_ROUNDS: usize = 31;
const DEFAULT_SEED: u64 = 20260410;
const WARMUP: usize = 8;
const BOOTSTRAP_B: usize = 2000;
const MIN_SNR_F32_DB: f64 = 115.0;
const MIN_SNR_F64_DB: f64 = 290.0;

#[cfg(feature = "cpp-ffi")]
mod cpp_ffi {
    use core::ffi::c_void;

    unsafe extern "C" {
        pub fn zl_cfft_f32_new(order: usize, in_interleaved: *const f32) -> *mut c_void;
        pub fn zl_cfft_f32_run(h: *mut c_void, iters: usize);
        pub fn zl_cfft_f32_copy_out(h: *mut c_void, out_interleaved: *mut f32);
        pub fn zl_cfft_f32_free(h: *mut c_void);

        pub fn zl_cfft_f64_new(order: usize, in_interleaved: *const f64) -> *mut c_void;
        pub fn zl_cfft_f64_run(h: *mut c_void, iters: usize);
        pub fn zl_cfft_f64_copy_out(h: *mut c_void, out_interleaved: *mut f64);
        pub fn zl_cfft_f64_free(h: *mut c_void);

        pub fn zl_rfft_f32_new(order: usize, in_real: *const f32) -> *mut c_void;
        pub fn zl_rfft_f32_run(h: *mut c_void, iters: usize);
        pub fn zl_rfft_f32_copy_out(h: *mut c_void, out_interleaved: *mut f32);
        pub fn zl_rfft_f32_free(h: *mut c_void);

        pub fn zl_rfft_f64_new(order: usize, in_real: *const f64) -> *mut c_void;
        pub fn zl_rfft_f64_run(h: *mut c_void, iters: usize);
        pub fn zl_rfft_f64_copy_out(h: *mut c_void, out_interleaved: *mut f64);
        pub fn zl_rfft_f64_free(h: *mut c_void);

        pub fn pf_cfft_f32_new(order: usize, in_interleaved: *const f32) -> *mut c_void;
        pub fn pf_cfft_f32_run(h: *mut c_void, iters: usize);
        pub fn pf_cfft_f32_copy_out(h: *mut c_void, out_interleaved: *mut f32);
        pub fn pf_cfft_f32_free(h: *mut c_void);

        pub fn pf_cfft_f64_new(order: usize, in_interleaved: *const f64) -> *mut c_void;
        pub fn pf_cfft_f64_run(h: *mut c_void, iters: usize);
        pub fn pf_cfft_f64_copy_out(h: *mut c_void, out_interleaved: *mut f64);
        pub fn pf_cfft_f64_free(h: *mut c_void);

        pub fn pf_rfft_f32_new(order: usize, in_real: *const f32) -> *mut c_void;
        pub fn pf_rfft_f32_run(h: *mut c_void, iters: usize);
        pub fn pf_rfft_f32_copy_out(h: *mut c_void, out_interleaved: *mut f32);
        pub fn pf_rfft_f32_free(h: *mut c_void);

        pub fn pf_rfft_f64_new(order: usize, in_real: *const f64) -> *mut c_void;
        pub fn pf_rfft_f64_run(h: *mut c_void, iters: usize);
        pub fn pf_rfft_f64_copy_out(h: *mut c_void, out_interleaved: *mut f64);
        pub fn pf_rfft_f64_free(h: *mut c_void);
    }

    pub struct Handle {
        ptr: *mut c_void,
        run_fn: unsafe extern "C" fn(*mut c_void, usize),
        free_fn: unsafe extern "C" fn(*mut c_void),
    }

    impl Handle {
        pub fn new(
            ptr: *mut c_void,
            run_fn: unsafe extern "C" fn(*mut c_void, usize),
            free_fn: unsafe extern "C" fn(*mut c_void),
        ) -> Self {
            assert!(!ptr.is_null(), "C/C++ FFI handle allocation failed");
            Self {
                ptr,
                run_fn,
                free_fn,
            }
        }

        #[inline]
        pub fn ptr(&self) -> *mut c_void {
            self.ptr
        }

        #[inline]
        pub fn run(&self, iters: usize) {
            unsafe { (self.run_fn)(self.ptr, iters) }
        }
    }

    impl Drop for Handle {
        fn drop(&mut self) {
            unsafe { (self.free_fn)(self.ptr) }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BenchMode {
    OutOfPlace,
    Native,
    Both,
}

impl BenchMode {
    fn run_out_of_place(self) -> bool {
        matches!(self, Self::OutOfPlace | Self::Both)
    }

    fn run_native(self) -> bool {
        matches!(self, Self::Native | Self::Both)
    }
}

#[derive(Clone, Copy)]
struct Config {
    rounds: usize,
    seed: u64,
    latency_samples: usize,
    min_order: usize,
    max_order: usize,
    mode: BenchMode,
}

/// Deterministic SplitMix64 PRNG for Fisher-Yates interleaving and BCa bootstrap.
#[derive(Clone)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Standard normal CDF Phi(x) via Abramowitz & Stegun 7.1.26 (< 1.5e-7 error).
fn norm_cdf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let z = x.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-z * z).exp();
    0.5 * (1.0 + sign * y)
}

/// Standard normal quantile Phi^{-1}(p) via Acklam's rational approximation (< 1.15e-9 error).
fn norm_inv(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383_577_518_672_69e2,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

fn sorted_median(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

struct BenchStats {
    median_s: f64,
    iqr_s: f64,
    ci95_low_s: f64,
    ci95_high_s: f64,
    gflops_median: f64,
}

struct LatencyStats {
    p50_ns: f64,
    p95_ns: f64,
    p99_ns: f64,
    p999_ns: f64,
    max_ns: f64,
}

/// Non-parametric summary + deterministic BCa 95% bootstrap CI (Efron 1987, B=2000).
fn summarize_bca(per_call_s: &[f64], flops_per_call: f64, seed: u64) -> BenchStats {
    let mut sorted = per_call_s.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let median_s = sorted_median(&sorted);
    let q25_s = sorted_quantile(&sorted, 0.25);
    let q75_s = sorted_quantile(&sorted, 0.75);
    let iqr_s = q75_s - q25_s;
    let gflops_median = flops_per_call / (median_s * 1e9);

    if n < 3 {
        return BenchStats {
            median_s,
            iqr_s,
            ci95_low_s: sorted[0],
            ci95_high_s: sorted[n - 1],
            gflops_median,
        };
    }

    let mut rng = Rng::new(seed ^ 0xB007_57A9_CAFE_BABE);
    let mut boot = Vec::with_capacity(BOOTSTRAP_B);
    let mut sample = vec![0.0f64; n];
    for _ in 0..BOOTSTRAP_B {
        for slot in &mut sample {
            *slot = per_call_s[rng.next_usize(n)];
        }
        sample.sort_by(|a, b| a.total_cmp(b));
        boot.push(sorted_median(&sample));
    }
    boot.sort_by(|a, b| a.total_cmp(b));

    let less = boot.iter().filter(|&&v| v < median_s).count() as f64;
    let eq = boot.iter().filter(|&&v| v == median_s).count() as f64;
    let prop = ((less + 0.5 * eq) / (BOOTSTRAP_B as f64))
        .clamp(0.5 / (BOOTSTRAP_B as f64), 1.0 - 0.5 / (BOOTSTRAP_B as f64));
    let z0 = norm_inv(prop);

    // Jackknife acceleration `a`
    let mut jack = Vec::with_capacity(n);
    let mut sub = Vec::with_capacity(n - 1);
    for i in 0..n {
        sub.clear();
        for (j, &v) in sorted.iter().enumerate() {
            if j != i {
                sub.push(v);
            }
        }
        jack.push(sorted_median(&sub));
    }
    let j_mean = jack.iter().sum::<f64>() / (n as f64);
    let mut num = 0.0;
    let mut den2 = 0.0;
    for &jv in &jack {
        let d = j_mean - jv;
        num += d * d * d;
        den2 += d * d;
    }
    let accel = if den2 > 1e-30 {
        num / (6.0 * den2.powf(1.5))
    } else {
        0.0
    };

    const Z_LO: f64 = -1.959_963_984_540_054;
    const Z_HI: f64 = 1.959_963_984_540_054;
    let bca_q = |z: f64, fallback: f64| -> f64 {
        let denom = 1.0 - accel * (z0 + z);
        if denom.abs() < 1e-9 || !denom.is_finite() {
            fallback
        } else {
            norm_cdf(z0 + (z0 + z) / denom).clamp(0.0, 1.0)
        }
    };
    let q_lo = bca_q(Z_LO, 0.025);
    let q_hi = bca_q(Z_HI, 0.975);
    let ci95_low_s = sorted_quantile(&boot, q_lo);
    let ci95_high_s = sorted_quantile(&boot, q_hi);

    BenchStats {
        median_s,
        iqr_s,
        ci95_low_s: ci95_low_s.min(median_s),
        ci95_high_s: ci95_high_s.max(median_s),
        gflops_median,
    }
}

fn measure_latency<F: FnMut()>(mut f: F, samples: usize) -> Option<LatencyStats> {
    if samples == 0 {
        return None;
    }
    let mut ns = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        f();
        ns.push(t0.elapsed().as_nanos() as f64);
    }
    ns.sort_by(|a, b| a.total_cmp(b));
    Some(LatencyStats {
        p50_ns: sorted_quantile(&ns, 0.50),
        p95_ns: sorted_quantile(&ns, 0.95),
        p99_ns: sorted_quantile(&ns, 0.99),
        p999_ns: sorted_quantile(&ns, 0.999),
        max_ns: *ns.last().unwrap(),
    })
}

fn snr_db_complex(dut: &[(f64, f64)], reference: &[(f64, f64)]) -> f64 {
    assert_eq!(dut.len(), reference.len());
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&(dr, di), &(rr, ri)) in dut.iter().zip(reference.iter()) {
        sig += rr * rr + ri * ri;
        let er = dr - rr;
        let ei = di - ri;
        err += er * er + ei * ei;
    }
    if err == 0.0 {
        999.0
    } else if sig == 0.0 || !err.is_finite() {
        0.0
    } else {
        10.0 * (sig / err).log10()
    }
}

fn snr_db_real(dut: &[f64], reference: &[f64]) -> f64 {
    assert_eq!(dut.len(), reference.len());
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&d, &r) in dut.iter().zip(reference.iter()) {
        sig += r * r;
        let e = d - r;
        err += e * e;
    }
    if err == 0.0 {
        999.0
    } else if sig == 0.0 || !err.is_finite() {
        0.0
    } else {
        10.0 * (sig / err).log10()
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_row(
    impl_name: &str,
    domain: &str,
    dtype: &str,
    n: usize,
    mode: &str,
    cfg: Config,
    stats: &BenchStats,
    snr_db: f64,
    min_snr: f64,
    lat: Option<&LatencyStats>,
    any_failed: &mut bool,
) {
    let ok = snr_db >= min_snr && stats.median_s.is_finite() && stats.median_s > 0.0;
    let status = if ok { "PASS" } else { "FAIL" };
    if !ok {
        *any_failed = true;
        eprintln!(
            "NUMERICAL GATE FAIL: impl={impl_name} {domain} {dtype} N={n} snr_db={snr_db:.2} < {min_snr:.1}"
        );
    }
    match lat {
        Some(l) => println!(
            "{impl_name},{domain},{dtype},{n},{mode},{},{},{:.9e},{:.9e},{:.9e},{:.9e},{:.4},{:.2},{status},{:.1},{:.1},{:.1},{:.1},{:.1}",
            cfg.rounds,
            cfg.seed,
            stats.median_s,
            stats.iqr_s,
            stats.ci95_low_s,
            stats.ci95_high_s,
            stats.gflops_median,
            snr_db,
            l.p50_ns,
            l.p95_ns,
            l.p99_ns,
            l.p999_ns,
            l.max_ns,
        ),
        None => println!(
            "{impl_name},{domain},{dtype},{n},{mode},{},{},{:.9e},{:.9e},{:.9e},{:.9e},{:.4},{:.2},{status},,,,,",
            cfg.rounds,
            cfg.seed,
            stats.median_s,
            stats.iqr_s,
            stats.ci95_low_s,
            stats.ci95_high_s,
            stats.gflops_median,
            snr_db,
        ),
    }
}

struct BenchEntry<'a> {
    name: &'static str,
    mode: &'static str,
    snr_db: f64,
    run_batch: Box<dyn FnMut(usize) + 'a>,
}

#[allow(clippy::too_many_arguments)]
fn run_interleaved_group(
    domain: &str,
    dtype: &str,
    n: usize,
    flops: f64,
    round_iters: usize,
    min_snr: f64,
    cfg: Config,
    group_salt: u64,
    entries: &mut [BenchEntry<'_>],
    any_failed: &mut bool,
) {
    let k = entries.len();
    for entry in entries.iter_mut() {
        (entry.run_batch)(WARMUP);
    }

    let mut samples: Vec<Vec<f64>> = (0..k).map(|_| Vec::with_capacity(cfg.rounds)).collect();
    let mut order_idx: Vec<usize> = (0..k).collect();
    let mut rng = Rng::new(cfg.seed ^ group_salt);

    for _ in 0..cfg.rounds {
        rng.shuffle(&mut order_idx);
        for &idx in &order_idx {
            let t0 = Instant::now();
            (entries[idx].run_batch)(round_iters);
            let per_call = t0.elapsed().as_secs_f64() / (round_iters as f64);
            samples[idx].push(per_call);
        }
    }

    for (idx, entry) in entries.iter_mut().enumerate() {
        let stats = summarize_bca(&samples[idx], flops, cfg.seed ^ group_salt ^ (idx as u64));
        let lat = measure_latency(|| (entry.run_batch)(1), cfg.latency_samples);
        emit_row(
            entry.name,
            domain,
            dtype,
            n,
            entry.mode,
            cfg,
            &stats,
            entry.snr_db,
            min_snr,
            lat.as_ref(),
            any_failed,
        );
    }
}

fn bench_cfft_f32(order: usize, iters: usize, cfg: Config, any_failed: &mut bool) {
    let n = 1usize << order;
    let round_iters = (iters / cfg.rounds).max(8);
    let flops = 5.0 * (n as f64) * (order as f64);

    let tl_in: Vec<Complex<f32>> = (0..n)
        .map(|i| Complex::new(((i as f32) * 0.013).sin(), ((i as f32) * 0.029).cos()))
        .collect();
    let mut tl_fft = Cfft::<f32>::new(order);
    let mut tl_out = vec![Complex::default(); n];
    let mut tl_rt = vec![Complex::default(); n];

    // Pre-timing validation for TimeLessFFT (round-trip) + reference spectrum
    tl_fft.forward_aos(&tl_in, &mut tl_out);
    tl_fft.backward_aos(&tl_out, &mut tl_rt);
    let inv_n = 1.0 / (n as f64);
    let tl_in_f64: Vec<(f64, f64)> = tl_in.iter().map(|c| (c.re as f64, c.im as f64)).collect();
    let tl_rt_f64: Vec<(f64, f64)> = tl_rt
        .iter()
        .map(|c| (c.re as f64 * inv_n, c.im as f64 * inv_n))
        .collect();
    let tl_snr = snr_db_complex(&tl_rt_f64, &tl_in_f64);
    let ref_spec: Vec<(f64, f64)> = tl_out.iter().map(|c| (c.re as f64, c.im as f64)).collect();

    // Independent A/A instance
    let mut tl_aa_fft = Cfft::<f32>::new(order);
    let mut tl_aa_out = vec![Complex::default(); n];
    tl_aa_fft.forward_aos(&tl_in, &mut tl_aa_out);
    let aa_spec: Vec<(f64, f64)> = tl_aa_out
        .iter()
        .map(|c| (c.re as f64, c.im as f64))
        .collect();
    let aa_snr = snr_db_complex(&aa_spec, &ref_spec);

    // RustFFT 6.4.1
    let mut rf_planner = FftPlanner::<f32>::new();
    let rf_fft = rf_planner.plan_fft_forward(n);
    let rf_in: Vec<RustComplex<f32>> = tl_in.iter().map(|c| RustComplex::new(c.re, c.im)).collect();
    let mut rf_out = vec![RustComplex::new(0.0f32, 0.0f32); n];
    let mut rf_scratch = vec![RustComplex::new(0.0f32, 0.0f32); rf_fft.get_immutable_scratch_len()];
    rf_fft.process_immutable_with_scratch(&rf_in, &mut rf_out, &mut rf_scratch);
    let rf_spec: Vec<(f64, f64)> = rf_out.iter().map(|c| (c.re as f64, c.im as f64)).collect();
    let rf_snr = snr_db_complex(&rf_spec, &ref_spec);

    // PhastFT 0.4.1
    let ph_plan = PlannerDit32::new(n);
    let ph_opts = Options::default();
    let ph_in_re: Vec<f32> = tl_in.iter().map(|c| c.re).collect();
    let ph_in_im: Vec<f32> = tl_in.iter().map(|c| c.im).collect();
    let mut ph_out_re = ph_in_re.clone();
    let mut ph_out_im = ph_in_im.clone();
    fft_f32_dit_with_planner_and_opts(
        &mut ph_out_re,
        &mut ph_out_im,
        Direction::Forward,
        &ph_plan,
        &ph_opts,
    );
    let ph_spec: Vec<(f64, f64)> = ph_out_re
        .iter()
        .zip(ph_out_im.iter())
        .map(|(&r, &i)| (r as f64, i as f64))
        .collect();
    let ph_snr = snr_db_complex(&ph_spec, &ref_spec);

    #[cfg(feature = "cpp-ffi")]
    let (zl_h, zl_snr, pf_h, pf_snr) = {
        let flat_in: Vec<f32> = tl_in.iter().flat_map(|c| [c.re, c.im]).collect();
        let zl_h = cpp_ffi::Handle::new(
            unsafe { cpp_ffi::zl_cfft_f32_new(order, flat_in.as_ptr()) },
            cpp_ffi::zl_cfft_f32_run,
            cpp_ffi::zl_cfft_f32_free,
        );
        zl_h.run(1);
        let mut flat_out = vec![0.0f32; 2 * n];
        unsafe { cpp_ffi::zl_cfft_f32_copy_out(zl_h.ptr(), flat_out.as_mut_ptr()) };
        let zl_spec: Vec<(f64, f64)> = flat_out
            .chunks_exact(2)
            .map(|c| (c[0] as f64, c[1] as f64))
            .collect();
        let zl_snr = snr_db_complex(&zl_spec, &ref_spec);

        let pf_h = cpp_ffi::Handle::new(
            unsafe { cpp_ffi::pf_cfft_f32_new(order, flat_in.as_ptr()) },
            cpp_ffi::pf_cfft_f32_run,
            cpp_ffi::pf_cfft_f32_free,
        );
        pf_h.run(1);
        unsafe { cpp_ffi::pf_cfft_f32_copy_out(pf_h.ptr(), flat_out.as_mut_ptr()) };
        let pf_spec: Vec<(f64, f64)> = flat_out
            .chunks_exact(2)
            .map(|c| (c[0] as f64, c[1] as f64))
            .collect();
        let pf_snr = snr_db_complex(&pf_spec, &ref_spec);
        (zl_h, zl_snr, pf_h, pf_snr)
    };

    let mut entries: Vec<BenchEntry<'_>> = vec![
        BenchEntry {
            name: "timeless_fft",
            mode: "out_of_place_ordered",
            snr_db: tl_snr,
            run_batch: Box::new(|iters| {
                for _ in 0..iters {
                    tl_fft.forward_aos(black_box(&tl_in), black_box(&mut tl_out));
                }
            }),
        },
        BenchEntry {
            name: "timeless_fft_aa",
            mode: "out_of_place_ordered",
            snr_db: aa_snr,
            run_batch: Box::new(|iters| {
                for _ in 0..iters {
                    tl_aa_fft.forward_aos(black_box(&tl_in), black_box(&mut tl_aa_out));
                }
            }),
        },
        BenchEntry {
            name: "rustfft",
            mode: "out_of_place_ordered",
            snr_db: rf_snr,
            run_batch: Box::new(|iters| {
                for _ in 0..iters {
                    rf_fft.process_immutable_with_scratch(
                        black_box(&rf_in),
                        black_box(&mut rf_out),
                        black_box(&mut rf_scratch),
                    );
                }
            }),
        },
        BenchEntry {
            name: "phastft",
            mode: "out_of_place_copy_soa",
            snr_db: ph_snr,
            run_batch: Box::new(|iters| {
                for _ in 0..iters {
                    ph_out_re.copy_from_slice(black_box(&ph_in_re));
                    ph_out_im.copy_from_slice(black_box(&ph_in_im));
                    fft_f32_dit_with_planner_and_opts(
                        black_box(&mut ph_out_re),
                        black_box(&mut ph_out_im),
                        Direction::Forward,
                        &ph_plan,
                        &ph_opts,
                    );
                }
            }),
        },
    ];

    #[cfg(feature = "cpp-ffi")]
    {
        entries.push(BenchEntry {
            name: "zldsp_cpp",
            mode: "out_of_place_ordered",
            snr_db: zl_snr,
            run_batch: Box::new(move |iters| zl_h.run(iters)),
        });
        entries.push(BenchEntry {
            name: "pffft_c",
            mode: "out_of_place_ordered",
            snr_db: pf_snr,
            run_batch: Box::new(move |iters| pf_h.run(iters)),
        });
    }

    if cfg.mode.run_out_of_place() {
        run_interleaved_group(
            "CFFT",
            "f32",
            n,
            flops,
            round_iters,
            MIN_SNR_F32_DB,
            cfg,
            0x1000 + (order as u64),
            &mut entries,
            any_failed,
        );
    }
    drop(entries);

    if cfg.mode.run_native() {
        // Validate RustFFT in-place on real signal before timing loop
        let mut rf_inplace_val = rf_in.clone();
        let mut rf_inplace_scratch =
            vec![RustComplex::new(0.0f32, 0.0f32); rf_fft.get_inplace_scratch_len()];
        rf_fft.process_with_scratch(&mut rf_inplace_val, &mut rf_inplace_scratch);
        let rf_in_spec: Vec<(f64, f64)> = rf_inplace_val
            .iter()
            .map(|c| (c.re as f64, c.im as f64))
            .collect();
        let rf_in_snr = snr_db_complex(&rf_in_spec, &ref_spec);
        // Zero-initialized work buffers prevent Inf/NaN growth across repeated unnormalized in-place calls
        let mut rf_work = vec![RustComplex::new(0.0f32, 0.0f32); n];
        let mut ph_work_re = vec![0.0f32; n];
        let mut ph_work_im = vec![0.0f32; n];

        let mut native_entries: Vec<BenchEntry<'_>> = vec![
            BenchEntry {
                name: "timeless_fft",
                mode: "out_of_place_ordered",
                snr_db: tl_snr,
                run_batch: Box::new(|iters| {
                    for _ in 0..iters {
                        tl_fft.forward_aos(black_box(&tl_in), black_box(&mut tl_out));
                    }
                }),
            },
            BenchEntry {
                name: "timeless_fft_aa",
                mode: "out_of_place_ordered",
                snr_db: aa_snr,
                run_batch: Box::new(|iters| {
                    for _ in 0..iters {
                        tl_aa_fft.forward_aos(black_box(&tl_in), black_box(&mut tl_aa_out));
                    }
                }),
            },
            BenchEntry {
                name: "rustfft",
                mode: "in_place_native",
                snr_db: rf_in_snr,
                run_batch: Box::new(|iters| {
                    for _ in 0..iters {
                        rf_fft.process_with_scratch(
                            black_box(&mut rf_work),
                            black_box(&mut rf_inplace_scratch),
                        );
                    }
                }),
            },
            BenchEntry {
                name: "phastft",
                mode: "in_place_native_soa",
                snr_db: ph_snr,
                run_batch: Box::new(|iters| {
                    for _ in 0..iters {
                        fft_f32_dit_with_planner_and_opts(
                            black_box(&mut ph_work_re),
                            black_box(&mut ph_work_im),
                            Direction::Forward,
                            &ph_plan,
                            &ph_opts,
                        );
                    }
                }),
            },
        ];

        run_interleaved_group(
            "CFFT",
            "f32",
            n,
            flops,
            round_iters,
            MIN_SNR_F32_DB,
            cfg,
            0x5000 + (order as u64),
            &mut native_entries,
            any_failed,
        );
    }
}

fn bench_cfft_f64(order: usize, iters: usize, cfg: Config, any_failed: &mut bool) {
    let n = 1usize << order;
    let round_iters = (iters / cfg.rounds).max(8);
    let flops = 5.0 * (n as f64) * (order as f64);

    let tl_in: Vec<Complex<f64>> = (0..n)
        .map(|i| Complex::new(((i as f64) * 0.013).sin(), ((i as f64) * 0.029).cos()))
        .collect();
    let mut tl_fft = Cfft::<f64>::new(order);
    let mut tl_out = vec![Complex::default(); n];
    let mut tl_rt = vec![Complex::default(); n];

    tl_fft.forward_aos(&tl_in, &mut tl_out);
    tl_fft.backward_aos(&tl_out, &mut tl_rt);
    let inv_n = 1.0 / (n as f64);
    let tl_in_f64: Vec<(f64, f64)> = tl_in.iter().map(|c| (c.re, c.im)).collect();
    let tl_rt_f64: Vec<(f64, f64)> = tl_rt.iter().map(|c| (c.re * inv_n, c.im * inv_n)).collect();
    let tl_snr = snr_db_complex(&tl_rt_f64, &tl_in_f64);
    let ref_spec: Vec<(f64, f64)> = tl_out.iter().map(|c| (c.re, c.im)).collect();

    let mut tl_aa_fft = Cfft::<f64>::new(order);
    let mut tl_aa_out = vec![Complex::default(); n];
    tl_aa_fft.forward_aos(&tl_in, &mut tl_aa_out);
    let aa_spec: Vec<(f64, f64)> = tl_aa_out.iter().map(|c| (c.re, c.im)).collect();
    let aa_snr = snr_db_complex(&aa_spec, &ref_spec);

    let mut rf_planner = FftPlanner::<f64>::new();
    let rf_fft = rf_planner.plan_fft_forward(n);
    let rf_in: Vec<RustComplex<f64>> = tl_in.iter().map(|c| RustComplex::new(c.re, c.im)).collect();
    let mut rf_out = vec![RustComplex::new(0.0f64, 0.0f64); n];
    let mut rf_scratch = vec![RustComplex::new(0.0f64, 0.0f64); rf_fft.get_immutable_scratch_len()];
    rf_fft.process_immutable_with_scratch(&rf_in, &mut rf_out, &mut rf_scratch);
    let rf_spec: Vec<(f64, f64)> = rf_out.iter().map(|c| (c.re, c.im)).collect();
    let rf_snr = snr_db_complex(&rf_spec, &ref_spec);

    let ph_plan = PlannerDit64::new(n);
    let ph_opts = Options::default();
    let ph_in_re: Vec<f64> = tl_in.iter().map(|c| c.re).collect();
    let ph_in_im: Vec<f64> = tl_in.iter().map(|c| c.im).collect();
    let mut ph_out_re = ph_in_re.clone();
    let mut ph_out_im = ph_in_im.clone();
    fft_f64_dit_with_planner_and_opts(
        &mut ph_out_re,
        &mut ph_out_im,
        Direction::Forward,
        &ph_plan,
        &ph_opts,
    );
    let ph_spec: Vec<(f64, f64)> = ph_out_re
        .iter()
        .zip(ph_out_im.iter())
        .map(|(&r, &i)| (r, i))
        .collect();
    let ph_snr = snr_db_complex(&ph_spec, &ref_spec);

    #[cfg(feature = "cpp-ffi")]
    let (zl_h, zl_snr, pf_h, pf_snr) = {
        let flat_in: Vec<f64> = tl_in.iter().flat_map(|c| [c.re, c.im]).collect();
        let zl_h = cpp_ffi::Handle::new(
            unsafe { cpp_ffi::zl_cfft_f64_new(order, flat_in.as_ptr()) },
            cpp_ffi::zl_cfft_f64_run,
            cpp_ffi::zl_cfft_f64_free,
        );
        zl_h.run(1);
        let mut flat_out = vec![0.0f64; 2 * n];
        unsafe { cpp_ffi::zl_cfft_f64_copy_out(zl_h.ptr(), flat_out.as_mut_ptr()) };
        let zl_spec: Vec<(f64, f64)> = flat_out.chunks_exact(2).map(|c| (c[0], c[1])).collect();
        let zl_snr = snr_db_complex(&zl_spec, &ref_spec);

        let pf_h = cpp_ffi::Handle::new(
            unsafe { cpp_ffi::pf_cfft_f64_new(order, flat_in.as_ptr()) },
            cpp_ffi::pf_cfft_f64_run,
            cpp_ffi::pf_cfft_f64_free,
        );
        pf_h.run(1);
        unsafe { cpp_ffi::pf_cfft_f64_copy_out(pf_h.ptr(), flat_out.as_mut_ptr()) };
        let pf_spec: Vec<(f64, f64)> = flat_out.chunks_exact(2).map(|c| (c[0], c[1])).collect();
        let pf_snr = snr_db_complex(&pf_spec, &ref_spec);
        (zl_h, zl_snr, pf_h, pf_snr)
    };

    let mut entries: Vec<BenchEntry<'_>> = vec![
        BenchEntry {
            name: "timeless_fft",
            mode: "out_of_place_ordered",
            snr_db: tl_snr,
            run_batch: Box::new(|iters| {
                for _ in 0..iters {
                    tl_fft.forward_aos(black_box(&tl_in), black_box(&mut tl_out));
                }
            }),
        },
        BenchEntry {
            name: "timeless_fft_aa",
            mode: "out_of_place_ordered",
            snr_db: aa_snr,
            run_batch: Box::new(|iters| {
                for _ in 0..iters {
                    tl_aa_fft.forward_aos(black_box(&tl_in), black_box(&mut tl_aa_out));
                }
            }),
        },
        BenchEntry {
            name: "rustfft",
            mode: "out_of_place_ordered",
            snr_db: rf_snr,
            run_batch: Box::new(|iters| {
                for _ in 0..iters {
                    rf_fft.process_immutable_with_scratch(
                        black_box(&rf_in),
                        black_box(&mut rf_out),
                        black_box(&mut rf_scratch),
                    );
                }
            }),
        },
        BenchEntry {
            name: "phastft",
            mode: "out_of_place_copy_soa",
            snr_db: ph_snr,
            run_batch: Box::new(|iters| {
                for _ in 0..iters {
                    ph_out_re.copy_from_slice(black_box(&ph_in_re));
                    ph_out_im.copy_from_slice(black_box(&ph_in_im));
                    fft_f64_dit_with_planner_and_opts(
                        black_box(&mut ph_out_re),
                        black_box(&mut ph_out_im),
                        Direction::Forward,
                        &ph_plan,
                        &ph_opts,
                    );
                }
            }),
        },
    ];

    #[cfg(feature = "cpp-ffi")]
    {
        entries.push(BenchEntry {
            name: "zldsp_cpp",
            mode: "out_of_place_ordered",
            snr_db: zl_snr,
            run_batch: Box::new(move |iters| zl_h.run(iters)),
        });
        entries.push(BenchEntry {
            name: "pffft_c",
            mode: "out_of_place_ordered",
            snr_db: pf_snr,
            run_batch: Box::new(move |iters| pf_h.run(iters)),
        });
    }

    if cfg.mode.run_out_of_place() {
        run_interleaved_group(
            "CFFT",
            "f64",
            n,
            flops,
            round_iters,
            MIN_SNR_F64_DB,
            cfg,
            0x2000 + (order as u64),
            &mut entries,
            any_failed,
        );
    }
    drop(entries);

    if cfg.mode.run_native() {
        let mut rf_inplace_val = rf_in.clone();
        let mut rf_inplace_scratch =
            vec![RustComplex::new(0.0f64, 0.0f64); rf_fft.get_inplace_scratch_len()];
        rf_fft.process_with_scratch(&mut rf_inplace_val, &mut rf_inplace_scratch);
        let rf_in_spec: Vec<(f64, f64)> = rf_inplace_val.iter().map(|c| (c.re, c.im)).collect();
        let rf_in_snr = snr_db_complex(&rf_in_spec, &ref_spec);
        let mut rf_work = vec![RustComplex::new(0.0f64, 0.0f64); n];
        let mut ph_work_re = vec![0.0f64; n];
        let mut ph_work_im = vec![0.0f64; n];

        let mut native_entries: Vec<BenchEntry<'_>> = vec![
            BenchEntry {
                name: "timeless_fft",
                mode: "out_of_place_ordered",
                snr_db: tl_snr,
                run_batch: Box::new(|iters| {
                    for _ in 0..iters {
                        tl_fft.forward_aos(black_box(&tl_in), black_box(&mut tl_out));
                    }
                }),
            },
            BenchEntry {
                name: "timeless_fft_aa",
                mode: "out_of_place_ordered",
                snr_db: aa_snr,
                run_batch: Box::new(|iters| {
                    for _ in 0..iters {
                        tl_aa_fft.forward_aos(black_box(&tl_in), black_box(&mut tl_aa_out));
                    }
                }),
            },
            BenchEntry {
                name: "rustfft",
                mode: "in_place_native",
                snr_db: rf_in_snr,
                run_batch: Box::new(|iters| {
                    for _ in 0..iters {
                        rf_fft.process_with_scratch(
                            black_box(&mut rf_work),
                            black_box(&mut rf_inplace_scratch),
                        );
                    }
                }),
            },
            BenchEntry {
                name: "phastft",
                mode: "in_place_native_soa",
                snr_db: ph_snr,
                run_batch: Box::new(|iters| {
                    for _ in 0..iters {
                        fft_f64_dit_with_planner_and_opts(
                            black_box(&mut ph_work_re),
                            black_box(&mut ph_work_im),
                            Direction::Forward,
                            &ph_plan,
                            &ph_opts,
                        );
                    }
                }),
            },
        ];

        run_interleaved_group(
            "CFFT",
            "f64",
            n,
            flops,
            round_iters,
            MIN_SNR_F64_DB,
            cfg,
            0x6000 + (order as u64),
            &mut native_entries,
            any_failed,
        );
    }
}

fn bench_rfft_f32(order: usize, iters: usize, cfg: Config, any_failed: &mut bool) {
    let n = 1usize << order;
    let bins = n / 2 + 1;
    let round_iters = (iters / cfg.rounds).max(8);
    let flops = 2.5 * (n as f64) * (order as f64);

    let inp: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.017).sin()).collect();
    let mut tl_rfft = Rfft::<f32>::new(order);
    let mut tl_out = vec![Complex::default(); bins];
    let mut tl_rt = vec![0.0f32; n];

    tl_rfft.forward_aos(&inp, &mut tl_out);
    tl_rfft.backward_aos(&tl_out, &mut tl_rt);
    let inv_scale = 2.0 / (n as f64);
    let inp_f64: Vec<f64> = inp.iter().map(|&v| v as f64).collect();
    let rt_f64: Vec<f64> = tl_rt.iter().map(|&v| v as f64 * inv_scale).collect();
    let tl_snr = snr_db_real(&rt_f64, &inp_f64);
    let ref_spec: Vec<(f64, f64)> = tl_out.iter().map(|c| (c.re as f64, c.im as f64)).collect();

    let mut tl_aa_rfft = Rfft::<f32>::new(order);
    let mut tl_aa_out = vec![Complex::default(); bins];
    tl_aa_rfft.forward_aos(&inp, &mut tl_aa_out);
    let aa_spec: Vec<(f64, f64)> = tl_aa_out
        .iter()
        .map(|c| (c.re as f64, c.im as f64))
        .collect();
    let aa_snr = snr_db_complex(&aa_spec, &ref_spec);

    let mut re_planner = RealFftPlanner::<f32>::new();
    let re_r2c = re_planner.plan_fft_forward(n);
    let mut re_work = inp.clone();
    let mut re_out = re_r2c.make_output_vec();
    let mut re_scratch = re_r2c.make_scratch_vec();
    re_r2c
        .process_with_scratch(&mut re_work, &mut re_out, &mut re_scratch)
        .unwrap();
    let re_spec: Vec<(f64, f64)> = re_out.iter().map(|c| (c.re as f64, c.im as f64)).collect();
    let re_snr = snr_db_complex(&re_spec, &ref_spec);

    let ph_plan = PlannerR2c32::new(n);
    let mut ph_re = vec![0.0f32; bins];
    let mut ph_im = vec![0.0f32; bins];
    r2c_fft_f32_with_planner(&inp, &mut ph_re, &mut ph_im, &ph_plan);
    let ph_spec: Vec<(f64, f64)> = ph_re
        .iter()
        .zip(ph_im.iter())
        .map(|(&r, &i)| (r as f64, i as f64))
        .collect();
    let ph_snr = snr_db_complex(&ph_spec, &ref_spec);

    #[cfg(feature = "cpp-ffi")]
    let (zl_h, zl_snr, pf_h, pf_snr) = {
        let zl_h = cpp_ffi::Handle::new(
            unsafe { cpp_ffi::zl_rfft_f32_new(order, inp.as_ptr()) },
            cpp_ffi::zl_rfft_f32_run,
            cpp_ffi::zl_rfft_f32_free,
        );
        zl_h.run(1);
        let mut flat_out = vec![0.0f32; 2 * bins];
        unsafe { cpp_ffi::zl_rfft_f32_copy_out(zl_h.ptr(), flat_out.as_mut_ptr()) };
        let zl_spec: Vec<(f64, f64)> = flat_out
            .chunks_exact(2)
            .map(|c| (c[0] as f64, c[1] as f64))
            .collect();
        let zl_snr = snr_db_complex(&zl_spec, &ref_spec);

        let pf_h = cpp_ffi::Handle::new(
            unsafe { cpp_ffi::pf_rfft_f32_new(order, inp.as_ptr()) },
            cpp_ffi::pf_rfft_f32_run,
            cpp_ffi::pf_rfft_f32_free,
        );
        pf_h.run(1);
        unsafe { cpp_ffi::pf_rfft_f32_copy_out(pf_h.ptr(), flat_out.as_mut_ptr()) };
        let pf_spec: Vec<(f64, f64)> = flat_out
            .chunks_exact(2)
            .map(|c| (c[0] as f64, c[1] as f64))
            .collect();
        let pf_snr = snr_db_complex(&pf_spec, &ref_spec);
        (zl_h, zl_snr, pf_h, pf_snr)
    };

    let mut entries: Vec<BenchEntry<'_>> = vec![
        BenchEntry {
            name: "timeless_fft",
            mode: "out_of_place_ordered",
            snr_db: tl_snr,
            run_batch: Box::new(|iters| {
                for _ in 0..iters {
                    tl_rfft.forward_aos(black_box(&inp), black_box(&mut tl_out));
                }
            }),
        },
        BenchEntry {
            name: "timeless_fft_aa",
            mode: "out_of_place_ordered",
            snr_db: aa_snr,
            run_batch: Box::new(|iters| {
                for _ in 0..iters {
                    tl_aa_rfft.forward_aos(black_box(&inp), black_box(&mut tl_aa_out));
                }
            }),
        },
        BenchEntry {
            name: "realfft",
            mode: "out_of_place_copy_in",
            snr_db: re_snr,
            run_batch: Box::new(|iters| {
                for _ in 0..iters {
                    re_work.copy_from_slice(black_box(&inp));
                    re_r2c
                        .process_with_scratch(
                            black_box(&mut re_work),
                            black_box(&mut re_out),
                            black_box(&mut re_scratch),
                        )
                        .unwrap();
                }
            }),
        },
        BenchEntry {
            name: "phastft",
            mode: "out_of_place_ordered_soa",
            snr_db: ph_snr,
            run_batch: Box::new(|iters| {
                for _ in 0..iters {
                    r2c_fft_f32_with_planner(
                        black_box(&inp),
                        black_box(&mut ph_re),
                        black_box(&mut ph_im),
                        &ph_plan,
                    );
                }
            }),
        },
    ];

    #[cfg(feature = "cpp-ffi")]
    {
        entries.push(BenchEntry {
            name: "zldsp_cpp",
            mode: "out_of_place_ordered",
            snr_db: zl_snr,
            run_batch: Box::new(move |iters| zl_h.run(iters)),
        });
        entries.push(BenchEntry {
            name: "pffft_c",
            mode: "out_of_place_ordered",
            snr_db: pf_snr,
            run_batch: Box::new(move |iters| pf_h.run(iters)),
        });
    }

    if cfg.mode.run_out_of_place() {
        run_interleaved_group(
            "RFFT",
            "f32",
            n,
            flops,
            round_iters,
            MIN_SNR_F32_DB,
            cfg,
            0x3000 + (order as u64),
            &mut entries,
            any_failed,
        );
    }
    drop(entries);

    if cfg.mode.run_native() {
        let mut re_native_work = vec![0.0f32; n];
        let mut native_entries: Vec<BenchEntry<'_>> = vec![
            BenchEntry {
                name: "timeless_fft",
                mode: "out_of_place_ordered",
                snr_db: tl_snr,
                run_batch: Box::new(|iters| {
                    for _ in 0..iters {
                        tl_rfft.forward_aos(black_box(&inp), black_box(&mut tl_out));
                    }
                }),
            },
            BenchEntry {
                name: "timeless_fft_aa",
                mode: "out_of_place_ordered",
                snr_db: aa_snr,
                run_batch: Box::new(|iters| {
                    for _ in 0..iters {
                        tl_aa_rfft.forward_aos(black_box(&inp), black_box(&mut tl_aa_out));
                    }
                }),
            },
            BenchEntry {
                name: "realfft",
                mode: "in_place_native",
                snr_db: re_snr,
                run_batch: Box::new(|iters| {
                    for _ in 0..iters {
                        re_r2c
                            .process_with_scratch(
                                black_box(&mut re_native_work),
                                black_box(&mut re_out),
                                black_box(&mut re_scratch),
                            )
                            .unwrap();
                    }
                }),
            },
            BenchEntry {
                name: "phastft",
                mode: "out_of_place_ordered_soa",
                snr_db: ph_snr,
                run_batch: Box::new(|iters| {
                    for _ in 0..iters {
                        r2c_fft_f32_with_planner(
                            black_box(&inp),
                            black_box(&mut ph_re),
                            black_box(&mut ph_im),
                            &ph_plan,
                        );
                    }
                }),
            },
        ];

        run_interleaved_group(
            "RFFT",
            "f32",
            n,
            flops,
            round_iters,
            MIN_SNR_F32_DB,
            cfg,
            0x7000 + (order as u64),
            &mut native_entries,
            any_failed,
        );
    }
}

fn bench_rfft_f64(order: usize, iters: usize, cfg: Config, any_failed: &mut bool) {
    let n = 1usize << order;
    let bins = n / 2 + 1;
    let round_iters = (iters / cfg.rounds).max(8);
    let flops = 2.5 * (n as f64) * (order as f64);

    let inp: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.017).sin()).collect();
    let mut tl_rfft = Rfft::<f64>::new(order);
    let mut tl_out = vec![Complex::default(); bins];
    let mut tl_rt = vec![0.0f64; n];

    tl_rfft.forward_aos(&inp, &mut tl_out);
    tl_rfft.backward_aos(&tl_out, &mut tl_rt);
    let inv_scale = 2.0 / (n as f64);
    let rt_f64: Vec<f64> = tl_rt.iter().map(|&v| v * inv_scale).collect();
    let tl_snr = snr_db_real(&rt_f64, &inp);
    let ref_spec: Vec<(f64, f64)> = tl_out.iter().map(|c| (c.re, c.im)).collect();

    let mut tl_aa_rfft = Rfft::<f64>::new(order);
    let mut tl_aa_out = vec![Complex::default(); bins];
    tl_aa_rfft.forward_aos(&inp, &mut tl_aa_out);
    let aa_spec: Vec<(f64, f64)> = tl_aa_out.iter().map(|c| (c.re, c.im)).collect();
    let aa_snr = snr_db_complex(&aa_spec, &ref_spec);

    let mut re_planner = RealFftPlanner::<f64>::new();
    let re_r2c = re_planner.plan_fft_forward(n);
    let mut re_work = inp.clone();
    let mut re_out = re_r2c.make_output_vec();
    let mut re_scratch = re_r2c.make_scratch_vec();
    re_r2c
        .process_with_scratch(&mut re_work, &mut re_out, &mut re_scratch)
        .unwrap();
    let re_spec: Vec<(f64, f64)> = re_out.iter().map(|c| (c.re, c.im)).collect();
    let re_snr = snr_db_complex(&re_spec, &ref_spec);

    let ph_plan = PlannerR2c64::new(n);
    let mut ph_re = vec![0.0f64; bins];
    let mut ph_im = vec![0.0f64; bins];
    r2c_fft_f64_with_planner(&inp, &mut ph_re, &mut ph_im, &ph_plan);
    let ph_spec: Vec<(f64, f64)> = ph_re
        .iter()
        .zip(ph_im.iter())
        .map(|(&r, &i)| (r, i))
        .collect();
    let ph_snr = snr_db_complex(&ph_spec, &ref_spec);

    #[cfg(feature = "cpp-ffi")]
    let (zl_h, zl_snr, pf_h, pf_snr) = {
        let zl_h = cpp_ffi::Handle::new(
            unsafe { cpp_ffi::zl_rfft_f64_new(order, inp.as_ptr()) },
            cpp_ffi::zl_rfft_f64_run,
            cpp_ffi::zl_rfft_f64_free,
        );
        zl_h.run(1);
        let mut flat_out = vec![0.0f64; 2 * bins];
        unsafe { cpp_ffi::zl_rfft_f64_copy_out(zl_h.ptr(), flat_out.as_mut_ptr()) };
        let zl_spec: Vec<(f64, f64)> = flat_out.chunks_exact(2).map(|c| (c[0], c[1])).collect();
        let zl_snr = snr_db_complex(&zl_spec, &ref_spec);

        let pf_h = cpp_ffi::Handle::new(
            unsafe { cpp_ffi::pf_rfft_f64_new(order, inp.as_ptr()) },
            cpp_ffi::pf_rfft_f64_run,
            cpp_ffi::pf_rfft_f64_free,
        );
        pf_h.run(1);
        unsafe { cpp_ffi::pf_rfft_f64_copy_out(pf_h.ptr(), flat_out.as_mut_ptr()) };
        let pf_spec: Vec<(f64, f64)> = flat_out.chunks_exact(2).map(|c| (c[0], c[1])).collect();
        let pf_snr = snr_db_complex(&pf_spec, &ref_spec);
        (zl_h, zl_snr, pf_h, pf_snr)
    };

    let mut entries: Vec<BenchEntry<'_>> = vec![
        BenchEntry {
            name: "timeless_fft",
            mode: "out_of_place_ordered",
            snr_db: tl_snr,
            run_batch: Box::new(|iters| {
                for _ in 0..iters {
                    tl_rfft.forward_aos(black_box(&inp), black_box(&mut tl_out));
                }
            }),
        },
        BenchEntry {
            name: "timeless_fft_aa",
            mode: "out_of_place_ordered",
            snr_db: aa_snr,
            run_batch: Box::new(|iters| {
                for _ in 0..iters {
                    tl_aa_rfft.forward_aos(black_box(&inp), black_box(&mut tl_aa_out));
                }
            }),
        },
        BenchEntry {
            name: "realfft",
            mode: "out_of_place_copy_in",
            snr_db: re_snr,
            run_batch: Box::new(|iters| {
                for _ in 0..iters {
                    re_work.copy_from_slice(black_box(&inp));
                    re_r2c
                        .process_with_scratch(
                            black_box(&mut re_work),
                            black_box(&mut re_out),
                            black_box(&mut re_scratch),
                        )
                        .unwrap();
                }
            }),
        },
        BenchEntry {
            name: "phastft",
            mode: "out_of_place_ordered_soa",
            snr_db: ph_snr,
            run_batch: Box::new(|iters| {
                for _ in 0..iters {
                    r2c_fft_f64_with_planner(
                        black_box(&inp),
                        black_box(&mut ph_re),
                        black_box(&mut ph_im),
                        &ph_plan,
                    );
                }
            }),
        },
    ];

    #[cfg(feature = "cpp-ffi")]
    {
        entries.push(BenchEntry {
            name: "zldsp_cpp",
            mode: "out_of_place_ordered",
            snr_db: zl_snr,
            run_batch: Box::new(move |iters| zl_h.run(iters)),
        });
        entries.push(BenchEntry {
            name: "pffft_c",
            mode: "out_of_place_ordered",
            snr_db: pf_snr,
            run_batch: Box::new(move |iters| pf_h.run(iters)),
        });
    }

    if cfg.mode.run_out_of_place() {
        run_interleaved_group(
            "RFFT",
            "f64",
            n,
            flops,
            round_iters,
            MIN_SNR_F64_DB,
            cfg,
            0x4000 + (order as u64),
            &mut entries,
            any_failed,
        );
    }
    drop(entries);

    if cfg.mode.run_native() {
        let mut re_native_work = vec![0.0f64; n];
        let mut native_entries: Vec<BenchEntry<'_>> = vec![
            BenchEntry {
                name: "timeless_fft",
                mode: "out_of_place_ordered",
                snr_db: tl_snr,
                run_batch: Box::new(|iters| {
                    for _ in 0..iters {
                        tl_rfft.forward_aos(black_box(&inp), black_box(&mut tl_out));
                    }
                }),
            },
            BenchEntry {
                name: "timeless_fft_aa",
                mode: "out_of_place_ordered",
                snr_db: aa_snr,
                run_batch: Box::new(|iters| {
                    for _ in 0..iters {
                        tl_aa_rfft.forward_aos(black_box(&inp), black_box(&mut tl_aa_out));
                    }
                }),
            },
            BenchEntry {
                name: "realfft",
                mode: "in_place_native",
                snr_db: re_snr,
                run_batch: Box::new(|iters| {
                    for _ in 0..iters {
                        re_r2c
                            .process_with_scratch(
                                black_box(&mut re_native_work),
                                black_box(&mut re_out),
                                black_box(&mut re_scratch),
                            )
                            .unwrap();
                    }
                }),
            },
            BenchEntry {
                name: "phastft",
                mode: "out_of_place_ordered_soa",
                snr_db: ph_snr,
                run_batch: Box::new(|iters| {
                    for _ in 0..iters {
                        r2c_fft_f64_with_planner(
                            black_box(&inp),
                            black_box(&mut ph_re),
                            black_box(&mut ph_im),
                            &ph_plan,
                        );
                    }
                }),
            },
        ];

        run_interleaved_group(
            "RFFT",
            "f64",
            n,
            flops,
            round_iters,
            MIN_SNR_F64_DB,
            cfg,
            0x8000 + (order as u64),
            &mut native_entries,
            any_failed,
        );
    }
}

fn parse_args() -> Config {
    let mut cfg = Config {
        rounds: DEFAULT_ROUNDS,
        seed: DEFAULT_SEED,
        latency_samples: 0,
        min_order: 6,
        max_order: 16,
        mode: BenchMode::OutOfPlace,
    };
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--rounds" if i + 1 < args.len() => {
                cfg.rounds = args[i + 1].parse().expect("invalid --rounds");
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                cfg.seed = args[i + 1].parse().expect("invalid --seed");
                i += 2;
            }
            "--latency-samples" if i + 1 < args.len() => {
                cfg.latency_samples = args[i + 1].parse().expect("invalid --latency-samples");
                i += 2;
            }
            "--min-order" if i + 1 < args.len() => {
                cfg.min_order = args[i + 1].parse().expect("invalid --min-order");
                i += 2;
            }
            "--max-order" if i + 1 < args.len() => {
                cfg.max_order = args[i + 1].parse().expect("invalid --max-order");
                i += 2;
            }
            "--mode" if i + 1 < args.len() => {
                cfg.mode = match args[i + 1].as_str() {
                    "out-of-place" => BenchMode::OutOfPlace,
                    "native" => BenchMode::Native,
                    "both" => BenchMode::Both,
                    other => panic!("invalid --mode `{other}` (expected out-of-place|native|both)"),
                };
                i += 2;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }
    assert!(cfg.rounds >= 3, "--rounds must be >= 3");
    assert!(cfg.min_order >= 6 && cfg.min_order <= cfg.max_order && cfg.max_order <= 16);
    cfg
}

fn main() -> ExitCode {
    let cfg = parse_args();
    println!(
        "impl,domain,dtype,N,mode,rounds,seed,median_s,iqr_s,ci95_low_s,ci95_high_s,gflops_median,snr_db,status,p50_ns,p95_ns,p99_ns,p999_ns,max_ns"
    );
    let mut any_failed = false;
    for order in cfg.min_order..=cfg.max_order {
        let n = 1usize << order;
        let iters = (400_000 / n).clamp(cfg.rounds * 8, 20_000);
        bench_cfft_f32(order, iters, cfg, &mut any_failed);
        bench_cfft_f64(order, iters, cfg, &mut any_failed);
        bench_rfft_f32(order, iters, cfg, &mut any_failed);
        bench_rfft_f64(order, iters, cfg, &mut any_failed);
    }
    if any_failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
