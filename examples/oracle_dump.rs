// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Raw IEEE-754 binary I/O harness for the >=128-bit Python `mpmath` oracle
//! (`scripts/verify_oracle_mpmath.py`).
//!
//! Usage: `oracle_dump <cfft|rfft> <f32|f64> <order>`
//! Reads exact little-endian input samples from stdin and writes exact little-endian
//! `[forward_out][roundtrip_out]` bytes to stdout with zero decimal rounding.

use std::env;
use std::io::{self, Read, Write};
use timeless_fft::{Cfft, Complex, Rfft};

fn read_all_stdin() -> Vec<u8> {
    let mut buf = Vec::new();
    io::stdin()
        .read_to_end(&mut buf)
        .expect("stdin read failed");
    buf
}

fn run_cfft_f32(order: usize, raw: &[u8]) {
    let n = 1usize << order;
    assert_eq!(raw.len(), n * 8, "expected {} bytes for CFFT f32", n * 8);
    let inp: Vec<Complex<f32>> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| {
            let re = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let im = f32::from_le_bytes([c[4], c[5], c[6], c[7]]);
            Complex::new(re, im)
        })
        .collect();
    let mut fwd = vec![Complex::default(); n];
    let mut rt = vec![Complex::default(); n];
    let mut fft = Cfft::<f32>::new(order);
    fft.forward_aos(&inp, &mut fwd);
    fft.backward_aos(&fwd, &mut rt);

    let mut out = Vec::with_capacity(n * 16);
    for z in &fwd {
        out.extend_from_slice(&z.re.to_le_bytes());
        out.extend_from_slice(&z.im.to_le_bytes());
    }
    for z in &rt {
        out.extend_from_slice(&z.re.to_le_bytes());
        out.extend_from_slice(&z.im.to_le_bytes());
    }
    io::stdout().write_all(&out).expect("stdout write failed");
}

fn run_cfft_f64(order: usize, raw: &[u8]) {
    let n = 1usize << order;
    assert_eq!(raw.len(), n * 16, "expected {} bytes for CFFT f64", n * 16);
    let inp: Vec<Complex<f64>> = raw
        .as_chunks::<16>()
        .0
        .iter()
        .map(|c| {
            let re = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            let im = f64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
            Complex::new(re, im)
        })
        .collect();
    let mut fwd = vec![Complex::default(); n];
    let mut rt = vec![Complex::default(); n];
    let mut fft = Cfft::<f64>::new(order);
    fft.forward_aos(&inp, &mut fwd);
    fft.backward_aos(&fwd, &mut rt);

    let mut out = Vec::with_capacity(n * 32);
    for z in &fwd {
        out.extend_from_slice(&z.re.to_le_bytes());
        out.extend_from_slice(&z.im.to_le_bytes());
    }
    for z in &rt {
        out.extend_from_slice(&z.re.to_le_bytes());
        out.extend_from_slice(&z.im.to_le_bytes());
    }
    io::stdout().write_all(&out).expect("stdout write failed");
}

fn run_rfft_f32(order: usize, raw: &[u8]) {
    let n = 1usize << order;
    assert_eq!(raw.len(), n * 4, "expected {} bytes for RFFT f32", n * 4);
    let inp: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let mut rfft = Rfft::<f32>::new(order);
    let spec_len = rfft.spectrum_size();
    let mut fwd = vec![Complex::default(); spec_len];
    let mut rt = vec![0.0f32; n];
    rfft.forward_aos(&inp, &mut fwd);
    rfft.backward_aos(&fwd, &mut rt);

    let mut out = Vec::with_capacity(spec_len * 8 + n * 4);
    for z in &fwd {
        out.extend_from_slice(&z.re.to_le_bytes());
        out.extend_from_slice(&z.im.to_le_bytes());
    }
    for &x in &rt {
        out.extend_from_slice(&x.to_le_bytes());
    }
    io::stdout().write_all(&out).expect("stdout write failed");
}

fn run_rfft_f64(order: usize, raw: &[u8]) {
    let n = 1usize << order;
    assert_eq!(raw.len(), n * 8, "expected {} bytes for RFFT f64", n * 8);
    let inp: Vec<f64> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect();
    let mut rfft = Rfft::<f64>::new(order);
    let spec_len = rfft.spectrum_size();
    let mut fwd = vec![Complex::default(); spec_len];
    let mut rt = vec![0.0f64; n];
    rfft.forward_aos(&inp, &mut fwd);
    rfft.backward_aos(&fwd, &mut rt);

    let mut out = Vec::with_capacity(spec_len * 16 + n * 8);
    for z in &fwd {
        out.extend_from_slice(&z.re.to_le_bytes());
        out.extend_from_slice(&z.im.to_le_bytes());
    }
    for &x in &rt {
        out.extend_from_slice(&x.to_le_bytes());
    }
    io::stdout().write_all(&out).expect("stdout write failed");
}

fn run_rfft_uconv_f32(order: usize, raw: &[u8]) {
    let n = 1usize << order;
    assert_eq!(
        raw.len(),
        n * 8,
        "expected {} bytes for rfft_uconv f32 (two signals x, h)",
        n * 8
    );
    let (raw_x, raw_h) = raw.split_at(n * 4);
    let x: Vec<f32> = raw_x
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let h: Vec<f32> = raw_h
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let mut rfft = Rfft::<f32>::new(order);
    let mut ux = vec![0.0f32; n];
    let mut uh = vec![0.0f32; n];
    let mut uacc = vec![0.0f32; n];
    let mut y = vec![0.0f32; n];
    let scale = 2.0f32 / (n as f32);
    rfft.forward_unordered(&x, &mut ux);
    rfft.forward_unordered(&h, &mut uh);
    // Accumulate two halves (0.75 + 0.25 == 1.0) to exercise multi-partition accumulation.
    rfft.zconvolve_accumulate(&ux, &uh, &mut uacc, scale * 0.75);
    rfft.zconvolve_accumulate(&ux, &uh, &mut uacc, scale * 0.25);
    rfft.backward_unordered(&uacc, &mut y);

    let mut out = Vec::with_capacity(n * 4);
    for &v in &y {
        out.extend_from_slice(&v.to_le_bytes());
    }
    io::stdout().write_all(&out).expect("stdout write failed");
}

fn run_rfft_uconv_f64(order: usize, raw: &[u8]) {
    let n = 1usize << order;
    assert_eq!(
        raw.len(),
        n * 16,
        "expected {} bytes for rfft_uconv f64 (two signals x, h)",
        n * 16
    );
    let (raw_x, raw_h) = raw.split_at(n * 8);
    let x: Vec<f64> = raw_x
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect();
    let h: Vec<f64> = raw_h
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect();
    let mut rfft = Rfft::<f64>::new(order);
    let mut ux = vec![0.0f64; n];
    let mut uh = vec![0.0f64; n];
    let mut uacc = vec![0.0f64; n];
    let mut y = vec![0.0f64; n];
    let scale = 2.0f64 / (n as f64);
    rfft.forward_unordered(&x, &mut ux);
    rfft.forward_unordered(&h, &mut uh);
    rfft.zconvolve_accumulate(&ux, &uh, &mut uacc, scale * 0.75);
    rfft.zconvolve_accumulate(&ux, &uh, &mut uacc, scale * 0.25);
    rfft.backward_unordered(&uacc, &mut y);

    let mut out = Vec::with_capacity(n * 8);
    for &v in &y {
        out.extend_from_slice(&v.to_le_bytes());
    }
    io::stdout().write_all(&out).expect("stdout write failed");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    assert_eq!(
        args.len(),
        4,
        "Usage: oracle_dump <cfft|rfft|rfft_uconv> <f32|f64> <order>"
    );
    let kind = args[1].as_str();
    let dtype = args[2].as_str();
    let order: usize = args[3].parse().expect("invalid order");
    let raw = read_all_stdin();
    match (kind, dtype) {
        ("cfft", "f32") => run_cfft_f32(order, &raw),
        ("cfft", "f64") => run_cfft_f64(order, &raw),
        ("rfft", "f32") => run_rfft_f32(order, &raw),
        ("rfft", "f64") => run_rfft_f64(order, &raw),
        ("rfft_uconv", "f32") => run_rfft_uconv_f32(order, &raw),
        ("rfft_uconv", "f64") => run_rfft_uconv_f64(order, &raw),
        _ => panic!("unsupported combination: {} {}", kind, dtype),
    }
}
