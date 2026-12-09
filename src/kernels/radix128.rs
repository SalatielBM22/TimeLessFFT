// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22
// Derived and reimplemented from ZL-Audio/zldsp_fft (Apache-2.0).

//! Stockham DIT and Cooley-Tukey DIF AoSoA radix-4 and radix-8 SIMD passes.
//! Direct 128-bit port of `zldsp_fft_common_radix.hpp`.

use fearless_simd::Simd;

use crate::plan::MacroTwiddleStage;
use crate::simd::{FloatSimd, SimdVec};
use crate::types::{ComplexIn, ComplexOut};

/// Stockham DIT radix-4 pass for `width >= 8` (AoSoA -> AoSoA).
#[cfg_attr(target_arch = "aarch64", inline)]
#[cfg_attr(
    all(not(target_arch = "aarch64"), not(debug_assertions)),
    inline(always)
)]
pub(crate) fn radix4_aosoa<S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_aosoa: &[F],
    out_aosoa: &mut [F],
    n: usize,
    width: usize,
    w: &[F],
) {
    let lanes = F::LANES;
    let half_n = n >> 1;
    let double_width = width << 1;
    let oct_width = width << 3;
    let pair = lanes << 1;
    let w_step = lanes * 6;

    let (q0, rest) = in_aosoa[..n << 1].split_at(half_n);
    let (q1, rest) = rest.split_at(half_n);
    let (q2, q3) = rest.split_at(half_n);
    let out_slice = &mut out_aosoa[..n << 1];
    let w_slice = &w[..(width / lanes) * w_step];

    for ((((b0, b1), b2), b3), out_blk) in q0
        .chunks_exact(double_width)
        .zip(q1.chunks_exact(double_width))
        .zip(q2.chunks_exact(double_width))
        .zip(q3.chunks_exact(double_width))
        .zip(out_slice.chunks_exact_mut(oct_width))
    {
        let (o0, rest) = out_blk.split_at_mut(double_width);
        let (o1, rest) = rest.split_at_mut(double_width);
        let (o2, o3) = rest.split_at_mut(double_width);

        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        fn r4_one<S: Simd, F: FloatSimd<S>>(
            simd: S,
            c0: &[F],
            c1: &[F],
            c2: &[F],
            c3: &[F],
            d0: &mut [F],
            d1: &mut [F],
            d2: &mut [F],
            d3: &mut [F],
            wb: &[F],
        ) {
            let lanes = F::LANES;
            let (w1_rs, w_rest) = wb.split_at(lanes);
            let (w1_is, w_rest) = w_rest.split_at(lanes);
            let (w2_rs, w_rest) = w_rest.split_at(lanes);
            let (w2_is, w_rest) = w_rest.split_at(lanes);
            let (w3_rs, w3_is) = w_rest.split_at(lanes);

            let (r1_s, i1_s) = c1.split_at(lanes);
            let w1_r = F::Vec::load_slice(simd, w1_rs);
            let w1_i = F::Vec::load_slice(simd, w1_is);
            let r1 = F::Vec::load_slice(simd, r1_s);
            let i1 = F::Vec::load_slice(simd, i1_s);
            let t1_r = i1.nmadd(w1_i, r1 * w1_r);
            let t1_i = i1.madd(w1_r, r1 * w1_i);

            let (r3_s, i3_s) = c3.split_at(lanes);
            let w3_r = F::Vec::load_slice(simd, w3_rs);
            let w3_i = F::Vec::load_slice(simd, w3_is);
            let r3 = F::Vec::load_slice(simd, r3_s);
            let i3 = F::Vec::load_slice(simd, i3_s);
            let t3_r = i3.nmadd(w3_i, r3 * w3_r);
            let t3_i = i3.madd(w3_r, r3 * w3_i);

            let s2_r = t1_r + t3_r;
            let s2_i = t1_i + t3_i;
            let s3_r = t1_r - t3_r;
            let s3_i = t1_i - t3_i;

            let (r2_s, i2_s) = c2.split_at(lanes);
            let w2_r = F::Vec::load_slice(simd, w2_rs);
            let w2_i = F::Vec::load_slice(simd, w2_is);
            let r2 = F::Vec::load_slice(simd, r2_s);
            let i2 = F::Vec::load_slice(simd, i2_s);
            let t2_r = i2.nmadd(w2_i, r2 * w2_r);
            let t2_i = i2.madd(w2_r, r2 * w2_i);

            let (r0_s, i0_s) = c0.split_at(lanes);
            let r0 = F::Vec::load_slice(simd, r0_s);
            let i0 = F::Vec::load_slice(simd, i0_s);

            let s0_r = r0 + t2_r;
            let s0_i = i0 + t2_i;
            let s1_r = r0 - t2_r;
            let s1_i = i0 - t2_i;

            let (d0_r, d0_i) = d0.split_at_mut(lanes);
            (s0_r + s2_r).store_slice_at(d0_r);
            (s0_i + s2_i).store_slice_at(d0_i);

            let (d1_r, d1_i) = d1.split_at_mut(lanes);
            (s1_r + s3_i).store_slice_at(d1_r);
            (s1_i - s3_r).store_slice_at(d1_i);

            let (d2_r, d2_i) = d2.split_at_mut(lanes);
            (s0_r - s2_r).store_slice_at(d2_r);
            (s0_i - s2_i).store_slice_at(d2_i);

            let (d3_r, d3_i) = d3.split_at_mut(lanes);
            (s1_r - s3_i).store_slice_at(d3_r);
            (s1_i + s3_r).store_slice_at(d3_i);
        }

        // KB = 2 unroll on 32-register AArch64 NEON to hide 4-cycle FMA latency with 0 spills.
        // x86-64 (16 XMM/YMM regs) stays at KB = 1 to avoid register pressure.
        #[cfg(target_arch = "aarch64")]
        if width >= (lanes << 1) {
            let pair2 = pair << 1;
            let w_step2 = w_step << 1;
            for ((((((((c0, c1), c2), c3), d0), d1), d2), d3), wb) in b0
                .chunks_exact(pair2)
                .zip(b1.chunks_exact(pair2))
                .zip(b2.chunks_exact(pair2))
                .zip(b3.chunks_exact(pair2))
                .zip(o0.chunks_exact_mut(pair2))
                .zip(o1.chunks_exact_mut(pair2))
                .zip(o2.chunks_exact_mut(pair2))
                .zip(o3.chunks_exact_mut(pair2))
                .zip(w_slice.chunks_exact(w_step2))
            {
                let (c0a, c0b) = c0.split_at(pair);
                let (c1a, c1b) = c1.split_at(pair);
                let (c2a, c2b) = c2.split_at(pair);
                let (c3a, c3b) = c3.split_at(pair);
                let (d0a, d0b) = d0.split_at_mut(pair);
                let (d1a, d1b) = d1.split_at_mut(pair);
                let (d2a, d2b) = d2.split_at_mut(pair);
                let (d3a, d3b) = d3.split_at_mut(pair);
                let (wba, wbb) = wb.split_at(w_step);
                r4_one::<S, F>(simd, c0a, c1a, c2a, c3a, d0a, d1a, d2a, d3a, wba);
                r4_one::<S, F>(simd, c0b, c1b, c2b, c3b, d0b, d1b, d2b, d3b, wbb);
            }
            continue;
        }

        for ((((((((c0, c1), c2), c3), d0), d1), d2), d3), wb) in b0
            .chunks_exact(pair)
            .zip(b1.chunks_exact(pair))
            .zip(b2.chunks_exact(pair))
            .zip(b3.chunks_exact(pair))
            .zip(o0.chunks_exact_mut(pair))
            .zip(o1.chunks_exact_mut(pair))
            .zip(o2.chunks_exact_mut(pair))
            .zip(o3.chunks_exact_mut(pair))
            .zip(w_slice.chunks_exact(w_step))
        {
            r4_one::<S, F>(simd, c0, c1, c2, c3, d0, d1, d2, d3, wb);
        }
    }
}

/// Stockham DIT radix-4 first pass (AoS/SoA -> AoSoA).
#[inline(always)]
pub(crate) fn radix4_first_pass_fused_aosoa<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_aosoa: &mut [F],
    n: usize,
) {
    let lanes = F::LANES;
    let quarter_n = n >> 2;
    let pair = lanes << 1;
    let out_step = lanes << 3;
    let out_slice = &mut out_aosoa[..n << 1];

    #[inline(always)]
    fn butterfly_store<S: Simd, F: FloatSimd<S>>(
        simd: S,
        x0: (F::Vec, F::Vec),
        x1: (F::Vec, F::Vec),
        x2: (F::Vec, F::Vec),
        x3: (F::Vec, F::Vec),
        out_blk: &mut [F],
    ) {
        let lanes = F::LANES;
        let pair = lanes << 1;
        let t0_r = x0.0 + x2.0;
        let t0_i = x0.1 + x2.1;
        let t1_r = x0.0 - x2.0;
        let t1_i = x0.1 - x2.1;
        let t2_r = x1.0 + x3.0;
        let t2_i = x1.1 + x3.1;
        let t3_r = x1.0 - x3.0;
        let t3_i = x1.1 - x3.1;

        let (r0, r1, r2, r3) =
            F::Vec::transpose_4x4(simd, t0_r + t2_r, t1_r + t3_i, t0_r - t2_r, t1_r - t3_i);
        let (i0, i1, i2, i3) =
            F::Vec::transpose_4x4(simd, t0_i + t2_i, t1_i - t3_r, t0_i - t2_i, t1_i + t3_r);

        let (s0, rest) = out_blk.split_at_mut(pair);
        let (s1, rest) = rest.split_at_mut(pair);
        let (s2, s3) = rest.split_at_mut(pair);

        let (s0_r, s0_i) = s0.split_at_mut(lanes);
        r0.store_slice_at(s0_r);
        i0.store_slice_at(s0_i);
        let (s1_r, s1_i) = s1.split_at_mut(lanes);
        r1.store_slice_at(s1_r);
        i1.store_slice_at(s1_i);
        let (s2_r, s2_i) = s2.split_at_mut(lanes);
        r2.store_slice_at(s2_r);
        i2.store_slice_at(s2_i);
        let (s3_r, s3_i) = s3.split_at_mut(lanes);
        r3.store_slice_at(s3_r);
        i3.store_slice_at(s3_i);
    }

    match input {
        ComplexIn::AoS(s) => {
            let (q0, rest) = s[..n].split_at(quarter_n);
            let (q1, rest) = rest.split_at(quarter_n);
            let (q2, q3) = rest.split_at(quarter_n);
            for ((((c0, c1), c2), c3), out_blk) in q0
                .chunks_exact(lanes)
                .zip(q1.chunks_exact(lanes))
                .zip(q2.chunks_exact(lanes))
                .zip(q3.chunks_exact(lanes))
                .zip(out_slice.chunks_exact_mut(out_step))
            {
                butterfly_store::<S, F>(
                    simd,
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c0),
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c1),
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c2),
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c3),
                    out_blk,
                );
            }
        }
        ComplexIn::Interleaved(s) => {
            let qlen = quarter_n << 1;
            let (q0, rest) = s[..n << 1].split_at(qlen);
            let (q1, rest) = rest.split_at(qlen);
            let (q2, q3) = rest.split_at(qlen);
            for ((((c0, c1), c2), c3), out_blk) in q0
                .chunks_exact(pair)
                .zip(q1.chunks_exact(pair))
                .zip(q2.chunks_exact(pair))
                .zip(q3.chunks_exact(pair))
                .zip(out_slice.chunks_exact_mut(out_step))
            {
                butterfly_store::<S, F>(
                    simd,
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c0),
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c1),
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c2),
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c3),
                    out_blk,
                );
            }
        }
        ComplexIn::SoA(re, im) => {
            let (r0s, rest) = re[..n].split_at(quarter_n);
            let (r1s, rest) = rest.split_at(quarter_n);
            let (r2s, r3s) = rest.split_at(quarter_n);
            let (i0s, rest) = im[..n].split_at(quarter_n);
            let (i1s, rest) = rest.split_at(quarter_n);
            let (i2s, i3s) = rest.split_at(quarter_n);
            for ((((((((a0, a1), a2), a3), b0), b1), b2), b3), out_blk) in r0s
                .chunks_exact(lanes)
                .zip(r1s.chunks_exact(lanes))
                .zip(r2s.chunks_exact(lanes))
                .zip(r3s.chunks_exact(lanes))
                .zip(i0s.chunks_exact(lanes))
                .zip(i1s.chunks_exact(lanes))
                .zip(i2s.chunks_exact(lanes))
                .zip(i3s.chunks_exact(lanes))
                .zip(out_slice.chunks_exact_mut(out_step))
            {
                let load_pair = |rs: &[F], is: &[F]| {
                    let a = F::Vec::load_slice(simd, rs);
                    let b = F::Vec::load_slice(simd, is);
                    if IS_FORWARD { (a, b) } else { (b, a) }
                };
                butterfly_store::<S, F>(
                    simd,
                    load_pair(a0, b0),
                    load_pair(a1, b1),
                    load_pair(a2, b2),
                    load_pair(a3, b3),
                    out_blk,
                );
            }
        }
    }
}

/// Stockham DIT radix-4 first pass (AoSoA -> AoSoA, forward only, for hybrid micro-FFTs).
#[cfg_attr(target_arch = "aarch64", inline)]
#[cfg_attr(
    all(not(target_arch = "aarch64"), not(debug_assertions)),
    inline(always)
)]
pub(crate) fn radix4_first_pass_aosoa<S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_aosoa: &[F],
    out_aosoa: &mut [F],
    n: usize,
) {
    let lanes = F::LANES;
    let half_n = n >> 1;
    let pair = lanes << 1;
    let out_step = lanes << 3;

    let (q0, rest) = in_aosoa[..n << 1].split_at(half_n);
    let (q1, rest) = rest.split_at(half_n);
    let (q2, q3) = rest.split_at(half_n);

    for ((((c0, c1), c2), c3), out_blk) in q0
        .chunks_exact(pair)
        .zip(q1.chunks_exact(pair))
        .zip(q2.chunks_exact(pair))
        .zip(q3.chunks_exact(pair))
        .zip(out_aosoa[..n << 1].chunks_exact_mut(out_step))
    {
        let (x0_rs, x0_is) = c0.split_at(lanes);
        let (x2_rs, x2_is) = c2.split_at(lanes);
        let x0_r = F::Vec::load_slice(simd, x0_rs);
        let x0_i = F::Vec::load_slice(simd, x0_is);
        let x2_r = F::Vec::load_slice(simd, x2_rs);
        let x2_i = F::Vec::load_slice(simd, x2_is);
        let t0_r = x0_r + x2_r;
        let t0_i = x0_i + x2_i;
        let t1_r = x0_r - x2_r;
        let t1_i = x0_i - x2_i;

        let (x1_rs, x1_is) = c1.split_at(lanes);
        let (x3_rs, x3_is) = c3.split_at(lanes);
        let x1_r = F::Vec::load_slice(simd, x1_rs);
        let x1_i = F::Vec::load_slice(simd, x1_is);
        let x3_r = F::Vec::load_slice(simd, x3_rs);
        let x3_i = F::Vec::load_slice(simd, x3_is);
        let t2_r = x1_r + x3_r;
        let t2_i = x1_i + x3_i;
        let t3_r = x1_r - x3_r;
        let t3_i = x1_i - x3_i;

        let (r0, r1, r2, r3) =
            F::Vec::transpose_4x4(simd, t0_r + t2_r, t1_r + t3_i, t0_r - t2_r, t1_r - t3_i);
        let (i0, i1, i2, i3) =
            F::Vec::transpose_4x4(simd, t0_i + t2_i, t1_i - t3_r, t0_i - t2_i, t1_i + t3_r);

        let (s0, rest) = out_blk.split_at_mut(pair);
        let (s1, rest) = rest.split_at_mut(pair);
        let (s2, s3) = rest.split_at_mut(pair);

        let (s0_r, s0_i) = s0.split_at_mut(lanes);
        r0.store_slice_at(s0_r);
        i0.store_slice_at(s0_i);
        let (s1_r, s1_i) = s1.split_at_mut(lanes);
        r1.store_slice_at(s1_r);
        i1.store_slice_at(s1_i);
        let (s2_r, s2_i) = s2.split_at_mut(lanes);
        r2.store_slice_at(s2_r);
        i2.store_slice_at(s2_i);
        let (s3_r, s3_i) = s3.split_at_mut(lanes);
        r3.store_slice_at(s3_r);
        i3.store_slice_at(s3_i);
    }
}

/// Stockham DIT radix-4 pass for `width == 4` (AoSoA -> AoSoA, 128-bit lanes <= 4).
#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
#[inline(always)]
pub(crate) fn radix4_width4_aosoa<S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_aosoa: &[F],
    out_aosoa: &mut [F],
    n: usize,
    w: &[F],
) {
    let lanes = F::LANES;
    let half_n = n >> 1;
    let (q0, rest) = in_aosoa[..n << 1].split_at(half_n);
    let (q1, rest) = rest.split_at(half_n);
    let (q2, q3) = rest.split_at(half_n);
    let out_slice = &mut out_aosoa[..n << 1];

    if lanes == 4 {
        let w1_r = F::Vec::load(simd, w, 0);
        let w1_i = F::Vec::load(simd, w, 4);
        let w2_r = F::Vec::load(simd, w, 8);
        let w2_i = F::Vec::load(simd, w, 12);
        let w3_r = F::Vec::load(simd, w, 16);
        let w3_i = F::Vec::load(simd, w, 20);

        for ((((c0, c1), c2), c3), out_blk) in q0
            .chunks_exact(8)
            .zip(q1.chunks_exact(8))
            .zip(q2.chunks_exact(8))
            .zip(q3.chunks_exact(8))
            .zip(out_slice.chunks_exact_mut(32))
        {
            let (r1_s, i1_s) = c1.split_at(4);
            let r1 = F::Vec::load_slice(simd, r1_s);
            let i1 = F::Vec::load_slice(simd, i1_s);
            let t1_r = i1.nmadd(w1_i, r1 * w1_r);
            let t1_i = i1.madd(w1_r, r1 * w1_i);

            let (r3_s, i3_s) = c3.split_at(4);
            let r3 = F::Vec::load_slice(simd, r3_s);
            let i3 = F::Vec::load_slice(simd, i3_s);
            let t3_r = i3.nmadd(w3_i, r3 * w3_r);
            let t3_i = i3.madd(w3_r, r3 * w3_i);

            let s2_r = t1_r + t3_r;
            let s2_i = t1_i + t3_i;
            let s3_r = t1_r - t3_r;
            let s3_i = t1_i - t3_i;

            let (r2_s, i2_s) = c2.split_at(4);
            let r2 = F::Vec::load_slice(simd, r2_s);
            let i2 = F::Vec::load_slice(simd, i2_s);
            let t2_r = i2.nmadd(w2_i, r2 * w2_r);
            let t2_i = i2.madd(w2_r, r2 * w2_i);

            let (r0_s, i0_s) = c0.split_at(4);
            let r0 = F::Vec::load_slice(simd, r0_s);
            let i0 = F::Vec::load_slice(simd, i0_s);

            let s0_r = r0 + t2_r;
            let s0_i = i0 + t2_i;
            let s1_r = r0 - t2_r;
            let s1_i = i0 - t2_i;

            let (o0, rest) = out_blk.split_at_mut(8);
            let (o1, rest) = rest.split_at_mut(8);
            let (o2, o3) = rest.split_at_mut(8);

            let (o0_r, o0_i) = o0.split_at_mut(4);
            (s0_r + s2_r).store_slice_at(o0_r);
            (s0_i + s2_i).store_slice_at(o0_i);
            let (o1_r, o1_i) = o1.split_at_mut(4);
            (s1_r + s3_i).store_slice_at(o1_r);
            (s1_i - s3_r).store_slice_at(o1_i);
            let (o2_r, o2_i) = o2.split_at_mut(4);
            (s0_r - s2_r).store_slice_at(o2_r);
            (s0_i - s2_i).store_slice_at(o2_i);
            let (o3_r, o3_i) = o3.split_at_mut(4);
            (s1_r - s3_i).store_slice_at(o3_r);
            (s1_i + s3_r).store_slice_at(o3_i);
        }
    } else {
        // lanes == 2 (f64): 2 vectors per width=4 step
        let w1_r = [F::Vec::load(simd, w, 0), F::Vec::load(simd, w, 2)];
        let w1_i = [F::Vec::load(simd, w, 4), F::Vec::load(simd, w, 6)];
        let w2_r = [F::Vec::load(simd, w, 8), F::Vec::load(simd, w, 10)];
        let w2_i = [F::Vec::load(simd, w, 12), F::Vec::load(simd, w, 14)];
        let w3_r = [F::Vec::load(simd, w, 16), F::Vec::load(simd, w, 18)];
        let w3_i = [F::Vec::load(simd, w, 20), F::Vec::load(simd, w, 22)];

        for ((((b0, b1), b2), b3), out_blk) in q0
            .chunks_exact(8)
            .zip(q1.chunks_exact(8))
            .zip(q2.chunks_exact(8))
            .zip(q3.chunks_exact(8))
            .zip(out_slice.chunks_exact_mut(32))
        {
            let (o0, rest) = out_blk.split_at_mut(8);
            let (o1, rest) = rest.split_at_mut(8);
            let (o2, o3) = rest.split_at_mut(8);

            for (v, (((((((c0, c1), c2), c3), d0), d1), d2), d3)) in b0
                .chunks_exact(4)
                .zip(b1.chunks_exact(4))
                .zip(b2.chunks_exact(4))
                .zip(b3.chunks_exact(4))
                .zip(o0.chunks_exact_mut(4))
                .zip(o1.chunks_exact_mut(4))
                .zip(o2.chunks_exact_mut(4))
                .zip(o3.chunks_exact_mut(4))
                .enumerate()
            {
                let (r1_s, i1_s) = c1.split_at(2);
                let r1 = F::Vec::load_slice(simd, r1_s);
                let i1 = F::Vec::load_slice(simd, i1_s);
                let t1_r = i1.nmadd(w1_i[v], r1 * w1_r[v]);
                let t1_i = i1.madd(w1_r[v], r1 * w1_i[v]);

                let (r3_s, i3_s) = c3.split_at(2);
                let r3 = F::Vec::load_slice(simd, r3_s);
                let i3 = F::Vec::load_slice(simd, i3_s);
                let t3_r = i3.nmadd(w3_i[v], r3 * w3_r[v]);
                let t3_i = i3.madd(w3_r[v], r3 * w3_i[v]);

                let s2_r = t1_r + t3_r;
                let s2_i = t1_i + t3_i;
                let s3_r = t1_r - t3_r;
                let s3_i = t1_i - t3_i;

                let (r2_s, i2_s) = c2.split_at(2);
                let r2 = F::Vec::load_slice(simd, r2_s);
                let i2 = F::Vec::load_slice(simd, i2_s);
                let t2_r = i2.nmadd(w2_i[v], r2 * w2_r[v]);
                let t2_i = i2.madd(w2_r[v], r2 * w2_i[v]);

                let (r0_s, i0_s) = c0.split_at(2);
                let r0 = F::Vec::load_slice(simd, r0_s);
                let i0 = F::Vec::load_slice(simd, i0_s);

                let s0_r = r0 + t2_r;
                let s0_i = i0 + t2_i;
                let s1_r = r0 - t2_r;
                let s1_i = i0 - t2_i;

                let (d0_r, d0_i) = d0.split_at_mut(2);
                (s0_r + s2_r).store_slice_at(d0_r);
                (s0_i + s2_i).store_slice_at(d0_i);
                let (d1_r, d1_i) = d1.split_at_mut(2);
                (s1_r + s3_i).store_slice_at(d1_r);
                (s1_i - s3_r).store_slice_at(d1_i);
                let (d2_r, d2_i) = d2.split_at_mut(2);
                (s0_r - s2_r).store_slice_at(d2_r);
                (s0_i - s2_i).store_slice_at(d2_i);
                let (d3_r, d3_i) = d3.split_at_mut(2);
                (s1_r - s3_i).store_slice_at(d3_r);
                (s1_i + s3_r).store_slice_at(d3_i);
            }
        }
    }
}

/// Stockham DIT radix-4 final pass (AoSoA -> AoS/SoA).
#[inline(always)]
pub(crate) fn radix4_last_pass_fused_aosoa<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_aosoa: &[F],
    output: &mut ComplexOut<'_, F>,
    n: usize,
    w: &[F],
) {
    let lanes = F::LANES;
    let quarter_n = n >> 2;
    let half_n = n >> 1;
    let pair = lanes << 1;
    let w_step = lanes * 6;

    let (q0, rest) = in_aosoa[..n << 1].split_at(half_n);
    let (q1, rest) = rest.split_at(half_n);
    let (q2, q3) = rest.split_at(half_n);
    let w_slice = &w[..(quarter_n / lanes) * w_step];

    #[allow(clippy::type_complexity)]
    #[inline(always)]
    fn compute<S: Simd, F: FloatSimd<S>>(
        simd: S,
        c0: &[F],
        c1: &[F],
        c2: &[F],
        c3: &[F],
        wb: &[F],
    ) -> (
        (F::Vec, F::Vec),
        (F::Vec, F::Vec),
        (F::Vec, F::Vec),
        (F::Vec, F::Vec),
    ) {
        let lanes = F::LANES;
        let (w1_rs, w_rest) = wb.split_at(lanes);
        let (w1_is, w_rest) = w_rest.split_at(lanes);
        let (w2_rs, w_rest) = w_rest.split_at(lanes);
        let (w2_is, w_rest) = w_rest.split_at(lanes);
        let (w3_rs, w3_is) = w_rest.split_at(lanes);

        let (r1_s, i1_s) = c1.split_at(lanes);
        let w1_r = F::Vec::load_slice(simd, w1_rs);
        let w1_i = F::Vec::load_slice(simd, w1_is);
        let r1 = F::Vec::load_slice(simd, r1_s);
        let i1 = F::Vec::load_slice(simd, i1_s);
        let t1_r = i1.nmadd(w1_i, r1 * w1_r);
        let t1_i = i1.madd(w1_r, r1 * w1_i);

        let (r3_s, i3_s) = c3.split_at(lanes);
        let w3_r = F::Vec::load_slice(simd, w3_rs);
        let w3_i = F::Vec::load_slice(simd, w3_is);
        let r3 = F::Vec::load_slice(simd, r3_s);
        let i3 = F::Vec::load_slice(simd, i3_s);
        let t3_r = i3.nmadd(w3_i, r3 * w3_r);
        let t3_i = i3.madd(w3_r, r3 * w3_i);

        let s2_r = t1_r + t3_r;
        let s2_i = t1_i + t3_i;
        let s3_r = t1_r - t3_r;
        let s3_i = t1_i - t3_i;

        let (r2_s, i2_s) = c2.split_at(lanes);
        let w2_r = F::Vec::load_slice(simd, w2_rs);
        let w2_i = F::Vec::load_slice(simd, w2_is);
        let r2 = F::Vec::load_slice(simd, r2_s);
        let i2 = F::Vec::load_slice(simd, i2_s);
        let t2_r = i2.nmadd(w2_i, r2 * w2_r);
        let t2_i = i2.madd(w2_r, r2 * w2_i);

        let (r0_s, i0_s) = c0.split_at(lanes);
        let r0 = F::Vec::load_slice(simd, r0_s);
        let i0 = F::Vec::load_slice(simd, i0_s);
        let s0_r = r0 + t2_r;
        let s0_i = i0 + t2_i;
        let s1_r = r0 - t2_r;
        let s1_i = i0 - t2_i;

        (
            (s0_r + s2_r, s0_i + s2_i),
            (s1_r + s3_i, s1_i - s3_r),
            (s0_r - s2_r, s0_i - s2_i),
            (s1_r - s3_i, s1_i + s3_r),
        )
    }

    match output {
        ComplexOut::AoS(s) => {
            let (o0, rest) = s[..n].split_at_mut(quarter_n);
            let (o1, rest) = rest.split_at_mut(quarter_n);
            let (o2, o3) = rest.split_at_mut(quarter_n);
            for ((((((((c0, c1), c2), c3), wb), d0), d1), d2), d3) in q0
                .chunks_exact(pair)
                .zip(q1.chunks_exact(pair))
                .zip(q2.chunks_exact(pair))
                .zip(q3.chunks_exact(pair))
                .zip(w_slice.chunks_exact(w_step))
                .zip(o0.chunks_exact_mut(lanes))
                .zip(o1.chunks_exact_mut(lanes))
                .zip(o2.chunks_exact_mut(lanes))
                .zip(o3.chunks_exact_mut(lanes))
            {
                let (y0, y1, y2, y3) = compute::<S, F>(simd, c0, c1, c2, c3, wb);
                y0.0.store_aos_slice::<IS_FORWARD>(y0.1, d0);
                y1.0.store_aos_slice::<IS_FORWARD>(y1.1, d1);
                y2.0.store_aos_slice::<IS_FORWARD>(y2.1, d2);
                y3.0.store_aos_slice::<IS_FORWARD>(y3.1, d3);
            }
        }
        ComplexOut::Interleaved(s) => {
            let qlen = quarter_n << 1;
            let (o0, rest) = s[..n << 1].split_at_mut(qlen);
            let (o1, rest) = rest.split_at_mut(qlen);
            let (o2, o3) = rest.split_at_mut(qlen);
            for ((((((((c0, c1), c2), c3), wb), d0), d1), d2), d3) in q0
                .chunks_exact(pair)
                .zip(q1.chunks_exact(pair))
                .zip(q2.chunks_exact(pair))
                .zip(q3.chunks_exact(pair))
                .zip(w_slice.chunks_exact(w_step))
                .zip(o0.chunks_exact_mut(pair))
                .zip(o1.chunks_exact_mut(pair))
                .zip(o2.chunks_exact_mut(pair))
                .zip(o3.chunks_exact_mut(pair))
            {
                let (y0, y1, y2, y3) = compute::<S, F>(simd, c0, c1, c2, c3, wb);
                y0.0.store_interleaved_slice::<IS_FORWARD>(y0.1, d0);
                y1.0.store_interleaved_slice::<IS_FORWARD>(y1.1, d1);
                y2.0.store_interleaved_slice::<IS_FORWARD>(y2.1, d2);
                y3.0.store_interleaved_slice::<IS_FORWARD>(y3.1, d3);
            }
        }
        ComplexOut::SoA(re, im) => {
            let (r0s, rest) = re[..n].split_at_mut(quarter_n);
            let (r1s, rest) = rest.split_at_mut(quarter_n);
            let (r2s, r3s) = rest.split_at_mut(quarter_n);
            let (i0s, rest) = im[..n].split_at_mut(quarter_n);
            let (i1s, rest) = rest.split_at_mut(quarter_n);
            let (i2s, i3s) = rest.split_at_mut(quarter_n);
            for (
                (((((((((((c0, c1), c2), c3), wb), dr0), dr1), dr2), dr3), di0), di1), di2),
                di3,
            ) in q0
                .chunks_exact(pair)
                .zip(q1.chunks_exact(pair))
                .zip(q2.chunks_exact(pair))
                .zip(q3.chunks_exact(pair))
                .zip(w_slice.chunks_exact(w_step))
                .zip(r0s.chunks_exact_mut(lanes))
                .zip(r1s.chunks_exact_mut(lanes))
                .zip(r2s.chunks_exact_mut(lanes))
                .zip(r3s.chunks_exact_mut(lanes))
                .zip(i0s.chunks_exact_mut(lanes))
                .zip(i1s.chunks_exact_mut(lanes))
                .zip(i2s.chunks_exact_mut(lanes))
                .zip(i3s.chunks_exact_mut(lanes))
            {
                let (y0, y1, y2, y3) = compute::<S, F>(simd, c0, c1, c2, c3, wb);
                let store_pair = |y: (F::Vec, F::Vec), rs: &mut [F], is: &mut [F]| {
                    let (a, b) = if IS_FORWARD { y } else { (y.1, y.0) };
                    a.store_slice_at(rs);
                    b.store_slice_at(is);
                };
                store_pair(y0, dr0, di0);
                store_pair(y1, dr1, di1);
                store_pair(y2, dr2, di2);
                store_pair(y3, dr3, di3);
            }
        }
    }
}

/// Load 8 AoSoA lane-groups, apply dense radix-8 twiddles `W_1..W_7`, and run the
/// build-time generated FFTL.jl pending-phase symbolic `R8 = 4x2` butterfly.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn radix8_twiddle_butterfly<S: Simd, F: FloatSimd<S>>(
    simd: S,
    c0: &[F],
    c1: &[F],
    c2: &[F],
    c3: &[F],
    c4: &[F],
    c5: &[F],
    c6: &[F],
    c7: &[F],
    wb: &[F],
) -> [(F::Vec, F::Vec); 8] {
    let lanes = F::LANES;

    #[inline(always)]
    fn cmul_load<S: Simd, F: FloatSimd<S>>(
        simd: S,
        c: &[F],
        wr_s: &[F],
        wi_s: &[F],
    ) -> (F::Vec, F::Vec) {
        let lanes = F::LANES;
        let (rs, is) = c.split_at(lanes);
        let r = F::Vec::load_slice(simd, rs);
        let i = F::Vec::load_slice(simd, is);
        let wr = F::Vec::load_slice(simd, wr_s);
        let wi = F::Vec::load_slice(simd, wi_s);
        (i.nmadd(wi, r * wr), i.madd(wr, r * wi))
    }

    let (r0_s, i0_s) = c0.split_at(lanes);
    let x0 = (
        F::Vec::load_slice(simd, r0_s),
        F::Vec::load_slice(simd, i0_s),
    );
    let (w1_r, rest) = wb.split_at(lanes);
    let (w1_i, rest) = rest.split_at(lanes);
    let (w2_r, rest) = rest.split_at(lanes);
    let (w2_i, rest) = rest.split_at(lanes);
    let (w3_r, rest) = rest.split_at(lanes);
    let (w3_i, rest) = rest.split_at(lanes);
    let (w4_r, rest) = rest.split_at(lanes);
    let (w4_i, rest) = rest.split_at(lanes);
    let (w5_r, rest) = rest.split_at(lanes);
    let (w5_i, rest) = rest.split_at(lanes);
    let (w6_r, rest) = rest.split_at(lanes);
    let (w6_i, rest) = rest.split_at(lanes);
    let (w7_r, w7_i) = rest.split_at(lanes);

    let x2 = cmul_load::<S, F>(simd, c2, w2_r, w2_i);
    let x4 = cmul_load::<S, F>(simd, c4, w4_r, w4_i);
    let x6 = cmul_load::<S, F>(simd, c6, w6_r, w6_i);

    let x1 = cmul_load::<S, F>(simd, c1, w1_r, w1_i);
    let x3 = cmul_load::<S, F>(simd, c3, w3_r, w3_i);
    let x5 = cmul_load::<S, F>(simd, c5, w5_r, w5_i);
    let x7 = cmul_load::<S, F>(simd, c7, w7_r, w7_i);

    crate::kernels::codelets::radix8_butterfly_fwd_symbolic::<S, F, F::Vec>(
        simd,
        [x0, x1, x2, x3, x4, x5, x6, x7],
    )
}

/// Stockham DIT radix-8 pass for `width >= 8` (AoSoA -> AoSoA).
#[inline(never)]
pub(crate) fn radix8_aosoa<S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_aosoa: &[F],
    out_aosoa: &mut [F],
    n: usize,
    width: usize,
    w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = F::LANES;
            let oct_n = n >> 2; // n/8 complex samples = n/4 scalars
            let double_width = width << 1;
            let out_blk_len = width << 4; // 8 * width complex samples = 16 * width scalars
            let pair = lanes << 1;
            let w_step = lanes * 14;

            let (q0, rest) = in_aosoa[..n << 1].split_at(oct_n);
            let (q1, rest) = rest.split_at(oct_n);
            let (q2, rest) = rest.split_at(oct_n);
            let (q3, rest) = rest.split_at(oct_n);
            let (q4, rest) = rest.split_at(oct_n);
            let (q5, rest) = rest.split_at(oct_n);
            let (q6, q7) = rest.split_at(oct_n);
            let out_slice = &mut out_aosoa[..n << 1];
            let w_slice = &w[..(width / lanes) * w_step];

            #[inline(always)]
            fn store_pair<S: Simd, F: FloatSimd<S>>(y: (F::Vec, F::Vec), d: &mut [F]) {
                let (dr, di) = d.split_at_mut(F::LANES);
                y.0.store_slice_at(dr);
                y.1.store_slice_at(di);
            }

            for ((((((((b0, b1), b2), b3), b4), b5), b6), b7), out_blk) in q0
                .chunks_exact(double_width)
                .zip(q1.chunks_exact(double_width))
                .zip(q2.chunks_exact(double_width))
                .zip(q3.chunks_exact(double_width))
                .zip(q4.chunks_exact(double_width))
                .zip(q5.chunks_exact(double_width))
                .zip(q6.chunks_exact(double_width))
                .zip(q7.chunks_exact(double_width))
                .zip(out_slice.chunks_exact_mut(out_blk_len))
            {
                let (o0, rest) = out_blk.split_at_mut(double_width);
                let (o1, rest) = rest.split_at_mut(double_width);
                let (o2, rest) = rest.split_at_mut(double_width);
                let (o3, rest) = rest.split_at_mut(double_width);
                let (o4, rest) = rest.split_at_mut(double_width);
                let (o5, rest) = rest.split_at_mut(double_width);
                let (o6, o7) = rest.split_at_mut(double_width);

                for (
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                ((((((((c0, c1), c2), c3), c4), c5), c6), c7), d0),
                                                d1,
                                            ),
                                            d2,
                                        ),
                                        d3,
                                    ),
                                    d4,
                                ),
                                d5,
                            ),
                            d6,
                        ),
                        d7,
                    ),
                    wb,
                ) in b0
                    .chunks_exact(pair)
                    .zip(b1.chunks_exact(pair))
                    .zip(b2.chunks_exact(pair))
                    .zip(b3.chunks_exact(pair))
                    .zip(b4.chunks_exact(pair))
                    .zip(b5.chunks_exact(pair))
                    .zip(b6.chunks_exact(pair))
                    .zip(b7.chunks_exact(pair))
                    .zip(o0.chunks_exact_mut(pair))
                    .zip(o1.chunks_exact_mut(pair))
                    .zip(o2.chunks_exact_mut(pair))
                    .zip(o3.chunks_exact_mut(pair))
                    .zip(o4.chunks_exact_mut(pair))
                    .zip(o5.chunks_exact_mut(pair))
                    .zip(o6.chunks_exact_mut(pair))
                    .zip(o7.chunks_exact_mut(pair))
                    .zip(w_slice.chunks_exact(w_step))
                {
                    let y =
                        radix8_twiddle_butterfly::<S, F>(simd, c0, c1, c2, c3, c4, c5, c6, c7, wb);
                    store_pair::<S, F>(y[0], d0);
                    store_pair::<S, F>(y[1], d1);
                    store_pair::<S, F>(y[2], d2);
                    store_pair::<S, F>(y[3], d3);
                    store_pair::<S, F>(y[4], d4);
                    store_pair::<S, F>(y[5], d5);
                    store_pair::<S, F>(y[6], d6);
                    store_pair::<S, F>(y[7], d7);
                }
            }
        },
    )
}

#[inline(never)]
fn radix8_last_aos<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_aosoa: &[F],
    out_aos: &mut [crate::types::Complex<F>],
    n: usize,
    w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = F::LANES;
            let oct_n_complex = n >> 3;
            let oct_n = n >> 2;
            let pair = lanes << 1;
            let w_step = lanes * 14;

            let (q0, rest) = in_aosoa[..n << 1].split_at(oct_n);
            let (q1, rest) = rest.split_at(oct_n);
            let (q2, rest) = rest.split_at(oct_n);
            let (q3, rest) = rest.split_at(oct_n);
            let (q4, rest) = rest.split_at(oct_n);
            let (q5, rest) = rest.split_at(oct_n);
            let (q6, q7) = rest.split_at(oct_n);
            let w_slice = &w[..(oct_n_complex / lanes) * w_step];

            let (o0, rest) = out_aos[..n].split_at_mut(oct_n_complex);
            let (o1, rest) = rest.split_at_mut(oct_n_complex);
            let (o2, rest) = rest.split_at_mut(oct_n_complex);
            let (o3, rest) = rest.split_at_mut(oct_n_complex);
            let (o4, rest) = rest.split_at_mut(oct_n_complex);
            let (o5, rest) = rest.split_at_mut(oct_n_complex);
            let (o6, o7) = rest.split_at_mut(oct_n_complex);

            for (
                (
                    (
                        (
                            (
                                (
                                    ((((((((((c0, c1), c2), c3), c4), c5), c6), c7), wb), d0), d1),
                                    d2,
                                ),
                                d3,
                            ),
                            d4,
                        ),
                        d5,
                    ),
                    d6,
                ),
                d7,
            ) in q0
                .chunks_exact(pair)
                .zip(q1.chunks_exact(pair))
                .zip(q2.chunks_exact(pair))
                .zip(q3.chunks_exact(pair))
                .zip(q4.chunks_exact(pair))
                .zip(q5.chunks_exact(pair))
                .zip(q6.chunks_exact(pair))
                .zip(q7.chunks_exact(pair))
                .zip(w_slice.chunks_exact(w_step))
                .zip(o0.chunks_exact_mut(lanes))
                .zip(o1.chunks_exact_mut(lanes))
                .zip(o2.chunks_exact_mut(lanes))
                .zip(o3.chunks_exact_mut(lanes))
                .zip(o4.chunks_exact_mut(lanes))
                .zip(o5.chunks_exact_mut(lanes))
                .zip(o6.chunks_exact_mut(lanes))
                .zip(o7.chunks_exact_mut(lanes))
            {
                let y = radix8_twiddle_butterfly::<S, F>(simd, c0, c1, c2, c3, c4, c5, c6, c7, wb);
                y[0].0.store_aos_slice::<IS_FORWARD>(y[0].1, d0);
                y[1].0.store_aos_slice::<IS_FORWARD>(y[1].1, d1);
                y[2].0.store_aos_slice::<IS_FORWARD>(y[2].1, d2);
                y[3].0.store_aos_slice::<IS_FORWARD>(y[3].1, d3);
                y[4].0.store_aos_slice::<IS_FORWARD>(y[4].1, d4);
                y[5].0.store_aos_slice::<IS_FORWARD>(y[5].1, d5);
                y[6].0.store_aos_slice::<IS_FORWARD>(y[6].1, d6);
                y[7].0.store_aos_slice::<IS_FORWARD>(y[7].1, d7);
            }
        },
    )
}

#[inline(never)]
fn radix8_last_interleaved<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_aosoa: &[F],
    out_interleaved: &mut [F],
    n: usize,
    w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = F::LANES;
            let oct_n_complex = n >> 3;
            let oct_n = n >> 2;
            let pair = lanes << 1;
            let w_step = lanes * 14;

            let (q0, rest) = in_aosoa[..n << 1].split_at(oct_n);
            let (q1, rest) = rest.split_at(oct_n);
            let (q2, rest) = rest.split_at(oct_n);
            let (q3, rest) = rest.split_at(oct_n);
            let (q4, rest) = rest.split_at(oct_n);
            let (q5, rest) = rest.split_at(oct_n);
            let (q6, q7) = rest.split_at(oct_n);
            let w_slice = &w[..(oct_n_complex / lanes) * w_step];

            let (o0, rest) = out_interleaved[..n << 1].split_at_mut(oct_n);
            let (o1, rest) = rest.split_at_mut(oct_n);
            let (o2, rest) = rest.split_at_mut(oct_n);
            let (o3, rest) = rest.split_at_mut(oct_n);
            let (o4, rest) = rest.split_at_mut(oct_n);
            let (o5, rest) = rest.split_at_mut(oct_n);
            let (o6, o7) = rest.split_at_mut(oct_n);

            for (
                (
                    (
                        (
                            (
                                (
                                    ((((((((((c0, c1), c2), c3), c4), c5), c6), c7), wb), d0), d1),
                                    d2,
                                ),
                                d3,
                            ),
                            d4,
                        ),
                        d5,
                    ),
                    d6,
                ),
                d7,
            ) in q0
                .chunks_exact(pair)
                .zip(q1.chunks_exact(pair))
                .zip(q2.chunks_exact(pair))
                .zip(q3.chunks_exact(pair))
                .zip(q4.chunks_exact(pair))
                .zip(q5.chunks_exact(pair))
                .zip(q6.chunks_exact(pair))
                .zip(q7.chunks_exact(pair))
                .zip(w_slice.chunks_exact(w_step))
                .zip(o0.chunks_exact_mut(pair))
                .zip(o1.chunks_exact_mut(pair))
                .zip(o2.chunks_exact_mut(pair))
                .zip(o3.chunks_exact_mut(pair))
                .zip(o4.chunks_exact_mut(pair))
                .zip(o5.chunks_exact_mut(pair))
                .zip(o6.chunks_exact_mut(pair))
                .zip(o7.chunks_exact_mut(pair))
            {
                let y = radix8_twiddle_butterfly::<S, F>(simd, c0, c1, c2, c3, c4, c5, c6, c7, wb);
                y[0].0.store_interleaved_slice::<IS_FORWARD>(y[0].1, d0);
                y[1].0.store_interleaved_slice::<IS_FORWARD>(y[1].1, d1);
                y[2].0.store_interleaved_slice::<IS_FORWARD>(y[2].1, d2);
                y[3].0.store_interleaved_slice::<IS_FORWARD>(y[3].1, d3);
                y[4].0.store_interleaved_slice::<IS_FORWARD>(y[4].1, d4);
                y[5].0.store_interleaved_slice::<IS_FORWARD>(y[5].1, d5);
                y[6].0.store_interleaved_slice::<IS_FORWARD>(y[6].1, d6);
                y[7].0.store_interleaved_slice::<IS_FORWARD>(y[7].1, d7);
            }
        },
    )
}

#[inline(never)]
fn radix8_last_soa<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_aosoa: &[F],
    re: &mut [F],
    im: &mut [F],
    n: usize,
    w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = F::LANES;
            let oct_n_complex = n >> 3;
            let oct_n = n >> 2;
            let pair = lanes << 1;
            let w_step = lanes * 14;
            let blocks = oct_n_complex / lanes;

            let (q0, rest) = in_aosoa[..n << 1].split_at(oct_n);
            let (q1, rest) = rest.split_at(oct_n);
            let (q2, rest) = rest.split_at(oct_n);
            let (q3, rest) = rest.split_at(oct_n);
            let (q4, rest) = rest.split_at(oct_n);
            let (q5, rest) = rest.split_at(oct_n);
            let (q6, q7) = rest.split_at(oct_n);
            let w_slice = &w[..blocks * w_step];

            let (r0s, rest) = re[..n].split_at_mut(oct_n_complex);
            let (r1s, rest) = rest.split_at_mut(oct_n_complex);
            let (r2s, rest) = rest.split_at_mut(oct_n_complex);
            let (r3s, rest) = rest.split_at_mut(oct_n_complex);
            let (r4s, rest) = rest.split_at_mut(oct_n_complex);
            let (r5s, rest) = rest.split_at_mut(oct_n_complex);
            let (r6s, r7s) = rest.split_at_mut(oct_n_complex);
            let r7s = &mut r7s[..oct_n_complex];
            let (i0s, rest) = im[..n].split_at_mut(oct_n_complex);
            let (i1s, rest) = rest.split_at_mut(oct_n_complex);
            let (i2s, rest) = rest.split_at_mut(oct_n_complex);
            let (i3s, rest) = rest.split_at_mut(oct_n_complex);
            let (i4s, rest) = rest.split_at_mut(oct_n_complex);
            let (i5s, rest) = rest.split_at_mut(oct_n_complex);
            let (i6s, i7s) = rest.split_at_mut(oct_n_complex);
            let i7s = &mut i7s[..oct_n_complex];

            // Tile in small L1-resident blocks of 8 lane-groups so all 8 outputs stay in
            // registers without exceeding GPR count for 25 simultaneous stream pointers.
            #[inline(always)]
            fn store_soa<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
                y: (F::Vec, F::Vec),
                rs: &mut [F],
                is: &mut [F],
            ) {
                let (a, b) = if IS_FORWARD { y } else { (y.1, y.0) };
                a.store_slice_at(rs);
                b.store_slice_at(is);
            }

            let r_octs = [r0s, r1s, r2s, r3s, r4s, r5s, r6s, r7s];
            let i_octs = [i0s, i1s, i2s, i3s, i4s, i5s, i6s, i7s];
            let [r0, r1, r2, r3, r4, r5, r6, r7] = r_octs;
            let [i0, i1, i2, i3, i4, i5, i6, i7] = i_octs;

            let mut off = 0usize;
            for ((((((((c0, c1), c2), c3), c4), c5), c6), c7), wb) in q0
                .chunks_exact(pair)
                .zip(q1.chunks_exact(pair))
                .zip(q2.chunks_exact(pair))
                .zip(q3.chunks_exact(pair))
                .zip(q4.chunks_exact(pair))
                .zip(q5.chunks_exact(pair))
                .zip(q6.chunks_exact(pair))
                .zip(q7.chunks_exact(pair))
                .zip(w_slice.chunks_exact(w_step))
            {
                let y = radix8_twiddle_butterfly::<S, F>(simd, c0, c1, c2, c3, c4, c5, c6, c7, wb);
                let end = off + lanes;
                if end <= oct_n_complex {
                    store_soa::<IS_FORWARD, S, F>(y[0], &mut r0[off..end], &mut i0[off..end]);
                    store_soa::<IS_FORWARD, S, F>(y[1], &mut r1[off..end], &mut i1[off..end]);
                    store_soa::<IS_FORWARD, S, F>(y[2], &mut r2[off..end], &mut i2[off..end]);
                    store_soa::<IS_FORWARD, S, F>(y[3], &mut r3[off..end], &mut i3[off..end]);
                    store_soa::<IS_FORWARD, S, F>(y[4], &mut r4[off..end], &mut i4[off..end]);
                    store_soa::<IS_FORWARD, S, F>(y[5], &mut r5[off..end], &mut i5[off..end]);
                    store_soa::<IS_FORWARD, S, F>(y[6], &mut r6[off..end], &mut i6[off..end]);
                    store_soa::<IS_FORWARD, S, F>(y[7], &mut r7[off..end], &mut i7[off..end]);
                }
                off = end;
            }
        },
    )
}

/// Stockham DIT radix-8 final pass for `n >= 64` (AoSoA -> AoS/Interleaved/SoA).
#[inline(always)]
pub(crate) fn radix8_last_pass_fused_aosoa<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_aosoa: &[F],
    output: &mut ComplexOut<'_, F>,
    n: usize,
    w: &[F],
) {
    match output {
        ComplexOut::AoS(out_aos) => {
            radix8_last_aos::<IS_FORWARD, S, F>(simd, in_aosoa, out_aos, n, w)
        }
        ComplexOut::Interleaved(out_interleaved) => {
            radix8_last_interleaved::<IS_FORWARD, S, F>(simd, in_aosoa, out_interleaved, n, w)
        }
        ComplexOut::SoA(re, im) => {
            radix8_last_soa::<IS_FORWARD, S, F>(simd, in_aosoa, re, im, n, w)
        }
    }
}

/// Shared radix-8 butterfly + 128-bit AoSoA scatter body (exact `16 * lanes` output block).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn radix8_butterfly_store_aosoa<S: Simd, F: FloatSimd<S>>(
    simd: S,
    x0: (F::Vec, F::Vec),
    x1: (F::Vec, F::Vec),
    x2: (F::Vec, F::Vec),
    x3: (F::Vec, F::Vec),
    x4: (F::Vec, F::Vec),
    x5: (F::Vec, F::Vec),
    x6: (F::Vec, F::Vec),
    x7: (F::Vec, F::Vec),
    inv_sqrt2: F::Vec,
    out_blk: &mut [F],
) {
    let lanes = F::LANES;
    let pair = lanes << 1;

    let t0_r = x0.0 + x4.0;
    let t0_i = x0.1 + x4.1;
    let t1_r = x0.0 - x4.0;
    let t1_i = x0.1 - x4.1;

    let t2_r = x2.0 + x6.0;
    let t2_i = x2.1 + x6.1;
    let t3_r = x2.0 - x6.0;
    let t3_i = x2.1 - x6.1;

    let y00_r = t0_r + t2_r;
    let y00_i = t0_i + t2_i;
    let y02_r = t0_r - t2_r;
    let y02_i = t0_i - t2_i;
    let y01_r = t1_r + t3_i;
    let y01_i = t1_i - t3_r;
    let y03_r = t1_r - t3_i;
    let y03_i = t1_i + t3_r;

    let u0_r = x1.0 + x5.0;
    let u0_i = x1.1 + x5.1;
    let u1_r = x1.0 - x5.0;
    let u1_i = x1.1 - x5.1;

    let u2_r = x3.0 + x7.0;
    let u2_i = x3.1 + x7.1;
    let u3_r = x3.0 - x7.0;
    let u3_i = x3.1 - x7.1;

    let y10_r = u0_r + u2_r;
    let y10_i = u0_i + u2_i;
    let y12_r_raw = u0_r - u2_r;
    let y12_i_raw = u0_i - u2_i;
    let y11_r_raw = u1_r + u3_i;
    let y11_i_raw = u1_i - u3_r;
    let y13_r_raw = u1_r - u3_i;
    let y13_i_raw = u1_i + u3_r;

    let y11_r = (y11_r_raw + y11_i_raw) * inv_sqrt2;
    let y11_i = (y11_i_raw - y11_r_raw) * inv_sqrt2;
    let y12_r = y12_i_raw;
    let y12_i = -y12_r_raw;
    let y13_r = (y13_i_raw - y13_r_raw) * inv_sqrt2;
    let y13_i = -(y13_r_raw + y13_i_raw) * inv_sqrt2;

    let (p0, rest) = out_blk.split_at_mut(pair);
    let (p1, rest) = rest.split_at_mut(pair);
    let (p2, rest) = rest.split_at_mut(pair);
    let (p3, rest) = rest.split_at_mut(pair);
    let (p4, rest) = rest.split_at_mut(pair);
    let (p5, rest) = rest.split_at_mut(pair);
    let (p6, p7) = rest.split_at_mut(pair);

    let (p0_r, p0_i) = p0.split_at_mut(lanes);
    let (p1_r, p1_i) = p1.split_at_mut(lanes);
    let (p2_r, p2_i) = p2.split_at_mut(lanes);
    let (p3_r, p3_i) = p3.split_at_mut(lanes);
    let (p4_r, p4_i) = p4.split_at_mut(lanes);
    let (p5_r, p5_i) = p5.split_at_mut(lanes);
    let (p6_r, p6_i) = p6.split_at_mut(lanes);
    let (p7_r, p7_i) = p7.split_at_mut(lanes);

    {
        let a0 = y00_r + y10_r;
        let b0 = y00_r - y10_r;
        let a1 = y01_r + y11_r;
        let b1 = y01_r - y11_r;
        let a2 = y02_r + y12_r;
        let b2 = y02_r - y12_r;
        let a3 = y03_r + y13_r;
        let b3 = y03_r - y13_r;

        let (r0, r1, r2, r3) = F::Vec::transpose_4x4(
            simd,
            a0.interleave_low(b0),
            a1.interleave_low(b1),
            a2.interleave_low(b2),
            a3.interleave_low(b3),
        );
        r0.store_slice_at(p0_r);
        r1.store_slice_at(p1_r);
        r2.store_slice_at(p2_r);
        r3.store_slice_at(p3_r);

        let (r4, r5, r6, r7) = F::Vec::transpose_4x4(
            simd,
            a0.interleave_high(b0),
            a1.interleave_high(b1),
            a2.interleave_high(b2),
            a3.interleave_high(b3),
        );
        r4.store_slice_at(p4_r);
        r5.store_slice_at(p5_r);
        r6.store_slice_at(p6_r);
        r7.store_slice_at(p7_r);
    }
    {
        let a0 = y00_i + y10_i;
        let b0 = y00_i - y10_i;
        let a1 = y01_i + y11_i;
        let b1 = y01_i - y11_i;
        let a2 = y02_i + y12_i;
        let b2 = y02_i - y12_i;
        let a3 = y03_i + y13_i;
        let b3 = y03_i - y13_i;

        let (i0, i1, i2, i3) = F::Vec::transpose_4x4(
            simd,
            a0.interleave_low(b0),
            a1.interleave_low(b1),
            a2.interleave_low(b2),
            a3.interleave_low(b3),
        );
        i0.store_slice_at(p0_i);
        i1.store_slice_at(p1_i);
        i2.store_slice_at(p2_i);
        i3.store_slice_at(p3_i);

        let (i4, i5, i6, i7) = F::Vec::transpose_4x4(
            simd,
            a0.interleave_high(b0),
            a1.interleave_high(b1),
            a2.interleave_high(b2),
            a3.interleave_high(b3),
        );
        i4.store_slice_at(p4_i);
        i5.store_slice_at(p5_i);
        i6.store_slice_at(p6_i);
        i7.store_slice_at(p7_i);
    }
}

/// Stockham DIT radix-8 first pass (AoS/SoA -> AoSoA).
#[cfg_attr(target_arch = "aarch64", inline)]
#[cfg_attr(
    all(not(target_arch = "aarch64"), not(debug_assertions)),
    inline(always)
)]
pub(crate) fn radix8_first_pass_fused_aosoa<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_aosoa: &mut [F],
    n: usize,
) {
    let lanes = F::LANES;
    let eighth_n = n >> 3;
    let pair = lanes << 1;
    let out_step = lanes << 4;
    let inv_sqrt2 = F::Vec::splat(simd, F::INV_SQRT2);
    let out_slice = &mut out_aosoa[..n << 1];

    match input {
        ComplexIn::AoS(s) => {
            let (q0, rest) = s[..n].split_at(eighth_n);
            let (q1, rest) = rest.split_at(eighth_n);
            let (q2, rest) = rest.split_at(eighth_n);
            let (q3, rest) = rest.split_at(eighth_n);
            let (q4, rest) = rest.split_at(eighth_n);
            let (q5, rest) = rest.split_at(eighth_n);
            let (q6, q7) = rest.split_at(eighth_n);
            for ((((((((c0, c1), c2), c3), c4), c5), c6), c7), out_blk) in q0
                .chunks_exact(lanes)
                .zip(q1.chunks_exact(lanes))
                .zip(q2.chunks_exact(lanes))
                .zip(q3.chunks_exact(lanes))
                .zip(q4.chunks_exact(lanes))
                .zip(q5.chunks_exact(lanes))
                .zip(q6.chunks_exact(lanes))
                .zip(q7.chunks_exact(lanes))
                .zip(out_slice.chunks_exact_mut(out_step))
            {
                radix8_butterfly_store_aosoa::<S, F>(
                    simd,
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c0),
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c1),
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c2),
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c3),
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c4),
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c5),
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c6),
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c7),
                    inv_sqrt2,
                    out_blk,
                );
            }
        }
        ComplexIn::Interleaved(s) => {
            let oct = eighth_n << 1;
            let (q0, rest) = s[..n << 1].split_at(oct);
            let (q1, rest) = rest.split_at(oct);
            let (q2, rest) = rest.split_at(oct);
            let (q3, rest) = rest.split_at(oct);
            let (q4, rest) = rest.split_at(oct);
            let (q5, rest) = rest.split_at(oct);
            let (q6, q7) = rest.split_at(oct);
            for ((((((((c0, c1), c2), c3), c4), c5), c6), c7), out_blk) in q0
                .chunks_exact(pair)
                .zip(q1.chunks_exact(pair))
                .zip(q2.chunks_exact(pair))
                .zip(q3.chunks_exact(pair))
                .zip(q4.chunks_exact(pair))
                .zip(q5.chunks_exact(pair))
                .zip(q6.chunks_exact(pair))
                .zip(q7.chunks_exact(pair))
                .zip(out_slice.chunks_exact_mut(out_step))
            {
                radix8_butterfly_store_aosoa::<S, F>(
                    simd,
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c0),
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c1),
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c2),
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c3),
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c4),
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c5),
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c6),
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c7),
                    inv_sqrt2,
                    out_blk,
                );
            }
        }
        ComplexIn::SoA(re, im) => {
            let (r0, rest) = re[..n].split_at(eighth_n);
            let (r1, rest) = rest.split_at(eighth_n);
            let (r2, rest) = rest.split_at(eighth_n);
            let (r3, rest) = rest.split_at(eighth_n);
            let (r4, rest) = rest.split_at(eighth_n);
            let (r5, rest) = rest.split_at(eighth_n);
            let (r6, r7) = rest.split_at(eighth_n);
            let (i0, rest) = im[..n].split_at(eighth_n);
            let (i1, rest) = rest.split_at(eighth_n);
            let (i2, rest) = rest.split_at(eighth_n);
            let (i3, rest) = rest.split_at(eighth_n);
            let (i4, rest) = rest.split_at(eighth_n);
            let (i5, rest) = rest.split_at(eighth_n);
            let (i6, i7) = rest.split_at(eighth_n);

            let it_r = r0
                .chunks_exact(lanes)
                .zip(r1.chunks_exact(lanes))
                .zip(r2.chunks_exact(lanes))
                .zip(r3.chunks_exact(lanes))
                .zip(r4.chunks_exact(lanes))
                .zip(r5.chunks_exact(lanes))
                .zip(r6.chunks_exact(lanes))
                .zip(r7.chunks_exact(lanes));
            let it_i = i0
                .chunks_exact(lanes)
                .zip(i1.chunks_exact(lanes))
                .zip(i2.chunks_exact(lanes))
                .zip(i3.chunks_exact(lanes))
                .zip(i4.chunks_exact(lanes))
                .zip(i5.chunks_exact(lanes))
                .zip(i6.chunks_exact(lanes))
                .zip(i7.chunks_exact(lanes));

            for (
                (
                    (((((((a0, a1), a2), a3), a4), a5), a6), a7),
                    (((((((b0, b1), b2), b3), b4), b5), b6), b7),
                ),
                out_blk,
            ) in it_r.zip(it_i).zip(out_slice.chunks_exact_mut(out_step))
            {
                let lp = |rs: &[F], is: &[F]| {
                    let a = F::Vec::load_slice(simd, rs);
                    let b = F::Vec::load_slice(simd, is);
                    if IS_FORWARD { (a, b) } else { (b, a) }
                };
                radix8_butterfly_store_aosoa::<S, F>(
                    simd,
                    lp(a0, b0),
                    lp(a1, b1),
                    lp(a2, b2),
                    lp(a3, b3),
                    lp(a4, b4),
                    lp(a5, b5),
                    lp(a6, b6),
                    lp(a7, b7),
                    inv_sqrt2,
                    out_blk,
                );
            }
        }
    }
}

/// Stockham DIT radix-8 first pass (AoSoA -> AoSoA, forward only, for hybrid micro-FFTs).
#[cfg_attr(target_arch = "aarch64", inline)]
#[cfg_attr(
    all(not(target_arch = "aarch64"), not(debug_assertions)),
    inline(always)
)]
pub(crate) fn radix8_first_pass_aosoa<S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_aosoa: &[F],
    out_aosoa: &mut [F],
    n: usize,
) {
    let lanes = F::LANES;
    let oct = n >> 2;
    let pair = lanes << 1;
    let out_step = lanes << 4;
    let inv_sqrt2 = F::Vec::splat(simd, F::INV_SQRT2);

    let (q0, rest) = in_aosoa[..n << 1].split_at(oct);
    let (q1, rest) = rest.split_at(oct);
    let (q2, rest) = rest.split_at(oct);
    let (q3, rest) = rest.split_at(oct);
    let (q4, rest) = rest.split_at(oct);
    let (q5, rest) = rest.split_at(oct);
    let (q6, q7) = rest.split_at(oct);

    for ((((((((c0, c1), c2), c3), c4), c5), c6), c7), out_blk) in q0
        .chunks_exact(pair)
        .zip(q1.chunks_exact(pair))
        .zip(q2.chunks_exact(pair))
        .zip(q3.chunks_exact(pair))
        .zip(q4.chunks_exact(pair))
        .zip(q5.chunks_exact(pair))
        .zip(q6.chunks_exact(pair))
        .zip(q7.chunks_exact(pair))
        .zip(out_aosoa[..n << 1].chunks_exact_mut(out_step))
    {
        let lp = |c: &[F]| {
            let (rs, is) = c.split_at(lanes);
            (F::Vec::load_slice(simd, rs), F::Vec::load_slice(simd, is))
        };
        radix8_butterfly_store_aosoa::<S, F>(
            simd,
            lp(c0),
            lp(c1),
            lp(c2),
            lp(c3),
            lp(c4),
            lp(c5),
            lp(c6),
            lp(c7),
            inv_sqrt2,
            out_blk,
        );
    }
}

/// Cooley-Tukey DIF radix-4 first pass (AoS/SoA -> AoSoA).
#[cfg_attr(target_arch = "aarch64", inline)]
#[cfg_attr(
    all(not(target_arch = "aarch64"), not(debug_assertions)),
    inline(always)
)]
pub(crate) fn radix4_first_pass_dif_fused_aosoa<
    const IS_FORWARD: bool,
    S: Simd,
    F: FloatSimd<S>,
>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_aosoa: &mut [F],
    n: usize,
    w: &[F],
) {
    let lanes = F::LANES;
    let quarter_n = n >> 2;
    let half_n = n >> 1;
    let pair = lanes << 1;
    let w_step = lanes * 6;

    let (o0, rest) = out_aosoa[..n << 1].split_at_mut(half_n);
    let (o1, rest) = rest.split_at_mut(half_n);
    let (o2, o3) = rest.split_at_mut(half_n);
    let w_slice = &w[..(quarter_n / lanes) * w_step];

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn dif_store<S: Simd, F: FloatSimd<S>>(
        simd: S,
        x0: (F::Vec, F::Vec),
        x1: (F::Vec, F::Vec),
        x2: (F::Vec, F::Vec),
        x3: (F::Vec, F::Vec),
        wb: &[F],
        d0: &mut [F],
        d1: &mut [F],
        d2: &mut [F],
        d3: &mut [F],
    ) {
        let lanes = F::LANES;
        let t0_r = x0.0 + x2.0;
        let t0_i = x0.1 + x2.1;
        let t1_r = x0.0 - x2.0;
        let t1_i = x0.1 - x2.1;
        let t2_r = x1.0 + x3.0;
        let t2_i = x1.1 + x3.1;
        let t3_r = x1.0 - x3.0;
        let t3_i = x1.1 - x3.1;

        let (d0_r, d0_i) = d0.split_at_mut(lanes);
        (t0_r + t2_r).store_slice_at(d0_r);
        (t0_i + t2_i).store_slice_at(d0_i);

        let (w1_rs, w_rest) = wb.split_at(lanes);
        let (w1_is, w_rest) = w_rest.split_at(lanes);
        let (w2_rs, w_rest) = w_rest.split_at(lanes);
        let (w2_is, w_rest) = w_rest.split_at(lanes);
        let (w3_rs, w3_is) = w_rest.split_at(lanes);

        let y2_r = t0_r - t2_r;
        let y2_i = t0_i - t2_i;
        let w2_r = F::Vec::load_slice(simd, w2_rs);
        let w2_i = F::Vec::load_slice(simd, w2_is);
        let (d2_r, d2_i) = d2.split_at_mut(lanes);
        y2_i.nmadd(w2_i, y2_r * w2_r).store_slice_at(d2_r);
        y2_i.madd(w2_r, y2_r * w2_i).store_slice_at(d2_i);

        let y1_r = t1_r + t3_i;
        let y1_i = t1_i - t3_r;
        let w1_r = F::Vec::load_slice(simd, w1_rs);
        let w1_i = F::Vec::load_slice(simd, w1_is);
        let (d1_r, d1_i) = d1.split_at_mut(lanes);
        y1_i.nmadd(w1_i, y1_r * w1_r).store_slice_at(d1_r);
        y1_i.madd(w1_r, y1_r * w1_i).store_slice_at(d1_i);

        let y3_r = t1_r - t3_i;
        let y3_i = t1_i + t3_r;
        let w3_r = F::Vec::load_slice(simd, w3_rs);
        let w3_i = F::Vec::load_slice(simd, w3_is);
        let (d3_r, d3_i) = d3.split_at_mut(lanes);
        y3_i.nmadd(w3_i, y3_r * w3_r).store_slice_at(d3_r);
        y3_i.madd(w3_r, y3_r * w3_i).store_slice_at(d3_i);
    }

    match input {
        ComplexIn::AoS(s) => {
            let (q0, rest) = s[..n].split_at(quarter_n);
            let (q1, rest) = rest.split_at(quarter_n);
            let (q2, q3) = rest.split_at(quarter_n);
            for ((((((((c0, c1), c2), c3), wb), d0), d1), d2), d3) in q0
                .chunks_exact(lanes)
                .zip(q1.chunks_exact(lanes))
                .zip(q2.chunks_exact(lanes))
                .zip(q3.chunks_exact(lanes))
                .zip(w_slice.chunks_exact(w_step))
                .zip(o0.chunks_exact_mut(pair))
                .zip(o1.chunks_exact_mut(pair))
                .zip(o2.chunks_exact_mut(pair))
                .zip(o3.chunks_exact_mut(pair))
            {
                dif_store::<S, F>(
                    simd,
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c0),
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c1),
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c2),
                    F::Vec::load_aos_slice::<IS_FORWARD>(simd, c3),
                    wb,
                    d0,
                    d1,
                    d2,
                    d3,
                );
            }
        }
        ComplexIn::Interleaved(s) => {
            let qlen = quarter_n << 1;
            let (q0, rest) = s[..n << 1].split_at(qlen);
            let (q1, rest) = rest.split_at(qlen);
            let (q2, q3) = rest.split_at(qlen);
            for ((((((((c0, c1), c2), c3), wb), d0), d1), d2), d3) in q0
                .chunks_exact(pair)
                .zip(q1.chunks_exact(pair))
                .zip(q2.chunks_exact(pair))
                .zip(q3.chunks_exact(pair))
                .zip(w_slice.chunks_exact(w_step))
                .zip(o0.chunks_exact_mut(pair))
                .zip(o1.chunks_exact_mut(pair))
                .zip(o2.chunks_exact_mut(pair))
                .zip(o3.chunks_exact_mut(pair))
            {
                dif_store::<S, F>(
                    simd,
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c0),
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c1),
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c2),
                    F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, c3),
                    wb,
                    d0,
                    d1,
                    d2,
                    d3,
                );
            }
        }
        ComplexIn::SoA(re, im) => {
            let (r0s, rest) = re[..n].split_at(quarter_n);
            let (r1s, rest) = rest.split_at(quarter_n);
            let (r2s, r3s) = rest.split_at(quarter_n);
            let (i0s, rest) = im[..n].split_at(quarter_n);
            let (i1s, rest) = rest.split_at(quarter_n);
            let (i2s, i3s) = rest.split_at(quarter_n);
            let it_in = r0s
                .chunks_exact(lanes)
                .zip(r1s.chunks_exact(lanes))
                .zip(r2s.chunks_exact(lanes))
                .zip(r3s.chunks_exact(lanes))
                .zip(i0s.chunks_exact(lanes))
                .zip(i1s.chunks_exact(lanes))
                .zip(i2s.chunks_exact(lanes))
                .zip(i3s.chunks_exact(lanes));
            let it_out = w_slice
                .chunks_exact(w_step)
                .zip(o0.chunks_exact_mut(pair))
                .zip(o1.chunks_exact_mut(pair))
                .zip(o2.chunks_exact_mut(pair))
                .zip(o3.chunks_exact_mut(pair));
            for ((((((((a0, a1), a2), a3), b0), b1), b2), b3), ((((wb, d0), d1), d2), d3)) in
                it_in.zip(it_out)
            {
                let lp = |rs: &[F], is: &[F]| {
                    let a = F::Vec::load_slice(simd, rs);
                    let b = F::Vec::load_slice(simd, is);
                    if IS_FORWARD { (a, b) } else { (b, a) }
                };
                dif_store::<S, F>(
                    simd,
                    lp(a0, b0),
                    lp(a1, b1),
                    lp(a2, b2),
                    lp(a3, b3),
                    wb,
                    d0,
                    d1,
                    d2,
                    d3,
                );
            }
        }
    }
}

/// One in-place Cooley-Tukey DIF radix-4 block on AoSoA data.
#[cfg_attr(target_arch = "aarch64", inline)]
#[cfg_attr(
    all(not(target_arch = "aarch64"), not(debug_assertions)),
    inline(always)
)]
fn radix4_dif_aosoa_block<S: Simd, F: FloatSimd<S>>(
    simd: S,
    workspace: &mut [F],
    width: usize,
    w: &[F],
) {
    let lanes = F::LANES;
    let quad = width << 1;
    let pair = lanes << 1;
    let w_step = lanes * 6;

    let (q0, rest) = workspace[..width << 3].split_at_mut(quad);
    let (q1, rest) = rest.split_at_mut(quad);
    let (q2, q3) = rest.split_at_mut(quad);
    let w_slice = &w[..(width / lanes) * w_step];

    for ((((c0, c1), c2), c3), wb) in q0
        .chunks_exact_mut(pair)
        .zip(q1.chunks_exact_mut(pair))
        .zip(q2.chunks_exact_mut(pair))
        .zip(q3.chunks_exact_mut(pair))
        .zip(w_slice.chunks_exact(w_step))
    {
        let (c0_r, c0_i) = c0.split_at_mut(lanes);
        let (c2_r, c2_i) = c2.split_at_mut(lanes);
        let r0 = F::Vec::load_slice(simd, c0_r);
        let i0 = F::Vec::load_slice(simd, c0_i);
        let r2 = F::Vec::load_slice(simd, c2_r);
        let i2 = F::Vec::load_slice(simd, c2_i);
        let t0_r = r0 + r2;
        let t0_i = i0 + i2;
        let t1_r = r0 - r2;
        let t1_i = i0 - i2;

        let (c1_r, c1_i) = c1.split_at_mut(lanes);
        let (c3_r, c3_i) = c3.split_at_mut(lanes);
        let r1 = F::Vec::load_slice(simd, c1_r);
        let i1 = F::Vec::load_slice(simd, c1_i);
        let r3 = F::Vec::load_slice(simd, c3_r);
        let i3 = F::Vec::load_slice(simd, c3_i);
        let t2_r = r1 + r3;
        let t2_i = i1 + i3;
        let t3_r = r1 - r3;
        let t3_i = i1 - i3;

        (t0_r + t2_r).store_slice_at(c0_r);
        (t0_i + t2_i).store_slice_at(c0_i);

        let (w1_rs, w_rest) = wb.split_at(lanes);
        let (w1_is, w_rest) = w_rest.split_at(lanes);
        let (w2_rs, w_rest) = w_rest.split_at(lanes);
        let (w2_is, w_rest) = w_rest.split_at(lanes);
        let (w3_rs, w3_is) = w_rest.split_at(lanes);

        let y2_r = t0_r - t2_r;
        let y2_i = t0_i - t2_i;
        let w2_r = F::Vec::load_slice(simd, w2_rs);
        let w2_i = F::Vec::load_slice(simd, w2_is);
        y2_i.nmadd(w2_i, y2_r * w2_r).store_slice_at(c2_r);
        y2_i.madd(w2_r, y2_r * w2_i).store_slice_at(c2_i);

        let y1_r = t1_r + t3_i;
        let y1_i = t1_i - t3_r;
        let w1_r = F::Vec::load_slice(simd, w1_rs);
        let w1_i = F::Vec::load_slice(simd, w1_is);
        y1_i.nmadd(w1_i, y1_r * w1_r).store_slice_at(c1_r);
        y1_i.madd(w1_r, y1_r * w1_i).store_slice_at(c1_i);

        let y3_r = t1_r - t3_i;
        let y3_i = t1_i + t3_r;
        let w3_r = F::Vec::load_slice(simd, w3_rs);
        let w3_i = F::Vec::load_slice(simd, w3_is);
        y3_i.nmadd(w3_i, y3_r * w3_r).store_slice_at(c3_r);
        y3_i.madd(w3_r, y3_r * w3_i).store_slice_at(c3_i);
    }
}

/// Depth-first macro Cooley-Tukey DIF traversal (keeps descendants cache-resident).
pub(crate) fn radix4_dif_aosoa_depth_first<S: Simd, F: FloatSimd<S>>(
    simd: S,
    workspace: &mut [F],
    n: usize,
    width: usize,
    w: &[F],
    stages: &[MacroTwiddleStage],
) {
    let sub_n = width << 2;
    if stages.len() == 1 {
        let mut block = 0usize;
        while block < n {
            radix4_dif_aosoa_block(simd, &mut workspace[(block << 1)..], width, w);
            block += sub_n;
        }
        return;
    }

    let next_width = width >> 2;
    let next_w = &w[stages[0].w_stride..];
    let mut block = 0usize;
    while block < n {
        let block_ws = &mut workspace[(block << 1)..((block + sub_n) << 1)];
        radix4_dif_aosoa_block(simd, block_ws, width, w);
        radix4_dif_aosoa_depth_first(simd, block_ws, sub_n, next_width, next_w, &stages[1..]);
        block += sub_n;
    }
}

/// Shared radix-16 butterfly (`R16 = 4x4` from build.rs FFTL.jl symbolic IR) +
/// 128-bit AoSoA scatter (`32 * lanes` output block = `lanes` 16-pt DFT blocks).
#[inline(always)]
fn radix16_butterfly_store_aosoa<S: Simd, F: FloatSimd<S>>(
    simd: S,
    x: [(F::Vec, F::Vec); 16],
    out_blk: &mut [F],
) {
    let lanes = F::LANES;
    let y = crate::kernels::codelets::radix16_butterfly_fwd_symbolic::<S, F, F::Vec>(simd, x);

    if lanes == 4 {
        // 4 DFT blocks of 32 scalars (4 AoSoA pairs of 8 scalars each).
        let (b0, rest) = out_blk.split_at_mut(32);
        let (b1, rest) = rest.split_at_mut(32);
        let (b2, b3) = rest.split_at_mut(32);

        let mut g = 0usize;
        while g < 4 {
            let base = g * 4;
            let off = g * 8;
            let (r0, r1, r2, r3) =
                F::Vec::transpose_4x4(simd, y[base].0, y[base + 1].0, y[base + 2].0, y[base + 3].0);
            let (i0, i1, i2, i3) =
                F::Vec::transpose_4x4(simd, y[base].1, y[base + 1].1, y[base + 2].1, y[base + 3].1);
            r0.store_slice_at(&mut b0[off..off + 4]);
            i0.store_slice_at(&mut b0[off + 4..off + 8]);
            r1.store_slice_at(&mut b1[off..off + 4]);
            i1.store_slice_at(&mut b1[off + 4..off + 8]);
            r2.store_slice_at(&mut b2[off..off + 4]);
            i2.store_slice_at(&mut b2[off + 4..off + 8]);
            r3.store_slice_at(&mut b3[off..off + 4]);
            i3.store_slice_at(&mut b3[off + 4..off + 8]);
            g += 1;
        }
    } else {
        // lanes == 2 (f64): 2 DFT blocks of 32 scalars (8 AoSoA pairs of 4 scalars each).
        let (b0, b1) = out_blk.split_at_mut(32);
        let mut g = 0usize;
        while g < 8 {
            let base = g * 2;
            let off = g * 4;
            let r0 = y[base].0.interleave_low(y[base + 1].0);
            let r1 = y[base].0.interleave_high(y[base + 1].0);
            let i0 = y[base].1.interleave_low(y[base + 1].1);
            let i1 = y[base].1.interleave_high(y[base + 1].1);
            r0.store_slice_at(&mut b0[off..off + 2]);
            i0.store_slice_at(&mut b0[off + 2..off + 4]);
            r1.store_slice_at(&mut b1[off..off + 2]);
            i1.store_slice_at(&mut b1[off + 2..off + 4]);
            g += 1;
        }
    }
}

/// Stockham DIT radix-16 first pass (AoSoA -> AoSoA, forward, `n >= 64`).
#[inline(never)]
pub(crate) fn radix16_first_pass_aosoa<S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_aosoa: &[F],
    out_aosoa: &mut [F],
    n: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = F::LANES;
            let step = n >> 3; // n/16 complex = n/8 scalars
            let pair = lanes << 1;
            let out_step = lanes << 5; // 32 * lanes scalars

            let (s0, rest) = in_aosoa[..n << 1].split_at(step);
            let (s1, rest) = rest.split_at(step);
            let (s2, rest) = rest.split_at(step);
            let (s3, rest) = rest.split_at(step);
            let (s4, rest) = rest.split_at(step);
            let (s5, rest) = rest.split_at(step);
            let (s6, rest) = rest.split_at(step);
            let (s7, rest) = rest.split_at(step);
            let (s8, rest) = rest.split_at(step);
            let (s9, rest) = rest.split_at(step);
            let (s10, rest) = rest.split_at(step);
            let (s11, rest) = rest.split_at(step);
            let (s12, rest) = rest.split_at(step);
            let (s13, rest) = rest.split_at(step);
            let (s14, s15) = rest.split_at(step);
            let s15 = &s15[..step];

            #[inline(always)]
            fn load_aosoa<S: Simd, F: FloatSimd<S>>(simd: S, s: &[F]) -> (F::Vec, F::Vec) {
                let (rs, is) = s.split_at(F::LANES);
                (F::Vec::load_slice(simd, rs), F::Vec::load_slice(simd, is))
            }

            let mut off = 0usize;
            for out_blk in out_aosoa[..n << 1].chunks_exact_mut(out_step) {
                let end = off + pair;
                if end <= step {
                    let x = [
                        load_aosoa::<S, F>(simd, &s0[off..end]),
                        load_aosoa::<S, F>(simd, &s1[off..end]),
                        load_aosoa::<S, F>(simd, &s2[off..end]),
                        load_aosoa::<S, F>(simd, &s3[off..end]),
                        load_aosoa::<S, F>(simd, &s4[off..end]),
                        load_aosoa::<S, F>(simd, &s5[off..end]),
                        load_aosoa::<S, F>(simd, &s6[off..end]),
                        load_aosoa::<S, F>(simd, &s7[off..end]),
                        load_aosoa::<S, F>(simd, &s8[off..end]),
                        load_aosoa::<S, F>(simd, &s9[off..end]),
                        load_aosoa::<S, F>(simd, &s10[off..end]),
                        load_aosoa::<S, F>(simd, &s11[off..end]),
                        load_aosoa::<S, F>(simd, &s12[off..end]),
                        load_aosoa::<S, F>(simd, &s13[off..end]),
                        load_aosoa::<S, F>(simd, &s14[off..end]),
                        load_aosoa::<S, F>(simd, &s15[off..end]),
                    ];
                    radix16_butterfly_store_aosoa::<S, F>(simd, x, out_blk);
                }
                off = end;
            }
        },
    )
}

#[inline(never)]
fn radix16_first_aos<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_aos: &[crate::types::Complex<F>],
    out_aosoa: &mut [F],
    n: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = F::LANES;
            let step = n >> 4; // n/16 complex samples
            let out_step = lanes << 5;

            let (s0, rest) = in_aos[..n].split_at(step);
            let (s1, rest) = rest.split_at(step);
            let (s2, rest) = rest.split_at(step);
            let (s3, rest) = rest.split_at(step);
            let (s4, rest) = rest.split_at(step);
            let (s5, rest) = rest.split_at(step);
            let (s6, rest) = rest.split_at(step);
            let (s7, rest) = rest.split_at(step);
            let (s8, rest) = rest.split_at(step);
            let (s9, rest) = rest.split_at(step);
            let (s10, rest) = rest.split_at(step);
            let (s11, rest) = rest.split_at(step);
            let (s12, rest) = rest.split_at(step);
            let (s13, rest) = rest.split_at(step);
            let (s14, s15) = rest.split_at(step);
            let s15 = &s15[..step];

            let mut off = 0usize;
            for out_blk in out_aosoa[..n << 1].chunks_exact_mut(out_step) {
                let end = off + lanes;
                if end <= step {
                    let x = [
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s0[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s1[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s2[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s3[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s4[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s5[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s6[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s7[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s8[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s9[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s10[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s11[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s12[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s13[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s14[off..end]),
                        F::Vec::load_aos_slice::<IS_FORWARD>(simd, &s15[off..end]),
                    ];
                    radix16_butterfly_store_aosoa::<S, F>(simd, x, out_blk);
                }
                off = end;
            }
        },
    )
}

#[inline(never)]
fn radix16_first_interleaved<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_interleaved: &[F],
    out_aosoa: &mut [F],
    n: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = F::LANES;
            let step = n >> 3;
            let pair = lanes << 1;
            let out_step = lanes << 5;

            let (s0, rest) = in_interleaved[..n << 1].split_at(step);
            let (s1, rest) = rest.split_at(step);
            let (s2, rest) = rest.split_at(step);
            let (s3, rest) = rest.split_at(step);
            let (s4, rest) = rest.split_at(step);
            let (s5, rest) = rest.split_at(step);
            let (s6, rest) = rest.split_at(step);
            let (s7, rest) = rest.split_at(step);
            let (s8, rest) = rest.split_at(step);
            let (s9, rest) = rest.split_at(step);
            let (s10, rest) = rest.split_at(step);
            let (s11, rest) = rest.split_at(step);
            let (s12, rest) = rest.split_at(step);
            let (s13, rest) = rest.split_at(step);
            let (s14, s15) = rest.split_at(step);
            let s15 = &s15[..step];

            let mut off = 0usize;
            for out_blk in out_aosoa[..n << 1].chunks_exact_mut(out_step) {
                let end = off + pair;
                if end <= step {
                    let x = [
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s0[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s1[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s2[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s3[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s4[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s5[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s6[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s7[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s8[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s9[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s10[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s11[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s12[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s13[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s14[off..end]),
                        F::Vec::load_interleaved_slice::<IS_FORWARD>(simd, &s15[off..end]),
                    ];
                    radix16_butterfly_store_aosoa::<S, F>(simd, x, out_blk);
                }
                off = end;
            }
        },
    )
}

#[inline(never)]
fn radix16_first_soa<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    re: &[F],
    im: &[F],
    out_aosoa: &mut [F],
    n: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = F::LANES;
            let step = n >> 4;
            let out_step = lanes << 5;

            let (r0, rest) = re[..n].split_at(step);
            let (r1, rest) = rest.split_at(step);
            let (r2, rest) = rest.split_at(step);
            let (r3, rest) = rest.split_at(step);
            let (r4, rest) = rest.split_at(step);
            let (r5, rest) = rest.split_at(step);
            let (r6, rest) = rest.split_at(step);
            let (r7, rest) = rest.split_at(step);
            let (r8, rest) = rest.split_at(step);
            let (r9, rest) = rest.split_at(step);
            let (r10, rest) = rest.split_at(step);
            let (r11, rest) = rest.split_at(step);
            let (r12, rest) = rest.split_at(step);
            let (r13, rest) = rest.split_at(step);
            let (r14, r15) = rest.split_at(step);
            let r15 = &r15[..step];

            let (i0, rest) = im[..n].split_at(step);
            let (i1, rest) = rest.split_at(step);
            let (i2, rest) = rest.split_at(step);
            let (i3, rest) = rest.split_at(step);
            let (i4, rest) = rest.split_at(step);
            let (i5, rest) = rest.split_at(step);
            let (i6, rest) = rest.split_at(step);
            let (i7, rest) = rest.split_at(step);
            let (i8, rest) = rest.split_at(step);
            let (i9, rest) = rest.split_at(step);
            let (i10, rest) = rest.split_at(step);
            let (i11, rest) = rest.split_at(step);
            let (i12, rest) = rest.split_at(step);
            let (i13, rest) = rest.split_at(step);
            let (i14, i15) = rest.split_at(step);
            let i15 = &i15[..step];

            #[inline(always)]
            fn load_soa<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
                simd: S,
                rs: &[F],
                is: &[F],
            ) -> (F::Vec, F::Vec) {
                let rv = F::Vec::load_slice(simd, rs);
                let iv = F::Vec::load_slice(simd, is);
                if IS_FORWARD { (rv, iv) } else { (iv, rv) }
            }

            let mut off = 0usize;
            for out_blk in out_aosoa[..n << 1].chunks_exact_mut(out_step) {
                let end = off + lanes;
                if end <= step {
                    let x = [
                        load_soa::<IS_FORWARD, S, F>(simd, &r0[off..end], &i0[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r1[off..end], &i1[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r2[off..end], &i2[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r3[off..end], &i3[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r4[off..end], &i4[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r5[off..end], &i5[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r6[off..end], &i6[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r7[off..end], &i7[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r8[off..end], &i8[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r9[off..end], &i9[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r10[off..end], &i10[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r11[off..end], &i11[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r12[off..end], &i12[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r13[off..end], &i13[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r14[off..end], &i14[off..end]),
                        load_soa::<IS_FORWARD, S, F>(simd, &r15[off..end], &i15[off..end]),
                    ];
                    radix16_butterfly_store_aosoa::<S, F>(simd, x, out_blk);
                }
                off = end;
            }
        },
    )
}

/// Stockham DIT radix-16 first pass (AoS/Interleaved/SoA -> AoSoA, `n >= 64`).
#[inline(always)]
pub(crate) fn radix16_first_pass_fused_aosoa<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_aosoa: &mut [F],
    n: usize,
) {
    match input {
        ComplexIn::AoS(s) => radix16_first_aos::<IS_FORWARD, S, F>(simd, s, out_aosoa, n),
        ComplexIn::Interleaved(s) => {
            radix16_first_interleaved::<IS_FORWARD, S, F>(simd, s, out_aosoa, n)
        }
        ComplexIn::SoA(re, im) => radix16_first_soa::<IS_FORWARD, S, F>(simd, re, im, out_aosoa, n),
    }
}
