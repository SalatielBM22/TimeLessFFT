// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::kernels::split::{parts, parts_mut};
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

    // Total splits (#63): inlined into dynamic stage loops, so these run on a loop cycle.
    let (Some([q0, q1, q2, q3]), Some(out_slice), Some(w_slice)) = (
        parts::<4, _>(in_aosoa, half_n),
        out_aosoa.get_mut(..n << 1),
        w.get(..(width / lanes) * w_step),
    ) else {
        return;
    };
    let dw = double_width.max(1);

    for ((((b0, b1), b2), b3), out_blk) in q0
        .chunks_exact(dw)
        .zip(q1.chunks_exact(dw))
        .zip(q2.chunks_exact(dw))
        .zip(q3.chunks_exact(dw))
        .zip(out_slice.chunks_exact_mut(oct_width.max(1)))
    {
        let Some([o0, o1, o2, o3]) = parts_mut::<4, _>(out_blk, double_width) else {
            return;
        };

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
    // Total splits (#63): inlined into dynamic stage loops, so these run on a loop cycle.
    let (Some([q0, q1, q2, q3]), Some(out_slice), Some(w)) = (
        parts::<4, _>(in_aosoa, half_n),
        out_aosoa.get_mut(..n << 1),
        w.get(..24),
    ) else {
        return;
    };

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
