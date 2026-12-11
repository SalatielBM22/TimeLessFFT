// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

#![allow(
    unknown_lints,
    clippy::chunks_exact_to_as_chunks,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::needless_range_loop
)]

//! 256-bit Stockham DIT AoSoA engine (`f32x8` with `W = 8` and `f64x4` with `W = 4`)
//! for x86-64 AVX2+FMA and AVX-512 backends via `fearless_simd`.
//!
//! Reuses the build-time `FFTL.jl` pending-phase symbolic `R8` and `R16` butterflies
//! (`crate::codelets`) with zero `unsafe` and zero inner-loop bounds checks.

use fearless_simd::Simd;

use crate::plan::{CfftState, StageType};
use crate::simd::SimdVec;
use crate::types::{Complex, ComplexIn, ComplexOut, Float};

#[inline(always)]
fn store_r8_block_256<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    y: [(V, V); 8],
    out_blk: &mut [F],
) {
    let lanes = V::LANES;
    if lanes == 8 {
        let mut yr = [
            y[0].0, y[1].0, y[2].0, y[3].0, y[4].0, y[5].0, y[6].0, y[7].0,
        ];
        let mut yi = [
            y[0].1, y[1].1, y[2].1, y[3].1, y[4].1, y[5].1, y[6].1, y[7].1,
        ];
        V::transpose_square(simd, &mut yr);
        V::transpose_square(simd, &mut yi);
        for (l, dst) in out_blk.chunks_exact_mut(16).enumerate() {
            let (dr, di) = dst.split_at_mut(8);
            yr[l].store_slice_at(dr);
            yi[l].store_slice_at(di);
        }
    } else {
        // lanes == 4 (f64x4): 4 DFT blocks of 16 scalars (2 AoSoA-4 pairs each).
        let (r0, r1, r2, r3) = V::transpose_4x4(simd, y[0].0, y[1].0, y[2].0, y[3].0);
        let (r4, r5, r6, r7) = V::transpose_4x4(simd, y[4].0, y[5].0, y[6].0, y[7].0);
        let (i0, i1, i2, i3) = V::transpose_4x4(simd, y[0].1, y[1].1, y[2].1, y[3].1);
        let (i4, i5, i6, i7) = V::transpose_4x4(simd, y[4].1, y[5].1, y[6].1, y[7].1);
        let lo = [(r0, i0), (r1, i1), (r2, i2), (r3, i3)];
        let hi = [(r4, i4), (r5, i5), (r6, i6), (r7, i7)];
        for (l, dst) in out_blk.chunks_exact_mut(16).enumerate() {
            let (p0, p1) = dst.split_at_mut(8);
            let (p0r, p0i) = p0.split_at_mut(4);
            lo[l].0.store_slice_at(p0r);
            lo[l].1.store_slice_at(p0i);
            let (p1r, p1i) = p1.split_at_mut(4);
            hi[l].0.store_slice_at(p1r);
            hi[l].1.store_slice_at(p1i);
        }
    }
}

#[inline(always)]
fn store_pair_256<S: Simd, F: Float, V: SimdVec<S, F>>(yi: (V, V), dst: &mut [F]) {
    let (dr, di) = dst.split_at_mut(V::LANES);
    yi.0.store_slice_at(dr);
    yi.1.store_slice_at(di);
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn radix4_first_256<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_aosoa: &mut [F],
    n: usize,
) {
    let lanes = V::LANES;
    debug_assert_eq!(lanes, 4);
    let q = n >> 2;
    let out_step = lanes << 3;
    let mut idx = 0usize;
    for out_blk in out_aosoa[..n << 1].chunks_exact_mut(out_step) {
        let (x0_r, x0_i) = V::load_complex::<IS_FORWARD>(simd, input, idx);
        let (x1_r, x1_i) = V::load_complex::<IS_FORWARD>(simd, input, q + idx);
        let (x2_r, x2_i) = V::load_complex::<IS_FORWARD>(simd, input, 2 * q + idx);
        let (x3_r, x3_i) = V::load_complex::<IS_FORWARD>(simd, input, 3 * q + idx);

        let (a0_r, a0_i) = (x0_r + x2_r, x0_i + x2_i);
        let (a1_r, a1_i) = (x0_r - x2_r, x0_i - x2_i);
        let (a2_r, a2_i) = (x1_r + x3_r, x1_i + x3_i);
        let (a3_r, a3_i) = (x1_r - x3_r, x1_i - x3_i);

        let (y0_r, y0_i) = (a0_r + a2_r, a0_i + a2_i);
        let (y1_r, y1_i) = (a1_r + a3_i, a1_i - a3_r);
        let (y2_r, y2_i) = (a0_r - a2_r, a0_i - a2_i);
        let (y3_r, y3_i) = (a1_r - a3_i, a1_i + a3_r);

        let (r0, r1, r2, r3) = V::transpose_4x4(simd, y0_r, y1_r, y2_r, y3_r);
        let (i0, i1, i2, i3) = V::transpose_4x4(simd, y0_i, y1_i, y2_i, y3_i);
        let pairs = [(r0, i0), (r1, i1), (r2, i2), (r3, i3)];
        for (l, dst) in out_blk.chunks_exact_mut(8).enumerate() {
            let (dr, di) = dst.split_at_mut(4);
            pairs[l].0.store_slice_at(dr);
            pairs[l].1.store_slice_at(di);
        }
        idx += lanes;
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn radix8_first_256<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_aosoa: &mut [F],
    n: usize,
) {
    let lanes = V::LANES;
    let oct = n >> 3;
    let out_step = lanes << 4;
    let mut idx = 0usize;
    for out_blk in out_aosoa[..n << 1].chunks_exact_mut(out_step) {
        let x = [
            V::load_complex::<IS_FORWARD>(simd, input, idx),
            V::load_complex::<IS_FORWARD>(simd, input, oct + idx),
            V::load_complex::<IS_FORWARD>(simd, input, 2 * oct + idx),
            V::load_complex::<IS_FORWARD>(simd, input, 3 * oct + idx),
            V::load_complex::<IS_FORWARD>(simd, input, 4 * oct + idx),
            V::load_complex::<IS_FORWARD>(simd, input, 5 * oct + idx),
            V::load_complex::<IS_FORWARD>(simd, input, 6 * oct + idx),
            V::load_complex::<IS_FORWARD>(simd, input, 7 * oct + idx),
        ];
        let y = crate::kernels::codelets::radix8_butterfly_fwd_symbolic::<S, F, V>(simd, x);
        store_r8_block_256::<S, F, V>(simd, y, out_blk);
        idx += lanes;
    }
}

#[inline(always)]
fn cmul_load_256<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    c: &[F],
    wr_s: &[F],
    wi_s: &[F],
) -> (V, V) {
    let (rs, is) = c.split_at(V::LANES);
    let r = V::load_slice(simd, rs);
    let i = V::load_slice(simd, is);
    let wr = V::load_slice(simd, wr_s);
    let wi = V::load_slice(simd, wi_s);
    (i.nmadd(wi, r * wr), i.madd(wr, r * wi))
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn r8_tw_bfly_256_streaming<S: Simd, F: Float, V: SimdVec<S, F>>(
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
    mut emit: impl FnMut(usize, V, V),
) {
    let lanes = V::LANES;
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

    // Even R4 sub-butterfly (c0, c2, c4, c6) with JIT twiddle loads.
    let (r0_s, i0_s) = c0.split_at(lanes);
    let (x0_r, x0_i) = (V::load_slice(simd, r0_s), V::load_slice(simd, i0_s));
    let (x4_r, x4_i) = cmul_load_256::<S, F, V>(simd, c4, w4_r, w4_i);
    let (a0_r, a0_i) = (x0_r + x4_r, x0_i + x4_i);
    let (a1_r, a1_i) = (x0_r - x4_r, x0_i - x4_i);

    let (x2_r, x2_i) = cmul_load_256::<S, F, V>(simd, c2, w2_r, w2_i);
    let (x6_r, x6_i) = cmul_load_256::<S, F, V>(simd, c6, w6_r, w6_i);
    let (a2_r, a2_i) = (x2_r + x6_r, x2_i + x6_i);
    let (a3_r, a3_i) = (x2_r - x6_r, x2_i - x6_i);

    let (e0_r, e0_i) = (a0_r + a2_r, a0_i + a2_i);
    let (e2_r, e2_i) = (a0_r - a2_r, a0_i - a2_i);
    let (e1_r, e1_i) = (a1_r + a3_i, a1_i - a3_r);
    let (e3_r, e3_i) = (a1_r - a3_i, a1_i + a3_r);

    // Odd R4 sub-butterfly (c1, c3, c5, c7) with JIT twiddle loads.
    let (x1_r, x1_i) = cmul_load_256::<S, F, V>(simd, c1, w1_r, w1_i);
    let (x5_r, x5_i) = cmul_load_256::<S, F, V>(simd, c5, w5_r, w5_i);
    let (b0_r, b0_i) = (x1_r + x5_r, x1_i + x5_i);
    let (b1_r, b1_i) = (x1_r - x5_r, x1_i - x5_i);

    let (x3_r, x3_i) = cmul_load_256::<S, F, V>(simd, c3, w3_r, w3_i);
    let (x7_r, x7_i) = cmul_load_256::<S, F, V>(simd, c7, w7_r, w7_i);
    let (b2_r, b2_i) = (x3_r + x7_r, x3_i + x7_i);
    let (b3_r, b3_i) = (x3_r - x7_r, x3_i - x7_i);

    // Stream even-index outputs (0, 4, 2, 6) immediately to shorten live ranges.
    let (o0_r, o0_i) = (b0_r + b2_r, b0_i + b2_i);
    emit(0, e0_r + o0_r, e0_i + o0_i);
    emit(4, e0_r - o0_r, e0_i - o0_i);

    let (o2_r, o2_i) = (b0_r - b2_r, b0_i - b2_i);
    emit(2, e2_r + o2_i, e2_i - o2_r);
    emit(6, e2_r - o2_i, e2_i + o2_r);

    // Stream odd-index outputs (1, 5, 3, 7) with W_8 = INV_SQRT2 * (1 - i).
    let sq = V::splat(simd, F::INV_SQRT2);
    let (o1_r, o1_i) = (b1_r + b3_i, b1_i - b3_r);
    let t1_r = (o1_r + o1_i) * sq;
    let t1_i = (o1_i - o1_r) * sq;
    emit(1, e1_r + t1_r, e1_i + t1_i);
    emit(5, e1_r - t1_r, e1_i - t1_i);

    let (o3_r, o3_i) = (b1_r - b3_i, b1_i + b3_r);
    let u3_r = (o3_r - o3_i) * sq;
    let u3_i = (o3_r + o3_i) * sq;
    emit(3, e3_r - u3_r, e3_i - u3_i);
    emit(7, e3_r + u3_r, e3_i + u3_i);
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn radix8_stage_256<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_aosoa: &[F],
    out_aosoa: &mut [F],
    n: usize,
    width: usize,
    w: &[F],
) {
    let lanes = V::LANES;
    let oct_n = n >> 2;
    let double_width = width << 1;
    let out_blk_len = width << 4;
    let pair = lanes << 1;
    let w_step = lanes * 14;

    let (q0, rest) = in_aosoa[..n << 1].split_at(oct_n);
    let (q1, rest) = rest.split_at(oct_n);
    let (q2, rest) = rest.split_at(oct_n);
    let (q3, rest) = rest.split_at(oct_n);
    let (q4, rest) = rest.split_at(oct_n);
    let (q5, rest) = rest.split_at(oct_n);
    let (q6, q7) = rest.split_at(oct_n);
    let w_slice = &w[..(width / lanes) * w_step];

    for ((((((((b0, b1), b2), b3), b4), b5), b6), b7), out_blk) in q0
        .chunks_exact(double_width)
        .zip(q1.chunks_exact(double_width))
        .zip(q2.chunks_exact(double_width))
        .zip(q3.chunks_exact(double_width))
        .zip(q4.chunks_exact(double_width))
        .zip(q5.chunks_exact(double_width))
        .zip(q6.chunks_exact(double_width))
        .zip(q7.chunks_exact(double_width))
        .zip(out_aosoa[..n << 1].chunks_exact_mut(out_blk_len))
    {
        let (o0, rest) = out_blk.split_at_mut(double_width);
        let (o1, rest) = rest.split_at_mut(double_width);
        let (o2, rest) = rest.split_at_mut(double_width);
        let (o3, rest) = rest.split_at_mut(double_width);
        let (o4, rest) = rest.split_at_mut(double_width);
        let (o5, rest) = rest.split_at_mut(double_width);
        let (o6, o7) = rest.split_at_mut(double_width);

        let mut b0_it = b0.chunks_exact(pair);
        let mut b1_it = b1.chunks_exact(pair);
        let mut b2_it = b2.chunks_exact(pair);
        let mut b3_it = b3.chunks_exact(pair);
        let mut b4_it = b4.chunks_exact(pair);
        let mut b5_it = b5.chunks_exact(pair);
        let mut b6_it = b6.chunks_exact(pair);
        let mut b7_it = b7.chunks_exact(pair);
        let mut o0_it = o0.chunks_exact_mut(pair);
        let mut o1_it = o1.chunks_exact_mut(pair);
        let mut o2_it = o2.chunks_exact_mut(pair);
        let mut o3_it = o3.chunks_exact_mut(pair);
        let mut o4_it = o4.chunks_exact_mut(pair);
        let mut o5_it = o5.chunks_exact_mut(pair);
        let mut o6_it = o6.chunks_exact_mut(pair);
        let mut o7_it = o7.chunks_exact_mut(pair);

        for wb in w_slice.chunks_exact(w_step) {
            let (
                Some(c0),
                Some(c1),
                Some(c2),
                Some(c3),
                Some(c4),
                Some(c5),
                Some(c6),
                Some(c7),
                Some(d0),
                Some(d1),
                Some(d2),
                Some(d3),
                Some(d4),
                Some(d5),
                Some(d6),
                Some(d7),
            ) = (
                b0_it.next(),
                b1_it.next(),
                b2_it.next(),
                b3_it.next(),
                b4_it.next(),
                b5_it.next(),
                b6_it.next(),
                b7_it.next(),
                o0_it.next(),
                o1_it.next(),
                o2_it.next(),
                o3_it.next(),
                o4_it.next(),
                o5_it.next(),
                o6_it.next(),
                o7_it.next(),
            )
            else {
                break;
            };
            r8_tw_bfly_256_streaming::<S, F, V>(
                simd,
                c0,
                c1,
                c2,
                c3,
                c4,
                c5,
                c6,
                c7,
                wb,
                #[inline(always)]
                |m, yr, yi| match m {
                    0 => store_pair_256::<S, F, V>((yr, yi), d0),
                    1 => store_pair_256::<S, F, V>((yr, yi), d1),
                    2 => store_pair_256::<S, F, V>((yr, yi), d2),
                    3 => store_pair_256::<S, F, V>((yr, yi), d3),
                    4 => store_pair_256::<S, F, V>((yr, yi), d4),
                    5 => store_pair_256::<S, F, V>((yr, yi), d5),
                    6 => store_pair_256::<S, F, V>((yr, yi), d6),
                    _ => store_pair_256::<S, F, V>((yr, yi), d7),
                },
            );
        }
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn radix4_stage_256<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_aosoa: &[F],
    out_aosoa: &mut [F],
    n: usize,
    width: usize,
    w: &[F],
) {
    let lanes = V::LANES;
    let half_n = n >> 1;
    let double_width = width << 1;
    let oct_width = width << 3;
    let pair = lanes << 1;
    let w_step = lanes * 6;

    let (q0, rest) = in_aosoa[..n << 1].split_at(half_n);
    let (q1, rest) = rest.split_at(half_n);
    let (q2, q3) = rest.split_at(half_n);
    let w_slice = &w[..(width / lanes) * w_step];

    for ((((b0, b1), b2), b3), out_blk) in q0
        .chunks_exact(double_width)
        .zip(q1.chunks_exact(double_width))
        .zip(q2.chunks_exact(double_width))
        .zip(q3.chunks_exact(double_width))
        .zip(out_aosoa[..n << 1].chunks_exact_mut(oct_width))
    {
        let (o0, rest) = out_blk.split_at_mut(double_width);
        let (o1, rest) = rest.split_at_mut(double_width);
        let (o2, o3) = rest.split_at_mut(double_width);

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
            let (w1_r, rest) = wb.split_at(lanes);
            let (w1_i, rest) = rest.split_at(lanes);
            let (w2_r, rest) = rest.split_at(lanes);
            let (w2_i, rest) = rest.split_at(lanes);
            let (w3_r, w3_i) = rest.split_at(lanes);

            let (r0_s, i0_s) = c0.split_at(lanes);
            let r0 = V::load_slice(simd, r0_s);
            let i0 = V::load_slice(simd, i0_s);
            let (t1_r, t1_i) = cmul_load_256::<S, F, V>(simd, c1, w1_r, w1_i);
            let (t2_r, t2_i) = cmul_load_256::<S, F, V>(simd, c2, w2_r, w2_i);
            let (t3_r, t3_i) = cmul_load_256::<S, F, V>(simd, c3, w3_r, w3_i);

            let s0_r = r0 + t2_r;
            let s0_i = i0 + t2_i;
            let s1_r = r0 - t2_r;
            let s1_i = i0 - t2_i;
            let s2_r = t1_r + t3_r;
            let s2_i = t1_i + t3_i;
            let s3_r = t1_r - t3_r;
            let s3_i = t1_i - t3_i;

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
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
pub(crate) fn radix8_last_256<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_aosoa: &[F],
    output: &mut ComplexOut<'_, F>,
    n: usize,
    w: &[F],
) {
    let lanes = V::LANES;
    let oct_c = n >> 3;
    let oct_s = n >> 2;
    let pair = lanes << 1;
    let w_step = lanes * 14;

    let (q0, rest) = in_aosoa[..n << 1].split_at(oct_s);
    let (q1, rest) = rest.split_at(oct_s);
    let (q2, rest) = rest.split_at(oct_s);
    let (q3, rest) = rest.split_at(oct_s);
    let (q4, rest) = rest.split_at(oct_s);
    let (q5, rest) = rest.split_at(oct_s);
    let (q6, q7) = rest.split_at(oct_s);
    let w_slice = &w[..(oct_c / lanes) * w_step];

    let mut idx = 0usize;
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
        r8_tw_bfly_256_streaming::<S, F, V>(
            simd,
            c0,
            c1,
            c2,
            c3,
            c4,
            c5,
            c6,
            c7,
            wb,
            #[inline(always)]
            |m, yr, yi| {
                V::store_complex::<IS_FORWARD>(simd, output, m * oct_c + idx, yr, yi);
            },
        );
        idx += lanes;
    }
}

#[inline(always)]
pub(crate) fn radix4_last_256<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_aosoa: &[F],
    output: &mut ComplexOut<'_, F>,
    n: usize,
    w: &[F],
) {
    let lanes = V::LANES;
    let q_c = n >> 2;
    let half_n = n >> 1;
    let pair = lanes << 1;
    let w_step = lanes * 6;

    let (q0, rest) = in_aosoa[..n << 1].split_at(half_n);
    let (q1, rest) = rest.split_at(half_n);
    let (q2, q3) = rest.split_at(half_n);
    let w_slice = &w[..(q_c / lanes) * w_step];

    let mut idx = 0usize;
    for ((((c0, c1), c2), c3), wb) in q0
        .chunks_exact(pair)
        .zip(q1.chunks_exact(pair))
        .zip(q2.chunks_exact(pair))
        .zip(q3.chunks_exact(pair))
        .zip(w_slice.chunks_exact(w_step))
    {
        let (w1_r, rest) = wb.split_at(lanes);
        let (w1_i, rest) = rest.split_at(lanes);
        let (w2_r, rest) = rest.split_at(lanes);
        let (w2_i, rest) = rest.split_at(lanes);
        let (w3_r, w3_i) = rest.split_at(lanes);

        let (r0_s, i0_s) = c0.split_at(lanes);
        let r0 = V::load_slice(simd, r0_s);
        let i0 = V::load_slice(simd, i0_s);
        let (t1_r, t1_i) = cmul_load_256::<S, F, V>(simd, c1, w1_r, w1_i);
        let (t2_r, t2_i) = cmul_load_256::<S, F, V>(simd, c2, w2_r, w2_i);
        let (t3_r, t3_i) = cmul_load_256::<S, F, V>(simd, c3, w3_r, w3_i);

        let s0_r = r0 + t2_r;
        let s0_i = i0 + t2_i;
        let s1_r = r0 - t2_r;
        let s1_i = i0 - t2_i;
        let s2_r = t1_r + t3_r;
        let s2_i = t1_i + t3_i;
        let s3_r = t1_r - t3_r;
        let s3_i = t1_i - t3_i;

        V::store_complex::<IS_FORWARD>(simd, output, idx, s0_r + s2_r, s0_i + s2_i);
        V::store_complex::<IS_FORWARD>(simd, output, q_c + idx, s1_r + s3_i, s1_i - s3_r);
        V::store_complex::<IS_FORWARD>(simd, output, 2 * q_c + idx, s0_r - s2_r, s0_i - s2_i);
        V::store_complex::<IS_FORWARD>(simd, output, 3 * q_c + idx, s1_r - s3_i, s1_i + s3_r);
        idx += lanes;
    }
}

/// Execute a 256-bit Stockham DIT CFFT (`order >= 6`) on AVX2 / AVX-512.
#[inline(never)]
pub(crate) fn execute_stockham_cfft_256<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    state: &mut CfftState<F>,
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let n = 1usize << state.micro_order;
            let two_stride = 2 * state.micro_stride;
            let (buf0, buf1) = state.workspace.split_at_mut(two_stride);
            let stages = &state.micro_stages;
            let w = &state.micro_w;
            let w_strides = &state.micro_w_strides;

            let mut width = match stages[0] {
                StageType::Radix4FirstPass if V::LANES == 4 => {
                    radix4_first_256::<IS_FORWARD, S, F, V>(simd, input, buf1, n);
                    4usize
                }
                _ => {
                    radix8_first_256::<IS_FORWARD, S, F, V>(simd, input, buf1, n);
                    8usize
                }
            };
            let mut w_off = 0usize;
            let mut in_is_buf0 = false;

            for i in 1..(stages.len() - 1) {
                if in_is_buf0 {
                    radix4_stage_256::<S, F, V>(simd, buf0, buf1, n, width, &w[w_off..]);
                } else {
                    radix4_stage_256::<S, F, V>(simd, buf1, buf0, n, width, &w[w_off..]);
                }
                width <<= 2;
                w_off += w_strides[i];
                in_is_buf0 = !in_is_buf0;
            }

            let last = *stages.last().unwrap();
            match last {
                StageType::Radix8LastPass => {
                    if in_is_buf0 {
                        radix8_last_256::<IS_FORWARD, S, F, V>(simd, buf0, output, n, &w[w_off..]);
                    } else {
                        radix8_last_256::<IS_FORWARD, S, F, V>(simd, buf1, output, n, &w[w_off..]);
                    }
                }
                _ => {
                    if in_is_buf0 {
                        radix4_last_256::<IS_FORWARD, S, F, V>(simd, buf0, output, n, &w[w_off..]);
                    } else {
                        radix4_last_256::<IS_FORWARD, S, F, V>(simd, buf1, output, n, &w[w_off..]);
                    }
                }
            }
        },
    )
}

#[inline(always)]
fn rfft_unpack_tile_aos_256<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    re1: &[F],
    im1: &[F],
    re2: &[F],
    im2: &[F],
    w_tile: &[F],
    out_k: &mut [Complex<F>],
    out_m: &mut [Complex<F>],
) {
    let lanes = V::LANES;
    let pair = lanes << 1;
    for ((((((r1s, i1s), r2s), i2s), wb), dk), dm) in re1
        .chunks_exact(lanes)
        .zip(im1.chunks_exact(lanes))
        .zip(re2.chunks_exact(lanes).rev())
        .zip(im2.chunks_exact(lanes).rev())
        .zip(w_tile.chunks_exact(pair))
        .zip(out_k.chunks_exact_mut(lanes))
        .zip(out_m.chunks_exact_mut(lanes).rev())
    {
        let r1 = V::load_slice(simd, r1s);
        let i1 = V::load_slice(simd, i1s);
        let r2 = V::load_slice(simd, r2s).reverse(simd);
        let i2 = V::load_slice(simd, i2s).reverse(simd);
        let (wc_s, ws_s) = wb.split_at(lanes);
        let wc = V::load_slice(simd, wc_s);
        let ws = V::load_slice(simd, ws_s);
        let si = i1 + i2;
        let dr = r1 - r2;
        let xr_k = dr.nmadd(ws, si.madd(wc, r1));
        let xi_k = dr.nmadd(wc, si.nmadd(ws, i1));
        let xr_m = dr.madd(ws, si.nmadd(wc, r2));
        let xi_m = dr.nmadd(wc, si.nmadd(ws, i2));
        xr_k.store_aos_slice::<true>(xi_k, dk);
        xr_m.reverse(simd)
            .store_aos_slice::<true>(xi_m.reverse(simd), dm);
    }
}

#[inline(always)]
fn rfft_unpack_tile_aos_overlap_256<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    re1: &[F],
    im1: &[F],
    re2: &[F],
    im2: &[F],
    w_tile: &[F],
    out: &mut [Complex<F>],
    k_base: usize,
    m_base: usize,
    b: usize,
) {
    let lanes = V::LANES;
    let pair = lanes << 1;
    let out = &mut out[..=m_base + b];
    let mut u = 0usize;
    for ((((r1s, i1s), r2s), i2s), wb) in re1
        .chunks_exact(lanes)
        .zip(im1.chunks_exact(lanes))
        .zip(re2.chunks_exact(lanes).rev())
        .zip(im2.chunks_exact(lanes).rev())
        .zip(w_tile.chunks_exact(pair))
    {
        let r1 = V::load_slice(simd, r1s);
        let i1 = V::load_slice(simd, i1s);
        let r2 = V::load_slice(simd, r2s).reverse(simd);
        let i2 = V::load_slice(simd, i2s).reverse(simd);
        let (wc_s, ws_s) = wb.split_at(lanes);
        let wc = V::load_slice(simd, wc_s);
        let ws = V::load_slice(simd, ws_s);
        let si = i1 + i2;
        let dr = r1 - r2;
        let xr_k = dr.nmadd(ws, si.madd(wc, r1));
        let xi_k = dr.nmadd(wc, si.nmadd(ws, i1));
        let xr_m = dr.madd(ws, si.nmadd(wc, r2));
        let xi_m = dr.nmadd(wc, si.nmadd(ws, i2));
        let k_idx = k_base + u;
        let m_idx = m_base + b - lanes - u;
        xr_k.store_aos_slice::<true>(xi_k, &mut out[k_idx..k_idx + lanes]);
        xr_m.reverse(simd)
            .store_aos_slice::<true>(xi_m.reverse(simd), &mut out[m_idx..m_idx + lanes]);
        u += lanes;
    }
}

#[inline(always)]
fn rfft_unpack_scalar<F: Float>(
    r1: F,
    i1: F,
    r2: F,
    i2: F,
    wc: F,
    ws: F,
    output: &mut [Complex<F>],
    idx_k: usize,
    idx_m: usize,
) {
    let si = i1 + i2;
    let dr = r1 - r2;
    let xr_k = r1 + si * wc - dr * ws;
    let xi_k = i1 - si * ws - dr * wc;
    let xr_m = r2 - si * wc + dr * ws;
    let xi_m = i2 - si * ws - dr * wc;
    output[idx_k] = Complex::new(xr_k, xi_k);
    output[idx_m] = Complex::new(xr_m, xi_m);
}

#[inline(never)]
fn radix4_last_256_rfft_fused<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_aosoa: &[F],
    buf_re: &mut [F],
    buf_im: &mut [F],
    output: &mut [Complex<F>],
    n: usize,
    w: &[F],
    rfft_w: &[F],
    rfft_w_k0: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = V::LANES;
            let q_c = n >> 2;
            let half_n = n >> 1;
            let w_step = lanes * 6;

            // 4 SIMD chunks per tile -> 16 (f64x4) or 32 (f32x8) complex elems per quadrant (~1-2 KiB L1-hot).
            const CHUNKS: usize = 4;
            let b = CHUNKS * lanes;
            let r_stride = b + 1;
            let half_tiles = (q_c / b) >> 1;
            let num_chunks_q = q_c / lanes;

            let (q0, rest) = in_aosoa[..n << 1].split_at(half_n);
            let (q1, rest) = rest.split_at(half_n);
            let (q2, q3) = rest.split_at(half_n);

            let (l_re_all, rest_re) = buf_re.split_at_mut(4 * b);
            let r_re_all = &mut rest_re[..4 * r_stride];
            let (l_im_all, rest_im) = buf_im.split_at_mut(4 * b);
            let r_im_all = &mut rest_im[..4 * r_stride];

            let mut carry_re = [F::ZERO; 4];
            let mut carry_im = [F::ZERO; 4];
            let mut z0_r = F::ZERO;
            let mut z0_i = F::ZERO;

            #[inline(always)]
            fn fill_r4_tile<S: Simd, F: Float, V: SimdVec<S, F>>(
                simd: S,
                q0: &[F],
                q1: &[F],
                q2: &[F],
                q3: &[F],
                w: &[F],
                dst_re: &mut [F],
                dst_im: &mut [F],
                stride: usize,
                b: usize,
            ) {
                let lanes = V::LANES;
                let pair = lanes << 1;
                let w_step = lanes * 6;
                let (re0, rem_re) = dst_re.split_at_mut(stride);
                let (re1, rem_re) = rem_re.split_at_mut(stride);
                let (re2, re3) = rem_re.split_at_mut(stride);
                let (im0, rem_im) = dst_im.split_at_mut(stride);
                let (im1, rem_im) = rem_im.split_at_mut(stride);
                let (im2, im3) = rem_im.split_at_mut(stride);

                let mut u = 0usize;
                for ((((c0, c1), c2), c3), wb) in q0[..b << 1]
                    .chunks_exact(pair)
                    .zip(q1[..b << 1].chunks_exact(pair))
                    .zip(q2[..b << 1].chunks_exact(pair))
                    .zip(q3[..b << 1].chunks_exact(pair))
                    .zip(w[..(b / lanes) * w_step].chunks_exact(w_step))
                {
                    let (w1_r, rest) = wb.split_at(lanes);
                    let (w1_i, rest) = rest.split_at(lanes);
                    let (w2_r, rest) = rest.split_at(lanes);
                    let (w2_i, rest) = rest.split_at(lanes);
                    let (w3_r, w3_i) = rest.split_at(lanes);

                    let (r0_s, i0_s) = c0.split_at(lanes);
                    let r0 = V::load_slice(simd, r0_s);
                    let i0 = V::load_slice(simd, i0_s);
                    let (t1_r, t1_i) = cmul_load_256::<S, F, V>(simd, c1, w1_r, w1_i);
                    let (t2_r, t2_i) = cmul_load_256::<S, F, V>(simd, c2, w2_r, w2_i);
                    let (t3_r, t3_i) = cmul_load_256::<S, F, V>(simd, c3, w3_r, w3_i);

                    let s0_r = r0 + t2_r;
                    let s0_i = i0 + t2_i;
                    let s1_r = r0 - t2_r;
                    let s1_i = i0 - t2_i;
                    let s2_r = t1_r + t3_r;
                    let s2_i = t1_i + t3_i;
                    let s3_r = t1_r - t3_r;
                    let s3_i = t1_i - t3_i;

                    (s0_r + s2_r).store_slice_at(&mut re0[u..u + lanes]);
                    (s0_i + s2_i).store_slice_at(&mut im0[u..u + lanes]);
                    (s1_r + s3_i).store_slice_at(&mut re1[u..u + lanes]);
                    (s1_i - s3_r).store_slice_at(&mut im1[u..u + lanes]);
                    (s0_r - s2_r).store_slice_at(&mut re2[u..u + lanes]);
                    (s0_i - s2_i).store_slice_at(&mut im2[u..u + lanes]);
                    (s1_r - s3_i).store_slice_at(&mut re3[u..u + lanes]);
                    (s1_i + s3_r).store_slice_at(&mut im3[u..u + lanes]);
                    u += lanes;
                }
            }

            for t in 0..half_tiles {
                let base_l = t * b;
                let base_r = q_c - (t + 1) * b;
                let l_off = base_l << 1;
                let r_off = base_r << 1;
                let l_woff = (t * CHUNKS) * w_step;
                let r_woff = (num_chunks_q - (t + 1) * CHUNKS) * w_step;

                fill_r4_tile::<S, F, V>(
                    simd,
                    &q0[l_off..],
                    &q1[l_off..],
                    &q2[l_off..],
                    &q3[l_off..],
                    &w[l_woff..],
                    l_re_all,
                    l_im_all,
                    b,
                    b,
                );
                fill_r4_tile::<S, F, V>(
                    simd,
                    &q0[r_off..],
                    &q1[r_off..],
                    &q2[r_off..],
                    &q3[r_off..],
                    &w[r_woff..],
                    r_re_all,
                    r_im_all,
                    r_stride,
                    b,
                );

                if t == 0 {
                    z0_r = l_re_all[0];
                    z0_i = l_im_all[0];
                    for m in 0..3 {
                        r_re_all[m * r_stride + b] = l_re_all[(m + 1) * b];
                        r_im_all[m * r_stride + b] = l_im_all[(m + 1) * b];
                    }
                    r_re_all[3 * r_stride + b] = z0_r;
                    r_im_all[3 * r_stride + b] = z0_i;
                } else {
                    for m in 0..4 {
                        r_re_all[m * r_stride + b] = carry_re[m];
                        r_im_all[m * r_stride + b] = carry_im[m];
                    }
                }

                let half_n_c = n >> 1;
                for m in 0..2 {
                    let m_mir = 3 - m;
                    let lr_m = &l_re_all[m * b..(m + 1) * b];
                    let li_m = &l_im_all[m * b..(m + 1) * b];
                    let rr_mir = &r_re_all[m_mir * r_stride + 1..m_mir * r_stride + r_stride];
                    let ri_mir = &r_im_all[m_mir * r_stride + 1..m_mir * r_stride + r_stride];

                    let k1_base = m * q_c + base_l;
                    let m1_base = m_mir * q_c + base_r + 1;
                    {
                        let (out_lo, out_hi) = output[..=n].split_at_mut(half_n_c);
                        let out_k = &mut out_lo[k1_base..k1_base + b];
                        let out_m = &mut out_hi[m1_base - half_n_c..m1_base - half_n_c + b];
                        rfft_unpack_tile_aos_256::<S, F, V>(
                            simd,
                            lr_m,
                            li_m,
                            rr_mir,
                            ri_mir,
                            &rfft_w_k0[k1_base << 1..(k1_base + b) << 1],
                            out_k,
                            out_m,
                        );
                    }

                    let rr_m = &r_re_all[m * r_stride + 1..m * r_stride + r_stride];
                    let ri_m = &r_im_all[m * r_stride + 1..m * r_stride + r_stride];
                    let lr_mir = &l_re_all[m_mir * b..(m_mir + 1) * b];
                    let li_mir = &l_im_all[m_mir * b..(m_mir + 1) * b];
                    let k2_base = m * q_c + base_r + 1;
                    let m2_base = m_mir * q_c + base_l;
                    let w2_base = (k2_base - 1) << 1;
                    if k2_base + b <= half_n_c {
                        let (out_lo, out_hi) = output[..=n].split_at_mut(half_n_c);
                        let out_k = &mut out_lo[k2_base..k2_base + b];
                        let out_m = &mut out_hi[m2_base - half_n_c..m2_base - half_n_c + b];
                        rfft_unpack_tile_aos_256::<S, F, V>(
                            simd,
                            rr_m,
                            ri_m,
                            lr_mir,
                            li_mir,
                            &rfft_w[w2_base..w2_base + (b << 1)],
                            out_k,
                            out_m,
                        );
                    } else {
                        rfft_unpack_tile_aos_overlap_256::<S, F, V>(
                            simd,
                            rr_m,
                            ri_m,
                            lr_mir,
                            li_mir,
                            &rfft_w[w2_base..w2_base + (b << 1)],
                            output,
                            k2_base,
                            m2_base,
                            b,
                        );
                    }
                }

                for m in 0..4 {
                    carry_re[m] = r_re_all[m * r_stride];
                    carry_im[m] = r_im_all[m * r_stride];
                }
            }

            // Center scalars at m*q_c + q_c/2
            let half_q = q_c >> 1;
            for m in 0..2 {
                let m_mir = 3 - m;
                let k = m * q_c + half_q;
                let k_mir = m_mir * q_c + half_q;
                let w_off = k << 1;
                rfft_unpack_scalar(
                    carry_re[m],
                    carry_im[m],
                    carry_re[m_mir],
                    carry_im[m_mir],
                    rfft_w_k0[w_off],
                    rfft_w_k0[w_off + lanes],
                    output,
                    k,
                    k_mir,
                );
            }

            output[0] = Complex::new(z0_r + z0_i, F::ZERO);
            output[n] = Complex::new(z0_r - z0_i, F::ZERO);
        },
    )
}

#[inline(never)]
fn radix8_last_256_rfft_fused<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_aosoa: &[F],
    buf_re: &mut [F],
    buf_im: &mut [F],
    output: &mut [Complex<F>],
    n: usize,
    w: &[F],
    rfft_w: &[F],
    rfft_w_k0: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = V::LANES;
            let oct_c = n >> 3;
            let oct_s = n >> 2;
            let w_step = lanes * 14;

            // 2 SIMD chunks per tile -> 8 (f64x4) or 16 (f32x8) complex elems per octant (~1-2 KiB L1-hot).
            const CHUNKS: usize = 2;
            let b = CHUNKS * lanes;
            let r_stride = b + 1;
            let half_tiles = (oct_c / b) >> 1;
            let num_chunks_o = oct_c / lanes;

            let (q0, rest) = in_aosoa[..n << 1].split_at(oct_s);
            let (q1, rest) = rest.split_at(oct_s);
            let (q2, rest) = rest.split_at(oct_s);
            let (q3, rest) = rest.split_at(oct_s);
            let (q4, rest) = rest.split_at(oct_s);
            let (q5, rest) = rest.split_at(oct_s);
            let (q6, q7) = rest.split_at(oct_s);

            let (l_re_all, rest_re) = buf_re.split_at_mut(8 * b);
            let r_re_all = &mut rest_re[..8 * r_stride];
            let (l_im_all, rest_im) = buf_im.split_at_mut(8 * b);
            let r_im_all = &mut rest_im[..8 * r_stride];

            let mut carry_re = [F::ZERO; 8];
            let mut carry_im = [F::ZERO; 8];
            let mut z0_r = F::ZERO;
            let mut z0_i = F::ZERO;

            #[inline(always)]
            fn fill_r8_tile<S: Simd, F: Float, V: SimdVec<S, F>>(
                simd: S,
                q0: &[F],
                q1: &[F],
                q2: &[F],
                q3: &[F],
                q4: &[F],
                q5: &[F],
                q6: &[F],
                q7: &[F],
                w: &[F],
                dst_re: &mut [F],
                dst_im: &mut [F],
                stride: usize,
                b: usize,
            ) {
                let lanes = V::LANES;
                let pair = lanes << 1;
                let w_step = lanes * 14;
                let mut u = 0usize;
                for ((((((((c0, c1), c2), c3), c4), c5), c6), c7), wb) in q0[..b << 1]
                    .chunks_exact(pair)
                    .zip(q1[..b << 1].chunks_exact(pair))
                    .zip(q2[..b << 1].chunks_exact(pair))
                    .zip(q3[..b << 1].chunks_exact(pair))
                    .zip(q4[..b << 1].chunks_exact(pair))
                    .zip(q5[..b << 1].chunks_exact(pair))
                    .zip(q6[..b << 1].chunks_exact(pair))
                    .zip(q7[..b << 1].chunks_exact(pair))
                    .zip(w[..(b / lanes) * w_step].chunks_exact(w_step))
                {
                    r8_tw_bfly_256_streaming::<S, F, V>(
                        simd,
                        c0,
                        c1,
                        c2,
                        c3,
                        c4,
                        c5,
                        c6,
                        c7,
                        wb,
                        #[inline(always)]
                        |m, yr, yi| {
                            let off = m * stride + u;
                            yr.store_slice_at(&mut dst_re[off..off + lanes]);
                            yi.store_slice_at(&mut dst_im[off..off + lanes]);
                        },
                    );
                    u += lanes;
                }
            }

            for t in 0..half_tiles {
                let base_l = t * b;
                let base_r = oct_c - (t + 1) * b;
                let l_off = base_l << 1;
                let r_off = base_r << 1;
                let l_woff = (t * CHUNKS) * w_step;
                let r_woff = (num_chunks_o - (t + 1) * CHUNKS) * w_step;

                fill_r8_tile::<S, F, V>(
                    simd,
                    &q0[l_off..],
                    &q1[l_off..],
                    &q2[l_off..],
                    &q3[l_off..],
                    &q4[l_off..],
                    &q5[l_off..],
                    &q6[l_off..],
                    &q7[l_off..],
                    &w[l_woff..],
                    l_re_all,
                    l_im_all,
                    b,
                    b,
                );
                fill_r8_tile::<S, F, V>(
                    simd,
                    &q0[r_off..],
                    &q1[r_off..],
                    &q2[r_off..],
                    &q3[r_off..],
                    &q4[r_off..],
                    &q5[r_off..],
                    &q6[r_off..],
                    &q7[r_off..],
                    &w[r_woff..],
                    r_re_all,
                    r_im_all,
                    r_stride,
                    b,
                );

                if t == 0 {
                    z0_r = l_re_all[0];
                    z0_i = l_im_all[0];
                    for m in 0..7 {
                        r_re_all[m * r_stride + b] = l_re_all[(m + 1) * b];
                        r_im_all[m * r_stride + b] = l_im_all[(m + 1) * b];
                    }
                    r_re_all[7 * r_stride + b] = z0_r;
                    r_im_all[7 * r_stride + b] = z0_i;
                } else {
                    for m in 0..8 {
                        r_re_all[m * r_stride + b] = carry_re[m];
                        r_im_all[m * r_stride + b] = carry_im[m];
                    }
                }

                let half_n_c = n >> 1;
                for m in 0..4 {
                    let m_mir = 7 - m;
                    let lr_m = &l_re_all[m * b..(m + 1) * b];
                    let li_m = &l_im_all[m * b..(m + 1) * b];
                    let rr_mir = &r_re_all[m_mir * r_stride + 1..m_mir * r_stride + r_stride];
                    let ri_mir = &r_im_all[m_mir * r_stride + 1..m_mir * r_stride + r_stride];

                    let k1_base = m * oct_c + base_l;
                    let m1_base = m_mir * oct_c + base_r + 1;
                    {
                        let (out_lo, out_hi) = output[..=n].split_at_mut(half_n_c);
                        let out_k = &mut out_lo[k1_base..k1_base + b];
                        let out_m = &mut out_hi[m1_base - half_n_c..m1_base - half_n_c + b];
                        rfft_unpack_tile_aos_256::<S, F, V>(
                            simd,
                            lr_m,
                            li_m,
                            rr_mir,
                            ri_mir,
                            &rfft_w_k0[k1_base << 1..(k1_base + b) << 1],
                            out_k,
                            out_m,
                        );
                    }

                    let rr_m = &r_re_all[m * r_stride + 1..m * r_stride + r_stride];
                    let ri_m = &r_im_all[m * r_stride + 1..m * r_stride + r_stride];
                    let lr_mir = &l_re_all[m_mir * b..(m_mir + 1) * b];
                    let li_mir = &l_im_all[m_mir * b..(m_mir + 1) * b];
                    let k2_base = m * oct_c + base_r + 1;
                    let m2_base = m_mir * oct_c + base_l;
                    let w2_base = (k2_base - 1) << 1;
                    if k2_base + b <= half_n_c {
                        let (out_lo, out_hi) = output[..=n].split_at_mut(half_n_c);
                        let out_k = &mut out_lo[k2_base..k2_base + b];
                        let out_m = &mut out_hi[m2_base - half_n_c..m2_base - half_n_c + b];
                        rfft_unpack_tile_aos_256::<S, F, V>(
                            simd,
                            rr_m,
                            ri_m,
                            lr_mir,
                            li_mir,
                            &rfft_w[w2_base..w2_base + (b << 1)],
                            out_k,
                            out_m,
                        );
                    } else {
                        rfft_unpack_tile_aos_overlap_256::<S, F, V>(
                            simd,
                            rr_m,
                            ri_m,
                            lr_mir,
                            li_mir,
                            &rfft_w[w2_base..w2_base + (b << 1)],
                            output,
                            k2_base,
                            m2_base,
                            b,
                        );
                    }
                }

                for m in 0..8 {
                    carry_re[m] = r_re_all[m * r_stride];
                    carry_im[m] = r_im_all[m * r_stride];
                }
            }

            let half_o = oct_c >> 1;
            for m in 0..4 {
                let m_mir = 7 - m;
                let k = m * oct_c + half_o;
                let k_mir = m_mir * oct_c + half_o;
                let w_off = k << 1;
                rfft_unpack_scalar(
                    carry_re[m],
                    carry_im[m],
                    carry_re[m_mir],
                    carry_im[m_mir],
                    rfft_w_k0[w_off],
                    rfft_w_k0[w_off + lanes],
                    output,
                    k,
                    k_mir,
                );
            }

            output[0] = Complex::new(z0_r + z0_i, F::ZERO);
            output[n] = Complex::new(z0_r - z0_i, F::ZERO);
        },
    )
}

/// Execute a 256-bit Stockham DIT CFFT with the RFFT forward unpack fused into the
/// final Stockham pass, eliminating the separate L2/L3 AoS post-processing pass.
#[inline(never)]
pub(crate) fn execute_stockham_cfft_256_rfft_fused<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    state: &mut CfftState<F>,
    input: &ComplexIn<'_, F>,
    buf_re: &mut [F],
    buf_im: &mut [F],
    output: &mut [Complex<F>],
    rfft_w: &[F],
    rfft_w_k0: &[F],
) {
    let n = 1usize << state.micro_order;
    let two_stride = 2 * state.micro_stride;
    let (buf0, buf1) = state.workspace.split_at_mut(two_stride);
    let stages = &state.micro_stages;
    let w = &state.micro_w;
    let w_strides = &state.micro_w_strides;

    let (w_off, in_is_buf0) = simd.vectorize(
        #[inline(always)]
        || {
            let mut width = match stages[0] {
                StageType::Radix4FirstPass if V::LANES == 4 => {
                    radix4_first_256::<true, S, F, V>(simd, input, buf1, n);
                    4usize
                }
                _ => {
                    radix8_first_256::<true, S, F, V>(simd, input, buf1, n);
                    8usize
                }
            };
            let mut w_off = 0usize;
            let mut in_is_buf0 = false;

            for i in 1..(stages.len() - 1) {
                if in_is_buf0 {
                    radix4_stage_256::<S, F, V>(simd, buf0, buf1, n, width, &w[w_off..]);
                } else {
                    radix4_stage_256::<S, F, V>(simd, buf1, buf0, n, width, &w[w_off..]);
                }
                width <<= 2;
                w_off += w_strides[i];
                in_is_buf0 = !in_is_buf0;
            }
            (w_off, in_is_buf0)
        },
    );

    let last_buf: &[F] = if in_is_buf0 { buf0 } else { buf1 };
    let last = *stages.last().unwrap();
    match last {
        StageType::Radix8LastPass => {
            radix8_last_256_rfft_fused::<S, F, V>(
                simd,
                last_buf,
                buf_re,
                buf_im,
                output,
                n,
                &w[w_off..],
                rfft_w,
                rfft_w_k0,
            );
        }
        _ => {
            radix4_last_256_rfft_fused::<S, F, V>(
                simd,
                last_buf,
                buf_re,
                buf_im,
                output,
                n,
                &w[w_off..],
                rfft_w,
                rfft_w_k0,
            );
        }
    }
}
