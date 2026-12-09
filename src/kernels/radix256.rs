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
use crate::types::{ComplexIn, ComplexOut, Float};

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
fn radix8_first_256<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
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
fn r8_tw_bfly_256<S: Simd, F: Float, V: SimdVec<S, F>>(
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
) -> [(V, V); 8] {
    let lanes = V::LANES;
    let (r0_s, i0_s) = c0.split_at(lanes);
    let x0 = (V::load_slice(simd, r0_s), V::load_slice(simd, i0_s));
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
    let x = [
        x0,
        cmul_load_256::<S, F, V>(simd, c1, w1_r, w1_i),
        cmul_load_256::<S, F, V>(simd, c2, w2_r, w2_i),
        cmul_load_256::<S, F, V>(simd, c3, w3_r, w3_i),
        cmul_load_256::<S, F, V>(simd, c4, w4_r, w4_i),
        cmul_load_256::<S, F, V>(simd, c5, w5_r, w5_i),
        cmul_load_256::<S, F, V>(simd, c6, w6_r, w6_i),
        cmul_load_256::<S, F, V>(simd, c7, w7_r, w7_i),
    ];
    crate::kernels::codelets::radix8_butterfly_fwd_symbolic::<S, F, V>(simd, x)
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn radix8_stage_256<S: Simd, F: Float, V: SimdVec<S, F>>(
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
            let y = r8_tw_bfly_256::<S, F, V>(simd, c0, c1, c2, c3, c4, c5, c6, c7, wb);
            store_pair_256::<S, F, V>(y[0], d0);
            store_pair_256::<S, F, V>(y[1], d1);
            store_pair_256::<S, F, V>(y[2], d2);
            store_pair_256::<S, F, V>(y[3], d3);
            store_pair_256::<S, F, V>(y[4], d4);
            store_pair_256::<S, F, V>(y[5], d5);
            store_pair_256::<S, F, V>(y[6], d6);
            store_pair_256::<S, F, V>(y[7], d7);
        }
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn radix4_stage_256<S: Simd, F: Float, V: SimdVec<S, F>>(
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
fn radix8_last_256<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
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

    match output {
        ComplexOut::AoS(s) => {
            let (o0, rest) = s[..n].split_at_mut(oct_c);
            let (o1, rest) = rest.split_at_mut(oct_c);
            let (o2, rest) = rest.split_at_mut(oct_c);
            let (o3, rest) = rest.split_at_mut(oct_c);
            let (o4, rest) = rest.split_at_mut(oct_c);
            let (o5, rest) = rest.split_at_mut(oct_c);
            let (o6, o7) = rest.split_at_mut(oct_c);
            let mut o0_it = o0.chunks_exact_mut(lanes);
            let mut o1_it = o1.chunks_exact_mut(lanes);
            let mut o2_it = o2.chunks_exact_mut(lanes);
            let mut o3_it = o3.chunks_exact_mut(lanes);
            let mut o4_it = o4.chunks_exact_mut(lanes);
            let mut o5_it = o5.chunks_exact_mut(lanes);
            let mut o6_it = o6.chunks_exact_mut(lanes);
            let mut o7_it = o7.chunks_exact_mut(lanes);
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
                let (
                    Some(d0),
                    Some(d1),
                    Some(d2),
                    Some(d3),
                    Some(d4),
                    Some(d5),
                    Some(d6),
                    Some(d7),
                ) = (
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
                let y = r8_tw_bfly_256::<S, F, V>(simd, c0, c1, c2, c3, c4, c5, c6, c7, wb);
                y[0].0.store_aos_slice::<IS_FORWARD>(y[0].1, d0);
                y[1].0.store_aos_slice::<IS_FORWARD>(y[1].1, d1);
                y[2].0.store_aos_slice::<IS_FORWARD>(y[2].1, d2);
                y[3].0.store_aos_slice::<IS_FORWARD>(y[3].1, d3);
                y[4].0.store_aos_slice::<IS_FORWARD>(y[4].1, d4);
                y[5].0.store_aos_slice::<IS_FORWARD>(y[5].1, d5);
                y[6].0.store_aos_slice::<IS_FORWARD>(y[6].1, d6);
                y[7].0.store_aos_slice::<IS_FORWARD>(y[7].1, d7);
            }
        }
        ComplexOut::Interleaved(s) => {
            let (o0, rest) = s[..n << 1].split_at_mut(oct_s);
            let (o1, rest) = rest.split_at_mut(oct_s);
            let (o2, rest) = rest.split_at_mut(oct_s);
            let (o3, rest) = rest.split_at_mut(oct_s);
            let (o4, rest) = rest.split_at_mut(oct_s);
            let (o5, rest) = rest.split_at_mut(oct_s);
            let (o6, o7) = rest.split_at_mut(oct_s);
            let mut o0_it = o0.chunks_exact_mut(pair);
            let mut o1_it = o1.chunks_exact_mut(pair);
            let mut o2_it = o2.chunks_exact_mut(pair);
            let mut o3_it = o3.chunks_exact_mut(pair);
            let mut o4_it = o4.chunks_exact_mut(pair);
            let mut o5_it = o5.chunks_exact_mut(pair);
            let mut o6_it = o6.chunks_exact_mut(pair);
            let mut o7_it = o7.chunks_exact_mut(pair);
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
                let (
                    Some(d0),
                    Some(d1),
                    Some(d2),
                    Some(d3),
                    Some(d4),
                    Some(d5),
                    Some(d6),
                    Some(d7),
                ) = (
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
                let y = r8_tw_bfly_256::<S, F, V>(simd, c0, c1, c2, c3, c4, c5, c6, c7, wb);
                y[0].0.store_interleaved_slice::<IS_FORWARD>(y[0].1, d0);
                y[1].0.store_interleaved_slice::<IS_FORWARD>(y[1].1, d1);
                y[2].0.store_interleaved_slice::<IS_FORWARD>(y[2].1, d2);
                y[3].0.store_interleaved_slice::<IS_FORWARD>(y[3].1, d3);
                y[4].0.store_interleaved_slice::<IS_FORWARD>(y[4].1, d4);
                y[5].0.store_interleaved_slice::<IS_FORWARD>(y[5].1, d5);
                y[6].0.store_interleaved_slice::<IS_FORWARD>(y[6].1, d6);
                y[7].0.store_interleaved_slice::<IS_FORWARD>(y[7].1, d7);
            }
        }
        ComplexOut::SoA(out_re, out_im) => {
            let (r0, rest) = out_re[..n].split_at_mut(oct_c);
            let (r1, rest) = rest.split_at_mut(oct_c);
            let (r2, rest) = rest.split_at_mut(oct_c);
            let (r3, rest) = rest.split_at_mut(oct_c);
            let (r4, rest) = rest.split_at_mut(oct_c);
            let (r5, rest) = rest.split_at_mut(oct_c);
            let (r6, r7) = rest.split_at_mut(oct_c);
            let (i0, rest) = out_im[..n].split_at_mut(oct_c);
            let (i1, rest) = rest.split_at_mut(oct_c);
            let (i2, rest) = rest.split_at_mut(oct_c);
            let (i3, rest) = rest.split_at_mut(oct_c);
            let (i4, rest) = rest.split_at_mut(oct_c);
            let (i5, rest) = rest.split_at_mut(oct_c);
            let (i6, i7) = rest.split_at_mut(oct_c);
            let mut r_its = [
                r0.chunks_exact_mut(lanes),
                r1.chunks_exact_mut(lanes),
                r2.chunks_exact_mut(lanes),
                r3.chunks_exact_mut(lanes),
                r4.chunks_exact_mut(lanes),
                r5.chunks_exact_mut(lanes),
                r6.chunks_exact_mut(lanes),
                r7.chunks_exact_mut(lanes),
            ];
            let mut i_its = [
                i0.chunks_exact_mut(lanes),
                i1.chunks_exact_mut(lanes),
                i2.chunks_exact_mut(lanes),
                i3.chunks_exact_mut(lanes),
                i4.chunks_exact_mut(lanes),
                i5.chunks_exact_mut(lanes),
                i6.chunks_exact_mut(lanes),
                i7.chunks_exact_mut(lanes),
            ];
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
                let y = r8_tw_bfly_256::<S, F, V>(simd, c0, c1, c2, c3, c4, c5, c6, c7, wb);
                for m in 0..8 {
                    if let (Some(dr), Some(di)) = (r_its[m].next(), i_its[m].next()) {
                        let (a, b) = if IS_FORWARD {
                            (y[m].0, y[m].1)
                        } else {
                            (y[m].1, y[m].0)
                        };
                        a.store_slice_at(dr);
                        b.store_slice_at(di);
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn r4_last_bfly_256<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    c0: &[F],
    c1: &[F],
    c2: &[F],
    c3: &[F],
    wb: &[F],
) -> [(V, V); 4] {
    let lanes = V::LANES;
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

    [
        (s0_r + s2_r, s0_i + s2_i),
        (s1_r + s3_i, s1_i - s3_r),
        (s0_r - s2_r, s0_i - s2_i),
        (s1_r - s3_i, s1_i + s3_r),
    ]
}

#[inline(always)]
fn radix4_last_256<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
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

    match output {
        ComplexOut::AoS(s) => {
            let (o0, rest) = s[..n].split_at_mut(q_c);
            let (o1, rest) = rest.split_at_mut(q_c);
            let (o2, o3) = rest.split_at_mut(q_c);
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
                let y = r4_last_bfly_256::<S, F, V>(simd, c0, c1, c2, c3, wb);
                y[0].0.store_aos_slice::<IS_FORWARD>(y[0].1, d0);
                y[1].0.store_aos_slice::<IS_FORWARD>(y[1].1, d1);
                y[2].0.store_aos_slice::<IS_FORWARD>(y[2].1, d2);
                y[3].0.store_aos_slice::<IS_FORWARD>(y[3].1, d3);
            }
        }
        ComplexOut::Interleaved(s) => {
            let (o0, rest) = s[..n << 1].split_at_mut(half_n);
            let (o1, rest) = rest.split_at_mut(half_n);
            let (o2, o3) = rest.split_at_mut(half_n);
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
                let y = r4_last_bfly_256::<S, F, V>(simd, c0, c1, c2, c3, wb);
                y[0].0.store_interleaved_slice::<IS_FORWARD>(y[0].1, d0);
                y[1].0.store_interleaved_slice::<IS_FORWARD>(y[1].1, d1);
                y[2].0.store_interleaved_slice::<IS_FORWARD>(y[2].1, d2);
                y[3].0.store_interleaved_slice::<IS_FORWARD>(y[3].1, d3);
            }
        }
        ComplexOut::SoA(out_re, out_im) => {
            let (r0, rest) = out_re[..n].split_at_mut(q_c);
            let (r1, rest) = rest.split_at_mut(q_c);
            let (r2, r3) = rest.split_at_mut(q_c);
            let (i0, rest) = out_im[..n].split_at_mut(q_c);
            let (i1, rest) = rest.split_at_mut(q_c);
            let (i2, i3) = rest.split_at_mut(q_c);
            let mut r0_it = r0.chunks_exact_mut(lanes);
            let mut r1_it = r1.chunks_exact_mut(lanes);
            let mut r2_it = r2.chunks_exact_mut(lanes);
            let mut r3_it = r3.chunks_exact_mut(lanes);
            let mut i0_it = i0.chunks_exact_mut(lanes);
            let mut i1_it = i1.chunks_exact_mut(lanes);
            let mut i2_it = i2.chunks_exact_mut(lanes);
            let mut i3_it = i3.chunks_exact_mut(lanes);
            for ((((c0, c1), c2), c3), wb) in q0
                .chunks_exact(pair)
                .zip(q1.chunks_exact(pair))
                .zip(q2.chunks_exact(pair))
                .zip(q3.chunks_exact(pair))
                .zip(w_slice.chunks_exact(w_step))
            {
                let (
                    Some(dr0),
                    Some(dr1),
                    Some(dr2),
                    Some(dr3),
                    Some(di0),
                    Some(di1),
                    Some(di2),
                    Some(di3),
                ) = (
                    r0_it.next(),
                    r1_it.next(),
                    r2_it.next(),
                    r3_it.next(),
                    i0_it.next(),
                    i1_it.next(),
                    i2_it.next(),
                    i3_it.next(),
                )
                else {
                    break;
                };
                let y = r4_last_bfly_256::<S, F, V>(simd, c0, c1, c2, c3, wb);
                let store_soa = |v: (V, V), dr: &mut [F], di: &mut [F]| {
                    let (a, b) = if IS_FORWARD { (v.0, v.1) } else { (v.1, v.0) };
                    a.store_slice_at(dr);
                    b.store_slice_at(di);
                };
                store_soa(y[0], dr0, di0);
                store_soa(y[1], dr1, di1);
                store_soa(y[2], dr2, di2);
                store_soa(y[3], dr3, di3);
            }
        }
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

            radix8_first_256::<IS_FORWARD, S, F, V>(simd, input, buf1, n);
            let mut width = 8usize;
            let mut w_off = 0usize;
            let mut in_is_buf0 = false;

            for i in 1..(stages.len() - 1) {
                match stages[i] {
                    StageType::Radix8 => {
                        if in_is_buf0 {
                            radix8_stage_256::<S, F, V>(simd, buf0, buf1, n, width, &w[w_off..]);
                        } else {
                            radix8_stage_256::<S, F, V>(simd, buf1, buf0, n, width, &w[w_off..]);
                        }
                        width <<= 3;
                    }
                    _ => {
                        if in_is_buf0 {
                            radix4_stage_256::<S, F, V>(simd, buf0, buf1, n, width, &w[w_off..]);
                        } else {
                            radix4_stage_256::<S, F, V>(simd, buf1, buf0, n, width, &w[w_off..]);
                        }
                        width <<= 2;
                    }
                }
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
