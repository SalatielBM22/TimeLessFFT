// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! 256-bit first passes (`ComplexIn` -> AoSoA), generic over the concrete input layout (#63).

use fearless_simd::Simd;

use crate::kernels::layout::{InLayout, Planes};
use crate::kernels::split::strided_parts_mut;
use crate::simd::SimdVec;
use crate::types::{ComplexIn, Float};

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
pub(crate) fn radix4_first_256_inner<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_aosoa: &mut [F],
    n: usize,
    q_stride: usize,
) {
    match *input {
        ComplexIn::AoS(s) => {
            radix4_first_256_body::<IS_FORWARD, S, F, V, _>(simd, s, out_aosoa, n, q_stride)
        }
        ComplexIn::Interleaved(s) => {
            let s = s.as_chunks::<2>().0;
            radix4_first_256_body::<IS_FORWARD, S, F, V, _>(simd, s, out_aosoa, n, q_stride);
        }
        ComplexIn::SoA(re, im) => {
            let x = Planes(re, im);
            radix4_first_256_body::<IS_FORWARD, S, F, V, _>(simd, x, out_aosoa, n, q_stride);
        }
    }
}

/// One layout per function: a three-layout body outgrows the inliner (outlined `Zip::next`).
#[inline(never)]
fn radix4_first_256_body<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
    L: InLayout<F>,
>(
    simd: S,
    x: L,
    out_aosoa: &mut [F],
    n: usize,
    q_stride: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = V::LANES;
            debug_assert_eq!(lanes, 4);
            let (q, qb) = (n >> 2, n >> 4);
            let out_step = lanes << 3;
            let Some(quarters) = strided_parts_mut::<4, _>(out_aosoa, q_stride, n >> 1) else {
                return;
            };
            // Output quarter `qq` takes bins `qq * qb..` of every input quarter.
            for (qq, out_q) in quarters.into_iter().enumerate() {
                let at = |k: usize| x.sub(k * q + qq * qb, qb);
                let (Some(x0), Some(x1), Some(x2), Some(x3)) = (at(0), at(1), at(2), at(3)) else {
                    return;
                };
                for ((((c0, c1), c2), c3), out_blk) in x0
                    .chunks(lanes)
                    .zip(x1.chunks(lanes))
                    .zip(x2.chunks(lanes))
                    .zip(x3.chunks(lanes))
                    .zip(out_q.chunks_exact_mut(out_step))
                {
                    let (x0_r, x0_i) = L::load::<IS_FORWARD, S, V>(simd, c0);
                    let (x1_r, x1_i) = L::load::<IS_FORWARD, S, V>(simd, c1);
                    let (x2_r, x2_i) = L::load::<IS_FORWARD, S, V>(simd, c2);
                    let (x3_r, x3_i) = L::load::<IS_FORWARD, S, V>(simd, c3);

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
                }
            }
        },
    )
}

#[inline(never)]
pub(crate) fn radix4_first_256<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_aosoa: &mut [F],
    n: usize,
    q_stride: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || radix4_first_256_inner::<IS_FORWARD, S, F, V>(simd, input, out_aosoa, n, q_stride),
    )
}

#[inline(always)]
pub(crate) fn radix8_first_256_inner<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_aosoa: &mut [F],
    n: usize,
    q_stride: usize,
) {
    match *input {
        ComplexIn::AoS(s) => {
            radix8_first_256_body::<IS_FORWARD, S, F, V, _>(simd, s, out_aosoa, n, q_stride)
        }
        ComplexIn::Interleaved(s) => {
            let s = s.as_chunks::<2>().0;
            radix8_first_256_body::<IS_FORWARD, S, F, V, _>(simd, s, out_aosoa, n, q_stride);
        }
        ComplexIn::SoA(re, im) => {
            let x = Planes(re, im);
            radix8_first_256_body::<IS_FORWARD, S, F, V, _>(simd, x, out_aosoa, n, q_stride);
        }
    }
}

/// One layout per function: a three-layout body outgrows the inliner (outlined `Zip::next`).
#[inline(never)]
fn radix8_first_256_body<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
    L: InLayout<F>,
>(
    simd: S,
    x: L,
    out_aosoa: &mut [F],
    n: usize,
    q_stride: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = V::LANES;
            let (oct, qb) = (n >> 3, n >> 5);
            let out_step = lanes << 4;
            let Some(quarters) = strided_parts_mut::<4, _>(out_aosoa, q_stride, n >> 1) else {
                return;
            };
            // Output quarter `qq` takes bins `qq * qb..` of every input octant.
            for (qq, out_q) in quarters.into_iter().enumerate() {
                let at = |k: usize| x.sub(k * oct + qq * qb, qb);
                let (Some(x0), Some(x1), Some(x2), Some(x3)) = (at(0), at(1), at(2), at(3)) else {
                    return;
                };
                let (Some(x4), Some(x5), Some(x6), Some(x7)) = (at(4), at(5), at(6), at(7)) else {
                    return;
                };
                for ((((((((c0, c1), c2), c3), c4), c5), c6), c7), out_blk) in x0
                    .chunks(lanes)
                    .zip(x1.chunks(lanes))
                    .zip(x2.chunks(lanes))
                    .zip(x3.chunks(lanes))
                    .zip(x4.chunks(lanes))
                    .zip(x5.chunks(lanes))
                    .zip(x6.chunks(lanes))
                    .zip(x7.chunks(lanes))
                    .zip(out_q.chunks_exact_mut(out_step))
                {
                    let x = [
                        L::load::<IS_FORWARD, S, V>(simd, c0),
                        L::load::<IS_FORWARD, S, V>(simd, c1),
                        L::load::<IS_FORWARD, S, V>(simd, c2),
                        L::load::<IS_FORWARD, S, V>(simd, c3),
                        L::load::<IS_FORWARD, S, V>(simd, c4),
                        L::load::<IS_FORWARD, S, V>(simd, c5),
                        L::load::<IS_FORWARD, S, V>(simd, c6),
                        L::load::<IS_FORWARD, S, V>(simd, c7),
                    ];
                    let y =
                        crate::kernels::codelets::radix8_butterfly_fwd_symbolic::<S, F, V>(simd, x);
                    store_r8_block_256::<S, F, V>(simd, y, out_blk);
                }
            }
        },
    )
}

#[inline(never)]
pub(crate) fn radix8_first_256<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_aosoa: &mut [F],
    n: usize,
    q_stride: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || radix8_first_256_inner::<IS_FORWARD, S, F, V>(simd, input, out_aosoa, n, q_stride),
    )
}
