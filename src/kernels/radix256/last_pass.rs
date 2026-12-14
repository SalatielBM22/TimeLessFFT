// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! 256-bit last passes (AoSoA -> `ComplexOut`), generic over the concrete output layout (#63).

use fearless_simd::Simd;

use crate::kernels::layout::{OutLayout, PlanesMut};
use crate::kernels::split::{parts, strided_parts};
use crate::simd::SimdVec;
use crate::types::{ComplexOut, Float};

use super::stockham::{cmul_load_256, r8_tw_bfly_256_streaming};

#[inline(never)]
pub(crate) fn radix8_last_256<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_aosoa: &[F],
    output: &mut ComplexOut<'_, F>,
    n: usize,
    w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || match output {
            ComplexOut::AoS(s) => {
                if V::LANES == 8 {
                    radix8_last_256_body::<IS_FORWARD, 16, 112, S, F, V, _>(
                        simd, in_aosoa, &mut **s, n, w,
                    );
                } else {
                    radix8_last_256_body::<IS_FORWARD, 8, 56, S, F, V, _>(
                        simd, in_aosoa, &mut **s, n, w,
                    );
                }
            }
            ComplexOut::Interleaved(s) => {
                let s = s.as_chunks_mut::<2>().0;
                if V::LANES == 8 {
                    radix8_last_256_body::<IS_FORWARD, 16, 112, S, F, V, _>(
                        simd, in_aosoa, s, n, w,
                    );
                } else {
                    radix8_last_256_body::<IS_FORWARD, 8, 56, S, F, V, _>(simd, in_aosoa, s, n, w);
                };
            }
            ComplexOut::SoA(re, im) => {
                let out = PlanesMut(re, im);
                if V::LANES == 8 {
                    radix8_last_256_body::<IS_FORWARD, 16, 112, S, F, V, _>(
                        simd, in_aosoa, out, n, w,
                    );
                } else {
                    radix8_last_256_body::<IS_FORWARD, 8, 56, S, F, V, _>(
                        simd, in_aosoa, out, n, w,
                    );
                };
            }
        },
    )
}

/// One layout per function: a three-layout body outgrows the inliner (outlined `Zip::next`).
/// `PAIR = 2 * V::LANES` and `W_STEP = 14 * V::LANES` are const so every chunk is a fixed
/// array (`as_chunks`): its length cannot be lost when the iterator state spills (SoA).
#[inline(never)]
fn radix8_last_256_body<
    const IS_FORWARD: bool,
    const PAIR: usize,
    const W_STEP: usize,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
    O: OutLayout<F>,
>(
    simd: S,
    in_aosoa: &[F],
    out: O,
    n: usize,
    w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = V::LANES;
            let oct_c = n >> 3;
            if PAIR != 2 * lanes || W_STEP != 14 * lanes {
                return;
            }
            // Octant `k` feeds butterfly input `k`; output `m` goes to bins `m * oct_c + ..`.
            let (Some([q0, q1, q2, q3, q4, q5, q6, q7]), Some(w_slice), Some(outs)) = (
                parts::<8, _>(in_aosoa, n >> 2),
                w.get(..(oct_c / lanes) * W_STEP),
                out.split::<8>(oct_c),
            ) else {
                return;
            };
            let [
                mut o0,
                mut o1,
                mut o2,
                mut o3,
                mut o4,
                mut o5,
                mut o6,
                mut o7,
            ] = outs;
            // Exact `oct_c`-bin outputs written at a guarded offset (the `radix8_last_soa`
            // pattern): a zip over the 8 (SoA: 16) output streams is too wide to stay inlined.
            let mut off = 0usize;
            for ((((((((c0, c1), c2), c3), c4), c5), c6), c7), wb) in q0
                .as_chunks::<PAIR>()
                .0
                .iter()
                .zip(q1.as_chunks::<PAIR>().0.iter())
                .zip(q2.as_chunks::<PAIR>().0.iter())
                .zip(q3.as_chunks::<PAIR>().0.iter())
                .zip(q4.as_chunks::<PAIR>().0.iter())
                .zip(q5.as_chunks::<PAIR>().0.iter())
                .zip(q6.as_chunks::<PAIR>().0.iter())
                .zip(q7.as_chunks::<PAIR>().0.iter())
                .zip(w_slice.as_chunks::<W_STEP>().0)
            {
                // `off < oct_c && oct_c - off >= lanes` (not `off + lanes <= oct_c`): proves
                // `off..off + lanes` in range without a `usize` wrap case.
                if off >= oct_c || oct_c - off < lanes {
                    break;
                }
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
                        0 => o0.store_at::<IS_FORWARD, S, V>(off, yr, yi),
                        1 => o1.store_at::<IS_FORWARD, S, V>(off, yr, yi),
                        2 => o2.store_at::<IS_FORWARD, S, V>(off, yr, yi),
                        3 => o3.store_at::<IS_FORWARD, S, V>(off, yr, yi),
                        4 => o4.store_at::<IS_FORWARD, S, V>(off, yr, yi),
                        5 => o5.store_at::<IS_FORWARD, S, V>(off, yr, yi),
                        6 => o6.store_at::<IS_FORWARD, S, V>(off, yr, yi),
                        _ => o7.store_at::<IS_FORWARD, S, V>(off, yr, yi),
                    },
                );
                off += lanes;
            }
        },
    )
}

#[inline(always)]
pub(crate) fn radix4_last_256_inner<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_aosoa: &[F],
    output: &mut ComplexOut<'_, F>,
    n: usize,
    w: &[F],
    q_stride: usize,
) {
    match output {
        ComplexOut::AoS(s) => {
            radix4_last_256_body::<IS_FORWARD, S, F, V, _>(
                simd, in_aosoa, &mut **s, n, w, q_stride,
            );
        }
        ComplexOut::Interleaved(s) => {
            let s = s.as_chunks_mut::<2>().0;
            radix4_last_256_body::<IS_FORWARD, S, F, V, _>(simd, in_aosoa, s, n, w, q_stride);
        }
        ComplexOut::SoA(re, im) => {
            let out = PlanesMut(re, im);
            radix4_last_256_body::<IS_FORWARD, S, F, V, _>(simd, in_aosoa, out, n, w, q_stride);
        }
    }
}

/// One layout per function: a three-layout body outgrows the inliner (outlined `Zip::next`).
#[inline(never)]
fn radix4_last_256_body<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
    O: OutLayout<F>,
>(
    simd: S,
    in_aosoa: &[F],
    out: O,
    n: usize,
    w: &[F],
    q_stride: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = V::LANES;
            let q_c = n >> 2;
            let pair = lanes << 1;
            let w_step = lanes * 6;
            // Input quarters are `q_stride` apart; output `m` goes to bins `m * q_c + ..`.
            let (Some([x0, x1, x2, x3]), Some(w_slice), Some([mut o0, mut o1, mut o2, mut o3])) = (
                strided_parts::<4, _>(in_aosoa, q_stride, n >> 1),
                w.get(..(q_c / lanes) * w_step),
                out.split::<4>(q_c),
            ) else {
                return;
            };
            let mut off = 0usize;
            for ((((c0, c1), c2), c3), wb) in x0
                .chunks_exact(pair)
                .zip(x1.chunks_exact(pair))
                .zip(x2.chunks_exact(pair))
                .zip(x3.chunks_exact(pair))
                .zip(w_slice.chunks_exact(w_step))
            {
                // Exact `q_c`-bin outputs + one `end <= q_c` guard (house `radix8_last_soa` pattern).
                let end = off + lanes;
                if end > q_c {
                    break;
                }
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

                o0.store_at::<IS_FORWARD, S, V>(off, s0_r + s2_r, s0_i + s2_i);
                o1.store_at::<IS_FORWARD, S, V>(off, s1_r + s3_i, s1_i - s3_r);
                o2.store_at::<IS_FORWARD, S, V>(off, s0_r - s2_r, s0_i - s2_i);
                o3.store_at::<IS_FORWARD, S, V>(off, s1_r - s3_i, s1_i + s3_r);
                off = end;
            }
        },
    )
}

#[inline(never)]
pub(crate) fn radix4_last_256<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_aosoa: &[F],
    output: &mut ComplexOut<'_, F>,
    n: usize,
    w: &[F],
    q_stride: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || radix4_last_256_inner::<IS_FORWARD, S, F, V>(simd, in_aosoa, output, n, w, q_stride),
    )
}
