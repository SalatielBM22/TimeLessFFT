// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::simd::{FloatSimd, SimdVec};
use crate::types::ComplexOut;

use super::radix8::radix8_twiddle_butterfly;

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
