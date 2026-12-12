// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::simd::{FloatSimd, SimdVec};
use crate::types::ComplexIn;

/// Load 8 AoSoA lane-groups, apply dense radix-8 twiddles `W_1..W_7`, and run the
/// build-time generated FFTL.jl pending-phase symbolic `R8 = 4x2` butterfly.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn radix8_twiddle_butterfly<S: Simd, F: FloatSimd<S>>(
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
