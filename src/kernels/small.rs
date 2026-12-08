// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22
// Derived and reimplemented from ZL-Audio/zldsp_fft (Apache-2.0).

//! Hard-coded CFFT kernels for small orders (0..=5).
//! Direct port of `zldsp_fft_common_kernel.hpp`.

use fearless_simd::Simd;

use crate::simd::{FloatSimd, SimdVec};
use crate::types::{ComplexIn, ComplexOut, Float};

#[inline(always)]
pub(crate) fn execute_cfft_order_0<const IS_FORWARD: bool, F: Float>(
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    let (r, i) = input.load_scalar::<IS_FORWARD>(0);
    output.store_scalar::<IS_FORWARD>(0, r, i);
}

#[inline(always)]
pub(crate) fn execute_cfft_order_1<const IS_FORWARD: bool, F: Float>(
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    let (r0, i0) = input.load_scalar::<IS_FORWARD>(0);
    let (r1, i1) = input.load_scalar::<IS_FORWARD>(1);
    output.store_scalar::<IS_FORWARD>(0, r0 + r1, i0 + i1);
    output.store_scalar::<IS_FORWARD>(1, r0 - r1, i0 - i1);
}

#[inline(always)]
pub(crate) fn execute_cfft_order_2<const IS_FORWARD: bool, F: Float>(
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    let (r0, i0) = input.load_scalar::<IS_FORWARD>(0);
    let (r1, i1) = input.load_scalar::<IS_FORWARD>(1);
    let (r2, i2) = input.load_scalar::<IS_FORWARD>(2);
    let (r3, i3) = input.load_scalar::<IS_FORWARD>(3);

    let t0_r = r0 + r2;
    let t0_i = i0 + i2;
    let t1_r = r0 - r2;
    let t1_i = i0 - i2;
    let t2_r = r1 + r3;
    let t2_i = i1 + i3;
    let t3_r = r1 - r3;
    let t3_i = i1 - i3;

    output.store_scalar::<IS_FORWARD>(0, t0_r + t2_r, t0_i + t2_i);
    output.store_scalar::<IS_FORWARD>(1, t1_r + t3_i, t1_i - t3_r);
    output.store_scalar::<IS_FORWARD>(2, t0_r - t2_r, t0_i - t2_i);
    output.store_scalar::<IS_FORWARD>(3, t1_r - t3_i, t1_i + t3_r);
}

#[inline(always)]
pub(crate) fn execute_cfft_order_3<const IS_FORWARD: bool, F: Float>(
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    let inv_sqrt2 = F::INV_SQRT2;

    let (x0_r, x0_i) = input.load_scalar::<IS_FORWARD>(0);
    let (x1_r, x1_i) = input.load_scalar::<IS_FORWARD>(1);
    let (x2_r, x2_i) = input.load_scalar::<IS_FORWARD>(2);
    let (x3_r, x3_i) = input.load_scalar::<IS_FORWARD>(3);
    let (x4_r, x4_i) = input.load_scalar::<IS_FORWARD>(4);
    let (x5_r, x5_i) = input.load_scalar::<IS_FORWARD>(5);
    let (x6_r, x6_i) = input.load_scalar::<IS_FORWARD>(6);
    let (x7_r, x7_i) = input.load_scalar::<IS_FORWARD>(7);

    let t0_r = x0_r + x4_r;
    let t0_i = x0_i + x4_i;
    let t1_r = x0_r - x4_r;
    let t1_i = x0_i - x4_i;
    let t2_r = x2_r + x6_r;
    let t2_i = x2_i + x6_i;
    let t3_r = x2_r - x6_r;
    let t3_i = x2_i - x6_i;

    let u0_r = x1_r + x5_r;
    let u0_i = x1_i + x5_i;
    let u1_r = x1_r - x5_r;
    let u1_i = x1_i - x5_i;
    let u2_r = x3_r + x7_r;
    let u2_i = x3_i + x7_i;
    let u3_r = x3_r - x7_r;
    let u3_i = x3_i - x7_i;

    let y00_r = t0_r + t2_r;
    let y00_i = t0_i + t2_i;
    let y02_r = t0_r - t2_r;
    let y02_i = t0_i - t2_i;
    let y10_r = u0_r + u2_r;
    let y10_i = u0_i + u2_i;
    let y12_r = u0_r - u2_r;
    let y12_i = u0_i - u2_i;

    let y01_r = t1_r + t3_i;
    let y01_i = t1_i - t3_r;
    let y03_r = t1_r - t3_i;
    let y03_i = t1_i + t3_r;
    let y11_r = u1_r + u3_i;
    let y11_i = u1_i - u3_r;
    let y13_r = u1_r - u3_i;
    let y13_i = u1_i + u3_r;

    let v0_r = y10_r;
    let v0_i = y10_i;
    let v1_r = (y11_r + y11_i) * inv_sqrt2;
    let v1_i = (y11_i - y11_r) * inv_sqrt2;
    let v2_r = y12_i;
    let v2_i = -y12_r;
    let v3_r = (y13_i - y13_r) * inv_sqrt2;
    let v3_i = -(y13_r + y13_i) * inv_sqrt2;

    output.store_scalar::<IS_FORWARD>(0, y00_r + v0_r, y00_i + v0_i);
    output.store_scalar::<IS_FORWARD>(1, y01_r + v1_r, y01_i + v1_i);
    output.store_scalar::<IS_FORWARD>(2, y02_r + v2_r, y02_i + v2_i);
    output.store_scalar::<IS_FORWARD>(3, y03_r + v3_r, y03_i + v3_i);
    output.store_scalar::<IS_FORWARD>(4, y00_r - v0_r, y00_i - v0_i);
    output.store_scalar::<IS_FORWARD>(5, y01_r - v1_r, y01_i - v1_i);
    output.store_scalar::<IS_FORWARD>(6, y02_r - v2_r, y02_i - v2_i);
    output.store_scalar::<IS_FORWARD>(7, y03_r - v3_r, y03_i - v3_i);
}

#[inline(never)]
pub(crate) fn execute_cfft_order_4<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
    w_r: &[F],
    w_i: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = F::LANES;
            let mut tmp_r = [F::ZERO; 16];
            let mut tmp_i = [F::ZERO; 16];

            let mut i = 0;
            while i < 4 {
                let (x0_r, x0_i) = F::Vec::load_complex::<IS_FORWARD>(simd, input, i);
                let (x2_r, x2_i) = F::Vec::load_complex::<IS_FORWARD>(simd, input, i + 8);
                let t0_r = x0_r + x2_r;
                let t0_i = x0_i + x2_i;
                let t1_r = x0_r - x2_r;
                let t1_i = x0_i - x2_i;

                let (x1_r, x1_i) = F::Vec::load_complex::<IS_FORWARD>(simd, input, i + 4);
                let (x3_r, x3_i) = F::Vec::load_complex::<IS_FORWARD>(simd, input, i + 12);
                let t2_r = x1_r + x3_r;
                let t2_i = x1_i + x3_i;
                let t3_r = x1_r - x3_r;
                let t3_i = x1_i - x3_i;

                let out0_r = t0_r + t2_r;
                let out0_i = t0_i + t2_i;
                let out2_r = t0_r - t2_r;
                let out2_i = t0_i - t2_i;
                let out1_r = t1_r + t3_i;
                let out1_i = t1_i - t3_r;
                let out3_r = t1_r - t3_i;
                let out3_i = t1_i + t3_r;

                F::Vec::store_interleaved4(simd, out0_r, out1_r, out2_r, out3_r, &mut tmp_r, i * 4);
                F::Vec::store_interleaved4(simd, out0_i, out1_i, out2_i, out3_i, &mut tmp_i, i * 4);
                i += lanes;
            }

            let mut i = 0;
            while i < 4 {
                let r1 = F::Vec::load(simd, &tmp_r, 4 + i);
                let i1 = F::Vec::load(simd, &tmp_i, 4 + i);
                let w1_r = F::Vec::load(simd, w_r, i);
                let w1_i = F::Vec::load(simd, w_i, i);
                let t1_r = w1_i.nmadd(i1, r1 * w1_r);
                let t1_i = i1.madd(w1_r, r1 * w1_i);

                let r3 = F::Vec::load(simd, &tmp_r, 12 + i);
                let i3 = F::Vec::load(simd, &tmp_i, 12 + i);
                let w3_r = F::Vec::load(simd, w_r, 8 + i);
                let w3_i = F::Vec::load(simd, w_i, 8 + i);
                let t3_r = w3_i.nmadd(i3, r3 * w3_r);
                let t3_i = i3.madd(w3_r, r3 * w3_i);

                let s2_r = t1_r + t3_r;
                let s2_i = t1_i + t3_i;
                let s3_r = t1_r - t3_r;
                let s3_i = t1_i - t3_i;

                let r2 = F::Vec::load(simd, &tmp_r, 8 + i);
                let i2 = F::Vec::load(simd, &tmp_i, 8 + i);
                let w2_r = F::Vec::load(simd, w_r, 4 + i);
                let w2_i = F::Vec::load(simd, w_i, 4 + i);
                let t2_r = w2_i.nmadd(i2, r2 * w2_r);
                let t2_i = i2.madd(w2_r, r2 * w2_i);

                let r0 = F::Vec::load(simd, &tmp_r, i);
                let i0 = F::Vec::load(simd, &tmp_i, i);
                let s0_r = r0 + t2_r;
                let s0_i = i0 + t2_i;
                let s1_r = r0 - t2_r;
                let s1_i = i0 - t2_i;

                F::Vec::store_complex::<IS_FORWARD>(simd, output, i, s0_r + s2_r, s0_i + s2_i);
                F::Vec::store_complex::<IS_FORWARD>(simd, output, i + 8, s0_r - s2_r, s0_i - s2_i);
                F::Vec::store_complex::<IS_FORWARD>(simd, output, i + 4, s1_r + s3_i, s1_i - s3_r);
                F::Vec::store_complex::<IS_FORWARD>(simd, output, i + 12, s1_r - s3_i, s1_i + s3_r);
                i += lanes;
            }
        },
    )
}

#[inline(never)]
pub(crate) fn execute_cfft_order_5<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
    w_r: &[F],
    w_i: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = F::LANES;
            let inv_sqrt2 = F::Vec::splat(simd, F::INV_SQRT2);
            let mut tmp_r = [F::ZERO; 32];
            let mut tmp_i = [F::ZERO; 32];

            let mut index = 0;
            while index < 4 {
                let (a_r, a_i) = F::Vec::load_complex::<IS_FORWARD>(simd, input, index);
                let (b_r, b_i) = F::Vec::load_complex::<IS_FORWARD>(simd, input, index + 16);
                let t0_r = a_r + b_r;
                let t0_i = a_i + b_i;
                let t1_r = a_r - b_r;
                let t1_i = a_i - b_i;

                let (a_r, a_i) = F::Vec::load_complex::<IS_FORWARD>(simd, input, index + 8);
                let (b_r, b_i) = F::Vec::load_complex::<IS_FORWARD>(simd, input, index + 24);
                let t2_r = a_r + b_r;
                let t2_i = a_i + b_i;
                let t3_r = a_r - b_r;
                let t3_i = a_i - b_i;

                let y00_r = t0_r + t2_r;
                let y00_i = t0_i + t2_i;
                let y01_r = t1_r + t3_i;
                let y01_i = t1_i - t3_r;
                let y02_r = t0_r - t2_r;
                let y02_i = t0_i - t2_i;
                let y03_r = t1_r - t3_i;
                let y03_i = t1_i + t3_r;

                let (a_r, a_i) = F::Vec::load_complex::<IS_FORWARD>(simd, input, index + 4);
                let (b_r, b_i) = F::Vec::load_complex::<IS_FORWARD>(simd, input, index + 20);
                let u0_r = a_r + b_r;
                let u0_i = a_i + b_i;
                let u1_r = a_r - b_r;
                let u1_i = a_i - b_i;

                let (a_r, a_i) = F::Vec::load_complex::<IS_FORWARD>(simd, input, index + 12);
                let (b_r, b_i) = F::Vec::load_complex::<IS_FORWARD>(simd, input, index + 28);
                let u2_r = a_r + b_r;
                let u2_i = a_i + b_i;
                let u3_r = a_r - b_r;
                let u3_i = a_i - b_i;

                let y10_r = u0_r + u2_r;
                let y10_i = u0_i + u2_i;
                let y11_r = u1_r + u3_i;
                let y11_i = u1_i - u3_r;
                let y12_r = u0_r - u2_r;
                let y12_i = u0_i - u2_i;
                let y13_r = u1_r - u3_i;
                let y13_i = u1_i + u3_r;

                let v0_r = y10_r;
                let v0_i = y10_i;
                let v1_r = (y11_r + y11_i) * inv_sqrt2;
                let v1_i = (y11_i - y11_r) * inv_sqrt2;
                let v2_r = y12_i;
                let v2_i_neg = y12_r;
                let v3_r = (y13_i - y13_r) * inv_sqrt2;
                let v3_i_neg = (y13_r + y13_i) * inv_sqrt2;

                let z00_r = y00_r + v0_r;
                let z00_i = y00_i + v0_i;
                let z01_r = y01_r + v1_r;
                let z01_i = y01_i + v1_i;
                let z02_r = y02_r + v2_r;
                let z02_i = y02_i - v2_i_neg;
                let z03_r = y03_r + v3_r;
                let z03_i = y03_i - v3_i_neg;

                let z10_r = y00_r - v0_r;
                let z10_i = y00_i - v0_i;
                let z11_r = y01_r - v1_r;
                let z11_i = y01_i - v1_i;
                let z12_r = y02_r - v2_r;
                let z12_i = y02_i + v2_i_neg;
                let z13_r = y03_r - v3_r;
                let z13_i = y03_i + v3_i_neg;

                let lower_r0 = z00_r.interleave_low(z10_r);
                let upper_r0 = z00_r.interleave_high(z10_r);
                let lower_r1 = z01_r.interleave_low(z11_r);
                let upper_r1 = z01_r.interleave_high(z11_r);
                let lower_r2 = z02_r.interleave_low(z12_r);
                let upper_r2 = z02_r.interleave_high(z12_r);
                let lower_r3 = z03_r.interleave_low(z13_r);
                let upper_r3 = z03_r.interleave_high(z13_r);

                let lower_i0 = z00_i.interleave_low(z10_i);
                let upper_i0 = z00_i.interleave_high(z10_i);
                let lower_i1 = z01_i.interleave_low(z11_i);
                let upper_i1 = z01_i.interleave_high(z11_i);
                let lower_i2 = z02_i.interleave_low(z12_i);
                let upper_i2 = z02_i.interleave_high(z12_i);
                let lower_i3 = z03_i.interleave_low(z13_i);
                let upper_i3 = z03_i.interleave_high(z13_i);

                let base = index * 8;
                F::Vec::store_interleaved4(
                    simd, lower_r0, lower_r1, lower_r2, lower_r3, &mut tmp_r, base,
                );
                F::Vec::store_interleaved4(
                    simd,
                    upper_r0,
                    upper_r1,
                    upper_r2,
                    upper_r3,
                    &mut tmp_r,
                    base + lanes * 4,
                );
                F::Vec::store_interleaved4(
                    simd, lower_i0, lower_i1, lower_i2, lower_i3, &mut tmp_i, base,
                );
                F::Vec::store_interleaved4(
                    simd,
                    upper_i0,
                    upper_i1,
                    upper_i2,
                    upper_i3,
                    &mut tmp_i,
                    base + lanes * 4,
                );

                index += lanes;
            }

            let mut k = 0;
            while k < 8 {
                let r1 = F::Vec::load(simd, &tmp_r, 8 + k);
                let i1 = F::Vec::load(simd, &tmp_i, 8 + k);
                let w1_r = F::Vec::load(simd, w_r, k);
                let w1_i = F::Vec::load(simd, w_i, k);
                let t1_r = w1_i.nmadd(i1, r1 * w1_r);
                let t1_i = i1.madd(w1_r, r1 * w1_i);

                let r3 = F::Vec::load(simd, &tmp_r, 24 + k);
                let i3 = F::Vec::load(simd, &tmp_i, 24 + k);
                let w3_r = F::Vec::load(simd, w_r, 16 + k);
                let w3_i = F::Vec::load(simd, w_i, 16 + k);
                let t3_r = w3_i.nmadd(i3, r3 * w3_r);
                let t3_i = i3.madd(w3_r, r3 * w3_i);

                let s2_r = t1_r + t3_r;
                let s2_i = t1_i + t3_i;
                let s3_r = t1_r - t3_r;
                let s3_i = t1_i - t3_i;

                let r2 = F::Vec::load(simd, &tmp_r, 16 + k);
                let i2 = F::Vec::load(simd, &tmp_i, 16 + k);
                let w2_r = F::Vec::load(simd, w_r, 8 + k);
                let w2_i = F::Vec::load(simd, w_i, 8 + k);
                let t2_r = w2_i.nmadd(i2, r2 * w2_r);
                let t2_i = i2.madd(w2_r, r2 * w2_i);

                let r0 = F::Vec::load(simd, &tmp_r, k);
                let i0 = F::Vec::load(simd, &tmp_i, k);
                let s0_r = r0 + t2_r;
                let s0_i = i0 + t2_i;
                let s1_r = r0 - t2_r;
                let s1_i = i0 - t2_i;

                F::Vec::store_complex::<IS_FORWARD>(simd, output, k, s0_r + s2_r, s0_i + s2_i);
                F::Vec::store_complex::<IS_FORWARD>(simd, output, k + 8, s1_r + s3_i, s1_i - s3_r);
                F::Vec::store_complex::<IS_FORWARD>(simd, output, k + 16, s0_r - s2_r, s0_i - s2_i);
                F::Vec::store_complex::<IS_FORWARD>(simd, output, k + 24, s1_r - s3_i, s1_i + s3_r);
                k += lanes;
            }
        },
    )
}
