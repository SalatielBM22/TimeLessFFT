// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Fused L1-resident `RFFT N = 128` (`cfft_order = 6`, `f32`) codelets.
//!
//! Eliminates the generic layout dispatch in `execute_cfft_order_6_*` and
//! fuses the factored 8-op RFFT post/pre butterfly into the same
//! `simd.vectorize` region with disjoint `noalias` buffers and zero inner
//! layout branches.

use fearless_simd::Simd;

use crate::kernels::l1_codelets::{
    load_soa_r8, order6_128_pass1_store, order6_128_pass2_compute, order6_256_core,
    order6_lane4_pass1_store, order6_lane4_pass2_compute, store_soa_r8,
};
use crate::simd::{ComplexSlot, FloatSimd, SimdVec, SlotVec};
use crate::types::{Complex, ComplexIn, ComplexOut, Float};

#[inline(always)]
fn load_interleaved_r8<
    const IS_FORWARD: bool,
    const OFFSET: usize,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    s: &[F; 128],
) -> [(V, V); 8] {
    let two_l = V::LANES * 2;
    let ld = |k: usize| {
        let base = (k * 8 + OFFSET) * 2;
        V::load_interleaved_slice::<IS_FORWARD>(simd, &s[base..base + two_l])
    };
    [ld(0), ld(1), ld(2), ld(3), ld(4), ld(5), ld(6), ld(7)]
}

#[inline(always)]
fn store_interleaved_r8<
    const IS_FORWARD: bool,
    const OFFSET: usize,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    s: &mut [F; 128],
    z: [(V, V); 8],
) {
    let two_l = V::LANES * 2;
    let mut st = |k: usize, r: V, i: V| {
        let base = (k * 8 + OFFSET) * 2;
        r.store_interleaved_slice::<IS_FORWARD>(i, &mut s[base..base + two_l]);
    };
    st(0, z[0].0, z[0].1);
    st(1, z[1].0, z[1].1);
    st(2, z[2].0, z[2].1);
    st(3, z[3].0, z[3].1);
    st(4, z[4].0, z[4].1);
    st(5, z[5].0, z[5].1);
    st(6, z[6].0, z[6].1);
    st(7, z[7].0, z[7].1);
}

#[inline(always)]
fn rfft_fwd_bf_factored<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    r1: V,
    i1: V,
    r2_raw: V,
    i2_raw: V,
    wb: &[F],
) -> ((V, V), (V, V)) {
    let lanes = V::LANES;
    let r2 = r2_raw.reverse(simd);
    let i2 = i2_raw.reverse(simd);
    let (wc_s, ws_s) = wb.split_at(lanes);
    let wc = V::load_slice(simd, wc_s);
    let ws = V::load_slice(simd, ws_s);
    let si = i1 + i2;
    let dr = r1 - r2;
    let t_re = dr.nmadd(ws, si * wc);
    let t_im = dr.madd(wc, si * ws);
    let xr_k = r1 + t_re;
    let xr_m = r2 - t_re;
    let xi_k = i1 - t_im;
    let xi_m = i2 - t_im;
    ((xr_k, xi_k), (xr_m.reverse(simd), xi_m.reverse(simd)))
}

#[inline(always)]
fn rfft_bwd_bf_factored<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    r1: V,
    i1: V,
    r2_raw: V,
    i2_raw: V,
    wb: &[F],
) -> ((V, V), (V, V)) {
    let lanes = V::LANES;
    let r2 = r2_raw.reverse(simd);
    let i2 = i2_raw.reverse(simd);
    let (wc_s, ws_s) = wb.split_at(lanes);
    let wc = V::load_slice(simd, wc_s);
    let ws = V::load_slice(simd, ws_s);
    let si = i1 + i2;
    let dr = r1 - r2;
    let t_re = dr.madd(ws, si * wc);
    let t_im = si.nmadd(ws, dr * wc);
    let zr_k = r1 - t_re;
    let zr_m = r2 + t_re;
    let zi_k = i1 + t_im;
    let zi_m = i2 + t_im;
    ((zr_k, zi_k), (zr_m.reverse(simd), zi_m.reverse(simd)))
}

#[inline(always)]
fn post_soa_to_soa_64<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_re: &[F; 64],
    in_im: &[F; 64],
    out_re: &mut [F; 65],
    out_im: &mut [F; 65],
    rfft_w: &[F; 64],
) {
    let r0 = in_re[0];
    let i0 = in_im[0];
    out_re[0] = r0 + i0;
    out_im[0] = F::ZERO;
    out_re[64] = r0 - i0;
    out_im[64] = F::ZERO;

    let lanes = V::LANES;
    let pair = lanes << 1;
    let num_blocks = 32 / lanes;
    let mut b = 0usize;
    while b < num_blocks {
        let k = b * lanes + 1;
        let m = 64 - k - lanes + 1;
        let r1 = V::load_slice(simd, &in_re[k..k + lanes]);
        let i1 = V::load_slice(simd, &in_im[k..k + lanes]);
        let r2 = V::load_slice(simd, &in_re[m..m + lanes]);
        let i2 = V::load_slice(simd, &in_im[m..m + lanes]);
        let ((xr_k, xi_k), (xr_m, xi_m)) = rfft_fwd_bf_factored::<S, F, V>(
            simd,
            r1,
            i1,
            r2,
            i2,
            &rfft_w[b * pair..(b + 1) * pair],
        );
        xr_k.store_slice_at(&mut out_re[k..k + lanes]);
        xi_k.store_slice_at(&mut out_im[k..k + lanes]);
        xr_m.store_slice_at(&mut out_re[m..m + lanes]);
        xi_m.store_slice_at(&mut out_im[m..m + lanes]);
        b += 1;
    }
}

#[inline(always)]
fn post_soa_to_aos_64<S: Simd, F: Float, V: SimdVec<S, F>, T: ComplexSlot<F>>(
    simd: S,
    in_re: &[F; 64],
    in_im: &[F; 64],
    out: &mut [T; 65],
    rfft_w: &[F; 64],
) {
    let r0 = in_re[0];
    let i0 = in_im[0];
    out[0] = T::from_complex(Complex::new(r0 + i0, F::ZERO));
    out[64] = T::from_complex(Complex::new(r0 - i0, F::ZERO));

    let lanes = V::LANES;
    let pair = lanes << 1;
    let num_blocks = 32 / lanes;
    let mut b = 0usize;
    while b < num_blocks {
        let k = b * lanes + 1;
        let m = 64 - k - lanes + 1;
        let r1 = V::load_slice(simd, &in_re[k..k + lanes]);
        let i1 = V::load_slice(simd, &in_im[k..k + lanes]);
        let r2 = V::load_slice(simd, &in_re[m..m + lanes]);
        let i2 = V::load_slice(simd, &in_im[m..m + lanes]);
        let ((xr_k, xi_k), (xr_m, xi_m)) = rfft_fwd_bf_factored::<S, F, V>(
            simd,
            r1,
            i1,
            r2,
            i2,
            &rfft_w[b * pair..(b + 1) * pair],
        );
        xr_k.store_slots(xi_k, &mut out[k..k + lanes]);
        xr_m.store_slots(xi_m, &mut out[m..m + lanes]);
        b += 1;
    }
}

#[inline(always)]
fn pre_soa_to_soa_64<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_re: &[F; 65],
    in_im: &[F; 65],
    out_re: &mut [F; 64],
    out_im: &mut [F; 64],
    rfft_w: &[F; 64],
) {
    let r0 = in_re[0];
    let r_nyq = in_re[64];
    out_re[0] = (r0 + r_nyq) * F::HALF;
    out_im[0] = (r0 - r_nyq) * F::HALF;

    let lanes = V::LANES;
    let pair = lanes << 1;
    let num_blocks = 32 / lanes;
    let mut b = 0usize;
    while b < num_blocks {
        let k = b * lanes + 1;
        let m = 64 - k - lanes + 1;
        let r1 = V::load_slice(simd, &in_re[k..k + lanes]);
        let i1 = V::load_slice(simd, &in_im[k..k + lanes]);
        let r2 = V::load_slice(simd, &in_re[m..m + lanes]);
        let i2 = V::load_slice(simd, &in_im[m..m + lanes]);
        let ((zr_k, zi_k), (zr_m, zi_m)) = rfft_bwd_bf_factored::<S, F, V>(
            simd,
            r1,
            i1,
            r2,
            i2,
            &rfft_w[b * pair..(b + 1) * pair],
        );
        zr_k.store_slice_at(&mut out_re[k..k + lanes]);
        zi_k.store_slice_at(&mut out_im[k..k + lanes]);
        zr_m.store_slice_at(&mut out_re[m..m + lanes]);
        zi_m.store_slice_at(&mut out_im[m..m + lanes]);
        b += 1;
    }
}

#[inline(always)]
fn pre_aos_to_soa_64<S: Simd, F: Float, V: SimdVec<S, F>, T: ComplexSlot<F>>(
    simd: S,
    input: &[T; 65],
    out_re: &mut [F; 64],
    out_im: &mut [F; 64],
    rfft_w: &[F; 64],
) {
    let r0 = input[0].to_complex().re;
    let r_nyq = input[64].to_complex().re;
    out_re[0] = (r0 + r_nyq) * F::HALF;
    out_im[0] = (r0 - r_nyq) * F::HALF;

    let lanes = V::LANES;
    let pair = lanes << 1;
    let num_blocks = 32 / lanes;
    let mut b = 0usize;
    while b < num_blocks {
        let k = b * lanes + 1;
        let m = 64 - k - lanes + 1;
        let (r1, i1) = V::load_slots(simd, &input[k..k + lanes]);
        let (r2, i2) = V::load_slots(simd, &input[m..m + lanes]);
        let ((zr_k, zi_k), (zr_m, zi_m)) = rfft_bwd_bf_factored::<S, F, V>(
            simd,
            r1,
            i1,
            r2,
            i2,
            &rfft_w[b * pair..(b + 1) * pair],
        );
        zr_k.store_slice_at(&mut out_re[k..k + lanes]);
        zi_k.store_slice_at(&mut out_im[k..k + lanes]);
        zr_m.store_slice_at(&mut out_re[m..m + lanes]);
        zi_m.store_slice_at(&mut out_im[m..m + lanes]);
        b += 1;
    }
}

// ============================================================================
// 128-bit (NEON / SSE4.2 f32x4) fused RFFT N = 128
// ============================================================================

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn rfft_order_7_fwd_128_soa<S: Simd, F: FloatSimd<S>>(
    simd: S,
    cfft_w: &[F; 112],
    rfft_w: &[F; 64],
    input: &[F; 128],
    buf_re: &mut [F; 64],
    buf_im: &mut [F; 64],
    out_re: &mut [F; 65],
    out_im: &mut [F; 65],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let mut tmp_r = [F::ZERO; 64];
            let mut tmp_i = [F::ZERO; 64];

            let x0 = load_interleaved_r8::<true, 0, S, F, F::Vec>(simd, input);
            order6_128_pass1_store::<0, S, F>(simd, x0, &mut tmp_r, &mut tmp_i);
            let x1 = load_interleaved_r8::<true, 4, S, F, F::Vec>(simd, input);
            order6_128_pass1_store::<4, S, F>(simd, x1, &mut tmp_r, &mut tmp_i);

            let z0 = order6_128_pass2_compute::<0, 0, S, F>(simd, &tmp_r, &tmp_i, cfft_w);
            store_soa_r8::<true, 0, S, F, F::Vec>(buf_re, buf_im, z0);
            let z1 = order6_128_pass2_compute::<4, 56, S, F>(simd, &tmp_r, &tmp_i, cfft_w);
            store_soa_r8::<true, 4, S, F, F::Vec>(buf_re, buf_im, z1);

            post_soa_to_soa_64::<S, F, F::Vec>(simd, buf_re, buf_im, out_re, out_im, rfft_w);
        },
    )
}

#[inline(never)]
fn rfft_order_7_fwd_128_aos<S: Simd, F: FloatSimd<S>, T: ComplexSlot<F>>(
    simd: S,
    cfft_w: &[F; 112],
    rfft_w: &[F; 64],
    input: &[F; 128],
    buf_re: &mut [F; 64],
    buf_im: &mut [F; 64],
    out: &mut [T; 65],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let mut tmp_r = [F::ZERO; 64];
            let mut tmp_i = [F::ZERO; 64];

            let x0 = load_interleaved_r8::<true, 0, S, F, F::Vec>(simd, input);
            order6_128_pass1_store::<0, S, F>(simd, x0, &mut tmp_r, &mut tmp_i);
            let x1 = load_interleaved_r8::<true, 4, S, F, F::Vec>(simd, input);
            order6_128_pass1_store::<4, S, F>(simd, x1, &mut tmp_r, &mut tmp_i);

            let z0 = order6_128_pass2_compute::<0, 0, S, F>(simd, &tmp_r, &tmp_i, cfft_w);
            store_soa_r8::<true, 0, S, F, F::Vec>(buf_re, buf_im, z0);
            let z1 = order6_128_pass2_compute::<4, 56, S, F>(simd, &tmp_r, &tmp_i, cfft_w);
            store_soa_r8::<true, 4, S, F, F::Vec>(buf_re, buf_im, z1);

            post_soa_to_aos_64::<S, F, F::Vec, _>(simd, buf_re, buf_im, out, rfft_w);
        },
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn rfft_order_7_inv_128_soa<S: Simd, F: FloatSimd<S>>(
    simd: S,
    cfft_w: &[F; 112],
    rfft_w: &[F; 64],
    in_re: &[F; 65],
    in_im: &[F; 65],
    buf_re: &mut [F; 64],
    buf_im: &mut [F; 64],
    output: &mut [F; 128],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            pre_soa_to_soa_64::<S, F, F::Vec>(simd, in_re, in_im, buf_re, buf_im, rfft_w);

            let mut tmp_r = [F::ZERO; 64];
            let mut tmp_i = [F::ZERO; 64];
            let x0 = load_soa_r8::<false, 0, S, F, F::Vec>(simd, buf_re, buf_im);
            order6_128_pass1_store::<0, S, F>(simd, x0, &mut tmp_r, &mut tmp_i);
            let x1 = load_soa_r8::<false, 4, S, F, F::Vec>(simd, buf_re, buf_im);
            order6_128_pass1_store::<4, S, F>(simd, x1, &mut tmp_r, &mut tmp_i);

            let z0 = order6_128_pass2_compute::<0, 0, S, F>(simd, &tmp_r, &tmp_i, cfft_w);
            store_interleaved_r8::<false, 0, S, F, F::Vec>(output, z0);
            let z1 = order6_128_pass2_compute::<4, 56, S, F>(simd, &tmp_r, &tmp_i, cfft_w);
            store_interleaved_r8::<false, 4, S, F, F::Vec>(output, z1);
        },
    )
}

#[inline(never)]
fn rfft_order_7_inv_128_aos<S: Simd, F: FloatSimd<S>, T: ComplexSlot<F>>(
    simd: S,
    cfft_w: &[F; 112],
    rfft_w: &[F; 64],
    input: &[T; 65],
    buf_re: &mut [F; 64],
    buf_im: &mut [F; 64],
    output: &mut [F; 128],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            pre_aos_to_soa_64::<S, F, F::Vec, _>(simd, input, buf_re, buf_im, rfft_w);

            let mut tmp_r = [F::ZERO; 64];
            let mut tmp_i = [F::ZERO; 64];
            let x0 = load_soa_r8::<false, 0, S, F, F::Vec>(simd, buf_re, buf_im);
            order6_128_pass1_store::<0, S, F>(simd, x0, &mut tmp_r, &mut tmp_i);
            let x1 = load_soa_r8::<false, 4, S, F, F::Vec>(simd, buf_re, buf_im);
            order6_128_pass1_store::<4, S, F>(simd, x1, &mut tmp_r, &mut tmp_i);

            let z0 = order6_128_pass2_compute::<0, 0, S, F>(simd, &tmp_r, &tmp_i, cfft_w);
            store_interleaved_r8::<false, 0, S, F, F::Vec>(output, z0);
            let z1 = order6_128_pass2_compute::<4, 56, S, F>(simd, &tmp_r, &tmp_i, cfft_w);
            store_interleaved_r8::<false, 4, S, F, F::Vec>(output, z1);
        },
    )
}

// ============================================================================
// 256-bit (AVX2 f32x8) fused RFFT N = 128
// ============================================================================

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn rfft_order_7_fwd_256_soa<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    cfft_w: &[F; 112],
    rfft_w: &[F; 64],
    input: &[F; 128],
    buf_re: &mut [F; 64],
    buf_im: &mut [F; 64],
    out_re: &mut [F; 65],
    out_im: &mut [F; 65],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let x = load_interleaved_r8::<true, 0, S, F, V>(simd, input);
            let z = order6_256_core::<S, F, V>(simd, cfft_w, x);
            store_soa_r8::<true, 0, S, F, V>(buf_re, buf_im, z);
            post_soa_to_soa_64::<S, F, V>(simd, buf_re, buf_im, out_re, out_im, rfft_w);
        },
    )
}

#[inline(never)]
fn rfft_order_7_fwd_256_aos<S: Simd, F: Float, V: SimdVec<S, F>, T: ComplexSlot<F>>(
    simd: S,
    cfft_w: &[F; 112],
    rfft_w: &[F; 64],
    input: &[F; 128],
    buf_re: &mut [F; 64],
    buf_im: &mut [F; 64],
    out: &mut [T; 65],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let x = load_interleaved_r8::<true, 0, S, F, V>(simd, input);
            let z = order6_256_core::<S, F, V>(simd, cfft_w, x);
            store_soa_r8::<true, 0, S, F, V>(buf_re, buf_im, z);
            post_soa_to_aos_64::<S, F, V, _>(simd, buf_re, buf_im, out, rfft_w);
        },
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn rfft_order_7_inv_256_soa<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    cfft_w: &[F; 112],
    rfft_w: &[F; 64],
    in_re: &[F; 65],
    in_im: &[F; 65],
    buf_re: &mut [F; 64],
    buf_im: &mut [F; 64],
    output: &mut [F; 128],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            pre_soa_to_soa_64::<S, F, V>(simd, in_re, in_im, buf_re, buf_im, rfft_w);
            let x = load_soa_r8::<false, 0, S, F, V>(simd, buf_re, buf_im);
            let z = order6_256_core::<S, F, V>(simd, cfft_w, x);
            store_interleaved_r8::<false, 0, S, F, V>(output, z);
        },
    )
}

#[inline(never)]
fn rfft_order_7_inv_256_aos<S: Simd, F: Float, V: SimdVec<S, F>, T: ComplexSlot<F>>(
    simd: S,
    cfft_w: &[F; 112],
    rfft_w: &[F; 64],
    input: &[T; 65],
    buf_re: &mut [F; 64],
    buf_im: &mut [F; 64],
    output: &mut [F; 128],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            pre_aos_to_soa_64::<S, F, V, _>(simd, input, buf_re, buf_im, rfft_w);
            let x = load_soa_r8::<false, 0, S, F, V>(simd, buf_re, buf_im);
            let z = order6_256_core::<S, F, V>(simd, cfft_w, x);
            store_interleaved_r8::<false, 0, S, F, V>(output, z);
        },
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn rfft_order_7_fwd_256_lane4_soa<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    cfft_w: &[F; 112],
    rfft_w: &[F; 64],
    input: &[F; 128],
    buf_re: &mut [F; 64],
    buf_im: &mut [F; 64],
    out_re: &mut [F; 65],
    out_im: &mut [F; 65],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let mut tmp_r = [F::ZERO; 64];
            let mut tmp_i = [F::ZERO; 64];

            let x0 = load_interleaved_r8::<true, 0, S, F, V>(simd, input);
            order6_lane4_pass1_store::<0, S, F, V>(simd, x0, &mut tmp_r, &mut tmp_i);
            let x1 = load_interleaved_r8::<true, 4, S, F, V>(simd, input);
            order6_lane4_pass1_store::<4, S, F, V>(simd, x1, &mut tmp_r, &mut tmp_i);

            let z0 = order6_lane4_pass2_compute::<0, 0, S, F, V>(simd, &tmp_r, &tmp_i, cfft_w);
            store_soa_r8::<true, 0, S, F, V>(buf_re, buf_im, z0);
            let z1 = order6_lane4_pass2_compute::<4, 56, S, F, V>(simd, &tmp_r, &tmp_i, cfft_w);
            store_soa_r8::<true, 4, S, F, V>(buf_re, buf_im, z1);

            post_soa_to_soa_64::<S, F, V>(simd, buf_re, buf_im, out_re, out_im, rfft_w);
        },
    )
}

#[inline(never)]
fn rfft_order_7_fwd_256_lane4_aos<S: Simd, F: Float, V: SimdVec<S, F>, T: ComplexSlot<F>>(
    simd: S,
    cfft_w: &[F; 112],
    rfft_w: &[F; 64],
    input: &[F; 128],
    buf_re: &mut [F; 64],
    buf_im: &mut [F; 64],
    out: &mut [T; 65],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let mut tmp_r = [F::ZERO; 64];
            let mut tmp_i = [F::ZERO; 64];

            let x0 = load_interleaved_r8::<true, 0, S, F, V>(simd, input);
            order6_lane4_pass1_store::<0, S, F, V>(simd, x0, &mut tmp_r, &mut tmp_i);
            let x1 = load_interleaved_r8::<true, 4, S, F, V>(simd, input);
            order6_lane4_pass1_store::<4, S, F, V>(simd, x1, &mut tmp_r, &mut tmp_i);

            let z0 = order6_lane4_pass2_compute::<0, 0, S, F, V>(simd, &tmp_r, &tmp_i, cfft_w);
            store_soa_r8::<true, 0, S, F, V>(buf_re, buf_im, z0);
            let z1 = order6_lane4_pass2_compute::<4, 56, S, F, V>(simd, &tmp_r, &tmp_i, cfft_w);
            store_soa_r8::<true, 4, S, F, V>(buf_re, buf_im, z1);

            post_soa_to_aos_64::<S, F, V, _>(simd, buf_re, buf_im, out, rfft_w);
        },
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn rfft_order_7_inv_256_lane4_soa<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    cfft_w: &[F; 112],
    rfft_w: &[F; 64],
    in_re: &[F; 65],
    in_im: &[F; 65],
    buf_re: &mut [F; 64],
    buf_im: &mut [F; 64],
    output: &mut [F; 128],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let mut tmp_r = [F::ZERO; 64];
            let mut tmp_i = [F::ZERO; 64];

            pre_soa_to_soa_64::<S, F, V>(simd, in_re, in_im, buf_re, buf_im, rfft_w);
            let x0 = load_soa_r8::<false, 0, S, F, V>(simd, buf_re, buf_im);
            order6_lane4_pass1_store::<0, S, F, V>(simd, x0, &mut tmp_r, &mut tmp_i);
            let x1 = load_soa_r8::<false, 4, S, F, V>(simd, buf_re, buf_im);
            order6_lane4_pass1_store::<4, S, F, V>(simd, x1, &mut tmp_r, &mut tmp_i);

            let z0 = order6_lane4_pass2_compute::<0, 0, S, F, V>(simd, &tmp_r, &tmp_i, cfft_w);
            store_interleaved_r8::<false, 0, S, F, V>(output, z0);
            let z1 = order6_lane4_pass2_compute::<4, 56, S, F, V>(simd, &tmp_r, &tmp_i, cfft_w);
            store_interleaved_r8::<false, 4, S, F, V>(output, z1);
        },
    )
}

#[inline(never)]
fn rfft_order_7_inv_256_lane4_aos<S: Simd, F: Float, V: SimdVec<S, F>, T: ComplexSlot<F>>(
    simd: S,
    cfft_w: &[F; 112],
    rfft_w: &[F; 64],
    input: &[T; 65],
    buf_re: &mut [F; 64],
    buf_im: &mut [F; 64],
    output: &mut [F; 128],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let mut tmp_r = [F::ZERO; 64];
            let mut tmp_i = [F::ZERO; 64];

            pre_aos_to_soa_64::<S, F, V, _>(simd, input, buf_re, buf_im, rfft_w);
            let x0 = load_soa_r8::<false, 0, S, F, V>(simd, buf_re, buf_im);
            order6_lane4_pass1_store::<0, S, F, V>(simd, x0, &mut tmp_r, &mut tmp_i);
            let x1 = load_soa_r8::<false, 4, S, F, V>(simd, buf_re, buf_im);
            order6_lane4_pass1_store::<4, S, F, V>(simd, x1, &mut tmp_r, &mut tmp_i);

            let z0 = order6_lane4_pass2_compute::<0, 0, S, F, V>(simd, &tmp_r, &tmp_i, cfft_w);
            store_interleaved_r8::<false, 0, S, F, V>(output, z0);
            let z1 = order6_lane4_pass2_compute::<4, 56, S, F, V>(simd, &tmp_r, &tmp_i, cfft_w);
            store_interleaved_r8::<false, 4, S, F, V>(output, z1);
        },
    )
}

/// Dispatch fused `RFFT N = 128` forward (`f32` 128/256-bit and `f64` 256-bit). Returns `true` if handled.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_rfft_order_7_fwd<S: Simd, F: FloatSimd<S>>(
    simd: S,
    use_256: bool,
    cfft_w: &[F],
    rfft_w: &[F],
    input: &[F],
    buf_re: &mut [F],
    buf_im: &mut [F],
    output: &mut ComplexOut<'_, F>,
) -> bool {
    let can_256_8 = use_256 && <F::Vec256 as SimdVec<S, F>>::LANES == 8;
    let can_256_4 = use_256 && <F::Vec256 as SimdVec<S, F>>::LANES == 4;
    let can_128_4 = !use_256 && <F::Vec as SimdVec<S, F>>::LANES == 4;
    if !(can_256_8 || can_256_4 || can_128_4) {
        return false;
    }
    let cfft_w: &[F; 112] = (&cfft_w[..112]).try_into().unwrap();
    let rfft_w: &[F; 64] = (&rfft_w[..64]).try_into().unwrap();
    let inp: &[F; 128] = (&input[..128]).try_into().unwrap();
    let br: &mut [F; 64] = (&mut buf_re[..64]).try_into().unwrap();
    let bi: &mut [F; 64] = (&mut buf_im[..64]).try_into().unwrap();
    // One body for both array-of-pairs layouts (`Complex<F>` / interleaved `[F; 2]`, #42).
    macro_rules! pairs_arm {
        ($pairs:expr) => {{
            let out = $pairs;
            let out: &mut [_; 65] = (&mut out[..65]).try_into().unwrap();
            if can_256_8 {
                rfft_order_7_fwd_256_aos::<S, F, F::Vec256, _>(
                    simd, cfft_w, rfft_w, inp, br, bi, out,
                );
            } else if can_256_4 {
                rfft_order_7_fwd_256_lane4_aos::<S, F, F::Vec256, _>(
                    simd, cfft_w, rfft_w, inp, br, bi, out,
                );
            } else {
                rfft_order_7_fwd_128_aos::<S, F, _>(simd, cfft_w, rfft_w, inp, br, bi, out);
            }
            true
        }};
    }
    match output {
        ComplexOut::SoA(ro, io) => {
            let ro: &mut [F; 65] = (&mut ro[..65]).try_into().unwrap();
            let io: &mut [F; 65] = (&mut io[..65]).try_into().unwrap();
            if can_256_8 {
                rfft_order_7_fwd_256_soa::<S, F, F::Vec256>(
                    simd, cfft_w, rfft_w, inp, br, bi, ro, io,
                );
            } else if can_256_4 {
                rfft_order_7_fwd_256_lane4_soa::<S, F, F::Vec256>(
                    simd, cfft_w, rfft_w, inp, br, bi, ro, io,
                );
            } else {
                rfft_order_7_fwd_128_soa::<S, F>(simd, cfft_w, rfft_w, inp, br, bi, ro, io);
            }
            true
        }
        ComplexOut::AoS(out) => pairs_arm!(out),
        ComplexOut::Interleaved(s) => pairs_arm!(s.as_chunks_mut::<2>().0),
    }
}

/// Dispatch fused `RFFT N = 128` backward (`f32` 128/256-bit and `f64` 256-bit). Returns `true` if handled.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_rfft_order_7_inv<S: Simd, F: FloatSimd<S>>(
    simd: S,
    use_256: bool,
    cfft_w: &[F],
    rfft_w: &[F],
    input: &ComplexIn<'_, F>,
    buf_re: &mut [F],
    buf_im: &mut [F],
    output: &mut [F],
) -> bool {
    let can_256_8 = use_256 && <F::Vec256 as SimdVec<S, F>>::LANES == 8;
    let can_256_4 = use_256 && <F::Vec256 as SimdVec<S, F>>::LANES == 4;
    let can_128_4 = !use_256 && <F::Vec as SimdVec<S, F>>::LANES == 4;
    if !(can_256_8 || can_256_4 || can_128_4) {
        return false;
    }
    let cfft_w: &[F; 112] = (&cfft_w[..112]).try_into().unwrap();
    let rfft_w: &[F; 64] = (&rfft_w[..64]).try_into().unwrap();
    let out: &mut [F; 128] = (&mut output[..128]).try_into().unwrap();
    let br: &mut [F; 64] = (&mut buf_re[..64]).try_into().unwrap();
    let bi: &mut [F; 64] = (&mut buf_im[..64]).try_into().unwrap();
    // One body for both array-of-pairs layouts (`Complex<F>` / interleaved `[F; 2]`, #42).
    macro_rules! pairs_arm {
        ($pairs:expr) => {{
            let inp = $pairs;
            let inp: &[_; 65] = (&inp[..65]).try_into().unwrap();
            if can_256_8 {
                rfft_order_7_inv_256_aos::<S, F, F::Vec256, _>(
                    simd, cfft_w, rfft_w, inp, br, bi, out,
                );
            } else if can_256_4 {
                rfft_order_7_inv_256_lane4_aos::<S, F, F::Vec256, _>(
                    simd, cfft_w, rfft_w, inp, br, bi, out,
                );
            } else {
                rfft_order_7_inv_128_aos::<S, F, _>(simd, cfft_w, rfft_w, inp, br, bi, out);
            }
            true
        }};
    }
    match input {
        ComplexIn::SoA(ri, ii) => {
            let ri: &[F; 65] = (&ri[..65]).try_into().unwrap();
            let ii: &[F; 65] = (&ii[..65]).try_into().unwrap();
            if can_256_8 {
                rfft_order_7_inv_256_soa::<S, F, F::Vec256>(
                    simd, cfft_w, rfft_w, ri, ii, br, bi, out,
                );
            } else if can_256_4 {
                rfft_order_7_inv_256_lane4_soa::<S, F, F::Vec256>(
                    simd, cfft_w, rfft_w, ri, ii, br, bi, out,
                );
            } else {
                rfft_order_7_inv_128_soa::<S, F>(simd, cfft_w, rfft_w, ri, ii, br, bi, out);
            }
            true
        }
        ComplexIn::AoS(inp) => pairs_arm!(inp),
        ComplexIn::Interleaved(s) => pairs_arm!(s.as_chunks::<2>().0),
    }
}
