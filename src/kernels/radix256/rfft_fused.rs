// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::kernels::split::{seg, seg_mut, tail};
use crate::simd::{ComplexSlot, SimdVec, SlotVec};
use crate::types::{Complex, ComplexIn, Float};

use crate::plan::{CfftState, StageType};

use super::first_pass::{radix4_first_256, radix8_first_256};
use super::stockham::{
    cmul_load_256, complex_in_addr, r8_tw_bfly_256_streaming, radix4_stage_256, radix8_stage_256,
    split_colored_cfft_workspace,
};

#[inline(always)]
fn rfft_unpack_tile_aos_256<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    re1: &[F],
    im1: &[F],
    re2: &[F],
    im2: &[F],
    w_tile: &[F],
    out_k: &mut [impl ComplexSlot<F>],
    out_m: &mut [impl ComplexSlot<F>],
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
        xr_k.store_slots(xi_k, dk);
        xr_m.reverse(simd).store_slots(xi_m.reverse(simd), dm);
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
    out: &mut [impl ComplexSlot<F>],
    k_base: usize,
    m_base: usize,
    b: usize,
) {
    let lanes = V::LANES;
    let pair = lanes << 1;
    let Some(out) = out.get_mut(..=m_base + b) else {
        return;
    };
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
        // Single centre tile per transform; k/m ranges may interleave, so stay index-based.
        let Some(dk) = out.get_mut(k_idx..k_idx + lanes) else {
            return;
        };
        xr_k.store_slots(xi_k, dk);
        let Some(dm) = out.get_mut(m_idx..m_idx + lanes) else {
            return;
        };
        xr_m.reverse(simd).store_slots(xi_m.reverse(simd), dm);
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
    output: &mut [impl ComplexSlot<F>],
    idx_k: usize,
    idx_m: usize,
) {
    let si = i1 + i2;
    let dr = r1 - r2;
    let xr_k = r1 + si * wc - dr * ws;
    let xi_k = i1 - si * ws - dr * wc;
    let xr_m = r2 - si * wc + dr * ws;
    let xi_m = i2 - si * ws - dr * wc;
    output[idx_k] = ComplexSlot::from_complex(Complex::new(xr_k, xi_k));
    output[idx_m] = ComplexSlot::from_complex(Complex::new(xr_m, xi_m));
}

#[inline(never)]
fn radix4_last_256_rfft_fused<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_aosoa: &[F],
    buf_re: &mut [F],
    buf_im: &mut [F],
    output: &mut [impl ComplexSlot<F>],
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
                for ((((c0, c1), c2), c3), wb) in seg(q0, 0, b << 1)
                    .chunks_exact(pair)
                    .zip(seg(q1, 0, b << 1).chunks_exact(pair))
                    .zip(seg(q2, 0, b << 1).chunks_exact(pair))
                    .zip(seg(q3, 0, b << 1).chunks_exact(pair))
                    .zip(seg(w, 0, (b / lanes) * w_step).chunks_exact(w_step))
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
                    tail(q0, l_off),
                    tail(q1, l_off),
                    tail(q2, l_off),
                    tail(q3, l_off),
                    tail(w, l_woff),
                    l_re_all,
                    l_im_all,
                    b,
                    b,
                );
                fill_r4_tile::<S, F, V>(
                    simd,
                    tail(q0, r_off),
                    tail(q1, r_off),
                    tail(q2, r_off),
                    tail(q3, r_off),
                    tail(w, r_woff),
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
                        let Some((out_lo, out_hi)) = output
                            .get_mut(..=n)
                            .and_then(|o| o.split_at_mut_checked(half_n_c))
                        else {
                            return;
                        };
                        let out_k = seg_mut(out_lo, k1_base, b);
                        let out_m = seg_mut(out_hi, m1_base.wrapping_sub(half_n_c), b);
                        rfft_unpack_tile_aos_256::<S, F, V>(
                            simd,
                            lr_m,
                            li_m,
                            rr_mir,
                            ri_mir,
                            seg(rfft_w_k0, k1_base << 1, b << 1),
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
                        let Some((out_lo, out_hi)) = output
                            .get_mut(..=n)
                            .and_then(|o| o.split_at_mut_checked(half_n_c))
                        else {
                            return;
                        };
                        let out_k = seg_mut(out_lo, k2_base, b);
                        let out_m = seg_mut(out_hi, m2_base.wrapping_sub(half_n_c), b);
                        rfft_unpack_tile_aos_256::<S, F, V>(
                            simd,
                            rr_m,
                            ri_m,
                            lr_mir,
                            li_mir,
                            seg(rfft_w, w2_base, b << 1),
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
                            seg(rfft_w, w2_base, b << 1),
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

            output[0] = ComplexSlot::from_complex(Complex::new(z0_r + z0_i, F::ZERO));
            output[n] = ComplexSlot::from_complex(Complex::new(z0_r - z0_i, F::ZERO));
        },
    )
}

#[inline(never)]
fn radix8_last_256_rfft_fused<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_aosoa: &[F],
    buf_re: &mut [F],
    buf_im: &mut [F],
    output: &mut [impl ComplexSlot<F>],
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
                for ((((((((c0, c1), c2), c3), c4), c5), c6), c7), wb) in seg(q0, 0, b << 1)
                    .chunks_exact(pair)
                    .zip(seg(q1, 0, b << 1).chunks_exact(pair))
                    .zip(seg(q2, 0, b << 1).chunks_exact(pair))
                    .zip(seg(q3, 0, b << 1).chunks_exact(pair))
                    .zip(seg(q4, 0, b << 1).chunks_exact(pair))
                    .zip(seg(q5, 0, b << 1).chunks_exact(pair))
                    .zip(seg(q6, 0, b << 1).chunks_exact(pair))
                    .zip(seg(q7, 0, b << 1).chunks_exact(pair))
                    .zip(seg(w, 0, (b / lanes) * w_step).chunks_exact(w_step))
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
                    tail(q0, l_off),
                    tail(q1, l_off),
                    tail(q2, l_off),
                    tail(q3, l_off),
                    tail(q4, l_off),
                    tail(q5, l_off),
                    tail(q6, l_off),
                    tail(q7, l_off),
                    tail(w, l_woff),
                    l_re_all,
                    l_im_all,
                    b,
                    b,
                );
                fill_r8_tile::<S, F, V>(
                    simd,
                    tail(q0, r_off),
                    tail(q1, r_off),
                    tail(q2, r_off),
                    tail(q3, r_off),
                    tail(q4, r_off),
                    tail(q5, r_off),
                    tail(q6, r_off),
                    tail(q7, r_off),
                    tail(w, r_woff),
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
                        let Some((out_lo, out_hi)) = output
                            .get_mut(..=n)
                            .and_then(|o| o.split_at_mut_checked(half_n_c))
                        else {
                            return;
                        };
                        let out_k = seg_mut(out_lo, k1_base, b);
                        let out_m = seg_mut(out_hi, m1_base.wrapping_sub(half_n_c), b);
                        rfft_unpack_tile_aos_256::<S, F, V>(
                            simd,
                            lr_m,
                            li_m,
                            rr_mir,
                            ri_mir,
                            seg(rfft_w_k0, k1_base << 1, b << 1),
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
                        let Some((out_lo, out_hi)) = output
                            .get_mut(..=n)
                            .and_then(|o| o.split_at_mut_checked(half_n_c))
                        else {
                            return;
                        };
                        let out_k = seg_mut(out_lo, k2_base, b);
                        let out_m = seg_mut(out_hi, m2_base.wrapping_sub(half_n_c), b);
                        rfft_unpack_tile_aos_256::<S, F, V>(
                            simd,
                            rr_m,
                            ri_m,
                            lr_mir,
                            li_mir,
                            seg(rfft_w, w2_base, b << 1),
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
                            seg(rfft_w, w2_base, b << 1),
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

            output[0] = ComplexSlot::from_complex(Complex::new(z0_r + z0_i, F::ZERO));
            output[n] = ComplexSlot::from_complex(Complex::new(z0_r - z0_i, F::ZERO));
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
    output: &mut [impl ComplexSlot<F>],
    rfft_w: &[F],
    rfft_w_k0: &[F],
) {
    let n = 1usize << state.micro_order;
    let two_stride = 2 * state.micro_stride;
    let (buf0, buf1) = split_colored_cfft_workspace(
        &mut state.workspace,
        two_stride,
        complex_in_addr(input),
        output.as_ptr() as usize,
    );
    let stages = &state.micro_stages;
    let w = &state.micro_w;
    let w_strides = &state.micro_w_strides;

    let mut width = match stages[0] {
        StageType::Radix4FirstPass if V::LANES == 4 => {
            radix4_first_256::<true, S, F, V>(simd, input, buf1, n, (n) >> 1);
            4usize
        }
        _ => {
            radix8_first_256::<true, S, F, V>(simd, input, buf1, n, (n) >> 1);
            8usize
        }
    };
    let mut w_off = 0usize;
    let mut in_is_buf0 = false;

    for (stage, &stride) in stages[1..stages.len() - 1].iter().zip(&w_strides[1..]) {
        match *stage {
            StageType::Radix8 => {
                if in_is_buf0 {
                    radix8_stage_256::<S, F, V>(simd, buf0, buf1, n, width, tail(w, w_off));
                } else {
                    radix8_stage_256::<S, F, V>(simd, buf1, buf0, n, width, tail(w, w_off));
                }
                width <<= 3;
            }
            _ => {
                if in_is_buf0 {
                    radix4_stage_256::<S, F, V>(
                        simd,
                        buf0,
                        buf1,
                        n,
                        width,
                        tail(w, w_off),
                        (n) >> 1,
                    );
                } else {
                    radix4_stage_256::<S, F, V>(
                        simd,
                        buf1,
                        buf0,
                        n,
                        width,
                        tail(w, w_off),
                        (n) >> 1,
                    );
                }
                width <<= 2;
            }
        }
        w_off += stride;
        in_is_buf0 = !in_is_buf0;
    }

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
                tail(w, w_off),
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
                tail(w, w_off),
                rfft_w,
                rfft_w_k0,
            );
        }
    }
}
