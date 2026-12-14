// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::simd::{ComplexSlot, SimdVec, SlotVec};
use crate::types::{Complex, ComplexIn, Float};

use super::backward_last::{radb4_stage_k_const, radb4_stage_k_dyn};
use super::plan::*;

/// Scalar helper for `radb4_first` tail bins (`k in 1 + n_vec * W .. m / 2`).
#[inline(always)]
pub(super) fn radb4_first_scalar_bin<F: Float>(
    y: [Complex<F>; 4],
    tw: &[F],
    dst: &mut [F],
    m: usize,
    k: usize,
) {
    let [y0, y1, y2, y3] = y;
    let half_m = m / 2;
    let (c1, s1, c3, s3, c2, s2) = (tw[0], tw[1], tw[2], tw[3], tw[4], tw[5]);

    let ar = y0.re + y3.re;
    let cr = y0.re - y3.re;
    let br = y2.re + y1.re;
    let di = y2.re - y1.re;

    let ai = y0.im - y3.im;
    let ci = y0.im + y3.im;
    let bi = y2.im - y1.im;
    let dr_neg = y1.im + y2.im;

    let c0r = ar + br;
    let t2r = ar - br;
    let c0i = ai + bi;
    let t2i = ai - bi;
    let t1r = cr - dr_neg;
    let t3r = cr + dr_neg;
    let t1i = ci + di;
    let t3i = ci - di;

    let re = &mut dst[4 * k..4 * k + 4];
    re[0] = c0r;
    re[1] = t1r * c1 - t1i * s1;
    re[2] = t2r * c2 - t2i * s2;
    re[3] = t3r * c3 - t3i * s3;

    let im = &mut dst[4 * (half_m + k)..4 * (half_m + k) + 4];
    im[0] = c0i;
    im[1] = t1r * s1 + t1i * c1;
    im[2] = t2r * s2 + t2i * c2;
    im[3] = t3r * s3 + t3i * c3;
}

/// First backward stage (`l1 = 1 -> 4`, `m = n / 4`) reading Hermitian spectrum from `ComplexIn`.
/// Peak live SIMD registers: 10. Zero `fneg`.
#[inline(always)]
pub(super) fn radb4_first<S: Simd, F: Float, V: NativeRfftVec<S, F>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    dst: &mut [F],
    m: usize,
    last_w: &[F],
) {
    let half_m = m / 2;
    let w = V::LANES;
    let count = half_m - 1;
    let n_vec = count / w;
    let tail_w_off = n_vec * 6 * w;
    let dst = &mut dst[..4 * m];

    let half = F::from_f64(0.5);
    let h = F::from_f64(core::f64::consts::FRAC_1_SQRT_2);
    let neg_h = F::from_f64(-core::f64::consts::FRAC_1_SQRT_2);

    // One body for both array-of-pairs layouts (`Complex<F>` / interleaved `[F; 2]`, #42).
    macro_rules! pairs_arm {
        ($pairs:expr) => {{
            let inp = $pairs;
            let inp = &inp[..=2 * m];

            // k = 0 (DC, Nyquist scaled by 0.5; Q1 unscaled)
            {
                let dc = inp[0].to_complex().re * half;
                let nyq = inp[2 * m].to_complex().re * half;
                let q1 = inp[m].to_complex();
                let s = dc + nyq;
                let d = dc - nyq;
                dst[0] = s + q1.re;
                dst[2] = s - q1.re;
                dst[1] = d - q1.im;
                dst[3] = d + q1.im;
            }
            // k = m / 2
            {
                let m0 = inp[half_m].to_complex();
                let m1 = inp[m + half_m].to_complex();
                let u = (m0.re - m1.re) * h;
                let v = (m0.im + m1.im) * neg_h;
                let p = &mut dst[4 * half_m..4 * half_m + 4];
                p[0] = m0.re + m1.re;
                p[2] = m1.im - m0.im;
                p[1] = v + u;
                p[3] = v - u;
            }

            let (dst_re, dst_im) = dst.split_at_mut(4 * half_m);
            let vec_end = 4 * (1 + n_vec * w);
            for (b, ((tw, out_re_blk), out_im_blk)) in last_w[..n_vec * 6 * w]
                .chunks_exact(6 * w)
                .zip(dst_re[4..vec_end].chunks_exact_mut(4 * w))
                .zip(dst_im[4..vec_end].chunks_exact_mut(4 * w))
                .enumerate()
            {
                let k = 1 + b * w;
                let m_neg = m - k - (w - 1);
                let m2_neg = 2 * m - k - (w - 1);

                let (y0r, y0i) = V::load_slots(simd, &inp[k..k + w]);
                let (y3r_raw, y3i_raw) = V::load_slots(simd, &inp[m2_neg..m2_neg + w]);
                let y3r = y3r_raw.reverse(simd);
                let y3i = y3i_raw.reverse(simd);

                let ar = y0r + y3r;
                let cr = y0r - y3r;
                let ai = y0i - y3i;
                let ci = y0i + y3i;

                let (y1r_raw, y1i_raw) = V::load_slots(simd, &inp[m_neg..m_neg + w]);
                let y1r = y1r_raw.reverse(simd);
                let y1i = y1i_raw.reverse(simd);
                let (y2r, y2i) = V::load_slots(simd, &inp[m + k..m + k + w]);

                let br = y2r + y1r;
                let di = y2r - y1r;
                let bi = y2i - y1i;
                let dr_neg = y1i + y2i;

                let c0r = ar + br;
                let t2r = ar - br;
                let c0i = ai + bi;
                let t2i = ai - bi;
                let t1r = cr - dr_neg;
                let t3r = cr + dr_neg;
                let t1i = ci + di;
                let t3i = ci - di;

                let w1r = V::load(simd, tw, 0);
                let w1i = V::load(simd, tw, w);
                let c1r = t1i.nmadd(w1i, t1r * w1r);
                let c1i = t1r.madd(w1i, t1i * w1r);

                let w3r = V::load(simd, tw, 2 * w);
                let w3i = V::load(simd, tw, 3 * w);
                let c3r = t3i.nmadd(w3i, t3r * w3r);
                let c3i = t3r.madd(w3i, t3i * w3r);

                let w2r = V::load(simd, tw, 4 * w);
                let w2i = V::load(simd, tw, 5 * w);
                let c2r = t2i.nmadd(w2i, t2r * w2r);
                let c2i = t2r.madd(w2i, t2i * w2r);

                V::store_4x_transposed(simd, c0r, c1r, c2r, c3r, out_re_blk);
                V::store_4x_transposed(simd, c0i, c1i, c2i, c3i, out_im_blk);
            }

            for (t_idx, k) in (1 + n_vec * w..half_m).enumerate() {
                let tw = &last_w[tail_w_off + t_idx * 6..tail_w_off + t_idx * 6 + 6];
                radb4_first_scalar_bin(
                    [
                        inp[k].to_complex(),
                        inp[m - k].to_complex(),
                        inp[m + k].to_complex(),
                        inp[2 * m - k].to_complex(),
                    ],
                    tw,
                    dst,
                    m,
                    k,
                );
            }
        }};
    }
    match input {
        ComplexIn::AoS(inp) => pairs_arm!(inp),
        ComplexIn::Interleaved(s) => pairs_arm!(s.as_chunks::<2>().0),
        ComplexIn::SoA(in_re, in_im) => {
            let in_re = &in_re[..=2 * m];
            let in_im = &in_im[..=2 * m];

            // k = 0
            {
                let dc = in_re[0] * half;
                let nyq = in_re[2 * m] * half;
                let q1r = in_re[m];
                let q1i = in_im[m];
                let s = dc + nyq;
                let d = dc - nyq;
                dst[0] = s + q1r;
                dst[2] = s - q1r;
                dst[1] = d - q1i;
                dst[3] = d + q1i;
            }
            // k = m / 2
            {
                let m0r = in_re[half_m];
                let m0i = in_im[half_m];
                let m1r = in_re[m + half_m];
                let m1i = in_im[m + half_m];
                let u = (m0r - m1r) * h;
                let v = (m0i + m1i) * neg_h;
                let p = &mut dst[4 * half_m..4 * half_m + 4];
                p[0] = m0r + m1r;
                p[2] = m1i - m0i;
                p[1] = v + u;
                p[3] = v - u;
            }

            let (dst_re, dst_im) = dst.split_at_mut(4 * half_m);
            let vec_end = 4 * (1 + n_vec * w);
            for (b, ((tw, out_re_blk), out_im_blk)) in last_w[..n_vec * 6 * w]
                .chunks_exact(6 * w)
                .zip(dst_re[4..vec_end].chunks_exact_mut(4 * w))
                .zip(dst_im[4..vec_end].chunks_exact_mut(4 * w))
                .enumerate()
            {
                let k = 1 + b * w;
                let m_neg = m - k - (w - 1);
                let m2_neg = 2 * m - k - (w - 1);

                let y0r = V::load(simd, in_re, k);
                let y3r = V::load(simd, in_re, m2_neg).reverse(simd);
                let ar = y0r + y3r;
                let cr = y0r - y3r;

                let y0i = V::load(simd, in_im, k);
                let y3i = V::load(simd, in_im, m2_neg).reverse(simd);
                let ai = y0i - y3i;
                let ci = y0i + y3i;

                let y1r = V::load(simd, in_re, m_neg).reverse(simd);
                let y2r = V::load(simd, in_re, m + k);
                let br = y2r + y1r;
                let di = y2r - y1r;

                let y1i = V::load(simd, in_im, m_neg).reverse(simd);
                let y2i = V::load(simd, in_im, m + k);
                let bi = y2i - y1i;
                let dr_neg = y1i + y2i;

                let c0r = ar + br;
                let t2r = ar - br;
                let c0i = ai + bi;
                let t2i = ai - bi;
                let t1r = cr - dr_neg;
                let t3r = cr + dr_neg;
                let t1i = ci + di;
                let t3i = ci - di;

                let w1r = V::load(simd, tw, 0);
                let w1i = V::load(simd, tw, w);
                let c1r = t1i.nmadd(w1i, t1r * w1r);
                let c1i = t1r.madd(w1i, t1i * w1r);

                let w3r = V::load(simd, tw, 2 * w);
                let w3i = V::load(simd, tw, 3 * w);
                let c3r = t3i.nmadd(w3i, t3r * w3r);
                let c3i = t3r.madd(w3i, t3i * w3r);

                let w2r = V::load(simd, tw, 4 * w);
                let w2i = V::load(simd, tw, 5 * w);
                let c2r = t2i.nmadd(w2i, t2r * w2r);
                let c2i = t2r.madd(w2i, t2i * w2r);

                V::store_4x_transposed(simd, c0r, c1r, c2r, c3r, out_re_blk);
                V::store_4x_transposed(simd, c0i, c1i, c2i, c3i, out_im_blk);
            }

            for (t_idx, k) in (1 + n_vec * w..half_m).enumerate() {
                let tw = &last_w[tail_w_off + t_idx * 6..tail_w_off + t_idx * 6 + 6];
                radb4_first_scalar_bin(
                    [
                        Complex::new(in_re[k], in_im[k]),
                        Complex::new(in_re[m - k], in_im[m - k]),
                        Complex::new(in_re[m + k], in_im[m + k]),
                        Complex::new(in_re[2 * m - k], in_im[2 * m - k]),
                    ],
                    tw,
                    dst,
                    m,
                    k,
                );
            }
        }
    }
}

/// Intermediate `radb4` stage (`m_out >= 4`, `l1_in >= V::LANES`, `l1_out = 4 * l1_in`).
/// Peak live SIMD registers: 11. Zero `fneg`.
#[inline(never)]
pub(super) fn radb4_stage<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    src: &[F],
    dst: &mut [F],
    m_out: usize,
    l1_in: usize,
    stage_w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let l1_out = l1_in * 4;
            let half_m = m_out / 2;
            let q = m_out * l1_in; // n / 4
            let n = q * 4;
            let (Some(src_n), Some(dst)) = (src.get(..n), dst.get_mut(..n)) else {
                return;
            };
            let Some((q0, rest)) = src_n.split_at_checked(q) else {
                return;
            };
            let Some((q1, rest)) = rest.split_at_checked(q) else {
                return;
            };
            let Some((q2, q3)) = rest.split_at_checked(q) else {
                return;
            };
            let w = V::LANES;

            // 1. k = 0 (planes 0, m, 2m, 3m -> DC plane 0 of length 4*l1_in)
            if let (Some(p0), Some(s0), Some(s1), Some(s2), Some(s3)) = (
                dst.get_mut(..l1_out),
                q0.get(..l1_in),
                q1.get(..l1_in),
                q2.get(..l1_in),
                q3.get(..l1_in),
            ) && let Some((r0, rest)) = p0.split_at_mut_checked(l1_in)
                && let Some((r1, rest)) = rest.split_at_mut_checked(l1_in)
                && let Some((r2, r3)) = rest.split_at_mut_checked(l1_in)
            {
                for (((((((i0c, i1c), i2c), i3c), d0c), d1c), d2c), d3c) in s0
                    .chunks_exact(w)
                    .zip(s1.chunks_exact(w))
                    .zip(s2.chunks_exact(w))
                    .zip(s3.chunks_exact(w))
                    .zip(r0.chunks_exact_mut(w))
                    .zip(r1.chunks_exact_mut(w))
                    .zip(r2.chunks_exact_mut(w))
                    .zip(r3.chunks_exact_mut(w))
                {
                    let o0 = V::load_slice(simd, i0c);
                    let o2 = V::load_slice(simd, i2c);
                    let s = o0 + o2;
                    let d = o0 - o2;
                    let o1 = V::load_slice(simd, i1c);
                    let o3 = V::load_slice(simd, i3c);
                    (s + o1).store_slice_at(d0c);
                    (s - o1).store_slice_at(d2c);
                    (d - o3).store_slice_at(d1c);
                    (d + o3).store_slice_at(d3c);
                }
            }

            // 2. k = m_out / 2
            {
                let off = half_m * l1_in;
                if let (Some(pm), Some(s0), Some(s1), Some(s2), Some(s3)) = (
                    dst.get_mut(half_m * l1_out..(half_m + 1) * l1_out),
                    q0.get(off..off + l1_in),
                    q1.get(off..off + l1_in),
                    q2.get(off..off + l1_in),
                    q3.get(off..off + l1_in),
                ) && let Some((r0, rest)) = pm.split_at_mut_checked(l1_in)
                    && let Some((r1, rest)) = rest.split_at_mut_checked(l1_in)
                    && let Some((r2, r3)) = rest.split_at_mut_checked(l1_in)
                {
                    let h = V::splat(simd, F::from_f64(core::f64::consts::FRAC_1_SQRT_2));
                    let neg_h = V::splat(simd, F::from_f64(-core::f64::consts::FRAC_1_SQRT_2));
                    for (((((((i0c, i1c), i2c), i3c), d0c), d1c), d2c), d3c) in s0
                        .chunks_exact(w)
                        .zip(s1.chunks_exact(w))
                        .zip(s2.chunks_exact(w))
                        .zip(s3.chunks_exact(w))
                        .zip(r0.chunks_exact_mut(w))
                        .zip(r1.chunks_exact_mut(w))
                        .zip(r2.chunks_exact_mut(w))
                        .zip(r3.chunks_exact_mut(w))
                    {
                        let o0 = V::load_slice(simd, i0c);
                        let o1 = V::load_slice(simd, i1c);
                        let o2 = V::load_slice(simd, i2c);
                        let o3 = V::load_slice(simd, i3c);
                        let u = (o0 - o1) * h;
                        let v = (o2 + o3) * neg_h;
                        (o0 + o1).store_slice_at(d0c);
                        (o3 - o2).store_slice_at(d2c);
                        (v + u).store_slice_at(d1c);
                        (v - u).store_slice_at(d3c);
                    }
                }
            }

            // 3. 1 <= k < m_out / 2 (general complex planes)
            match l1_in {
                4 => radb4_stage_k_const::<S, F, V, 4>(simd, q0, q1, q2, q3, dst, m_out, stage_w),
                16 => radb4_stage_k_const::<S, F, V, 16>(simd, q0, q1, q2, q3, dst, m_out, stage_w),
                64 => radb4_stage_k_const::<S, F, V, 64>(simd, q0, q1, q2, q3, dst, m_out, stage_w),
                256 => {
                    radb4_stage_k_const::<S, F, V, 256>(simd, q0, q1, q2, q3, dst, m_out, stage_w)
                }
                1024 => {
                    radb4_stage_k_const::<S, F, V, 1024>(simd, q0, q1, q2, q3, dst, m_out, stage_w)
                }
                _ => radb4_stage_k_dyn::<S, F, V>(simd, q0, q1, q2, q3, dst, m_out, l1_in, stage_w),
            }
        },
    )
}

/// Specialized `radb4_stage` for compile-time `l1_in == 4` (used when `V::LANES > 4` falls back to `F::Vec`).
/// Avoids instantiating dead `L1_IN = 16, 64, 256, 1024, dyn` arms inside `Avx512` `f32` generic kernels.
#[inline(always)]
pub(super) fn radb4_stage_l1_4<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    src: &[F],
    dst: &mut [F],
    m_out: usize,
    stage_w: &[F],
) {
    const L1_IN: usize = 4;
    let l1_out = L1_IN * 4;
    let half_m = m_out / 2;
    let q = m_out * L1_IN;
    let n = q * 4;
    let (q0, rest) = src[..n].split_at(q);
    let (q1, rest) = rest.split_at(q);
    let (q2, q3) = rest.split_at(q);
    let dst = &mut dst[..n];
    let w = V::LANES;

    // 1. k = 0
    {
        let (o0, o1, o2, o3) = (&q0[..L1_IN], &q1[..L1_IN], &q2[..L1_IN], &q3[..L1_IN]);
        let (d0, rest) = dst[..l1_out].split_at_mut(L1_IN);
        let (d1, rest) = rest.split_at_mut(L1_IN);
        let (d2, d3) = rest.split_at_mut(L1_IN);
        for (((((((o0c, o1c), o2c), o3c), d0c), d1c), d2c), d3c) in o0
            .chunks_exact(w)
            .zip(o1.chunks_exact(w))
            .zip(o2.chunks_exact(w))
            .zip(o3.chunks_exact(w))
            .zip(d0.chunks_exact_mut(w))
            .zip(d1.chunks_exact_mut(w))
            .zip(d2.chunks_exact_mut(w))
            .zip(d3.chunks_exact_mut(w))
        {
            let a = V::load_slice(simd, o0c);
            let b = V::load_slice(simd, o1c);
            let c = V::load_slice(simd, o2c);
            let d = V::load_slice(simd, o3c);
            let t0 = a + c;
            let t1 = a - c;
            (t0 + b).store_slice_at(d0c);
            (t0 - b).store_slice_at(d2c);
            (t1 - d).store_slice_at(d1c);
            (t1 + d).store_slice_at(d3c);
        }
    }

    // 2. k = m_out / 2
    {
        let off = half_m * L1_IN;
        let (o0, o1, o2, o3) = (
            &q0[off..off + L1_IN],
            &q1[off..off + L1_IN],
            &q2[off..off + L1_IN],
            &q3[off..off + L1_IN],
        );
        let (d0, rest) = dst[half_m * l1_out..(half_m + 1) * l1_out].split_at_mut(L1_IN);
        let (d1, rest) = rest.split_at_mut(L1_IN);
        let (d2, d3) = rest.split_at_mut(L1_IN);
        let h = V::splat(simd, F::from_f64(core::f64::consts::FRAC_1_SQRT_2));
        let neg_h = V::splat(simd, F::from_f64(-core::f64::consts::FRAC_1_SQRT_2));
        for (((((((o0c, o1c), o2c), o3c), d0c), d1c), d2c), d3c) in o0
            .chunks_exact(w)
            .zip(o1.chunks_exact(w))
            .zip(o2.chunks_exact(w))
            .zip(o3.chunks_exact(w))
            .zip(d0.chunks_exact_mut(w))
            .zip(d1.chunks_exact_mut(w))
            .zip(d2.chunks_exact_mut(w))
            .zip(d3.chunks_exact_mut(w))
        {
            let v0 = V::load_slice(simd, o0c);
            let v1 = V::load_slice(simd, o1c);
            let v2 = V::load_slice(simd, o2c);
            let v3 = V::load_slice(simd, o3c);
            let u = (v0 - v1) * h;
            let v = (v2 + v3) * neg_h;
            (v0 + v1).store_slice_at(d0c);
            (v3 - v2).store_slice_at(d2c);
            (v + u).store_slice_at(d1c);
            (v - u).store_slice_at(d3c);
        }
    }

    // 3. 1 <= k < m_out / 2 (only L1_IN == 4!)
    radb4_stage_k_const::<S, F, V, 4>(simd, q0, q1, q2, q3, dst, m_out, stage_w);
}
