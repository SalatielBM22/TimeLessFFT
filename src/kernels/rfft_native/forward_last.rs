// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::kernels::split::{seg, tail};
use crate::simd::{ComplexSlot, SlotVec};
use crate::types::{Complex, ComplexOut, Float};

use super::plan::*;

/// Scalar helper for `radf4_last` tail bins from explicit `(re, im)` 4-element planes.
#[inline(always)]
pub(super) fn radf4_last_scalar_planes<F: Float>(
    re: &[F],
    im: &[F],
    tw: &[F],
) -> (Complex<F>, Complex<F>, Complex<F>, Complex<F>) {
    let (c1, s1, c3, s3, c2, s2) = (tw[0], tw[1], tw[2], tw[3], tw[4], tw[5]);

    let t1r = re[1] * c1 + im[1] * s1;
    let t1i = im[1] * c1 - re[1] * s1;
    let t3r = re[3] * c3 + im[3] * s3;
    let t3i = im[3] * c3 - re[3] * s3;
    let t2r = re[2] * c2 + im[2] * s2;
    let t2i = im[2] * c2 - re[2] * s2;

    let cr = t1r + t3r;
    let ci = t1i + t3i;
    let dr = t1r - t3r;
    let di = t1i - t3i;

    let ar = re[0] + t2r;
    let ai = im[0] + t2i;
    let br = re[0] - t2r;
    let bi = im[0] - t2i;
    let bi_neg = t2i - im[0];

    (
        Complex::new(ar + cr, ai + ci),
        Complex::new(br - di, bi_neg - dr),
        Complex::new(br + di, bi - dr),
        Complex::new(ar - cr, ci - ai),
    )
}

/// Scalar helper for `radf4_last` tail bins (`k in 1 + n_vec * W .. m / 2`); `None` if out of range.
#[inline(always)]
pub(super) fn radf4_last_scalar_bin<F: Float>(
    src: &[F],
    m: usize,
    k: usize,
    tw: &[F],
) -> Option<[Complex<F>; 4]> {
    // Total (#63): called from the scalar tail loops.
    let half_m = m / 2;
    let re = seg(src, 4 * k, 4).first_chunk::<4>()?;
    let im = seg(src, 4 * (half_m + k), 4).first_chunk::<4>()?;
    Some(radf4_last_scalar_planes(re, im, tw).into())
}

/// Final `radf4_last` stage (`l1 = 4 -> 1`, `m = n / 4`) writing directly to `ComplexOut::{AoS, Interleaved, SoA}`.
#[inline(always)]
pub(super) fn radf4_last<S: Simd, F: Float, V: NativeRfftVec<S, F>>(
    simd: S,
    src: &[F],
    output: &mut ComplexOut<'_, F>,
    m: usize,
    last_w: &[F],
) {
    let half_m = m / 2;
    let w = V::LANES;
    let count = half_m - 1;
    let n_vec = count / w;
    let tail_w_off = n_vec * 6 * w;

    // Special bins k = 0 and k = m / 2
    let (dc, q1_0, nyq) = {
        let p = &src[0..4];
        let t0 = p[0] + p[2];
        let t1 = p[0] - p[2];
        let t2 = p[1] + p[3];
        let t3 = p[3] - p[1];
        (
            Complex::new(t0 + t2, F::ZERO),
            Complex::new(t1, t3),
            Complex::new(t0 - t2, F::ZERO),
        )
    };
    let (mid0, mid1) = {
        let p = &src[4 * half_m..4 * half_m + 4];
        let u = (p[1] - p[3]) * F::from_f64(core::f64::consts::FRAC_1_SQRT_2);
        let v_neg = (p[1] + p[3]) * (F::from_f64(-core::f64::consts::FRAC_1_SQRT_2));
        (
            Complex::new(p[0] + u, v_neg - p[2]),
            Complex::new(p[0] - u, p[2] + v_neg),
        )
    };

    // One body for both array-of-pairs layouts (`Complex<F>` / interleaved `[F; 2]`, #42).
    macro_rules! pairs_arm {
        ($pairs:expr) => {{
            let out = $pairs;
            out[0] = ComplexSlot::from_complex(dc);
            out[m] = ComplexSlot::from_complex(q1_0);
            out[2 * m] = ComplexSlot::from_complex(nyq);
            out[half_m] = ComplexSlot::from_complex(mid0);
            out[m + half_m] = ComplexSlot::from_complex(mid1);
            let out = &mut out[..=2 * m];
            let src = &src[..4 * m];

            for (b, tw) in (0..n_vec).zip(last_w.chunks_exact(6 * w)) {
                let k = 1 + b * w;
                let (c0r, c1r, c2r, c3r) = V::load_4x_transposed(simd, &src[4 * k..4 * (k + w)]);
                let (c0i, c1i, c2i, c3i) =
                    V::load_4x_transposed(simd, &src[4 * (half_m + k)..4 * (half_m + k + w)]);

                let w1r = V::load(simd, tw, 0);
                let w1i = V::load(simd, tw, w);
                let t1r = c1i.madd(w1i, c1r * w1r);
                let t1i = c1r.nmadd(w1i, c1i * w1r);

                let w3r = V::load(simd, tw, 2 * w);
                let w3i = V::load(simd, tw, 3 * w);
                let t3r = c3i.madd(w3i, c3r * w3r);
                let t3i = c3r.nmadd(w3i, c3i * w3r);

                let cr = t1r + t3r;
                let ci = t1i + t3i;
                let dr = t1r - t3r;
                let di = t1i - t3i;

                let w2r = V::load(simd, tw, 4 * w);
                let w2i = V::load(simd, tw, 5 * w);
                let t2r = c2i.madd(w2i, c2r * w2r);
                let t2i = c2r.nmadd(w2i, c2i * w2r);

                let ar = c0r + t2r;
                let ai = c0i + t2i;
                (ar + cr).store_slots(ai + ci, &mut out[k..k + w]);
                let m2_neg = 2 * m - k - (w - 1);
                (ar - cr)
                    .reverse(simd)
                    .store_slots((ci - ai).reverse(simd), &mut out[m2_neg..m2_neg + w]);

                let br = c0r - t2r;
                let bi = c0i - t2i;
                let bi_neg = t2i - c0i;
                let m_neg = m - k - (w - 1);
                (br - di)
                    .reverse(simd)
                    .store_slots((bi_neg - dr).reverse(simd), &mut out[m_neg..m_neg + w]);
                (br + di).store_slots(bi - dr, &mut out[m + k..m + k + w]);
            }

            for (tw, k) in tail(last_w, tail_w_off)
                .as_chunks::<6>()
                .0
                .iter()
                .zip(1 + n_vec * w..half_m)
            {
                let Some([y0, y1, y2, y3]) = radf4_last_scalar_bin(src, m, k, tw) else {
                    break;
                };
                out[k] = ComplexSlot::from_complex(y0);
                out[m - k] = ComplexSlot::from_complex(y1);
                out[m + k] = ComplexSlot::from_complex(y2);
                out[2 * m - k] = ComplexSlot::from_complex(y3);
            }
        }};
    }
    match output {
        ComplexOut::AoS(out) => pairs_arm!(out),
        ComplexOut::Interleaved(s) => pairs_arm!(s.as_chunks_mut::<2>().0),
        ComplexOut::SoA(out_re, out_im) => {
            out_re[0] = dc.re;
            out_im[0] = dc.im;
            out_re[m] = q1_0.re;
            out_im[m] = q1_0.im;
            out_re[2 * m] = nyq.re;
            out_im[2 * m] = nyq.im;
            out_re[half_m] = mid0.re;
            out_im[half_m] = mid0.im;
            out_re[m + half_m] = mid1.re;
            out_im[m + half_m] = mid1.im;
            let out_re = &mut out_re[..=2 * m];
            let out_im = &mut out_im[..=2 * m];
            let src = &src[..4 * m];

            for (b, tw) in (0..n_vec).zip(last_w.chunks_exact(6 * w)) {
                let k = 1 + b * w;
                let (c0r, c1r, c2r, c3r) = V::load_4x_transposed(simd, &src[4 * k..4 * (k + w)]);
                let (c0i, c1i, c2i, c3i) =
                    V::load_4x_transposed(simd, &src[4 * (half_m + k)..4 * (half_m + k + w)]);

                let w1r = V::load(simd, tw, 0);
                let w1i = V::load(simd, tw, w);
                let t1r = c1i.madd(w1i, c1r * w1r);
                let t1i = c1r.nmadd(w1i, c1i * w1r);

                let w3r = V::load(simd, tw, 2 * w);
                let w3i = V::load(simd, tw, 3 * w);
                let t3r = c3i.madd(w3i, c3r * w3r);
                let t3i = c3r.nmadd(w3i, c3i * w3r);

                let cr = t1r + t3r;
                let ci = t1i + t3i;
                let dr = t1r - t3r;
                let di = t1i - t3i;

                let w2r = V::load(simd, tw, 4 * w);
                let w2i = V::load(simd, tw, 5 * w);
                let t2r = c2i.madd(w2i, c2r * w2r);
                let t2i = c2r.nmadd(w2i, c2i * w2r);

                // Pair (y0, y3) re+im first so LLVM consumes t1i/t3i/t2i immediately (0 YMM spills)
                let ar = c0r + t2r;
                let ai = c0i + t2i;
                let m2_neg = 2 * m - k - (w - 1);
                (ar + cr).store(out_re, k);
                (ai + ci).store(out_im, k);
                (ar - cr).reverse(simd).store(out_re, m2_neg);
                (ci - ai).reverse(simd).store(out_im, m2_neg);

                let br = c0r - t2r;
                let bi = c0i - t2i;
                let bi_neg = t2i - c0i;
                let m_neg = m - k - (w - 1);
                (br - di).reverse(simd).store(out_re, m_neg);
                (bi_neg - dr).reverse(simd).store(out_im, m_neg);
                (br + di).store(out_re, m + k);
                (bi - dr).store(out_im, m + k);
            }

            for (tw, k) in tail(last_w, tail_w_off)
                .as_chunks::<6>()
                .0
                .iter()
                .zip(1 + n_vec * w..half_m)
            {
                let Some([y0, y1, y2, y3]) = radf4_last_scalar_bin(src, m, k, tw) else {
                    break;
                };
                out_re[k] = y0.re;
                out_im[k] = y0.im;
                out_re[m - k] = y1.re;
                out_im[m - k] = y1.im;
                out_re[m + k] = y2.re;
                out_im[m + k] = y2.im;
                out_re[2 * m - k] = y3.re;
                out_im[2 * m - k] = y3.im;
            }
        }
    }
}

/// Quadrant-strided `radf4_last` (`qs > m`) for L1D-conflict-free `rfft_native` (`N >= 2048 f64` / `4096 f32`).
#[inline(never)]
pub(super) fn radf4_last_strided<S: Simd, F: Float, V: NativeRfftVec<S, F>>(
    simd: S,
    src: &[F],
    output: &mut ComplexOut<'_, F>,
    m: usize,
    qs: usize,
    last_w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || radf4_last_strided_inner::<S, F, V>(simd, src, output, m, qs, last_w),
    );
}

#[inline(always)]
fn radf4_last_strided_inner<S: Simd, F: Float, V: NativeRfftVec<S, F>>(
    simd: S,
    src: &[F],
    output: &mut ComplexOut<'_, F>,
    m: usize,
    qs: usize,
    last_w: &[F],
) {
    let q_m = m / 4;
    let half_m = m / 2;
    let w = V::LANES;
    if q_m == 0 || half_m == 0 {
        return;
    }
    let count = half_m - 1;
    let n_vec = count / w;
    let b_split = (q_m - 1) / w;
    let tail_w_off = n_vec * 6 * w;
    let Some((sq0, sq1, sq2, sq3)) = split_quads(src, m, qs) else {
        return;
    };
    let (Some(p0), Some(p2)) = (sq0.get(0..4), sq2.get(0..4)) else {
        return;
    };
    let (dc, q1_0, nyq) = {
        let t0 = p0[0] + p0[2];
        let t1 = p0[0] - p0[2];
        let t2 = p0[1] + p0[3];
        let t3 = p0[3] - p0[1];
        (
            Complex::new(t0 + t2, F::ZERO),
            Complex::new(t1, t3),
            Complex::new(t0 - t2, F::ZERO),
        )
    };
    let (mid0, mid1) = {
        let u = (p2[1] - p2[3]) * F::from_f64(core::f64::consts::FRAC_1_SQRT_2);
        let v_neg = (p2[1] + p2[3]) * F::from_f64(-core::f64::consts::FRAC_1_SQRT_2);
        (
            Complex::new(p2[0] + u, v_neg - p2[2]),
            Complex::new(p2[0] - u, p2[2] + v_neg),
        )
    };

    #[inline(always)]
    fn butterfly_aos<S: Simd, F: Float, V: NativeRfftVec<S, F>, T: ComplexSlot<F>>(
        simd: S,
        re_planes: &[F],
        im_planes: &[F],
        tw: &[F],
        out: &mut [T],
        m: usize,
        k: usize,
    ) {
        let w = V::LANES;
        let (Some(tw0), Some(tw1), Some(tw2), Some(tw3), Some(tw4), Some(tw5)) = (
            tw.get(0..w),
            tw.get(w..2 * w),
            tw.get(2 * w..3 * w),
            tw.get(3 * w..4 * w),
            tw.get(4 * w..5 * w),
            tw.get(5 * w..6 * w),
        ) else {
            return;
        };
        let (c0r, c1r, c2r, c3r) = V::load_4x_transposed(simd, re_planes);
        let (c0i, c1i, c2i, c3i) = V::load_4x_transposed(simd, im_planes);

        let w1r = V::load_slice(simd, tw0);
        let w1i = V::load_slice(simd, tw1);
        let t1r = c1i.madd(w1i, c1r * w1r);
        let t1i = c1r.nmadd(w1i, c1i * w1r);

        let w3r = V::load_slice(simd, tw2);
        let w3i = V::load_slice(simd, tw3);
        let t3r = c3i.madd(w3i, c3r * w3r);
        let t3i = c3r.nmadd(w3i, c3i * w3r);

        let cr = t1r + t3r;
        let ci = t1i + t3i;
        let dr = t1r - t3r;
        let di = t1i - t3i;

        let w2r = V::load_slice(simd, tw4);
        let w2i = V::load_slice(simd, tw5);
        let t2r = c2i.madd(w2i, c2r * w2r);
        let t2i = c2r.nmadd(w2i, c2i * w2r);

        let ar = c0r + t2r;
        let ai = c0i + t2i;
        if let Some(dst) = out.get_mut(k..k + w) {
            (ar + cr).store_slots(ai + ci, dst);
        }
        let m2_neg = (2 * m).saturating_sub(k + w - 1);
        if let Some(dst) = out.get_mut(m2_neg..m2_neg + w) {
            (ar - cr)
                .reverse(simd)
                .store_slots((ci - ai).reverse(simd), dst);
        }

        let br = c0r - t2r;
        let bi = c0i - t2i;
        let bi_neg = t2i - c0i;
        let m_neg = m.saturating_sub(k + w - 1);
        if let Some(dst) = out.get_mut(m_neg..m_neg + w) {
            (br - di)
                .reverse(simd)
                .store_slots((bi_neg - dr).reverse(simd), dst);
        }
        if let Some(dst) = out.get_mut(m + k..m + k + w) {
            (br + di).store_slots(bi - dr, dst);
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn butterfly_soa<S: Simd, F: Float, V: NativeRfftVec<S, F>>(
        simd: S,
        re_planes: &[F],
        im_planes: &[F],
        tw: &[F],
        out_re: &mut [F],
        out_im: &mut [F],
        m: usize,
        k: usize,
    ) {
        let w = V::LANES;
        let (Some(tw0), Some(tw1), Some(tw2), Some(tw3), Some(tw4), Some(tw5)) = (
            tw.get(0..w),
            tw.get(w..2 * w),
            tw.get(2 * w..3 * w),
            tw.get(3 * w..4 * w),
            tw.get(4 * w..5 * w),
            tw.get(5 * w..6 * w),
        ) else {
            return;
        };
        let (c0r, c1r, c2r, c3r) = V::load_4x_transposed(simd, re_planes);
        let (c0i, c1i, c2i, c3i) = V::load_4x_transposed(simd, im_planes);

        let w1r = V::load_slice(simd, tw0);
        let w1i = V::load_slice(simd, tw1);
        let t1r = c1i.madd(w1i, c1r * w1r);
        let t1i = c1r.nmadd(w1i, c1i * w1r);

        let w3r = V::load_slice(simd, tw2);
        let w3i = V::load_slice(simd, tw3);
        let t3r = c3i.madd(w3i, c3r * w3r);
        let t3i = c3r.nmadd(w3i, c3i * w3r);

        let cr = t1r + t3r;
        let ci = t1i + t3i;
        let dr = t1r - t3r;
        let di = t1i - t3i;

        let w2r = V::load_slice(simd, tw4);
        let w2i = V::load_slice(simd, tw5);
        let t2r = c2i.madd(w2i, c2r * w2r);
        let t2i = c2r.nmadd(w2i, c2i * w2r);

        let ar = c0r + t2r;
        let ai = c0i + t2i;
        let m2_neg = (2 * m).saturating_sub(k + w - 1);
        if let (Some(dr0), Some(di0)) = (out_re.get_mut(k..k + w), out_im.get_mut(k..k + w)) {
            (ar + cr).store_slice_at(dr0);
            (ai + ci).store_slice_at(di0);
        }
        if let (Some(dr3), Some(di3)) = (
            out_re.get_mut(m2_neg..m2_neg + w),
            out_im.get_mut(m2_neg..m2_neg + w),
        ) {
            (ar - cr).reverse(simd).store_slice_at(dr3);
            (ci - ai).reverse(simd).store_slice_at(di3);
        }

        let br = c0r - t2r;
        let bi = c0i - t2i;
        let bi_neg = t2i - c0i;
        let m_neg = m.saturating_sub(k + w - 1);
        if let (Some(dr1), Some(di1)) = (
            out_re.get_mut(m_neg..m_neg + w),
            out_im.get_mut(m_neg..m_neg + w),
        ) {
            (br - di).reverse(simd).store_slice_at(dr1);
            (bi_neg - dr).reverse(simd).store_slice_at(di1);
        }
        if let (Some(dr2), Some(di2)) = (
            out_re.get_mut(m + k..m + k + w),
            out_im.get_mut(m + k..m + k + w),
        ) {
            (br + di).store_slice_at(dr2);
            (bi - dr).store_slice_at(di2);
        }
    }

    let k_split = 1 + b_split * w;
    let Some(split_tw) = last_w.get(b_split * 6 * w..(b_split + 1) * 6 * w) else {
        return;
    };

    // One body for both array-of-pairs layouts (`Complex<F>` / interleaved `[F; 2]`, #42).
    macro_rules! pairs_arm {
        ($pairs:expr) => {{
            let out = $pairs;
            let Some(out) = out.get_mut(..=2 * m) else {
                return;
            };
            if let Some(s) = out.get_mut(0) {
                *s = ComplexSlot::from_complex(dc);
            }
            if let Some(s) = out.get_mut(m) {
                *s = ComplexSlot::from_complex(q1_0);
            }
            if let Some(s) = out.get_mut(2 * m) {
                *s = ComplexSlot::from_complex(nyq);
            }
            if let Some(s) = out.get_mut(half_m) {
                *s = ComplexSlot::from_complex(mid0);
            }
            if let Some(s) = out.get_mut(m + half_m) {
                *s = ComplexSlot::from_complex(mid1);
            }

            for &(src_re, src_im, b_start, b_end, k_base) in &[
                (sq0, sq2, 0, b_split, 0),
                (sq1, sq3, b_split + 1, n_vec, q_m),
            ] {
                for b in b_start..b_end {
                    let k = 1 + b * w;
                    let kk = k - k_base;
                    let (Some(tw), Some(re_p), Some(im_p)) = (
                        last_w.get(b * 6 * w..(b + 1) * 6 * w),
                        src_re.get(4 * kk..4 * (kk + w)),
                        src_im.get(4 * kk..4 * (kk + w)),
                    ) else {
                        break;
                    };
                    butterfly_aos::<S, F, V, _>(simd, re_p, im_p, tw, out, m, k);
                }
            }
            for l in 0..w {
                let k = k_split + l;
                let (Some(re_p), Some(im_p)) = (if k < q_m {
                    (sq0.get(4 * k..4 * k + 4), sq2.get(4 * k..4 * k + 4))
                } else {
                    let kk = k - q_m;
                    (sq1.get(4 * kk..4 * kk + 4), sq3.get(4 * kk..4 * kk + 4))
                }) else {
                    break;
                };
                let (Some(&t0), Some(&t1), Some(&t2), Some(&t3), Some(&t4), Some(&t5)) = (
                    split_tw.get(l),
                    split_tw.get(w + l),
                    split_tw.get(2 * w + l),
                    split_tw.get(3 * w + l),
                    split_tw.get(4 * w + l),
                    split_tw.get(5 * w + l),
                ) else {
                    break;
                };
                let tw = [t0, t1, t2, t3, t4, t5];
                let (y0, y1, y2, y3) = radf4_last_scalar_planes(re_p, im_p, &tw);
                if let Some(slot) = out.get_mut(k) {
                    *slot = ComplexSlot::from_complex(y0);
                }
                if let Some(slot) = out.get_mut(m.saturating_sub(k)) {
                    *slot = ComplexSlot::from_complex(y1);
                }
                if let Some(slot) = out.get_mut(m + k) {
                    *slot = ComplexSlot::from_complex(y2);
                }
                if let Some(slot) = out.get_mut((2 * m).saturating_sub(k)) {
                    *slot = ComplexSlot::from_complex(y3);
                }
            }
            for (t_idx, k) in (1 + n_vec * w..half_m).enumerate() {
                let kk = k.saturating_sub(q_m);
                let (Some(tw), Some(re_p), Some(im_p)) = (
                    last_w.get(tail_w_off + t_idx * 6..tail_w_off + t_idx * 6 + 6),
                    sq1.get(4 * kk..4 * kk + 4),
                    sq3.get(4 * kk..4 * kk + 4),
                ) else {
                    break;
                };
                let (y0, y1, y2, y3) = radf4_last_scalar_planes(re_p, im_p, tw);
                if let Some(slot) = out.get_mut(k) {
                    *slot = ComplexSlot::from_complex(y0);
                }
                if let Some(slot) = out.get_mut(m.saturating_sub(k)) {
                    *slot = ComplexSlot::from_complex(y1);
                }
                if let Some(slot) = out.get_mut(m + k) {
                    *slot = ComplexSlot::from_complex(y2);
                }
                if let Some(slot) = out.get_mut((2 * m).saturating_sub(k)) {
                    *slot = ComplexSlot::from_complex(y3);
                }
            }
        }};
    }
    match output {
        ComplexOut::AoS(out) => pairs_arm!(out),
        ComplexOut::Interleaved(s) => pairs_arm!(s.as_chunks_mut::<2>().0),
        ComplexOut::SoA(out_re, out_im) => {
            let (Some(out_re), Some(out_im)) = (out_re.get_mut(..=2 * m), out_im.get_mut(..=2 * m))
            else {
                return;
            };
            if let (Some(r), Some(i)) = (out_re.get_mut(0), out_im.get_mut(0)) {
                *r = dc.re;
                *i = dc.im;
            }
            if let (Some(r), Some(i)) = (out_re.get_mut(m), out_im.get_mut(m)) {
                *r = q1_0.re;
                *i = q1_0.im;
            }
            if let (Some(r), Some(i)) = (out_re.get_mut(2 * m), out_im.get_mut(2 * m)) {
                *r = nyq.re;
                *i = nyq.im;
            }
            if let (Some(r), Some(i)) = (out_re.get_mut(half_m), out_im.get_mut(half_m)) {
                *r = mid0.re;
                *i = mid0.im;
            }
            if let (Some(r), Some(i)) = (out_re.get_mut(m + half_m), out_im.get_mut(m + half_m)) {
                *r = mid1.re;
                *i = mid1.im;
            }

            for &(src_re, src_im, b_start, b_end, k_base) in &[
                (sq0, sq2, 0, b_split, 0),
                (sq1, sq3, b_split + 1, n_vec, q_m),
            ] {
                for b in b_start..b_end {
                    let k = 1 + b * w;
                    let kk = k - k_base;
                    let (Some(tw), Some(re_p), Some(im_p)) = (
                        last_w.get(b * 6 * w..(b + 1) * 6 * w),
                        src_re.get(4 * kk..4 * (kk + w)),
                        src_im.get(4 * kk..4 * (kk + w)),
                    ) else {
                        break;
                    };
                    butterfly_soa::<S, F, V>(simd, re_p, im_p, tw, out_re, out_im, m, k);
                }
            }
            for l in 0..w {
                let k = k_split + l;
                let (Some(re_p), Some(im_p)) = (if k < q_m {
                    (sq0.get(4 * k..4 * k + 4), sq2.get(4 * k..4 * k + 4))
                } else {
                    let kk = k - q_m;
                    (sq1.get(4 * kk..4 * kk + 4), sq3.get(4 * kk..4 * kk + 4))
                }) else {
                    break;
                };
                let (Some(&t0), Some(&t1), Some(&t2), Some(&t3), Some(&t4), Some(&t5)) = (
                    split_tw.get(l),
                    split_tw.get(w + l),
                    split_tw.get(2 * w + l),
                    split_tw.get(3 * w + l),
                    split_tw.get(4 * w + l),
                    split_tw.get(5 * w + l),
                ) else {
                    break;
                };
                let tw = [t0, t1, t2, t3, t4, t5];
                let (y0, y1, y2, y3) = radf4_last_scalar_planes(re_p, im_p, &tw);
                if let (Some(r), Some(i)) = (out_re.get_mut(k), out_im.get_mut(k)) {
                    *r = y0.re;
                    *i = y0.im;
                }
                let mk = m.saturating_sub(k);
                if let (Some(r), Some(i)) = (out_re.get_mut(mk), out_im.get_mut(mk)) {
                    *r = y1.re;
                    *i = y1.im;
                }
                if let (Some(r), Some(i)) = (out_re.get_mut(m + k), out_im.get_mut(m + k)) {
                    *r = y2.re;
                    *i = y2.im;
                }
                let m2k = (2 * m).saturating_sub(k);
                if let (Some(r), Some(i)) = (out_re.get_mut(m2k), out_im.get_mut(m2k)) {
                    *r = y3.re;
                    *i = y3.im;
                }
            }
            for (t_idx, k) in (1 + n_vec * w..half_m).enumerate() {
                let kk = k.saturating_sub(q_m);
                let (Some(tw), Some(re_p), Some(im_p)) = (
                    last_w.get(tail_w_off + t_idx * 6..tail_w_off + t_idx * 6 + 6),
                    sq1.get(4 * kk..4 * kk + 4),
                    sq3.get(4 * kk..4 * kk + 4),
                ) else {
                    break;
                };
                let (y0, y1, y2, y3) = radf4_last_scalar_planes(re_p, im_p, tw);
                if let (Some(r), Some(i)) = (out_re.get_mut(k), out_im.get_mut(k)) {
                    *r = y0.re;
                    *i = y0.im;
                }
                let mk = m.saturating_sub(k);
                if let (Some(r), Some(i)) = (out_re.get_mut(mk), out_im.get_mut(mk)) {
                    *r = y1.re;
                    *i = y1.im;
                }
                if let (Some(r), Some(i)) = (out_re.get_mut(m + k), out_im.get_mut(m + k)) {
                    *r = y2.re;
                    *i = y2.im;
                }
                let m2k = (2 * m).saturating_sub(k);
                if let (Some(r), Some(i)) = (out_re.get_mut(m2k), out_im.get_mut(m2k)) {
                    *r = y3.re;
                    *i = y3.im;
                }
            }
        }
    }
}
