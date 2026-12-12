// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::simd::SimdVec;
use crate::types::Float;

#[cfg_attr(target_arch = "aarch64", inline(never))]
#[cfg_attr(not(target_arch = "aarch64"), inline(always))]
#[allow(clippy::too_many_arguments)]
pub(super) fn radb4_stage_k_const<S: Simd, F: Float, V: SimdVec<S, F>, const L1_IN: usize>(
    simd: S,
    q0: &[F],
    q1: &[F],
    q2: &[F],
    q3: &[F],
    dst: &mut [F],
    m_out: usize,
    stage_w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let l1_out = L1_IN * 4;
            let half_m = m_out / 2;
            if half_m <= 1 {
                return;
            }
            let half_q = half_m * L1_IN;
            let w = V::LANES;
            let (
                Some((q0_lo, q0_hi)),
                Some((q1_lo, q1_hi)),
                Some((q2_lo, q2_hi)),
                Some((q3_lo, q3_hi)),
            ) = (
                q0.split_at_checked(half_q),
                q1.split_at_checked(half_q),
                q2.split_at_checked(half_q),
                q3.split_at_checked(half_q),
            )
            else {
                return;
            };
            let Some((lo_dst, hi_dst)) = dst.split_at_mut_checked(half_m * l1_out) else {
                return;
            };
            let (
                Some(tw_all),
                Some(q0_p),
                Some(q0_n),
                Some(q1_p),
                Some(q1_n),
                Some(q2_p),
                Some(q2_n),
                Some(q3_p),
                Some(q3_n),
                Some(lo_k),
                Some(hi_k),
            ) = (
                stage_w.get(..(half_m - 1) * 6),
                q0_lo.get(L1_IN..),
                q0_hi.get(L1_IN..),
                q1_lo.get(L1_IN..),
                q1_hi.get(L1_IN..),
                q2_lo.get(L1_IN..),
                q2_hi.get(L1_IN..),
                q3_lo.get(L1_IN..),
                q3_hi.get(L1_IN..),
                lo_dst.get_mut(l1_out..),
                hi_dst.get_mut(l1_out..),
            )
            else {
                return;
            };

            let q0p_iter = q0_p.as_chunks::<L1_IN>().0.iter();
            let q0n_iter = q0_n.as_chunks::<L1_IN>().0.iter().rev();
            let q1p_iter = q1_p.as_chunks::<L1_IN>().0.iter();
            let q1n_iter = q1_n.as_chunks::<L1_IN>().0.iter().rev();
            let q2p_iter = q2_p.as_chunks::<L1_IN>().0.iter();
            let q2n_iter = q2_n.as_chunks::<L1_IN>().0.iter().rev();
            let q3p_iter = q3_p.as_chunks::<L1_IN>().0.iter();
            let q3n_iter = q3_n.as_chunks::<L1_IN>().0.iter().rev();
            let re_iter = lo_k.chunks_exact_mut(l1_out);
            let im_iter = hi_k.chunks_exact_mut(l1_out);

            for ((((((((((tw, s0p), s0n), s1p), s1n), s2p), s2n), s3p), s3n), re_out), im_out) in
                tw_all
                    .as_chunks::<6>()
                    .0
                    .iter()
                    .zip(q0p_iter)
                    .zip(q0n_iter)
                    .zip(q1p_iter)
                    .zip(q1n_iter)
                    .zip(q2p_iter)
                    .zip(q2n_iter)
                    .zip(q3p_iter)
                    .zip(q3n_iter)
                    .zip(re_iter)
                    .zip(im_iter)
            {
                let w1r = V::splat(simd, tw[0]);
                let w1i = V::splat(simd, tw[1]);
                let w3r = V::splat(simd, tw[2]);
                let w3i = V::splat(simd, tw[3]);
                let w2r = V::splat(simd, tw[4]);
                let w2i = V::splat(simd, tw[5]);

                let Some((re0, rest)) = re_out.split_at_mut_checked(L1_IN) else {
                    break;
                };
                let Some((re1, rest)) = rest.split_at_mut_checked(L1_IN) else {
                    break;
                };
                let Some((re2, re3)) = rest.split_at_mut_checked(L1_IN) else {
                    break;
                };
                let Some((im0, rest)) = im_out.split_at_mut_checked(L1_IN) else {
                    break;
                };
                let Some((im1, rest)) = rest.split_at_mut_checked(L1_IN) else {
                    break;
                };
                let Some((im2, im3)) = rest.split_at_mut_checked(L1_IN) else {
                    break;
                };

                let mut j = 0usize;
                while j + w <= L1_IN {
                    let (
                        Some(c0p),
                        Some(c0n),
                        Some(c1p),
                        Some(c1n),
                        Some(c2p),
                        Some(c2n),
                        Some(c3p),
                        Some(c3n),
                    ) = (
                        s0p.get(j..j + w),
                        s0n.get(j..j + w),
                        s1p.get(j..j + w),
                        s1n.get(j..j + w),
                        s2p.get(j..j + w),
                        s2n.get(j..j + w),
                        s3p.get(j..j + w),
                        s3n.get(j..j + w),
                    )
                    else {
                        break;
                    };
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
                        re0.get_mut(j..j + w),
                        re1.get_mut(j..j + w),
                        re2.get_mut(j..j + w),
                        re3.get_mut(j..j + w),
                        im0.get_mut(j..j + w),
                        im1.get_mut(j..j + w),
                        im2.get_mut(j..j + w),
                        im3.get_mut(j..j + w),
                    )
                    else {
                        break;
                    };

                    let y0r = V::load_slice(simd, c0p);
                    let y3r = V::load_slice(simd, c1n);
                    let ar = y0r + y3r;
                    let cr = y0r - y3r;
                    let y1r = V::load_slice(simd, c0n);
                    let y2r = V::load_slice(simd, c1p);
                    let br = y2r + y1r;
                    let di = y2r - y1r;
                    (ar + br).store_slice_at(dr0);
                    let t2r = ar - br;

                    let y0i = V::load_slice(simd, c2p);
                    let y3i = V::load_slice(simd, c3n);
                    let ai = y0i - y3i;
                    let ci = y0i + y3i;
                    let y1i = V::load_slice(simd, c2n);
                    let y2i = V::load_slice(simd, c3p);
                    let bi_v = y2i - y1i;
                    let dr_neg = y1i + y2i;
                    (ai + bi_v).store_slice_at(di0);
                    let t2i = ai - bi_v;

                    t2i.nmadd(w2i, t2r * w2r).store_slice_at(dr2);
                    t2r.madd(w2i, t2i * w2r).store_slice_at(di2);

                    let t1r = cr - dr_neg;
                    let t1i = ci + di;
                    t1i.nmadd(w1i, t1r * w1r).store_slice_at(dr1);
                    t1r.madd(w1i, t1i * w1r).store_slice_at(di1);

                    let t3r = cr + dr_neg;
                    let t3i = ci - di;
                    t3i.nmadd(w3i, t3r * w3r).store_slice_at(dr3);
                    t3r.madd(w3i, t3i * w3r).store_slice_at(di3);

                    j += w;
                }
            }
        },
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn radb4_stage_k_dyn<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    q0: &[F],
    q1: &[F],
    q2: &[F],
    q3: &[F],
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
            if half_m <= 1 || l1_in == 0 {
                return;
            }
            let half_q = half_m * l1_in;
            let w = V::LANES;
            let (
                Some((q0_lo, q0_hi)),
                Some((q1_lo, q1_hi)),
                Some((q2_lo, q2_hi)),
                Some((q3_lo, q3_hi)),
            ) = (
                q0.split_at_checked(half_q),
                q1.split_at_checked(half_q),
                q2.split_at_checked(half_q),
                q3.split_at_checked(half_q),
            )
            else {
                return;
            };
            let Some((lo_dst, hi_dst)) = dst.split_at_mut_checked(half_m * l1_out) else {
                return;
            };
            let (
                Some(tw_all),
                Some(q0_p),
                Some(q0_n),
                Some(q1_p),
                Some(q1_n),
                Some(q2_p),
                Some(q2_n),
                Some(q3_p),
                Some(q3_n),
                Some(lo_k),
                Some(hi_k),
            ) = (
                stage_w.get(..(half_m - 1) * 6),
                q0_lo.get(l1_in..),
                q0_hi.get(l1_in..),
                q1_lo.get(l1_in..),
                q1_hi.get(l1_in..),
                q2_lo.get(l1_in..),
                q2_hi.get(l1_in..),
                q3_lo.get(l1_in..),
                q3_hi.get(l1_in..),
                lo_dst.get_mut(l1_out..),
                hi_dst.get_mut(l1_out..),
            )
            else {
                return;
            };

            for ((((((((((tw, s0p), s0n), s1p), s1n), s2p), s2n), s3p), s3n), re_out), im_out) in
                tw_all
                    .as_chunks::<6>()
                    .0
                    .iter()
                    .zip(q0_p.chunks_exact(l1_in))
                    .zip(q0_n.chunks_exact(l1_in).rev())
                    .zip(q1_p.chunks_exact(l1_in))
                    .zip(q1_n.chunks_exact(l1_in).rev())
                    .zip(q2_p.chunks_exact(l1_in))
                    .zip(q2_n.chunks_exact(l1_in).rev())
                    .zip(q3_p.chunks_exact(l1_in))
                    .zip(q3_n.chunks_exact(l1_in).rev())
                    .zip(lo_k.chunks_exact_mut(l1_out))
                    .zip(hi_k.chunks_exact_mut(l1_out))
            {
                let w1r = V::splat(simd, tw[0]);
                let w1i = V::splat(simd, tw[1]);
                let w3r = V::splat(simd, tw[2]);
                let w3i = V::splat(simd, tw[3]);
                let w2r = V::splat(simd, tw[4]);
                let w2i = V::splat(simd, tw[5]);

                let Some((re0, rest)) = re_out.split_at_mut_checked(l1_in) else {
                    break;
                };
                let Some((re1, rest)) = rest.split_at_mut_checked(l1_in) else {
                    break;
                };
                let Some((re2, re3)) = rest.split_at_mut_checked(l1_in) else {
                    break;
                };
                let Some((im0, rest)) = im_out.split_at_mut_checked(l1_in) else {
                    break;
                };
                let Some((im1, rest)) = rest.split_at_mut_checked(l1_in) else {
                    break;
                };
                let Some((im2, im3)) = rest.split_at_mut_checked(l1_in) else {
                    break;
                };

                let mut j = 0usize;
                while j + w <= l1_in {
                    let (
                        Some(c0p),
                        Some(c0n),
                        Some(c1p),
                        Some(c1n),
                        Some(c2p),
                        Some(c2n),
                        Some(c3p),
                        Some(c3n),
                    ) = (
                        s0p.get(j..j + w),
                        s0n.get(j..j + w),
                        s1p.get(j..j + w),
                        s1n.get(j..j + w),
                        s2p.get(j..j + w),
                        s2n.get(j..j + w),
                        s3p.get(j..j + w),
                        s3n.get(j..j + w),
                    )
                    else {
                        break;
                    };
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
                        re0.get_mut(j..j + w),
                        re1.get_mut(j..j + w),
                        re2.get_mut(j..j + w),
                        re3.get_mut(j..j + w),
                        im0.get_mut(j..j + w),
                        im1.get_mut(j..j + w),
                        im2.get_mut(j..j + w),
                        im3.get_mut(j..j + w),
                    )
                    else {
                        break;
                    };

                    let y0r = V::load_slice(simd, c0p);
                    let y3r = V::load_slice(simd, c1n);
                    let ar = y0r + y3r;
                    let cr = y0r - y3r;
                    let y1r = V::load_slice(simd, c0n);
                    let y2r = V::load_slice(simd, c1p);
                    let br = y2r + y1r;
                    let di = y2r - y1r;
                    (ar + br).store_slice_at(dr0);
                    let t2r = ar - br;

                    let y0i = V::load_slice(simd, c2p);
                    let y3i = V::load_slice(simd, c3n);
                    let ai = y0i - y3i;
                    let ci = y0i + y3i;
                    let y1i = V::load_slice(simd, c2n);
                    let y2i = V::load_slice(simd, c3p);
                    let bi_v = y2i - y1i;
                    let dr_neg = y1i + y2i;
                    (ai + bi_v).store_slice_at(di0);
                    let t2i = ai - bi_v;

                    t2i.nmadd(w2i, t2r * w2r).store_slice_at(dr2);
                    t2r.madd(w2i, t2i * w2r).store_slice_at(di2);

                    let t1r = cr - dr_neg;
                    let t1i = ci + di;
                    t1i.nmadd(w1i, t1r * w1r).store_slice_at(dr1);
                    t1r.madd(w1i, t1i * w1r).store_slice_at(di1);

                    let t3r = cr + dr_neg;
                    let t3i = ci - di;
                    t3i.nmadd(w3i, t3r * w3r).store_slice_at(dr3);
                    t3r.madd(w3i, t3i * w3r).store_slice_at(di3);

                    j += w;
                }
            }
        },
    )
}

/// Final backward stage for even orders (`m = 4 -> 1`, `l1_in = n / 4`).
/// Peak live SIMD registers: 6. Zero `fneg`.
#[inline(always)]
pub(super) fn radb4_last<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    src: &[F],
    output: &mut [F],
    l1_in: usize,
) {
    let (d0_s, rest) = src.split_at(l1_in);
    let (d1_s, rest) = rest.split_at(l1_in);
    let (d2_s, d3_s) = rest.split_at(l1_in);

    let (x0_s, rest) = output.split_at_mut(l1_in);
    let (x1_s, rest) = rest.split_at_mut(l1_in);
    let (x2_s, x3_s) = rest.split_at_mut(l1_in);

    let w = V::LANES;
    for (((((((d0c, d1c), d2c), d3c), x0c), x1c), x2c), x3c) in d0_s
        .chunks_exact(w)
        .zip(d1_s.chunks_exact(w))
        .zip(d2_s.chunks_exact(w))
        .zip(d3_s.chunks_exact(w))
        .zip(x0_s.chunks_exact_mut(w))
        .zip(x1_s.chunks_exact_mut(w))
        .zip(x2_s.chunks_exact_mut(w))
        .zip(x3_s.chunks_exact_mut(w))
    {
        let d0 = V::load_slice(simd, d0c);
        let d2 = V::load_slice(simd, d2c);
        let t0 = d0 + d2;
        let t2 = d0 - d2;
        let d1 = V::load_slice(simd, d1c);
        let d3 = V::load_slice(simd, d3c);

        (t0 + d1).store_slice_at(x0c);
        (t0 - d1).store_slice_at(x2c);
        (t2 - d3).store_slice_at(x1c);
        (t2 + d3).store_slice_at(x3c);
    }
}

/// Final backward stage for odd orders (`m = 8 -> 1`, `l1_in = n / 8`).
/// Exact adjoint of `radf8_first`. Peak live SIMD registers: 10. Zero `fneg`.
#[inline(always)]
pub(super) fn radb8_last<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    src: &[F],
    output: &mut [F],
    l1_in: usize,
) {
    let h = V::splat(simd, F::from_f64(core::f64::consts::FRAC_1_SQRT_2));
    let n = l1_in * 8;
    let src = &src[..n];
    let dst = &mut output[..n];

    let (p0_s, rest) = src.split_at(l1_in);
    let (p1_s, rest) = rest.split_at(l1_in);
    let (p2_s, rest) = rest.split_at(l1_in);
    let (p3_s, rest) = rest.split_at(l1_in);
    let (p4_s, rest) = rest.split_at(l1_in);
    let (p5_s, rest) = rest.split_at(l1_in);
    let (p6_s, p7_s) = rest.split_at(l1_in);

    let (x0_s, rest) = dst.split_at_mut(l1_in);
    let (x1_s, rest) = rest.split_at_mut(l1_in);
    let (x2_s, rest) = rest.split_at_mut(l1_in);
    let (x3_s, rest) = rest.split_at_mut(l1_in);
    let (x4_s, rest) = rest.split_at_mut(l1_in);
    let (x5_s, rest) = rest.split_at_mut(l1_in);
    let (x6_s, x7_s) = rest.split_at_mut(l1_in);

    let w = V::LANES;
    let in_a = p0_s
        .chunks_exact(w)
        .zip(p1_s.chunks_exact(w))
        .zip(p2_s.chunks_exact(w))
        .zip(p3_s.chunks_exact(w));
    let in_b = p4_s
        .chunks_exact(w)
        .zip(p5_s.chunks_exact(w))
        .zip(p6_s.chunks_exact(w))
        .zip(p7_s.chunks_exact(w));
    let out_a = x0_s
        .chunks_exact_mut(w)
        .zip(x1_s.chunks_exact_mut(w))
        .zip(x2_s.chunks_exact_mut(w))
        .zip(x3_s.chunks_exact_mut(w));
    let out_b = x4_s
        .chunks_exact_mut(w)
        .zip(x5_s.chunks_exact_mut(w))
        .zip(x6_s.chunks_exact_mut(w))
        .zip(x7_s.chunks_exact_mut(w));

    for ((in_a, in_b), (out_a, out_b)) in in_a.zip(in_b).zip(out_a.zip(out_b)) {
        let (((p0c, p1c), p2c), p3c) = in_a;
        let (((p4c, p5c), p6c), p7c) = in_b;
        let (((x0c, x1c), x2c), x3c) = out_a;
        let (((x4c, x5c), x6c), x7c) = out_b;

        let p0 = V::load_slice(simd, p0c);
        let p4 = V::load_slice(simd, p4c);
        let e0 = p0 + p4;
        let o0 = p0 - p4;

        let e2 = V::load_slice(simd, p2c);
        let o2_neg = V::load_slice(simd, p6c);

        let s0 = e0 + e2;
        let s2 = e0 - e2;
        let s1 = o0 - o2_neg;
        let s3 = o0 + o2_neg;

        let p1 = V::load_slice(simd, p1c);
        let p3 = V::load_slice(simd, p3c);
        let d0 = p1 + p3;
        let u = (p1 - p3) * h;

        let p5 = V::load_slice(simd, p5c);
        let p7 = V::load_slice(simd, p7c);
        let d2 = p5 - p7;
        let v = (p5 + p7) * h;

        let d1 = u - v;
        let d3 = u + v;

        (s0 + d0).store_slice_at(x0c);
        (s0 - d0).store_slice_at(x4c);
        (s2 - d2).store_slice_at(x2c);
        (s2 + d2).store_slice_at(x6c);
        (s1 + d1).store_slice_at(x1c);
        (s1 - d1).store_slice_at(x5c);
        (s3 - d3).store_slice_at(x3c);
        (s3 + d3).store_slice_at(x7c);
    }
}
