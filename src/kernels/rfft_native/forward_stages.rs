// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::simd::SimdVec;
use crate::types::Float;

use super::plan::*;

/// Stage 1 for even orders (`m = 1 -> 4`, `l1_out = n / 4`).
/// Peak live SIMD registers: 6. Zero `fneg`.
#[inline(always)]
pub(super) fn radf4_first<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    input: &[F],
    dst: &mut [F],
    l1_out: usize,
    qs: usize,
) {
    let (x0_s, rest) = input.split_at(l1_out);
    let (x1_s, rest) = rest.split_at(l1_out);
    let (x2_s, x3_s) = rest.split_at(l1_out);

    let Some((d0_s, d1_s, d2_s, d3_s)) = split_quads_mut(dst, l1_out, qs) else {
        return;
    };

    let w = V::LANES;
    for (((((((x0c, x1c), x2c), x3c), d0c), d1c), d2c), d3c) in x0_s
        .chunks_exact(w)
        .zip(x1_s.chunks_exact(w))
        .zip(x2_s.chunks_exact(w))
        .zip(x3_s.chunks_exact(w))
        .zip(d0_s.chunks_exact_mut(w))
        .zip(d1_s.chunks_exact_mut(w))
        .zip(d2_s.chunks_exact_mut(w))
        .zip(d3_s.chunks_exact_mut(w))
    {
        let x0 = V::load_slice(simd, x0c);
        let x2 = V::load_slice(simd, x2c);
        let t0 = x0 + x2;
        let t1 = x0 - x2;
        let x1 = V::load_slice(simd, x1c);
        let x3 = V::load_slice(simd, x3c);
        let t2 = x1 + x3;
        let t3 = x3 - x1;

        (t0 + t2).store_slice_at(d0c);
        t1.store_slice_at(d1c);
        (t0 - t2).store_slice_at(d2c);
        t3.store_slice_at(d3c);
    }
}

/// Stage 1 for odd orders (`m = 1 -> 8`, `l1_out = n / 8`).
/// Fuses `radf2_first + radf4(m=2)` into a single pass. Peak live SIMD registers: 10. Zero `fneg`.
#[inline(always)]
pub(super) fn radf8_first<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    input: &[F],
    dst: &mut [F],
    l1_out: usize,
    qs: usize,
) {
    let h = V::splat(simd, F::from_f64(core::f64::consts::FRAC_1_SQRT_2));
    let n = l1_out * 8;
    let q = l1_out * 2;
    let src = &input[..n];

    let (x0_s, rest) = src.split_at(l1_out);
    let (x1_s, rest) = rest.split_at(l1_out);
    let (x2_s, rest) = rest.split_at(l1_out);
    let (x3_s, rest) = rest.split_at(l1_out);
    let (x4_s, rest) = rest.split_at(l1_out);
    let (x5_s, rest) = rest.split_at(l1_out);
    let (x6_s, x7_s) = rest.split_at(l1_out);

    let Some((dq0, dq1, dq2, dq3)) = split_quads_mut(dst, q, qs) else {
        return;
    };
    let (d0_s, d1_s) = dq0.split_at_mut(l1_out);
    let (d2_s, d3_s) = dq1.split_at_mut(l1_out);
    let (d4_s, d5_s) = dq2.split_at_mut(l1_out);
    let (d6_s, d7_s) = dq3.split_at_mut(l1_out);

    let w = V::LANES;
    let in_a = x0_s
        .chunks_exact(w)
        .zip(x1_s.chunks_exact(w))
        .zip(x2_s.chunks_exact(w))
        .zip(x3_s.chunks_exact(w));
    let in_b = x4_s
        .chunks_exact(w)
        .zip(x5_s.chunks_exact(w))
        .zip(x6_s.chunks_exact(w))
        .zip(x7_s.chunks_exact(w));
    let out_a = d0_s
        .chunks_exact_mut(w)
        .zip(d1_s.chunks_exact_mut(w))
        .zip(d2_s.chunks_exact_mut(w))
        .zip(d3_s.chunks_exact_mut(w));
    let out_b = d4_s
        .chunks_exact_mut(w)
        .zip(d5_s.chunks_exact_mut(w))
        .zip(d6_s.chunks_exact_mut(w))
        .zip(d7_s.chunks_exact_mut(w));

    for ((in_a, in_b), (out_a, out_b)) in in_a.zip(in_b).zip(out_a.zip(out_b)) {
        let (((x0c, x1c), x2c), x3c) = in_a;
        let (((x4c, x5c), x6c), x7c) = in_b;
        let (((d0c, d1c), d2c), d3c) = out_a;
        let (((d4c, d5c), d6c), d7c) = out_b;

        let x0 = V::load_slice(simd, x0c);
        let x4 = V::load_slice(simd, x4c);
        let s0 = x0 + x4;
        let d0 = x0 - x4;

        let x2 = V::load_slice(simd, x2c);
        let x6 = V::load_slice(simd, x6c);
        let s2 = x2 + x6;
        let d2 = x6 - x2;

        let e0 = s0 + s2;
        let e2 = s0 - s2;

        let x1 = V::load_slice(simd, x1c);
        let x5 = V::load_slice(simd, x5c);
        let s1 = x1 + x5;
        let d1 = x1 - x5;

        let x3 = V::load_slice(simd, x3c);
        let x7 = V::load_slice(simd, x7c);
        let s3 = x3 + x7;
        let d3 = x7 - x3;

        let o0 = s1 + s3;
        let o2_neg = s3 - s1;

        (e0 + o0).store_slice_at(d0c);
        (e0 - o0).store_slice_at(d4c);
        e2.store_slice_at(d2c);
        o2_neg.store_slice_at(d6c);

        let u = (d1 + d3) * h;
        let v = (d3 - d1) * h;

        (d0 + u).store_slice_at(d1c);
        (d2 + v).store_slice_at(d5c);
        (d0 - u).store_slice_at(d3c);
        (v - d2).store_slice_at(d7c);
    }
}

/// Intermediate `radf4` stage (`m >= 4`, `l1_out >= V::LANES`, `l1 = 4 * l1_out`).
/// Peak live SIMD registers: 10 (JIT scalar twiddle splat). Zero `fneg`.
#[inline(always)]
pub(super) fn radf4_stage<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    src: &[F],
    dst: &mut [F],
    m: usize,
    l1_out: usize,
    qs: usize,
    stage_w: &[F],
) {
    let l1 = l1_out * 4;
    let half_m = m / 2;
    let q = m * l1_out; // n / 4
    let Some((sq0, sq1, sq2, sq3)) = split_quads(src, q, qs) else {
        return;
    };
    let Some((q0, q1, q2, q3)) = split_quads_mut(dst, q, qs) else {
        return;
    };
    let w = V::LANES;

    // 1. k = 0 (DC plane -> planes 0, m, 2m, 3m)
    {
        let Some(p0) = sq0.get(..l1) else {
            return;
        };
        let Some((r0, rest)) = p0.split_at_checked(l1_out) else {
            return;
        };
        let Some((r1, rest)) = rest.split_at_checked(l1_out) else {
            return;
        };
        let Some((r2, r3)) = rest.split_at_checked(l1_out) else {
            return;
        };
        let (Some(d0), Some(d1), Some(d2), Some(d3)) = (
            q0.get_mut(..l1_out),
            q1.get_mut(..l1_out),
            q2.get_mut(..l1_out),
            q3.get_mut(..l1_out),
        ) else {
            return;
        };
        for (((((((c0c, c1c), c2c), c3c), o0c), o1c), o2c), o3c) in r0
            .chunks_exact(w)
            .zip(r1.chunks_exact(w))
            .zip(r2.chunks_exact(w))
            .zip(r3.chunks_exact(w))
            .zip(d0.chunks_exact_mut(w))
            .zip(d1.chunks_exact_mut(w))
            .zip(d2.chunks_exact_mut(w))
            .zip(d3.chunks_exact_mut(w))
        {
            let c0 = V::load_slice(simd, c0c);
            let c2 = V::load_slice(simd, c2c);
            let t0 = c0 + c2;
            let t1 = c0 - c2;
            let c1 = V::load_slice(simd, c1c);
            let c3 = V::load_slice(simd, c3c);
            let t2 = c1 + c3;
            let t3 = c3 - c1;
            (t0 + t2).store_slice_at(o0c);
            t1.store_slice_at(o1c);
            (t0 - t2).store_slice_at(o2c);
            t3.store_slice_at(o3c);
        }
    }

    // 2. k = m / 2 (Nyquist plane -> planes m/2, 3m/2, 5m/2, 7m/2)
    {
        let h = V::splat(simd, F::from_f64(core::f64::consts::FRAC_1_SQRT_2));
        let neg_h = V::splat(simd, F::from_f64(-core::f64::consts::FRAC_1_SQRT_2));
        let Some(pm) = sq2.get(..l1) else {
            return;
        };
        let Some((r0, rest)) = pm.split_at_checked(l1_out) else {
            return;
        };
        let Some((r1, rest)) = rest.split_at_checked(l1_out) else {
            return;
        };
        let Some((r2, r3)) = rest.split_at_checked(l1_out) else {
            return;
        };
        let off = half_m * l1_out;
        let (Some(d0), Some(d1), Some(d2), Some(d3)) = (
            q0.get_mut(off..off + l1_out),
            q1.get_mut(off..off + l1_out),
            q2.get_mut(off..off + l1_out),
            q3.get_mut(off..off + l1_out),
        ) else {
            return;
        };
        for (((((((c0c, c1c), c2c), c3c), o0c), o1c), o2c), o3c) in r0
            .chunks_exact(w)
            .zip(r1.chunks_exact(w))
            .zip(r2.chunks_exact(w))
            .zip(r3.chunks_exact(w))
            .zip(d0.chunks_exact_mut(w))
            .zip(d1.chunks_exact_mut(w))
            .zip(d2.chunks_exact_mut(w))
            .zip(d3.chunks_exact_mut(w))
        {
            let c0 = V::load_slice(simd, c0c);
            let c1 = V::load_slice(simd, c1c);
            let c2 = V::load_slice(simd, c2c);
            let c3 = V::load_slice(simd, c3c);
            let u = (c1 - c3) * h;
            let v_neg = (c1 + c3) * neg_h;
            (c0 + u).store_slice_at(o0c);
            (c0 - u).store_slice_at(o1c);
            (v_neg - c2).store_slice_at(o2c);
            (c2 + v_neg).store_slice_at(o3c);
        }
    }

    // 3. 1 <= k < m / 2 (general complex planes)
    // Specialize power-of-4 compile-time L1_OUT and split q0..q3 into disjoint lo/hi halves
    // so 1*L1_OUT..3*L1_OUT fold into immediate displacements with 0 GPR spills.
    match l1_out {
        4 => {
            radf4_stage_k_const::<S, F, V, 4>(simd, sq0, sq1, sq2, sq3, q0, q1, q2, q3, m, stage_w)
        }
        16 => {
            radf4_stage_k_const::<S, F, V, 16>(simd, sq0, sq1, sq2, sq3, q0, q1, q2, q3, m, stage_w)
        }
        64 => {
            radf4_stage_k_const::<S, F, V, 64>(simd, sq0, sq1, sq2, sq3, q0, q1, q2, q3, m, stage_w)
        }
        _ => radf4_stage_k_dyn::<S, F, V>(
            simd, sq0, sq1, sq2, sq3, q0, q1, q2, q3, m, l1_out, stage_w,
        ),
    }
}

/// Out-of-line SIMD wrapper for `radf4_stage` used by generic `N >= 1024..32768` loops.
/// Prevents LLVM from inlining all 4 `l1_out` specializations into `run_generic` (which inflated
/// AVX2/AVX-512 stack frames > 2048 B and exposed inner-loop panic edges on ARM64 NEON).
#[inline(never)]
pub(super) fn radf4_stage_generic<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    src: &[F],
    dst: &mut [F],
    m: usize,
    l1_out: usize,
    qs: usize,
    stage_w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || radf4_stage::<S, F, V>(simd, src, dst, m, l1_out, qs, stage_w),
    );
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn radf4_stage_k_const<S: Simd, F: Float, V: SimdVec<S, F>, const L1_OUT: usize>(
    simd: S,
    sq0: &[F],
    sq1: &[F],
    sq2: &[F],
    sq3: &[F],
    q0: &mut [F],
    q1: &mut [F],
    q2: &mut [F],
    q3: &mut [F],
    m: usize,
    stage_w: &[F],
) {
    let l1 = L1_OUT * 4;
    let q_m = m / 4;
    let half_m = m / 2;
    let half_q = half_m * L1_OUT;
    let w = V::LANES;
    let n_blocks = L1_OUT / w;
    let (Some((q0_lo, q0_hi)), Some((q1_lo, q1_hi)), Some((q2_lo, q2_hi)), Some((q3_lo, q3_hi))) = (
        q0.split_at_mut_checked(half_q),
        q1.split_at_mut_checked(half_q),
        q2.split_at_mut_checked(half_q),
        q3.split_at_mut_checked(half_q),
    ) else {
        return;
    };

    for half in 0..2usize {
        let (src_re, src_im, k_start, k_end, k_base) = if half == 0 {
            (sq0, sq2, 1, q_m, 0)
        } else {
            (sq1, sq3, q_m, half_m, q_m)
        };
        for k in k_start..k_end {
            let Some(tw) = stage_w.get((k - 1) * 6..(k - 1) * 6 + 6) else {
                break;
            };
            let w1r = V::splat(simd, tw[0]);
            let w1i = V::splat(simd, tw[1]);
            let w3r = V::splat(simd, tw[2]);
            let w3i = V::splat(simd, tw[3]);
            let w2r = V::splat(simd, tw[4]);
            let w2i = V::splat(simd, tw[5]);

            let kk = k - k_base;
            let (Some(re_in), Some(im_in)) = (
                src_re.get(kk * l1..(kk + 1) * l1),
                src_im.get(kk * l1..(kk + 1) * l1),
            ) else {
                break;
            };

            let off_pos = k * L1_OUT;
            let off_neg = (half_m - k) * L1_OUT;
            let (
                Some(d0p),
                Some(d0n),
                Some(d1p),
                Some(d1n),
                Some(d2p),
                Some(d2n),
                Some(d3p),
                Some(d3n),
            ) = (
                q0_lo.get_mut(off_pos..off_pos + L1_OUT),
                q0_hi.get_mut(off_neg..off_neg + L1_OUT),
                q1_lo.get_mut(off_pos..off_pos + L1_OUT),
                q1_hi.get_mut(off_neg..off_neg + L1_OUT),
                q2_lo.get_mut(off_pos..off_pos + L1_OUT),
                q2_hi.get_mut(off_neg..off_neg + L1_OUT),
                q3_lo.get_mut(off_pos..off_pos + L1_OUT),
                q3_hi.get_mut(off_neg..off_neg + L1_OUT),
            )
            else {
                break;
            };

            for bi in 0..n_blocks {
                let j = bi * w;
                let (
                    Some(r0s),
                    Some(r1s),
                    Some(r2s),
                    Some(r3s),
                    Some(i0s),
                    Some(i1s),
                    Some(i2s),
                    Some(i3s),
                ) = (
                    re_in.get(j..j + w),
                    re_in.get(L1_OUT + j..L1_OUT + j + w),
                    re_in.get(2 * L1_OUT + j..2 * L1_OUT + j + w),
                    re_in.get(3 * L1_OUT + j..3 * L1_OUT + j + w),
                    im_in.get(j..j + w),
                    im_in.get(L1_OUT + j..L1_OUT + j + w),
                    im_in.get(2 * L1_OUT + j..2 * L1_OUT + j + w),
                    im_in.get(3 * L1_OUT + j..3 * L1_OUT + j + w),
                )
                else {
                    break;
                };
                let (
                    Some(o0p),
                    Some(o0n),
                    Some(o1p),
                    Some(o1n),
                    Some(o2p),
                    Some(o2n),
                    Some(o3p),
                    Some(o3n),
                ) = (
                    d0p.get_mut(j..j + w),
                    d0n.get_mut(j..j + w),
                    d1p.get_mut(j..j + w),
                    d1n.get_mut(j..j + w),
                    d2p.get_mut(j..j + w),
                    d2n.get_mut(j..j + w),
                    d3p.get_mut(j..j + w),
                    d3n.get_mut(j..j + w),
                )
                else {
                    break;
                };

                let c1r = V::load_slice(simd, r1s);
                let c1i = V::load_slice(simd, i1s);
                let t1r = c1i.madd(w1i, c1r * w1r);
                let t1i = c1r.nmadd(w1i, c1i * w1r);

                let c3r = V::load_slice(simd, r3s);
                let c3i = V::load_slice(simd, i3s);
                let t3r = c3i.madd(w3i, c3r * w3r);
                let t3i = c3r.nmadd(w3i, c3i * w3r);

                let cr = t1r + t3r;
                let ci = t1i + t3i;
                let dr = t1r - t3r;
                let di = t1i - t3i;

                let c2r = V::load_slice(simd, r2s);
                let c2i = V::load_slice(simd, i2s);
                let t2r = c2i.madd(w2i, c2r * w2r);
                let t2i = c2r.nmadd(w2i, c2i * w2r);

                let c0r = V::load_slice(simd, r0s);
                let ar = c0r + t2r;
                let br = c0r - t2r;
                (ar + cr).store_slice_at(o0p);
                (ar - cr).store_slice_at(o1n);
                (br - di).store_slice_at(o0n);
                (br + di).store_slice_at(o1p);

                let c0i = V::load_slice(simd, i0s);
                let ai = c0i + t2i;
                (ai + ci).store_slice_at(o2p);
                (ci - ai).store_slice_at(o3n);
                let bi_v = c0i - t2i;
                let bi_neg = t2i - c0i;
                (bi_neg - dr).store_slice_at(o2n);
                (bi_v - dr).store_slice_at(o3p);
            }
        }
    }
}

#[cfg_attr(target_arch = "x86_64", inline(never))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
#[allow(clippy::too_many_arguments)]
pub(super) fn radf4_stage_k_dyn<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    sq0: &[F],
    sq1: &[F],
    sq2: &[F],
    sq3: &[F],
    q0: &mut [F],
    q1: &mut [F],
    q2: &mut [F],
    q3: &mut [F],
    m: usize,
    l1_out: usize,
    stage_w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let l1 = l1_out * 4;
            let q_m = m / 4;
            let half_m = m / 2;
            let half_q = half_m * l1_out;
            let w = V::LANES;
            let n_blocks = l1_out / w;
            let (
                Some((q0_lo, q0_hi)),
                Some((q1_lo, q1_hi)),
                Some((q2_lo, q2_hi)),
                Some((q3_lo, q3_hi)),
            ) = (
                q0.split_at_mut_checked(half_q),
                q1.split_at_mut_checked(half_q),
                q2.split_at_mut_checked(half_q),
                q3.split_at_mut_checked(half_q),
            )
            else {
                return;
            };
            for half in 0..2usize {
                let (src_re, src_im, k_start, k_end, k_base) = if half == 0 {
                    (sq0, sq2, 1, q_m, 0)
                } else {
                    (sq1, sq3, q_m, half_m, q_m)
                };
                for k in k_start..k_end {
                    let Some(tw) = stage_w.get((k - 1) * 6..(k - 1) * 6 + 6) else {
                        break;
                    };
                    let w1r = V::splat(simd, tw[0]);
                    let w1i = V::splat(simd, tw[1]);
                    let w3r = V::splat(simd, tw[2]);
                    let w3i = V::splat(simd, tw[3]);
                    let w2r = V::splat(simd, tw[4]);
                    let w2i = V::splat(simd, tw[5]);

                    let kk = k - k_base;
                    let (Some(re_in), Some(im_in)) = (
                        src_re.get(kk * l1..(kk + 1) * l1),
                        src_im.get(kk * l1..(kk + 1) * l1),
                    ) else {
                        break;
                    };

                    let off_pos = k * l1_out;
                    let off_neg = (half_m - k) * l1_out;
                    let (
                        Some(d0p),
                        Some(d0n),
                        Some(d1p),
                        Some(d1n),
                        Some(d2p),
                        Some(d2n),
                        Some(d3p),
                        Some(d3n),
                    ) = (
                        q0_lo.get_mut(off_pos..off_pos + l1_out),
                        q0_hi.get_mut(off_neg..off_neg + l1_out),
                        q1_lo.get_mut(off_pos..off_pos + l1_out),
                        q1_hi.get_mut(off_neg..off_neg + l1_out),
                        q2_lo.get_mut(off_pos..off_pos + l1_out),
                        q2_hi.get_mut(off_neg..off_neg + l1_out),
                        q3_lo.get_mut(off_pos..off_pos + l1_out),
                        q3_hi.get_mut(off_neg..off_neg + l1_out),
                    )
                    else {
                        break;
                    };

                    for bi in 0..n_blocks {
                        let j = bi * w;
                        let (
                            Some(r0s),
                            Some(r1s),
                            Some(r2s),
                            Some(r3s),
                            Some(i0s),
                            Some(i1s),
                            Some(i2s),
                            Some(i3s),
                        ) = (
                            re_in.get(j..j + w),
                            re_in.get(l1_out + j..l1_out + j + w),
                            re_in.get(2 * l1_out + j..2 * l1_out + j + w),
                            re_in.get(3 * l1_out + j..3 * l1_out + j + w),
                            im_in.get(j..j + w),
                            im_in.get(l1_out + j..l1_out + j + w),
                            im_in.get(2 * l1_out + j..2 * l1_out + j + w),
                            im_in.get(3 * l1_out + j..3 * l1_out + j + w),
                        )
                        else {
                            break;
                        };
                        let (
                            Some(o0p),
                            Some(o0n),
                            Some(o1p),
                            Some(o1n),
                            Some(o2p),
                            Some(o2n),
                            Some(o3p),
                            Some(o3n),
                        ) = (
                            d0p.get_mut(j..j + w),
                            d0n.get_mut(j..j + w),
                            d1p.get_mut(j..j + w),
                            d1n.get_mut(j..j + w),
                            d2p.get_mut(j..j + w),
                            d2n.get_mut(j..j + w),
                            d3p.get_mut(j..j + w),
                            d3n.get_mut(j..j + w),
                        )
                        else {
                            break;
                        };

                        let c1r = V::load_slice(simd, r1s);
                        let c1i = V::load_slice(simd, i1s);
                        let t1r = c1i.madd(w1i, c1r * w1r);
                        let t1i = c1r.nmadd(w1i, c1i * w1r);

                        let c3r = V::load_slice(simd, r3s);
                        let c3i = V::load_slice(simd, i3s);
                        let t3r = c3i.madd(w3i, c3r * w3r);
                        let t3i = c3r.nmadd(w3i, c3i * w3r);

                        let cr = t1r + t3r;
                        let ci = t1i + t3i;
                        let dr = t1r - t3r;
                        let di = t1i - t3i;

                        let c2r = V::load_slice(simd, r2s);
                        let c2i = V::load_slice(simd, i2s);
                        let t2r = c2i.madd(w2i, c2r * w2r);
                        let t2i = c2r.nmadd(w2i, c2i * w2r);

                        let c0r = V::load_slice(simd, r0s);
                        let ar = c0r + t2r;
                        let br = c0r - t2r;
                        (ar + cr).store_slice_at(o0p);
                        (ar - cr).store_slice_at(o1n);
                        (br - di).store_slice_at(o0n);
                        (br + di).store_slice_at(o1p);

                        let c0i = V::load_slice(simd, i0s);
                        let ai = c0i + t2i;
                        (ai + ci).store_slice_at(o2p);
                        (ci - ai).store_slice_at(o3n);
                        let bi_v = c0i - t2i;
                        let bi_neg = t2i - c0i;
                        (bi_neg - dr).store_slice_at(o2n);
                        (bi_v - dr).store_slice_at(o3p);
                    }
                }
            }
        },
    );
}
