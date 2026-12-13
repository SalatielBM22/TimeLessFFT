// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::kernels::execute::SpectrumIn;
use crate::simd::{FloatSimd, SimdVec};
use crate::types::{Complex, ComplexIn, Float};

use super::backward_last::*;
use super::backward_stages::*;
use super::forward_last::radf4_last_scalar_bin;
use super::forward_stages::*;
use super::l1::radf4_stage_const;
use super::plan::*;

/// Final forward stage (`m -> 4*m`, `l1 = 4 -> 1`) emitting the opaque unordered layout.
/// Peak live SIMD registers: 12. Zero `fneg`, zero `reverse`, zero AoS interleave.
#[inline(always)]
fn radf4_last_unordered<S: Simd, F: Float, V: NativeRfftVec<S, F>>(
    simd: S,
    src: &[F],
    output: &mut [F],
    m: usize,
    last_w: &[F],
) {
    let n = 4 * m;
    let half_m = m / 2;
    let w = V::LANES;
    let n_vec = (half_m - 1) / w;
    let tail_w_off = n_vec * 6 * w;
    let vec_end = 4 + n_vec * 8 * w;

    let src = &src[..n];
    let out = &mut output[..n];

    // k = 0 -> DC, Nyquist, X[N/4]
    {
        let p = &src[0..4];
        let t0 = p[0] + p[2];
        let t1 = p[0] - p[2];
        let t2 = p[1] + p[3];
        let t3 = p[3] - p[1];
        out[0] = t0 + t2;
        out[1] = t0 - t2;
        out[2] = t1;
        out[3] = t3;
    }

    // Vectorized bulk: 4 sequential SoA pairs of width W per block (zero reverse, zero scatter)
    let (src_re, src_im) = src.split_at(4 * half_m);
    let src_vec_end = 4 * (1 + n_vec * w);
    for (((tw, sr), si), ob) in last_w[..n_vec * 6 * w]
        .chunks_exact(6 * w)
        .zip(src_re[4..src_vec_end].chunks_exact(4 * w))
        .zip(src_im[4..src_vec_end].chunks_exact(4 * w))
        .zip(out[4..vec_end].chunks_exact_mut(8 * w))
    {
        let (c0r, c1r, c2r, c3r) = V::load_4x_transposed(simd, sr);
        let (c0i, c1i, c2i, c3i) = V::load_4x_transposed(simd, si);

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
        let br = c0r - t2r;
        let bi = c0i - t2i;
        let bi_neg = t2i - c0i;

        let (o0r, rest) = ob.split_at_mut(w);
        let (o0i, rest) = rest.split_at_mut(w);
        let (o3r, rest) = rest.split_at_mut(w);
        let (o3i, rest) = rest.split_at_mut(w);
        let (o1r, rest) = rest.split_at_mut(w);
        let (o1i, rest) = rest.split_at_mut(w);
        let (o2r, o2i) = rest.split_at_mut(w);

        (ar + cr).store_slice_at(o0r);
        (ai + ci).store_slice_at(o0i);
        (ar - cr).store_slice_at(o3r);
        (ci - ai).store_slice_at(o3i);
        (br - di).store_slice_at(o1r);
        (bi_neg - dr).store_slice_at(o1i);
        (br + di).store_slice_at(o2r);
        (bi - dr).store_slice_at(o2i);
    }

    // Scalar tail: k = half_m (mid0, mid1) followed by tail bins
    let tail_out = &mut out[vec_end..n];
    {
        let p = &src[4 * half_m..4 * half_m + 4];
        let u = (p[1] - p[3]) * F::from_f64(core::f64::consts::FRAC_1_SQRT_2);
        let v_neg = (p[1] + p[3]) * F::from_f64(-core::f64::consts::FRAC_1_SQRT_2);
        tail_out[0] = p[0] + u;
        tail_out[1] = v_neg - p[2];
        tail_out[2] = p[0] - u;
        tail_out[3] = p[2] + v_neg;
    }
    for (t_idx, (k, dst8)) in (1 + n_vec * w..half_m)
        .zip(tail_out[4..].as_chunks_mut::<8>().0.iter_mut())
        .enumerate()
    {
        let tw = &last_w[tail_w_off + t_idx * 6..tail_w_off + t_idx * 6 + 6];
        let (y0, y1, y2, y3) = radf4_last_scalar_bin(src, m, k, tw);
        dst8[0] = y0.re;
        dst8[1] = y0.im;
        dst8[2] = y1.re;
        dst8[3] = y1.im;
        dst8[4] = y2.re;
        dst8[5] = y2.im;
        dst8[6] = y3.re;
        dst8[7] = y3.im;
    }
}

/// First backward stage (`4*m -> m`, `l1 = 1 -> 4`) consuming the opaque unordered layout.
/// Exact linear adjoint of `radf4_last_unordered`. Peak live SIMD registers: 12. Zero `fneg`, zero `reverse`.
#[inline(always)]
fn radb4_first_unordered<S: Simd, F: Float, V: NativeRfftVec<S, F>>(
    simd: S,
    input: &[F],
    dst: &mut [F],
    m: usize,
    last_w: &[F],
) {
    let n = 4 * m;
    let half_m = m / 2;
    let w = V::LANES;
    let n_vec = (half_m - 1) / w;
    let tail_w_off = n_vec * 6 * w;
    let vec_end = 4 + n_vec * 8 * w;

    let half = F::from_f64(0.5);
    let h = F::from_f64(core::f64::consts::FRAC_1_SQRT_2);
    let neg_h = F::from_f64(-core::f64::consts::FRAC_1_SQRT_2);

    let inp = &input[..n];
    let dst = &mut dst[..n];

    // k = 0
    {
        let dc = inp[0] * half;
        let nyq = inp[1] * half;
        let q1r = inp[2];
        let q1i = inp[3];
        let s = dc + nyq;
        let d = dc - nyq;
        dst[0] = s + q1r;
        dst[2] = s - q1r;
        dst[1] = d - q1i;
        dst[3] = d + q1i;
    }

    // k = m / 2
    let tail_in = &inp[vec_end..n];
    {
        let m0r = tail_in[0];
        let m0i = tail_in[1];
        let m1r = tail_in[2];
        let m1i = tail_in[3];
        let u = (m0r - m1r) * h;
        let v = (m0i + m1i) * neg_h;
        let p = &mut dst[4 * half_m..4 * half_m + 4];
        p[0] = m0r + m1r;
        p[2] = m1i - m0i;
        p[1] = v + u;
        p[3] = v - u;
    }

    // Vectorized bulk: single sequential stream, zero reverse, zero AoS de-interleave
    let (dst_re, dst_im) = dst.split_at_mut(4 * half_m);
    let dst_vec_end = 4 * (1 + n_vec * w);
    for (((tw, ib), out_re_blk), out_im_blk) in last_w[..n_vec * 6 * w]
        .chunks_exact(6 * w)
        .zip(inp[4..vec_end].chunks_exact(8 * w))
        .zip(dst_re[4..dst_vec_end].chunks_exact_mut(4 * w))
        .zip(dst_im[4..dst_vec_end].chunks_exact_mut(4 * w))
    {
        let (i0r, rest) = ib.split_at(w);
        let (i0i, rest) = rest.split_at(w);
        let (i3r, rest) = rest.split_at(w);
        let (i3i, rest) = rest.split_at(w);
        let (i1r, rest) = rest.split_at(w);
        let (i1i, rest) = rest.split_at(w);
        let (i2r, i2i) = rest.split_at(w);

        let y0r = V::load_slice(simd, i0r);
        let y0i = V::load_slice(simd, i0i);
        let y3r = V::load_slice(simd, i3r);
        let y3i = V::load_slice(simd, i3i);

        let ar = y0r + y3r;
        let cr = y0r - y3r;
        let ai = y0i - y3i;
        let ci = y0i + y3i;

        let y1r = V::load_slice(simd, i1r);
        let y1i = V::load_slice(simd, i1i);
        let y2r = V::load_slice(simd, i2r);
        let y2i = V::load_slice(simd, i2i);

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

    // Scalar tail
    for (t_idx, (k, src8)) in (1 + n_vec * w..half_m)
        .zip(tail_in[4..].as_chunks::<8>().0.iter())
        .enumerate()
    {
        let Some(tw) = last_w.get(tail_w_off + t_idx * 6..tail_w_off + t_idx * 6 + 6) else {
            break;
        };
        radb4_first_scalar_bin(
            [
                Complex::new(src8[0], src8[1]),
                Complex::new(src8[2], src8[3]),
                Complex::new(src8[4], src8[5]),
                Complex::new(src8[6], src8[7]),
            ],
            tw,
            dst,
            m,
            k,
        );
    }
}

/// Specialized L1-resident unordered forward RFFT for `N = 64` (`f32` and `f64`).
#[inline(always)]
pub(crate) fn execute_rfft_native_forward_unordered_order6<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    input: &[F],
    output: &mut [F],
) -> bool
where
    S: Simd,
    F: FloatSimd<S>,
    F::Vec: NativeRfftVec<S, F>,
    V: NativeRfftVec<S, F>,
{
    let expected_last_lanes = if 7 < V::LANES {
        F::Vec::LANES
    } else {
        V::LANES
    };
    if plan.last_lanes != expected_last_lanes {
        return false;
    }
    let mut buf0 = [F::ZERO; 64];
    let mut buf1 = [F::ZERO; 64];
    radf4_first::<S, F, V>(simd, input, &mut buf0, 16, 16);
    if 4 >= V::LANES {
        radf4_stage_const::<S, F, V, 4, 4>(
            simd,
            &buf0,
            &mut buf1,
            16,
            &plan.mid_w[plan.mid_offsets[0]..],
        );
    } else {
        radf4_stage_const::<S, F, F::Vec, 4, 4>(
            simd,
            &buf0,
            &mut buf1,
            16,
            &plan.mid_w[plan.mid_offsets[0]..],
        );
    }
    if 7 < V::LANES {
        radf4_last_unordered::<S, F, F::Vec>(simd, &buf1, output, 16, &plan.last_w);
    } else {
        radf4_last_unordered::<S, F, V>(simd, &buf1, output, 16, &plan.last_w);
    }
    true
}

/// Specialized L1-resident unordered forward RFFT for `N = 256`.
#[inline(always)]
pub(crate) fn execute_rfft_native_forward_unordered_order8<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut [F],
) -> bool
where
    S: Simd,
    F: FloatSimd<S>,
    V: NativeRfftVec<S, F>,
{
    if plan.last_lanes != V::LANES {
        return false;
    }
    let Some((buf0, rest)) = split_colored_workspace(
        workspace,
        256,
        input.as_ptr() as usize,
        output.as_ptr() as usize,
    ) else {
        return false;
    };
    let (Ok(b0), Ok(b1)) = (
        <&mut [F; 256]>::try_from(&mut buf0[..256]),
        <&mut [F; 256]>::try_from(&mut rest[..256]),
    ) else {
        return false;
    };
    radf4_first::<S, F, V>(simd, input, b0, 64, 64);
    radf4_stage_const::<S, F, V, 4, 16>(simd, b0, b1, 64, &plan.mid_w[plan.mid_offsets[0]..]);
    if 4 >= V::LANES {
        radf4_stage_const::<S, F, V, 16, 4>(simd, b1, b0, 64, &plan.mid_w[plan.mid_offsets[1]..]);
    } else {
        radf4_stage_const::<S, F, F::Vec, 16, 4>(
            simd,
            b1,
            b0,
            64,
            &plan.mid_w[plan.mid_offsets[1]..],
        );
    }
    radf4_last_unordered::<S, F, V>(simd, b0, output, 64, &plan.last_w);
    true
}

/// Specialized L1-resident unordered forward RFFT for `N = 512`.
#[inline(always)]
pub(crate) fn execute_rfft_native_forward_unordered_order9<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut [F],
) -> bool
where
    S: Simd,
    F: FloatSimd<S>,
    V: NativeRfftVec<S, F>,
{
    if plan.last_lanes != V::LANES {
        return false;
    }
    let Some((buf0, rest)) = split_colored_workspace(
        workspace,
        512,
        input.as_ptr() as usize,
        output.as_ptr() as usize,
    ) else {
        return false;
    };
    let (Ok(b0), Ok(b1)) = (
        <&mut [F; 512]>::try_from(&mut buf0[..512]),
        <&mut [F; 512]>::try_from(&mut rest[..512]),
    ) else {
        return false;
    };
    radf8_first::<S, F, V>(simd, input, b0, 64, 128);
    radf4_stage_const::<S, F, V, 8, 16>(simd, b0, b1, 128, &plan.mid_w[plan.mid_offsets[0]..]);
    if 4 >= V::LANES {
        radf4_stage_const::<S, F, V, 32, 4>(simd, b1, b0, 128, &plan.mid_w[plan.mid_offsets[1]..]);
    } else {
        radf4_stage_const::<S, F, F::Vec, 32, 4>(
            simd,
            b1,
            b0,
            128,
            &plan.mid_w[plan.mid_offsets[1]..],
        );
    }
    radf4_last_unordered::<S, F, V>(simd, b0, output, 128, &plan.last_w);
    true
}

/// Execute generic native unordered forward RFFT (`N = 1024..=65536`).
#[inline(always)]
pub(crate) fn execute_rfft_native_forward_unordered<S, F, V>(
    simd: S,
    order: usize,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut [F],
) -> bool
where
    S: Simd,
    F: FloatSimd<S>,
    V: NativeRfftVec<S, F>,
{
    let n = 1usize << order;
    if plan.last_lanes != V::LANES {
        return false;
    }
    let Some((buf0, rest)) = split_colored_workspace(
        workspace,
        n,
        input.as_ptr() as usize,
        output.as_ptr() as usize,
    ) else {
        return false;
    };
    let q = n / 4;
    let Some(buf0) = buf0.get_mut(..n) else {
        return false;
    };
    let Some(buf1) = rest.get_mut(..n) else {
        return false;
    };

    let mut m = if order.is_multiple_of(2) {
        let l1_out = n / 4;
        radf4_first::<S, F, V>(simd, input, buf0, l1_out, q);
        4
    } else {
        let l1_out = n / 8;
        radf8_first::<S, F, V>(simd, input, buf0, l1_out, q);
        8
    };
    let mut l1 = n / m;
    let mut in_buf0 = true;

    for &w_off in &plan.mid_offsets {
        let l1_out = l1 / 4;
        let Some(stage_w) = plan.mid_w.get(w_off..) else {
            return false;
        };
        let (src, dst) = if in_buf0 {
            (&buf0[..], &mut buf1[..])
        } else {
            (&buf1[..], &mut buf0[..])
        };

        if l1_out >= V::LANES {
            radf4_stage_generic::<S, F, V>(simd, src, dst, m, l1_out, q, stage_w);
        } else {
            radf4_stage_generic::<S, F, F::Vec>(simd, src, dst, m, l1_out, q, stage_w);
        }

        m *= 4;
        l1 = l1_out;
        in_buf0 = !in_buf0;
    }

    let last_src = if in_buf0 { &buf0[..] } else { &buf1[..] };
    radf4_last_unordered::<S, F, V>(simd, last_src, output, m, &plan.last_w);
    true
}

/// Specialized L1-resident unordered backward RFFT for `N = 64` (`f32` and `f64`).
#[inline(always)]
pub(crate) fn execute_rfft_native_backward_unordered_order6<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    input: &[F],
    output: &mut [F],
) -> bool
where
    S: Simd,
    F: FloatSimd<S>,
    F::Vec: NativeRfftVec<S, F>,
    V: NativeRfftVec<S, F>,
{
    let expected_last_lanes = if 7 < V::LANES {
        F::Vec::LANES
    } else {
        V::LANES
    };
    if plan.last_lanes != expected_last_lanes {
        return false;
    }
    let mut buf0 = [F::ZERO; 64];
    let mut buf1 = [F::ZERO; 64];
    if 7 < V::LANES {
        radb4_first_unordered::<S, F, F::Vec>(simd, input, &mut buf0, 16, &plan.last_w);
    } else {
        radb4_first_unordered::<S, F, V>(simd, input, &mut buf0, 16, &plan.last_w);
    }
    if 4 >= V::LANES {
        radb4_stage::<S, F, V>(
            simd,
            &buf0,
            &mut buf1,
            4,
            4,
            &plan.mid_w[plan.mid_offsets[0]..],
        );
    } else {
        radb4_stage::<S, F, F::Vec>(
            simd,
            &buf0,
            &mut buf1,
            4,
            4,
            &plan.mid_w[plan.mid_offsets[0]..],
        );
    }
    radb4_last::<S, F, V>(simd, &buf1, output, 16);
    true
}

/// Execute generic native unordered backward RFFT (`N = 256..=65536`).
#[inline(always)]
pub(crate) fn execute_rfft_native_backward_unordered<S, F, V>(
    simd: S,
    order: usize,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut [F],
) -> bool
where
    S: Simd,
    F: FloatSimd<S>,
    V: NativeRfftVec<S, F>,
{
    let n = 1usize << order;
    if plan.last_lanes != V::LANES {
        return false;
    }
    let Some((buf0, rest)) = split_colored_workspace(
        workspace,
        n,
        input.as_ptr() as usize,
        output.as_ptr() as usize,
    ) else {
        return false;
    };
    let Some(buf0) = buf0.get_mut(..n) else {
        return false;
    };
    let Some(buf1) = rest.get_mut(..n) else {
        return false;
    };

    let mut m = n / 4;
    radb4_first_unordered::<S, F, V>(simd, input, buf0, m, &plan.last_w);
    let mut l1 = 4usize;
    let mut in_buf0 = true;

    for &w_off in plan.mid_offsets.iter().rev() {
        m /= 4;
        let Some(stage_w) = plan.mid_w.get(w_off..) else {
            return false;
        };
        let (src, dst) = if in_buf0 {
            (&buf0[..], &mut buf1[..])
        } else {
            (&buf1[..], &mut buf0[..])
        };

        if l1 >= V::LANES {
            radb4_stage::<S, F, V>(simd, src, dst, m, l1, stage_w);
        } else {
            radb4_stage_l1_4::<S, F, F::Vec>(simd, src, dst, m, stage_w);
        }

        l1 *= 4;
        in_buf0 = !in_buf0;
    }

    let last_src = if in_buf0 { &buf0[..] } else { &buf1[..] };
    if order.is_multiple_of(2) {
        radb4_last::<S, F, V>(simd, last_src, output, l1);
    } else {
        radb8_last::<S, F, V>(simd, last_src, output, l1);
    }
    true
}

/// Frequency-domain complex multiply-accumulate on the native unordered layout:
/// `dft_ab += (dft_a * dft_b) * scaling`.
/// Peak live SIMD registers: 7. Zero `fneg`, zero spills, zero inner-loop bounds checks.
#[inline(always)]
pub(crate) fn execute_zconvolve_accumulate_native<S, F, V>(
    simd: S,
    order: usize,
    dft_a: &[F],
    dft_b: &[F],
    dft_ab: &mut [F],
    scaling: F,
) where
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
{
    let n = 1usize << order;
    let half_m = n / 8;
    let w = V::LANES;
    let n_vec = (half_m - 1) / w;
    let vec_end = 4 + n_vec * 8 * w;

    let a = &dft_a[..n];
    let b = &dft_b[..n];
    let ab = &mut dft_ab[..n];

    // DC & Nyquist (real)
    ab[0] = ab[0] + (a[0] * b[0]) * scaling;
    ab[1] = ab[1] + (a[1] * b[1]) * scaling;
    // X[N/4] (scalar complex)
    let (ar0, ai0) = (a[2], a[3]);
    let (br0, bi0) = (b[2], b[3]);
    ab[2] = ab[2] + (ar0 * br0 - ai0 * bi0) * scaling;
    ab[3] = ab[3] + (ar0 * bi0 + ai0 * br0) * scaling;

    // Vectorized SoA blocks: [re[0..w], im[0..w]]
    let vs = V::splat(simd, scaling);
    for ((ac, bc), abc) in a[4..vec_end]
        .chunks_exact(2 * w)
        .zip(b[4..vec_end].chunks_exact(2 * w))
        .zip(ab[4..vec_end].chunks_exact_mut(2 * w))
    {
        let (ar_s, ai_s) = ac.split_at(w);
        let (br_s, bi_s) = bc.split_at(w);
        let (cr_s, ci_s) = abc.split_at_mut(w);
        let ar = V::load_slice(simd, ar_s);
        let ai = V::load_slice(simd, ai_s);
        let br = V::load_slice(simd, br_s);
        let bi = V::load_slice(simd, bi_s);
        let cr = V::load_slice(simd, cr_s);
        let ci = V::load_slice(simd, ci_s);

        let pr = ai.nmadd(bi, ar * br);
        let pi = ar.madd(bi, ai * br);
        pr.madd(vs, cr).store_slice_at(cr_s);
        pi.madd(vs, ci).store_slice_at(ci_s);
    }

    // Scalar AoS tail (mid0, mid1, and remaining tail bins)
    for ((ac, bc), abc) in a[vec_end..n]
        .as_chunks::<2>()
        .0
        .iter()
        .zip(b[vec_end..n].as_chunks::<2>().0.iter())
        .zip(ab[vec_end..n].as_chunks_mut::<2>().0.iter_mut())
    {
        let (ar, ai) = (ac[0], ac[1]);
        let (br, bi) = (bc[0], bc[1]);
        abc[0] = abc[0] + (ar * br - ai * bi) * scaling;
        abc[1] = abc[1] + (ar * bi + ai * br) * scaling;
    }
}

/// Frequency-domain complex multiply-accumulate on the fallback contiguous SoA layout:
/// `[DC, Nyq, re[1..N/2], im[1..N/2]]`.
#[inline(always)]
pub(crate) fn execute_zconvolve_accumulate_soa_fallback<S, F, V>(
    simd: S,
    n: usize,
    dft_a: &[F],
    dft_b: &[F],
    dft_ab: &mut [F],
    scaling: F,
) where
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
{
    let a = &dft_a[..n];
    let b = &dft_b[..n];
    let ab = &mut dft_ab[..n];

    ab[0] = ab[0] + (a[0] * b[0]) * scaling;
    ab[1] = ab[1] + (a[1] * b[1]) * scaling;
    if n <= 2 {
        return;
    }

    let half = n / 2 - 1;
    let (a_re, a_im) = a[2..n].split_at(half);
    let (b_re, b_im) = b[2..n].split_at(half);
    let (ab_re, ab_im) = ab[2..n].split_at_mut(half);

    let w = V::LANES;
    let vs = V::splat(simd, scaling);
    for (((((ar_s, ai_s), br_s), bi_s), cr_s), ci_s) in a_re
        .chunks_exact(w)
        .zip(a_im.chunks_exact(w))
        .zip(b_re.chunks_exact(w))
        .zip(b_im.chunks_exact(w))
        .zip(ab_re.chunks_exact_mut(w))
        .zip(ab_im.chunks_exact_mut(w))
    {
        let ar = V::load_slice(simd, ar_s);
        let ai = V::load_slice(simd, ai_s);
        let br = V::load_slice(simd, br_s);
        let bi = V::load_slice(simd, bi_s);
        let cr = V::load_slice(simd, cr_s);
        let ci = V::load_slice(simd, ci_s);

        let pr = ai.nmadd(bi, ar * br);
        let pi = ar.madd(bi, ai * br);
        pr.madd(vs, cr).store_slice_at(cr_s);
        pi.madd(vs, ci).store_slice_at(ci_s);
    }

    let rem_start = (half / w) * w;
    for i in rem_start..half {
        let (ar, ai) = (a_re[i], a_im[i]);
        let (br, bi) = (b_re[i], b_im[i]);
        ab_re[i] = ab_re[i] + (ar * br - ai * bi) * scaling;
        ab_im[i] = ab_im[i] + (ar * bi + ai * br) * scaling;
    }
}

/// In-place spectral multiplication on SoA complex spectrum (`re[0..=half]`, `im[0..=half]`):
/// `X[k] *= H[k]` with purely real DC (`k = 0`) and Nyquist (`k = half`).
#[inline(always)]
pub(crate) fn execute_rfft_native_spec_mul<S, F, V>(
    simd: S,
    half: usize,
    re: &mut [F],
    im: &mut [F],
    spectrum: &SpectrumIn<'_, F>,
) where
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
{
    let w = V::LANES;
    let dc_re = re[0];
    let re_body = &mut re[..half];
    let im_body = &mut im[..half];

    match spectrum {
        SpectrumIn::Real(h) => {
            for ((rc, ic), hc) in re_body
                .chunks_exact_mut(w)
                .zip(im_body.chunks_exact_mut(w))
                .zip(h[..half].chunks_exact(w))
            {
                let vr = V::load_slice(simd, rc);
                let vi = V::load_slice(simd, ic);
                let vh = V::load_slice(simd, hc);
                (vr * vh).store_slice_at(rc);
                (vi * vh).store_slice_at(ic);
            }
            im[0] = F::ZERO;
            re[half] = re[half] * h[half];
            im[half] = F::ZERO;
        }
        SpectrumIn::Complex(ComplexIn::SoA(hr, hi)) => {
            for (((rc, ic), hrc), hic) in re_body
                .chunks_exact_mut(w)
                .zip(im_body.chunks_exact_mut(w))
                .zip(hr[..half].chunks_exact(w))
                .zip(hi[..half].chunks_exact(w))
            {
                let xr = V::load_slice(simd, rc);
                let xi = V::load_slice(simd, ic);
                let br = V::load_slice(simd, hrc);
                let bi = V::load_slice(simd, hic);
                xi.nmadd(bi, xr * br).store_slice_at(rc);
                xi.madd(br, xr * bi).store_slice_at(ic);
            }
            re[0] = dc_re * hr[0];
            im[0] = F::ZERO;
            re[half] = re[half] * hr[half];
            im[half] = F::ZERO;
        }
        SpectrumIn::Complex(ComplexIn::AoS(h)) => {
            for ((rc, ic), hc) in re_body
                .chunks_exact_mut(w)
                .zip(im_body.chunks_exact_mut(w))
                .zip(h[..half].chunks_exact(w))
            {
                let xr = V::load_slice(simd, rc);
                let xi = V::load_slice(simd, ic);
                let (br, bi) = V::load_aos_slice::<true>(simd, hc);
                xi.nmadd(bi, xr * br).store_slice_at(rc);
                xi.madd(br, xr * bi).store_slice_at(ic);
            }
            re[0] = dc_re * h[0].re;
            im[0] = F::ZERO;
            re[half] = re[half] * h[half].re;
            im[half] = F::ZERO;
        }
        SpectrumIn::Complex(ComplexIn::Interleaved(_)) => {}
    }
}
