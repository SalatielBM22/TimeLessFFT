// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::plan::{CFFT_COLOR_SLOTS, CfftState, StageType};

#[inline(always)]
fn aliases_4k(a: usize, b: usize) -> bool {
    let d = a.wrapping_sub(b) & 4095;
    !(256..=4096 - 256).contains(&d)
}

#[inline(always)]
pub(crate) fn complex_in_addr<F: Float>(inp: &ComplexIn<'_, F>) -> usize {
    match inp {
        ComplexIn::AoS(s) => s.as_ptr() as usize,
        ComplexIn::SoA(re, _) => re.as_ptr() as usize,
        ComplexIn::Interleaved(s) => s.as_ptr() as usize,
    }
}

#[inline(always)]
pub(crate) fn complex_out_addr<F: Float>(out: &ComplexOut<'_, F>) -> usize {
    match out {
        ComplexOut::AoS(s) => s.as_ptr() as usize,
        ComplexOut::SoA(re, _) => re.as_ptr() as usize,
        ComplexOut::Interleaved(s) => s.as_ptr() as usize,
    }
}

/// Split `workspace` into `(buf0, buf1)` of length `two_stride` each, selecting a
/// 64-byte-aligned cache-color slot that avoids 4K-aliasing (`±256 B mod 4096 B`)
/// against `input_addr` and `output_addr`.
#[inline(always)]
pub(crate) fn split_colored_cfft_workspace<F: Float>(
    workspace: &mut [F],
    two_stride: usize,
    input_addr: usize,
    output_addr: usize,
) -> (&mut [F], &mut [F]) {
    let cl_elems = 64 / F::BYTE_SIZE;
    let max_slot = workspace.len().saturating_sub(2 * two_stride) / cl_elems;
    let slots = max_slot.min(CFFT_COLOR_SLOTS);
    let base_addr = workspace.as_ptr() as usize;
    let buf1_delta = two_stride * F::BYTE_SIZE;
    let mut best_slot = 0usize;
    for slot in 0..=slots {
        let a0 = base_addr + slot * 64;
        let a1 = a0 + buf1_delta;
        if !aliases_4k(a0, input_addr)
            && !aliases_4k(a0, output_addr)
            && !aliases_4k(a0 + 192, input_addr)
            && !aliases_4k(a0 + 192, output_addr)
            && !aliases_4k(a1, input_addr)
            && !aliases_4k(a1, output_addr)
            && !aliases_4k(a1 + 192, input_addr)
            && !aliases_4k(a1 + 192, output_addr)
        {
            best_slot = slot;
            break;
        }
    }
    let off = best_slot * cl_elems;
    let (b0, rest) = workspace[off..].split_at_mut(two_stride);
    (b0, &mut rest[..two_stride])
}
use crate::simd::SimdVec;
use crate::types::{ComplexIn, ComplexOut, Float};

#[inline(always)]
fn store_r8_block_256<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    y: [(V, V); 8],
    out_blk: &mut [F],
) {
    let lanes = V::LANES;
    if lanes == 8 {
        let mut yr = [
            y[0].0, y[1].0, y[2].0, y[3].0, y[4].0, y[5].0, y[6].0, y[7].0,
        ];
        let mut yi = [
            y[0].1, y[1].1, y[2].1, y[3].1, y[4].1, y[5].1, y[6].1, y[7].1,
        ];
        V::transpose_square(simd, &mut yr);
        V::transpose_square(simd, &mut yi);
        for (l, dst) in out_blk.chunks_exact_mut(16).enumerate() {
            let (dr, di) = dst.split_at_mut(8);
            yr[l].store_slice_at(dr);
            yi[l].store_slice_at(di);
        }
    } else {
        // lanes == 4 (f64x4): 4 DFT blocks of 16 scalars (2 AoSoA-4 pairs each).
        let (r0, r1, r2, r3) = V::transpose_4x4(simd, y[0].0, y[1].0, y[2].0, y[3].0);
        let (r4, r5, r6, r7) = V::transpose_4x4(simd, y[4].0, y[5].0, y[6].0, y[7].0);
        let (i0, i1, i2, i3) = V::transpose_4x4(simd, y[0].1, y[1].1, y[2].1, y[3].1);
        let (i4, i5, i6, i7) = V::transpose_4x4(simd, y[4].1, y[5].1, y[6].1, y[7].1);
        let lo = [(r0, i0), (r1, i1), (r2, i2), (r3, i3)];
        let hi = [(r4, i4), (r5, i5), (r6, i6), (r7, i7)];
        for (l, dst) in out_blk.chunks_exact_mut(16).enumerate() {
            let (p0, p1) = dst.split_at_mut(8);
            let (p0r, p0i) = p0.split_at_mut(4);
            lo[l].0.store_slice_at(p0r);
            lo[l].1.store_slice_at(p0i);
            let (p1r, p1i) = p1.split_at_mut(4);
            hi[l].0.store_slice_at(p1r);
            hi[l].1.store_slice_at(p1i);
        }
    }
}

#[inline(always)]
fn store_pair_256<S: Simd, F: Float, V: SimdVec<S, F>>(yi: (V, V), dst: &mut [F]) {
    let (dr, di) = dst.split_at_mut(V::LANES);
    yi.0.store_slice_at(dr);
    yi.1.store_slice_at(di);
}

#[inline(always)]
pub(crate) fn radix4_first_256_inner<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_aosoa: &mut [F],
    n: usize,
    q_stride: usize,
) {
    let lanes = V::LANES;
    debug_assert_eq!(lanes, 4);
    let q = n >> 2;
    let half_n = n >> 1;
    let out_step = lanes << 3;
    if q_stride < half_n || out_aosoa.len() < 3 * q_stride + half_n {
        return;
    }
    let mut idx = 0usize;
    for qq in 0..4usize {
        let q_out = &mut out_aosoa[qq * q_stride..qq * q_stride + half_n];
        for out_blk in q_out.chunks_exact_mut(out_step) {
            let (x0_r, x0_i) = V::load_complex::<IS_FORWARD>(simd, input, idx);
            let (x1_r, x1_i) = V::load_complex::<IS_FORWARD>(simd, input, q + idx);
            let (x2_r, x2_i) = V::load_complex::<IS_FORWARD>(simd, input, 2 * q + idx);
            let (x3_r, x3_i) = V::load_complex::<IS_FORWARD>(simd, input, 3 * q + idx);

            let (a0_r, a0_i) = (x0_r + x2_r, x0_i + x2_i);
            let (a1_r, a1_i) = (x0_r - x2_r, x0_i - x2_i);
            let (a2_r, a2_i) = (x1_r + x3_r, x1_i + x3_i);
            let (a3_r, a3_i) = (x1_r - x3_r, x1_i - x3_i);

            let (y0_r, y0_i) = (a0_r + a2_r, a0_i + a2_i);
            let (y1_r, y1_i) = (a1_r + a3_i, a1_i - a3_r);
            let (y2_r, y2_i) = (a0_r - a2_r, a0_i - a2_i);
            let (y3_r, y3_i) = (a1_r - a3_i, a1_i + a3_r);

            let (r0, r1, r2, r3) = V::transpose_4x4(simd, y0_r, y1_r, y2_r, y3_r);
            let (i0, i1, i2, i3) = V::transpose_4x4(simd, y0_i, y1_i, y2_i, y3_i);
            let pairs = [(r0, i0), (r1, i1), (r2, i2), (r3, i3)];
            for (l, dst) in out_blk.chunks_exact_mut(8).enumerate() {
                let (dr, di) = dst.split_at_mut(4);
                pairs[l].0.store_slice_at(dr);
                pairs[l].1.store_slice_at(di);
            }
            idx += lanes;
        }
    }
}

#[inline(never)]
pub(crate) fn radix4_first_256<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_aosoa: &mut [F],
    n: usize,
    q_stride: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || radix4_first_256_inner::<IS_FORWARD, S, F, V>(simd, input, out_aosoa, n, q_stride),
    )
}

#[inline(always)]
pub(crate) fn radix8_first_256_inner<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_aosoa: &mut [F],
    n: usize,
    q_stride: usize,
) {
    let lanes = V::LANES;
    let oct = n >> 3;
    let half_n = n >> 1;
    let out_step = lanes << 4;
    if q_stride < half_n || out_aosoa.len() < 3 * q_stride + half_n {
        return;
    }
    let mut idx = 0usize;
    for qq in 0..4usize {
        let q_out = &mut out_aosoa[qq * q_stride..qq * q_stride + half_n];
        for out_blk in q_out.chunks_exact_mut(out_step) {
            let x = [
                V::load_complex::<IS_FORWARD>(simd, input, idx),
                V::load_complex::<IS_FORWARD>(simd, input, oct + idx),
                V::load_complex::<IS_FORWARD>(simd, input, 2 * oct + idx),
                V::load_complex::<IS_FORWARD>(simd, input, 3 * oct + idx),
                V::load_complex::<IS_FORWARD>(simd, input, 4 * oct + idx),
                V::load_complex::<IS_FORWARD>(simd, input, 5 * oct + idx),
                V::load_complex::<IS_FORWARD>(simd, input, 6 * oct + idx),
                V::load_complex::<IS_FORWARD>(simd, input, 7 * oct + idx),
            ];
            let y = crate::kernels::codelets::radix8_butterfly_fwd_symbolic::<S, F, V>(simd, x);
            store_r8_block_256::<S, F, V>(simd, y, out_blk);
            idx += lanes;
        }
    }
}

#[inline(never)]
pub(crate) fn radix8_first_256<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_aosoa: &mut [F],
    n: usize,
    q_stride: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || radix8_first_256_inner::<IS_FORWARD, S, F, V>(simd, input, out_aosoa, n, q_stride),
    )
}

#[inline(always)]
pub(super) fn cmul_load_256<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    c: &[F],
    wr_s: &[F],
    wi_s: &[F],
) -> (V, V) {
    let (rs, is) = c.split_at(V::LANES);
    let r = V::load_slice(simd, rs);
    let i = V::load_slice(simd, is);
    let wr = V::load_slice(simd, wr_s);
    let wi = V::load_slice(simd, wi_s);
    (i.nmadd(wi, r * wr), i.madd(wr, r * wi))
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn r8_tw_bfly_256_streaming<S: Simd, F: Float, V: SimdVec<S, F>>(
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
    mut emit: impl FnMut(usize, V, V),
) {
    let lanes = V::LANES;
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

    // Even R4 sub-butterfly (c0, c2, c4, c6) with JIT twiddle loads.
    let (r0_s, i0_s) = c0.split_at(lanes);
    let (x0_r, x0_i) = (V::load_slice(simd, r0_s), V::load_slice(simd, i0_s));
    let (x4_r, x4_i) = cmul_load_256::<S, F, V>(simd, c4, w4_r, w4_i);
    let (a0_r, a0_i) = (x0_r + x4_r, x0_i + x4_i);
    let (a1_r, a1_i) = (x0_r - x4_r, x0_i - x4_i);

    let (x2_r, x2_i) = cmul_load_256::<S, F, V>(simd, c2, w2_r, w2_i);
    let (x6_r, x6_i) = cmul_load_256::<S, F, V>(simd, c6, w6_r, w6_i);
    let (a2_r, a2_i) = (x2_r + x6_r, x2_i + x6_i);
    let (a3_r, a3_i) = (x2_r - x6_r, x2_i - x6_i);

    let (e0_r, e0_i) = (a0_r + a2_r, a0_i + a2_i);
    let (e2_r, e2_i) = (a0_r - a2_r, a0_i - a2_i);
    let (e1_r, e1_i) = (a1_r + a3_i, a1_i - a3_r);
    let (e3_r, e3_i) = (a1_r - a3_i, a1_i + a3_r);

    // Odd R4 sub-butterfly (c1, c3, c5, c7) with JIT twiddle loads.
    let (x1_r, x1_i) = cmul_load_256::<S, F, V>(simd, c1, w1_r, w1_i);
    let (x5_r, x5_i) = cmul_load_256::<S, F, V>(simd, c5, w5_r, w5_i);
    let (b0_r, b0_i) = (x1_r + x5_r, x1_i + x5_i);
    let (b1_r, b1_i) = (x1_r - x5_r, x1_i - x5_i);

    let (x3_r, x3_i) = cmul_load_256::<S, F, V>(simd, c3, w3_r, w3_i);
    let (x7_r, x7_i) = cmul_load_256::<S, F, V>(simd, c7, w7_r, w7_i);
    let (b2_r, b2_i) = (x3_r + x7_r, x3_i + x7_i);
    let (b3_r, b3_i) = (x3_r - x7_r, x3_i - x7_i);

    // Stream even-index outputs (0, 4, 2, 6) immediately to shorten live ranges.
    let (o0_r, o0_i) = (b0_r + b2_r, b0_i + b2_i);
    emit(0, e0_r + o0_r, e0_i + o0_i);
    emit(4, e0_r - o0_r, e0_i - o0_i);

    let (o2_r, o2_i) = (b0_r - b2_r, b0_i - b2_i);
    emit(2, e2_r + o2_i, e2_i - o2_r);
    emit(6, e2_r - o2_i, e2_i + o2_r);

    // Stream odd-index outputs (1, 5, 3, 7) with W_8 = INV_SQRT2 * (1 - i).
    let sq = V::splat(simd, F::INV_SQRT2);
    let (o1_r, o1_i) = (b1_r + b3_i, b1_i - b3_r);
    let t1_r = (o1_r + o1_i) * sq;
    let t1_i = (o1_i - o1_r) * sq;
    emit(1, e1_r + t1_r, e1_i + t1_i);
    emit(5, e1_r - t1_r, e1_i - t1_i);

    let (o3_r, o3_i) = (b1_r - b3_i, b1_i + b3_r);
    let u3_r = (o3_r - o3_i) * sq;
    let u3_i = (o3_r + o3_i) * sq;
    emit(3, e3_r - u3_r, e3_i - u3_i);
    emit(7, e3_r + u3_r, e3_i + u3_i);
}

#[inline(never)]
pub(crate) fn radix8_stage_256<S: Simd, F: Float, V: SimdVec<S, F>>(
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
            let lanes = V::LANES;
            let two_n = n << 1;
            let oct_n = n >> 2;
            let double_width = width << 1;
            let out_blk_len = width << 4;
            let pair = lanes << 1;
            let w_step = lanes * 14;
            let num_vec = width / lanes;

            if in_aosoa.len() < two_n
                || out_aosoa.len() < two_n
                || w.len() < num_vec * w_step
                || oct_n * 8 != two_n
                || num_vec * pair != double_width
                || double_width * 8 != out_blk_len
            {
                return;
            }
            let in_s = &in_aosoa[..two_n];
            let out_s = &mut out_aosoa[..two_n];
            let w_slice = &w[..num_vec * w_step];

            for (blk, out_blk) in out_s.chunks_exact_mut(out_blk_len).enumerate() {
                let in_base = blk * double_width;
                if in_base + 7 * oct_n + double_width > in_s.len() {
                    break;
                }
                for (j, wb) in w_slice.chunks_exact(w_step).enumerate() {
                    let off = j * pair;
                    if off + pair > double_width {
                        break;
                    }
                    let i0 = in_base + off;
                    r8_tw_bfly_256_streaming::<S, F, V>(
                        simd,
                        &in_s[i0..i0 + pair],
                        &in_s[i0 + oct_n..i0 + oct_n + pair],
                        &in_s[i0 + 2 * oct_n..i0 + 2 * oct_n + pair],
                        &in_s[i0 + 3 * oct_n..i0 + 3 * oct_n + pair],
                        &in_s[i0 + 4 * oct_n..i0 + 4 * oct_n + pair],
                        &in_s[i0 + 5 * oct_n..i0 + 5 * oct_n + pair],
                        &in_s[i0 + 6 * oct_n..i0 + 6 * oct_n + pair],
                        &in_s[i0 + 7 * oct_n..i0 + 7 * oct_n + pair],
                        wb,
                        #[inline(always)]
                        |m, yr, yi| {
                            let o = m * double_width + off;
                            store_pair_256::<S, F, V>((yr, yi), &mut out_blk[o..o + pair]);
                        },
                    );
                }
            }
        },
    )
}

#[inline(always)]
pub(crate) fn radix4_stage_256_inner<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_aosoa: &[F],
    out_aosoa: &mut [F],
    n: usize,
    width: usize,
    w: &[F],
    q_stride: usize,
) {
    let lanes = V::LANES;
    let two_n = n << 1;
    let half_n = n >> 1;
    let double_width = width << 1;
    let oct_width = width << 3;
    let pair = lanes << 1;
    let w_step = lanes * 6;
    let num_vec = width / lanes;
    let req_len = 3 * q_stride + half_n;

    if q_stride < half_n
        || in_aosoa.len() < req_len
        || out_aosoa.len() < req_len
        || w.len() < num_vec * w_step
        || half_n * 4 != two_n
        || num_vec * pair != double_width
        || double_width * 4 != oct_width
        || oct_width == 0
        || half_n < oct_width
    {
        return;
    }
    let in_q0 = &in_aosoa[0..half_n];
    let in_q1 = &in_aosoa[q_stride..q_stride + half_n];
    let in_q2 = &in_aosoa[2 * q_stride..2 * q_stride + half_n];
    let in_q3 = &in_aosoa[3 * q_stride..3 * q_stride + half_n];
    let w_slice = &w[..num_vec * w_step];
    let blks_per_q = half_n / oct_width;

    for qq in 0..4usize {
        let out_q = &mut out_aosoa[qq * q_stride..qq * q_stride + half_n];
        for (local_blk, out_blk) in out_q.chunks_exact_mut(oct_width).enumerate() {
            let blk = qq * blks_per_q + local_blk;
            let in_base = blk * double_width;
            if in_base + double_width > half_n {
                break;
            }
            for (j, wb) in w_slice.chunks_exact(w_step).enumerate() {
                let off = j * pair;
                if off + pair > double_width {
                    break;
                }
                let (w1_r, rest) = wb.split_at(lanes);
                let (w1_i, rest) = rest.split_at(lanes);
                let (w2_r, rest) = rest.split_at(lanes);
                let (w2_i, rest) = rest.split_at(lanes);
                let (w3_r, w3_i) = rest.split_at(lanes);

                let i0 = in_base + off;
                let (r0_s, i0_s) = in_q0[i0..i0 + pair].split_at(lanes);
                let r0 = V::load_slice(simd, r0_s);
                let i0_v = V::load_slice(simd, i0_s);
                let (t1_r, t1_i) =
                    cmul_load_256::<S, F, V>(simd, &in_q1[i0..i0 + pair], w1_r, w1_i);
                let (t2_r, t2_i) =
                    cmul_load_256::<S, F, V>(simd, &in_q2[i0..i0 + pair], w2_r, w2_i);
                let (t3_r, t3_i) =
                    cmul_load_256::<S, F, V>(simd, &in_q3[i0..i0 + pair], w3_r, w3_i);

                let s0_r = r0 + t2_r;
                let s0_i = i0_v + t2_i;
                let s1_r = r0 - t2_r;
                let s1_i = i0_v - t2_i;
                let s2_r = t1_r + t3_r;
                let s2_i = t1_i + t3_i;
                let s3_r = t1_r - t3_r;
                let s3_i = t1_i - t3_i;

                store_pair_256::<S, F, V>(
                    (s0_r + s2_r, s0_i + s2_i),
                    &mut out_blk[off..off + pair],
                );
                let o1 = double_width + off;
                store_pair_256::<S, F, V>((s1_r + s3_i, s1_i - s3_r), &mut out_blk[o1..o1 + pair]);
                let o2 = 2 * double_width + off;
                store_pair_256::<S, F, V>((s0_r - s2_r, s0_i - s2_i), &mut out_blk[o2..o2 + pair]);
                let o3 = 3 * double_width + off;
                store_pair_256::<S, F, V>((s1_r - s3_i, s1_i + s3_r), &mut out_blk[o3..o3 + pair]);
            }
        }
    }
}

#[inline(never)]
pub(crate) fn radix4_stage_256<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_aosoa: &[F],
    out_aosoa: &mut [F],
    n: usize,
    width: usize,
    w: &[F],
    q_stride: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || radix4_stage_256_inner::<S, F, V>(simd, in_aosoa, out_aosoa, n, width, w, q_stride),
    )
}

#[inline(never)]
pub(crate) fn radix8_last_256<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_aosoa: &[F],
    output: &mut ComplexOut<'_, F>,
    n: usize,
    w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = V::LANES;
            let two_n = n << 1;
            let oct_c = n >> 3;
            let oct_s = n >> 2;
            let pair = lanes << 1;
            let w_step = lanes * 14;
            let num_vec = oct_c / lanes;

            if in_aosoa.len() < two_n
                || w.len() < num_vec * w_step
                || oct_s * 8 != two_n
                || num_vec * pair != oct_s
            {
                return;
            }
            let in_s = &in_aosoa[..two_n];
            let w_slice = &w[..num_vec * w_step];

            for (j, wb) in w_slice.chunks_exact(w_step).enumerate() {
                let off = j * pair;
                if off + pair > oct_s {
                    break;
                }
                let idx = j * lanes;
                r8_tw_bfly_256_streaming::<S, F, V>(
                    simd,
                    &in_s[off..off + pair],
                    &in_s[off + oct_s..off + oct_s + pair],
                    &in_s[off + 2 * oct_s..off + 2 * oct_s + pair],
                    &in_s[off + 3 * oct_s..off + 3 * oct_s + pair],
                    &in_s[off + 4 * oct_s..off + 4 * oct_s + pair],
                    &in_s[off + 5 * oct_s..off + 5 * oct_s + pair],
                    &in_s[off + 6 * oct_s..off + 6 * oct_s + pair],
                    &in_s[off + 7 * oct_s..off + 7 * oct_s + pair],
                    wb,
                    #[inline(always)]
                    |m, yr, yi| {
                        V::store_complex::<IS_FORWARD>(simd, output, m * oct_c + idx, yr, yi);
                    },
                );
            }
        },
    )
}

#[inline(always)]
pub(crate) fn radix4_last_256_inner<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_aosoa: &[F],
    output: &mut ComplexOut<'_, F>,
    n: usize,
    w: &[F],
    q_stride: usize,
) {
    let lanes = V::LANES;
    let two_n = n << 1;
    let q_c = n >> 2;
    let half_n = n >> 1;
    let pair = lanes << 1;
    let w_step = lanes * 6;
    let num_vec = q_c / lanes;
    let req_len = 3 * q_stride + half_n;

    if q_stride < half_n
        || in_aosoa.len() < req_len
        || w.len() < num_vec * w_step
        || half_n * 4 != two_n
        || num_vec * pair != half_n
    {
        return;
    }
    let in_q0 = &in_aosoa[0..half_n];
    let in_q1 = &in_aosoa[q_stride..q_stride + half_n];
    let in_q2 = &in_aosoa[2 * q_stride..2 * q_stride + half_n];
    let in_q3 = &in_aosoa[3 * q_stride..3 * q_stride + half_n];
    let w_slice = &w[..num_vec * w_step];

    for (j, wb) in w_slice.chunks_exact(w_step).enumerate() {
        let off = j * pair;
        if off + pair > half_n {
            break;
        }
        let idx = j * lanes;
        let (w1_r, rest) = wb.split_at(lanes);
        let (w1_i, rest) = rest.split_at(lanes);
        let (w2_r, rest) = rest.split_at(lanes);
        let (w2_i, rest) = rest.split_at(lanes);
        let (w3_r, w3_i) = rest.split_at(lanes);

        let (r0_s, i0_s) = in_q0[off..off + pair].split_at(lanes);
        let r0 = V::load_slice(simd, r0_s);
        let i0 = V::load_slice(simd, i0_s);
        let (t1_r, t1_i) = cmul_load_256::<S, F, V>(simd, &in_q1[off..off + pair], w1_r, w1_i);
        let (t2_r, t2_i) = cmul_load_256::<S, F, V>(simd, &in_q2[off..off + pair], w2_r, w2_i);
        let (t3_r, t3_i) = cmul_load_256::<S, F, V>(simd, &in_q3[off..off + pair], w3_r, w3_i);

        let s0_r = r0 + t2_r;
        let s0_i = i0 + t2_i;
        let s1_r = r0 - t2_r;
        let s1_i = i0 - t2_i;
        let s2_r = t1_r + t3_r;
        let s2_i = t1_i + t3_i;
        let s3_r = t1_r - t3_r;
        let s3_i = t1_i - t3_i;

        V::store_complex::<IS_FORWARD>(simd, output, idx, s0_r + s2_r, s0_i + s2_i);
        V::store_complex::<IS_FORWARD>(simd, output, q_c + idx, s1_r + s3_i, s1_i - s3_r);
        V::store_complex::<IS_FORWARD>(simd, output, 2 * q_c + idx, s0_r - s2_r, s0_i - s2_i);
        V::store_complex::<IS_FORWARD>(simd, output, 3 * q_c + idx, s1_r - s3_i, s1_i + s3_r);
    }
}

#[inline(never)]
pub(crate) fn radix4_last_256<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_aosoa: &[F],
    output: &mut ComplexOut<'_, F>,
    n: usize,
    w: &[F],
    q_stride: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || radix4_last_256_inner::<IS_FORWARD, S, F, V>(simd, in_aosoa, output, n, w, q_stride),
    )
}

/// Execute a 256-bit Stockham DIT CFFT (`order >= 6`) on AVX2 / AVX-512.
#[inline(never)]
pub(crate) fn execute_stockham_cfft_256<
    const IS_FORWARD: bool,
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    state: &mut CfftState<F>,
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    let n = 1usize << state.micro_order;
    let two_stride = 2 * state.micro_stride;
    let (buf0, buf1) = split_colored_cfft_workspace(
        &mut state.workspace,
        two_stride,
        complex_in_addr(input),
        complex_out_addr(output),
    );
    let stages = &state.micro_stages;
    let w = &state.micro_w;
    let w_strides = &state.micro_w_strides;
    let half_n = n >> 1;
    let all_r4_after_first = stages[1..]
        .iter()
        .all(|s| matches!(s, StageType::Radix4 | StageType::Radix4LastPass));
    let q_pad =
        if state.use_stockham_quad_pad && all_r4_after_first && half_n * F::BYTE_SIZE >= 4096 {
            64 / F::BYTE_SIZE
        } else {
            0
        };
    let q_stride = half_n + q_pad;

    let mut width = match stages[0] {
        StageType::Radix4FirstPass if V::LANES == 4 => {
            radix4_first_256::<IS_FORWARD, S, F, V>(simd, input, buf1, n, q_stride);
            4usize
        }
        _ => {
            radix8_first_256::<IS_FORWARD, S, F, V>(simd, input, buf1, n, q_stride);
            8usize
        }
    };
    let mut w_off = 0usize;
    let mut in_is_buf0 = false;

    for i in 1..(stages.len() - 1) {
        match stages[i] {
            StageType::Radix8 => {
                if in_is_buf0 {
                    radix8_stage_256::<S, F, V>(simd, buf0, buf1, n, width, &w[w_off..]);
                } else {
                    radix8_stage_256::<S, F, V>(simd, buf1, buf0, n, width, &w[w_off..]);
                }
                width <<= 3;
            }
            _ => {
                if in_is_buf0 {
                    radix4_stage_256::<S, F, V>(simd, buf0, buf1, n, width, &w[w_off..], q_stride);
                } else {
                    radix4_stage_256::<S, F, V>(simd, buf1, buf0, n, width, &w[w_off..], q_stride);
                }
                width <<= 2;
            }
        }
        w_off += w_strides[i];
        in_is_buf0 = !in_is_buf0;
    }

    let last = *stages.last().unwrap();
    match last {
        StageType::Radix8LastPass => {
            if in_is_buf0 {
                radix8_last_256::<IS_FORWARD, S, F, V>(simd, buf0, output, n, &w[w_off..]);
            } else {
                radix8_last_256::<IS_FORWARD, S, F, V>(simd, buf1, output, n, &w[w_off..]);
            }
        }
        _ => {
            if in_is_buf0 {
                radix4_last_256::<IS_FORWARD, S, F, V>(
                    simd,
                    buf0,
                    output,
                    n,
                    &w[w_off..],
                    q_stride,
                );
            } else {
                radix4_last_256::<IS_FORWARD, S, F, V>(
                    simd,
                    buf1,
                    output,
                    n,
                    &w[w_off..],
                    q_stride,
                );
            }
        }
    }
}
