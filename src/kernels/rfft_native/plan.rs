// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use alloc::vec;
use alloc::vec::Vec;
use fearless_simd::{Simd, SimdBase, SimdCombine, SimdSplit, f32x4, f32x8, f64x2, f64x4};

use crate::plan::get_cfft_stride;
use crate::plan::twiddle::generate_radix4;
use crate::simd::SimdVec;
use crate::types::{ComplexIn, ComplexOut, Float};

pub(crate) const NATIVE_RFFT_MIN_ORDER: usize = 6; // N = 64
/// Cache-line color slots (+512 B) reserved in `workspace` to eliminate 4K-aliasing
/// (store-to-load forwarding false dependencies) between `input`, `workspace`, and `output`.
pub(crate) const NATIVE_RFFT_COLOR_SLOTS: usize = 16;

/// Architecture- and precision-aware upper cutoff for native Stockham `radf4`/`radf8` RFFT:
/// - `aarch64` (64 KiB 4-way L1D on Cortex-A78 / Neoverse):
///   `f32`: `order <= 14` (`N <= 16384`), `f64`: `order <= 13` (`N <= 8192`).
/// - `x86_64` and other targets (32 KiB 8-way L1D with `+64 B` intra-buffer quadrant stride padding
///   breaking 4096 B 9-way set conflicts + 64 B workspace cache-coloring):
///   `f32`: `order <= 15` (`N <= 32768`), `f64`: `order <= 13` (`N <= 8192`).
///
/// Above this cutoff, `Rfft<F>` routes through `Cfft(N/2)` (AoSoA + Hybrid/Bailey) with fused
/// unpack in the last Stockham pass (`radix256`), keeping L2/L3 traffic single-pass.
#[inline(always)]
pub(crate) const fn native_rfft_max_order<F: Float>() -> usize {
    crate::plan::tuning::current_tuning().native_rfft_max_order::<F>()
}

/// Intra-buffer quadrant stride padding (in scalar elements) to break 4096 B
/// 8-way L1D set conflicts (Bailey 1990 / FFTW3) when `q * sizeof(F) >= 4096`.
#[inline(always)]
pub(super) const fn native_rfft_quad_pad<F: Float>(q: usize) -> usize {
    if q * F::BYTE_SIZE >= 4096 {
        64 / F::BYTE_SIZE
    } else {
        0
    }
}

/// Padded workspace buffer stride (in scalar elements) for one native RFFT ping-pong buffer.
#[inline(always)]
pub(super) fn native_rfft_buf_stride<F: Float>(n: usize) -> usize {
    let cl = 64 / F::BYTE_SIZE;
    let mut s = get_cfft_stride::<F>(n).max(n + 4 * cl + 16);
    // Keep b1_addr - b0_addr >= 256 B mod 4096 B to avoid inter-buffer 4K aliasing across all 4 quadrants.
    let mod4k = (s * F::BYTE_SIZE) & 4095;
    if !(256..=4096 - 256).contains(&mod4k) {
        s += 4 * cl;
    }
    s
}

/// Minimum `workspace` length (in scalar elements) required by `rfft_native` including
/// `NATIVE_RFFT_COLOR_SLOTS` 64-byte cache-color slots and quadrant stride padding.
#[inline(always)]
pub(crate) fn native_rfft_workspace_len<F: Float>(n: usize) -> usize {
    2 * native_rfft_buf_stride::<F>(n) + NATIVE_RFFT_COLOR_SLOTS * (64 / F::BYTE_SIZE)
}

#[inline(always)]
pub(super) fn aliases_4k_quads(a: usize, b: usize) -> bool {
    // Cover ±256 B mod 4096 B so all 4 quadrant bases (+0, +64, +128, +192 B from
    // `native_rfft_quad_pad`) stay clear of Intel/AMD 4K store-forwarding aliasing.
    let d = a.wrapping_sub(b) & 4095;
    !(256..=4096 - 256).contains(&d)
}

#[inline(always)]
pub(super) fn complex_out_addr<F: Float>(out: &ComplexOut<'_, F>) -> usize {
    match out {
        ComplexOut::AoS(s) => s.as_ptr() as usize,
        ComplexOut::SoA(re, _) => re.as_ptr() as usize,
        ComplexOut::Interleaved(s) => s.as_ptr() as usize,
    }
}

#[inline(always)]
pub(super) fn complex_in_addr<F: Float>(inp: &ComplexIn<'_, F>) -> usize {
    match inp {
        ComplexIn::AoS(s) => s.as_ptr() as usize,
        ComplexIn::SoA(re, _) => re.as_ptr() as usize,
        ComplexIn::Interleaved(s) => s.as_ptr() as usize,
    }
}

/// Split `workspace` into `(buf0, rest)` with a 64-byte-aligned base offset chosen to avoid
/// 4K-aliasing (`±128 B mod 4096 B`) against `input_addr` and `output_addr`.
#[inline(always)]
pub(super) fn split_colored_workspace<F: Float>(
    workspace: &mut [F],
    n: usize,
    input_addr: usize,
    output_addr: usize,
) -> Option<(&mut [F], &mut [F])> {
    let stride = native_rfft_buf_stride::<F>(n);
    if workspace.len() < 2 * stride {
        return None;
    }
    let cache_line_elems = 64 / F::BYTE_SIZE;
    let slack = workspace.len() - 2 * stride;
    let max_slots = (slack / cache_line_elems).min(NATIVE_RFFT_COLOR_SLOTS);
    let ws_addr = workspace.as_ptr() as usize;
    let stride_bytes = stride * F::BYTE_SIZE;
    let mut best_slot = 0usize;
    let mut best_score = usize::MAX;
    for slot in 0..=max_slots {
        let b0_addr = ws_addr.wrapping_add(slot * 64);
        let b1_addr = b0_addr.wrapping_add(stride_bytes);
        let score = usize::from(aliases_4k_quads(b0_addr, input_addr))
            + usize::from(aliases_4k_quads(b0_addr, output_addr))
            + usize::from(aliases_4k_quads(b1_addr, input_addr))
            + usize::from(aliases_4k_quads(b1_addr, output_addr))
            + usize::from(aliases_4k_quads(b0_addr, b1_addr));
        if score < best_score {
            best_score = score;
            best_slot = slot;
            if score == 0 {
                break;
            }
        }
    }
    let base = best_slot * cache_line_elems;
    let (buf0, rest) = workspace.get_mut(base..)?.split_at_mut_checked(stride)?;
    Some((buf0, rest))
}

/// Precomputed twiddle tables for native Stockham DIT `radf4` / `radf8` forward RFFT.
pub(crate) struct NativeRfftPlan<F: Float> {
    /// Intermediate `radf4` stages (`l1_out >= 4`): flat `[c1, s1, c3, s3, c2, s2]` per `k in 1..m/2`.
    pub(crate) mid_w: Vec<F>,
    /// Start offset in `mid_w` for each intermediate `radf4` stage.
    pub(crate) mid_offsets: Vec<usize>,
    /// Final `radf4_last` stage (`l1 == 4 -> 1`):
    /// packed `[w1r[W], w1i[W], w3r[W], w3i[W], w2r[W], w2i[W]]` blocks for SIMD loop,
    /// followed by scalar `[c1, s1, c3, s3, c2, s2]` for the `(m/2 - 1) % W` tail.
    pub(crate) last_w: Vec<F>,
    /// SIMD lane width used to pack `last_w`.
    pub(crate) last_lanes: usize,
}

impl<F: Float> NativeRfftPlan<F> {
    #[allow(dead_code)]
    pub(crate) fn new(order: usize, lanes: usize) -> Option<Self> {
        Self::new_with_max_order(order, lanes, native_rfft_max_order::<F>())
    }

    pub(crate) fn new_with_max_order(order: usize, lanes: usize, max_order: usize) -> Option<Self> {
        if !(NATIVE_RFFT_MIN_ORDER..=max_order).contains(&order) {
            return None;
        }
        let n = 1usize << order;
        let first_m = if order.is_multiple_of(2) { 4 } else { 8 };
        let mut m = first_m;
        let mut l1 = n / m;

        let mut mid_w = Vec::new();
        let mut mid_offsets = Vec::new();

        while l1 > 4 {
            let half_m = m / 2;
            let count = half_m - 1;
            mid_offsets.push(mid_w.len());
            let base = mid_w.len();
            mid_w.resize(base + count * 6, F::ZERO);

            if count > 0 {
                let stage_slice = &mut mid_w[base..base + count * 6];
                generate_radix4::<F, _>(4 * m, |r_idx, k, p| {
                    if k >= 1 && k < half_m {
                        let slot = (k - 1) * 6;
                        // Store order: [c1, s1, c3, s3, c2, s2] matching JIT load order.
                        let off = match r_idx {
                            0 => 0,
                            2 => 2,
                            1 => 4,
                            _ => return,
                        };
                        stage_slice[slot + off] = p.c;
                        stage_slice[slot + off + 1] = -p.s;
                    }
                });
            }

            m *= 4;
            l1 /= 4;
        }

        // Final stage: l1 == 4, m == n / 4.
        let half_m = m / 2;
        let count = half_m - 1;
        // For N = 64 (count = 7) on 256-bit f32 (lanes = 8), clamp last_lanes to 4 (f32x4)
        // so radf4_last / radb4_first execute 1 SIMD vector + 3 scalar bins instead of 7 scalar bins.
        let last_lanes = if count < lanes && lanes > 4 { 4 } else { lanes };
        let n_vec = count / last_lanes;
        let rem = count - n_vec * last_lanes;

        let mut raw = vec![F::ZERO; count * 6];
        generate_radix4::<F, _>(4 * m, |r_idx, k, p| {
            if k >= 1 && k < half_m {
                let slot = (k - 1) * 6;
                let off = match r_idx {
                    0 => 0,
                    2 => 2,
                    1 => 4,
                    _ => return,
                };
                raw[slot + off] = p.c;
                raw[slot + off + 1] = -p.s;
            }
        });

        let mut last_w = vec![F::ZERO; n_vec * 6 * last_lanes + rem * 6];
        for b in 0..n_vec {
            let dst_base = b * 6 * last_lanes;
            for l in 0..last_lanes {
                let src_slot = (b * last_lanes + l) * 6;
                last_w[dst_base + l] = raw[src_slot];
                last_w[dst_base + last_lanes + l] = raw[src_slot + 1];
                last_w[dst_base + 2 * last_lanes + l] = raw[src_slot + 2];
                last_w[dst_base + 3 * last_lanes + l] = raw[src_slot + 3];
                last_w[dst_base + 4 * last_lanes + l] = raw[src_slot + 4];
                last_w[dst_base + 5 * last_lanes + l] = raw[src_slot + 5];
            }
        }
        let tail_dst = n_vec * 6 * last_lanes;
        let tail_src = n_vec * last_lanes * 6;
        last_w[tail_dst..].copy_from_slice(&raw[tail_src..]);

        Some(Self {
            mid_w,
            mid_offsets,
            last_w,
            last_lanes,
        })
    }
}

/// Extension trait for transposing `V::LANES` adjacent 4-element planes in `radf4_last`.
pub(crate) trait NativeRfftVec<S: Simd, F: Float>: SimdVec<S, F> {
    fn load_4x_transposed(simd: S, planes: &[F]) -> (Self, Self, Self, Self);
    fn store_4x_transposed(simd: S, c0: Self, c1: Self, c2: Self, c3: Self, planes: &mut [F]);
}

impl<S: Simd> NativeRfftVec<S, f32> for f32x4<S> {
    #[inline(always)]
    fn load_4x_transposed(simd: S, planes: &[f32]) -> (Self, Self, Self, Self) {
        let (p0, rest) = planes.split_at(4);
        let (p1, rest) = rest.split_at(4);
        let (p2, p3) = rest.split_at(4);
        Self::transpose_4x4(
            simd,
            f32x4::from_slice(simd, p0),
            f32x4::from_slice(simd, p1),
            f32x4::from_slice(simd, p2),
            f32x4::from_slice(simd, p3),
        )
    }

    #[inline(always)]
    fn store_4x_transposed(simd: S, c0: Self, c1: Self, c2: Self, c3: Self, planes: &mut [f32]) {
        let (r0, r1, r2, r3) = Self::transpose_4x4(simd, c0, c1, c2, c3);
        let (p0, rest) = planes.split_at_mut(4);
        let (p1, rest) = rest.split_at_mut(4);
        let (p2, p3) = rest.split_at_mut(4);
        r0.store_slice_at(p0);
        r1.store_slice_at(p1);
        r2.store_slice_at(p2);
        r3.store_slice_at(p3);
    }
}

impl<S: Simd> NativeRfftVec<S, f64> for f64x2<S> {
    #[inline(always)]
    fn load_4x_transposed(simd: S, planes: &[f64]) -> (Self, Self, Self, Self) {
        let (p0, rest) = planes.split_at(2);
        let (p1, rest) = rest.split_at(2);
        let (p2, p3) = rest.split_at(2);
        let a0 = f64x2::from_slice(simd, p0);
        let a1 = f64x2::from_slice(simd, p1);
        let b0 = f64x2::from_slice(simd, p2);
        let b1 = f64x2::from_slice(simd, p3);
        (
            a0.interleave_low(b0),
            a0.interleave_high(b0),
            a1.interleave_low(b1),
            a1.interleave_high(b1),
        )
    }

    #[inline(always)]
    fn store_4x_transposed(_simd: S, c0: Self, c1: Self, c2: Self, c3: Self, planes: &mut [f64]) {
        let (p0, rest) = planes.split_at_mut(2);
        let (p1, rest) = rest.split_at_mut(2);
        let (p2, p3) = rest.split_at_mut(2);
        c0.interleave_low(c1).store_slice_at(p0);
        c2.interleave_low(c3).store_slice_at(p1);
        c0.interleave_high(c1).store_slice_at(p2);
        c2.interleave_high(c3).store_slice_at(p3);
    }
}

impl<S: Simd> NativeRfftVec<S, f32> for f32x8<S> {
    #[inline(always)]
    fn load_4x_transposed(simd: S, planes: &[f32]) -> (Self, Self, Self, Self) {
        let (lo, hi) = planes.split_at(16);
        let (a0, a1, a2, a3) = f32x4::load_4x_transposed(simd, lo);
        let (b0, b1, b2, b3) = f32x4::load_4x_transposed(simd, hi);
        (
            a0.combine(b0),
            a1.combine(b1),
            a2.combine(b2),
            a3.combine(b3),
        )
    }

    #[inline(always)]
    fn store_4x_transposed(simd: S, c0: Self, c1: Self, c2: Self, c3: Self, planes: &mut [f32]) {
        let (l0, h0) = c0.split();
        let (l1, h1) = c1.split();
        let (l2, h2) = c2.split();
        let (l3, h3) = c3.split();
        let (lo, hi) = planes.split_at_mut(16);
        f32x4::store_4x_transposed(simd, l0, l1, l2, l3, lo);
        f32x4::store_4x_transposed(simd, h0, h1, h2, h3, hi);
    }
}

impl<S: Simd> NativeRfftVec<S, f64> for f64x4<S> {
    #[inline(always)]
    fn load_4x_transposed(simd: S, planes: &[f64]) -> (Self, Self, Self, Self) {
        let (p0, rest) = planes.split_at(4);
        let (p1, rest) = rest.split_at(4);
        let (p2, p3) = rest.split_at(4);
        Self::transpose_4x4(
            simd,
            f64x4::from_slice(simd, p0),
            f64x4::from_slice(simd, p1),
            f64x4::from_slice(simd, p2),
            f64x4::from_slice(simd, p3),
        )
    }

    #[inline(always)]
    fn store_4x_transposed(simd: S, c0: Self, c1: Self, c2: Self, c3: Self, planes: &mut [f64]) {
        let (r0, r1, r2, r3) = Self::transpose_4x4(simd, c0, c1, c2, c3);
        let (p0, rest) = planes.split_at_mut(4);
        let (p1, rest) = rest.split_at_mut(4);
        let (p2, p3) = rest.split_at_mut(4);
        r0.store_slice_at(p0);
        r1.store_slice_at(p1);
        r2.store_slice_at(p2);
        r3.store_slice_at(p3);
    }
}

/// Split a buffer into 4 quadrant slices of length `q` spaced by `qs >= q`.
pub(super) type QuadSlices<'a, F> = (&'a [F], &'a [F], &'a [F], &'a [F]);
pub(super) type QuadSlicesMut<'a, F> = (&'a mut [F], &'a mut [F], &'a mut [F], &'a mut [F]);

#[inline(always)]
pub(super) fn split_quads<F: Float>(buf: &[F], q: usize, qs: usize) -> Option<QuadSlices<'_, F>> {
    let (s0, rest) = buf.split_at_checked(qs)?;
    let (s1, rest) = rest.split_at_checked(qs)?;
    let (s2, s3) = rest.split_at_checked(qs)?;
    Some((s0.get(..q)?, s1.get(..q)?, s2.get(..q)?, s3.get(..q)?))
}

/// Split a mutable buffer into 4 quadrant slices of length `q` spaced by `qs >= q`.
#[inline(always)]
pub(super) fn split_quads_mut<F: Float>(
    buf: &mut [F],
    q: usize,
    qs: usize,
) -> Option<QuadSlicesMut<'_, F>> {
    let (s0, rest) = buf.split_at_mut_checked(qs)?;
    let (s1, rest) = rest.split_at_mut_checked(qs)?;
    let (s2, s3) = rest.split_at_mut_checked(qs)?;
    Some((
        s0.get_mut(..q)?,
        s1.get_mut(..q)?,
        s2.get_mut(..q)?,
        s3.get_mut(..q)?,
    ))
}
