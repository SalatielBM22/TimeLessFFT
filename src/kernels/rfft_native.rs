// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Clean-room native Real-to-Complex FFT (`RFFT`) kernels based on Swarztrauber (1982)
//! and Sorensen et al. (1987) Stockham decimation-in-time `radf4` / `radf8` factorizations.
//!
//! Layout between stages (`m * l1 == n`):
//! `src[0..n]` holds `m` contiguous half-complex planes of length `l1`:
//! - plane `0`: DC (`X_0(j)`)
//! - plane `k` (`1 <= k < m / 2`): `Re(X_k(j))`
//! - plane `m / 2` (`m >= 2`): Nyquist (`X_{m/2}(j)`)
//! - plane `m / 2 + k` (`1 <= k < m / 2`): `Im(X_k(j))`
//!
//! The final stage (`l1 == 4 -> l1' == 1`) transposes 4-element planes across `V::LANES`
//! frequencies and writes the Hermitian spectrum `X[0..=N/2]` directly to `ComplexOut`
//! (`AoS` or `SoA`) with zero separate post-processing pass.

use alloc::vec;
use alloc::vec::Vec;
use fearless_simd::{Simd, SimdBase, SimdCombine, SimdSplit, f32x4, f32x8, f64x2, f64x4};

use crate::kernels::execute::SpectrumIn;
use crate::plan::get_cfft_stride;
use crate::plan::twiddle::generate_radix4;
use crate::simd::{FloatSimd, SimdVec};
use crate::types::{Complex, ComplexIn, ComplexOut, Float};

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
const fn native_rfft_quad_pad<F: Float>(q: usize) -> usize {
    if q * F::BYTE_SIZE >= 4096 {
        64 / F::BYTE_SIZE
    } else {
        0
    }
}

/// Padded workspace buffer stride (in scalar elements) for one native RFFT ping-pong buffer.
#[inline(always)]
fn native_rfft_buf_stride<F: Float>(n: usize) -> usize {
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
fn aliases_4k_quads(a: usize, b: usize) -> bool {
    // Cover ±256 B mod 4096 B so all 4 quadrant bases (+0, +64, +128, +192 B from
    // `native_rfft_quad_pad`) stay clear of Intel/AMD 4K store-forwarding aliasing.
    let d = a.wrapping_sub(b) & 4095;
    !(256..=4096 - 256).contains(&d)
}

#[inline(always)]
fn complex_out_addr<F: Float>(out: &ComplexOut<'_, F>) -> usize {
    match out {
        ComplexOut::AoS(s) => s.as_ptr() as usize,
        ComplexOut::SoA(re, _) => re.as_ptr() as usize,
        ComplexOut::Interleaved(s) => s.as_ptr() as usize,
    }
}

#[inline(always)]
fn complex_in_addr<F: Float>(inp: &ComplexIn<'_, F>) -> usize {
    match inp {
        ComplexIn::AoS(s) => s.as_ptr() as usize,
        ComplexIn::SoA(re, _) => re.as_ptr() as usize,
        ComplexIn::Interleaved(s) => s.as_ptr() as usize,
    }
}

/// Split `workspace` into `(buf0, rest)` with a 64-byte-aligned base offset chosen to avoid
/// 4K-aliasing (`±128 B mod 4096 B`) against `input_addr` and `output_addr`.
#[inline(always)]
fn split_colored_workspace<F: Float>(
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
    pub(crate) fn new(order: usize, lanes: usize) -> Option<Self> {
        if !(NATIVE_RFFT_MIN_ORDER..=native_rfft_max_order::<F>()).contains(&order) {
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
type QuadSlices<'a, F> = (&'a [F], &'a [F], &'a [F], &'a [F]);
type QuadSlicesMut<'a, F> = (&'a mut [F], &'a mut [F], &'a mut [F], &'a mut [F]);

#[inline(always)]
fn split_quads<F: Float>(buf: &[F], q: usize, qs: usize) -> Option<QuadSlices<'_, F>> {
    let (s0, rest) = buf.split_at_checked(qs)?;
    let (s1, rest) = rest.split_at_checked(qs)?;
    let (s2, s3) = rest.split_at_checked(qs)?;
    Some((s0.get(..q)?, s1.get(..q)?, s2.get(..q)?, s3.get(..q)?))
}

/// Split a mutable buffer into 4 quadrant slices of length `q` spaced by `qs >= q`.
#[inline(always)]
fn split_quads_mut<F: Float>(buf: &mut [F], q: usize, qs: usize) -> Option<QuadSlicesMut<'_, F>> {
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

/// Stage 1 for even orders (`m = 1 -> 4`, `l1_out = n / 4`).
/// Peak live SIMD registers: 6. Zero `fneg`.
#[inline(always)]
fn radf4_first<S: Simd, F: Float, V: SimdVec<S, F>>(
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
fn radf8_first<S: Simd, F: Float, V: SimdVec<S, F>>(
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
fn radf4_stage<S: Simd, F: Float, V: SimdVec<S, F>>(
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
fn radf4_stage_generic<S: Simd, F: Float, V: SimdVec<S, F>>(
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
fn radf4_stage_k_const<S: Simd, F: Float, V: SimdVec<S, F>, const L1_OUT: usize>(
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
fn radf4_stage_k_dyn<S: Simd, F: Float, V: SimdVec<S, F>>(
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

/// Scalar helper for `radf4_last` tail bins from explicit `(re, im)` 4-element planes.
#[inline(always)]
fn radf4_last_scalar_planes<F: Float>(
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

/// Scalar helper for `radf4_last` tail bins (`k in 1 + n_vec * W .. m / 2`).
#[inline(always)]
fn radf4_last_scalar_bin<F: Float>(
    src: &[F],
    m: usize,
    k: usize,
    tw: &[F],
) -> (Complex<F>, Complex<F>, Complex<F>, Complex<F>) {
    let half_m = m / 2;
    let re = &src[4 * k..4 * k + 4];
    let im = &src[4 * (half_m + k)..4 * (half_m + k) + 4];
    radf4_last_scalar_planes(re, im, tw)
}

/// Final `radf4_last` stage (`l1 = 4 -> 1`, `m = n / 4`) writing directly to `ComplexOut::AoS` or `SoA`.
#[inline(always)]
fn radf4_last<S: Simd, F: Float, V: NativeRfftVec<S, F>>(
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

    match output {
        ComplexOut::AoS(out) => {
            out[0] = dc;
            out[m] = q1_0;
            out[2 * m] = nyq;
            out[half_m] = mid0;
            out[m + half_m] = mid1;
            let out = &mut out[..=2 * m];
            let src = &src[..4 * m];

            for b in 0..n_vec {
                let k = 1 + b * w;
                let tw = &last_w[b * 6 * w..(b + 1) * 6 * w];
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
                (ar + cr).store_aos_slice::<true>(ai + ci, &mut out[k..k + w]);
                let m2_neg = 2 * m - k - (w - 1);
                (ar - cr)
                    .reverse(simd)
                    .store_aos_slice::<true>((ci - ai).reverse(simd), &mut out[m2_neg..m2_neg + w]);

                let br = c0r - t2r;
                let bi = c0i - t2i;
                let bi_neg = t2i - c0i;
                let m_neg = m - k - (w - 1);
                (br - di).reverse(simd).store_aos_slice::<true>(
                    (bi_neg - dr).reverse(simd),
                    &mut out[m_neg..m_neg + w],
                );
                (br + di).store_aos_slice::<true>(bi - dr, &mut out[m + k..m + k + w]);
            }

            for (t_idx, k) in (1 + n_vec * w..half_m).enumerate() {
                let tw = &last_w[tail_w_off + t_idx * 6..tail_w_off + t_idx * 6 + 6];
                let (y0, y1, y2, y3) = radf4_last_scalar_bin(src, m, k, tw);
                out[k] = y0;
                out[m - k] = y1;
                out[m + k] = y2;
                out[2 * m - k] = y3;
            }
        }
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

            for b in 0..n_vec {
                let k = 1 + b * w;
                let tw = &last_w[b * 6 * w..(b + 1) * 6 * w];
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

            for (t_idx, k) in (1 + n_vec * w..half_m).enumerate() {
                let tw = &last_w[tail_w_off + t_idx * 6..tail_w_off + t_idx * 6 + 6];
                let (y0, y1, y2, y3) = radf4_last_scalar_bin(src, m, k, tw);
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
        ComplexOut::Interleaved(_) => unreachable!("Rfft::forward only outputs AoS or SoA"),
    }
}

/// Quadrant-strided `radf4_last` (`qs > m`) for L1D-conflict-free `rfft_native` (`N >= 2048 f64` / `4096 f32`).
#[inline(never)]
fn radf4_last_strided<S: Simd, F: Float, V: NativeRfftVec<S, F>>(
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
    fn butterfly_aos<S: Simd, F: Float, V: NativeRfftVec<S, F>>(
        simd: S,
        re_planes: &[F],
        im_planes: &[F],
        tw: &[F],
        out: &mut [Complex<F>],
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
            (ar + cr).store_aos_slice::<true>(ai + ci, dst);
        }
        let m2_neg = (2 * m).saturating_sub(k + w - 1);
        if let Some(dst) = out.get_mut(m2_neg..m2_neg + w) {
            (ar - cr)
                .reverse(simd)
                .store_aos_slice::<true>((ci - ai).reverse(simd), dst);
        }

        let br = c0r - t2r;
        let bi = c0i - t2i;
        let bi_neg = t2i - c0i;
        let m_neg = m.saturating_sub(k + w - 1);
        if let Some(dst) = out.get_mut(m_neg..m_neg + w) {
            (br - di)
                .reverse(simd)
                .store_aos_slice::<true>((bi_neg - dr).reverse(simd), dst);
        }
        if let Some(dst) = out.get_mut(m + k..m + k + w) {
            (br + di).store_aos_slice::<true>(bi - dr, dst);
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

    match output {
        ComplexOut::AoS(out) => {
            let Some(out) = out.get_mut(..=2 * m) else {
                return;
            };
            if let Some(s) = out.get_mut(0) {
                *s = dc;
            }
            if let Some(s) = out.get_mut(m) {
                *s = q1_0;
            }
            if let Some(s) = out.get_mut(2 * m) {
                *s = nyq;
            }
            if let Some(s) = out.get_mut(half_m) {
                *s = mid0;
            }
            if let Some(s) = out.get_mut(m + half_m) {
                *s = mid1;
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
                    butterfly_aos::<S, F, V>(simd, re_p, im_p, tw, out, m, k);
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
                    *slot = y0;
                }
                if let Some(slot) = out.get_mut(m.saturating_sub(k)) {
                    *slot = y1;
                }
                if let Some(slot) = out.get_mut(m + k) {
                    *slot = y2;
                }
                if let Some(slot) = out.get_mut((2 * m).saturating_sub(k)) {
                    *slot = y3;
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
                    *slot = y0;
                }
                if let Some(slot) = out.get_mut(m.saturating_sub(k)) {
                    *slot = y1;
                }
                if let Some(slot) = out.get_mut(m + k) {
                    *slot = y2;
                }
                if let Some(slot) = out.get_mut((2 * m).saturating_sub(k)) {
                    *slot = y3;
                }
            }
        }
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
        ComplexOut::Interleaved(_) => unreachable!("Rfft::forward only outputs AoS or SoA"),
    }
}

/// Const-generic `radf4_stage` for L1-resident small sizes (`N = 64, 256, 512`).
/// Eliminates runtime stride/bound GPRs and enables full inner-loop unrolling with `0` spills.
#[inline(always)]
fn radf4_stage_const<S: Simd, F: Float, V: SimdVec<S, F>, const M: usize, const L1_OUT: usize>(
    simd: S,
    src: &[F],
    dst: &mut [F],
    qs: usize,
    stage_w: &[F],
) {
    radf4_stage::<S, F, V>(simd, src, dst, M, L1_OUT, qs, stage_w);
}

/// Specialized L1-resident forward RFFT for `N = 64` (`f32` and `f64`) using `<= 1 KiB` stack buffers
/// (avoids `workspace` sizing limits at `N = 64` and stays well below the 4 KiB stack-probe threshold).
#[inline(always)]
pub(crate) fn execute_rfft_native_forward_order6<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    input: &[F],
    output: &mut ComplexOut<'_, F>,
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
        radf4_last::<S, F, F::Vec>(simd, &buf1, output, 16, &plan.last_w);
    } else {
        radf4_last::<S, F, V>(simd, &buf1, output, 16, &plan.last_w);
    }
    true
}

/// Specialized L1-resident forward RFFT for `N = 128` (`f32` and `f64`), zero-init-free via workspace `[F; 128]`.
#[inline(always)]
pub(crate) fn execute_rfft_native_forward_order7<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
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
        128,
        input.as_ptr() as usize,
        complex_out_addr(output),
    ) else {
        return false;
    };
    let (Ok(b0), Ok(b1)) = (
        <&mut [F; 128]>::try_from(&mut buf0[..128]),
        <&mut [F; 128]>::try_from(&mut rest[..128]),
    ) else {
        return false;
    };
    radf8_first::<S, F, V>(simd, input, b0, 16, 32);
    if 4 >= V::LANES {
        radf4_stage_const::<S, F, V, 8, 4>(simd, b0, b1, 32, &plan.mid_w[plan.mid_offsets[0]..]);
    } else {
        radf4_stage_const::<S, F, F::Vec, 8, 4>(
            simd,
            b0,
            b1,
            32,
            &plan.mid_w[plan.mid_offsets[0]..],
        );
    }
    radf4_last::<S, F, V>(simd, b1, output, 32, &plan.last_w);
    true
}

/// Specialized L1-resident forward RFFT for `N = 256` (`f32` and `f64`), zero-init-free via workspace `[F; 256]`.
#[inline(always)]
pub(crate) fn execute_rfft_native_forward_order8<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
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
        complex_out_addr(output),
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
    radf4_last::<S, F, V>(simd, b0, output, 64, &plan.last_w);
    true
}

/// Specialized L1-resident forward RFFT for `N = 512` (`f32` and `f64`), zero-init-free via workspace `[F; 512]`.
#[inline(always)]
pub(crate) fn execute_rfft_native_forward_order9<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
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
        complex_out_addr(output),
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
    radf4_last::<S, F, V>(simd, b0, output, 128, &plan.last_w);
    true
}

/// Specialized L1-resident forward RFFT for `N = 1024` (`f32` and `f64`), zero-init-free via workspace `[F; 1024]`.
#[inline(always)]
pub(crate) fn execute_rfft_native_forward_order10<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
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
        1024,
        input.as_ptr() as usize,
        complex_out_addr(output),
    ) else {
        return false;
    };
    let (Ok(b0), Ok(b1)) = (
        <&mut [F; 1024]>::try_from(&mut buf0[..1024]),
        <&mut [F; 1024]>::try_from(&mut rest[..1024]),
    ) else {
        return false;
    };
    radf4_first::<S, F, V>(simd, input, b0, 256, 256);
    radf4_stage_const::<S, F, V, 4, 64>(simd, b0, b1, 256, &plan.mid_w[plan.mid_offsets[0]..]);
    radf4_stage_const::<S, F, V, 16, 16>(simd, b1, b0, 256, &plan.mid_w[plan.mid_offsets[1]..]);
    if 4 >= V::LANES {
        radf4_stage_const::<S, F, V, 64, 4>(simd, b0, b1, 256, &plan.mid_w[plan.mid_offsets[2]..]);
    } else {
        radf4_stage_const::<S, F, F::Vec, 64, 4>(
            simd,
            b0,
            b1,
            256,
            &plan.mid_w[plan.mid_offsets[2]..],
        );
    }
    radf4_last::<S, F, V>(simd, b1, output, 256, &plan.last_w);
    true
}

/// Specialized L1-resident forward RFFT for `N = 2048` (`f32` and `f64`).
/// Uses quadrant stride padding (`qs = 512 + 8` for `f64`) to break 4096 B L1D 8-way set conflicts.
#[inline(always)]
pub(crate) fn execute_rfft_native_forward_order11<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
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
        2048,
        input.as_ptr() as usize,
        complex_out_addr(output),
    ) else {
        return false;
    };
    let q = 512usize;
    let qs = q + native_rfft_quad_pad::<F>(q);
    let buf_len = 4 * qs;
    let b0 = &mut buf0[..buf_len];
    let b1 = &mut rest[..buf_len];
    radf8_first::<S, F, V>(simd, input, b0, 256, qs);
    radf4_stage_const::<S, F, V, 8, 64>(simd, b0, b1, qs, &plan.mid_w[plan.mid_offsets[0]..]);
    radf4_stage_const::<S, F, V, 32, 16>(simd, b1, b0, qs, &plan.mid_w[plan.mid_offsets[1]..]);
    if 4 >= V::LANES {
        radf4_stage_const::<S, F, V, 128, 4>(simd, b0, b1, qs, &plan.mid_w[plan.mid_offsets[2]..]);
    } else {
        radf4_stage_const::<S, F, F::Vec, 128, 4>(
            simd,
            b0,
            b1,
            qs,
            &plan.mid_w[plan.mid_offsets[2]..],
        );
    }
    if qs > q {
        radf4_last_strided::<S, F, V>(simd, b1, output, 512, qs, &plan.last_w);
    } else {
        radf4_last::<S, F, V>(simd, b1, output, 512, &plan.last_w);
    }
    true
}

/// Execute generic native forward RFFT (`N = 1024..=32768`) using ping-pong buffers inside `workspace`.
#[inline(always)]
pub(crate) fn execute_rfft_native_forward<S, F, V>(
    simd: S,
    order: usize,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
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
        complex_out_addr(output),
    ) else {
        return false;
    };
    let q = n / 4;
    let qs = q + native_rfft_quad_pad::<F>(q);
    let buf_len = 4 * qs;
    let Some(buf0) = buf0.get_mut(..buf_len) else {
        return false;
    };
    let Some(buf1) = rest.get_mut(..buf_len) else {
        return false;
    };

    let mut m = if order.is_multiple_of(2) {
        let l1_out = n / 4;
        radf4_first::<S, F, V>(simd, input, buf0, l1_out, qs);
        4
    } else {
        let l1_out = n / 8;
        radf8_first::<S, F, V>(simd, input, buf0, l1_out, qs);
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
            radf4_stage_generic::<S, F, V>(simd, src, dst, m, l1_out, qs, stage_w);
        } else {
            // l1_out == 4 on f32x8 (V::LANES == 8): execute exact-width 128-bit f32x4 stage.
            radf4_stage_generic::<S, F, F::Vec>(simd, src, dst, m, 4, qs, stage_w);
        }

        m *= 4;
        l1 = l1_out;
        in_buf0 = !in_buf0;
    }

    let last_src = if in_buf0 { &buf0[..] } else { &buf1[..] };
    radf4_last_strided::<S, F, V>(simd, last_src, output, m, qs, &plan.last_w);
    true
}

// ============================================================================
// Clean-room native Complex-to-Real Inverse RFFT (Stockham DIF radb4 / radb8)
// Exact linear adjoint of radf4 / radf8 with 0.5 scaling on DC & Nyquist only,
// yielding backward(forward(x)) == (N / 2) * x.
// ============================================================================

/// Scalar helper for `radb4_first` tail bins (`k in 1 + n_vec * W .. m / 2`).
#[inline(always)]
fn radb4_first_scalar_bin<F: Float>(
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
fn radb4_first<S: Simd, F: Float, V: NativeRfftVec<S, F>>(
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

    match input {
        ComplexIn::AoS(inp) => {
            let inp = &inp[..=2 * m];

            // k = 0 (DC, Nyquist scaled by 0.5; Q1 unscaled)
            {
                let dc = inp[0].re * half;
                let nyq = inp[2 * m].re * half;
                let q1 = inp[m];
                let s = dc + nyq;
                let d = dc - nyq;
                dst[0] = s + q1.re;
                dst[2] = s - q1.re;
                dst[1] = d - q1.im;
                dst[3] = d + q1.im;
            }
            // k = m / 2
            {
                let m0 = inp[half_m];
                let m1 = inp[m + half_m];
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

                let (y0r, y0i) = V::load_aos_slice::<true>(simd, &inp[k..k + w]);
                let (y3r_raw, y3i_raw) = V::load_aos_slice::<true>(simd, &inp[m2_neg..m2_neg + w]);
                let y3r = y3r_raw.reverse(simd);
                let y3i = y3i_raw.reverse(simd);

                let ar = y0r + y3r;
                let cr = y0r - y3r;
                let ai = y0i - y3i;
                let ci = y0i + y3i;

                let (y1r_raw, y1i_raw) = V::load_aos_slice::<true>(simd, &inp[m_neg..m_neg + w]);
                let y1r = y1r_raw.reverse(simd);
                let y1i = y1i_raw.reverse(simd);
                let (y2r, y2i) = V::load_aos_slice::<true>(simd, &inp[m + k..m + k + w]);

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
                    [inp[k], inp[m - k], inp[m + k], inp[2 * m - k]],
                    tw,
                    dst,
                    m,
                    k,
                );
            }
        }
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
        ComplexIn::Interleaved(_) => unreachable!("Rfft::backward only accepts AoS or SoA"),
    }
}

/// Intermediate `radb4` stage (`m_out >= 4`, `l1_in >= V::LANES`, `l1_out = 4 * l1_in`).
/// Peak live SIMD registers: 11. Zero `fneg`.
#[inline(never)]
fn radb4_stage<S: Simd, F: Float, V: SimdVec<S, F>>(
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
fn radb4_stage_l1_4<S: Simd, F: Float, V: SimdVec<S, F>>(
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

#[cfg_attr(target_arch = "aarch64", inline(never))]
#[cfg_attr(not(target_arch = "aarch64"), inline(always))]
#[allow(clippy::too_many_arguments)]
fn radb4_stage_k_const<S: Simd, F: Float, V: SimdVec<S, F>, const L1_IN: usize>(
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
fn radb4_stage_k_dyn<S: Simd, F: Float, V: SimdVec<S, F>>(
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
fn radb4_last<S: Simd, F: Float, V: SimdVec<S, F>>(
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
fn radb8_last<S: Simd, F: Float, V: SimdVec<S, F>>(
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

/// Specialized L1-resident backward RFFT for `N = 64` (`f32` and `f64`) using `<= 1 KiB` stack buffers.
#[inline(always)]
pub(crate) fn execute_rfft_native_backward_order6<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    input: &ComplexIn<'_, F>,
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
        radb4_first::<S, F, F::Vec>(simd, input, &mut buf0, 16, &plan.last_w);
    } else {
        radb4_first::<S, F, V>(simd, input, &mut buf0, 16, &plan.last_w);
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

/// Const-generic `radb4_stage` for L1-resident sizes (`N = 1024, 2048`).
#[inline(always)]
fn radb4_stage_const<
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
    const M_OUT: usize,
    const L1_IN: usize,
>(
    simd: S,
    src: &[F],
    dst: &mut [F],
    stage_w: &[F],
) {
    radb4_stage::<S, F, V>(simd, src, dst, M_OUT, L1_IN, stage_w);
}

/// Specialized L1-resident backward RFFT for `N = 128` (`f32` and `f64`), zero-init-free via workspace `[F; 128]`.
#[inline(always)]
pub(crate) fn execute_rfft_native_backward_order7<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &ComplexIn<'_, F>,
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
        128,
        complex_in_addr(input),
        output.as_ptr() as usize,
    ) else {
        return false;
    };
    let (Ok(b0), Ok(b1)) = (
        <&mut [F; 128]>::try_from(&mut buf0[..128]),
        <&mut [F; 128]>::try_from(&mut rest[..128]),
    ) else {
        return false;
    };
    radb4_first::<S, F, V>(simd, input, b0, 32, &plan.last_w);
    if 4 >= V::LANES {
        radb4_stage_const::<S, F, V, 8, 4>(simd, b0, b1, &plan.mid_w[plan.mid_offsets[0]..]);
    } else {
        radb4_stage_const::<S, F, F::Vec, 8, 4>(simd, b0, b1, &plan.mid_w[plan.mid_offsets[0]..]);
    }
    radb8_last::<S, F, V>(simd, b1, output, 16);
    true
}

/// Specialized L1-resident backward RFFT for `N = 1024` (`f32` and `f64`).
#[inline(always)]
pub(crate) fn execute_rfft_native_backward_order10<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &ComplexIn<'_, F>,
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
        1024,
        complex_in_addr(input),
        output.as_ptr() as usize,
    ) else {
        return false;
    };
    let (Ok(b0), Ok(b1)) = (
        <&mut [F; 1024]>::try_from(&mut buf0[..1024]),
        <&mut [F; 1024]>::try_from(&mut rest[..1024]),
    ) else {
        return false;
    };
    radb4_first::<S, F, V>(simd, input, b0, 256, &plan.last_w);
    if 4 >= V::LANES {
        radb4_stage_const::<S, F, V, 64, 4>(simd, b0, b1, &plan.mid_w[plan.mid_offsets[2]..]);
    } else {
        radb4_stage_l1_4::<S, F, F::Vec>(simd, b0, b1, 64, &plan.mid_w[plan.mid_offsets[2]..]);
    }
    radb4_stage_const::<S, F, V, 16, 16>(simd, b1, b0, &plan.mid_w[plan.mid_offsets[1]..]);
    radb4_stage_const::<S, F, V, 4, 64>(simd, b0, b1, &plan.mid_w[plan.mid_offsets[0]..]);
    radb4_last::<S, F, V>(simd, b1, output, 256);
    true
}

/// Specialized L1-resident backward RFFT for `N = 2048` (`f32` and `f64`).
#[inline(always)]
pub(crate) fn execute_rfft_native_backward_order11<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &ComplexIn<'_, F>,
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
        2048,
        complex_in_addr(input),
        output.as_ptr() as usize,
    ) else {
        return false;
    };
    let (Ok(b0), Ok(b1)) = (
        <&mut [F; 2048]>::try_from(&mut buf0[..2048]),
        <&mut [F; 2048]>::try_from(&mut rest[..2048]),
    ) else {
        return false;
    };
    radb4_first::<S, F, V>(simd, input, b0, 512, &plan.last_w);
    if 4 >= V::LANES {
        radb4_stage_const::<S, F, V, 128, 4>(simd, b0, b1, &plan.mid_w[plan.mid_offsets[2]..]);
    } else {
        radb4_stage_l1_4::<S, F, F::Vec>(simd, b0, b1, 128, &plan.mid_w[plan.mid_offsets[2]..]);
    }
    radb4_stage_const::<S, F, V, 32, 16>(simd, b1, b0, &plan.mid_w[plan.mid_offsets[1]..]);
    radb4_stage_const::<S, F, V, 8, 64>(simd, b0, b1, &plan.mid_w[plan.mid_offsets[0]..]);
    radb8_last::<S, F, V>(simd, b1, output, 256);
    true
}

/// Execute native backward RFFT (`N = 256..=32768`) using ping-pong buffers inside `workspace`.
#[inline(always)]
pub(crate) fn execute_rfft_native_backward<S, F, V>(
    simd: S,
    order: usize,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &ComplexIn<'_, F>,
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
        complex_in_addr(input),
        output.as_ptr() as usize,
    ) else {
        return false;
    };
    let buf0 = &mut buf0[..n];
    let buf1 = &mut rest[..n];

    let mut m = n / 4;
    radb4_first::<S, F, V>(simd, input, buf0, m, &plan.last_w);
    let mut l1 = 4usize;
    let mut in_buf0 = true;

    for &w_off in plan.mid_offsets.iter().rev() {
        m /= 4;
        let stage_w = &plan.mid_w[w_off..];
        let (src, dst) = if in_buf0 {
            (&buf0[..], &mut buf1[..])
        } else {
            (&buf1[..], &mut buf0[..])
        };

        if l1 >= V::LANES {
            radb4_stage::<S, F, V>(simd, src, dst, m, l1, stage_w);
        } else {
            // l1 == 4 on f32x8 (V::LANES == 8): execute exact-width 128-bit f32x4 stage.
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

// ============================================================================
// Clean-room Unordered RFFT & `zconvolve_accumulate`
//
// Opaque per-plan frequency-domain layout of length `N`:
//   - `[0]`: DC (real)
//   - `[1]`: Nyquist (real)
//   - `[2..4]`: X[N/4] = (re, im)
//   - `[4 .. 4 + n_vec * 8 * W]`: `n_vec = (N/8 - 1) / W` sequential blocks of
//     4 SoA complex pairs of width `W` (`[y0_re[W], y0_im[W], y3_re[W], y3_im[W],
//     y1_re[W], y1_im[W], y2_re[W], y2_im[W]]`), with zero `reverse(simd)`,
//     zero AoS interleave, and zero 4-quadrant scatter.
//   - `[4 + n_vec * 8 * W .. N]`: scalar AoS `(re, im)` pairs for `k = N/8`
//     (`mid0`, `mid1`) and the remaining `<= W - 1` tail bins.
// ============================================================================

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
            im[0] = F::ZERO;
            re[half] = re[half] * h[half].re;
            im[half] = F::ZERO;
        }
        SpectrumIn::Complex(ComplexIn::Interleaved(_)) => {}
    }
}
