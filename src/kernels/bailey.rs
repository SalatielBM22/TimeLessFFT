// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

#![allow(
    unknown_lints,
    clippy::chunks_exact_to_as_chunks,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::needless_range_loop
)]

//! Bailey's 4-Step Batched AoSoA FFT (`N = R * C`) for large power-of-two orders.
//!
//! Operates in **2 full-array memory passes** (zero global transpose pass):
//! 1. **Pass 1 (Batched Column FFTs + Fused Twiddle + `W x W` Micro-Transpose)**:
//!    Processes `W = V::LANES` adjacent columns (or `2 * W` = full 64 B cache line on
//!    128-bit backends) simultaneously, runs an L1-resident vertical Stockham FFT of size `R`
//!    using the build-time `FFTL.jl` symbolic `R8`/`R16` codelets, multiplies by
//!    $W_N^{k_1 (n_2 + l)}$, and scatters `W x W` micro-transposed tiles into `bailey_buf`.
//! 2. **Pass 2 (Zero-Copy Batched Row FFTs -> Contiguous Output)**:
//!    Feeds `&bailey_buf[..]` directly into the first vertical stage (zero `memcpy`),
//!    uses stage-count parity to always land the result in the target L1 buffer, and
//!    stores directly to `output[k_2 * R + k_1 .. +W]` (full 64 B cache-line stores).
//!
//! Generic over `V: SimdVec<S, F>`: runs at 128-bit (`f32x4`/`f64x2`) on NEON/SSE4.2
//! and 256-bit (`f32x8`/`f64x4`) on x86-64 AVX2/AVX-512.

use alloc::vec;
use alloc::vec::Vec;
use fearless_simd::Simd;

use crate::plan::twiddle::{SplitTable, octant_root_pub};
use crate::simd::SimdVec;
use crate::types::{ComplexIn, ComplexOut, Float};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum VertStage {
    Radix16First,
    Radix8First,
    Radix4First,
    Radix8,
    Radix4,
}

fn plan_vert_stages(order: usize) -> Vec<VertStage> {
    let mut stages = Vec::new();
    let policy = crate::plan::tuning::current_tuning().bailey_vert_policy;
    if matches!(
        policy,
        crate::plan::tuning::BaileyVertPolicy::X86ZeroSpillRadix4
    ) {
        // 16-YMM zero-spill schedule: pure Radix4 on even orders, Radix8First + Radix4* on odd orders.
        let mut rem = if order.is_multiple_of(2) {
            stages.push(VertStage::Radix4First);
            order - 2
        } else {
            stages.push(VertStage::Radix8First);
            order - 3
        };
        while rem > 0 {
            stages.push(VertStage::Radix4);
            rem -= 2;
        }
        return stages;
    }
    // On 32-register AArch64 NEON, Radix16First fits with 0 spills and saves a memory pass.
    let use_r16_first = matches!(policy, crate::plan::tuning::BaileyVertPolicy::Wide32Reg)
        && order >= 7
        && (order % 3) == 1;
    let mut rem = if use_r16_first {
        stages.push(VertStage::Radix16First);
        order - 4
    } else {
        stages.push(VertStage::Radix8First);
        order - 3
    };
    while rem > 0 {
        match rem {
            2 => {
                stages.push(VertStage::Radix4);
                rem = 0;
            }
            3 => {
                stages.push(VertStage::Radix8);
                rem = 0;
            }
            4 => {
                stages.push(VertStage::Radix4);
                stages.push(VertStage::Radix4);
                rem = 0;
            }
            _ => {
                stages.push(VertStage::Radix8);
                rem -= 3;
            }
        }
    }
    stages
}

fn build_vert_twiddles<F: Float>(stages: &[VertStage]) -> (Vec<F>, Vec<usize>) {
    let mut strides = vec![0usize; stages.len()];
    let mut width = match stages[0] {
        VertStage::Radix16First => 16,
        VertStage::Radix4First => 4,
        _ => 8,
    };
    for i in 1..stages.len() {
        match stages[i] {
            VertStage::Radix8 => {
                strides[i] = 14 * width;
                width <<= 3;
            }
            VertStage::Radix4 => {
                strides[i] = 6 * width;
                width <<= 2;
            }
            _ => {}
        }
    }
    let total: usize = strides.iter().sum();
    let mut w = vec![F::ZERO; total];
    let mut off = 0usize;
    let mut width = match stages[0] {
        VertStage::Radix16First => 16,
        VertStage::Radix4First => 4,
        _ => 8,
    };
    for i in 1..stages.len() {
        match stages[i] {
            VertStage::Radix8 => {
                let n = width << 3;
                let table = SplitTable::new(n, width, F::IS_F32);
                for k in 0..width {
                    for m in 0..7 {
                        let p = octant_root_pub::<F>(&table, n, (m + 1) * k);
                        w[off + k * 14 + 2 * m] = p.c;
                        w[off + k * 14 + 2 * m + 1] = p.s;
                    }
                }
                off += strides[i];
                width <<= 3;
            }
            VertStage::Radix4 => {
                let n = width << 2;
                let table = SplitTable::new(n, n >> 3, F::IS_F32);
                for k in 0..width {
                    for m in 0..3 {
                        let p = octant_root_pub::<F>(&table, n, (m + 1) * k);
                        w[off + k * 6 + 2 * m] = p.c;
                        w[off + k * 6 + 2 * m + 1] = p.s;
                    }
                }
                off += strides[i];
                width <<= 2;
            }
            _ => {}
        }
    }
    (w, strides)
}

pub(crate) struct BaileyState<F: Float> {
    pub r_order: usize,
    pub c_order: usize,
    r_stages: Vec<VertStage>,
    r_w: Vec<F>,
    r_w_strides: Vec<usize>,
    c_stages: Vec<VertStage>,
    c_w: Vec<F>,
    c_w_strides: Vec<usize>,
    /// Split-twiddle radix: `k1 = (k_hi << tw_lo_bits) | k_lo` (`lo_size = 1 << tw_lo_bits >= lanes`).
    tw_lo_bits: usize,
    /// High-part Bailey twiddles `W_N^((k_hi << tw_lo_bits) * (n2 + l))` packed as `[n2_blk][k_hi][2 * lanes]`.
    bailey_w_hi: Vec<F>,
    /// Low-part Bailey twiddles `W_N^(k_lo * (n2 + l))` packed as `[n2_blk][k_lo][2 * lanes]`.
    bailey_w_lo: Vec<F>,
    /// Padded stride (in scalars) per `W`-row group in `bailey_buf` to prevent 4K/L1 set conflicts.
    row_group_stride: usize,
    /// Intermediate transposed buffer of size `(R / lanes) * row_group_stride`.
    bailey_buf: Vec<F>,
    /// Effective 256-bit column batch factor (`1`, `2`, or `4`), clamped to fit L1d.
    batch_256: usize,
    /// L1-resident scratch buffers, each `2 * max(R, C) * lanes`.
    l1_scratch: Vec<F>,
}

impl<F: Float> BaileyState<F> {
    pub(crate) fn new(order: usize, lanes: usize) -> Self {
        let r_order = order / 2;
        let c_order = order - r_order;
        let r = 1usize << r_order;
        let c = 1usize << c_order;
        let n = 1usize << order;

        let r_stages = plan_vert_stages(r_order);
        let (r_w, r_w_strides) = build_vert_twiddles::<F>(&r_stages);
        let c_stages = plan_vert_stages(c_order);
        let (c_w, c_w_strides) = build_vert_twiddles::<F>(&c_stages);

        let table = SplitTable::new(n, n >> 3, F::IS_F32);
        let pair = 2 * lanes;
        let c_blks = c / lanes;
        let lanes_bits = lanes.trailing_zeros() as usize;
        let tw_lo_bits = (r_order / 2).max(lanes_bits);
        let lo_size = 1usize << tw_lo_bits;
        let hi_size = r >> tw_lo_bits;
        let mut bailey_w_hi = vec![F::ZERO; c_blks * hi_size * pair];
        let mut bailey_w_lo = vec![F::ZERO; c_blks * lo_size * pair];
        for n2_blk in 0..c_blks {
            let n2_base = n2_blk * lanes;
            let hi_blk_off = n2_blk * hi_size * pair;
            for k_hi in 0..hi_size {
                let row_off = hi_blk_off + k_hi * pair;
                let k1_hi = k_hi << tw_lo_bits;
                for l in 0..lanes {
                    let p = octant_root_pub::<F>(&table, n, k1_hi * (n2_base + l));
                    bailey_w_hi[row_off + l] = p.c;
                    bailey_w_hi[row_off + lanes + l] = p.s;
                }
            }
            let lo_blk_off = n2_blk * lo_size * pair;
            for k_lo in 0..lo_size {
                let row_off = lo_blk_off + k_lo * pair;
                for l in 0..lanes {
                    let p = octant_root_pub::<F>(&table, n, k_lo * (n2_base + l));
                    bailey_w_lo[row_off + l] = p.c;
                    bailey_w_lo[row_off + lanes + l] = p.s;
                }
            }
        }

        let max_rc = r.max(c);
        let pad = 64 / F::BYTE_SIZE;
        let row_group_stride = c * pair + pad;
        let r_blks = r / lanes;
        let pair_blocks = (lanes * 2 * F::BYTE_SIZE) < 64;
        let tuning = crate::plan::tuning::current_tuning();
        let buf_bytes = max_rc * pair * F::BYTE_SIZE;
        // Clamp 256-bit batch size so `(B + 1)` scratch buffers fit in 32 KiB L1d:
        // - buf_bytes <= 8 KiB (N <= 16384): B = 2 -> 3 * 8 KiB = 24 KiB <= 32 KiB L1d.
        // - buf_bytes >= 16 KiB (N >= 32768): B = 1 -> 2 * 16 KiB = 32 KiB (vs 5 * 16 KiB = 80 KiB!).
        let batch_256 = if tuning.bailey_256_batch <= 2 {
            if 3 * buf_bytes <= 24_576 {
                tuning.bailey_256_batch
            } else {
                1
            }
        } else {
            tuning.bailey_256_batch
        };
        let scratch_bufs = if pair_blocks { 3 } else { batch_256 + 1 };
        Self {
            r_order,
            c_order,
            r_stages,
            r_w,
            r_w_strides,
            c_stages,
            c_w,
            c_w_strides,
            tw_lo_bits,
            bailey_w_hi,
            bailey_w_lo,
            row_group_stride,
            bailey_buf: vec![F::ZERO; r_blks * row_group_stride],
            batch_256,
            l1_scratch: vec![F::ZERO; scratch_bufs * max_rc * pair],
        }
    }
}

#[inline(always)]
fn load_pair<S: Simd, F: Float, V: SimdVec<S, F>>(simd: S, c: &[F]) -> (V, V) {
    let (rs, is) = c.split_at(V::LANES);
    (V::load_slice(simd, rs), V::load_slice(simd, is))
}

#[inline(always)]
fn cmul_pair<S: Simd, F: Float, V: SimdVec<S, F>>(simd: S, c: &[F], wr: F, wi: F) -> (V, V) {
    let (r, i) = load_pair::<S, F, V>(simd, c);
    let wvr = V::splat(simd, wr);
    let wvi = V::splat(simd, wi);
    (i.nmadd(wvi, r * wvr), i.madd(wvr, r * wvi))
}

#[inline(always)]
fn store_pair<S: Simd, F: Float, V: SimdVec<S, F>>(v: (V, V), dst: &mut [F]) {
    let (dr, di) = dst.split_at_mut(V::LANES);
    v.0.store_slice_at(dr);
    v.1.store_slice_at(di);
}

#[cfg_attr(target_arch = "x86_64", inline(always))]
#[cfg_attr(not(target_arch = "x86_64"), inline(never))]
fn vert_r4_first<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_buf: &[F],
    out_buf: &mut [F],
    m: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = V::LANES;
            let pair = lanes << 1;
            let total = m * pair;
            let q_len = (m >> 2) * pair;
            let out_step = 4 * pair;
            if in_buf.len() < total || out_buf.len() < total || q_len * 4 != total {
                return;
            }
            let in_s = &in_buf[..total];
            let out_s = &mut out_buf[..total];
            for (j, ob) in out_s.chunks_exact_mut(out_step).enumerate() {
                let off = j * pair;
                let (Some(s0), Some(s1), Some(s2), Some(s3)) = (
                    in_s.get(off..off + pair),
                    in_s.get(off + q_len..off + q_len + pair),
                    in_s.get(off + 2 * q_len..off + 2 * q_len + pair),
                    in_s.get(off + 3 * q_len..off + 3 * q_len + pair),
                ) else {
                    break;
                };
                let mut ob_it = ob.chunks_exact_mut(pair);
                let (Some(d0), Some(d1), Some(d2), Some(d3)) =
                    (ob_it.next(), ob_it.next(), ob_it.next(), ob_it.next())
                else {
                    break;
                };
                let (x0_r, x0_i) = load_pair::<S, F, V>(simd, s0);
                let (x1_r, x1_i) = load_pair::<S, F, V>(simd, s1);
                let (x2_r, x2_i) = load_pair::<S, F, V>(simd, s2);
                let (x3_r, x3_i) = load_pair::<S, F, V>(simd, s3);

                let a0_r = x0_r + x2_r;
                let a0_i = x0_i + x2_i;
                let a1_r = x0_r - x2_r;
                let a1_i = x0_i - x2_i;
                let a2_r = x1_r + x3_r;
                let a2_i = x1_i + x3_i;
                let a3_r = x1_r - x3_r;
                let a3_i = x1_i - x3_i;

                store_pair::<S, F, V>((a0_r + a2_r, a0_i + a2_i), d0);
                store_pair::<S, F, V>((a1_r + a3_i, a1_i - a3_r), d1);
                store_pair::<S, F, V>((a0_r - a2_r, a0_i - a2_i), d2);
                store_pair::<S, F, V>((a1_r - a3_i, a1_i + a3_r), d3);
            }
        },
    );
}

#[inline(never)]
fn vert_r8_first<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_buf: &[F],
    out_buf: &mut [F],
    m: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = V::LANES;
            let pair = lanes << 1;
            let oct_len = (m >> 3) * pair;
            let (q0, rest) = in_buf[..m * pair].split_at(oct_len);
            let (q1, rest) = rest.split_at(oct_len);
            let (q2, rest) = rest.split_at(oct_len);
            let (q3, rest) = rest.split_at(oct_len);
            let (q4, rest) = rest.split_at(oct_len);
            let (q5, rest) = rest.split_at(oct_len);
            let (q6, q7) = rest.split_at(oct_len);
            let out_step = 8 * pair;

            for ((((((((c0, c1), c2), c3), c4), c5), c6), c7), ob) in q0
                .chunks_exact(pair)
                .zip(q1.chunks_exact(pair))
                .zip(q2.chunks_exact(pair))
                .zip(q3.chunks_exact(pair))
                .zip(q4.chunks_exact(pair))
                .zip(q5.chunks_exact(pair))
                .zip(q6.chunks_exact(pair))
                .zip(q7.chunks_exact(pair))
                .zip(out_buf[..m * pair].chunks_exact_mut(out_step))
            {
                let y = crate::kernels::codelets::radix8_butterfly_fwd_symbolic::<S, F, V>(
                    simd,
                    [
                        load_pair(simd, c0),
                        load_pair(simd, c1),
                        load_pair(simd, c2),
                        load_pair(simd, c3),
                        load_pair(simd, c4),
                        load_pair(simd, c5),
                        load_pair(simd, c6),
                        load_pair(simd, c7),
                    ],
                );
                for (yi, dst) in y.into_iter().zip(ob.chunks_exact_mut(pair)) {
                    store_pair::<S, F, V>(yi, dst);
                }
            }
        },
    );
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(never)]
fn vert_r16_first<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_buf: &[F],
    out_buf: &mut [F],
    m: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = V::LANES;
            let pair = lanes << 1;
            let step = (m >> 4) * pair;
            let (s0, rest) = in_buf[..m * pair].split_at(step);
            let (s1, rest) = rest.split_at(step);
            let (s2, rest) = rest.split_at(step);
            let (s3, rest) = rest.split_at(step);
            let (s4, rest) = rest.split_at(step);
            let (s5, rest) = rest.split_at(step);
            let (s6, rest) = rest.split_at(step);
            let (s7, rest) = rest.split_at(step);
            let (s8, rest) = rest.split_at(step);
            let (s9, rest) = rest.split_at(step);
            let (s10, rest) = rest.split_at(step);
            let (s11, rest) = rest.split_at(step);
            let (s12, rest) = rest.split_at(step);
            let (s13, rest) = rest.split_at(step);
            let (s14, s15) = rest.split_at(step);
            let s15 = &s15[..step];
            let out_step = 16 * pair;
            let mut off = 0usize;
            for ob in out_buf[..m * pair].chunks_exact_mut(out_step) {
                let end = off + pair;
                if end <= step {
                    let x = [
                        load_pair(simd, &s0[off..end]),
                        load_pair(simd, &s1[off..end]),
                        load_pair(simd, &s2[off..end]),
                        load_pair(simd, &s3[off..end]),
                        load_pair(simd, &s4[off..end]),
                        load_pair(simd, &s5[off..end]),
                        load_pair(simd, &s6[off..end]),
                        load_pair(simd, &s7[off..end]),
                        load_pair(simd, &s8[off..end]),
                        load_pair(simd, &s9[off..end]),
                        load_pair(simd, &s10[off..end]),
                        load_pair(simd, &s11[off..end]),
                        load_pair(simd, &s12[off..end]),
                        load_pair(simd, &s13[off..end]),
                        load_pair(simd, &s14[off..end]),
                        load_pair(simd, &s15[off..end]),
                    ];
                    let y = crate::kernels::codelets::radix16_butterfly_fwd_symbolic::<S, F, V>(
                        simd, x,
                    );
                    for (yi, dst) in y.into_iter().zip(ob.chunks_exact_mut(pair)) {
                        store_pair::<S, F, V>(yi, dst);
                    }
                }
                off = end;
            }
        },
    );
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(never)]
fn vert_r8_stage<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_buf: &[F],
    out_buf: &mut [F],
    m: usize,
    width: usize,
    w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = V::LANES;
            let pair = lanes << 1;
            let oct_len = (m >> 3) * pair;
            let blk_in = width * pair;
            let blk_out = 8 * blk_in;

            let (q0, rest) = in_buf[..m * pair].split_at(oct_len);
            let (q1, rest) = rest.split_at(oct_len);
            let (q2, rest) = rest.split_at(oct_len);
            let (q3, rest) = rest.split_at(oct_len);
            let (q4, rest) = rest.split_at(oct_len);
            let (q5, rest) = rest.split_at(oct_len);
            let (q6, q7) = rest.split_at(oct_len);
            let w_slice = &w[..width * 14];

            for ((((((((b0, b1), b2), b3), b4), b5), b6), b7), ob) in q0
                .chunks_exact(blk_in)
                .zip(q1.chunks_exact(blk_in))
                .zip(q2.chunks_exact(blk_in))
                .zip(q3.chunks_exact(blk_in))
                .zip(q4.chunks_exact(blk_in))
                .zip(q5.chunks_exact(blk_in))
                .zip(q6.chunks_exact(blk_in))
                .zip(q7.chunks_exact(blk_in))
                .zip(out_buf[..m * pair].chunks_exact_mut(blk_out))
            {
                let Some((o0, rest)) = ob.split_at_mut_checked(blk_in) else {
                    break;
                };
                let Some((o1, rest)) = rest.split_at_mut_checked(blk_in) else {
                    break;
                };
                let Some((o2, rest)) = rest.split_at_mut_checked(blk_in) else {
                    break;
                };
                let Some((o3, rest)) = rest.split_at_mut_checked(blk_in) else {
                    break;
                };
                let Some((o4, rest)) = rest.split_at_mut_checked(blk_in) else {
                    break;
                };
                let Some((o5, rest)) = rest.split_at_mut_checked(blk_in) else {
                    break;
                };
                let Some((o6, o7)) = rest.split_at_mut_checked(blk_in) else {
                    break;
                };

                let mut b0_it = b0.chunks_exact(pair);
                let mut b1_it = b1.chunks_exact(pair);
                let mut b2_it = b2.chunks_exact(pair);
                let mut b3_it = b3.chunks_exact(pair);
                let mut b4_it = b4.chunks_exact(pair);
                let mut b5_it = b5.chunks_exact(pair);
                let mut b6_it = b6.chunks_exact(pair);
                let mut b7_it = b7.chunks_exact(pair);
                let mut o0_it = o0.chunks_exact_mut(pair);
                let mut o1_it = o1.chunks_exact_mut(pair);
                let mut o2_it = o2.chunks_exact_mut(pair);
                let mut o3_it = o3.chunks_exact_mut(pair);
                let mut o4_it = o4.chunks_exact_mut(pair);
                let mut o5_it = o5.chunks_exact_mut(pair);
                let mut o6_it = o6.chunks_exact_mut(pair);
                let mut o7_it = o7.chunks_exact_mut(pair);
                for wb in w_slice.chunks_exact(14) {
                    let (
                        Some(c0),
                        Some(c1),
                        Some(c2),
                        Some(c3),
                        Some(c4),
                        Some(c5),
                        Some(c6),
                        Some(c7),
                        Some(d0),
                        Some(d1),
                        Some(d2),
                        Some(d3),
                        Some(d4),
                        Some(d5),
                        Some(d6),
                        Some(d7),
                    ) = (
                        b0_it.next(),
                        b1_it.next(),
                        b2_it.next(),
                        b3_it.next(),
                        b4_it.next(),
                        b5_it.next(),
                        b6_it.next(),
                        b7_it.next(),
                        o0_it.next(),
                        o1_it.next(),
                        o2_it.next(),
                        o3_it.next(),
                        o4_it.next(),
                        o5_it.next(),
                        o6_it.next(),
                        o7_it.next(),
                    )
                    else {
                        break;
                    };
                    let x = [
                        load_pair(simd, c0),
                        cmul_pair(simd, c1, wb[0], wb[1]),
                        cmul_pair(simd, c2, wb[2], wb[3]),
                        cmul_pair(simd, c3, wb[4], wb[5]),
                        cmul_pair(simd, c4, wb[6], wb[7]),
                        cmul_pair(simd, c5, wb[8], wb[9]),
                        cmul_pair(simd, c6, wb[10], wb[11]),
                        cmul_pair(simd, c7, wb[12], wb[13]),
                    ];
                    let y =
                        crate::kernels::codelets::radix8_butterfly_fwd_symbolic::<S, F, V>(simd, x);
                    store_pair::<S, F, V>(y[0], d0);
                    store_pair::<S, F, V>(y[1], d1);
                    store_pair::<S, F, V>(y[2], d2);
                    store_pair::<S, F, V>(y[3], d3);
                    store_pair::<S, F, V>(y[4], d4);
                    store_pair::<S, F, V>(y[5], d5);
                    store_pair::<S, F, V>(y[6], d6);
                    store_pair::<S, F, V>(y[7], d7);
                }
            }
        },
    );
}

#[cfg_attr(target_arch = "x86_64", inline(always))]
#[cfg_attr(not(target_arch = "x86_64"), inline(never))]
fn vert_r4_stage<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_buf: &[F],
    out_buf: &mut [F],
    m: usize,
    width: usize,
    w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = V::LANES;
            let pair = lanes << 1;
            let q_len = (m >> 2) * pair;
            let blk_in = width * pair;
            let blk_out = 4 * blk_in;

            let total = m * pair;
            if in_buf.len() < total
                || out_buf.len() < total
                || w.len() < width * 6
                || q_len * 4 != total
                || blk_in * 4 != blk_out
            {
                return;
            }
            let in_s = &in_buf[..total];
            let out_s = &mut out_buf[..total];
            let w_slice = &w[..width * 6];

            for (blk, ob) in out_s.chunks_exact_mut(blk_out).enumerate() {
                let in_base = blk * blk_in;
                let Some((ob0, rest)) = ob.split_at_mut_checked(blk_in) else {
                    break;
                };
                let Some((ob1, rest)) = rest.split_at_mut_checked(blk_in) else {
                    break;
                };
                let Some((ob2, ob3)) = rest.split_at_mut_checked(blk_in) else {
                    break;
                };
                for (j, wb) in w_slice.chunks_exact(6).enumerate() {
                    let off = j * pair;
                    let i0 = in_base + off;
                    let (Some(s0), Some(s1), Some(s2), Some(s3)) = (
                        in_s.get(i0..i0 + pair),
                        in_s.get(i0 + q_len..i0 + q_len + pair),
                        in_s.get(i0 + 2 * q_len..i0 + 2 * q_len + pair),
                        in_s.get(i0 + 3 * q_len..i0 + 3 * q_len + pair),
                    ) else {
                        break;
                    };
                    let (Some(d0), Some(d1), Some(d2), Some(d3)) = (
                        ob0.get_mut(off..off + pair),
                        ob1.get_mut(off..off + pair),
                        ob2.get_mut(off..off + pair),
                        ob3.get_mut(off..off + pair),
                    ) else {
                        break;
                    };
                    let (r0, i0_v) = load_pair::<S, F, V>(simd, s0);
                    let (t1_r, t1_i) = cmul_pair::<S, F, V>(simd, s1, wb[0], wb[1]);
                    let (t2_r, t2_i) = cmul_pair::<S, F, V>(simd, s2, wb[2], wb[3]);
                    let (t3_r, t3_i) = cmul_pair::<S, F, V>(simd, s3, wb[4], wb[5]);

                    let s0_r = r0 + t2_r;
                    let s0_i = i0_v + t2_i;
                    let s1_r = r0 - t2_r;
                    let s1_i = i0_v - t2_i;
                    let s2_r = t1_r + t3_r;
                    let s2_i = t1_i + t3_i;
                    let s3_r = t1_r - t3_r;
                    let s3_i = t1_i - t3_i;

                    store_pair::<S, F, V>((s0_r + s2_r, s0_i + s2_i), d0);
                    store_pair::<S, F, V>((s1_r + s3_i, s1_i - s3_r), d1);
                    store_pair::<S, F, V>((s0_r - s2_r, s0_i - s2_i), d2);
                    store_pair::<S, F, V>((s1_r - s3_i, s1_i + s3_r), d3);
                }
            }
        },
    );
}

/// Run L1-resident vertical Stockham FFT starting from `buf_a` (`m * 2 * LANES` scalars).
/// Returns `true` if final output is in `buf_a`, `false` if in `buf_b`.
#[inline(never)]
fn run_vert_fft<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    stages: &[VertStage],
    w: &[F],
    w_strides: &[usize],
    buf_a: &mut [F],
    buf_b: &mut [F],
    m: usize,
) -> bool {
    simd.vectorize(
        #[inline(always)]
        || {
            let Some(&first) = stages.first() else {
                return true;
            };
            let mut width = match first {
                #[cfg(not(target_arch = "x86_64"))]
                VertStage::Radix16First => {
                    vert_r16_first::<S, F, V>(simd, buf_a, buf_b, m);
                    16
                }
                #[cfg(target_arch = "x86_64")]
                VertStage::Radix16First => {
                    vert_r4_first::<S, F, V>(simd, buf_a, buf_b, m);
                    4
                }
                VertStage::Radix4First => {
                    vert_r4_first::<S, F, V>(simd, buf_a, buf_b, m);
                    4
                }
                _ => {
                    vert_r8_first::<S, F, V>(simd, buf_a, buf_b, m);
                    8
                }
            };
            let mut in_a = false;
            let mut w_off = 0usize;
            for (&stage, &stride) in stages.iter().zip(w_strides.iter()).skip(1) {
                let Some(w_slice) = w.get(w_off..) else {
                    break;
                };
                match stage {
                    #[cfg(not(target_arch = "x86_64"))]
                    VertStage::Radix8 => {
                        if in_a {
                            vert_r8_stage::<S, F, V>(simd, buf_a, buf_b, m, width, w_slice);
                        } else {
                            vert_r8_stage::<S, F, V>(simd, buf_b, buf_a, m, width, w_slice);
                        }
                        width <<= 3;
                    }
                    #[cfg(target_arch = "x86_64")]
                    VertStage::Radix8 => {}
                    VertStage::Radix4 => {
                        if in_a {
                            vert_r4_stage::<S, F, V>(simd, buf_a, buf_b, m, width, w_slice);
                        } else {
                            vert_r4_stage::<S, F, V>(simd, buf_b, buf_a, m, width, w_slice);
                        }
                        width <<= 2;
                    }
                    _ => {}
                }
                w_off = w_off.saturating_add(stride);
                in_a = !in_a;
            }
            in_a
        },
    )
}

/// Zero-copy vertical Stockham FFT: reads the first stage directly from `src` (`bailey_buf`)
/// and uses stage-count parity so the final output ALWAYS lands in `dst_final`.
#[inline(never)]
fn run_vert_fft_from_slice<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    stages: &[VertStage],
    w: &[F],
    w_strides: &[usize],
    src: &[F],
    dst_final: &mut [F],
    scratch: &mut [F],
    m: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let Some(&first) = stages.first() else {
                return;
            };
            let mut in_final = (stages.len() & 1) == 1;
            let mut width = match first {
                #[cfg(not(target_arch = "x86_64"))]
                VertStage::Radix16First => {
                    if in_final {
                        vert_r16_first::<S, F, V>(simd, src, dst_final, m);
                    } else {
                        vert_r16_first::<S, F, V>(simd, src, scratch, m);
                    }
                    16
                }
                #[cfg(target_arch = "x86_64")]
                VertStage::Radix16First => {
                    if in_final {
                        vert_r4_first::<S, F, V>(simd, src, dst_final, m);
                    } else {
                        vert_r4_first::<S, F, V>(simd, src, scratch, m);
                    }
                    4
                }
                VertStage::Radix4First => {
                    if in_final {
                        vert_r4_first::<S, F, V>(simd, src, dst_final, m);
                    } else {
                        vert_r4_first::<S, F, V>(simd, src, scratch, m);
                    }
                    4
                }
                _ => {
                    if in_final {
                        vert_r8_first::<S, F, V>(simd, src, dst_final, m);
                    } else {
                        vert_r8_first::<S, F, V>(simd, src, scratch, m);
                    }
                    8
                }
            };
            let mut w_off = 0usize;
            for (&stage, &stride) in stages.iter().zip(w_strides.iter()).skip(1) {
                let Some(w_slice) = w.get(w_off..) else {
                    break;
                };
                match stage {
                    #[cfg(not(target_arch = "x86_64"))]
                    VertStage::Radix8 => {
                        if in_final {
                            vert_r8_stage::<S, F, V>(simd, dst_final, scratch, m, width, w_slice);
                        } else {
                            vert_r8_stage::<S, F, V>(simd, scratch, dst_final, m, width, w_slice);
                        }
                        width <<= 3;
                    }
                    #[cfg(target_arch = "x86_64")]
                    VertStage::Radix8 => {}
                    VertStage::Radix4 => {
                        if in_final {
                            vert_r4_stage::<S, F, V>(simd, dst_final, scratch, m, width, w_slice);
                        } else {
                            vert_r4_stage::<S, F, V>(simd, scratch, dst_final, m, width, w_slice);
                        }
                        width <<= 2;
                    }
                    _ => {}
                }
                w_off = w_off.saturating_add(stride);
                in_final = !in_final;
            }
        },
    )
}

/// Apply Bailey twiddles `W_N^(k1 * (n2 + l))`, micro-transpose `W x W` tiles,
/// and scatter into `bailey_buf`.
#[inline(never)]
fn twiddle_transpose_scatter<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    col_out: &[F],
    tw_hi_blk: &[F],
    tw_lo_blk: &[F],
    tw_lo_bits: usize,
    bailey_buf: &mut [F],
    row_group_stride: usize,
    r_blks: usize,
    n2: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = V::LANES;
            let pair = lanes << 1;
            let lo_mask = (1usize << tw_lo_bits) - 1;
            let mut tr = [V::splat(simd, F::ZERO); 8];
            let mut ti = [V::splat(simd, F::ZERO); 8];

            if lanes > 8 {
                return;
            }
            for k1_blk in 0..r_blks {
                let k1_base = k1_blk * lanes;
                let k_hi = k1_base >> tw_lo_bits;
                let k_lo_base = k1_base & lo_mask;
                let Some(whi_s) = tw_hi_blk.get(k_hi * pair..(k_hi + 1) * pair) else {
                    break;
                };
                let (whi_r, whi_i) = load_pair::<S, F, V>(simd, whi_s);

                let tile_off = k1_base * pair;
                let Some(tile_src) = col_out.get(tile_off..tile_off + lanes * pair) else {
                    break;
                };
                let Some(tile_tw_lo) = tw_lo_blk.get(k_lo_base * pair..(k_lo_base + lanes) * pair)
                else {
                    break;
                };
                for (l, (c_pair, wlo_pair)) in tile_src
                    .chunks_exact(pair)
                    .zip(tile_tw_lo.chunks_exact(pair))
                    .enumerate()
                    .take(8)
                {
                    let (cr, ci) = load_pair::<S, F, V>(simd, c_pair);
                    let (wlo_r, wlo_i) = load_pair::<S, F, V>(simd, wlo_pair);
                    // W = W_hi * W_lo (single complex product, <= 1 ULP, zero recurrence drift)
                    let wr = whi_i.nmadd(wlo_i, whi_r * wlo_r);
                    let wi = whi_i.madd(wlo_r, whi_r * wlo_i);
                    tr[l] = ci.nmadd(wi, cr * wr);
                    ti[l] = ci.madd(wr, cr * wi);
                }
                V::transpose_square(simd, &mut tr[..lanes]);
                V::transpose_square(simd, &mut ti[..lanes]);

                let dst_base = k1_blk * row_group_stride + n2 * pair;
                let Some(dst_tile) = bailey_buf.get_mut(dst_base..dst_base + lanes * pair) else {
                    break;
                };
                for (l, dst) in dst_tile.chunks_exact_mut(pair).enumerate().take(8) {
                    store_pair::<S, F, V>((tr[l], ti[l]), dst);
                }
            }
        },
    )
}

#[inline(always)]
fn load_complex_checked<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    idx: usize,
) -> Option<(V, V)> {
    let lanes = V::LANES;
    match input {
        ComplexIn::SoA(re, im) => {
            let r_s = re.get(idx..idx + lanes)?;
            let i_s = im.get(idx..idx + lanes)?;
            let a = V::load_slice(simd, r_s);
            let b = V::load_slice(simd, i_s);
            Some(if IS_FORWARD { (a, b) } else { (b, a) })
        }
        ComplexIn::AoS(s) => {
            let sl = s.get(idx..idx + lanes)?;
            Some(V::load_aos_slice::<IS_FORWARD>(simd, sl))
        }
        ComplexIn::Interleaved(s) => {
            let base = idx * 2;
            let sl = s.get(base..base + lanes * 2)?;
            Some(V::load_interleaved_slice::<IS_FORWARD>(simd, sl))
        }
    }
}

#[inline(always)]
fn store_complex_checked<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    output: &mut ComplexOut<'_, F>,
    idx: usize,
    r: V,
    i: V,
) -> bool {
    let lanes = V::LANES;
    match output {
        ComplexOut::SoA(re, im) => {
            let (Some(r_s), Some(i_s)) =
                (re.get_mut(idx..idx + lanes), im.get_mut(idx..idx + lanes))
            else {
                return false;
            };
            if IS_FORWARD {
                r.store_slice_at(r_s);
                i.store_slice_at(i_s);
            } else {
                i.store_slice_at(r_s);
                r.store_slice_at(i_s);
            }
            true
        }
        ComplexOut::AoS(s) => {
            let Some(sl) = s.get_mut(idx..idx + lanes) else {
                return false;
            };
            r.store_aos_slice::<IS_FORWARD>(i, sl);
            true
        }
        ComplexOut::Interleaved(s) => {
            let base = idx * 2;
            let Some(sl) = s.get_mut(base..base + lanes * 2) else {
                return false;
            };
            r.store_interleaved_slice::<IS_FORWARD>(i, sl);
            true
        }
    }
}

/// Execute Bailey's 4-Step Batched AoSoA CFFT (`N = R * C`, 2 full-array memory passes).
#[inline(never)]
pub(crate) fn execute_bailey_cfft<const IS_FORWARD: bool, S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    state: &mut BaileyState<F>,
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = V::LANES;
            let pair = lanes << 1;
            let r = 1usize << state.r_order;
            let c = 1usize << state.c_order;
            let max_rc = r.max(c);
            let buf_len = max_rc * pair;
            let r_len = r * pair;
            let c_len = c * pair;
            let c_blks = c / lanes;
            let r_blks = r / lanes;
            let row_group_stride = state.row_group_stride;
            let tw_lo_bits = state.tw_lo_bits;
            let tw_hi_blk_len = (r >> tw_lo_bits) * pair;
            let tw_lo_blk_len = (1usize << tw_lo_bits) * pair;

            if r_len > buf_len || c_len > buf_len {
                return;
            }

            let pair_blocks = (lanes * 2 * F::BYTE_SIZE) < 64;

            if pair_blocks || state.batch_256 == 2 {
                let Some((l1_a0, rest)) = state.l1_scratch.split_at_mut_checked(buf_len) else {
                    return;
                };
                let Some((l1_a1, l1_b)) = rest.split_at_mut_checked(buf_len) else {
                    return;
                };
                let Some(l1_b) = l1_b.get_mut(..buf_len) else {
                    return;
                };

                // Pass 1 (128-bit paired)
                if (c_blks & 1) == 0 {
                    let mut n2_blk = 0usize;
                    while n2_blk < c_blks {
                        let n2_0 = n2_blk * lanes;
                        let n2_1 = n2_0 + lanes;

                        if let (Some(a0_r), Some(a1_r)) =
                            (l1_a0.get_mut(..r_len), l1_a1.get_mut(..r_len))
                        {
                            for (n1, (dst0, dst1)) in a0_r
                                .chunks_exact_mut(pair)
                                .zip(a1_r.chunks_exact_mut(pair))
                                .enumerate()
                            {
                                let base = n1 * c;
                                let (Some(v0), Some(v1)) = (
                                    load_complex_checked::<IS_FORWARD, S, F, V>(
                                        simd,
                                        input,
                                        base + n2_0,
                                    ),
                                    load_complex_checked::<IS_FORWARD, S, F, V>(
                                        simd,
                                        input,
                                        base + n2_1,
                                    ),
                                ) else {
                                    break;
                                };
                                store_pair::<S, F, V>(v0, dst0);
                                store_pair::<S, F, V>(v1, dst1);
                            }
                        }

                        let res0_in_a = run_vert_fft::<S, F, V>(
                            simd,
                            &state.r_stages,
                            &state.r_w,
                            &state.r_w_strides,
                            l1_a0,
                            l1_b,
                            r,
                        );
                        let col0_opt = if res0_in_a {
                            l1_a0.get(..r_len)
                        } else {
                            l1_b.get(..r_len)
                        };
                        let (Some(col0), Some(whi0), Some(wlo0)) = (
                            col0_opt,
                            state
                                .bailey_w_hi
                                .get(n2_blk * tw_hi_blk_len..(n2_blk + 1) * tw_hi_blk_len),
                            state
                                .bailey_w_lo
                                .get(n2_blk * tw_lo_blk_len..(n2_blk + 1) * tw_lo_blk_len),
                        ) else {
                            break;
                        };
                        twiddle_transpose_scatter::<S, F, V>(
                            simd,
                            col0,
                            whi0,
                            wlo0,
                            tw_lo_bits,
                            &mut state.bailey_buf,
                            row_group_stride,
                            r_blks,
                            n2_0,
                        );

                        let blk1 = n2_blk + 1;
                        let res1_in_a = run_vert_fft::<S, F, V>(
                            simd,
                            &state.r_stages,
                            &state.r_w,
                            &state.r_w_strides,
                            l1_a1,
                            l1_b,
                            r,
                        );
                        let col1_opt = if res1_in_a {
                            l1_a1.get(..r_len)
                        } else {
                            l1_b.get(..r_len)
                        };
                        let (Some(col1), Some(whi1), Some(wlo1)) = (
                            col1_opt,
                            state
                                .bailey_w_hi
                                .get(blk1 * tw_hi_blk_len..(blk1 + 1) * tw_hi_blk_len),
                            state
                                .bailey_w_lo
                                .get(blk1 * tw_lo_blk_len..(blk1 + 1) * tw_lo_blk_len),
                        ) else {
                            break;
                        };
                        twiddle_transpose_scatter::<S, F, V>(
                            simd,
                            col1,
                            whi1,
                            wlo1,
                            tw_lo_bits,
                            &mut state.bailey_buf,
                            row_group_stride,
                            r_blks,
                            n2_1,
                        );

                        n2_blk += 2;
                    }
                } else {
                    for n2_blk in 0..c_blks {
                        let n2 = n2_blk * lanes;
                        if let Some(a0_r) = l1_a0.get_mut(..r_len) {
                            for (n1, dst) in a0_r.chunks_exact_mut(pair).enumerate() {
                                let Some(v) = load_complex_checked::<IS_FORWARD, S, F, V>(
                                    simd,
                                    input,
                                    n1 * c + n2,
                                ) else {
                                    break;
                                };
                                store_pair::<S, F, V>(v, dst);
                            }
                        }

                        let res_in_a = run_vert_fft::<S, F, V>(
                            simd,
                            &state.r_stages,
                            &state.r_w,
                            &state.r_w_strides,
                            l1_a0,
                            l1_b,
                            r,
                        );
                        let col_opt = if res_in_a {
                            l1_a0.get(..r_len)
                        } else {
                            l1_b.get(..r_len)
                        };
                        let (Some(col_out), Some(whi), Some(wlo)) = (
                            col_opt,
                            state
                                .bailey_w_hi
                                .get(n2_blk * tw_hi_blk_len..(n2_blk + 1) * tw_hi_blk_len),
                            state
                                .bailey_w_lo
                                .get(n2_blk * tw_lo_blk_len..(n2_blk + 1) * tw_lo_blk_len),
                        ) else {
                            break;
                        };
                        twiddle_transpose_scatter::<S, F, V>(
                            simd,
                            col_out,
                            whi,
                            wlo,
                            tw_lo_bits,
                            &mut state.bailey_buf,
                            row_group_stride,
                            r_blks,
                            n2,
                        );
                    }
                }

                // Pass 2 (128-bit paired)
                if (r_blks & 1) == 0 {
                    let mut k1_blk = 0usize;
                    while k1_blk < r_blks {
                        let k1_0 = k1_blk * lanes;
                        let k1_1 = k1_0 + lanes;
                        let src_off0 = k1_blk * row_group_stride;
                        let src_off1 = (k1_blk + 1) * row_group_stride;

                        let (Some(row0), Some(row1)) = (
                            state.bailey_buf.get(src_off0..src_off0 + c_len),
                            state.bailey_buf.get(src_off1..src_off1 + c_len),
                        ) else {
                            break;
                        };
                        run_vert_fft_from_slice::<S, F, V>(
                            simd,
                            &state.c_stages,
                            &state.c_w,
                            &state.c_w_strides,
                            row0,
                            l1_a0,
                            l1_b,
                            c,
                        );
                        run_vert_fft_from_slice::<S, F, V>(
                            simd,
                            &state.c_stages,
                            &state.c_w,
                            &state.c_w_strides,
                            row1,
                            l1_a1,
                            l1_b,
                            c,
                        );

                        if let (Some(a0_c), Some(a1_c)) = (l1_a0.get(..c_len), l1_a1.get(..c_len)) {
                            for (k2, (src0, src1)) in a0_c
                                .chunks_exact(pair)
                                .zip(a1_c.chunks_exact(pair))
                                .enumerate()
                            {
                                let base = k2 * r;
                                let (vr0, vi0) = load_pair::<S, F, V>(simd, src0);
                                let (vr1, vi1) = load_pair::<S, F, V>(simd, src1);
                                if !store_complex_checked::<IS_FORWARD, S, F, V>(
                                    output,
                                    base + k1_0,
                                    vr0,
                                    vi0,
                                ) || !store_complex_checked::<IS_FORWARD, S, F, V>(
                                    output,
                                    base + k1_1,
                                    vr1,
                                    vi1,
                                ) {
                                    break;
                                }
                            }
                        }

                        k1_blk += 2;
                    }
                } else {
                    for k1_blk in 0..r_blks {
                        let k1 = k1_blk * lanes;
                        let src_off = k1_blk * row_group_stride;
                        let Some(row) = state.bailey_buf.get(src_off..src_off + c_len) else {
                            break;
                        };
                        run_vert_fft_from_slice::<S, F, V>(
                            simd,
                            &state.c_stages,
                            &state.c_w,
                            &state.c_w_strides,
                            row,
                            l1_a0,
                            l1_b,
                            c,
                        );

                        if let Some(a0_c) = l1_a0.get(..c_len) {
                            for (k2, src) in a0_c.chunks_exact(pair).enumerate() {
                                let (vr, vi) = load_pair::<S, F, V>(simd, src);
                                if !store_complex_checked::<IS_FORWARD, S, F, V>(
                                    output,
                                    k2 * r + k1,
                                    vr,
                                    vi,
                                ) {
                                    break;
                                }
                            }
                        }
                    }
                }
            } else if state.batch_256 == 1 {
                let Some((l1_a0, l1_b)) = state.l1_scratch.split_at_mut_checked(buf_len) else {
                    return;
                };
                let Some(l1_b) = l1_b.get_mut(..buf_len) else {
                    return;
                };

                // Pass 1 (256-bit L1d-resident B = 1)
                for n2_blk in 0..c_blks {
                    let n2 = n2_blk * lanes;
                    if let Some(a0_r) = l1_a0.get_mut(..r_len) {
                        for (n1, dst) in a0_r.chunks_exact_mut(pair).enumerate() {
                            let Some(v) = load_complex_checked::<IS_FORWARD, S, F, V>(
                                simd,
                                input,
                                n1 * c + n2,
                            ) else {
                                break;
                            };
                            store_pair::<S, F, V>(v, dst);
                        }
                    }
                    let res_in_a = run_vert_fft::<S, F, V>(
                        simd,
                        &state.r_stages,
                        &state.r_w,
                        &state.r_w_strides,
                        l1_a0,
                        l1_b,
                        r,
                    );
                    let col_opt = if res_in_a {
                        l1_a0.get(..r_len)
                    } else {
                        l1_b.get(..r_len)
                    };
                    let (Some(col_out), Some(whi), Some(wlo)) = (
                        col_opt,
                        state
                            .bailey_w_hi
                            .get(n2_blk * tw_hi_blk_len..(n2_blk + 1) * tw_hi_blk_len),
                        state
                            .bailey_w_lo
                            .get(n2_blk * tw_lo_blk_len..(n2_blk + 1) * tw_lo_blk_len),
                    ) else {
                        break;
                    };
                    twiddle_transpose_scatter::<S, F, V>(
                        simd,
                        col_out,
                        whi,
                        wlo,
                        tw_lo_bits,
                        &mut state.bailey_buf,
                        row_group_stride,
                        r_blks,
                        n2,
                    );
                }

                // Pass 2 (256-bit L1d-resident B = 1)
                for k1_blk in 0..r_blks {
                    let k1 = k1_blk * lanes;
                    let src_off = k1_blk * row_group_stride;
                    let Some(row) = state.bailey_buf.get(src_off..src_off + c_len) else {
                        break;
                    };
                    run_vert_fft_from_slice::<S, F, V>(
                        simd,
                        &state.c_stages,
                        &state.c_w,
                        &state.c_w_strides,
                        row,
                        l1_a0,
                        l1_b,
                        c,
                    );
                    if let Some(a0_c) = l1_a0.get(..c_len) {
                        for (k2, src) in a0_c.chunks_exact(pair).enumerate() {
                            let (vr, vi) = load_pair::<S, F, V>(simd, src);
                            if !store_complex_checked::<IS_FORWARD, S, F, V>(
                                output,
                                k2 * r + k1,
                                vr,
                                vi,
                            ) {
                                break;
                            }
                        }
                    }
                }
            } else {
                let Some((l1_a0, rest)) = state.l1_scratch.split_at_mut_checked(buf_len) else {
                    return;
                };
                let Some((l1_a1, rest)) = rest.split_at_mut_checked(buf_len) else {
                    return;
                };
                let Some((l1_a2, rest)) = rest.split_at_mut_checked(buf_len) else {
                    return;
                };
                let Some((l1_a3, l1_b)) = rest.split_at_mut_checked(buf_len) else {
                    return;
                };
                let Some(l1_b) = l1_b.get_mut(..buf_len) else {
                    return;
                };

                // Pass 1 (256-bit batched B = 4 gather)
                if (c_blks & 3) == 0 {
                    let mut n2_blk = 0usize;
                    while n2_blk < c_blks {
                        let n2_0 = n2_blk * lanes;
                        let n2_1 = n2_0 + lanes;
                        let n2_2 = n2_0 + 2 * lanes;
                        let n2_3 = n2_0 + 3 * lanes;

                        if let (Some(a0_r), Some(a1_r), Some(a2_r), Some(a3_r)) = (
                            l1_a0.get_mut(..r_len),
                            l1_a1.get_mut(..r_len),
                            l1_a2.get_mut(..r_len),
                            l1_a3.get_mut(..r_len),
                        ) {
                            for (n1, (((dst0, dst1), dst2), dst3)) in a0_r
                                .chunks_exact_mut(pair)
                                .zip(a1_r.chunks_exact_mut(pair))
                                .zip(a2_r.chunks_exact_mut(pair))
                                .zip(a3_r.chunks_exact_mut(pair))
                                .enumerate()
                            {
                                let base = n1 * c;
                                let (Some(v0), Some(v1), Some(v2), Some(v3)) = (
                                    load_complex_checked::<IS_FORWARD, S, F, V>(
                                        simd,
                                        input,
                                        base + n2_0,
                                    ),
                                    load_complex_checked::<IS_FORWARD, S, F, V>(
                                        simd,
                                        input,
                                        base + n2_1,
                                    ),
                                    load_complex_checked::<IS_FORWARD, S, F, V>(
                                        simd,
                                        input,
                                        base + n2_2,
                                    ),
                                    load_complex_checked::<IS_FORWARD, S, F, V>(
                                        simd,
                                        input,
                                        base + n2_3,
                                    ),
                                ) else {
                                    break;
                                };
                                store_pair::<S, F, V>(v0, dst0);
                                store_pair::<S, F, V>(v1, dst1);
                                store_pair::<S, F, V>(v2, dst2);
                                store_pair::<S, F, V>(v3, dst3);
                            }
                        }

                        let bufs: [&mut [F]; 4] = [l1_a0, l1_a1, l1_a2, l1_a3];
                        for (bi, l1_ai) in bufs.into_iter().enumerate() {
                            let blk = n2_blk + bi;
                            let n2 = blk * lanes;
                            let res_in_a = run_vert_fft::<S, F, V>(
                                simd,
                                &state.r_stages,
                                &state.r_w,
                                &state.r_w_strides,
                                l1_ai,
                                l1_b,
                                r,
                            );
                            let col_opt = if res_in_a {
                                l1_ai.get(..r_len)
                            } else {
                                l1_b.get(..r_len)
                            };
                            let (Some(col), Some(whi), Some(wlo)) = (
                                col_opt,
                                state
                                    .bailey_w_hi
                                    .get(blk * tw_hi_blk_len..(blk + 1) * tw_hi_blk_len),
                                state
                                    .bailey_w_lo
                                    .get(blk * tw_lo_blk_len..(blk + 1) * tw_lo_blk_len),
                            ) else {
                                break;
                            };
                            twiddle_transpose_scatter::<S, F, V>(
                                simd,
                                col,
                                whi,
                                wlo,
                                tw_lo_bits,
                                &mut state.bailey_buf,
                                row_group_stride,
                                r_blks,
                                n2,
                            );
                        }

                        n2_blk += 4;
                    }
                } else {
                    for n2_blk in 0..c_blks {
                        let n2 = n2_blk * lanes;
                        if let Some(a0_r) = l1_a0.get_mut(..r_len) {
                            for (n1, dst) in a0_r.chunks_exact_mut(pair).enumerate() {
                                let Some(v) = load_complex_checked::<IS_FORWARD, S, F, V>(
                                    simd,
                                    input,
                                    n1 * c + n2,
                                ) else {
                                    break;
                                };
                                store_pair::<S, F, V>(v, dst);
                            }
                        }

                        let res_in_a = run_vert_fft::<S, F, V>(
                            simd,
                            &state.r_stages,
                            &state.r_w,
                            &state.r_w_strides,
                            l1_a0,
                            l1_b,
                            r,
                        );
                        let col_opt = if res_in_a {
                            l1_a0.get(..r_len)
                        } else {
                            l1_b.get(..r_len)
                        };
                        let (Some(col_out), Some(whi), Some(wlo)) = (
                            col_opt,
                            state
                                .bailey_w_hi
                                .get(n2_blk * tw_hi_blk_len..(n2_blk + 1) * tw_hi_blk_len),
                            state
                                .bailey_w_lo
                                .get(n2_blk * tw_lo_blk_len..(n2_blk + 1) * tw_lo_blk_len),
                        ) else {
                            break;
                        };
                        twiddle_transpose_scatter::<S, F, V>(
                            simd,
                            col_out,
                            whi,
                            wlo,
                            tw_lo_bits,
                            &mut state.bailey_buf,
                            row_group_stride,
                            r_blks,
                            n2,
                        );
                    }
                }

                // Pass 2 (256-bit batched B = 4 scatter)
                if (r_blks & 3) == 0 {
                    let mut k1_blk = 0usize;
                    while k1_blk < r_blks {
                        let k1_0 = k1_blk * lanes;
                        let k1_1 = k1_0 + lanes;
                        let k1_2 = k1_0 + 2 * lanes;
                        let k1_3 = k1_0 + 3 * lanes;

                        {
                            let bufs: [&mut [F]; 4] = [l1_a0, l1_a1, l1_a2, l1_a3];
                            for (bi, l1_ai) in bufs.into_iter().enumerate() {
                                let src_off = (k1_blk + bi) * row_group_stride;
                                let Some(row) = state.bailey_buf.get(src_off..src_off + c_len)
                                else {
                                    break;
                                };
                                run_vert_fft_from_slice::<S, F, V>(
                                    simd,
                                    &state.c_stages,
                                    &state.c_w,
                                    &state.c_w_strides,
                                    row,
                                    l1_ai,
                                    l1_b,
                                    c,
                                );
                            }
                        }

                        if let (Some(a0_c), Some(a1_c), Some(a2_c), Some(a3_c)) = (
                            l1_a0.get(..c_len),
                            l1_a1.get(..c_len),
                            l1_a2.get(..c_len),
                            l1_a3.get(..c_len),
                        ) {
                            for (k2, (((src0, src1), src2), src3)) in a0_c
                                .chunks_exact(pair)
                                .zip(a1_c.chunks_exact(pair))
                                .zip(a2_c.chunks_exact(pair))
                                .zip(a3_c.chunks_exact(pair))
                                .enumerate()
                            {
                                let base = k2 * r;
                                let (vr0, vi0) = load_pair::<S, F, V>(simd, src0);
                                let (vr1, vi1) = load_pair::<S, F, V>(simd, src1);
                                let (vr2, vi2) = load_pair::<S, F, V>(simd, src2);
                                let (vr3, vi3) = load_pair::<S, F, V>(simd, src3);
                                if !store_complex_checked::<IS_FORWARD, S, F, V>(
                                    output,
                                    base + k1_0,
                                    vr0,
                                    vi0,
                                ) || !store_complex_checked::<IS_FORWARD, S, F, V>(
                                    output,
                                    base + k1_1,
                                    vr1,
                                    vi1,
                                ) || !store_complex_checked::<IS_FORWARD, S, F, V>(
                                    output,
                                    base + k1_2,
                                    vr2,
                                    vi2,
                                ) || !store_complex_checked::<IS_FORWARD, S, F, V>(
                                    output,
                                    base + k1_3,
                                    vr3,
                                    vi3,
                                ) {
                                    break;
                                }
                            }
                        }

                        k1_blk += 4;
                    }
                } else {
                    for k1_blk in 0..r_blks {
                        let k1 = k1_blk * lanes;
                        let src_off = k1_blk * row_group_stride;
                        let Some(row) = state.bailey_buf.get(src_off..src_off + c_len) else {
                            break;
                        };
                        run_vert_fft_from_slice::<S, F, V>(
                            simd,
                            &state.c_stages,
                            &state.c_w,
                            &state.c_w_strides,
                            row,
                            l1_a0,
                            l1_b,
                            c,
                        );

                        if let Some(a0_c) = l1_a0.get(..c_len) {
                            for (k2, src) in a0_c.chunks_exact(pair).enumerate() {
                                let (vr, vi) = load_pair::<S, F, V>(simd, src);
                                if !store_complex_checked::<IS_FORWARD, S, F, V>(
                                    output,
                                    k2 * r + k1,
                                    vr,
                                    vi,
                                ) {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        },
    )
}
