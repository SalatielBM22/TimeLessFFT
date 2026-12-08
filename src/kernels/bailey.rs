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
//! 1. **Pass 1 (Batched Column FFTs + Factored Twiddle + `W x W` Micro-Transpose)**:
//!    Processes `W = V::LANES` adjacent columns (or `2 * W` = full 64 B cache line on
//!    128-bit backends) simultaneously, runs an L1-resident vertical Stockham FFT of size `R`
//!    using the build-time `FFTL.jl` symbolic `R8`/`R16` codelets, multiplies by
//!    $W_N^{k_1 (n_2 + l)} = W_N^{16 k_{1h} (n_2 + l)} \cdot W_N^{k_{1l} (n_2 + l)}$
//!    (8x smaller twiddle table, L1/L2 resident), and scatters register-clean `W x W`
//!    micro-transposed tiles into `bailey_buf` (separating real/imag transpose passes
//!    so AVX2 stays well below 16 YMM registers with zero spills).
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
    Radix8,
    Radix4,
}

fn plan_vert_stages(order: usize) -> Vec<VertStage> {
    let mut stages = Vec::new();
    let mut rem = if order >= 7 && (order % 3) == 1 {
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
    let mut width = if stages[0] == VertStage::Radix16First {
        16
    } else {
        8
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
    let mut width = if stages[0] == VertStage::Radix16First {
        16
    } else {
        8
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
    /// Factored Bailey twiddles: `k1 = lo_size * k1h + k1l` (`lo_size = min(R, 16)`).
    /// `bailey_w_lo` stores `W_N^(k1l * (n2 + l))` packed as `[n2_blk][k1l][2 * lanes]`.
    bailey_w_lo: Vec<F>,
    /// `bailey_w_hi` stores `W_N^((lo_size * k1h) * (n2 + l))` packed as `[n2_blk][k1h][2 * lanes]`.
    bailey_w_hi: Vec<F>,
    /// Low-factor radix (`16` for all `R >= 16`).
    tw_lo_size: usize,
    /// Padded stride (in scalars) per `W`-row group in `bailey_buf` to prevent 4K/L1 set conflicts.
    row_group_stride: usize,
    /// Intermediate transposed buffer of size `(R / lanes) * row_group_stride`.
    bailey_buf: Vec<F>,
    /// L1-resident scratch holding 3 buffers (`l1_a0`, `l1_a1`, `l1_b`), each `2 * max(R, C) * lanes`.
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

        let tw_lo_size = r.min(16);
        let tw_hi_size = r / tw_lo_size;
        let table = SplitTable::new(n, n >> 3, F::IS_F32);
        let c_blks = c / lanes;
        let pair = 2 * lanes;

        let mut bailey_w_lo = vec![F::ZERO; c_blks * tw_lo_size * pair];
        let mut bailey_w_hi = vec![F::ZERO; c_blks * tw_hi_size * pair];
        for n2_blk in 0..c_blks {
            let n2_base = n2_blk * lanes;
            let lo_blk_off = n2_blk * tw_lo_size * pair;
            for k1l in 0..tw_lo_size {
                let row_off = lo_blk_off + k1l * pair;
                for l in 0..lanes {
                    let p = octant_root_pub::<F>(&table, n, k1l * (n2_base + l));
                    bailey_w_lo[row_off + l] = p.c;
                    bailey_w_lo[row_off + lanes + l] = p.s;
                }
            }
            let hi_blk_off = n2_blk * tw_hi_size * pair;
            for k1h in 0..tw_hi_size {
                let row_off = hi_blk_off + k1h * pair;
                let k1_hi_val = k1h * tw_lo_size;
                for l in 0..lanes {
                    let p = octant_root_pub::<F>(&table, n, k1_hi_val * (n2_base + l));
                    bailey_w_hi[row_off + l] = p.c;
                    bailey_w_hi[row_off + lanes + l] = p.s;
                }
            }
        }

        let max_rc = r.max(c);
        let pad = 64 / F::BYTE_SIZE;
        let row_group_stride = c * pair + pad;
        let r_blks = r / lanes;
        Self {
            r_order,
            c_order,
            r_stages,
            r_w,
            r_w_strides,
            c_stages,
            c_w,
            c_w_strides,
            bailey_w_lo,
            bailey_w_hi,
            tw_lo_size,
            row_group_stride,
            bailey_buf: vec![F::ZERO; r_blks * row_group_stride],
            l1_scratch: vec![F::ZERO; 3 * max_rc * pair],
        }
    }
}

#[cfg_attr(target_arch = "aarch64", inline(never))]
#[cfg_attr(
    all(not(target_arch = "aarch64"), not(debug_assertions)),
    inline(always)
)]
fn vert_r8_first<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_buf: &[F],
    out_buf: &mut [F],
    m: usize,
) {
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
        let load = |c: &[F]| -> (V, V) {
            let (rs, is) = c.split_at(lanes);
            (V::load_slice(simd, rs), V::load_slice(simd, is))
        };
        let y = crate::kernels::codelets::radix8_butterfly_fwd_symbolic::<S, F, V>(
            simd,
            [
                load(c0),
                load(c1),
                load(c2),
                load(c3),
                load(c4),
                load(c5),
                load(c6),
                load(c7),
            ],
        );
        for (yi, dst) in y.into_iter().zip(ob.chunks_exact_mut(pair)) {
            let (dr, di) = dst.split_at_mut(lanes);
            yi.0.store_slice_at(dr);
            yi.1.store_slice_at(di);
        }
    }
}

#[cfg_attr(target_arch = "aarch64", inline(never))]
#[cfg_attr(
    all(not(target_arch = "aarch64"), not(debug_assertions)),
    inline(always)
)]
fn vert_r16_first<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_buf: &[F],
    out_buf: &mut [F],
    m: usize,
) {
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
    let srcs = [
        s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15,
    ];
    let out_step = 16 * pair;
    let mut off = 0usize;
    for ob in out_buf[..m * pair].chunks_exact_mut(out_step) {
        let end = off + pair;
        if end <= step {
            let x: [(V, V); 16] = core::array::from_fn(|idx| {
                let (rs, is) = srcs[idx][off..end].split_at(lanes);
                (V::load_slice(simd, rs), V::load_slice(simd, is))
            });
            let y = crate::kernels::codelets::radix16_butterfly_fwd_symbolic::<S, F, V>(simd, x);
            for (yi, dst) in y.into_iter().zip(ob.chunks_exact_mut(pair)) {
                let (dr, di) = dst.split_at_mut(lanes);
                yi.0.store_slice_at(dr);
                yi.1.store_slice_at(di);
            }
        }
        off = end;
    }
}

#[cfg_attr(target_arch = "aarch64", inline(never))]
#[cfg_attr(
    all(not(target_arch = "aarch64"), not(debug_assertions)),
    inline(always)
)]
fn vert_r8_stage<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_buf: &[F],
    out_buf: &mut [F],
    m: usize,
    width: usize,
    w: &[F],
) {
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
        let (o0, rest) = ob.split_at_mut(blk_in);
        let (o1, rest) = rest.split_at_mut(blk_in);
        let (o2, rest) = rest.split_at_mut(blk_in);
        let (o3, rest) = rest.split_at_mut(blk_in);
        let (o4, rest) = rest.split_at_mut(blk_in);
        let (o5, rest) = rest.split_at_mut(blk_in);
        let (o6, o7) = rest.split_at_mut(blk_in);

        let mut off = 0usize;
        for wb in w_slice.chunks_exact(14) {
            let end = off + pair;
            if end <= blk_in {
                let load0 = |b: &[F]| -> (V, V) {
                    let (rs, is) = b[off..end].split_at(lanes);
                    (V::load_slice(simd, rs), V::load_slice(simd, is))
                };
                let cmul = |b: &[F], wr: F, wi: F| -> (V, V) {
                    let (r, i) = load0(b);
                    let wvr = V::splat(simd, wr);
                    let wvi = V::splat(simd, wi);
                    (i.nmadd(wvi, r * wvr), i.madd(wvr, r * wvi))
                };
                let x = [
                    load0(b0),
                    cmul(b1, wb[0], wb[1]),
                    cmul(b2, wb[2], wb[3]),
                    cmul(b3, wb[4], wb[5]),
                    cmul(b4, wb[6], wb[7]),
                    cmul(b5, wb[8], wb[9]),
                    cmul(b6, wb[10], wb[11]),
                    cmul(b7, wb[12], wb[13]),
                ];
                let y = crate::kernels::codelets::radix8_butterfly_fwd_symbolic::<S, F, V>(simd, x);
                let store = |yi: (V, V), o: &mut [F]| {
                    let (dr, di) = o[off..end].split_at_mut(lanes);
                    yi.0.store_slice_at(dr);
                    yi.1.store_slice_at(di);
                };
                store(y[0], o0);
                store(y[1], o1);
                store(y[2], o2);
                store(y[3], o3);
                store(y[4], o4);
                store(y[5], o5);
                store(y[6], o6);
                store(y[7], o7);
            }
            off = end;
        }
    }
}

#[cfg_attr(target_arch = "aarch64", inline(never))]
#[cfg_attr(
    all(not(target_arch = "aarch64"), not(debug_assertions)),
    inline(always)
)]
fn vert_r4_stage<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    in_buf: &[F],
    out_buf: &mut [F],
    m: usize,
    width: usize,
    w: &[F],
) {
    let lanes = V::LANES;
    let pair = lanes << 1;
    let q_len = (m >> 2) * pair;
    let blk_in = width * pair;
    let blk_out = 4 * blk_in;

    let (q0, rest) = in_buf[..m * pair].split_at(q_len);
    let (q1, rest) = rest.split_at(q_len);
    let (q2, q3) = rest.split_at(q_len);
    let w_slice = &w[..width * 6];

    for ((((b0, b1), b2), b3), ob) in q0
        .chunks_exact(blk_in)
        .zip(q1.chunks_exact(blk_in))
        .zip(q2.chunks_exact(blk_in))
        .zip(q3.chunks_exact(blk_in))
        .zip(out_buf[..m * pair].chunks_exact_mut(blk_out))
    {
        let (o0, rest) = ob.split_at_mut(blk_in);
        let (o1, rest) = rest.split_at_mut(blk_in);
        let (o2, o3) = rest.split_at_mut(blk_in);

        for ((((((((c0, c1), c2), c3), d0), d1), d2), d3), wb) in b0
            .chunks_exact(pair)
            .zip(b1.chunks_exact(pair))
            .zip(b2.chunks_exact(pair))
            .zip(b3.chunks_exact(pair))
            .zip(o0.chunks_exact_mut(pair))
            .zip(o1.chunks_exact_mut(pair))
            .zip(o2.chunks_exact_mut(pair))
            .zip(o3.chunks_exact_mut(pair))
            .zip(w_slice.chunks_exact(6))
        {
            let load0 = |c: &[F]| -> (V, V) {
                let (rs, is) = c.split_at(lanes);
                (V::load_slice(simd, rs), V::load_slice(simd, is))
            };
            let cmul = |c: &[F], wr: F, wi: F| -> (V, V) {
                let (r, i) = load0(c);
                let wvr = V::splat(simd, wr);
                let wvi = V::splat(simd, wi);
                (i.nmadd(wvi, r * wvr), i.madd(wvr, r * wvi))
            };
            let (r0, i0) = load0(c0);
            let (t1_r, t1_i) = cmul(c1, wb[0], wb[1]);
            let (t2_r, t2_i) = cmul(c2, wb[2], wb[3]);
            let (t3_r, t3_i) = cmul(c3, wb[4], wb[5]);

            let s0_r = r0 + t2_r;
            let s0_i = i0 + t2_i;
            let s1_r = r0 - t2_r;
            let s1_i = i0 - t2_i;
            let s2_r = t1_r + t3_r;
            let s2_i = t1_i + t3_i;
            let s3_r = t1_r - t3_r;
            let s3_i = t1_i - t3_i;

            let (d0_r, d0_i) = d0.split_at_mut(lanes);
            (s0_r + s2_r).store_slice_at(d0_r);
            (s0_i + s2_i).store_slice_at(d0_i);
            let (d1_r, d1_i) = d1.split_at_mut(lanes);
            (s1_r + s3_i).store_slice_at(d1_r);
            (s1_i - s3_r).store_slice_at(d1_i);
            let (d2_r, d2_i) = d2.split_at_mut(lanes);
            (s0_r - s2_r).store_slice_at(d2_r);
            (s0_i - s2_i).store_slice_at(d2_i);
            let (d3_r, d3_i) = d3.split_at_mut(lanes);
            (s1_r - s3_i).store_slice_at(d3_r);
            (s1_i + s3_r).store_slice_at(d3_i);
        }
    }
}

/// Run L1-resident vertical Stockham FFT starting from `buf_a` (`m * 2 * LANES` scalars).
/// Returns `true` if final output is in `buf_a`, `false` if in `buf_b`.
#[cfg_attr(
    all(not(target_arch = "aarch64"), not(debug_assertions)),
    inline(always)
)]
fn run_vert_fft<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    stages: &[VertStage],
    w: &[F],
    w_strides: &[usize],
    buf_a: &mut [F],
    buf_b: &mut [F],
    m: usize,
) -> bool {
    let mut width = match stages[0] {
        VertStage::Radix16First => {
            vert_r16_first::<S, F, V>(simd, buf_a, buf_b, m);
            16
        }
        _ => {
            vert_r8_first::<S, F, V>(simd, buf_a, buf_b, m);
            8
        }
    };
    let mut in_a = false;
    let mut w_off = 0usize;
    for i in 1..stages.len() {
        match stages[i] {
            VertStage::Radix8 => {
                if in_a {
                    vert_r8_stage::<S, F, V>(simd, buf_a, buf_b, m, width, &w[w_off..]);
                } else {
                    vert_r8_stage::<S, F, V>(simd, buf_b, buf_a, m, width, &w[w_off..]);
                }
                width <<= 3;
            }
            VertStage::Radix4 => {
                if in_a {
                    vert_r4_stage::<S, F, V>(simd, buf_a, buf_b, m, width, &w[w_off..]);
                } else {
                    vert_r4_stage::<S, F, V>(simd, buf_b, buf_a, m, width, &w[w_off..]);
                }
                width <<= 2;
            }
            _ => {}
        }
        w_off += w_strides[i];
        in_a = !in_a;
    }
    in_a
}

/// Zero-copy vertical Stockham FFT: reads the first stage directly from `src` (`bailey_buf`)
/// and uses stage-count parity so the final output ALWAYS lands in `dst_final`.
#[cfg_attr(
    all(not(target_arch = "aarch64"), not(debug_assertions)),
    inline(always)
)]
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
    // If stage count is odd, write stage 0 to `dst_final`; if even, write stage 0 to `scratch`.
    // Each subsequent ping-pong flips the buffer, guaranteeing final output in `dst_final`.
    let mut in_final = (stages.len() & 1) == 1;
    let mut width = match stages[0] {
        VertStage::Radix16First => {
            if in_final {
                vert_r16_first::<S, F, V>(simd, src, dst_final, m);
            } else {
                vert_r16_first::<S, F, V>(simd, src, scratch, m);
            }
            16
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
    for i in 1..stages.len() {
        match stages[i] {
            VertStage::Radix8 => {
                if in_final {
                    vert_r8_stage::<S, F, V>(simd, dst_final, scratch, m, width, &w[w_off..]);
                } else {
                    vert_r8_stage::<S, F, V>(simd, scratch, dst_final, m, width, &w[w_off..]);
                }
                width <<= 3;
            }
            VertStage::Radix4 => {
                if in_final {
                    vert_r4_stage::<S, F, V>(simd, dst_final, scratch, m, width, &w[w_off..]);
                } else {
                    vert_r4_stage::<S, F, V>(simd, scratch, dst_final, m, width, &w[w_off..]);
                }
                width <<= 2;
            }
            _ => {}
        }
        w_off += w_strides[i];
        in_final = !in_final;
    }
}

/// Apply factored Bailey twiddles `W_N^(k1 * (n2 + l)) = W_hi(k1h) * W_lo(k1l)`,
/// perform register-clean `W x W` micro-transpose (separate real & imag passes so
/// AVX2 uses <= 12 YMM registers with zero spills), and scatter to `bailey_buf`.
#[cfg_attr(
    all(not(target_arch = "aarch64"), not(debug_assertions)),
    inline(always)
)]
fn twiddle_transpose_scatter<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    col_out: &[F],
    tmp_im: &mut [F],
    tw_lo_blk: &[F],
    tw_hi_blk: &[F],
    tw_lo_size: usize,
    bailey_buf: &mut [F],
    row_group_stride: usize,
    r_blks: usize,
    n2: usize,
) {
    let lanes = V::LANES;
    let pair = lanes << 1;
    let tw_lo_mask = tw_lo_size - 1;
    let tw_lo_shift = tw_lo_size.trailing_zeros() as usize;
    let tmp_im_tile = &mut tmp_im[..lanes * lanes];
    let mut t = [V::splat(simd, F::ZERO); 8];

    for k1_blk in 0..r_blks {
        let k1_base = k1_blk * lanes;
        let k1h = k1_base >> tw_lo_shift;
        let k1l_base = k1_base & tw_lo_mask;
        let tile_off = k1_blk * lanes * pair;
        let tile_src = &col_out[tile_off..tile_off + lanes * pair];
        let lo_tile = &tw_lo_blk[k1l_base * pair..(k1l_base + lanes) * pair];

        if k1h == 0 {
            for ((l, c_pair), (wl_pair, im_dst)) in tile_src.chunks_exact(pair).enumerate().zip(
                lo_tile
                    .chunks_exact(pair)
                    .zip(tmp_im_tile.chunks_exact_mut(lanes)),
            ) {
                let (cr_s, ci_s) = c_pair.split_at(lanes);
                let (wlr_s, wli_s) = wl_pair.split_at(lanes);
                let cr = V::load_slice(simd, cr_s);
                let ci = V::load_slice(simd, ci_s);
                let wr = V::load_slice(simd, wlr_s);
                let wi = V::load_slice(simd, wli_s);
                t[l] = ci.nmadd(wi, cr * wr);
                ci.madd(wr, cr * wi).store_slice_at(im_dst);
            }
        } else {
            let hi_off = k1h * pair;
            let (whr_s, whi_s) = tw_hi_blk[hi_off..hi_off + pair].split_at(lanes);
            let whr = V::load_slice(simd, whr_s);
            let whi = V::load_slice(simd, whi_s);

            for ((l, c_pair), (wl_pair, im_dst)) in tile_src.chunks_exact(pair).enumerate().zip(
                lo_tile
                    .chunks_exact(pair)
                    .zip(tmp_im_tile.chunks_exact_mut(lanes)),
            ) {
                let (cr_s, ci_s) = c_pair.split_at(lanes);
                let (wlr_s, wli_s) = wl_pair.split_at(lanes);
                let cr = V::load_slice(simd, cr_s);
                let ci = V::load_slice(simd, ci_s);
                let wlr = V::load_slice(simd, wlr_s);
                let wli = V::load_slice(simd, wli_s);
                let wr = whi.nmadd(wli, whr * wlr);
                let wi = whi.madd(wlr, whr * wli);
                t[l] = ci.nmadd(wi, cr * wr);
                ci.madd(wr, cr * wi).store_slice_at(im_dst);
            }
        }

        // Transpose & store real component of W x W tile.
        V::transpose_square(simd, &mut t[..lanes]);
        let dst_base = k1_blk * row_group_stride + n2 * pair;
        let dst_tile = &mut bailey_buf[dst_base..dst_base + lanes * pair];
        for (tv, dst) in t[..lanes].iter().zip(dst_tile.chunks_exact_mut(pair)) {
            let (dr, _) = dst.split_at_mut(lanes);
            tv.store_slice_at(dr);
        }

        // Reload imag component from L1D, transpose & store.
        for (tv, im_src) in t[..lanes].iter_mut().zip(tmp_im_tile.chunks_exact(lanes)) {
            *tv = V::load_slice(simd, im_src);
        }
        V::transpose_square(simd, &mut t[..lanes]);
        for (tv, dst) in t[..lanes].iter().zip(dst_tile.chunks_exact_mut(pair)) {
            let (_, di) = dst.split_at_mut(lanes);
            tv.store_slice_at(di);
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
            let (l1_a0, rest) = state.l1_scratch.split_at_mut(buf_len);
            let (l1_a1, l1_b) = rest.split_at_mut(buf_len);

            let c_blks = c / lanes;
            let r_blks = r / lanes;
            let row_group_stride = state.row_group_stride;
            let tw_lo_size = state.tw_lo_size;
            let tw_hi_size = r / tw_lo_size;
            let tw_lo_blk_len = tw_lo_size * pair;
            let tw_hi_blk_len = tw_hi_size * pair;

            // On 128-bit backends (32 B complex vector = half a 64 B cache line), pair 2 adjacent
            // blocks per gather/scatter pass so every strided row touch uses the full 64 B line.
            // On 256-bit backends (64 B complex vector), 1 block is already a full 64 B cache line.
            let pair_blocks = (lanes * 2 * F::BYTE_SIZE) < 64;

            // -------------------------------------------------------------------------
            // Pass 1: Batched column FFTs + factored twiddle + WxW micro-transpose
            // -------------------------------------------------------------------------
            if pair_blocks && (c_blks & 1) == 0 {
                let mut n2_blk = 0usize;
                while n2_blk < c_blks {
                    let n2_0 = n2_blk * lanes;
                    let n2_1 = n2_0 + lanes;

                    // Full 64 B cache-line gather across R rows for 2 adjacent column blocks.
                    for (n1, (dst0, dst1)) in l1_a0[..r * pair]
                        .chunks_exact_mut(pair)
                        .zip(l1_a1[..r * pair].chunks_exact_mut(pair))
                        .enumerate()
                    {
                        let base = n1 * c;
                        let (vr0, vi0) = V::load_complex::<IS_FORWARD>(simd, input, base + n2_0);
                        let (vr1, vi1) = V::load_complex::<IS_FORWARD>(simd, input, base + n2_1);
                        let (dr0, di0) = dst0.split_at_mut(lanes);
                        vr0.store_slice_at(dr0);
                        vi0.store_slice_at(di0);
                        let (dr1, di1) = dst1.split_at_mut(lanes);
                        vr1.store_slice_at(dr1);
                        vi1.store_slice_at(di1);
                    }

                    // Block 0
                    let res0_in_a = run_vert_fft::<S, F, V>(
                        simd,
                        &state.r_stages,
                        &state.r_w,
                        &state.r_w_strides,
                        l1_a0,
                        l1_b,
                        r,
                    );
                    let (col0, tmp0): (&[F], &mut [F]) = if res0_in_a {
                        (&l1_a0[..r * pair], l1_b)
                    } else {
                        (&l1_b[..r * pair], l1_a0)
                    };
                    twiddle_transpose_scatter::<S, F, V>(
                        simd,
                        col0,
                        tmp0,
                        &state.bailey_w_lo[n2_blk * tw_lo_blk_len..(n2_blk + 1) * tw_lo_blk_len],
                        &state.bailey_w_hi[n2_blk * tw_hi_blk_len..(n2_blk + 1) * tw_hi_blk_len],
                        tw_lo_size,
                        &mut state.bailey_buf,
                        row_group_stride,
                        r_blks,
                        n2_0,
                    );

                    // Block 1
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
                    let (col1, tmp1): (&[F], &mut [F]) = if res1_in_a {
                        (&l1_a1[..r * pair], l1_b)
                    } else {
                        (&l1_b[..r * pair], l1_a1)
                    };
                    twiddle_transpose_scatter::<S, F, V>(
                        simd,
                        col1,
                        tmp1,
                        &state.bailey_w_lo[blk1 * tw_lo_blk_len..(blk1 + 1) * tw_lo_blk_len],
                        &state.bailey_w_hi[blk1 * tw_hi_blk_len..(blk1 + 1) * tw_hi_blk_len],
                        tw_lo_size,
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
                    for (n1, dst) in l1_a0[..r * pair].chunks_exact_mut(pair).enumerate() {
                        let (vr, vi) = V::load_complex::<IS_FORWARD>(simd, input, n1 * c + n2);
                        let (dr, di) = dst.split_at_mut(lanes);
                        vr.store_slice_at(dr);
                        vi.store_slice_at(di);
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
                    let (col_out, tmp_im): (&[F], &mut [F]) = if res_in_a {
                        (&l1_a0[..r * pair], l1_b)
                    } else {
                        (&l1_b[..r * pair], l1_a0)
                    };

                    twiddle_transpose_scatter::<S, F, V>(
                        simd,
                        col_out,
                        tmp_im,
                        &state.bailey_w_lo[n2_blk * tw_lo_blk_len..(n2_blk + 1) * tw_lo_blk_len],
                        &state.bailey_w_hi[n2_blk * tw_hi_blk_len..(n2_blk + 1) * tw_hi_blk_len],
                        tw_lo_size,
                        &mut state.bailey_buf,
                        row_group_stride,
                        r_blks,
                        n2,
                    );
                }
            }

            // -------------------------------------------------------------------------
            // Pass 2: Zero-copy batched row FFTs -> direct contiguous output
            // -------------------------------------------------------------------------
            if pair_blocks && (r_blks & 1) == 0 {
                let mut k1_blk = 0usize;
                while k1_blk < r_blks {
                    let k1_0 = k1_blk * lanes;
                    let k1_1 = k1_0 + lanes;
                    let src_off0 = k1_blk * row_group_stride;
                    let src_off1 = (k1_blk + 1) * row_group_stride;

                    run_vert_fft_from_slice::<S, F, V>(
                        simd,
                        &state.c_stages,
                        &state.c_w,
                        &state.c_w_strides,
                        &state.bailey_buf[src_off0..src_off0 + c * pair],
                        l1_a0,
                        l1_b,
                        c,
                    );
                    run_vert_fft_from_slice::<S, F, V>(
                        simd,
                        &state.c_stages,
                        &state.c_w,
                        &state.c_w_strides,
                        &state.bailey_buf[src_off1..src_off1 + c * pair],
                        l1_a1,
                        l1_b,
                        c,
                    );

                    // Full 64 B cache-line scatter across C rows for 2 adjacent output blocks.
                    for (k2, (src0, src1)) in l1_a0[..c * pair]
                        .chunks_exact(pair)
                        .zip(l1_a1[..c * pair].chunks_exact(pair))
                        .enumerate()
                    {
                        let base = k2 * r;
                        let (sr0, si0) = src0.split_at(lanes);
                        let (sr1, si1) = src1.split_at(lanes);
                        V::store_complex::<IS_FORWARD>(
                            simd,
                            output,
                            base + k1_0,
                            V::load_slice(simd, sr0),
                            V::load_slice(simd, si0),
                        );
                        V::store_complex::<IS_FORWARD>(
                            simd,
                            output,
                            base + k1_1,
                            V::load_slice(simd, sr1),
                            V::load_slice(simd, si1),
                        );
                    }

                    k1_blk += 2;
                }
            } else {
                for k1_blk in 0..r_blks {
                    let k1 = k1_blk * lanes;
                    let src_off = k1_blk * row_group_stride;
                    run_vert_fft_from_slice::<S, F, V>(
                        simd,
                        &state.c_stages,
                        &state.c_w,
                        &state.c_w_strides,
                        &state.bailey_buf[src_off..src_off + c * pair],
                        l1_a0,
                        l1_b,
                        c,
                    );

                    for (k2, src) in l1_a0[..c * pair].chunks_exact(pair).enumerate() {
                        let (sr, si) = src.split_at(lanes);
                        let vr = V::load_slice(simd, sr);
                        let vi = V::load_slice(simd, si);
                        V::store_complex::<IS_FORWARD>(simd, output, k2 * r + k1, vr, vi);
                    }
                }
            }
        },
    )
}
