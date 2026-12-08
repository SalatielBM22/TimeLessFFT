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
//!    Processes `W = V::LANES` adjacent columns simultaneously with contiguous loads,
//!    runs an L1-resident vertical Stockham FFT of size `R` using the build-time
//!    `FFTL.jl` symbolic `R8`/`R16` codelets, multiplies by $W_N^{k_1 (n_2 + l)}$,
//!    and scatters `W x W` micro-transposed tiles into `bailey_buf`.
//! 2. **Pass 2 (Batched Row FFTs -> Contiguous Output)**:
//!    Reads `W` contiguous rows of length `C` from `bailey_buf`, runs an L1-resident
//!    vertical Stockham FFT of size `C`, and stores directly to `output[k_2 * R + k_1 .. +W]`.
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
    /// Precomputed Bailey twiddles `W_N^(k1 * (n2 + l))` packed as `[n2_blk][k1][2 * lanes]`.
    bailey_w: Vec<F>,
    /// Padded stride (in scalars) per `W`-row group in `bailey_buf` to prevent 4K/L1 set conflicts.
    row_group_stride: usize,
    /// Intermediate transposed buffer of size `(R / lanes) * row_group_stride`.
    bailey_buf: Vec<F>,
    /// L1-resident ping-pong scratch (`4 * max(R, C) * lanes`).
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
        let mut bailey_w = vec![F::ZERO; 2 * n];
        let c_blks = c / lanes;
        for n2_blk in 0..c_blks {
            let n2_base = n2_blk * lanes;
            let blk_off = n2_blk * r * (2 * lanes);
            for k1 in 0..r {
                let row_off = blk_off + k1 * (2 * lanes);
                for l in 0..lanes {
                    let p = octant_root_pub::<F>(&table, n, k1 * (n2_base + l));
                    bailey_w[row_off + l] = p.c;
                    bailey_w[row_off + lanes + l] = p.s;
                }
            }
        }

        let max_rc = r.max(c);
        let pad = 64 / F::BYTE_SIZE;
        let row_group_stride = c * (2 * lanes) + pad;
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
            bailey_w,
            row_group_stride,
            bailey_buf: vec![F::ZERO; r_blks * row_group_stride],
            l1_scratch: vec![F::ZERO; 4 * max_rc * lanes],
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

/// Run L1-resident vertical Stockham FFT on `src_buf` (`m * 2 * LANES` scalars).
/// Returns `true` if final output is in `buf_a`, `false` if in `buf_b`.
fn run_vert_fft<S: Simd, F: Float, V: SimdVec<S, F>>(
    simd: S,
    stages: &[VertStage],
    w: &[F],
    w_strides: &[usize],
    src_in_a: bool,
    buf_a: &mut [F],
    buf_b: &mut [F],
    m: usize,
) -> bool {
    let mut width = match stages[0] {
        VertStage::Radix16First => {
            if src_in_a {
                vert_r16_first::<S, F, V>(simd, buf_a, buf_b, m);
            } else {
                vert_r16_first::<S, F, V>(simd, buf_b, buf_a, m);
            }
            16
        }
        _ => {
            if src_in_a {
                vert_r8_first::<S, F, V>(simd, buf_a, buf_b, m);
            } else {
                vert_r8_first::<S, F, V>(simd, buf_b, buf_a, m);
            }
            8
        }
    };
    let mut in_a = !src_in_a;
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
            let half_l1 = 2 * max_rc * lanes;
            let (l1_a, l1_b) = state.l1_scratch.split_at_mut(half_l1);

            // -------------------------------------------------------------------------
            // Pass 1: Batched column FFTs (W columns at a time) + Bailey twiddle + WxW micro-transpose
            // -------------------------------------------------------------------------
            let c_blks = c / lanes;
            let r_blks = r / lanes;
            let row_group_stride = state.row_group_stride;

            for n2_blk in 0..c_blks {
                let n2 = n2_blk * lanes;
                // Gather W contiguous columns across R rows into l1_a[0..r*pair].
                for (n1, dst) in l1_a[..r * pair].chunks_exact_mut(pair).enumerate() {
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
                    true,
                    l1_a,
                    l1_b,
                    r,
                );
                let col_out = if res_in_a {
                    &l1_a[..r * pair]
                } else {
                    &l1_b[..r * pair]
                };

                let tw_blk = &state.bailey_w[n2_blk * r * pair..(n2_blk + 1) * r * pair];

                // Multiply by W_N^(k1 * (n2 + l)), micro-transpose W x W tile, and scatter to bailey_buf.
                let mut tr = [V::splat(simd, F::ZERO); 8];
                let mut ti = [V::splat(simd, F::ZERO); 8];
                for k1_blk in 0..r_blks {
                    let tile_off = k1_blk * lanes * pair;
                    for l in 0..lanes {
                        let off = tile_off + l * pair;
                        let (cr_s, ci_s) = col_out[off..off + pair].split_at(lanes);
                        let (wr_s, wi_s) = tw_blk[off..off + pair].split_at(lanes);
                        let cr = V::load_slice(simd, cr_s);
                        let ci = V::load_slice(simd, ci_s);
                        let wr = V::load_slice(simd, wr_s);
                        let wi = V::load_slice(simd, wi_s);
                        tr[l] = ci.nmadd(wi, cr * wr);
                        ti[l] = ci.madd(wr, cr * wi);
                    }
                    V::transpose_square(simd, &mut tr[..lanes]);
                    V::transpose_square(simd, &mut ti[..lanes]);

                    let dst_base = k1_blk * row_group_stride + n2 * pair;
                    for (l, dst) in state.bailey_buf[dst_base..dst_base + lanes * pair]
                        .chunks_exact_mut(pair)
                        .enumerate()
                    {
                        let (dr, di) = dst.split_at_mut(lanes);
                        tr[l].store_slice_at(dr);
                        ti[l].store_slice_at(di);
                    }
                }
            }

            // -------------------------------------------------------------------------
            // Pass 2: Batched row FFTs (W rows at a time) -> direct contiguous output
            // -------------------------------------------------------------------------
            for k1_blk in 0..r_blks {
                let k1 = k1_blk * lanes;
                let src_off = k1_blk * row_group_stride;
                l1_a[..c * pair].copy_from_slice(&state.bailey_buf[src_off..src_off + c * pair]);

                let res_in_a = run_vert_fft::<S, F, V>(
                    simd,
                    &state.c_stages,
                    &state.c_w,
                    &state.c_w_strides,
                    true,
                    l1_a,
                    l1_b,
                    c,
                );
                let row_out = if res_in_a {
                    &l1_a[..c * pair]
                } else {
                    &l1_b[..c * pair]
                };

                for (k2, src) in row_out.chunks_exact(pair).enumerate() {
                    let (sr, si) = src.split_at(lanes);
                    let vr = V::load_slice(simd, sr);
                    let vi = V::load_slice(simd, si);
                    V::store_complex::<IS_FORWARD>(simd, output, k2 * r + k1, vr, vi);
                }
            }
        },
    )
}
