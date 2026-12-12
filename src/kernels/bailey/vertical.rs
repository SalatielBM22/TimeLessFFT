// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::simd::SimdVec;
use crate::types::Float;

use super::state::VertStage;

#[inline(always)]
pub(super) fn load_pair<S: Simd, F: Float, V: SimdVec<S, F>>(simd: S, c: &[F]) -> (V, V) {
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
pub(super) fn store_pair<S: Simd, F: Float, V: SimdVec<S, F>>(v: (V, V), dst: &mut [F]) {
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
pub(super) fn run_vert_fft<S: Simd, F: Float, V: SimdVec<S, F>>(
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
pub(super) fn run_vert_fft_from_slice<S: Simd, F: Float, V: SimdVec<S, F>>(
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
