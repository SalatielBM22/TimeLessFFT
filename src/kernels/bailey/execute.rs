// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::simd::SimdVec;
use crate::types::{ComplexIn, ComplexOut, Float};

use super::state::BaileyState;
use super::transpose::{load_complex_checked, store_complex_checked, twiddle_transpose_scatter};
use super::vertical::{load_pair, run_vert_fft, run_vert_fft_from_slice, store_pair};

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
