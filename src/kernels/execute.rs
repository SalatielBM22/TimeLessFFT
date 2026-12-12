// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22
// Derived and reimplemented from ZL-Audio/zldsp_fft (Apache-2.0).

#![allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::needless_range_loop
)]

//! CFFT (Stockham & Hybrid DIF+Micro+Transpose) and RFFT execution engines.
//! Direct port of `zldsp_fft_common_execute.hpp`.

use fearless_simd::Simd;

use crate::kernels::bailey::execute_bailey_cfft;
use crate::kernels::l1_codelets::{
    execute_cfft_l1_256, execute_cfft_order_6_128, execute_cfft_order_6_256,
    execute_cfft_order_7_256, execute_cfft_order_8_256,
};
use crate::kernels::radix128::{
    radix4_aosoa, radix4_dif_aosoa_depth_first, radix4_first_pass_aosoa,
    radix4_first_pass_dif_fused_aosoa, radix4_first_pass_fused_aosoa, radix4_last_pass_fused_aosoa,
    radix4_width4_aosoa, radix8_aosoa, radix8_first_pass_aosoa, radix8_first_pass_fused_aosoa,
    radix8_last_pass_fused_aosoa, radix16_first_pass_aosoa, radix16_first_pass_fused_aosoa,
};
use crate::kernels::radix256::execute_stockham_cfft_256;
use crate::kernels::small::{
    execute_cfft_order_0, execute_cfft_order_1, execute_cfft_order_2, execute_cfft_order_3,
    execute_cfft_order_4, execute_cfft_order_5,
};
use crate::plan::twiddle::rfft_lanes_for_order;
use crate::plan::{CfftState, K_HYBRID_TRANSPOSE_TILE_ROWS, StageType, get_transpose_padding};
use crate::simd::{FloatSimd, SimdPreferredWidth, SimdVec};
use crate::types::{ComplexIn, ComplexOut};

#[inline(always)]
const fn fixed_w4_stride<F: crate::types::Float>(width: usize) -> usize {
    let lanes = F::LANES;
    if width == 4 {
        6 * if lanes > 4 { lanes } else { 4 }
    } else {
        6 * if width > lanes { width } else { lanes }
    }
}

#[inline(always)]
const fn fixed_w8_stride<F: crate::types::Float>(width: usize) -> usize {
    let lanes = F::LANES;
    14 * if width > lanes { width } else { lanes }
}

/// Compile-time specialized Stockham DIT CFFT for `ORDER >= 6` using the `{R16, R8, R4}` schedule.
#[inline(never)]
fn execute_stockham_cfft_fixed<
    const ORDER: usize,
    const IS_FORWARD: bool,
    S: Simd,
    F: FloatSimd<S>,
>(
    simd: S,
    state: &mut CfftState<F>,
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let n = 1usize << ORDER;
            let two_stride = 2 * state.micro_stride;
            let (buf0, buf1) = state.workspace.split_at_mut(two_stride);
            let w = &state.micro_w;

            let mut w_off = 0usize;
            let mut in_is_buf0 = false;

            if crate::plan::tuning::current_tuning().allow_128_radix16_first
                && F::IS_F32
                && ORDER >= 7
                && ORDER != 9
            {
                if ORDER % 3 == 1 {
                    radix16_first_pass_fused_aosoa::<IS_FORWARD, S, F>(simd, input, buf1, n);
                    let mut width = 16usize;
                    let mut rem = ORDER - 4;
                    while rem > 3 {
                        if in_is_buf0 {
                            radix8_aosoa::<S, F>(simd, buf0, buf1, n, width, &w[w_off..]);
                        } else {
                            radix8_aosoa::<S, F>(simd, buf1, buf0, n, width, &w[w_off..]);
                        }
                        w_off += fixed_w8_stride::<F>(width);
                        width <<= 3;
                        rem -= 3;
                        in_is_buf0 = !in_is_buf0;
                    }
                    if in_is_buf0 {
                        radix8_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                            simd,
                            buf0,
                            output,
                            n,
                            &w[w_off..],
                        );
                    } else {
                        radix8_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                            simd,
                            buf1,
                            output,
                            n,
                            &w[w_off..],
                        );
                    }
                    return;
                } else {
                    let (mut width, mut rem) = if ORDER.is_multiple_of(2) {
                        radix16_first_pass_fused_aosoa::<IS_FORWARD, S, F>(simd, input, buf1, n);
                        (16usize, ORDER - 4)
                    } else {
                        radix8_first_pass_fused_aosoa::<IS_FORWARD, S, F>(simd, input, buf1, n);
                        (8usize, ORDER - 3)
                    };
                    while rem > 2 {
                        if in_is_buf0 {
                            radix4_aosoa::<S, F>(simd, buf0, buf1, n, width, &w[w_off..]);
                        } else {
                            radix4_aosoa::<S, F>(simd, buf1, buf0, n, width, &w[w_off..]);
                        }
                        w_off += fixed_w4_stride::<F>(width);
                        width <<= 2;
                        rem -= 2;
                        in_is_buf0 = !in_is_buf0;
                    }
                    if in_is_buf0 {
                        radix4_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                            simd,
                            buf0,
                            output,
                            n,
                            &w[w_off..],
                        );
                    } else {
                        radix4_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                            simd,
                            buf1,
                            output,
                            n,
                            &w[w_off..],
                        );
                    }
                    return;
                }
            }

            radix8_first_pass_fused_aosoa::<IS_FORWARD, S, F>(simd, input, buf1, n);
            let mut width = 8usize;
            let mut rem = ORDER - 3;

            while rem > 4 {
                if in_is_buf0 {
                    radix8_aosoa::<S, F>(simd, buf0, buf1, n, width, &w[w_off..]);
                } else {
                    radix8_aosoa::<S, F>(simd, buf1, buf0, n, width, &w[w_off..]);
                }
                w_off += fixed_w8_stride::<F>(width);
                width <<= 3;
                rem -= 3;
                in_is_buf0 = !in_is_buf0;
            }

            if rem == 4 {
                if in_is_buf0 {
                    radix4_aosoa::<S, F>(simd, buf0, buf1, n, width, &w[w_off..]);
                } else {
                    radix4_aosoa::<S, F>(simd, buf1, buf0, n, width, &w[w_off..]);
                }
                w_off += fixed_w4_stride::<F>(width);
                in_is_buf0 = !in_is_buf0;
                rem = 2;
            }

            if rem == 3 {
                if in_is_buf0 {
                    radix8_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                        simd,
                        buf0,
                        output,
                        n,
                        &w[w_off..],
                    );
                } else {
                    radix8_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                        simd,
                        buf1,
                        output,
                        n,
                        &w[w_off..],
                    );
                }
            } else if in_is_buf0 {
                radix4_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                    simd,
                    buf0,
                    output,
                    n,
                    &w[w_off..],
                );
            } else {
                radix4_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                    simd,
                    buf1,
                    output,
                    n,
                    &w[w_off..],
                );
            }
        },
    )
}

/// Execute a pure Stockham DIT CFFT (`num_macro_stages == 0`).
#[inline(always)]
fn execute_stockham_cfft<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    state: &mut CfftState<F>,
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    match state.micro_order {
        0 => {
            execute_cfft_order_0::<IS_FORWARD, F>(input, output);
        }
        1 => {
            execute_cfft_order_1::<IS_FORWARD, F>(input, output);
        }
        2 => {
            execute_cfft_order_2::<IS_FORWARD, F>(input, output);
        }
        3 => {
            execute_cfft_order_3::<IS_FORWARD, F>(input, output);
        }
        4 => {
            let (w_r, w_i) = state.micro_w.split_at(60);
            execute_cfft_order_4::<IS_FORWARD, S, F>(simd, input, output, w_r, w_i);
        }
        5 => {
            let (w_r, w_i) = state.micro_w.split_at(120);
            execute_cfft_order_5::<IS_FORWARD, S, F>(simd, input, output, w_r, w_i);
        }
        6 => {
            if F::IS_F32 {
                execute_cfft_order_6_128::<IS_FORWARD, S, F>(simd, &state.micro_w, input, output);
            } else {
                execute_stockham_cfft_fixed::<6, IS_FORWARD, S, F>(simd, state, input, output);
            }
        }
        7 => {
            execute_stockham_cfft_fixed::<7, IS_FORWARD, S, F>(simd, state, input, output);
        }
        8 => {
            execute_stockham_cfft_fixed::<8, IS_FORWARD, S, F>(simd, state, input, output);
        }
        9 => {
            execute_stockham_cfft_fixed::<9, IS_FORWARD, S, F>(simd, state, input, output);
        }
        10 => {
            execute_stockham_cfft_fixed::<10, IS_FORWARD, S, F>(simd, state, input, output);
        }
        11 => {
            execute_stockham_cfft_fixed::<11, IS_FORWARD, S, F>(simd, state, input, output);
        }
        12 => {
            execute_stockham_cfft_fixed::<12, IS_FORWARD, S, F>(simd, state, input, output);
        }
        13 => {
            execute_stockham_cfft_fixed::<13, IS_FORWARD, S, F>(simd, state, input, output);
        }
        14 => {
            execute_stockham_cfft_fixed::<14, IS_FORWARD, S, F>(simd, state, input, output);
        }
        _ => execute_stockham_cfft_dynamic::<IS_FORWARD, S, F>(simd, state, input, output),
    }
}

#[cold]
#[inline(never)]
fn execute_stockham_cfft_dynamic<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    state: &mut CfftState<F>,
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let n = 1usize << state.micro_order;
            let two_stride = 2 * state.micro_stride;
            let (buf0, buf1) = state.workspace.split_at_mut(two_stride);

            let stages = &state.micro_stages;
            let w = &state.micro_w;
            let w_strides = &state.micro_w_strides;

            let mut width = match stages[0] {
                StageType::Radix4FirstPass => {
                    radix4_first_pass_fused_aosoa::<IS_FORWARD, S, F>(simd, input, buf1, n);
                    4
                }
                StageType::Radix16FirstPass => {
                    radix16_first_pass_fused_aosoa::<IS_FORWARD, S, F>(simd, input, buf1, n);
                    16
                }
                _ => {
                    radix8_first_pass_fused_aosoa::<IS_FORWARD, S, F>(simd, input, buf1, n);
                    8
                }
            };
            let mut w_off = 0usize;
            let mut in_is_buf0 = false;

            for i in 1..(stages.len() - 1) {
                match stages[i] {
                    StageType::Radix4Width4 => {
                        if in_is_buf0 {
                            radix4_width4_aosoa::<S, F>(simd, buf0, buf1, n, &w[w_off..]);
                        } else {
                            radix4_width4_aosoa::<S, F>(simd, buf1, buf0, n, &w[w_off..]);
                        }
                        width <<= 2;
                    }
                    StageType::Radix8 => {
                        if in_is_buf0 {
                            radix8_aosoa::<S, F>(simd, buf0, buf1, n, width, &w[w_off..]);
                        } else {
                            radix8_aosoa::<S, F>(simd, buf1, buf0, n, width, &w[w_off..]);
                        }
                        width <<= 3;
                    }
                    _ => {
                        if in_is_buf0 {
                            radix4_aosoa::<S, F>(simd, buf0, buf1, n, width, &w[w_off..]);
                        } else {
                            radix4_aosoa::<S, F>(simd, buf1, buf0, n, width, &w[w_off..]);
                        }
                        width <<= 2;
                    }
                }
                w_off += w_strides[i];
                in_is_buf0 = !in_is_buf0;
            }

            let last = *stages.last().unwrap();
            if last == StageType::Radix8LastPass {
                if in_is_buf0 {
                    radix8_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                        simd,
                        buf0,
                        output,
                        n,
                        &w[w_off..],
                    );
                } else {
                    radix8_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                        simd,
                        buf1,
                        output,
                        n,
                        &w[w_off..],
                    );
                }
            } else if in_is_buf0 {
                radix4_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                    simd,
                    buf0,
                    output,
                    n,
                    &w[w_off..],
                );
            } else {
                radix4_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                    simd,
                    buf1,
                    output,
                    n,
                    &w[w_off..],
                );
            }
        },
    )
}

/// Compile-time specialized L1-resident Stockham micro-FFT for `ORDER >= 6` using `{R8, R4}`.
#[cfg_attr(target_arch = "aarch64", inline)]
#[cfg_attr(
    all(not(target_arch = "aarch64"), not(debug_assertions)),
    inline(always)
)]
fn execute_stockham_micro_fixed<const ORDER: usize, S: Simd, F: FloatSimd<S>>(
    simd: S,
    w: &[F],
    macro_leaf: &mut [F],
    micro_workspace: &mut [F],
    out_r: &mut [F],
    out_i: &mut [F],
) {
    let n = 1usize << ORDER;
    let mut w_off = 0usize;
    let mut in_is_leaf = false;

    if crate::plan::tuning::current_tuning().allow_128_radix16_first
        && F::IS_F32
        && ORDER >= 7
        && ORDER != 9
    {
        if ORDER % 3 == 1 {
            radix16_first_pass_aosoa::<S, F>(simd, macro_leaf, micro_workspace, n);
            let mut width = 16usize;
            let mut rem = ORDER - 4;
            while rem > 3 {
                if in_is_leaf {
                    radix8_aosoa::<S, F>(simd, macro_leaf, micro_workspace, n, width, &w[w_off..]);
                } else {
                    radix8_aosoa::<S, F>(simd, micro_workspace, macro_leaf, n, width, &w[w_off..]);
                }
                w_off += fixed_w8_stride::<F>(width);
                width <<= 3;
                rem -= 3;
                in_is_leaf = !in_is_leaf;
            }
            let mut out = ComplexOut::SoA(out_r, out_i);
            if in_is_leaf {
                radix8_last_pass_fused_aosoa::<true, S, F>(
                    simd,
                    macro_leaf,
                    &mut out,
                    n,
                    &w[w_off..],
                );
            } else {
                radix8_last_pass_fused_aosoa::<true, S, F>(
                    simd,
                    micro_workspace,
                    &mut out,
                    n,
                    &w[w_off..],
                );
            }
            return;
        } else {
            let (mut width, mut rem) = if ORDER.is_multiple_of(2) {
                radix16_first_pass_aosoa::<S, F>(simd, macro_leaf, micro_workspace, n);
                (16usize, ORDER - 4)
            } else {
                radix8_first_pass_aosoa::<S, F>(simd, macro_leaf, micro_workspace, n);
                (8usize, ORDER - 3)
            };
            while rem > 2 {
                if in_is_leaf {
                    radix4_aosoa::<S, F>(simd, macro_leaf, micro_workspace, n, width, &w[w_off..]);
                } else {
                    radix4_aosoa::<S, F>(simd, micro_workspace, macro_leaf, n, width, &w[w_off..]);
                }
                w_off += fixed_w4_stride::<F>(width);
                width <<= 2;
                rem -= 2;
                in_is_leaf = !in_is_leaf;
            }
            let mut out = ComplexOut::SoA(out_r, out_i);
            if in_is_leaf {
                radix4_last_pass_fused_aosoa::<true, S, F>(
                    simd,
                    macro_leaf,
                    &mut out,
                    n,
                    &w[w_off..],
                );
            } else {
                radix4_last_pass_fused_aosoa::<true, S, F>(
                    simd,
                    micro_workspace,
                    &mut out,
                    n,
                    &w[w_off..],
                );
            }
            return;
        }
    }

    radix8_first_pass_aosoa::<S, F>(simd, macro_leaf, micro_workspace, n);
    let mut width = 8usize;
    let mut rem = ORDER - 3;

    while rem > 4 {
        if in_is_leaf {
            radix8_aosoa::<S, F>(simd, macro_leaf, micro_workspace, n, width, &w[w_off..]);
        } else {
            radix8_aosoa::<S, F>(simd, micro_workspace, macro_leaf, n, width, &w[w_off..]);
        }
        w_off += fixed_w8_stride::<F>(width);
        width <<= 3;
        rem -= 3;
        in_is_leaf = !in_is_leaf;
    }

    if rem == 4 {
        if in_is_leaf {
            radix4_aosoa::<S, F>(simd, macro_leaf, micro_workspace, n, width, &w[w_off..]);
        } else {
            radix4_aosoa::<S, F>(simd, micro_workspace, macro_leaf, n, width, &w[w_off..]);
        }
        w_off += fixed_w4_stride::<F>(width);
        in_is_leaf = !in_is_leaf;
        rem = 2;
    }

    let mut out = ComplexOut::SoA(out_r, out_i);
    if rem == 3 {
        if in_is_leaf {
            radix8_last_pass_fused_aosoa::<true, S, F>(simd, macro_leaf, &mut out, n, &w[w_off..]);
        } else {
            radix8_last_pass_fused_aosoa::<true, S, F>(
                simd,
                micro_workspace,
                &mut out,
                n,
                &w[w_off..],
            );
        }
    } else if in_is_leaf {
        radix4_last_pass_fused_aosoa::<true, S, F>(simd, macro_leaf, &mut out, n, &w[w_off..]);
    } else {
        radix4_last_pass_fused_aosoa::<true, S, F>(simd, micro_workspace, &mut out, n, &w[w_off..]);
    }
}

/// Execute one L1-resident Stockham micro-FFT (forward AoSoA leaf -> SoA transpose tile row).
#[inline(always)]
fn execute_stockham_micro<S: Simd, F: FloatSimd<S>>(
    simd: S,
    micro_order: usize,
    stages: &[StageType],
    w: &[F],
    w_strides: &[usize],
    macro_leaf: &mut [F],
    micro_workspace: &mut [F],
    out_r: &mut [F],
    out_i: &mut [F],
) {
    match micro_order {
        8 => {
            execute_stockham_micro_fixed::<8, S, F>(
                simd,
                w,
                macro_leaf,
                micro_workspace,
                out_r,
                out_i,
            );
            return;
        }
        9 => {
            execute_stockham_micro_fixed::<9, S, F>(
                simd,
                w,
                macro_leaf,
                micro_workspace,
                out_r,
                out_i,
            );
            return;
        }
        10 => {
            execute_stockham_micro_fixed::<10, S, F>(
                simd,
                w,
                macro_leaf,
                micro_workspace,
                out_r,
                out_i,
            );
            return;
        }
        11 => {
            execute_stockham_micro_fixed::<11, S, F>(
                simd,
                w,
                macro_leaf,
                micro_workspace,
                out_r,
                out_i,
            );
            return;
        }
        _ => {}
    }
    let n = 1usize << micro_order;

    let mut width = match stages[0] {
        StageType::Radix4FirstPass => {
            radix4_first_pass_aosoa::<S, F>(simd, macro_leaf, micro_workspace, n);
            4
        }
        StageType::Radix16FirstPass => {
            radix16_first_pass_aosoa::<S, F>(simd, macro_leaf, micro_workspace, n);
            16
        }
        _ => {
            radix8_first_pass_aosoa::<S, F>(simd, macro_leaf, micro_workspace, n);
            8
        }
    };
    let mut w_off = 0usize;
    let mut in_is_leaf = false;

    for i in 1..(stages.len() - 1) {
        match stages[i] {
            StageType::Radix4Width4 => {
                if in_is_leaf {
                    radix4_width4_aosoa::<S, F>(simd, macro_leaf, micro_workspace, n, &w[w_off..]);
                } else {
                    radix4_width4_aosoa::<S, F>(simd, micro_workspace, macro_leaf, n, &w[w_off..]);
                }
                width <<= 2;
            }
            StageType::Radix8 => {
                if in_is_leaf {
                    radix8_aosoa::<S, F>(simd, macro_leaf, micro_workspace, n, width, &w[w_off..]);
                } else {
                    radix8_aosoa::<S, F>(simd, micro_workspace, macro_leaf, n, width, &w[w_off..]);
                }
                width <<= 3;
            }
            _ => {
                if in_is_leaf {
                    radix4_aosoa::<S, F>(simd, macro_leaf, micro_workspace, n, width, &w[w_off..]);
                } else {
                    radix4_aosoa::<S, F>(simd, micro_workspace, macro_leaf, n, width, &w[w_off..]);
                }
                width <<= 2;
            }
        }
        w_off += w_strides[i];
        in_is_leaf = !in_is_leaf;
    }

    let mut out = ComplexOut::SoA(out_r, out_i);
    let last = *stages.last().unwrap();
    if last == StageType::Radix8LastPass {
        if in_is_leaf {
            radix8_last_pass_fused_aosoa::<true, S, F>(simd, macro_leaf, &mut out, n, &w[w_off..]);
        } else {
            radix8_last_pass_fused_aosoa::<true, S, F>(
                simd,
                micro_workspace,
                &mut out,
                n,
                &w[w_off..],
            );
        }
    } else if in_is_leaf {
        radix4_last_pass_fused_aosoa::<true, S, F>(simd, macro_leaf, &mut out, n, &w[w_off..]);
    } else {
        radix4_last_pass_fused_aosoa::<true, S, F>(simd, micro_workspace, &mut out, n, &w[w_off..]);
    }
}

/// Transpose one tile of micro-FFT outputs and store into the final output buffer.
#[inline(never)]
fn transpose_hybrid_tile<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    num_micro_ffts: usize,
    transpose_tile_r: &[F],
    transpose_tile_i: &[F],
    output: &mut ComplexOut<'_, F>,
    micro_fft_size: usize,
    micro_fft_size_padded: usize,
    tile_row_begin: usize,
    num_tile_rows: usize,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let lanes = F::LANES;

            let mut tile_col = 0usize;
            while tile_col < micro_fft_size {
                let mut tile_row = 0usize;
                while tile_row < num_tile_rows {
                    let tile_offset = tile_row * micro_fft_size_padded + tile_col;
                    let output_offset = tile_col * num_micro_ffts + tile_row_begin + tile_row;

                    if lanes == 4 {
                        let rr0 = F::Vec::load(simd, transpose_tile_r, tile_offset);
                        let rr1 = F::Vec::load(
                            simd,
                            transpose_tile_r,
                            tile_offset + micro_fft_size_padded,
                        );
                        let rr2 = F::Vec::load(
                            simd,
                            transpose_tile_r,
                            tile_offset + 2 * micro_fft_size_padded,
                        );
                        let rr3 = F::Vec::load(
                            simd,
                            transpose_tile_r,
                            tile_offset + 3 * micro_fft_size_padded,
                        );
                        let (r0, r1, r2, r3) = F::Vec::transpose_4x4(simd, rr0, rr1, rr2, rr3);

                        let ii0 = F::Vec::load(simd, transpose_tile_i, tile_offset);
                        let ii1 = F::Vec::load(
                            simd,
                            transpose_tile_i,
                            tile_offset + micro_fft_size_padded,
                        );
                        let ii2 = F::Vec::load(
                            simd,
                            transpose_tile_i,
                            tile_offset + 2 * micro_fft_size_padded,
                        );
                        let ii3 = F::Vec::load(
                            simd,
                            transpose_tile_i,
                            tile_offset + 3 * micro_fft_size_padded,
                        );
                        let (i0, i1, i2, i3) = F::Vec::transpose_4x4(simd, ii0, ii1, ii2, ii3);

                        F::Vec::store_complex::<IS_FORWARD>(simd, output, output_offset, r0, i0);
                        F::Vec::store_complex::<IS_FORWARD>(
                            simd,
                            output,
                            output_offset + num_micro_ffts,
                            r1,
                            i1,
                        );
                        F::Vec::store_complex::<IS_FORWARD>(
                            simd,
                            output,
                            output_offset + 2 * num_micro_ffts,
                            r2,
                            i2,
                        );
                        F::Vec::store_complex::<IS_FORWARD>(
                            simd,
                            output,
                            output_offset + 3 * num_micro_ffts,
                            r3,
                            i3,
                        );
                    } else {
                        // lanes == 2 (f64)
                        let rr0 = F::Vec::load(simd, transpose_tile_r, tile_offset);
                        let rr1 = F::Vec::load(
                            simd,
                            transpose_tile_r,
                            tile_offset + micro_fft_size_padded,
                        );
                        let r0 = rr0.interleave_low(rr1);
                        let r1 = rr0.interleave_high(rr1);

                        let ii0 = F::Vec::load(simd, transpose_tile_i, tile_offset);
                        let ii1 = F::Vec::load(
                            simd,
                            transpose_tile_i,
                            tile_offset + micro_fft_size_padded,
                        );
                        let i0 = ii0.interleave_low(ii1);
                        let i1 = ii0.interleave_high(ii1);

                        F::Vec::store_complex::<IS_FORWARD>(simd, output, output_offset, r0, i0);
                        F::Vec::store_complex::<IS_FORWARD>(
                            simd,
                            output,
                            output_offset + num_micro_ffts,
                            r1,
                            i1,
                        );
                    }

                    tile_row += lanes;
                }
                tile_col += lanes;
            }
        },
    )
}

/// Execute CFFT (pure Stockham for L1/L2 sizes, Bailey 4-step batched AoSoA for large sizes).
#[inline(always)]
pub(crate) fn execute_cfft<const IS_FORWARD: bool, S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    state: &mut CfftState<F>,
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    if let Some(bailey) = state.bailey.as_mut() {
        if S::USE_256 {
            execute_bailey_cfft::<IS_FORWARD, S, F, F::Vec256>(simd, bailey, input, output);
        } else {
            execute_bailey_cfft::<IS_FORWARD, S, F, F::Vec>(simd, bailey, input, output);
        }
        return;
    }
    if state.num_macro_stages == 0 {
        if S::USE_256 && state.micro_order >= 6 {
            match state.micro_order {
                6 => {
                    execute_cfft_order_6_256::<IS_FORWARD, S, F, F::Vec256>(
                        simd,
                        &state.micro_w,
                        input,
                        output,
                    );
                }
                7 => {
                    execute_cfft_order_7_256::<IS_FORWARD, S, F, F::Vec256>(
                        simd, state, input, output,
                    );
                }
                8 => {
                    if F::IS_F32 {
                        execute_cfft_order_8_256::<IS_FORWARD, S, F, F::Vec256>(
                            simd, state, input, output,
                        );
                    } else {
                        execute_cfft_l1_256::<8, IS_FORWARD, S, F, F::Vec256>(
                            simd, state, input, output,
                        );
                    }
                }
                9 => {
                    execute_cfft_l1_256::<9, IS_FORWARD, S, F, F::Vec256>(
                        simd, state, input, output,
                    );
                }
                _ => {
                    execute_stockham_cfft_256::<IS_FORWARD, S, F, F::Vec256>(
                        simd, state, input, output,
                    );
                }
            }
        } else {
            execute_stockham_cfft::<IS_FORWARD, S, F>(simd, state, input, output);
        }
        return;
    }
    execute_hybrid_cfft::<IS_FORWARD, S, F>(simd, state, input, output);
}

#[inline(never)]
fn execute_hybrid_cfft<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    state: &mut CfftState<F>,
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    simd.vectorize(
        #[inline(always)]
        || {
            // 1. Macro Cooley-Tukey DIF stages into workspace[..2 * macro_stride].
            let two_macro = 2 * state.macro_stride;
            let (macro_ws, rest) = state.workspace.split_at_mut(two_macro);

            radix4_first_pass_dif_fused_aosoa::<IS_FORWARD, S, F>(
                simd,
                input,
                macro_ws,
                state.cfft_size,
                &state.macro_w,
            );
            if state.num_macro_stages > 1 {
                let width = state.cfft_size >> 4;
                let w_off = state.macro_stages[0].w_stride;
                radix4_dif_aosoa_depth_first::<S, F>(
                    simd,
                    macro_ws,
                    state.cfft_size,
                    width,
                    &state.macro_w[w_off..],
                    &state.macro_stages[1..],
                );
            }

            // 2. Micro Stockham FFTs + tiled SIMD transpose.
            let micro_fft_size = 1usize << state.micro_order;
            let micro_fft_size_padded = micro_fft_size + get_transpose_padding::<F>();
            let tile_stride = state.transpose_tile_stride;

            let (transpose_tile_r, rest2) = rest.split_at_mut(tile_stride);
            let (transpose_tile_i, micro_ws) = rest2.split_at_mut(tile_stride);

            let mut tile_row_begin = 0usize;
            while tile_row_begin < state.num_micro_ffts {
                let tile_row_end =
                    (tile_row_begin + K_HYBRID_TRANSPOSE_TILE_ROWS).min(state.num_micro_ffts);
                let num_tile_rows = tile_row_end - tile_row_begin;

                for tile_row in 0..num_tile_rows {
                    let output_row = tile_row_begin + tile_row;
                    let macro_leaf_index = state.radix4_digit_reversal[output_row];
                    let leaf_start = 2 * macro_leaf_index * micro_fft_size;
                    let leaf_end = leaf_start + 2 * micro_fft_size;

                    let row_start = tile_row * micro_fft_size_padded;
                    let row_end = row_start + micro_fft_size;

                    execute_stockham_micro::<S, F>(
                        simd,
                        state.micro_order,
                        &state.micro_stages,
                        &state.micro_w,
                        &state.micro_w_strides,
                        &mut macro_ws[leaf_start..leaf_end],
                        micro_ws,
                        &mut transpose_tile_r[row_start..row_end],
                        &mut transpose_tile_i[row_start..row_end],
                    );
                }

                transpose_hybrid_tile::<IS_FORWARD, S, F>(
                    simd,
                    state.num_micro_ffts,
                    transpose_tile_r,
                    transpose_tile_i,
                    output,
                    micro_fft_size,
                    micro_fft_size_padded,
                    tile_row_begin,
                    num_tile_rows,
                );

                tile_row_begin = tile_row_end;
            }
        },
    )
}

/// In-place RFFT forward post-processing directly on the `N/2 + 1` complex output buffer.
/// Eliminates the separate `rfft_buf_re`/`rfft_buf_im` copy (matching `execute_rfft_forward_post_inplace`).
#[inline(never)]
pub(crate) fn execute_rfft_forward_post_inplace<
    S: Simd,
    F: crate::types::Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    output: &mut ComplexOut<'_, F>,
    cfft_order: usize,
    w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let cfft_size = 1usize << cfft_order;
            let (r0, i0) = output.load_scalar::<true>(0);
            output.store_scalar::<true>(0, r0 + i0, F::ZERO);
            output.store_scalar::<true>(cfft_size, r0 - i0, F::ZERO);

            let num_elements = cfft_size >> 1;
            if num_elements == 0 {
                return;
            }

            let step = rfft_lanes_for_order(cfft_order, V::LANES);
            let lanes = V::LANES;

            if step == lanes {
                let num_blocks = num_elements / lanes;
                let pair = lanes << 1;

                #[inline(always)]
                fn rfft_inplace_butterfly<S: Simd, F: crate::types::Float, V: SimdVec<S, F>>(
                    simd: S,
                    r1: V,
                    i1: V,
                    r2_raw: V,
                    i2_raw: V,
                    wb: &[F],
                ) -> ((V, V), (V, V)) {
                    let lanes = V::LANES;
                    let r2 = r2_raw.reverse(simd);
                    let i2 = i2_raw.reverse(simd);
                    let (wc_s, ws_s) = wb.split_at(lanes);
                    let wc = V::load_slice(simd, wc_s);
                    let ws = V::load_slice(simd, ws_s);
                    let si = i1 + i2;
                    let dr = r1 - r2;
                    let xr_k = dr.nmadd(ws, si.madd(wc, r1));
                    let xi_k = dr.nmadd(wc, si.nmadd(ws, i1));
                    let xr_m = dr.madd(ws, si.nmadd(wc, r2));
                    let xi_m = dr.nmadd(wc, si.nmadd(ws, i2));
                    ((xr_k, xi_k), (xr_m.reverse(simd), xi_m.reverse(simd)))
                }

                let disjoint_blocks = num_blocks - 1;
                let disjoint_elems = disjoint_blocks * lanes;
                if disjoint_blocks > 0 {
                    let w_all = &w[..disjoint_blocks * pair];
                    match output {
                        ComplexOut::AoS(s) => {
                            let (left_part, right_part) = s[..cfft_size].split_at_mut(num_elements);
                            let out_l = &mut left_part[1..1 + disjoint_elems];
                            let out_r = &mut right_part[num_elements - disjoint_elems..];
                            for ((dl, dr), wb) in out_l
                                .chunks_exact_mut(lanes)
                                .zip(out_r.chunks_exact_mut(lanes).rev())
                                .zip(w_all.chunks_exact(pair))
                            {
                                let (r1, i1) = V::load_aos_slice::<true>(simd, dl);
                                let (r2, i2) = V::load_aos_slice::<true>(simd, dr);
                                let ((xr_k, xi_k), (xr_m, xi_m)) =
                                    rfft_inplace_butterfly::<S, F, V>(simd, r1, i1, r2, i2, wb);
                                xr_k.store_aos_slice::<true>(xi_k, dl);
                                xr_m.store_aos_slice::<true>(xi_m, dr);
                            }
                        }
                        ComplexOut::SoA(out_re, out_im) => {
                            let (re_l_part, re_r_part) =
                                out_re[..cfft_size].split_at_mut(num_elements);
                            let (im_l_part, im_r_part) =
                                out_im[..cfft_size].split_at_mut(num_elements);
                            let re_l = &mut re_l_part[1..1 + disjoint_elems];
                            let re_r = &mut re_r_part[num_elements - disjoint_elems..];
                            let im_l = &mut im_l_part[1..1 + disjoint_elems];
                            let im_r = &mut im_r_part[num_elements - disjoint_elems..];
                            for ((((dr_l, di_l), dr_r), di_r), wb) in re_l
                                .chunks_exact_mut(lanes)
                                .zip(im_l.chunks_exact_mut(lanes))
                                .zip(re_r.chunks_exact_mut(lanes).rev())
                                .zip(im_r.chunks_exact_mut(lanes).rev())
                                .zip(w_all.chunks_exact(pair))
                            {
                                let r1 = V::load_slice(simd, dr_l);
                                let i1 = V::load_slice(simd, di_l);
                                let r2 = V::load_slice(simd, dr_r);
                                let i2 = V::load_slice(simd, di_r);
                                let ((xr_k, xi_k), (xr_m, xi_m)) =
                                    rfft_inplace_butterfly::<S, F, V>(simd, r1, i1, r2, i2, wb);
                                xr_k.store_slice_at(dr_l);
                                xi_k.store_slice_at(di_l);
                                xr_m.store_slice_at(dr_r);
                                xi_m.store_slice_at(di_r);
                            }
                        }
                        ComplexOut::Interleaved(s) => {
                            let (left_part, right_part) =
                                s[..cfft_size << 1].split_at_mut(num_elements << 1);
                            let out_l = &mut left_part[2..2 + (disjoint_elems << 1)];
                            let out_r = &mut right_part[(num_elements - disjoint_elems) << 1..];
                            for ((dl, dr), wb) in out_l
                                .chunks_exact_mut(pair)
                                .zip(out_r.chunks_exact_mut(pair).rev())
                                .zip(w_all.chunks_exact(pair))
                            {
                                let (r1, i1) = V::load_interleaved_slice::<true>(simd, dl);
                                let (r2, i2) = V::load_interleaved_slice::<true>(simd, dr);
                                let ((xr_k, xi_k), (xr_m, xi_m)) =
                                    rfft_inplace_butterfly::<S, F, V>(simd, r1, i1, r2, i2, wb);
                                xr_k.store_interleaved_slice::<true>(xi_k, dl);
                                xr_m.store_interleaved_slice::<true>(xi_m, dr);
                            }
                        }
                    }
                }

                // Single center block overlapping at `num_elements` (`cfft_size / 2`).
                let b = disjoint_blocks;
                let k = b * lanes + 1;
                let mirror = cfft_size - k - lanes + 1;
                let (r1, i1) = V::load_complex_out::<true>(simd, output, k);
                let (r2, i2) = V::load_complex_out::<true>(simd, output, mirror);
                let ((xr_k, xi_k), (xr_m, xi_m)) = rfft_inplace_butterfly::<S, F, V>(
                    simd,
                    r1,
                    i1,
                    r2,
                    i2,
                    &w[b * pair..(b + 1) * pair],
                );
                V::store_complex::<true>(simd, output, k, xr_k, xi_k);
                V::store_complex::<true>(simd, output, mirror, xr_m, xi_m);
            } else {
                rfft_forward_post_inplace_small(output, cfft_size, num_elements, step, w);
            }
        },
    )
}

/// RFFT forward post-processing: SoA half-size CFFT output -> `N/2 + 1` complex bins.
#[inline(never)]
pub(crate) fn execute_rfft_forward_post<S: Simd, F: crate::types::Float, V: SimdVec<S, F>>(
    simd: S,
    in_re: &[F],
    in_im: &[F],
    output: &mut ComplexOut<'_, F>,
    cfft_order: usize,
    w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let cfft_size = 1usize << cfft_order;
            let r0 = in_re[0];
            let i0 = in_im[0];
            output.store_scalar::<true>(0, r0 + i0, F::ZERO);
            output.store_scalar::<true>(cfft_size, r0 - i0, F::ZERO);

            let num_elements = cfft_size >> 1;
            if num_elements == 0 {
                return;
            }

            let step = rfft_lanes_for_order(cfft_order, V::LANES);
            let lanes = V::LANES;

            if step == lanes {
                let num_blocks = num_elements / lanes;
                let pair = lanes << 1;

                #[inline(always)]
                fn rfft_fwd_butterfly<S: Simd, F: crate::types::Float, V: SimdVec<S, F>>(
                    simd: S,
                    r1_s: &[F],
                    i1_s: &[F],
                    r2_s: &[F],
                    i2_s: &[F],
                    wb: &[F],
                ) -> ((V, V), (V, V)) {
                    let lanes = V::LANES;
                    let r1 = V::load_slice(simd, r1_s);
                    let i1 = V::load_slice(simd, i1_s);
                    let r2 = V::load_slice(simd, r2_s).reverse(simd);
                    let i2 = V::load_slice(simd, i2_s).reverse(simd);
                    let (wc_s, ws_s) = wb.split_at(lanes);
                    let wc = V::load_slice(simd, wc_s);
                    let ws = V::load_slice(simd, ws_s);
                    let si = i1 + i2;
                    let dr = r1 - r2;
                    let xr_k = dr.nmadd(ws, si.madd(wc, r1));
                    let xi_k = dr.nmadd(wc, si.nmadd(ws, i1));
                    let xr_m = dr.madd(ws, si.nmadd(wc, r2));
                    let xi_m = dr.nmadd(wc, si.nmadd(ws, i2));
                    ((xr_k, xi_k), (xr_m.reverse(simd), xi_m.reverse(simd)))
                }

                // Disjoint prefix/suffix blocks (0..num_blocks - 1): zero bounds checks!
                let disjoint_blocks = num_blocks - 1;
                let disjoint_elems = disjoint_blocks * lanes;
                if disjoint_blocks > 0 {
                    let r1_all = &in_re[1..1 + disjoint_elems];
                    let i1_all = &in_im[1..1 + disjoint_elems];
                    let r2_all = &in_re[cfft_size - disjoint_elems..cfft_size];
                    let i2_all = &in_im[cfft_size - disjoint_elems..cfft_size];
                    let w_all = &w[..disjoint_blocks * pair];

                    match output {
                        ComplexOut::AoS(s) => {
                            let (left_part, right_part) = s[..cfft_size].split_at_mut(num_elements);
                            let out_l = &mut left_part[1..1 + disjoint_elems];
                            let out_r = &mut right_part[num_elements - disjoint_elems..];
                            for ((((((r1_s, i1_s), r2_s), i2_s), wb), dl), dr) in r1_all
                                .chunks_exact(lanes)
                                .zip(i1_all.chunks_exact(lanes))
                                .zip(r2_all.chunks_exact(lanes).rev())
                                .zip(i2_all.chunks_exact(lanes).rev())
                                .zip(w_all.chunks_exact(pair))
                                .zip(out_l.chunks_exact_mut(lanes))
                                .zip(out_r.chunks_exact_mut(lanes).rev())
                            {
                                let ((xr_k, xi_k), (xr_m, xi_m)) =
                                    rfft_fwd_butterfly::<S, F, V>(simd, r1_s, i1_s, r2_s, i2_s, wb);
                                xr_k.store_aos_slice::<true>(xi_k, dl);
                                xr_m.store_aos_slice::<true>(xi_m, dr);
                            }
                        }
                        ComplexOut::SoA(out_re, out_im) => {
                            let (re_l_part, re_r_part) =
                                out_re[..cfft_size].split_at_mut(num_elements);
                            let (im_l_part, im_r_part) =
                                out_im[..cfft_size].split_at_mut(num_elements);
                            let re_l = &mut re_l_part[1..1 + disjoint_elems];
                            let re_r = &mut re_r_part[num_elements - disjoint_elems..];
                            let im_l = &mut im_l_part[1..1 + disjoint_elems];
                            let im_r = &mut im_r_part[num_elements - disjoint_elems..];
                            for (
                                (((((((r1_s, i1_s), r2_s), i2_s), wb), dr_l), di_l), dr_r),
                                di_r,
                            ) in r1_all
                                .chunks_exact(lanes)
                                .zip(i1_all.chunks_exact(lanes))
                                .zip(r2_all.chunks_exact(lanes).rev())
                                .zip(i2_all.chunks_exact(lanes).rev())
                                .zip(w_all.chunks_exact(pair))
                                .zip(re_l.chunks_exact_mut(lanes))
                                .zip(im_l.chunks_exact_mut(lanes))
                                .zip(re_r.chunks_exact_mut(lanes).rev())
                                .zip(im_r.chunks_exact_mut(lanes).rev())
                            {
                                let ((xr_k, xi_k), (xr_m, xi_m)) =
                                    rfft_fwd_butterfly::<S, F, V>(simd, r1_s, i1_s, r2_s, i2_s, wb);
                                xr_k.store_slice_at(dr_l);
                                xi_k.store_slice_at(di_l);
                                xr_m.store_slice_at(dr_r);
                                xi_m.store_slice_at(di_r);
                            }
                        }
                        ComplexOut::Interleaved(s) => {
                            let (left_part, right_part) =
                                s[..cfft_size << 1].split_at_mut(num_elements << 1);
                            let out_l = &mut left_part[2..2 + (disjoint_elems << 1)];
                            let out_r = &mut right_part[(num_elements - disjoint_elems) << 1..];
                            for ((((((r1_s, i1_s), r2_s), i2_s), wb), dl), dr) in r1_all
                                .chunks_exact(lanes)
                                .zip(i1_all.chunks_exact(lanes))
                                .zip(r2_all.chunks_exact(lanes).rev())
                                .zip(i2_all.chunks_exact(lanes).rev())
                                .zip(w_all.chunks_exact(pair))
                                .zip(out_l.chunks_exact_mut(pair))
                                .zip(out_r.chunks_exact_mut(pair).rev())
                            {
                                let ((xr_k, xi_k), (xr_m, xi_m)) =
                                    rfft_fwd_butterfly::<S, F, V>(simd, r1_s, i1_s, r2_s, i2_s, wb);
                                xr_k.store_interleaved_slice::<true>(xi_k, dl);
                                xr_m.store_interleaved_slice::<true>(xi_m, dr);
                            }
                        }
                    }
                }

                // Single center block overlapping at `num_elements` (`cfft_size / 2`).
                let b = disjoint_blocks;
                let k = b * lanes + 1;
                let mirror = cfft_size - k - lanes + 1;
                let ((xr_k, xi_k), (xr_m, xi_m)) = rfft_fwd_butterfly::<S, F, V>(
                    simd,
                    &in_re[k..k + lanes],
                    &in_im[k..k + lanes],
                    &in_re[mirror..mirror + lanes],
                    &in_im[mirror..mirror + lanes],
                    &w[b * pair..(b + 1) * pair],
                );
                V::store_complex::<true>(simd, output, k, xr_k, xi_k);
                V::store_complex::<true>(simd, output, mirror, xr_m, xi_m);
            } else {
                rfft_forward_post_small(in_re, in_im, output, cfft_size, num_elements, step, w);
            }
        },
    )
}

/// RFFT backward pre-processing: `N/2 + 1` complex bins -> SoA half-size CFFT input.
#[inline(never)]
pub(crate) fn execute_rfft_backward_pre<S: Simd, F: crate::types::Float, V: SimdVec<S, F>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_re: &mut [F],
    out_im: &mut [F],
    cfft_order: usize,
    w: &[F],
) {
    simd.vectorize(
        #[inline(always)]
        || {
            let cfft_size = 1usize << cfft_order;
            let (r0, _) = input.load_scalar::<true>(0);
            let (r_nyq, _) = input.load_scalar::<true>(cfft_size);
            out_re[0] = (r0 + r_nyq) * F::HALF;
            out_im[0] = (r0 - r_nyq) * F::HALF;

            let num_elements = cfft_size >> 1;
            if num_elements == 0 {
                return;
            }

            let step = rfft_lanes_for_order(cfft_order, V::LANES);
            let lanes = V::LANES;

            if step == lanes {
                let num_blocks = num_elements / lanes;
                let pair = lanes << 1;

                #[inline(always)]
                fn rfft_bwd_butterfly<S: Simd, F: crate::types::Float, V: SimdVec<S, F>>(
                    simd: S,
                    r1: V,
                    i1: V,
                    r2_raw: V,
                    i2_raw: V,
                    wb: &[F],
                ) -> ((V, V), (V, V)) {
                    let lanes = V::LANES;
                    let r2 = r2_raw.reverse(simd);
                    let i2 = i2_raw.reverse(simd);
                    let (wc_s, ws_s) = wb.split_at(lanes);
                    let wc = V::load_slice(simd, wc_s);
                    let ws = V::load_slice(simd, ws_s);
                    let si = i1 + i2;
                    let dr = r1 - r2;
                    let zr_k = dr.nmadd(ws, si.nmadd(wc, r1));
                    let zi_k = dr.madd(wc, si.nmadd(ws, i1));
                    let zr_m = dr.madd(ws, si.madd(wc, r2));
                    let zi_m = dr.madd(wc, si.nmadd(ws, i2));
                    ((zr_k, zi_k), (zr_m.reverse(simd), zi_m.reverse(simd)))
                }

                let disjoint_blocks = num_blocks - 1;
                let disjoint_elems = disjoint_blocks * lanes;
                if disjoint_blocks > 0 {
                    let (re_l_part, re_r_part) = out_re[..cfft_size].split_at_mut(num_elements);
                    let (im_l_part, im_r_part) = out_im[..cfft_size].split_at_mut(num_elements);
                    let re_l = &mut re_l_part[1..1 + disjoint_elems];
                    let re_r = &mut re_r_part[num_elements - disjoint_elems..];
                    let im_l = &mut im_l_part[1..1 + disjoint_elems];
                    let im_r = &mut im_r_part[num_elements - disjoint_elems..];
                    let w_all = &w[..disjoint_blocks * pair];

                    match input {
                        ComplexIn::AoS(s) => {
                            let in_l = &s[1..1 + disjoint_elems];
                            let in_r = &s[cfft_size - disjoint_elems..cfft_size];
                            for ((((((sl, sr), wb), dr_l), di_l), dr_r), di_r) in in_l
                                .chunks_exact(lanes)
                                .zip(in_r.chunks_exact(lanes).rev())
                                .zip(w_all.chunks_exact(pair))
                                .zip(re_l.chunks_exact_mut(lanes))
                                .zip(im_l.chunks_exact_mut(lanes))
                                .zip(re_r.chunks_exact_mut(lanes).rev())
                                .zip(im_r.chunks_exact_mut(lanes).rev())
                            {
                                let (r1, i1) = V::load_aos_slice::<true>(simd, sl);
                                let (r2, i2) = V::load_aos_slice::<true>(simd, sr);
                                let ((zr_k, zi_k), (zr_m, zi_m)) =
                                    rfft_bwd_butterfly::<S, F, V>(simd, r1, i1, r2, i2, wb);
                                zr_k.store_slice_at(dr_l);
                                zi_k.store_slice_at(di_l);
                                zr_m.store_slice_at(dr_r);
                                zi_m.store_slice_at(di_r);
                            }
                        }
                        ComplexIn::SoA(in_re, in_im) => {
                            let r1_all = &in_re[1..1 + disjoint_elems];
                            let i1_all = &in_im[1..1 + disjoint_elems];
                            let r2_all = &in_re[cfft_size - disjoint_elems..cfft_size];
                            let i2_all = &in_im[cfft_size - disjoint_elems..cfft_size];
                            for (
                                (((((((r1_s, i1_s), r2_s), i2_s), wb), dr_l), di_l), dr_r),
                                di_r,
                            ) in r1_all
                                .chunks_exact(lanes)
                                .zip(i1_all.chunks_exact(lanes))
                                .zip(r2_all.chunks_exact(lanes).rev())
                                .zip(i2_all.chunks_exact(lanes).rev())
                                .zip(w_all.chunks_exact(pair))
                                .zip(re_l.chunks_exact_mut(lanes))
                                .zip(im_l.chunks_exact_mut(lanes))
                                .zip(re_r.chunks_exact_mut(lanes).rev())
                                .zip(im_r.chunks_exact_mut(lanes).rev())
                            {
                                let r1 = V::load_slice(simd, r1_s);
                                let i1 = V::load_slice(simd, i1_s);
                                let r2 = V::load_slice(simd, r2_s);
                                let i2 = V::load_slice(simd, i2_s);
                                let ((zr_k, zi_k), (zr_m, zi_m)) =
                                    rfft_bwd_butterfly::<S, F, V>(simd, r1, i1, r2, i2, wb);
                                zr_k.store_slice_at(dr_l);
                                zi_k.store_slice_at(di_l);
                                zr_m.store_slice_at(dr_r);
                                zi_m.store_slice_at(di_r);
                            }
                        }
                        ComplexIn::Interleaved(s) => {
                            let in_l = &s[2..2 + (disjoint_elems << 1)];
                            let in_r = &s[(cfft_size - disjoint_elems) << 1..cfft_size << 1];
                            for ((((((sl, sr), wb), dr_l), di_l), dr_r), di_r) in in_l
                                .chunks_exact(pair)
                                .zip(in_r.chunks_exact(pair).rev())
                                .zip(w_all.chunks_exact(pair))
                                .zip(re_l.chunks_exact_mut(lanes))
                                .zip(im_l.chunks_exact_mut(lanes))
                                .zip(re_r.chunks_exact_mut(lanes).rev())
                                .zip(im_r.chunks_exact_mut(lanes).rev())
                            {
                                let (r1, i1) = V::load_interleaved_slice::<true>(simd, sl);
                                let (r2, i2) = V::load_interleaved_slice::<true>(simd, sr);
                                let ((zr_k, zi_k), (zr_m, zi_m)) =
                                    rfft_bwd_butterfly::<S, F, V>(simd, r1, i1, r2, i2, wb);
                                zr_k.store_slice_at(dr_l);
                                zi_k.store_slice_at(di_l);
                                zr_m.store_slice_at(dr_r);
                                zi_m.store_slice_at(di_r);
                            }
                        }
                    }
                }

                // Single center block overlapping at `num_elements` (`cfft_size / 2`).
                let b = disjoint_blocks;
                let k = b * lanes + 1;
                let mirror = cfft_size - k - lanes + 1;
                let (r1, i1) = V::load_complex::<true>(simd, input, k);
                let (r2, i2) = V::load_complex::<true>(simd, input, mirror);
                let ((zr_k, zi_k), (zr_m, zi_m)) = rfft_bwd_butterfly::<S, F, V>(
                    simd,
                    r1,
                    i1,
                    r2,
                    i2,
                    &w[b * pair..(b + 1) * pair],
                );
                zr_k.store(out_re, k);
                zi_k.store(out_im, k);
                zr_m.store(out_re, mirror);
                zi_m.store(out_im, mirror);
            } else {
                rfft_backward_pre_small(input, out_re, out_im, cfft_size, num_elements, step, w);
            }
        },
    )
}

/// RFFT forward squared-magnitude post-processing: SoA CFFT output -> `N/2 + 1` real magnitudes^2.
#[inline(always)]
pub(crate) fn execute_rfft_forward_sqr_mag_post<
    S: Simd,
    F: crate::types::Float,
    V: SimdVec<S, F>,
>(
    simd: S,
    in_re: &[F],
    in_im: &[F],
    output: &mut [F],
    cfft_order: usize,
    w: &[F],
) {
    let cfft_size = 1usize << cfft_order;
    let r0 = in_re[0];
    let i0 = in_im[0];
    let dc = r0 + i0;
    let nyq = r0 - i0;
    output[0] = dc * dc;
    output[cfft_size] = nyq * nyq;

    let num_elements = cfft_size >> 1;
    if num_elements == 0 {
        return;
    }

    let step = rfft_lanes_for_order(cfft_order, V::LANES);
    let lanes = V::LANES;

    if step == lanes {
        let num_blocks = num_elements.div_ceil(lanes);
        let pair = lanes << 1;
        let disjoint_blocks = num_blocks.saturating_sub(1);
        let disjoint_elems = disjoint_blocks * lanes;

        if disjoint_blocks > 0 {
            let r1_all = &in_re[1..1 + disjoint_elems];
            let i1_all = &in_im[1..1 + disjoint_elems];
            let r2_all = &in_re[cfft_size - disjoint_elems..cfft_size];
            let i2_all = &in_im[cfft_size - disjoint_elems..cfft_size];
            let w_all = &w[..disjoint_blocks * pair];
            let (out_lo, out_hi) = output.split_at_mut(cfft_size - disjoint_elems);
            let dst_l = &mut out_lo[1..1 + disjoint_elems];
            let dst_r = &mut out_hi[..disjoint_elems];

            for ((((((r1_s, i1_s), r2_s), i2_s), wb), dl), dr_out) in r1_all
                .chunks_exact(lanes)
                .zip(i1_all.chunks_exact(lanes))
                .zip(r2_all.chunks_exact(lanes).rev())
                .zip(i2_all.chunks_exact(lanes).rev())
                .zip(w_all.chunks_exact(pair))
                .zip(dst_l.chunks_exact_mut(lanes))
                .zip(dst_r.chunks_exact_mut(lanes).rev())
            {
                let (wc_s, ws_s) = wb.split_at(lanes);
                let r1 = V::load_slice(simd, r1_s);
                let i1 = V::load_slice(simd, i1_s);
                let r2 = V::load_slice(simd, r2_s).reverse(simd);
                let i2 = V::load_slice(simd, i2_s).reverse(simd);
                let wc = V::load_slice(simd, wc_s);
                let ws = V::load_slice(simd, ws_s);

                let si = i1 + i2;
                let dr = r1 - r2;

                let xr_k = dr.nmadd(ws, si.madd(wc, r1));
                let xi_k = dr.nmadd(wc, si.nmadd(ws, i1));
                let xr_m = dr.madd(ws, si.nmadd(wc, r2));
                let xi_m = dr.nmadd(wc, si.nmadd(ws, i2));

                let mag2_k = xr_k.madd(xr_k, xi_k * xi_k);
                let mag2_m = xr_m.madd(xr_m, xi_m * xi_m);

                mag2_k.store_slice_at(dl);
                mag2_m.reverse(simd).store_slice_at(dr_out);
            }
        }

        // Single center block overlapping at `num_elements` (`cfft_size / 2`).
        let b = disjoint_blocks;
        let k = b * lanes + 1;
        let mirror = cfft_size - k - lanes + 1;

        let r1 = V::load(simd, in_re, k);
        let i1 = V::load(simd, in_im, k);
        let r2 = V::load(simd, in_re, mirror).reverse(simd);
        let i2 = V::load(simd, in_im, mirror).reverse(simd);

        let wc = V::load(simd, w, b * pair);
        let ws = V::load(simd, w, b * pair + lanes);

        let si = i1 + i2;
        let dr = r1 - r2;

        let xr_k = dr.nmadd(ws, si.madd(wc, r1));
        let xi_k = dr.nmadd(wc, si.nmadd(ws, i1));
        let xr_m = dr.madd(ws, si.nmadd(wc, r2));
        let xi_m = dr.nmadd(wc, si.nmadd(ws, i2));

        let mag2_k = xr_k.madd(xr_k, xi_k * xi_k);
        let mag2_m = xr_m.madd(xr_m, xi_m * xi_m);

        mag2_k.store(output, k);
        mag2_m.reverse(simd).store(output, mirror);
    } else {
        let num_blocks = num_elements.div_ceil(step);
        for b in 0..num_blocks {
            for l in 0..step {
                let k = b * step + l + 1;
                if k > num_elements {
                    continue;
                }
                let mirror = cfft_size - k;
                let r1 = in_re[k];
                let i1 = in_im[k];
                let r2 = in_re[mirror];
                let i2 = in_im[mirror];
                let wc = w[b * step * 2 + l];
                let ws = w[b * step * 2 + step + l];

                let si = i1 + i2;
                let dr = r1 - r2;

                let xr_k = (r1 + si * wc) - dr * ws;
                let xi_k = (i1 - si * ws) - dr * wc;
                let xr_m = (r2 - si * wc) + dr * ws;
                let xi_m = (i2 - si * ws) - dr * wc;

                output[k] = xr_k * xr_k + xi_k * xi_k;
                output[mirror] = xr_m * xr_m + xi_m * xi_m;
            }
        }
    }
}

/// Spectrum input for fused RFFT convolution.
pub(crate) enum SpectrumIn<'a, F> {
    Complex(ComplexIn<'a, F>),
    Real(&'a [F]),
}

/// Fused RFFT forward post-processing + spectral multiplication + backward pre-processing.
#[inline(always)]
pub(crate) fn execute_rfft_convolve<S: Simd, F: crate::types::Float, V: SimdVec<S, F>>(
    simd: S,
    buf_re: &mut [F],
    buf_im: &mut [F],
    spectrum: &SpectrumIn<'_, F>,
    cfft_order: usize,
    w: &[F],
) {
    let m = 1usize << cfft_order;
    let spec_real_at = |k: usize| -> F {
        match spectrum {
            SpectrumIn::Real(s) => s[k],
            SpectrumIn::Complex(c) => c.load_scalar::<true>(k).0,
        }
    };

    let r0 = buf_re[0];
    let i0 = buf_im[0];
    let dc = (r0 + i0) * spec_real_at(0);
    let nyq = (r0 - i0) * spec_real_at(m);
    buf_re[0] = (dc + nyq) * F::HALF;
    buf_im[0] = (dc - nyq) * F::HALF;

    let num_elements = m >> 1;
    if num_elements == 0 {
        return;
    }

    let step = rfft_lanes_for_order(cfft_order, V::LANES);
    let lanes = V::LANES;

    if step == lanes {
        let num_blocks = num_elements.div_ceil(lanes);
        let pair = lanes << 1;
        let disjoint_blocks = num_blocks.saturating_sub(1);
        let disjoint_elems = disjoint_blocks * lanes;

        if disjoint_blocks > 0 {
            let (re_lo, re_hi) = buf_re.split_at_mut(m - disjoint_elems);
            let (im_lo, im_hi) = buf_im.split_at_mut(m - disjoint_elems);
            let re_l = &mut re_lo[1..1 + disjoint_elems];
            let re_r = &mut re_hi[..disjoint_elems];
            let im_l = &mut im_lo[1..1 + disjoint_elems];
            let im_r = &mut im_hi[..disjoint_elems];
            let w_all = &w[..disjoint_blocks * pair];

            match spectrum {
                SpectrumIn::Real(spec) => {
                    let s_l = &spec[1..1 + disjoint_elems];
                    let s_r = &spec[m - disjoint_elems..m];
                    for ((((((r1_s, i1_s), r2_s), i2_s), wb), h1_s), h2_s) in re_l
                        .chunks_exact_mut(lanes)
                        .zip(im_l.chunks_exact_mut(lanes))
                        .zip(re_r.chunks_exact_mut(lanes).rev())
                        .zip(im_r.chunks_exact_mut(lanes).rev())
                        .zip(w_all.chunks_exact(pair))
                        .zip(s_l.chunks_exact(lanes))
                        .zip(s_r.chunks_exact(lanes).rev())
                    {
                        let (wc_s, ws_s) = wb.split_at(lanes);
                        let r1 = V::load_slice(simd, r1_s);
                        let i1 = V::load_slice(simd, i1_s);
                        let r2 = V::load_slice(simd, r2_s).reverse(simd);
                        let i2 = V::load_slice(simd, i2_s).reverse(simd);
                        let wc = V::load_slice(simd, wc_s);
                        let ws = V::load_slice(simd, ws_s);
                        let h1r = V::load_slice(simd, h1_s);
                        let h2r = V::load_slice(simd, h2_s).reverse(simd);

                        let dr = h1r - h2r;
                        let ar = ws.nmadd(dr, h1r);
                        let br = ws.madd(dr, h2r);
                        let cr = wc * dr;

                        let o1r = cr.madd(i2, ar * r1);
                        let o1i = cr.madd(r2, ar * i1);
                        let o2r = cr.madd(i1, br * r2);
                        let o2i = cr.madd(r1, br * i2);

                        o1r.store_slice_at(r1_s);
                        o1i.store_slice_at(i1_s);
                        o2r.reverse(simd).store_slice_at(r2_s);
                        o2i.reverse(simd).store_slice_at(i2_s);
                    }
                }
                SpectrumIn::Complex(spec) => {
                    for (b, ((((r1_s, i1_s), r2_s), i2_s), wb)) in re_l
                        .chunks_exact_mut(lanes)
                        .zip(im_l.chunks_exact_mut(lanes))
                        .zip(re_r.chunks_exact_mut(lanes).rev())
                        .zip(im_r.chunks_exact_mut(lanes).rev())
                        .zip(w_all.chunks_exact(pair))
                        .enumerate()
                    {
                        let k = b * lanes + 1;
                        let mirror = m - k - lanes + 1;
                        let (wc_s, ws_s) = wb.split_at(lanes);
                        let r1 = V::load_slice(simd, r1_s);
                        let i1 = V::load_slice(simd, i1_s);
                        let r2 = V::load_slice(simd, r2_s).reverse(simd);
                        let i2 = V::load_slice(simd, i2_s).reverse(simd);
                        let wc = V::load_slice(simd, wc_s);
                        let ws = V::load_slice(simd, ws_s);
                        let (h1r, h1i) = V::load_complex::<true>(simd, spec, k);
                        let (h2r_raw, h2i_raw) = V::load_complex::<true>(simd, spec, mirror);
                        let h2r = h2r_raw.reverse(simd);
                        let h2i = h2i_raw.reverse(simd);

                        let dr = h1r - h2r;
                        let ar = ws.nmadd(dr, h1r);
                        let br = ws.madd(dr, h2r);
                        let cr = wc * dr;

                        let mut o1r = cr.madd(i2, ar * r1);
                        let mut o1i = cr.madd(r2, ar * i1);
                        let mut o2r = cr.madd(i1, br * r2);
                        let mut o2i = cr.madd(r1, br * i2);

                        let di = h1i + h2i;
                        let ai = ws.nmadd(di, h1i);
                        let bi = (ws * di) - h2i;
                        let ci = wc * di;

                        o1r = ai.nmadd(i1, ci.nmadd(r2, o1r));
                        o1i = ai.madd(r1, ci.madd(i2, o1i));
                        o2r = bi.madd(i2, ci.madd(r1, o2r));
                        o2i = bi.nmadd(r2, ci.nmadd(i1, o2i));

                        o1r.store_slice_at(r1_s);
                        o1i.store_slice_at(i1_s);
                        o2r.reverse(simd).store_slice_at(r2_s);
                        o2i.reverse(simd).store_slice_at(i2_s);
                    }
                }
            }
        }

        // Single center block overlapping at `num_elements` (`m / 2`).
        let b = disjoint_blocks;
        let k = b * lanes + 1;
        let mirror = m - k - lanes + 1;

        let r1 = V::load(simd, buf_re, k);
        let i1 = V::load(simd, buf_im, k);
        let r2 = V::load(simd, buf_re, mirror).reverse(simd);
        let i2 = V::load(simd, buf_im, mirror).reverse(simd);

        let wc = V::load(simd, w, b * pair);
        let ws = V::load(simd, w, b * pair + lanes);

        match spectrum {
            SpectrumIn::Real(spec) => {
                let h1r = V::load(simd, spec, k);
                let h2r = V::load(simd, spec, mirror).reverse(simd);

                let dr = h1r - h2r;
                let ar = ws.nmadd(dr, h1r);
                let br = ws.madd(dr, h2r);
                let cr = wc * dr;

                let o1r = cr.madd(i2, ar * r1);
                let o1i = cr.madd(r2, ar * i1);
                let o2r = cr.madd(i1, br * r2);
                let o2i = cr.madd(r1, br * i2);

                o1r.store(buf_re, k);
                o1i.store(buf_im, k);
                o2r.reverse(simd).store(buf_re, mirror);
                o2i.reverse(simd).store(buf_im, mirror);
            }
            SpectrumIn::Complex(spec) => {
                let (h1r, h1i) = V::load_complex::<true>(simd, spec, k);
                let (h2r_raw, h2i_raw) = V::load_complex::<true>(simd, spec, mirror);
                let h2r = h2r_raw.reverse(simd);
                let h2i = h2i_raw.reverse(simd);

                let dr = h1r - h2r;
                let ar = ws.nmadd(dr, h1r);
                let br = ws.madd(dr, h2r);
                let cr = wc * dr;

                let mut o1r = cr.madd(i2, ar * r1);
                let mut o1i = cr.madd(r2, ar * i1);
                let mut o2r = cr.madd(i1, br * r2);
                let mut o2i = cr.madd(r1, br * i2);

                let di = h1i + h2i;
                let ai = ws.nmadd(di, h1i);
                let bi = (ws * di) - h2i;
                let ci = wc * di;

                o1r = ai.nmadd(i1, ci.nmadd(r2, o1r));
                o1i = ai.madd(r1, ci.madd(i2, o1i));
                o2r = bi.madd(i2, ci.madd(r1, o2r));
                o2i = bi.nmadd(r2, ci.nmadd(i1, o2i));

                o1r.store(buf_re, k);
                o1i.store(buf_im, k);
                o2r.reverse(simd).store(buf_re, mirror);
                o2i.reverse(simd).store(buf_im, mirror);
            }
        }
    } else {
        let num_blocks = num_elements.div_ceil(step);
        for b in 0..num_blocks {
            for l in 0..step {
                let k = b * step + l + 1;
                if k > num_elements {
                    continue;
                }
                let mirror = m - k;
                let r1 = buf_re[k];
                let i1 = buf_im[k];
                let r2 = buf_re[mirror];
                let i2 = buf_im[mirror];
                let wc = w[b * step * 2 + l];
                let ws = w[b * step * 2 + step + l];

                let (h1r, h1i, h2r, h2i, is_complex) = match spectrum {
                    SpectrumIn::Real(s) => (s[k], F::ZERO, s[mirror], F::ZERO, false),
                    SpectrumIn::Complex(c) => {
                        let (a, b) = c.load_scalar::<true>(k);
                        let (d, e) = c.load_scalar::<true>(mirror);
                        (a, b, d, e, true)
                    }
                };

                let dr = h1r - h2r;
                let ar = h1r - ws * dr;
                let br = h2r + ws * dr;
                let cr = wc * dr;

                let mut o1r = ar * r1 + cr * i2;
                let mut o1i = ar * i1 + cr * r2;
                let mut o2r = br * r2 + cr * i1;
                let mut o2i = br * i2 + cr * r1;

                if is_complex {
                    let di = h1i + h2i;
                    let ai = h1i - ws * di;
                    let bi = -h2i + ws * di;
                    let ci = wc * di;

                    o1r = o1r - ci * r2 - ai * i1;
                    o1i = o1i + ci * i2 + ai * r1;
                    o2r = o2r + ci * r1 + bi * i2;
                    o2i = o2i - ci * i1 - bi * r2;
                }

                buf_re[k] = o1r;
                buf_im[k] = o1i;
                buf_re[mirror] = o2r;
                buf_im[mirror] = o2i;
            }
        }
    }
}

#[cold]
#[inline(never)]
fn rfft_forward_post_inplace_small<F: crate::types::Float>(
    output: &mut ComplexOut<'_, F>,
    cfft_size: usize,
    num_elements: usize,
    step: usize,
    w: &[F],
) {
    let num_blocks = num_elements.div_ceil(step);
    for b in 0..num_blocks {
        for l in 0..step {
            let k = b * step + l + 1;
            if k > num_elements {
                continue;
            }
            let mirror = cfft_size - k;
            let (r1, i1) = output.load_scalar::<true>(k);
            let (r2, i2) = output.load_scalar::<true>(mirror);
            let wc = w[b * step * 2 + l];
            let ws = w[b * step * 2 + step + l];

            let si = i1 + i2;
            let dr = r1 - r2;

            let xr_k = (r1 + si * wc) - dr * ws;
            let xi_k = (i1 - si * ws) - dr * wc;
            let xr_m = (r2 - si * wc) + dr * ws;
            let xi_m = (i2 - si * ws) - dr * wc;

            output.store_scalar::<true>(k, xr_k, xi_k);
            output.store_scalar::<true>(mirror, xr_m, xi_m);
        }
    }
}

#[cold]
#[inline(never)]
fn rfft_forward_post_small<F: crate::types::Float>(
    in_re: &[F],
    in_im: &[F],
    output: &mut ComplexOut<'_, F>,
    cfft_size: usize,
    num_elements: usize,
    step: usize,
    w: &[F],
) {
    let num_blocks = num_elements.div_ceil(step);
    for b in 0..num_blocks {
        for l in 0..step {
            let k = b * step + l + 1;
            if k > num_elements {
                continue;
            }
            let mirror = cfft_size - k;
            let r1 = in_re[k];
            let i1 = in_im[k];
            let r2 = in_re[mirror];
            let i2 = in_im[mirror];
            let wc = w[b * step * 2 + l];
            let ws = w[b * step * 2 + step + l];

            let si = i1 + i2;
            let dr = r1 - r2;

            let xr_k = (r1 + si * wc) - dr * ws;
            let xi_k = (i1 - si * ws) - dr * wc;
            let xr_m = (r2 - si * wc) + dr * ws;
            let xi_m = (i2 - si * ws) - dr * wc;

            output.store_scalar::<true>(k, xr_k, xi_k);
            output.store_scalar::<true>(mirror, xr_m, xi_m);
        }
    }
}

#[cold]
#[inline(never)]
fn rfft_backward_pre_small<F: crate::types::Float>(
    input: &ComplexIn<'_, F>,
    out_re: &mut [F],
    out_im: &mut [F],
    cfft_size: usize,
    num_elements: usize,
    step: usize,
    w: &[F],
) {
    let num_blocks = num_elements.div_ceil(step);
    for b in 0..num_blocks {
        for l in 0..step {
            let k = b * step + l + 1;
            if k > num_elements {
                continue;
            }
            let mirror = cfft_size - k;
            let (r1, i1) = input.load_scalar::<true>(k);
            let (r2, i2) = input.load_scalar::<true>(mirror);
            let wc = w[b * step * 2 + l];
            let ws = w[b * step * 2 + step + l];

            let si = i1 + i2;
            let dr = r1 - r2;

            let zr_k = (r1 - si * wc) - dr * ws;
            let zi_k = (i1 - si * ws) + dr * wc;
            let zr_m = (r2 + si * wc) + dr * ws;
            let zi_m = (i2 - si * ws) + dr * wc;

            out_re[k] = zr_k;
            out_im[k] = zi_k;
            out_re[mirror] = zr_m;
            out_im[mirror] = zi_m;
        }
    }
}
