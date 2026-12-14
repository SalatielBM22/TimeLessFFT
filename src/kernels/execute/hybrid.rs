// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::kernels::bailey::execute_bailey_cfft;
use crate::kernels::l1_codelets::{
    execute_cfft_l1_256, execute_cfft_order_6_256, execute_cfft_order_7_128_aos,
    execute_cfft_order_7_256, execute_cfft_order_8_256,
};
use crate::kernels::radix128::{radix4_dif_aosoa_depth_first, radix4_first_pass_dif_fused_aosoa};
use crate::kernels::radix256::execute_stockham_cfft_256;
use crate::plan::{CfftState, K_HYBRID_TRANSPOSE_TILE_ROWS, get_transpose_padding};
use crate::simd::{FloatSimd, SimdPreferredWidth, SimdVec};
use crate::types::{ComplexIn, ComplexOut};

use super::stockham::{execute_stockham_cfft, execute_stockham_micro};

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
                        state.use_x86_interleaved_order6,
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
        } else if F::IS_F32
            && state.micro_order == 7
            && crate::plan::tuning::current_tuning().allow_128_radix16_first
            && let (ComplexIn::AoS(inp), ComplexOut::AoS(out)) = (input, &mut *output)
        {
            // H-D2c (#37): the 16x8 L1 codelet's 4-lane path also fits 128-bit f32x4; its
            // R16First + R8Last twiddle table is the one the 128-bit plan already builds.
            execute_cfft_order_7_128_aos::<IS_FORWARD, S, F, F::Vec, _>(simd, state, inp, out);
        } else if F::IS_F32
            && state.micro_order == 7
            && crate::plan::tuning::current_tuning().allow_128_radix16_first
            && let (ComplexIn::Interleaved(inp), ComplexOut::Interleaved(out)) =
                (input, &mut *output)
        {
            // Same codelet on `[F; 2]` bins: interleaved runs bit-identical to AoS (#42).
            let (inp, out) = (inp.as_chunks::<2>().0, out.as_chunks_mut::<2>().0);
            execute_cfft_order_7_128_aos::<IS_FORWARD, S, F, F::Vec, _>(simd, state, inp, out);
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
