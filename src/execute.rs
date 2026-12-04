//! CFFT (Stockham & Hybrid DIF+Micro+Transpose) and RFFT execution engines.
//! Direct port of `zldsp_fft_common_execute.hpp`.

use fearless_simd::Simd;

use crate::kernel::{
    execute_cfft_order_0, execute_cfft_order_1, execute_cfft_order_2, execute_cfft_order_3,
    execute_cfft_order_4, execute_cfft_order_5,
};
use crate::plan::{
    CfftState, K_HYBRID_TRANSPOSE_TILE_ROWS, StageType, get_transpose_padding,
};
use crate::radix::{
    radix4_aosoa, radix4_dif_aosoa_depth_first, radix4_first_pass_aosoa,
    radix4_first_pass_dif_fused_aosoa, radix4_first_pass_fused_aosoa,
    radix4_last_pass_fused_aosoa, radix4_width4_aosoa, radix8_first_pass_aosoa,
    radix8_first_pass_fused_aosoa,
};
use crate::simd_ops::{FloatSimd, SimdVec};
use crate::twiddle::rfft_lanes_for_order;
use crate::types::{ComplexIn, ComplexOut};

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
            return;
        }
        1 => {
            execute_cfft_order_1::<IS_FORWARD, F>(input, output);
            return;
        }
        2 => {
            execute_cfft_order_2::<IS_FORWARD, F>(input, output);
            return;
        }
        3 => {
            execute_cfft_order_3::<IS_FORWARD, F>(input, output);
            return;
        }
        4 => {
            let (w_r, w_i) = state.micro_w.split_at(60);
            execute_cfft_order_4::<IS_FORWARD, S, F>(simd, input, output, w_r, w_i);
            return;
        }
        5 => {
            let (w_r, w_i) = state.micro_w.split_at(120);
            execute_cfft_order_5::<IS_FORWARD, S, F>(simd, input, output, w_r, w_i);
            return;
        }
        _ => {}
    }

    let n = 1usize << state.micro_order;
    let two_stride = 2 * state.micro_stride;
    let (buf0, buf1) = state.workspace.split_at_mut(two_stride);

    let stages = &state.micro_stages;
    let w = &state.micro_w;
    let w_strides = &state.micro_w_strides;

    if stages[0] == StageType::Radix4FirstPass {
        radix4_first_pass_fused_aosoa::<IS_FORWARD, S, F>(simd, input, buf1, n);
    } else {
        radix8_first_pass_fused_aosoa::<IS_FORWARD, S, F>(simd, input, buf1, n);
    }

    let mut width = if stages[0] == StageType::Radix4FirstPass {
        4
    } else {
        8
    };
    let mut w_off = 0usize;

    if stages[1] == StageType::Radix4Width4 {
        radix4_width4_aosoa::<S, F>(simd, buf1, buf0, n, &w[w_off..]);
    } else {
        radix4_aosoa::<S, F>(simd, buf1, buf0, n, width, &w[w_off..]);
    }
    width <<= 2;
    w_off += w_strides[1];

    // Now active data is in `buf0`.
    let mut in_is_buf0 = true;
    for i in 2..(stages.len() - 1) {
        if in_is_buf0 {
            radix4_aosoa::<S, F>(simd, buf0, buf1, n, width, &w[w_off..]);
        } else {
            radix4_aosoa::<S, F>(simd, buf1, buf0, n, width, &w[w_off..]);
        }
        width <<= 2;
        w_off += w_strides[i];
        in_is_buf0 = !in_is_buf0;
    }

    if in_is_buf0 {
        radix4_last_pass_fused_aosoa::<IS_FORWARD, S, F>(simd, buf0, output, n, &w[w_off..]);
    } else {
        radix4_last_pass_fused_aosoa::<IS_FORWARD, S, F>(simd, buf1, output, n, &w[w_off..]);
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
    let n = 1usize << micro_order;

    if stages[0] == StageType::Radix4FirstPass {
        radix4_first_pass_aosoa::<S, F>(simd, macro_leaf, micro_workspace, n);
    } else {
        radix8_first_pass_aosoa::<S, F>(simd, macro_leaf, micro_workspace, n);
    }

    let mut width = if stages[0] == StageType::Radix4FirstPass {
        4
    } else {
        8
    };
    let mut w_off = 0usize;

    if stages[1] == StageType::Radix4Width4 {
        radix4_width4_aosoa::<S, F>(simd, micro_workspace, macro_leaf, n, &w[w_off..]);
    } else {
        radix4_aosoa::<S, F>(simd, micro_workspace, macro_leaf, n, width, &w[w_off..]);
    }
    width <<= 2;
    w_off += w_strides[1];

    let mut in_is_leaf = true;
    for i in 2..(stages.len() - 1) {
        if in_is_leaf {
            radix4_aosoa::<S, F>(simd, macro_leaf, micro_workspace, n, width, &w[w_off..]);
        } else {
            radix4_aosoa::<S, F>(simd, micro_workspace, macro_leaf, n, width, &w[w_off..]);
        }
        width <<= 2;
        w_off += w_strides[i];
        in_is_leaf = !in_is_leaf;
    }

    let mut out = ComplexOut::SoA(out_r, out_i);
    if in_is_leaf {
        radix4_last_pass_fused_aosoa::<true, S, F>(simd, macro_leaf, &mut out, n, &w[w_off..]);
    } else {
        radix4_last_pass_fused_aosoa::<true, S, F>(simd, micro_workspace, &mut out, n, &w[w_off..]);
    }
}

/// Transpose one tile of micro-FFT outputs and store into the final output buffer.
#[inline(always)]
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
    let lanes = F::LANES;

    let mut tile_col = 0usize;
    while tile_col < micro_fft_size {
        let mut tile_row = 0usize;
        while tile_row < num_tile_rows {
            let tile_offset = tile_row * micro_fft_size_padded + tile_col;
            let output_offset = tile_col * num_micro_ffts + tile_row_begin + tile_row;

            if lanes == 4 {
                let rr0 = F::Vec::load(simd, transpose_tile_r, tile_offset);
                let rr1 = F::Vec::load(simd, transpose_tile_r, tile_offset + micro_fft_size_padded);
                let rr2 =
                    F::Vec::load(simd, transpose_tile_r, tile_offset + 2 * micro_fft_size_padded);
                let rr3 =
                    F::Vec::load(simd, transpose_tile_r, tile_offset + 3 * micro_fft_size_padded);
                let (r0, r1, r2, r3) = F::Vec::transpose_4x4(simd, rr0, rr1, rr2, rr3);

                let ii0 = F::Vec::load(simd, transpose_tile_i, tile_offset);
                let ii1 = F::Vec::load(simd, transpose_tile_i, tile_offset + micro_fft_size_padded);
                let ii2 =
                    F::Vec::load(simd, transpose_tile_i, tile_offset + 2 * micro_fft_size_padded);
                let ii3 =
                    F::Vec::load(simd, transpose_tile_i, tile_offset + 3 * micro_fft_size_padded);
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
                let rr1 = F::Vec::load(simd, transpose_tile_r, tile_offset + micro_fft_size_padded);
                let r0 = rr0.interleave_low(rr1);
                let r1 = rr0.interleave_high(rr1);

                let ii0 = F::Vec::load(simd, transpose_tile_i, tile_offset);
                let ii1 = F::Vec::load(simd, transpose_tile_i, tile_offset + micro_fft_size_padded);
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
}

/// Execute CFFT (automatically selects pure Stockham or Hybrid Cooley-Tukey DIF + Micro Stockham).
#[inline(always)]
pub(crate) fn execute_cfft<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
    simd: S,
    state: &mut CfftState<F>,
    input: &ComplexIn<'_, F>,
    output: &mut ComplexOut<'_, F>,
) {
    if state.num_macro_stages == 0 {
        execute_stockham_cfft::<IS_FORWARD, S, F>(simd, state, input, output);
        return;
    }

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
        let tile_row_end = (tile_row_begin + K_HYBRID_TRANSPOSE_TILE_ROWS).min(state.num_micro_ffts);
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
}

/// RFFT forward post-processing: SoA half-size CFFT output -> `N/2 + 1` complex bins.
#[inline(always)]
pub(crate) fn execute_rfft_forward_post<S: Simd, F: FloatSimd<S>>(
    simd: S,
    in_re: &[F],
    in_im: &[F],
    output: &mut ComplexOut<'_, F>,
    cfft_order: usize,
    w: &[F],
) {
    let cfft_size = 1usize << cfft_order;
    let r0 = in_re[0];
    let i0 = in_im[0];
    output.store_scalar::<true>(0, r0 + i0, F::ZERO);
    output.store_scalar::<true>(cfft_size, r0 - i0, F::ZERO);

    let num_elements = cfft_size >> 1;
    if num_elements == 0 {
        return;
    }

    let step = rfft_lanes_for_order::<F>(cfft_order);
    let lanes = F::LANES;

    if step == lanes {
        let num_blocks = num_elements.div_ceil(lanes);
        for b in 0..num_blocks {
            let k = b * lanes + 1;
            let mirror = cfft_size - k - lanes + 1;

            let r1 = F::Vec::load(simd, in_re, k);
            let i1 = F::Vec::load(simd, in_im, k);
            let r2 = F::Vec::load(simd, in_re, mirror).reverse(simd);
            let i2 = F::Vec::load(simd, in_im, mirror).reverse(simd);

            let wc = F::Vec::load(simd, w, b * lanes * 2);
            let ws = F::Vec::load(simd, w, b * lanes * 2 + lanes);

            let si = i1 + i2;
            let dr = r1 - r2;

            let xr_k = dr.nmadd(ws, si.madd(wc, r1));
            let xi_k = dr.nmadd(wc, si.nmadd(ws, i1));
            let xr_m = dr.madd(ws, si.nmadd(wc, r2));
            let xi_m = dr.nmadd(wc, si.nmadd(ws, i2));

            F::Vec::store_complex::<true>(simd, output, k, xr_k, xi_k);
            F::Vec::store_complex::<true>(
                simd,
                output,
                mirror,
                xr_m.reverse(simd),
                xi_m.reverse(simd),
            );
        }
    } else {
        // Small orders (N = 4, 8 for f32; N = 4 for f64)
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
}

/// RFFT backward pre-processing: `N/2 + 1` complex bins -> SoA half-size CFFT input.
#[inline(always)]
pub(crate) fn execute_rfft_backward_pre<S: Simd, F: FloatSimd<S>>(
    simd: S,
    input: &ComplexIn<'_, F>,
    out_re: &mut [F],
    out_im: &mut [F],
    cfft_order: usize,
    w: &[F],
) {
    let cfft_size = 1usize << cfft_order;
    let (r0, _) = input.load_scalar::<true>(0);
    let (r_nyq, _) = input.load_scalar::<true>(cfft_size);
    out_re[0] = (r0 + r_nyq) * F::HALF;
    out_im[0] = (r0 - r_nyq) * F::HALF;

    let num_elements = cfft_size >> 1;
    if num_elements == 0 {
        return;
    }

    let step = rfft_lanes_for_order::<F>(cfft_order);
    let lanes = F::LANES;

    if step == lanes {
        let num_blocks = num_elements.div_ceil(lanes);
        for b in 0..num_blocks {
            let k = b * lanes + 1;
            let mirror = cfft_size - k - lanes + 1;

            let (r1, i1) = F::Vec::load_complex::<true>(simd, input, k);
            let (r2_raw, i2_raw) = F::Vec::load_complex::<true>(simd, input, mirror);
            let r2 = r2_raw.reverse(simd);
            let i2 = i2_raw.reverse(simd);

            let wc = F::Vec::load(simd, w, b * lanes * 2);
            let ws = F::Vec::load(simd, w, b * lanes * 2 + lanes);

            let si = i1 + i2;
            let dr = r1 - r2;

            let zr_k = dr.nmadd(ws, si.nmadd(wc, r1));
            let zi_k = dr.madd(wc, si.nmadd(ws, i1));
            let zr_m = dr.madd(ws, si.madd(wc, r2));
            let zi_m = dr.madd(wc, si.nmadd(ws, i2));

            zr_k.store(out_re, k);
            zi_k.store(out_im, k);
            zr_m.reverse(simd).store(out_re, mirror);
            zi_m.reverse(simd).store(out_im, mirror);
        }
    } else {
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
}

/// RFFT forward squared-magnitude post-processing: SoA CFFT output -> `N/2 + 1` real magnitudes^2.
#[inline(always)]
pub(crate) fn execute_rfft_forward_sqr_mag_post<S: Simd, F: FloatSimd<S>>(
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

    let step = rfft_lanes_for_order::<F>(cfft_order);
    let lanes = F::LANES;

    if step == lanes {
        let num_blocks = num_elements.div_ceil(lanes);
        for b in 0..num_blocks {
            let k = b * lanes + 1;
            let mirror = cfft_size - k - lanes + 1;

            let r1 = F::Vec::load(simd, in_re, k);
            let i1 = F::Vec::load(simd, in_im, k);
            let r2 = F::Vec::load(simd, in_re, mirror).reverse(simd);
            let i2 = F::Vec::load(simd, in_im, mirror).reverse(simd);

            let wc = F::Vec::load(simd, w, b * lanes * 2);
            let ws = F::Vec::load(simd, w, b * lanes * 2 + lanes);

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
        }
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
pub(crate) fn execute_rfft_convolve<S: Simd, F: FloatSimd<S>>(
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

    let step = rfft_lanes_for_order::<F>(cfft_order);
    let lanes = F::LANES;

    if step == lanes {
        let num_blocks = num_elements.div_ceil(lanes);
        for b in 0..num_blocks {
            let k = b * lanes + 1;
            let mirror = m - k - lanes + 1;

            let r1 = F::Vec::load(simd, buf_re, k);
            let i1 = F::Vec::load(simd, buf_im, k);
            let r2 = F::Vec::load(simd, buf_re, mirror).reverse(simd);
            let i2 = F::Vec::load(simd, buf_im, mirror).reverse(simd);

            let wc = F::Vec::load(simd, w, b * lanes * 2);
            let ws = F::Vec::load(simd, w, b * lanes * 2 + lanes);

            match spectrum {
                SpectrumIn::Real(spec) => {
                    let h1r = F::Vec::load(simd, spec, k);
                    let h2r = F::Vec::load(simd, spec, mirror).reverse(simd);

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
                    let (h1r, h1i) = F::Vec::load_complex::<true>(simd, spec, k);
                    let (h2r_raw, h2i_raw) = F::Vec::load_complex::<true>(simd, spec, mirror);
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
                    let bi = ws.madd(di, -h2i);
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
