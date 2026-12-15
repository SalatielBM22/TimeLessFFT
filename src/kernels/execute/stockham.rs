// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::kernels::l1_codelets::execute_cfft_order_6_128;
use crate::kernels::radix128::{
    radix4_aosoa, radix4_first_pass_aosoa, radix4_first_pass_fused_aosoa,
    radix4_last_pass_fused_aosoa, radix4_width4_aosoa, radix8_aosoa, radix8_first_pass_aosoa,
    radix8_first_pass_fused_aosoa, radix8_last_pass_fused_aosoa, radix16_first_pass_aosoa,
    radix16_first_pass_fused_aosoa,
};
use crate::kernels::small::{
    execute_cfft_order_0, execute_cfft_order_1, execute_cfft_order_2, execute_cfft_order_3,
    execute_cfft_order_4, execute_cfft_order_5,
};
use crate::kernels::split::tail;
use crate::plan::{CfftState, StageType};
use crate::simd::FloatSimd;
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
                            radix8_aosoa::<S, F>(simd, buf0, buf1, n, width, tail(w, w_off));
                        } else {
                            radix8_aosoa::<S, F>(simd, buf1, buf0, n, width, tail(w, w_off));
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
                            tail(w, w_off),
                        );
                    } else {
                        radix8_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                            simd,
                            buf1,
                            output,
                            n,
                            tail(w, w_off),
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
                            radix4_aosoa::<S, F>(simd, buf0, buf1, n, width, tail(w, w_off));
                        } else {
                            radix4_aosoa::<S, F>(simd, buf1, buf0, n, width, tail(w, w_off));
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
                            tail(w, w_off),
                        );
                    } else {
                        radix4_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                            simd,
                            buf1,
                            output,
                            n,
                            tail(w, w_off),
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
                    radix8_aosoa::<S, F>(simd, buf0, buf1, n, width, tail(w, w_off));
                } else {
                    radix8_aosoa::<S, F>(simd, buf1, buf0, n, width, tail(w, w_off));
                }
                w_off += fixed_w8_stride::<F>(width);
                width <<= 3;
                rem -= 3;
                in_is_buf0 = !in_is_buf0;
            }

            if rem == 4 {
                if in_is_buf0 {
                    radix4_aosoa::<S, F>(simd, buf0, buf1, n, width, tail(w, w_off));
                } else {
                    radix4_aosoa::<S, F>(simd, buf1, buf0, n, width, tail(w, w_off));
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
                        tail(w, w_off),
                    );
                } else {
                    radix8_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                        simd,
                        buf1,
                        output,
                        n,
                        tail(w, w_off),
                    );
                }
            } else if in_is_buf0 {
                radix4_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                    simd,
                    buf0,
                    output,
                    n,
                    tail(w, w_off),
                );
            } else {
                radix4_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                    simd,
                    buf1,
                    output,
                    n,
                    tail(w, w_off),
                );
            }
        },
    )
}

/// Execute a pure Stockham DIT CFFT (`num_macro_stages == 0`).
#[inline(always)]
pub(super) fn execute_stockham_cfft<const IS_FORWARD: bool, S: Simd, F: FloatSimd<S>>(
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

            for (stage, &stride) in stages[1..stages.len() - 1].iter().zip(&w_strides[1..]) {
                match *stage {
                    StageType::Radix4Width4 => {
                        if in_is_buf0 {
                            radix4_width4_aosoa::<S, F>(simd, buf0, buf1, n, tail(w, w_off));
                        } else {
                            radix4_width4_aosoa::<S, F>(simd, buf1, buf0, n, tail(w, w_off));
                        }
                        width <<= 2;
                    }
                    StageType::Radix8 => {
                        if in_is_buf0 {
                            radix8_aosoa::<S, F>(simd, buf0, buf1, n, width, tail(w, w_off));
                        } else {
                            radix8_aosoa::<S, F>(simd, buf1, buf0, n, width, tail(w, w_off));
                        }
                        width <<= 3;
                    }
                    _ => {
                        if in_is_buf0 {
                            radix4_aosoa::<S, F>(simd, buf0, buf1, n, width, tail(w, w_off));
                        } else {
                            radix4_aosoa::<S, F>(simd, buf1, buf0, n, width, tail(w, w_off));
                        }
                        width <<= 2;
                    }
                }
                w_off += stride;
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
                        tail(w, w_off),
                    );
                } else {
                    radix8_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                        simd,
                        buf1,
                        output,
                        n,
                        tail(w, w_off),
                    );
                }
            } else if in_is_buf0 {
                radix4_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                    simd,
                    buf0,
                    output,
                    n,
                    tail(w, w_off),
                );
            } else {
                radix4_last_pass_fused_aosoa::<IS_FORWARD, S, F>(
                    simd,
                    buf1,
                    output,
                    n,
                    tail(w, w_off),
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
                    radix8_aosoa::<S, F>(
                        simd,
                        macro_leaf,
                        micro_workspace,
                        n,
                        width,
                        tail(w, w_off),
                    );
                } else {
                    radix8_aosoa::<S, F>(
                        simd,
                        micro_workspace,
                        macro_leaf,
                        n,
                        width,
                        tail(w, w_off),
                    );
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
                    tail(w, w_off),
                );
            } else {
                radix8_last_pass_fused_aosoa::<true, S, F>(
                    simd,
                    micro_workspace,
                    &mut out,
                    n,
                    tail(w, w_off),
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
                    radix4_aosoa::<S, F>(
                        simd,
                        macro_leaf,
                        micro_workspace,
                        n,
                        width,
                        tail(w, w_off),
                    );
                } else {
                    radix4_aosoa::<S, F>(
                        simd,
                        micro_workspace,
                        macro_leaf,
                        n,
                        width,
                        tail(w, w_off),
                    );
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
                    tail(w, w_off),
                );
            } else {
                radix4_last_pass_fused_aosoa::<true, S, F>(
                    simd,
                    micro_workspace,
                    &mut out,
                    n,
                    tail(w, w_off),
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
            radix8_aosoa::<S, F>(simd, macro_leaf, micro_workspace, n, width, tail(w, w_off));
        } else {
            radix8_aosoa::<S, F>(simd, micro_workspace, macro_leaf, n, width, tail(w, w_off));
        }
        w_off += fixed_w8_stride::<F>(width);
        width <<= 3;
        rem -= 3;
        in_is_leaf = !in_is_leaf;
    }

    if rem == 4 {
        if in_is_leaf {
            radix4_aosoa::<S, F>(simd, macro_leaf, micro_workspace, n, width, tail(w, w_off));
        } else {
            radix4_aosoa::<S, F>(simd, micro_workspace, macro_leaf, n, width, tail(w, w_off));
        }
        w_off += fixed_w4_stride::<F>(width);
        in_is_leaf = !in_is_leaf;
        rem = 2;
    }

    let mut out = ComplexOut::SoA(out_r, out_i);
    if rem == 3 {
        if in_is_leaf {
            radix8_last_pass_fused_aosoa::<true, S, F>(
                simd,
                macro_leaf,
                &mut out,
                n,
                tail(w, w_off),
            );
        } else {
            radix8_last_pass_fused_aosoa::<true, S, F>(
                simd,
                micro_workspace,
                &mut out,
                n,
                tail(w, w_off),
            );
        }
    } else if in_is_leaf {
        radix4_last_pass_fused_aosoa::<true, S, F>(simd, macro_leaf, &mut out, n, tail(w, w_off));
    } else {
        radix4_last_pass_fused_aosoa::<true, S, F>(
            simd,
            micro_workspace,
            &mut out,
            n,
            tail(w, w_off),
        );
    }
}

/// Execute one L1-resident Stockham micro-FFT (forward AoSoA leaf -> SoA transpose tile row).
///
/// x86-64: an `#[inline(never)]` stage kernel. Inlining every micro order into the hybrid
/// closure exhausted LLVM's inline budget and outlined `ZipImpl::new` into its tile loop (#56).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(target_arch = "x86_64", inline(never))]
#[cfg_attr(not(target_arch = "x86_64"), inline(always))]
pub(super) fn execute_stockham_micro<S: Simd, F: FloatSimd<S>>(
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
    if cfg!(target_arch = "x86_64") {
        simd.vectorize(
            #[inline(always)]
            || {
                execute_stockham_micro_body(
                    simd,
                    micro_order,
                    stages,
                    w,
                    w_strides,
                    macro_leaf,
                    micro_workspace,
                    out_r,
                    out_i,
                )
            },
        )
    } else {
        execute_stockham_micro_body(
            simd,
            micro_order,
            stages,
            w,
            w_strides,
            macro_leaf,
            micro_workspace,
            out_r,
            out_i,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn execute_stockham_micro_body<S: Simd, F: FloatSimd<S>>(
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

    for (stage, &stride) in stages[1..stages.len() - 1].iter().zip(&w_strides[1..]) {
        match *stage {
            StageType::Radix4Width4 => {
                if in_is_leaf {
                    radix4_width4_aosoa::<S, F>(
                        simd,
                        macro_leaf,
                        micro_workspace,
                        n,
                        tail(w, w_off),
                    );
                } else {
                    radix4_width4_aosoa::<S, F>(
                        simd,
                        micro_workspace,
                        macro_leaf,
                        n,
                        tail(w, w_off),
                    );
                }
                width <<= 2;
            }
            StageType::Radix8 => {
                if in_is_leaf {
                    radix8_aosoa::<S, F>(
                        simd,
                        macro_leaf,
                        micro_workspace,
                        n,
                        width,
                        tail(w, w_off),
                    );
                } else {
                    radix8_aosoa::<S, F>(
                        simd,
                        micro_workspace,
                        macro_leaf,
                        n,
                        width,
                        tail(w, w_off),
                    );
                }
                width <<= 3;
            }
            _ => {
                if in_is_leaf {
                    radix4_aosoa::<S, F>(
                        simd,
                        macro_leaf,
                        micro_workspace,
                        n,
                        width,
                        tail(w, w_off),
                    );
                } else {
                    radix4_aosoa::<S, F>(
                        simd,
                        micro_workspace,
                        macro_leaf,
                        n,
                        width,
                        tail(w, w_off),
                    );
                }
                width <<= 2;
            }
        }
        w_off += stride;
        in_is_leaf = !in_is_leaf;
    }

    let mut out = ComplexOut::SoA(out_r, out_i);
    let last = *stages.last().unwrap();
    if last == StageType::Radix8LastPass {
        if in_is_leaf {
            radix8_last_pass_fused_aosoa::<true, S, F>(
                simd,
                macro_leaf,
                &mut out,
                n,
                tail(w, w_off),
            );
        } else {
            radix8_last_pass_fused_aosoa::<true, S, F>(
                simd,
                micro_workspace,
                &mut out,
                n,
                tail(w, w_off),
            );
        }
    } else if in_is_leaf {
        radix4_last_pass_fused_aosoa::<true, S, F>(simd, macro_leaf, &mut out, n, tail(w, w_off));
    } else {
        radix4_last_pass_fused_aosoa::<true, S, F>(
            simd,
            micro_workspace,
            &mut out,
            n,
            tail(w, w_off),
        );
    }
}
