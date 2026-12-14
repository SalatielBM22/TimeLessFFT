// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use crate::kernels::execute::{
    SpectrumIn, execute_cfft, execute_rfft_backward_pre, execute_rfft_convolve,
    execute_rfft_forward_post, execute_rfft_forward_post_inplace,
    execute_rfft_forward_sqr_mag_post,
};
use crate::kernels::rfft_native::{
    NativeRfftPlan, NativeRfftVec, execute_rfft_native_backward,
    execute_rfft_native_backward_order6, execute_rfft_native_backward_order7,
    execute_rfft_native_backward_order10, execute_rfft_native_backward_order11,
    execute_rfft_native_backward_unordered, execute_rfft_native_backward_unordered_order6,
    execute_rfft_native_forward, execute_rfft_native_forward_order6,
    execute_rfft_native_forward_order7, execute_rfft_native_forward_order8,
    execute_rfft_native_forward_order9, execute_rfft_native_forward_order10,
    execute_rfft_native_forward_order11, execute_rfft_native_forward_unordered,
    execute_rfft_native_forward_unordered_order6, execute_rfft_native_forward_unordered_order8,
    execute_rfft_native_forward_unordered_order9, execute_rfft_native_spec_mul,
    execute_zconvolve_accumulate_native, execute_zconvolve_accumulate_ordered_soa,
    execute_zconvolve_accumulate_soa_fallback,
};
use crate::plan::CfftState;
use crate::simd::{FloatSimd, SimdPreferredWidth};
use crate::types::{ComplexIn, ComplexOut};

#[inline(always)]
pub(super) fn run_rfft_native_forward_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    order: usize,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward::<S, F, F::Vec256>(simd, order, plan, workspace, input, output)
    } else {
        execute_rfft_native_forward::<S, F, F::Vec>(simd, order, plan, workspace, input, output)
    }
}

#[inline(always)]
pub(super) fn run_rfft_native_forward_order6_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_order6::<S, F, F::Vec256>(simd, plan, input, output)
    } else {
        execute_rfft_native_forward_order6::<S, F, F::Vec>(simd, plan, input, output)
    }
}

#[inline(always)]
pub(super) fn run_rfft_native_forward_order7_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_order7::<S, F, F::Vec256>(simd, plan, workspace, input, output)
    } else {
        execute_rfft_native_forward_order7::<S, F, F::Vec>(simd, plan, workspace, input, output)
    }
}

#[inline(always)]
pub(super) fn run_rfft_native_forward_order8_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_order8::<S, F, F::Vec256>(simd, plan, workspace, input, output)
    } else {
        execute_rfft_native_forward_order8::<S, F, F::Vec>(simd, plan, workspace, input, output)
    }
}

#[inline(always)]
pub(super) fn run_rfft_native_forward_order9_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_order9::<S, F, F::Vec256>(simd, plan, workspace, input, output)
    } else {
        execute_rfft_native_forward_order9::<S, F, F::Vec>(simd, plan, workspace, input, output)
    }
}

#[inline(always)]
pub(super) fn run_rfft_native_forward_order10_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_order10::<S, F, F::Vec256>(simd, plan, workspace, input, output)
    } else {
        execute_rfft_native_forward_order10::<S, F, F::Vec>(simd, plan, workspace, input, output)
    }
}

#[inline(always)]
pub(super) fn run_rfft_native_forward_order11_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_order11::<S, F, F::Vec256>(simd, plan, workspace, input, output)
    } else {
        execute_rfft_native_forward_order11::<S, F, F::Vec>(simd, plan, workspace, input, output)
    }
}

#[inline(always)]
pub(super) fn run_rfft_native_backward_order7_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &ComplexIn<'_, F>,
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_backward_order7::<S, F, F::Vec256>(simd, plan, workspace, input, output)
    } else {
        execute_rfft_native_backward_order7::<S, F, F::Vec>(simd, plan, workspace, input, output)
    }
}

#[inline(always)]
pub(super) fn run_rfft_native_backward_order10_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &ComplexIn<'_, F>,
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_backward_order10::<S, F, F::Vec256>(
            simd, plan, workspace, input, output,
        )
    } else {
        execute_rfft_native_backward_order10::<S, F, F::Vec>(simd, plan, workspace, input, output)
    }
}

#[inline(always)]
pub(super) fn run_rfft_native_backward_order11_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &ComplexIn<'_, F>,
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_backward_order11::<S, F, F::Vec256>(
            simd, plan, workspace, input, output,
        )
    } else {
        execute_rfft_native_backward_order11::<S, F, F::Vec>(simd, plan, workspace, input, output)
    }
}

#[inline(always)]
pub(super) fn run_rfft_native_backward_order6_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    input: &ComplexIn<'_, F>,
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_backward_order6::<S, F, F::Vec256>(simd, plan, input, output)
    } else {
        execute_rfft_native_backward_order6::<S, F, F::Vec>(simd, plan, input, output)
    }
}

#[inline(always)]
pub(super) fn run_rfft_native_backward_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    order: usize,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &ComplexIn<'_, F>,
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_backward::<S, F, F::Vec256>(simd, order, plan, workspace, input, output)
    } else {
        execute_rfft_native_backward::<S, F, F::Vec>(simd, order, plan, workspace, input, output)
    }
}

#[inline(always)]
pub(super) fn run_rfft_native_forward_unordered_order6_simd<
    S: SimdPreferredWidth,
    F: FloatSimd<S>,
>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    input: &[F],
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_unordered_order6::<S, F, F::Vec256>(simd, plan, input, output)
    } else {
        execute_rfft_native_forward_unordered_order6::<S, F, F::Vec>(simd, plan, input, output)
    }
}

#[inline(always)]
pub(super) fn run_rfft_native_forward_unordered_order8_simd<
    S: SimdPreferredWidth,
    F: FloatSimd<S>,
>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_unordered_order8::<S, F, F::Vec256>(
            simd, plan, workspace, input, output,
        )
    } else {
        execute_rfft_native_forward_unordered_order8::<S, F, F::Vec>(
            simd, plan, workspace, input, output,
        )
    }
}

#[inline(always)]
pub(super) fn run_rfft_native_forward_unordered_order9_simd<
    S: SimdPreferredWidth,
    F: FloatSimd<S>,
>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_unordered_order9::<S, F, F::Vec256>(
            simd, plan, workspace, input, output,
        )
    } else {
        execute_rfft_native_forward_unordered_order9::<S, F, F::Vec>(
            simd, plan, workspace, input, output,
        )
    }
}

#[inline(always)]
pub(super) fn run_rfft_native_forward_unordered_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    order: usize,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_forward_unordered::<S, F, F::Vec256>(
            simd, order, plan, workspace, input, output,
        )
    } else {
        execute_rfft_native_forward_unordered::<S, F, F::Vec>(
            simd, order, plan, workspace, input, output,
        )
    }
}

#[inline(always)]
pub(super) fn run_rfft_native_backward_unordered_order6_simd<
    S: SimdPreferredWidth,
    F: FloatSimd<S>,
>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    input: &[F],
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_backward_unordered_order6::<S, F, F::Vec256>(simd, plan, input, output)
    } else {
        execute_rfft_native_backward_unordered_order6::<S, F, F::Vec>(simd, plan, input, output)
    }
}

#[inline(always)]
pub(super) fn run_rfft_native_backward_unordered_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    order: usize,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut [F],
) -> bool
where
    F::Vec: NativeRfftVec<S, F>,
    F::Vec256: NativeRfftVec<S, F>,
{
    if S::USE_256 {
        execute_rfft_native_backward_unordered::<S, F, F::Vec256>(
            simd, order, plan, workspace, input, output,
        )
    } else {
        execute_rfft_native_backward_unordered::<S, F, F::Vec>(
            simd, order, plan, workspace, input, output,
        )
    }
}

#[inline(always)]
pub(super) fn run_zconvolve_accumulate_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    order: usize,
    native_lanes: Option<usize>,
    dft_a: &[F],
    dft_b: &[F],
    dft_ab: &mut [F],
    scaling: F,
) {
    match native_lanes {
        Some(lanes) => {
            if S::USE_256 && lanes == <F::Vec256 as crate::simd::SimdVec<S, F>>::LANES {
                execute_zconvolve_accumulate_native::<S, F, F::Vec256>(
                    simd, order, dft_a, dft_b, dft_ab, scaling,
                );
            } else {
                execute_zconvolve_accumulate_native::<S, F, F::Vec>(
                    simd, order, dft_a, dft_b, dft_ab, scaling,
                );
            }
        }
        None => {
            let n = 1usize << order;
            if S::USE_256 {
                execute_zconvolve_accumulate_soa_fallback::<S, F, F::Vec256>(
                    simd, n, dft_a, dft_b, dft_ab, scaling,
                );
            } else {
                execute_zconvolve_accumulate_soa_fallback::<S, F, F::Vec>(
                    simd, n, dft_a, dft_b, dft_ab, scaling,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn run_zconvolve_accumulate_ordered_soa_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    half: usize,
    a: (&[F], &[F]),
    b: (&[F], &[F]),
    acc_re: &mut [F],
    acc_im: &mut [F],
    scaling: F,
) {
    if S::USE_256 {
        execute_zconvolve_accumulate_ordered_soa::<S, F, F::Vec256>(
            simd, half, a, b, acc_re, acc_im, scaling,
        );
    } else {
        execute_zconvolve_accumulate_ordered_soa::<S, F, F::Vec>(
            simd, half, a, b, acc_re, acc_im, scaling,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn run_rfft_forward_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    state: &mut CfftState<F>,
    input: &[F],
    buf_re: &mut [F],
    buf_im: &mut [F],
    output: &mut ComplexOut<'_, F>,
    rfft_w: &[F],
    rfft_w_k0: &[F],
) {
    if state.cfft_order == 6
        && crate::kernels::rfft_codelets::try_rfft_order_7_fwd(
            simd,
            S::USE_256,
            &state.micro_w,
            rfft_w,
            input,
            buf_re,
            buf_im,
            output,
        )
    {
        return;
    }
    let inp = ComplexIn::Interleaved(input);
    let fused = S::USE_256
        && state.num_macro_stages == 0
        && state.bailey.is_none()
        && state.cfft_order >= 9
        && !rfft_w_k0.is_empty();
    if fused && let ComplexOut::AoS(out_aos) = output {
        crate::kernels::radix256::execute_stockham_cfft_256_rfft_fused::<S, F, F::Vec256>(
            simd, state, &inp, buf_re, buf_im, out_aos, rfft_w, rfft_w_k0,
        );
        return;
    }
    if fused && let ComplexOut::Interleaved(out) = output {
        // Same fused kernel on `[F; 2]` bins: bit-identical to AoS (#42).
        crate::kernels::radix256::execute_stockham_cfft_256_rfft_fused::<S, F, F::Vec256>(
            simd,
            state,
            &inp,
            buf_re,
            buf_im,
            out.as_chunks_mut::<2>().0,
            rfft_w,
            rfft_w_k0,
        );
        return;
    }
    let use_inplace = state.num_macro_stages != 0
        || state.bailey.is_some()
        || matches!(output, ComplexOut::SoA(..));
    if use_inplace {
        execute_cfft::<true, S, F>(simd, state, &inp, output);
        if S::USE_256 {
            execute_rfft_forward_post_inplace::<S, F, F::Vec256>(
                simd,
                output,
                state.cfft_order,
                rfft_w,
            );
        } else {
            execute_rfft_forward_post_inplace::<S, F, F::Vec>(
                simd,
                output,
                state.cfft_order,
                rfft_w,
            );
        }
    } else {
        {
            let mut mid = ComplexOut::SoA(buf_re, buf_im);
            execute_cfft::<true, S, F>(simd, state, &inp, &mut mid);
        }
        if S::USE_256 {
            execute_rfft_forward_post::<S, F, F::Vec256>(
                simd,
                buf_re,
                buf_im,
                output,
                state.cfft_order,
                rfft_w,
            );
        } else {
            execute_rfft_forward_post::<S, F, F::Vec>(
                simd,
                buf_re,
                buf_im,
                output,
                state.cfft_order,
                rfft_w,
            );
        }
    }
}

#[inline(always)]
pub(super) fn run_rfft_backward_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    state: &mut CfftState<F>,
    input: &ComplexIn<'_, F>,
    buf_re: &mut [F],
    buf_im: &mut [F],
    output: &mut [F],
    rfft_w: &[F],
) {
    if state.cfft_order == 6
        && crate::kernels::rfft_codelets::try_rfft_order_7_inv(
            simd,
            S::USE_256,
            &state.micro_w,
            rfft_w,
            input,
            buf_re,
            buf_im,
            output,
        )
    {
        return;
    }
    if S::USE_256 {
        execute_rfft_backward_pre::<S, F, F::Vec256>(
            simd,
            input,
            buf_re,
            buf_im,
            state.cfft_order,
            rfft_w,
        );
    } else {
        execute_rfft_backward_pre::<S, F, F::Vec>(
            simd,
            input,
            buf_re,
            buf_im,
            state.cfft_order,
            rfft_w,
        );
    }
    let mid = ComplexIn::SoA(buf_re, buf_im);
    let mut out = ComplexOut::Interleaved(output);
    execute_cfft::<false, S, F>(simd, state, &mid, &mut out);
}

#[inline(always)]
pub(super) fn run_rfft_sqr_mag_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    state: &mut CfftState<F>,
    input: &[F],
    buf_re: &mut [F],
    buf_im: &mut [F],
    output: &mut [F],
    rfft_w: &[F],
) {
    let inp = ComplexIn::Interleaved(input);
    {
        let mut mid = ComplexOut::SoA(buf_re, buf_im);
        execute_cfft::<true, S, F>(simd, state, &inp, &mut mid);
    }
    if S::USE_256 {
        execute_rfft_forward_sqr_mag_post::<S, F, F::Vec256>(
            simd,
            buf_re,
            buf_im,
            output,
            state.cfft_order,
            rfft_w,
        );
    } else {
        execute_rfft_forward_sqr_mag_post::<S, F, F::Vec>(
            simd,
            buf_re,
            buf_im,
            output,
            state.cfft_order,
            rfft_w,
        );
    }
}

#[inline(always)]
pub(super) fn run_rfft_native_spec_mul_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    half: usize,
    re: &mut [F],
    im: &mut [F],
    spectrum: &SpectrumIn<'_, F>,
) {
    if S::USE_256 {
        execute_rfft_native_spec_mul::<S, F, F::Vec256>(simd, half, re, im, spectrum);
    } else {
        execute_rfft_native_spec_mul::<S, F, F::Vec>(simd, half, re, im, spectrum);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn run_rfft_convolve_simd<S: SimdPreferredWidth, F: FloatSimd<S>>(
    simd: S,
    state: &mut CfftState<F>,
    input: &[F],
    spectrum: &SpectrumIn<'_, F>,
    buf_re: &mut [F],
    buf_im: &mut [F],
    output: &mut [F],
    rfft_w: &[F],
) {
    let inp = ComplexIn::Interleaved(input);
    {
        let mut mid = ComplexOut::SoA(buf_re, buf_im);
        execute_cfft::<true, S, F>(simd, state, &inp, &mut mid);
    }
    if S::USE_256 {
        execute_rfft_convolve::<S, F, F::Vec256>(
            simd,
            buf_re,
            buf_im,
            spectrum,
            state.cfft_order,
            rfft_w,
        );
    } else {
        execute_rfft_convolve::<S, F, F::Vec>(
            simd,
            buf_re,
            buf_im,
            spectrum,
            state.cfft_order,
            rfft_w,
        );
    }
    let mid = ComplexIn::SoA(buf_re, buf_im);
    let mut out = ComplexOut::Interleaved(output);
    execute_cfft::<false, S, F>(simd, state, &mid, &mut out);
}
