// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::{Level, dispatch};

use super::dispatch_rfft::*;
use super::scale::{scale_complex_slice_in_place, scale_slice_in_place};
use crate::kernels::execute::{SpectrumIn, execute_cfft};
use crate::kernels::rfft_native::NativeRfftPlan;
use crate::plan::CfftState;
use crate::types::{Complex, ComplexIn, ComplexOut, Float};

/// Internal dispatch bridge connecting `Float` (`f32`/`f64`) to `fearless_simd::dispatch!`.
#[doc(hidden)]
#[allow(private_interfaces)]
pub trait FloatSimdSealed: Float {
    fn dispatch_cfft<const IS_FORWARD: bool>(
        level: Level,
        state: &mut CfftState<Self>,
        input: &ComplexIn<'_, Self>,
        output: &mut ComplexOut<'_, Self>,
    );

    fn dispatch_rfft_native_forward(
        level: Level,
        order: usize,
        plan: &NativeRfftPlan<Self>,
        workspace: &mut [Self],
        input: &[Self],
        output: &mut ComplexOut<'_, Self>,
    ) -> bool;
    fn dispatch_rfft_native_backward(
        level: Level,
        order: usize,
        plan: &NativeRfftPlan<Self>,
        workspace: &mut [Self],
        input: &ComplexIn<'_, Self>,
        output: &mut [Self],
    ) -> bool;
    fn dispatch_rfft_native_forward_unordered(
        level: Level,
        order: usize,
        plan: &NativeRfftPlan<Self>,
        workspace: &mut [Self],
        input: &[Self],
        output: &mut [Self],
    ) -> bool;
    fn dispatch_rfft_native_backward_unordered(
        level: Level,
        order: usize,
        plan: &NativeRfftPlan<Self>,
        workspace: &mut [Self],
        input: &[Self],
        output: &mut [Self],
    ) -> bool;
    fn dispatch_zconvolve_accumulate(
        level: Level,
        order: usize,
        native_lanes: Option<usize>,
        dft_a: &[Self],
        dft_b: &[Self],
        dft_ab: &mut [Self],
        scaling: Self,
    );
    fn dispatch_zconvolve_accumulate_ordered_soa(
        level: Level,
        half: usize,
        a: (&[Self], &[Self]),
        b: (&[Self], &[Self]),
        acc_re: &mut [Self],
        acc_im: &mut [Self],
        scaling: Self,
    );
    #[allow(clippy::too_many_arguments)]
    fn dispatch_rfft_forward(
        level: Level,
        state: &mut CfftState<Self>,
        input: &[Self],
        buf_re: &mut [Self],
        buf_im: &mut [Self],
        output: &mut ComplexOut<'_, Self>,
        rfft_w: &[Self],
        rfft_w_k0: &[Self],
    );

    fn dispatch_rfft_backward(
        level: Level,
        state: &mut CfftState<Self>,
        input: &ComplexIn<'_, Self>,
        buf_re: &mut [Self],
        buf_im: &mut [Self],
        output: &mut [Self],
        rfft_w: &[Self],
    );

    fn dispatch_rfft_sqr_mag(
        level: Level,
        state: &mut CfftState<Self>,
        input: &[Self],
        buf_re: &mut [Self],
        buf_im: &mut [Self],
        output: &mut [Self],
        rfft_w: &[Self],
    );

    fn dispatch_rfft_native_spec_mul(
        level: Level,
        half: usize,
        re: &mut [Self],
        im: &mut [Self],
        spectrum: &SpectrumIn<'_, Self>,
    );

    #[allow(clippy::too_many_arguments)]
    fn dispatch_rfft_convolve(
        level: Level,
        state: &mut CfftState<Self>,
        input: &[Self],
        spectrum: &SpectrumIn<'_, Self>,
        buf_re: &mut [Self],
        buf_im: &mut [Self],
        output: &mut [Self],
        rfft_w: &[Self],
    );

    fn dispatch_scale_slice(level: Level, data: &mut [Self], scale: Self);

    fn dispatch_scale_complex_slice(level: Level, data: &mut [Complex<Self>], scale: Self);
}

macro_rules! impl_float_simd_dispatch {
    ($ty:ty) => {
        #[allow(private_interfaces)]
        impl FloatSimdSealed for $ty {
            fn dispatch_cfft<const IS_FORWARD: bool>(
                level: Level,
                state: &mut CfftState<Self>,
                input: &ComplexIn<'_, Self>,
                output: &mut ComplexOut<'_, Self>,
            ) {
                dispatch!(level, simd => execute_cfft::<IS_FORWARD, _, $ty>(simd, state, input, output));
            }

            fn dispatch_rfft_native_forward(
                level: Level,
                order: usize,
                plan: &NativeRfftPlan<Self>,
                workspace: &mut [Self],
                input: &[Self],
                output: &mut ComplexOut<'_, Self>,
            ) -> bool {
                #[inline(never)]
                fn run_order6(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    input: &[$ty],
                    output: &mut ComplexOut<'_, $ty>,
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_order6_simd::<_, $ty>(simd, plan, input, output))
                }
                #[inline(never)]
                fn run_order7(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut ComplexOut<'_, $ty>,
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_order7_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_order8(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut ComplexOut<'_, $ty>,
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_order8_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_order9(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut ComplexOut<'_, $ty>,
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_order9_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_generic(
                    level: Level,
                    order: usize,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut ComplexOut<'_, $ty>,
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_simd::<_, $ty>(simd, order, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_order10(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut ComplexOut<'_, $ty>,
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_order10_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_order11(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut ComplexOut<'_, $ty>,
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_order11_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                match order {
                    6 => run_order6(level, plan, input, output),
                    7 => run_order7(level, plan, workspace, input, output),
                    8 => run_order8(level, plan, workspace, input, output),
                    9 => run_order9(level, plan, workspace, input, output),
                    10 => run_order10(level, plan, workspace, input, output),
                    11 => run_order11(level, plan, workspace, input, output),
                    _ => run_generic(level, order, plan, workspace, input, output),
                }
            }

            fn dispatch_rfft_native_backward(
                level: Level,
                order: usize,
                plan: &NativeRfftPlan<Self>,
                workspace: &mut [Self],
                input: &ComplexIn<'_, Self>,
                output: &mut [Self],
            ) -> bool {
                #[inline(never)]
                fn run_order6(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    input: &ComplexIn<'_, $ty>,
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_backward_order6_simd::<_, $ty>(simd, plan, input, output))
                }
                #[inline(never)]
                fn run_generic(
                    level: Level,
                    order: usize,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &ComplexIn<'_, $ty>,
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_backward_simd::<_, $ty>(simd, order, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_order7(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &ComplexIn<'_, $ty>,
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_backward_order7_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_order10(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &ComplexIn<'_, $ty>,
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_backward_order10_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_order11(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &ComplexIn<'_, $ty>,
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_backward_order11_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                match order {
                    6 => run_order6(level, plan, input, output),
                    7 => run_order7(level, plan, workspace, input, output),
                    10 => run_order10(level, plan, workspace, input, output),
                    11 => run_order11(level, plan, workspace, input, output),
                    _ => run_generic(level, order, plan, workspace, input, output),
                }
            }

            fn dispatch_rfft_native_forward_unordered(
                level: Level,
                order: usize,
                plan: &NativeRfftPlan<Self>,
                workspace: &mut [Self],
                input: &[Self],
                output: &mut [Self],
            ) -> bool {
                #[inline(never)]
                fn run_order6(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    input: &[$ty],
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_unordered_order6_simd::<_, $ty>(simd, plan, input, output))
                }
                #[inline(never)]
                fn run_order8(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_unordered_order8_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_order9(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_unordered_order9_simd::<_, $ty>(simd, plan, workspace, input, output))
                }
                #[inline(never)]
                fn run_generic(
                    level: Level,
                    order: usize,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_forward_unordered_simd::<_, $ty>(simd, order, plan, workspace, input, output))
                }
                match order {
                    6 => run_order6(level, plan, input, output),
                    8 => run_order8(level, plan, workspace, input, output),
                    9 => run_order9(level, plan, workspace, input, output),
                    _ => run_generic(level, order, plan, workspace, input, output),
                }
            }

            fn dispatch_rfft_native_backward_unordered(
                level: Level,
                order: usize,
                plan: &NativeRfftPlan<Self>,
                workspace: &mut [Self],
                input: &[Self],
                output: &mut [Self],
            ) -> bool {
                #[inline(never)]
                fn run_order6(
                    level: Level,
                    plan: &NativeRfftPlan<$ty>,
                    input: &[$ty],
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_backward_unordered_order6_simd::<_, $ty>(simd, plan, input, output))
                }
                #[inline(never)]
                fn run_generic(
                    level: Level,
                    order: usize,
                    plan: &NativeRfftPlan<$ty>,
                    workspace: &mut [$ty],
                    input: &[$ty],
                    output: &mut [$ty],
                ) -> bool {
                    dispatch!(level, simd => run_rfft_native_backward_unordered_simd::<_, $ty>(simd, order, plan, workspace, input, output))
                }
                if order == 6 {
                    run_order6(level, plan, input, output)
                } else {
                    run_generic(level, order, plan, workspace, input, output)
                }
            }

            fn dispatch_zconvolve_accumulate(
                level: Level,
                order: usize,
                native_lanes: Option<usize>,
                dft_a: &[Self],
                dft_b: &[Self],
                dft_ab: &mut [Self],
                scaling: Self,
            ) {
                dispatch!(level, simd => run_zconvolve_accumulate_simd::<_, $ty>(simd, order, native_lanes, dft_a, dft_b, dft_ab, scaling));
            }

            #[inline(never)]
            fn dispatch_zconvolve_accumulate_ordered_soa(
                level: Level,
                half: usize,
                a: (&[Self], &[Self]),
                b: (&[Self], &[Self]),
                acc_re: &mut [Self],
                acc_im: &mut [Self],
                scaling: Self,
            ) {
                dispatch!(level, simd => run_zconvolve_accumulate_ordered_soa_simd::<_, $ty>(simd, half, a, b, acc_re, acc_im, scaling));
            }

            fn dispatch_rfft_forward(
                level: Level,
                state: &mut CfftState<Self>,
                input: &[Self],
                buf_re: &mut [Self],
                buf_im: &mut [Self],
                output: &mut ComplexOut<'_, Self>,
                rfft_w: &[Self],
                rfft_w_k0: &[Self],
            ) {
                dispatch!(level, simd => run_rfft_forward_simd::<_, $ty>(simd, state, input, buf_re, buf_im, output, rfft_w, rfft_w_k0));
            }

            fn dispatch_rfft_backward(
                level: Level,
                state: &mut CfftState<Self>,
                input: &ComplexIn<'_, Self>,
                buf_re: &mut [Self],
                buf_im: &mut [Self],
                output: &mut [Self],
                rfft_w: &[Self],
            ) {
                dispatch!(level, simd => run_rfft_backward_simd::<_, $ty>(simd, state, input, buf_re, buf_im, output, rfft_w));
            }

            fn dispatch_rfft_sqr_mag(
                level: Level,
                state: &mut CfftState<Self>,
                input: &[Self],
                buf_re: &mut [Self],
                buf_im: &mut [Self],
                output: &mut [Self],
                rfft_w: &[Self],
            ) {
                dispatch!(level, simd => run_rfft_sqr_mag_simd::<_, $ty>(simd, state, input, buf_re, buf_im, output, rfft_w));
            }

            fn dispatch_rfft_native_spec_mul(
                level: Level,
                half: usize,
                re: &mut [Self],
                im: &mut [Self],
                spectrum: &SpectrumIn<'_, Self>,
            ) {
                dispatch!(level, simd => run_rfft_native_spec_mul_simd::<_, $ty>(simd, half, re, im, spectrum));
            }

            fn dispatch_rfft_convolve(
                level: Level,
                state: &mut CfftState<Self>,
                input: &[Self],
                spectrum: &SpectrumIn<'_, Self>,
                buf_re: &mut [Self],
                buf_im: &mut [Self],
                output: &mut [Self],
                rfft_w: &[Self],
            ) {
                dispatch!(level, simd => run_rfft_convolve_simd::<_, $ty>(simd, state, input, spectrum, buf_re, buf_im, output, rfft_w));
            }

            fn dispatch_scale_slice(level: Level, data: &mut [Self], scale: Self) {
                dispatch!(level, simd => scale_slice_in_place::<_, $ty>(simd, data, scale));
            }

            fn dispatch_scale_complex_slice(
                level: Level,
                data: &mut [Complex<Self>],
                scale: Self,
            ) {
                dispatch!(level, simd => scale_complex_slice_in_place::<_, $ty>(simd, data, scale));
            }
        }
    };
}

impl_float_simd_dispatch!(f32);
impl_float_simd_dispatch!(f64);
