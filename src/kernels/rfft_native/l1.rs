// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

use fearless_simd::Simd;

use crate::kernels::split::tail;
use crate::simd::{FloatSimd, SimdVec};
use crate::types::{ComplexIn, ComplexOut, Float};

use super::backward_last::*;
use super::backward_stages::*;
use super::forward_last::*;
use super::forward_stages::*;
use super::plan::*;

/// Const-generic `radf4_stage` for L1-resident small sizes (`N = 64, 256, 512`).
/// Eliminates runtime stride/bound GPRs and enables full inner-loop unrolling with `0` spills.
#[inline(always)]
pub(super) fn radf4_stage_const<
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
    const M: usize,
    const L1_OUT: usize,
>(
    simd: S,
    src: &[F],
    dst: &mut [F],
    qs: usize,
    stage_w: &[F],
) {
    radf4_stage::<S, F, V>(simd, src, dst, M, L1_OUT, qs, stage_w);
}

/// Specialized L1-resident forward RFFT for `N = 64` (`f32` and `f64`) using `<= 1 KiB` stack buffers
/// (avoids `workspace` sizing limits at `N = 64` and stays well below the 4 KiB stack-probe threshold).
#[inline(always)]
pub(crate) fn execute_rfft_native_forward_order6<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    S: Simd,
    F: FloatSimd<S>,
    F::Vec: NativeRfftVec<S, F>,
    V: NativeRfftVec<S, F>,
{
    let expected_last_lanes = if 7 < V::LANES {
        F::Vec::LANES
    } else {
        V::LANES
    };
    if plan.last_lanes != expected_last_lanes {
        return false;
    }
    let mut buf0 = [F::ZERO; 64];
    let mut buf1 = [F::ZERO; 64];
    radf4_first::<S, F, V>(simd, input, &mut buf0, 16, 16);
    if 4 >= V::LANES {
        radf4_stage_const::<S, F, V, 4, 4>(
            simd,
            &buf0,
            &mut buf1,
            16,
            &plan.mid_w[plan.mid_offsets[0]..],
        );
    } else {
        radf4_stage_const::<S, F, F::Vec, 4, 4>(
            simd,
            &buf0,
            &mut buf1,
            16,
            &plan.mid_w[plan.mid_offsets[0]..],
        );
    }
    if 7 < V::LANES {
        radf4_last::<S, F, F::Vec>(simd, &buf1, output, 16, &plan.last_w);
    } else {
        radf4_last::<S, F, V>(simd, &buf1, output, 16, &plan.last_w);
    }
    true
}

/// Specialized L1-resident forward RFFT for `N = 128` (`f32` and `f64`), zero-init-free via workspace `[F; 128]`.
#[inline(always)]
pub(crate) fn execute_rfft_native_forward_order7<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    S: Simd,
    F: FloatSimd<S>,
    V: NativeRfftVec<S, F>,
{
    if plan.last_lanes != V::LANES {
        return false;
    }
    let Some((buf0, rest)) = split_colored_workspace(
        workspace,
        128,
        input.as_ptr() as usize,
        complex_out_addr(output),
    ) else {
        return false;
    };
    let (Ok(b0), Ok(b1)) = (
        <&mut [F; 128]>::try_from(&mut buf0[..128]),
        <&mut [F; 128]>::try_from(&mut rest[..128]),
    ) else {
        return false;
    };
    radf8_first::<S, F, V>(simd, input, b0, 16, 32);
    if 4 >= V::LANES {
        radf4_stage_const::<S, F, V, 8, 4>(simd, b0, b1, 32, &plan.mid_w[plan.mid_offsets[0]..]);
    } else {
        radf4_stage_const::<S, F, F::Vec, 8, 4>(
            simd,
            b0,
            b1,
            32,
            &plan.mid_w[plan.mid_offsets[0]..],
        );
    }
    radf4_last::<S, F, V>(simd, b1, output, 32, &plan.last_w);
    true
}

/// Specialized L1-resident forward RFFT for `N = 256` (`f32` and `f64`), zero-init-free via workspace `[F; 256]`.
#[inline(always)]
pub(crate) fn execute_rfft_native_forward_order8<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    S: Simd,
    F: FloatSimd<S>,
    V: NativeRfftVec<S, F>,
{
    if plan.last_lanes != V::LANES {
        return false;
    }
    let Some((buf0, rest)) = split_colored_workspace(
        workspace,
        256,
        input.as_ptr() as usize,
        complex_out_addr(output),
    ) else {
        return false;
    };
    let (Ok(b0), Ok(b1)) = (
        <&mut [F; 256]>::try_from(&mut buf0[..256]),
        <&mut [F; 256]>::try_from(&mut rest[..256]),
    ) else {
        return false;
    };
    radf4_first::<S, F, V>(simd, input, b0, 64, 64);
    radf4_stage_const::<S, F, V, 4, 16>(simd, b0, b1, 64, &plan.mid_w[plan.mid_offsets[0]..]);
    if 4 >= V::LANES {
        radf4_stage_const::<S, F, V, 16, 4>(simd, b1, b0, 64, &plan.mid_w[plan.mid_offsets[1]..]);
    } else {
        radf4_stage_const::<S, F, F::Vec, 16, 4>(
            simd,
            b1,
            b0,
            64,
            &plan.mid_w[plan.mid_offsets[1]..],
        );
    }
    radf4_last::<S, F, V>(simd, b0, output, 64, &plan.last_w);
    true
}

/// Specialized L1-resident forward RFFT for `N = 512` (`f32` and `f64`), zero-init-free via workspace `[F; 512]`.
#[inline(always)]
pub(crate) fn execute_rfft_native_forward_order9<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    S: Simd,
    F: FloatSimd<S>,
    V: NativeRfftVec<S, F>,
{
    if plan.last_lanes != V::LANES {
        return false;
    }
    let Some((buf0, rest)) = split_colored_workspace(
        workspace,
        512,
        input.as_ptr() as usize,
        complex_out_addr(output),
    ) else {
        return false;
    };
    let (Ok(b0), Ok(b1)) = (
        <&mut [F; 512]>::try_from(&mut buf0[..512]),
        <&mut [F; 512]>::try_from(&mut rest[..512]),
    ) else {
        return false;
    };
    radf8_first::<S, F, V>(simd, input, b0, 64, 128);
    radf4_stage_const::<S, F, V, 8, 16>(simd, b0, b1, 128, &plan.mid_w[plan.mid_offsets[0]..]);
    if 4 >= V::LANES {
        radf4_stage_const::<S, F, V, 32, 4>(simd, b1, b0, 128, &plan.mid_w[plan.mid_offsets[1]..]);
    } else {
        radf4_stage_const::<S, F, F::Vec, 32, 4>(
            simd,
            b1,
            b0,
            128,
            &plan.mid_w[plan.mid_offsets[1]..],
        );
    }
    radf4_last::<S, F, V>(simd, b0, output, 128, &plan.last_w);
    true
}

/// Specialized L1-resident forward RFFT for `N = 1024` (`f32` and `f64`), zero-init-free via workspace `[F; 1024]`.
#[inline(always)]
pub(crate) fn execute_rfft_native_forward_order10<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    S: Simd,
    F: FloatSimd<S>,
    V: NativeRfftVec<S, F>,
{
    if plan.last_lanes != V::LANES {
        return false;
    }
    let Some((buf0, rest)) = split_colored_workspace(
        workspace,
        1024,
        input.as_ptr() as usize,
        complex_out_addr(output),
    ) else {
        return false;
    };
    let (Ok(b0), Ok(b1)) = (
        <&mut [F; 1024]>::try_from(&mut buf0[..1024]),
        <&mut [F; 1024]>::try_from(&mut rest[..1024]),
    ) else {
        return false;
    };
    radf4_first::<S, F, V>(simd, input, b0, 256, 256);
    radf4_stage_const::<S, F, V, 4, 64>(simd, b0, b1, 256, &plan.mid_w[plan.mid_offsets[0]..]);
    radf4_stage_const::<S, F, V, 16, 16>(simd, b1, b0, 256, &plan.mid_w[plan.mid_offsets[1]..]);
    if 4 >= V::LANES {
        radf4_stage_const::<S, F, V, 64, 4>(simd, b0, b1, 256, &plan.mid_w[plan.mid_offsets[2]..]);
    } else {
        radf4_stage_const::<S, F, F::Vec, 64, 4>(
            simd,
            b0,
            b1,
            256,
            &plan.mid_w[plan.mid_offsets[2]..],
        );
    }
    radf4_last::<S, F, V>(simd, b1, output, 256, &plan.last_w);
    true
}

/// Specialized L1-resident forward RFFT for `N = 2048` (`f32` and `f64`).
/// Uses quadrant stride padding (`qs = 512 + 8` for `f64`) to break 4096 B L1D 8-way set conflicts.
#[inline(always)]
pub(crate) fn execute_rfft_native_forward_order11<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    S: Simd,
    F: FloatSimd<S>,
    V: NativeRfftVec<S, F>,
{
    if plan.last_lanes != V::LANES {
        return false;
    }
    let Some((buf0, rest)) = split_colored_workspace(
        workspace,
        2048,
        input.as_ptr() as usize,
        complex_out_addr(output),
    ) else {
        return false;
    };
    let q = 512usize;
    let qs = q + native_rfft_quad_pad::<F>(q);
    let buf_len = 4 * qs;
    let b0 = &mut buf0[..buf_len];
    let b1 = &mut rest[..buf_len];
    radf8_first::<S, F, V>(simd, input, b0, 256, qs);
    radf4_stage_const::<S, F, V, 8, 64>(simd, b0, b1, qs, &plan.mid_w[plan.mid_offsets[0]..]);
    radf4_stage_const::<S, F, V, 32, 16>(simd, b1, b0, qs, &plan.mid_w[plan.mid_offsets[1]..]);
    if 4 >= V::LANES {
        radf4_stage_const::<S, F, V, 128, 4>(simd, b0, b1, qs, &plan.mid_w[plan.mid_offsets[2]..]);
    } else {
        radf4_stage_const::<S, F, F::Vec, 128, 4>(
            simd,
            b0,
            b1,
            qs,
            &plan.mid_w[plan.mid_offsets[2]..],
        );
    }
    if qs > q {
        radf4_last_strided::<S, F, V>(simd, b1, output, 512, qs, &plan.last_w);
    } else {
        radf4_last::<S, F, V>(simd, b1, output, 512, &plan.last_w);
    }
    true
}

/// Execute generic native forward RFFT (`N = 1024..=32768`) using ping-pong buffers inside `workspace`.
#[inline(always)]
pub(crate) fn execute_rfft_native_forward<S, F, V>(
    simd: S,
    order: usize,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &[F],
    output: &mut ComplexOut<'_, F>,
) -> bool
where
    S: Simd,
    F: FloatSimd<S>,
    V: NativeRfftVec<S, F>,
{
    let n = 1usize << order;
    if plan.last_lanes != V::LANES {
        return false;
    }
    let Some((buf0, rest)) = split_colored_workspace(
        workspace,
        n,
        input.as_ptr() as usize,
        complex_out_addr(output),
    ) else {
        return false;
    };
    let q = n / 4;
    let qs = q + native_rfft_quad_pad::<F>(q);
    let buf_len = 4 * qs;
    let Some(buf0) = buf0.get_mut(..buf_len) else {
        return false;
    };
    let Some(buf1) = rest.get_mut(..buf_len) else {
        return false;
    };

    let mut m = if order.is_multiple_of(2) {
        let l1_out = n / 4;
        radf4_first::<S, F, V>(simd, input, buf0, l1_out, qs);
        4
    } else {
        let l1_out = n / 8;
        radf8_first::<S, F, V>(simd, input, buf0, l1_out, qs);
        8
    };
    let mut l1 = n / m;
    let mut in_buf0 = true;

    for &w_off in &plan.mid_offsets {
        let l1_out = l1 / 4;
        let Some(stage_w) = plan.mid_w.get(w_off..) else {
            return false;
        };
        let (src, dst) = if in_buf0 {
            (&buf0[..], &mut buf1[..])
        } else {
            (&buf1[..], &mut buf0[..])
        };

        if l1_out >= V::LANES {
            radf4_stage_generic::<S, F, V>(simd, src, dst, m, l1_out, qs, stage_w);
        } else {
            // l1_out == 4 on f32x8 (V::LANES == 8): execute exact-width 128-bit f32x4 stage.
            radf4_stage_generic::<S, F, F::Vec>(simd, src, dst, m, 4, qs, stage_w);
        }

        m *= 4;
        l1 = l1_out;
        in_buf0 = !in_buf0;
    }

    let last_src = if in_buf0 { &buf0[..] } else { &buf1[..] };
    radf4_last_strided::<S, F, V>(simd, last_src, output, m, qs, &plan.last_w);
    true
}

// ============================================================================
// Clean-room native Complex-to-Real Inverse RFFT (Stockham DIF radb4 / radb8)
// Exact linear adjoint of radf4 / radf8 with 0.5 scaling on DC & Nyquist only,
// yielding backward(forward(x)) == (N / 2) * x.
// ============================================================================

/// Specialized L1-resident backward RFFT for `N = 64` (`f32` and `f64`) using `<= 1 KiB` stack buffers.
#[inline(always)]
pub(crate) fn execute_rfft_native_backward_order6<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    input: &ComplexIn<'_, F>,
    output: &mut [F],
) -> bool
where
    S: Simd,
    F: FloatSimd<S>,
    F::Vec: NativeRfftVec<S, F>,
    V: NativeRfftVec<S, F>,
{
    let expected_last_lanes = if 7 < V::LANES {
        F::Vec::LANES
    } else {
        V::LANES
    };
    if plan.last_lanes != expected_last_lanes {
        return false;
    }
    let mut buf0 = [F::ZERO; 64];
    let mut buf1 = [F::ZERO; 64];
    if 7 < V::LANES {
        radb4_first::<S, F, F::Vec>(simd, input, &mut buf0, 16, &plan.last_w);
    } else {
        radb4_first::<S, F, V>(simd, input, &mut buf0, 16, &plan.last_w);
    }
    if 4 >= V::LANES {
        radb4_stage::<S, F, V>(
            simd,
            &buf0,
            &mut buf1,
            4,
            4,
            &plan.mid_w[plan.mid_offsets[0]..],
        );
    } else {
        radb4_stage::<S, F, F::Vec>(
            simd,
            &buf0,
            &mut buf1,
            4,
            4,
            &plan.mid_w[plan.mid_offsets[0]..],
        );
    }
    radb4_last::<S, F, V>(simd, &buf1, output, 16);
    true
}

/// Const-generic `radb4_stage` for L1-resident sizes (`N = 1024, 2048`).
#[inline(always)]
pub(super) fn radb4_stage_const<
    S: Simd,
    F: Float,
    V: SimdVec<S, F>,
    const M_OUT: usize,
    const L1_IN: usize,
>(
    simd: S,
    src: &[F],
    dst: &mut [F],
    stage_w: &[F],
) {
    radb4_stage::<S, F, V>(simd, src, dst, M_OUT, L1_IN, stage_w);
}

/// Specialized L1-resident backward RFFT for `N = 128` (`f32` and `f64`), zero-init-free via workspace `[F; 128]`.
#[inline(always)]
pub(crate) fn execute_rfft_native_backward_order7<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &ComplexIn<'_, F>,
    output: &mut [F],
) -> bool
where
    S: Simd,
    F: FloatSimd<S>,
    V: NativeRfftVec<S, F>,
{
    if plan.last_lanes != V::LANES {
        return false;
    }
    let Some((buf0, rest)) = split_colored_workspace(
        workspace,
        128,
        complex_in_addr(input),
        output.as_ptr() as usize,
    ) else {
        return false;
    };
    let (Ok(b0), Ok(b1)) = (
        <&mut [F; 128]>::try_from(&mut buf0[..128]),
        <&mut [F; 128]>::try_from(&mut rest[..128]),
    ) else {
        return false;
    };
    radb4_first::<S, F, V>(simd, input, b0, 32, &plan.last_w);
    if 4 >= V::LANES {
        radb4_stage_const::<S, F, V, 8, 4>(simd, b0, b1, &plan.mid_w[plan.mid_offsets[0]..]);
    } else {
        radb4_stage_const::<S, F, F::Vec, 8, 4>(simd, b0, b1, &plan.mid_w[plan.mid_offsets[0]..]);
    }
    radb8_last::<S, F, V>(simd, b1, output, 16);
    true
}

/// Specialized L1-resident backward RFFT for `N = 1024` (`f32` and `f64`).
#[inline(always)]
pub(crate) fn execute_rfft_native_backward_order10<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &ComplexIn<'_, F>,
    output: &mut [F],
) -> bool
where
    S: Simd,
    F: FloatSimd<S>,
    V: NativeRfftVec<S, F>,
{
    if plan.last_lanes != V::LANES {
        return false;
    }
    let Some((buf0, rest)) = split_colored_workspace(
        workspace,
        1024,
        complex_in_addr(input),
        output.as_ptr() as usize,
    ) else {
        return false;
    };
    let (Ok(b0), Ok(b1)) = (
        <&mut [F; 1024]>::try_from(&mut buf0[..1024]),
        <&mut [F; 1024]>::try_from(&mut rest[..1024]),
    ) else {
        return false;
    };
    radb4_first::<S, F, V>(simd, input, b0, 256, &plan.last_w);
    if 4 >= V::LANES {
        radb4_stage_const::<S, F, V, 64, 4>(simd, b0, b1, &plan.mid_w[plan.mid_offsets[2]..]);
    } else {
        radb4_stage_l1_4::<S, F, F::Vec>(simd, b0, b1, 64, &plan.mid_w[plan.mid_offsets[2]..]);
    }
    radb4_stage_const::<S, F, V, 16, 16>(simd, b1, b0, &plan.mid_w[plan.mid_offsets[1]..]);
    radb4_stage_const::<S, F, V, 4, 64>(simd, b0, b1, &plan.mid_w[plan.mid_offsets[0]..]);
    radb4_last::<S, F, V>(simd, b1, output, 256);
    true
}

/// Specialized L1-resident backward RFFT for `N = 2048` (`f32` and `f64`).
#[inline(always)]
pub(crate) fn execute_rfft_native_backward_order11<S, F, V>(
    simd: S,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &ComplexIn<'_, F>,
    output: &mut [F],
) -> bool
where
    S: Simd,
    F: FloatSimd<S>,
    V: NativeRfftVec<S, F>,
{
    if plan.last_lanes != V::LANES {
        return false;
    }
    let Some((buf0, rest)) = split_colored_workspace(
        workspace,
        2048,
        complex_in_addr(input),
        output.as_ptr() as usize,
    ) else {
        return false;
    };
    let (Ok(b0), Ok(b1)) = (
        <&mut [F; 2048]>::try_from(&mut buf0[..2048]),
        <&mut [F; 2048]>::try_from(&mut rest[..2048]),
    ) else {
        return false;
    };
    radb4_first::<S, F, V>(simd, input, b0, 512, &plan.last_w);
    if 4 >= V::LANES {
        radb4_stage_const::<S, F, V, 128, 4>(simd, b0, b1, &plan.mid_w[plan.mid_offsets[2]..]);
    } else {
        radb4_stage_l1_4::<S, F, F::Vec>(simd, b0, b1, 128, &plan.mid_w[plan.mid_offsets[2]..]);
    }
    radb4_stage_const::<S, F, V, 32, 16>(simd, b1, b0, &plan.mid_w[plan.mid_offsets[1]..]);
    radb4_stage_const::<S, F, V, 8, 64>(simd, b0, b1, &plan.mid_w[plan.mid_offsets[0]..]);
    radb8_last::<S, F, V>(simd, b1, output, 256);
    true
}

/// Execute native backward RFFT (`N = 256..=32768`) using ping-pong buffers inside `workspace`.
#[inline(always)]
pub(crate) fn execute_rfft_native_backward<S, F, V>(
    simd: S,
    order: usize,
    plan: &NativeRfftPlan<F>,
    workspace: &mut [F],
    input: &ComplexIn<'_, F>,
    output: &mut [F],
) -> bool
where
    S: Simd,
    F: FloatSimd<S>,
    V: NativeRfftVec<S, F>,
{
    let n = 1usize << order;
    if plan.last_lanes != V::LANES {
        return false;
    }
    let Some((buf0, rest)) = split_colored_workspace(
        workspace,
        n,
        complex_in_addr(input),
        output.as_ptr() as usize,
    ) else {
        return false;
    };
    let buf0 = &mut buf0[..n];
    let buf1 = &mut rest[..n];

    let mut m = n / 4;
    radb4_first::<S, F, V>(simd, input, buf0, m, &plan.last_w);
    let mut l1 = 4usize;
    let mut in_buf0 = true;

    for &w_off in plan.mid_offsets.iter().rev() {
        m /= 4;
        let stage_w = tail(&plan.mid_w, w_off);
        let (src, dst) = if in_buf0 {
            (&buf0[..], &mut buf1[..])
        } else {
            (&buf1[..], &mut buf0[..])
        };

        if l1 >= V::LANES {
            radb4_stage::<S, F, V>(simd, src, dst, m, l1, stage_w);
        } else {
            // l1 == 4 on f32x8 (V::LANES == 8): execute exact-width 128-bit f32x4 stage.
            radb4_stage_l1_4::<S, F, F::Vec>(simd, src, dst, m, stage_w);
        }

        l1 *= 4;
        in_buf0 = !in_buf0;
    }

    let last_src = if in_buf0 { &buf0[..] } else { &buf1[..] };
    if order.is_multiple_of(2) {
        radb4_last::<S, F, V>(simd, last_src, output, l1);
    } else {
        radb8_last::<S, F, V>(simd, last_src, output, l1);
    }
    true
}

// ============================================================================
// Clean-room Unordered RFFT & `zconvolve_accumulate`
//
// Opaque per-plan frequency-domain layout of length `N`:
//   - `[0]`: DC (real)
//   - `[1]`: Nyquist (real)
//   - `[2..4]`: X[N/4] = (re, im)
//   - `[4 .. 4 + n_vec * 8 * W]`: `n_vec = (N/8 - 1) / W` sequential blocks of
//     4 SoA complex pairs of width `W` (`[y0_re[W], y0_im[W], y3_re[W], y3_im[W],
//     y1_re[W], y1_im[W], y2_re[W], y2_im[W]]`), with zero `reverse(simd)`,
//     zero AoS interleave, and zero 4-quadrant scatter.
//   - `[4 + n_vec * 8 * W .. N]`: scalar AoS `(re, im)` pairs for `k = N/8`
//     (`mid0`, `mid1`) and the remaining `<= W - 1` tail bins.
// ============================================================================
