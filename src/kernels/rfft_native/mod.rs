// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Clean-room native Real-to-Complex FFT (`RFFT`) kernels based on Swarztrauber (1982)
//! and Sorensen et al. (1987) Stockham decimation-in-time `radf4` / `radf8` factorizations.
//!
//! Layout between stages (`m * l1 == n`):
//! `src[0..n]` holds `m` contiguous half-complex planes of length `l1`:
//! - plane `0`: DC (`X_0(j)`)
//! - plane `k` (`1 <= k < m / 2`): `Re(X_k(j))`
//! - plane `m / 2` (`m >= 2`): Nyquist (`X_{m/2}(j)`)
//! - plane `m / 2 + k` (`1 <= k < m / 2`): `Im(X_k(j))`
//!
//! The final stage (`l1 == 4 -> l1' == 1`) transposes 4-element planes across `V::LANES`
//! frequencies and writes the Hermitian spectrum `X[0..=N/2]` directly to `ComplexOut`
//! (`AoS` or `SoA`) with zero separate post-processing pass.

mod backward_last;
mod backward_stages;
mod cmac;
mod forward_last;
mod forward_stages;
mod l1;
mod plan;
mod unordered;
mod unordered_reorder;

pub(crate) use cmac::{
    execute_rfft_native_spec_mul, execute_zconvolve_accumulate_native,
    execute_zconvolve_accumulate_ordered_soa, execute_zconvolve_accumulate_soa_fallback,
};
pub(crate) use l1::{
    execute_rfft_native_backward, execute_rfft_native_backward_order6,
    execute_rfft_native_backward_order7, execute_rfft_native_backward_order10,
    execute_rfft_native_backward_order11, execute_rfft_native_forward,
    execute_rfft_native_forward_order6, execute_rfft_native_forward_order7,
    execute_rfft_native_forward_order8, execute_rfft_native_forward_order9,
    execute_rfft_native_forward_order10, execute_rfft_native_forward_order11,
};
pub(crate) use plan::{
    NATIVE_RFFT_MIN_ORDER, NativeRfftPlan, NativeRfftVec, native_rfft_workspace_len,
};
pub(crate) use unordered::{
    execute_rfft_native_backward_unordered, execute_rfft_native_backward_unordered_order6,
    execute_rfft_native_forward_unordered, execute_rfft_native_forward_unordered_order6,
    execute_rfft_native_forward_unordered_order8, execute_rfft_native_forward_unordered_order9,
};
pub(crate) use unordered_reorder::{
    fallback_ordered_aos_to_unordered, fallback_ordered_soa_to_unordered,
    fallback_unordered_to_ordered_aos, fallback_unordered_to_ordered_soa,
    native_ordered_aos_to_unordered, native_ordered_soa_to_unordered,
    native_unordered_to_ordered_aos, native_unordered_to_ordered_soa,
};
