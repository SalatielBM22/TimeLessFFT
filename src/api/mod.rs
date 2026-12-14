// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Public `Cfft` and `Rfft` API types and SIMD dispatch glue.

use fearless_simd::Level;

pub(crate) mod cfft;
pub(crate) mod dispatch_rfft;
pub(crate) mod dispatch_sealed;
mod interleaved;
#[cfg(feature = "num-complex")]
mod num_complex;
pub(crate) mod rfft;
pub(crate) mod rfft_fdl;
pub(crate) mod rfft_unordered;
pub(crate) mod scale;

pub use cfft::Cfft;
pub use dispatch_sealed::FloatSimdSealed;
pub use rfft::Rfft;

/// Detect the best available SIMD [`Level`] (`std` runtime detection, or compile-time baseline in `no_std`).
#[inline]
pub fn detect_level() -> Level {
    Level::try_detect().unwrap_or_else(Level::baseline)
}
