// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Error types and boundary validation helpers for `timeless-fft`.

use core::fmt;

/// Maximum supported FFT order (`1 << 26 = 67_108_864` elements).
///
/// This bound prevents shift overflow (`1usize << order`) and excessive
/// workspace allocation uniformly on both 32-bit and 64-bit targets.
pub const MAX_FFT_ORDER: usize = 26;

/// Error returned by fallible `Cfft` and `Rfft` constructors and processing methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FftError {
    /// Requested transform `order` is outside the supported `[min, max]` range.
    InvalidOrder {
        /// The requested `order` value.
        order: usize,
        /// Minimum valid order for this transform (`0` for `Cfft`, `1` for `Rfft`).
        min: usize,
        /// Maximum valid order (`MAX_FFT_ORDER`).
        max: usize,
    },
    /// A caller-supplied slice was shorter than required by the plan.
    LengthMismatch {
        /// Role of the buffer that failed validation (e.g., `"input"`, `"output"`).
        buffer: &'static str,
        /// Minimum required length in elements.
        expected: usize,
        /// Actual length of the provided slice.
        actual: usize,
    },
    /// An [`crate::UnorderedSpectrum`] was produced by a plan with an incompatible
    /// transform order or internal SIMD layout.
    IncompatibleSpectrum {
        /// Transform order expected by the `Rfft` plan.
        expected_order: usize,
        /// Transform order tagged on the spectrum.
        actual_order: usize,
        /// Internal layout identifier expected by the `Rfft` plan.
        expected_layout: u8,
        /// Internal layout identifier tagged on the spectrum.
        actual_layout: u8,
    },
    /// A serialized [`crate::Wisdom`] payload was syntactically or semantically invalid.
    InvalidWisdom {
        /// 1-based line number where parsing failed (`0` if empty or missing header).
        line: usize,
        /// Short static explanation of the parse error.
        reason: &'static str,
    },
}

impl fmt::Display for FftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidOrder { order, min, max } => {
                write!(f, "invalid FFT order {order}: expected {min}..={max}")
            }
            Self::LengthMismatch {
                buffer,
                expected,
                actual,
            } => write!(
                f,
                "buffer `{buffer}` length mismatch: expected at least {expected}, got {actual}"
            ),
            Self::IncompatibleSpectrum {
                expected_order,
                actual_order,
                expected_layout,
                actual_layout,
            } => write!(
                f,
                "incompatible unordered spectrum: expected (order={expected_order}, layout={expected_layout}), got (order={actual_order}, layout={actual_layout})"
            ),
            Self::InvalidWisdom { line, reason } => {
                write!(f, "invalid wisdom at line {line}: {reason}")
            }
        }
    }
}

impl core::error::Error for FftError {}

#[inline(always)]
pub(crate) fn check_order(order: usize, min: usize) -> Result<(), FftError> {
    if order < min || order > MAX_FFT_ORDER {
        return Err(FftError::InvalidOrder {
            order,
            min,
            max: MAX_FFT_ORDER,
        });
    }
    Ok(())
}

#[inline(always)]
pub(crate) fn check_len(
    buffer: &'static str,
    actual: usize,
    expected: usize,
) -> Result<(), FftError> {
    if actual < expected {
        return Err(FftError::LengthMismatch {
            buffer,
            expected,
            actual,
        });
    }
    Ok(())
}

#[cold]
#[inline(never)]
pub(crate) fn panic_fft_error(err: FftError) -> ! {
    panic!("{err}")
}
