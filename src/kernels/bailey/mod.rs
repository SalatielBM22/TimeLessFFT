// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

#![allow(
    unknown_lints,
    clippy::chunks_exact_to_as_chunks,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::needless_range_loop
)]

//! Bailey's 4-Step Batched AoSoA FFT (`N = R * C`) for large power-of-two orders.
//!
//! Operates in **2 full-array memory passes** (zero global transpose pass):
//! 1. **Pass 1 (Batched Column FFTs + Fused Twiddle + `W x W` Micro-Transpose)**:
//!    Processes `W = V::LANES` adjacent columns (or `2 * W` = full 64 B cache line on
//!    128-bit backends) simultaneously, runs an L1-resident vertical Stockham FFT of size `R`
//!    using the build-time `FFTL.jl` symbolic `R8`/`R16` codelets, multiplies by
//!    $W_N^{k_1 (n_2 + l)}$, and scatters `W x W` micro-transposed tiles into `bailey_buf`.
//! 2. **Pass 2 (Zero-Copy Batched Row FFTs -> Contiguous Output)**:
//!    Feeds `&bailey_buf[..]` directly into the first vertical stage (zero `memcpy`),
//!    uses stage-count parity to always land the result in the target L1 buffer, and
//!    stores directly to `output[k_2 * R + k_1 .. +W]` (full 64 B cache-line stores).
//!
//! Generic over `V: SimdVec<S, F>`: runs at 128-bit (`f32x4`/`f64x2`) on NEON/SSE4.2
//! and 256-bit (`f32x8`/`f64x4`) on x86-64 AVX2/AVX-512.

mod execute;
mod state;
mod transpose;
mod vertical;

pub(crate) use execute::execute_bailey_cfft;
pub(crate) use state::BaileyState;
