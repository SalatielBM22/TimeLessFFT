# Architecture, Global Audit & Known Limitations

## 1. Execution Architecture

`zldsp-fft-rs` uses a three-tier power-of-two FFT engine selected deterministically at plan creation (`CfftState::new`), preserving `#![no_std]` (`alloc`) and `#![forbid(unsafe_code)]`:

| Size Regime | Engine | SIMD Width | Notes |
|---|---|---|---|
| `N = 1..32` (`order 0..=5`) | Hard-coded straight-line kernels (`src/kernel.rs`) | 128-bit | Zero ping-pong overhead |
| `N = 64..8192` (`f32`) / `64..4096` (`f64`) | Stockham DIT AoSoA `{R16, R8, R4}` (`src/radix.rs`, `src/radix256.rs`) | **128-bit** (NEON, SSE4.2, WASM128) / **256-bit YMM** (AVX2, AVX-512) | Uses build-time `FFTL.jl` symbolic `R8 = 4×2` & `R16 = 4×4` butterflies (`build.rs`, 0 `fneg`) |
| `N = 16384..32768` (`f32`) / `8192..32768` (`f64`) | Hybrid Cooley-Tukey DIF + L1 Micro-FFTs + 64-row tiled transpose (`src/execute.rs`) | 128-bit | Empirically **1.14×–1.39× faster** than 4-step Bailey on Cortex-A78 4-way L1D |
| `N >= 65536` (`order >= 16`) | Bailey's 4-Step Batched AoSoA (`src/bailey.rs`) | **128-bit** / **256-bit YMM** | Fixed 2 full-array passes (`R × C`) with L1-resident vertical `R8`/`R16` sub-FFTs and 64-byte cache-color padding |

### Why Bailey 4-Step is Gated to `N >= 65536` (Measured A/B on Cortex-A78)
On ARM64 Cortex-A78 (64 KiB 4-way L1D, 16 KiB set stride), Bailey 4-step AoSoA was benchmarked directly against Hybrid DIF at `N = 8192..32768`:
- `N = 8192 CFFT f64`: Bailey `83.28 µs` vs Hybrid DIF **`63.12 µs`** (Hybrid 1.32× faster)
- `N = 16384 CFFT f32`: Bailey `97.03 µs` vs Hybrid DIF **`83.20 µs`** (Hybrid 1.17× faster)
- `N = 16384 CFFT f64`: Bailey `191.76 µs` vs Hybrid DIF **`140.65 µs`** (Hybrid 1.39× faster)
- `N = 32768 CFFT f32`: Bailey `195.13 µs` vs Hybrid DIF **`173.00 µs`** (Hybrid 1.13× faster)

Root cause: Bailey's Pass 1 gathers `R` rows at power-of-two stride `C` from `input` and Pass 2 scatters `C` rows at stride `R` to `output`, causing 4-way L1D set-associativity conflicts when `N` still fits in L2. Above L2 (`N >= 65536`), Bailey's fixed 2 full-array passes avoid multi-pass DRAM DIF traffic.

## 2. Numerical & Assembly Guarantees (Verified in CI)
- **Metrology (`tests/fft_tests.rs`)**:
  - `f32`: `SNR > 120 dB` (measured `> 135 dB` vs `f64` DFT oracle), Parseval relative error `< 1e-5`.
  - `f64`: `SNR > 255 dB` against an `f64` direct DFT reference (and `> 315 dB` for the `R8`/`R16` codelets against an independent 50-dps `mpmath` oracle), Parseval relative error `< 1e-13`.
  - Twiddles generated via double-double first-octant anchors (`SplitTable`) + 8-octant symmetry (`src/twiddle.rs`).
- **Multi-ISA Assembly Audit (`scripts/check_asm.py`, `.github/workflows/ci.yml`)**:
  - **0 inner-loop panic edges** across `aarch64-neon`, `x86_64-sse42`, and `x86_64-avx2-fma`.
  - **0 heap allocations** in hot execution kernels.
  - **0 NEON `fneg`** instructions in hot vector loops (`aarch64`).
  - **Bounded stack frames**: `<= 1024 B` on `aarch64` (measured `416 B`), `<= 2048 B` on `x86_64`.

## 3. Known Limitations & Scope Boundaries
1. **Power-of-two lengths only**: Supports $N = 2^k$ only (no mixed-radix 3/5/7 or Bluestein/Rader arbitrary lengths — those belong to `rtfft-rs`).
2. **Plan-time heap allocation (`alloc`)**: Execution is strictly zero-allocation, but `Cfft::new` / `Rfft::new` allocate workspace and twiddle buffers via `alloc::vec::Vec`.
3. **Unnormalized inverse convention**: Matches `ZL-Audio/zldsp_fft` verbatim — `Cfft::backward(forward(x)) == N * x` and `Rfft::backward(forward(x)) == (N / 2) * x`. Callers must scale if unit-gain roundtrip is required.
4. **256-bit SIMD coverage**: Stockham (`N = 64..8192`) and Bailey (`N >= 65536`) widen to 256-bit `f32x8`/`f64x4` on AVX2/AVX-512; the Hybrid DIF tier (`N = 16384..32768` f32 / `8192..32768` f64) and RFFT pre/post untangle loops remain 128-bit, and AVX-512 uses 256-bit YMM rather than 512-bit ZMM (avoiding AVX-512 downclocking and register-file divergence).
5. **Single-threaded execution**: No internal thread pool; parallelize externally across independent channels/frames with separate plans.
6. **Subnormal handling**: Portable library code does not modify CPU `MXCSR`/`FPCR.FZ` flags; real-time audio hosts should enable FTZ/DAZ on the audio thread.
