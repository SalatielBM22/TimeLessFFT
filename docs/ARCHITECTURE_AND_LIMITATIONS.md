# Architecture, Metrology, and Known Limitations

This document records the final architecture, module organization, empirical A/B findings, `>= 128-bit` `mpmath` metrological verification, assembly guarantees, and explicit limitations of `zldsp-fft-rs`.

## 1. Module Organization (`src/`)

The crate is organized into four focused layers under `#![no_std]` (`alloc`) and `#![forbid(unsafe_code)]`:

```text
src/
├── lib.rs                 # Public API (Cfft, Rfft, Complex, Float, Level, detect_level)
├── types.rs               # Float trait, Complex<F>, AoS / Interleaved / SoA views
├── simd/
│   └── mod.rs             # SimdVec, FloatSimd (128-bit & 256-bit), SimdPreferredWidth, transposes
├── plan/
│   ├── mod.rs             # CfftState, StageType, Stockham/Hybrid/Bailey planner & cache thresholds
│   ├── twiddle.rs         # Double-double SplitTable, 8-octant roots, dense R4/R8/RFFT twiddles
│   └── constants.rs       # Precomputed double-double twiddle anchors
└── kernels/
    ├── mod.rs             # Kernel exports + build.rs generated symbolic codelets (R8=4x2, R16=4x4)
    ├── small.rs           # Hard-coded small-order CFFT kernels (orders 0..=5)
    ├── radix128.rs        # 128-bit AoSoA Stockham & DIF kernels (NEON, SSE4.2, WASM128)
    ├── radix256.rs        # 256-bit AoSoA Stockham engine (AVX2+FMA, AVX-512)
    ├── bailey.rs          # Bailey's 4-Step Batched AoSoA engine (N >= 65536)
    └── execute.rs         # Top-level CFFT (Stockham/Hybrid/Bailey) & RFFT execution dispatch
```

## 2. Three-Tier Execution Architecture

| Tier | Trigger | Engine | Key Properties |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Small & L1/L2 Stockham)** | `order <= 14` (`f32`), `order <= 12` (`f64`) | `kernels/small.rs`, `kernels/radix128.rs`, `kernels/radix256.rs` | Compile-time specialized `execute_stockham_cfft_fixed<6..=14>`, symbolic `FFTL.jl`-inspired `R8`/`R16` codelets (0 `fneg`), 128-bit AoSoA-4 (NEON/SSE4.2) and 256-bit AoSoA-8/4 (AVX2/AVX-512). |
| **Tier 2 (Hybrid DIF + Micro + Transpose)** | `order = 15` (`f32`), `order = 13..=15` (`f64`) | `kernels/execute.rs` + `kernels/radix128.rs` | Depth-first radix-4 DIF macro stages into L1-resident Stockham micro-FFTs + 64-row cache-color-padded terminal transpose. |
| **Tier 3 (Bailey 4-Step Batched AoSoA)** | `order >= 16` (`N >= 65536`) | `kernels/bailey.rs` | `N = R × C` decomposition with 2 full-array memory passes, L1-resident vertical `R8`/`R16` sub-FFTs, and 64-byte cache-color padding on `bailey_buf`. |

### 2.1 `f32` Valley Elimination: Register Pressure & 4-Way L1D Findings (Cortex-A78)

Literature on bandwidth-bound Stockham FFTs (*FFTL.jl*, arXiv:2612.00427; *Bandwidth, Not FLOPS*, arXiv:2609.32237) motivates minimizing memory passes with `{R16, R8}`. Empirical hardware auditing on ARM Cortex-A78 (32 × 128-bit NEON registers, 64 KiB **4-way** L1D) revealed two crucial microarchitectural constraints:

1. **Twiddled `Radix16` spills on 32-register NEON**: A twiddled intermediate/last `radix16` stage requires 32 vector registers for data alone, forcing `217` stack spills (`1792 B` stack frame) and 16 concurrent streams that thrash 4-way L1D (`N=4096` regressed from `13.61 µs` to `17.60 µs`). By contrast, untwiddled **`Radix16FirstPass`** fits in registers and eliminates one full memory pass.
2. **4-way L1D conflict & premature Hybrid DIF at `N = 16384`**: Hardcoding `DEFAULT_L1D_CACHE_BYTES = 32_768` forced `f32 N = 16384` into Hybrid DIF (`88.86 µs` vs C++ `70.32 µs`). Switching even `f32` orders (`8, 12, 14`) to **`R16First + pure R4*`** (0 stack spills, 4+4 L1D-friendly streams, 1 fewer pass than pure `R4`), odd `f32` orders `9, 11` to `R8First + R4*`, keeping `R16First + R8*` for `order % 3 == 1` (`7, 10, 13`), and raising `f32` `hybrid_switch_order` to `15` delivered:
   - `CFFT f32 N = 16384`: swung from `0.79×` to **`1.052×` faster than C++** (`74.51 µs` vs `78.38 µs`).
   - `RFFT f32 N = 32768`: **`1.022×` faster than C++** (`92.53 µs` vs `94.58 µs`).
   - `CFFT f32` geometric mean (`N = 64..32768`): rose from `0.9294×` to **`0.9710×`**, while `CFFT f64` reached **`1.1021×` faster than C++**.

### 2.2 Bailey 4-Step vs. Hybrid DIF A/B (Cortex-A78)

| Size & Type | Bailey 4-Step (`µs`) | Hybrid DIF (`µs`) | Winner |
| :--- | ---: | ---: | :--- |
| `N = 8192 CFFT f64` | `83.28` | **`63.12`** | Hybrid (`1.32×`) |
| `N = 16384 CFFT f32` | `97.03` | **`83.20`** | Hybrid (`1.17×`) |
| `N = 16384 CFFT f64` | `191.76` | **`140.65`** | Hybrid (`1.39×`) |
| `N = 32768 CFFT f32` | `195.13` | **`173.00`** | Hybrid (`1.13×`) |

Bailey 4-Step is therefore gated to `cfft_order >= 16` (`N >= 65536`), where Hybrid DIF exceeds L1/L2 residency.

### 2.3 x86-64 `#[target_feature]` Trampoline Isolation & Multi-ISA CI Peak Throughput

In `fearless_simd 1.3.0`, calling `#[inline(never)]` kernels from inside an outer `Level::dispatch` strips `#[target_feature]` inheritance on `x86_64`. Isolating a dedicated `simd.vectorize(#[inline(always)] || ...)` trampoline inside each stage/kernel (while gating `inline(always)` with `not(debug_assertions)` to prevent `-O0` test stack overflows) increased x86-64 AVX2/AVX-512 throughput by **5×–6×** in CI ([`bench.yml`](../.github/workflows/bench.yml)):

- **AMD EPYC 9V45 (`x86_64`, 256-bit `radix256`)**: `RFFT f32 N = 8192` **`3.79 µs` (`70.20 GFLOPS`)**, `CFFT f32 N = 4096` **`3.54 µs` (`69.41 GFLOPS`)**, `CFFT f64 N = 4096` **`6.04 µs` (`40.67 GFLOPS`)**.
- **Intel Xeon 6975P-C (`x86_64` baseline binary + runtime dispatch)**: `CFFT f32 N = 1024` **`1.14 µs` (`44.94 GFLOPS`)**, `RFFT f32 N = 2048` **`1.32 µs` (`42.78 GFLOPS`)**.
- **ARM64 Neoverse-N2 (`aarch64-neon-128bit`)**: `CFFT f32 N = 1024` **`1.89 µs` (`27.12 GFLOPS`)**, `CFFT f64 N = 4096` **`16.02 µs` (`15.35 GFLOPS`)**.

## 3. Metrological Verification (`>= 128-bit` Python `mpmath` Oracle)

`f64` kernels are **never** validated against an `f64` oracle. Every PR runs `scripts/verify_oracle_mpmath.py` (`mp.dps = 50`, **169-bit significand > IEEE 754 binary128**) over raw IEEE 754 little-endian binary dumps from `examples/oracle_dump.rs`, and `tests/fft_tests.rs` validates `Cfft::<f64>` against bit-exact 169-bit `mpmath` golden vectors (`tests/golden/mpmath_golden.rs`):

| Engine / Dtype | Tested `N` | `SNR_fwd` (169-bit `mpmath`) | `SNR_rt` (169-bit `mpmath`) | Parseval Rel. Err |
| :--- | :---: | :---: | :---: | :---: |
| `CFFT f32` (Stockham / Hybrid) | 64–4096 | `138.61–141.11 dB` | `135.44–137.47 dB` | `3.76e-8–9.76e-8` |
| `CFFT f64` (Stockham / Hybrid) | 64–4096 | `312.46–316.64 dB` | `308.64–312.65 dB` | `1.61e-17–2.25e-16` |
| `RFFT f32` | 64–2048 | `135.45–142.32 dB` | `133.48–136.92 dB` | `5.31e-8–2.02e-7` |
| `RFFT f64` | 64–2048 | `311.60–317.11 dB` | `308.96–313.80 dB` | `4.54e-18–1.92e-16` |
| `Bailey f32` (4-Step AoSoA) | 65536 | `140.48 dB` | `138.39 dB` | `7.65e-10` |
| `Bailey f64` (4-Step AoSoA) | 65536 | `314.78 dB` | `312.48 dB` | `6.43e-19` |

Assembly guarantees (`scripts/check_asm.py`, enforced in CI on `aarch64-neon`, `x86_64-avx2-fma`, and `x86_64-sse42`): **zero inner-loop panic/bounds-check edges**, **zero heap allocation calls**, **zero NEON `fneg`**, and bounded stack frames (`<= 1024 B` on AArch64, `<= 2048 B` on x86-64).

## 4. Known Limitations

1. **Power-of-Two Lengths Only**: `Cfft` and `Rfft` support `N = 2^order` exclusively. Non-power-of-two sizes (mixed-radix 3/5/7 or Bluestein) are intentionally out of scope for this crate.
2. **Heap Allocation at Plan Construction (`alloc`)**: While execution (`forward_*`, `backward_*`) is strictly zero-allocation and real-time safe, `Cfft::new` and `Rfft::new` allocate twiddle tables and scratch workspaces via `alloc::vec::Vec`. Zero-`alloc` embedded targets must use a static-buffer FFT crate (such as `rtfft-rs`).
3. **256-Bit Cap on AVX-512**: On AVX-512 CPUs, `radix256.rs` runs 256-bit `f32x8`/`f64x4` vectors (benefiting from EVEX 32-register encoding without 512-bit clock downclocking), rather than dedicated 512-bit `f32x16`/`f64x8` kernels.
4. **Single-Threaded Execution**: All kernels are single-threaded; there is no internal thread pool or parallel decomposition for very large `N`.
5. **Unnormalized Backward Scaling**: Matching `ZL-Audio/zldsp_fft`, `Cfft::backward_*` scales by `N` and `Rfft::backward_*` scales by `N / 2` (`cfft_size`). Callers must apply `1 / N` (or `2 / N` for RFFT) if unit round-trip gain is desired.
6. **Runtime Cache Size Heuristic**: `plan/mod.rs` uses a portable `no_std` L1/L2 threshold rather than querying OS-specific sysfs/CPUID cache topology, so exotic caches (e.g., 16 KiB L1D microcontrollers) may see suboptimal Hybrid/Stockham crossover points.
