# Architecture, Metrology, and Known Limitations

This document records the architecture, module organization, empirical A/B findings, Bailey 4-Step transpose optimizations, `>= 128-bit` `mpmath` metrological verification, assembly guarantees, and explicit limitations of `TimeLessFFT`.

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
    ├── small.rs           # Hard-coded small-order CFFT kernels (orders 0..=5, vectorized 4/5)
    ├── radix128.rs        # 128-bit AoSoA Stockham (KB=2 on AArch64) & DIF kernels (NEON, SSE4.2, WASM128)
    ├── radix256.rs        # 256-bit AoSoA Stockham engine (AVX2+FMA, AVX-512)
    ├── bailey.rs          # Bailey's 4-Step Batched AoSoA engine (zero-copy Pass 2, 64 B cache-line batching)
    └── execute.rs         # Top-level CFFT (Stockham/Hybrid/Bailey) & RFFT execution dispatch
```

## 2. Architecture-Aware Execution Tiers

| Target Width | Tier 1 (Small & Stockham) | Tier 2 (Hybrid DIF + Tiled Transpose) | Tier 3 (Bailey 4-Step Batched AoSoA) |
| :--- | :--- | :--- | :--- |
| **128-bit** (`aarch64` NEON, `x86_64` SSE4.2, `wasm32` SIMD128) | `order <= 14` (`f32`), `order <= 12` (`f64`) via `small.rs` + `radix128.rs` (`KB = 2` unrolled `radix4_aosoa` on `aarch64`) | `order = 15` (`f32`), `order = 13..=15` (`f64`) via `execute.rs` + `radix128.rs` | `order >= 16` (`N >= 65536`) via `bailey.rs` (2-block 64 B full-cache-line gather/scatter + zero-copy Pass 2) |
| **256-bit** (`x86_64` AVX2+FMA, AVX-512) | `order <= 14` (`f32` & `f64`, `N <= 16384`) via `small.rs` + `radix256.rs` (`{R8, R4}` schedule) | *Bypassed* — avoids dropping from 256-bit YMM down to 128-bit Hybrid DIF | `order >= 15` (`f32` & `f64`, `N >= 32768`) via 256-bit `bailey.rs` |

### 2.1 `f32` Valley Elimination & AArch64 `KB = 2` Unroll

Literature on bandwidth-bound Stockham FFTs (*FFTL.jl*, arXiv:2612.00427; *Bandwidth, Not FLOPS*, arXiv:2609.32237) motivates minimizing memory passes with `{R16, R8}`. Empirical hardware auditing on ARM Cortex-A78 (32 × 128-bit NEON registers, 64 KiB **4-way** L1D) revealed three key microarchitectural constraints:

1. **Twiddled `Radix16` spills on 32-register NEON**: A twiddled intermediate/last `radix16` stage requires 32 vector registers for data alone, forcing `217` stack spills (`1792 B` stack frame) and 16 concurrent streams that thrash 4-way L1D. By contrast, untwiddled **`Radix16FirstPass`** eliminates one full memory pass while keeping AArch64 stack frames bounded (`<= 960 B <= 1024 B` with zero inner-loop panic edges after flat slice hoisting).
2. **4-way L1D conflict & premature Hybrid DIF at `N = 16384`**: Switching even `f32` orders (`8, 12, 14`) to **`R16First + pure R4*`**, odd `f32` orders `9, 11` to `R8First + R4*`, keeping `R16First + R8*` for `order % 3 == 1` (`7, 10, 13`), and raising 128-bit `f32` `hybrid_switch_order` to `15` eliminated the `N = 16384` valley (`CFFT f32 N = 16384`: `0.79× -> 1.052×` vs C++ on Cortex-A78).
3. **`KB = 2` unroll in `radix4_aosoa` (`aarch64` only)**: Because `radix4_aosoa` uses ~12 of the 32 NEON vector registers, processing 2 AoSoA blocks in parallel (`width >= 2 * lanes`) hides 4-cycle `fmla`/`fmls` latency with zero spills (`radix4_aosoa` stack `<= 144 B`; overall audited `peak_stack = 960 B <= 1024 B` across 50 hot kernels including `radix16_first_*` and `bailey::vert_*`). `x86_64` remains at `KB = 1` to respect the 16-register XMM/YMM ceiling.

### 2.2 Bailey 4-Step Transpose Optimization (`src/kernels/bailey.rs`)

For large power-of-two orders (`N = R × C`), Bailey 4-Step executes in **2 full-array memory passes** (zero standalone global transpose pass). Three targeted optimizations closed the remaining `N = 32768..65536` gap against C++ Highway across all three CI architectures:

1. **Zero-copy Pass 2 (`run_vert_fft_from_slice`)**: Feeds `&bailey_buf[src_off..]` directly into the first vertical stage (`vert_r8_first`/`vert_r16_first`) and uses stage-count parity (`(stages.len() & 1) == 1`) so the final ping-pong stage always lands in `l1_a0`/`l1_a1`, eliminating a full `2 * N` `memcpy` per call.
2. **Full 64 B cache-line gather/scatter on 128-bit backends (`pair_blocks`)**: On 128-bit NEON/SSE4.2, one complex vector (`f32x4` or `f64x2`) is only 32 B (half a 64 B cache line). Pairing 2 adjacent column/row blocks per strided pass touches all 64 B of every fetched cache line, halving L1D/TLB misses across 2–4 KiB power-of-two strides (`aarch64-neon-128bit` `CFFT f32 N=65536`: `290.3 µs -> 225.1 µs` **`+29%`**; `CFFT f64 N=65536`: `553.5 µs -> 415.6 µs` **`+33%`**, beating C++ `432.8 µs`).
3. **Elimination of un-inlined closures for `x86_64` runtime dispatch**: Replacing local closures (`load`, `cmul`, `store`) and `core::array::from_fn` inside `bailey.rs` with `#[inline(always)]` helper functions (`load_pair`, `cmul_pair`, `store_pair`) and `#[cfg_attr(all(not(target_arch = "aarch64"), not(debug_assertions)), inline(always))]` on `run_vert_fft` / `twiddle_transpose_scatter` restored full `#[target_feature(enable = "avx2,fma")]` inheritance inside `simd.vectorize`:
   - `x86_64-sse42` (runtime AVX2 dispatch on Intel Xeon 6973P-C): `CFFT f32 N=65536` jumped from `1301.98 µs` (`4.03 GFLOPS`) to **`136.46 µs` (`38.42 GFLOPS`, 9.54× faster — beating C++ `140.07 µs`)**, and `CFFT f64 N=32768` jumped from `1124.57 µs` to **`133.17 µs` (8.44× faster — beating C++ `144.49 µs`)**.
   - `x86_64-avx2-fma-256bit` (Intel Xeon 6975P-C): `CFFT f32 N=65536` reached **`131.45 µs` (`39.88 GFLOPS`)** vs C++ `140.43 µs` (**`1.068×` faster**); `CFFT f64 N=32768` reached **`131.87 µs`** vs C++ `139.78 µs` (**`1.060×` faster**); `RFFT f64 N=65536` reached **`162.67 µs`** vs C++ `166.68 µs` (**`1.025×` faster**).

### 2.3 Multi-ISA Comparative CI Summary (`N = 64..65536`)

All three targets run head-to-head in [`.github/workflows/bench.yml`](../.github/workflows/bench.yml) with separated CSVs and PNGs archived under [`docs/benchmarks/ci/`](benchmarks/README.md):

| Architecture / ISA | CPU (CI Runner) | `CFFT f32` Peak / vs C++ | `CFFT f64` Peak / vs C++ | `RFFT f32` Peak / vs C++ / vs `realfft` | `RFFT f64` Peak / vs C++ / vs `realfft` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `aarch64-neon-128bit` | ARM Neoverse-N2 | `24.65 GFLOPS` / `0.887×` | `15.37 GFLOPS` / **`1.047×`** | `25.13 GFLOPS` / **`1.014×`** / **`1.833×`** | `13.55 GFLOPS` / **`1.074×`** / **`1.607×`** |
| `x86_64-avx2-fma-256bit` | AMD EPYC 9V45 (Zen 5) | `64.83 GFLOPS` / **`1.084×`** | `37.27 GFLOPS` / **`1.100×`** | `61.12 GFLOPS` / **`1.048×`** / **`1.439×`** | `33.91 GFLOPS` / **`1.203×`** / **`1.260×`** |
| `x86_64-sse42` (runtime dispatch) | AMD EPYC 9V74 (Zen 4) | `46.62 GFLOPS` / `0.958×` | `30.25 GFLOPS` / **`1.045×`** | `48.24 GFLOPS` / `0.880×` / **`1.280×`** | `27.24 GFLOPS` / **`1.051×`** / **`1.163×`** |

#### 2.3.1 `x86_64` AVX2 256-Bit Valley Elimination (`perf/x86-avx2-radix256`)

Isolating the 256-bit Stockham schedule (`use_256 = true`) to `{R8, R4}` (removing 32-YMM `radix16_first_256` spills on 16-register AVX2), converting `radix8_stage_256` to flat `chunks_exact`/`chunks_exact_mut` iterators, and advancing the 256-bit `f32` Bailey 4-Step crossover from `order = 16` to `order = 15` (`N = 32768`, 2 passes instead of 7) lifted `x86_64-avx2-fma-256bit` `CFFT f32` geo-mean vs C++ from **`0.788×`** to **`0.928×`** (`N = 2048`: `0.750× -> 1.020×`; `N = 16384`: `0.636× -> 0.922×`; `N = 32768`: `0.593× -> 1.121×`) and `CFFT f64` geo-mean from `0.918×` to **`0.997×`**, while keeping the 128-bit `aarch64-neon-128bit` path untouched (`CFFT f64 1.076×`, `RFFT f32 1.067×`, `RFFT f64 1.111×` vs C++).


#### 2.3.2 `x86_64` Curve Stability, 256-Bit RFFT & Vectorized `f64x2` AoS (`perf/x86-stability-and-chart-labels`)

Four targeted microarchitectural fixes eliminated the `2^12`/`2^13`/`2^16` throughput valleys on AMD Zen 4 (32 KiB 8-way L1D) and Zen 5 while preserving zero regression on ARM64 NEON:

1. **L1D-safe 256-bit Stockham schedule for `order >= 12`**: Replacing `rem == 6 -> R8 + R8Last` with `R4 + R4 + R4Last` avoids 16 concurrent streams at `>= 4 KiB` stride thrashing 8-way 32 KiB L1D (`AMD EPYC 9V74`: `CFFT f32 N=4096` `35.8 -> 45.9 GFLOPS`, `+28.2%`; `CFFT f64 N=4096` `20.3 -> 24.7 GFLOPS`, `+21.7%`; `RFFT f64 N=8192` `18.3 -> 22.5 GFLOPS`, `+23.0%`).
2. **Native 256-bit RFFT pre/post/convolve/sqr_mag (`F::Vec256`)**: Widening RFFT post-processing from 128-bit (`f32x4`/`f64x2`) to 256-bit (`f32x8`/`f64x4`) with lane-matched twiddle generation lifted `RFFT f32 N=65536` on `AMD EPYC 9V74` from `24.2 GFLOPS` (`0.63×` vs C++, below `realfft`) to **`31.2 GFLOPS`** (`0.82×` vs C++, **`1.07×` above `realfft`**), and pushed `x86_64-avx2-fma-256bit` (`EPYC 9V45`) to **`1.048×` (`RFFT f32`)** and **`1.203×` (`RFFT f64`)** vs C++.
3. **L2-resident `f64` `order = 15` (`stockham_limit = 16` for `f64`) & spill-free `bailey.rs`**: Keeping `N = 32768` `f64` in 256-bit Stockham, skipping `VertStage::Radix16First` on 16-register `x86_64`, and converting `vert_r8_stage` to `chunks_exact` iterators eliminated Bailey spills on `x86_64`.
4. **Vectorized `f64x2` AoS load/store (`zip_low`/`zip_high`)**: Vectorizing `f64x2` AoS deinterleave/interleave (while keeping `f32x4` scalar-array AoS after A/B showed double-shuffle overhead on `f32x8`) lifted `CFFT f64` (`1.045×` Zen 4 / `1.100×` Zen 5) and `RFFT f64` (`1.051×` Zen 4 / `1.203×` Zen 5) ahead of C++ `zldsp_fft`.

## 3. Metrological Verification (`>= 128-bit` Python `mpmath` Oracle)

`f64` kernels are **never** validated against an `f64` oracle. Every PR runs `scripts/verify_oracle_mpmath.py` (`mp.dps = 50`, **169-bit significand > IEEE 754 binary128**) over raw IEEE 754 little-endian binary dumps from `examples/oracle_dump.rs`, and `tests/fft_tests.rs` validates `Cfft::<f64>` against bit-exact 169-bit `mpmath` golden vectors (`tests/golden/mpmath_golden.rs`):

| Engine / Dtype | Tested `N` | `SNR_fwd` (169-bit `mpmath`) | `SNR_rt` (169-bit `mpmath`) | Parseval Rel. Err |
| :--- | :---: | :---: | :---: | :---: |
| `CFFT f32` (Stockham / Hybrid) | 64–4096 | `138.20–141.11 dB` | `135.19–137.75 dB` | `2.79e-8–9.76e-8` |
| `CFFT f64` (Stockham / Hybrid) | 64–4096 | `312.46–316.64 dB` | `308.64–312.65 dB` | `1.61e-17–2.25e-16` |
| `RFFT f32` | 64–2048 | `137.37–142.32 dB` | `133.59–136.92 dB` | `5.31e-8–1.37e-7` |
| `RFFT f64` | 64–2048 | `311.60–317.11 dB` | `308.96–313.80 dB` | `4.54e-18–1.92e-16` |
| `Bailey f32` (4-Step AoSoA) | 65536 | `140.53 dB` | `138.13 dB` | `7.65e-10` |
| `Bailey f64` (4-Step AoSoA) | 65536 | `314.67 dB` | `312.52 dB` | `6.43e-19` |

Assembly guarantees (`scripts/check_asm.py`, enforced in CI on `aarch64-neon`, `x86_64-avx2-fma`, and `x86_64-sse42`): **zero inner-loop panic/bounds-check edges**, **zero heap allocation calls**, **zero NEON `fneg`**, and bounded stack frames (`<= 1024 B` on AArch64 — measured **`960 B`** across 50 hot kernels including `radix16_first_*`, `radix8_last_*`, and `bailey::vert_*`; `<= 2048 B` on x86-64).

## 4. Known Limitations

1. **Power-of-Two Lengths Only**: `Cfft` and `Rfft` support `N = 2^order` exclusively. Non-power-of-two sizes (mixed-radix 3/5/7 or Bluestein) are intentionally out of scope for this crate.
2. **Heap Allocation at Plan Construction (`alloc`)**: While execution (`forward_*`, `backward_*`) is strictly zero-allocation and real-time safe, `Cfft::new` and `Rfft::new` allocate twiddle tables and scratch workspaces via `alloc::vec::Vec`. Zero-`alloc` embedded targets must use a static-buffer FFT crate (such as `rtfft-rs`).
3. **256-Bit Cap on AVX-512**: On AVX-512 CPUs, `radix256.rs` runs 256-bit `f32x8`/`f64x4` vectors (benefiting from EVEX 32-register encoding without 512-bit clock downclocking), rather than dedicated 512-bit `f32x16`/`f64x8` kernels.
4. **Single-Threaded Execution**: All kernels are single-threaded; there is no internal thread pool or parallel decomposition for very large `N`.
5. **Unnormalized Backward Scaling**: Matching `ZL-Audio/zldsp_fft`, `Cfft::backward_*` scales by `N` and `Rfft::backward_*` scales by `N / 2` (`cfft_size`). Callers must apply `1 / N` (or `2 / N` for RFFT) if unit round-trip gain is desired.
6. **Runtime Cache Size Heuristic**: `plan/mod.rs` uses a portable `no_std` L1/L2 threshold rather than querying OS-specific sysfs/CPUID cache topology, so exotic caches (e.g., 16 KiB L1D microcontrollers) may see suboptimal Hybrid/Stockham crossover points.
