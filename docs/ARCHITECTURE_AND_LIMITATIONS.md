# Architecture, Metrology, and Known Limitations

This document records the architecture, module organization, empirical A/B findings, L1 small-`N` and fused RFFT codelets, Bailey 4-Step transpose optimizations, `>= 128-bit` `mpmath` metrological verification, assembly guarantees, and explicit limitations of `TimeLessFFT`.

## 1. Module Organization (`src/`)

The crate is organized into four focused layers under `#![no_std]` (`alloc`) and `#![forbid(unsafe_code)]`:

```text
src/
├── lib.rs                 # Public API (Cfft, Rfft, Complex, Float, Level, detect_level, zero-copy forward_soa)
├── types.rs               # Float trait, Complex<F>, AoS / Interleaved / SoA views
├── simd/
│   └── mod.rs             # SimdVec, FloatSimd (128-bit & 256-bit), native f32x8/f64x2 AoS deinterleave/interleave
├── plan/
│   ├── mod.rs             # CfftState, StageType, Stockham/Hybrid/Bailey planner & cache thresholds
│   ├── twiddle.rs         # Double-double SplitTable, 8-octant roots, dense R4/R8/RFFT twiddles
│   └── constants.rs       # Precomputed double-double twiddle anchors
└── kernels/
    ├── mod.rs             # Kernel exports + build.rs generated symbolic codelets (R8=4x2, R16=4x4)
    ├── small.rs           # Hard-coded small-order CFFT kernels (orders 0..=5, vectorized 4/5)
    ├── l1_codelets.rs     # Closed L1-resident N=64 (8x8) NEON/AVX2 codelets & specialized N=128..512 engines
    ├── rfft_codelets.rs   # Fused L1 RFFT N=128 (NEON/AVX2, SoA/AoS) single-dispatch codelets
    ├── radix128.rs        # 128-bit AoSoA Stockham (KB=2 on AArch64) & DIF kernels (NEON, SSE4.2, WASM128)
    ├── radix256.rs        # 256-bit AoSoA Stockham engine (AVX2+FMA, AVX-512)
    ├── bailey.rs          # Bailey's 4-Step Batched AoSoA engine (zero-copy Pass 2, 64 B cache-line batching)
    └── execute.rs         # Top-level CFFT (L1/Stockham/Hybrid/Bailey) & RFFT execution dispatch
```

## 2. Architecture-Aware Execution Tiers

| Target Width | Tier 0 (L1 Small-`N` & Fused RFFT) | Tier 1 (Small & Stockham) | Tier 2 (Hybrid DIF + Tiled Transpose) | Tier 3 (Bailey 4-Step Batched AoSoA) |
| :--- | :--- | :--- | :--- | :--- |
| **128-bit** (`aarch64` NEON, `x86_64` SSE4.2, `wasm32` SIMD128) | `CFFT N=64` (`8×8` L1 stack), `CFFT N=512` (`8×8×8` NEON), fused `RFFT N=128` (`SoA`/`AoS`), zero-copy `Rfft::forward_soa` | `order <= 14` (`f32`), `order <= 12` (`f64`) via `small.rs` + `radix128.rs` (`KB = 2` unrolled `radix4_aosoa` on `aarch64`) | `order = 15` (`f32`), `order = 13..=15` (`f64`) via `execute.rs` + `radix128.rs` | `order >= 16` (`N >= 65536`) via `bailey.rs` (2-block 64 B full-cache-line gather/scatter + zero-copy Pass 2) |
| **256-bit** (`x86_64` AVX2+FMA, AVX-512) | `CFFT N=64` (`8×8` register/L1), `N=128..512` (`8×4×4`, `8×8×4`, `8×8×8`), fused `RFFT N=128` (`SoA`/`AoS`), zero-copy `Rfft::forward_soa` | `order <= 14` (`f32`, `N <= 16384`) and `order <= 15` (`f64`, `N <= 32768`) via `small.rs` + `radix256.rs` (`{R8, R4}` / L1D-safe `R4*` schedule) | *Bypassed* — avoids dropping from 256-bit YMM down to 128-bit Hybrid DIF | `order >= 15` (`f32`, `N >= 32768`) and `order >= 16` (`f64`, `N >= 65536`) via 256-bit `bailey.rs` |

### 2.1 `f32` Valley Elimination & AArch64 `KB = 2` Unroll

Literature on bandwidth-bound Stockham FFTs (*FFTL.jl*, arXiv:2612.00427; *Bandwidth, Not FLOPS*, arXiv:2609.32237) motivates minimizing memory passes with `{R16, R8}`. Empirical hardware auditing on ARM Cortex-A78 (32 × 128-bit NEON registers, 64 KiB **4-way** L1D) revealed three key microarchitectural constraints:

1. **Twiddled `Radix16` spills on 32-register NEON**: A twiddled intermediate/last `radix16` stage requires 32 vector registers for data alone, forcing `217` stack spills (`1792 B` stack frame) and 16 concurrent streams that thrash 4-way L1D. By contrast, untwiddled **`Radix16FirstPass`** eliminates one full memory pass while keeping AArch64 stack frames bounded (`<= 960 B <= 1024 B` with zero inner-loop panic edges after flat slice hoisting).
2. **4-way L1D conflict & premature Hybrid DIF at `N = 16384`**: Switching even `f32` orders (`8, 12, 14`) to **`R16First + pure R4*`**, odd `f32` orders `9, 11` to `R8First + R4*`, keeping `R16First + R8*` for `order % 3 == 1` (`7, 10, 13`), and raising 128-bit `f32` `hybrid_switch_order` to `15` eliminated the `N = 16384` valley (`CFFT f32 N = 16384`: `0.79× -> 1.052×` vs C++ on Cortex-A78).
3. **`KB = 2` unroll in `radix4_aosoa` (`aarch64` only)**: Because `radix4_aosoa` uses ~12 of the 32 NEON vector registers, processing 2 AoSoA blocks in parallel (`width >= 2 * lanes`) hides 4-cycle `fmla`/`fmls` latency with zero spills (`radix4_aosoa` stack `<= 144 B`; overall audited `peak_stack = 960 B <= 1024 B` across hot kernels). `x86_64` remains at `KB = 1` to respect the 16-register XMM/YMM ceiling.

### 2.2 Bailey 4-Step Transpose Optimization (`src/kernels/bailey.rs`)

For large power-of-two orders (`N = R × C`), Bailey 4-Step executes in **2 full-array memory passes** (zero standalone global transpose pass). Three targeted optimizations closed the remaining `N = 32768..65536` gap against C++ Highway across all three CI architectures:

1. **Zero-copy Pass 2 (`run_vert_fft_from_slice`)**: Feeds `&bailey_buf[src_off..]` directly into the first vertical stage (`vert_r8_first`/`vert_r16_first`) and uses stage-count parity (`(stages.len() & 1) == 1`) so the final ping-pong stage always lands in `l1_a0`/`l1_a1`, eliminating a full `2 * N` `memcpy` per call.
2. **Full 64 B cache-line gather/scatter on 128-bit backends (`pair_blocks`)**: On 128-bit NEON/SSE4.2, one complex vector (`f32x4` or `f64x2`) is only 32 B (half a 64 B cache line). Pairing 2 adjacent column/row blocks per strided pass touches all 64 B of every fetched cache line, halving L1D/TLB misses across 2–4 KiB power-of-two strides (`aarch64-neon-128bit` `CFFT f32 N=65536`: `290.3 µs -> 225.1 µs` **`+29%`**; `CFFT f64 N=65536`: `553.5 µs -> 415.6 µs` **`+33%`**, beating C++ `432.8 µs`).
3. **Elimination of un-inlined closures for `x86_64` runtime dispatch**: Replacing local closures (`load`, `cmul`, `store`) and `core::array::from_fn` inside `bailey.rs` with `#[inline(always)]` helper functions (`load_pair`, `cmul_pair`, `store_pair`) and `#[cfg_attr(all(not(target_arch = "aarch64"), not(debug_assertions)), inline(always))]` on `run_vert_fft` / `twiddle_transpose_scatter` restored full `#[target_feature(enable = "avx2,fma")]` inheritance inside `simd.vectorize`:
   - `x86_64-sse42` (runtime AVX2 dispatch on Intel Xeon 6973P-C): `CFFT f32 N=65536` jumped from `1301.98 µs` (`4.03 GFLOPS`) to **`136.46 µs` (`38.42 GFLOPS`, 9.54× faster — beating C++ `140.07 µs`)**, and `CFFT f64 N=32768` jumped from `1124.57 µs` to **`133.17 µs` (8.44× faster — beating C++ `144.49 µs`)**.
   - `x86_64-avx2-fma-256bit` (Intel Xeon 6975P-C): `CFFT f32 N=65536` reached **`131.45 µs` (`39.88 GFLOPS`)** vs C++ `140.43 µs` (**`1.068×` faster**); `CFFT f64 N=32768` reached **`131.87 µs`** vs C++ `139.78 µs` (**`1.060×` faster**); `RFFT f64 N=65536` reached **`162.67 µs`** vs C++ `166.68 µs` (**`1.025×` faster**).

### 2.3 Multi-ISA Comparative CI Summary (`N = 64..65536`)

All three targets run head-to-head in [`.github/workflows/bench.yml`](../.github/workflows/bench.yml) with separated CSVs and 300 DPI Okabe-Ito PNG charts archived under [`docs/benchmarks/ci/`](benchmarks/README.md):

| Architecture / ISA | CPU (CI Runner) | `CFFT f32` Peak (vs C++ / PFFFT / RustFFT / PhastFT) | `CFFT f64` Peak (vs C++ / PFFFT / RustFFT / PhastFT) | `RFFT f32` Peak (vs C++ / PFFFT / realfft / PhastFT) | `RFFT f64` Peak (vs C++ / PFFFT / realfft / PhastFT) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `aarch64-neon-128bit` | ARM Neoverse-V3 | `24.90 GFLOPS` (`0.92×` / `1.00×` / **`1.43×`** / **`1.35×`**) | `14.72 GFLOPS` (**`1.07×`** / **`1.07×`** / **`1.55×`** / **`1.58×`**) | `24.51 GFLOPS` (**`1.07×`** / `0.84×` / **`1.93×`** / **`1.49×`**) | `13.07 GFLOPS` (**`1.11×`** / `0.82×` / **`1.63×`** / **`1.52×`**) |
| `x86_64-avx2-fma-256bit` | AMD EPYC 7763 (Zen 3) | `44.43 GFLOPS` (**`1.08×`** / **`1.16×`** / **`1.03×`** / **`1.52×`**) | `22.91 GFLOPS` (`1.00×` / `0.79×` / `0.96×` / **`1.39×`**) | `36.35 GFLOPS` (**`1.06×`** / `0.92×` / **`1.35×`** / **`1.56×`**) | `19.88 GFLOPS` (**`1.04×`** / `0.63×` / **`1.06×`** / **`1.44×`**) |
| `x86_64-sse42` (runtime dispatch) | AMD EPYC 9V74 (Zen 4) | `56.27 GFLOPS` (**`1.00×`** / **`1.10×`** / **`1.02×`** / **`1.44×`**) | `32.63 GFLOPS` (**`1.09×`** / `0.84×` / **`1.07×`** / **`1.42×`**) | `49.35 GFLOPS` (**`1.06×`** / `0.93×` / **`1.49×`** / **`1.56×`**) | `27.25 GFLOPS` (**`1.14×`** / `0.69×` / **`1.25×`** / **`1.51×`**) |

#### 2.3.1 `x86_64` AVX2 256-Bit Valley Elimination (`perf/x86-avx2-radix256`)

Isolating the 256-bit Stockham schedule (`use_256 = true`) to `{R8, R4}` (removing 32-YMM `radix16_first_256` spills on 16-register AVX2), converting `radix8_stage_256` to flat `chunks_exact`/`chunks_exact_mut` iterators, and advancing the 256-bit `f32` Bailey 4-Step crossover from `order = 16` to `order = 15` (`N = 32768`, 2 passes instead of 7) lifted `x86_64-avx2-fma-256bit` `CFFT f32` geo-mean vs C++ from **`0.788×`** to **`0.928×`** (`N = 2048`: `0.750× -> 1.020×`; `N = 16384`: `0.636× -> 0.922×`; `N = 32768`: `0.593× -> 1.121×`) and `CFFT f64` geo-mean from `0.918×` to **`0.997×`**, while keeping the 128-bit `aarch64-neon-128bit` path untouched.

#### 2.3.2 `x86_64` Curve Stability, 256-Bit RFFT & Vectorized `f64x2` AoS (`perf/x86-stability-and-chart-labels`)

Four targeted microarchitectural fixes eliminated the `2^12`/`2^13`/`2^16` throughput valleys on AMD Zen 4 (32 KiB 8-way L1D) and Zen 5 while preserving zero regression on ARM64 NEON:

1. **L1D-safe 256-bit Stockham schedule for `order >= 12`**: Replacing `rem == 6 -> R8 + R8Last` with `R4 + R4 + R4Last` avoids 16 concurrent streams at `>= 4 KiB` stride thrashing 8-way 32 KiB L1D.
2. **Native 256-bit RFFT pre/post/convolve/sqr_mag (`F::Vec256`)**: Widening RFFT post-processing from 128-bit (`f32x4`/`f64x2`) to 256-bit (`f32x8`/`f64x4`) with lane-matched twiddle generation lifted `RFFT f32 N=65536` on Zen 4 from `24.2 GFLOPS` to **`31.2 GFLOPS`** (`1.07×` above `realfft`).
3. **L2-resident `f64` `order = 15` (`stockham_limit = 16` for `f64`) & spill-free `bailey.rs`**: Keeping `N = 32768` `f64` in 256-bit Stockham, skipping `VertStage::Radix16First` on 16-register `x86_64`, and converting `vert_r8_stage` to `chunks_exact` iterators eliminated Bailey spills on `x86_64`.
4. **Vectorized `f64x2` AoS load/store (`zip_low`/`zip_high`)**: Vectorizing `f64x2` AoS deinterleave/interleave lifted `CFFT f64` and `RFFT f64` ahead of C++ `zldsp_fft`.

#### 2.3.3 L1 Small-`N` Codelets, Fused RFFT `N = 128` & Native 256-Bit `f32x8` Deinterleave (PR #13)

Real-time audio DSP buffers (`N = 64..512`, `f32`) are latency- and overhead-bound rather than DRAM-bandwidth-bound. Four evidence-gated optimizations (verified via native `llvm-objdump` on both AArch64 NEON and Win64 MSVC AVX2, plus 5-run pinned bare-metal audio benchmarks) closed the small-`N` gap against C `PFFFT` and Rust libraries:

1. **Native 256-bit `f32x8` AVX2 deinterleave/interleave (`src/simd/mod.rs`)**: Replaced scalar `f32x8` array assembly in `load_aos_slice` / `store_aos_slice` with vectorized 256-bit shuffles, reducing `vinsertps` from `48–96` down to **`0`** across `radix256`, `rfft_forward_post`, `rfft_backward_pre`, and `dispatch_rfft_convolve` (while keeping the `f32x4` NEON path untouched after A/B falsification showed NEON `vld2`/`vst2` already emitted cleanly).
2. **Closed L1-resident `N = 64` (`8×8`) & specialized `N = 128..512` engines (`src/kernels/l1_codelets.rs`)**:
   - `execute_cfft_order_6_256` (AVX2) and `execute_cfft_order_6_128` (NEON) monomorphize `SoA -> SoA` and `AoS -> AoS` with zero `state.workspace` traffic, zero inner branches, and zero panics.
   - `execute_cfft_l1_256::<7|8|9>` unrolls `8×4×4`, `8×8×4`, and `8×8×8` stages in L1 without dynamic stage-loop dispatch; NEON `N = 512` uses an `8×8×8` schedule.
   - **Win64 AVX2 `vzeroupper` elimination**: Replacing un-inlined closures in `load_aos_r8` / `store_aos_r8` with direct unrolled `V::load_aos_slice` / `store_aos_slice` calls eliminated `8` out-of-line `call` + `vzeroupper` AVX2→SSE transition spills in `execute_cfft_order_6_256_aos` (`398–402` insns, `1 vzeroupper`, `0 calls`, `936–968 B` stack), lifting Zen 1 `CFFT f32 AoS N=64` to **`1.53×` faster than C `PFFFT`**.
3. **Fused L1 RFFT `N = 128` codelets & zero-copy `Rfft::forward_soa` (`src/kernels/rfft_codelets.rs`, `src/lib.rs`)**: Single-dispatch `N = 128` RFFT (NEON & AVX2, `SoA` and `AoS`) reuses the closed order-6 core directly in L1 without a second SIMD dispatch barrier, and `Rfft::forward_soa` operates in-place on `buf_re`/`buf_im` for `N = 64..32768`, eliminating an `8N`-byte scratch copy.
4. **Bare-metal real-time audio `f32` (`N = 64..8192`) validation**:
   - **ARM64 Cortex-A78 (`cpu7` @ `2.50 GHz`, NEON 128-bit)**: **88/88** wins vs all Rust crates (`RustFFT 6.4.1`, `realfft 3.5.1`, `PhastFT 0.4.1`), **32/88** `>= 1.00×` vs C `PFFFT`, **24/88** `>= 1.05×` vs all (up from `8/88`); CFFT SoA **`1.26×`** vs `PFFFT` (`1.47×` at `N=64`), `convolve_real` **`1.10×`** vs `PFFFT ordered` (`2.12×` vs `realfft`).
   - **x86-64 AMD Ryzen 3 2300U Zen 1 (Windows 11, core 2 pinned, AVX2+FMA 256-bit)**: **72/88** vs all Rust crates (up from `54/88`), **26/88** `>= 1.00×` vs C `PFFFT` (up from `6/88`, **4.3×** more), **18/88** `>= 1.05×` vs all (up from `2/88`, **9×** more); **+14.1%** geo-mean gain over baseline; CFFT AoS `N=64` **`1.53×`** vs `PFFFT`, CFFT SoA `N=64` **`2.08×`** vs `PFFFT`, RFFT SoA `N=128` **`1.27×`** vs `PFFFT`.

## 3. Metrological Verification (`>= 128-bit` Python `mpmath` Oracle)

`f64` kernels are **never** validated against an `f64` oracle. Every PR runs `scripts/verify_oracle_mpmath.py` (`mp.dps = 50`, **169-bit significand > IEEE 754 binary128**) over raw IEEE 754 little-endian binary dumps from `examples/oracle_dump.rs`, and `tests/fft_tests.rs` validates `Cfft::<f64>` against bit-exact 169-bit `mpmath` golden vectors (`tests/golden/mpmath_golden.rs`) plus adversarial true-subnormal `f32` inputs (`f32::from_bits(1)`, `1e-40`, `0x7fff`, `0x007f_ffff`, without mutating FTZ/DAZ) and algebraic invariants (`test_adversarial_subnormal_and_algebraic_invariants`):

| Engine / Dtype | Tested `N` | `SNR_fwd` (169-bit `mpmath`) | `SNR_rt` (169-bit `mpmath`) | Parseval Rel. Err |
| :--- | :---: | :---: | :---: | :---: |
| `CFFT f32` (L1 / Stockham / Hybrid) | 64–4096 | `138.20–141.11 dB` | `135.19–137.75 dB` | `4.51e-8–9.76e-8` |
| `CFFT f64` (Stockham / Hybrid) | 64–4096 | `312.46–316.64 dB` | `308.64–312.65 dB` | `1.61e-17–2.25e-16` |
| `RFFT f32` (Fused L1 / Stockham) | 64–2048 | `135.45–142.32 dB` | `133.48–137.40 dB` | `1.04e-8–2.02e-7` |
| `RFFT f64` | 64–2048 | `311.60–317.11 dB` | `308.96–313.80 dB` | `4.54e-18–1.92e-16` |
| `Bailey f32` (4-Step AoSoA) | 65536 | `140.48 dB` | `138.39 dB` | `7.65e-10` |
| `Bailey f64` (4-Step AoSoA) | 65536 | `314.78 dB` | `312.48 dB` | `6.43e-19` |

Assembly guarantees (`scripts/check_asm.py`, enforced in CI on `aarch64-neon`, `x86_64-avx2-fma`, and `x86_64-sse42`): **zero inner-loop panic/bounds-check edges**, **zero heap allocation calls**, **zero NEON `fneg`** (`aarch64`), **zero `vinsertps`** scalar lane inserts in hot 256-bit AVX2 kernels (`x86_64`), and bounded stack frames (`<= 1024 B` on AArch64 — measured **`960 B`** peak across 49 hot CI kernels including L1 stack codelets, `radix16_first_*`, and `bailey::vert_*`; `<= 2048 B` on x86-64, `936–968 B` in `order_6_256_aos`).

## 4. Known Limitations

1. **Power-of-Two Lengths Only**: `Cfft` and `Rfft` support `N = 2^order` exclusively. Non-power-of-two sizes (mixed-radix 3/5/7 or Bluestein) are intentionally out of scope for this crate.
2. **Heap Allocation at Plan Construction (`alloc`)**: While execution (`forward_*`, `backward_*`) is strictly zero-allocation and real-time safe, `Cfft::new` and `Rfft::new` allocate twiddle tables and scratch workspaces via `alloc::vec::Vec`. Zero-`alloc` embedded targets must use a static-buffer FFT crate (such as `rtfft-rs`).
3. **256-Bit Cap on AVX-512**: On AVX-512 CPUs, `radix256.rs` runs 256-bit `f32x8`/`f64x4` vectors (benefiting from EVEX 32-register encoding without 512-bit clock downclocking), rather than dedicated 512-bit `f32x16`/`f64x8` kernels.
4. **Single-Threaded Execution**: All kernels are single-threaded; there is no internal thread pool or parallel decomposition for very large `N`.
5. **Unnormalized Backward Scaling**: Matching `ZL-Audio/zldsp_fft`, `Cfft::backward_*` scales by `N` and `Rfft::backward_*` scales by `N / 2` (`cfft_size`). Callers must apply `1 / N` (or `2 / N` for RFFT) if unit round-trip gain is desired.
6. **Runtime Cache Size Heuristic**: `plan/mod.rs` uses a portable `no_std` L1/L2 threshold rather than querying OS-specific sysfs/CPUID cache topology, so exotic caches (e.g., 16 KiB L1D microcontrollers) may see suboptimal Hybrid/Stockham crossover points.
