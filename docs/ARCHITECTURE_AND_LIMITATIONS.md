# Architecture, Metrology, and Known Limitations

This document records the architecture, module organization, native real-FFT (`rfft_native`) and unordered convolution pipelines, L1 small-`N` codelets, Bailey 4-Step transpose optimizations, algebraic and `>= 128-bit` metrological verification, assembly guarantees, and explicit limitations of `TimeLessFFT`.

## 1. Module Organization (`src/`)

The crate is organized into four focused layers under `#![no_std]` (`alloc`) and `#![forbid(unsafe_code)]`:

```text
src/
├── lib.rs                 # Public API (Cfft, Rfft, unordered RFFT + zconvolve_accumulate, Complex, Float, Level)
├── error.rs               # FftError enum and fallible try_* validation contracts
├── spectrum.rs            # Plan-tagged UnorderedSpectrum<F> (order, layout_id) for safe unordered convolution
├── types.rs               # Float trait, Complex<F>, AoS / Interleaved / SoA views
├── simd/
│   └── mod.rs             # SimdVec, FloatSimd (128-bit & 256-bit), native f32x8/f64x2 AoS deinterleave/interleave
├── plan/
│   ├── mod.rs             # CfftState, StageType, Stockham/Hybrid/Bailey planner & cache thresholds
│   ├── tuning.rs          # ArchTuning per-ISA thresholds (bailey_batch, native_rfft_max_order, allow_128_radix16_first)
│   ├── twiddle.rs         # Double-double SplitTable, 8-octant roots, dense R4/R8/RFFT twiddles
│   └── constants.rs       # Precomputed double-double twiddle anchors
└── kernels/
    ├── mod.rs             # Kernel exports + build.rs generated symbolic codelets (R8=4x2, R16=4x4)
    ├── small.rs           # Hard-coded small-order CFFT kernels (orders 0..=5, vectorized 4/5)
    ├── l1_codelets.rs     # Closed L1-resident N=64 (8x8) NEON/AVX2 codelets & specialized N=128..512 engines
    ├── rfft_codelets.rs   # Fused L1 RFFT N=128 (NEON/AVX2, SoA/AoS) single-dispatch codelets
    ├── rfft_native.rs     # Native real-data RFFT (radf4/radf8, radb4/radb8, L1 N=64/256/512, unordered + zconvolve_accumulate)
    ├── radix128.rs        # 128-bit AoSoA Stockham (KB=2 on AArch64) & DIF kernels (NEON, SSE4.2, WASM128)
    ├── radix256.rs        # 256-bit AoSoA Stockham engine (AVX2+FMA, AVX-512)
    ├── bailey.rs          # Bailey's 4-Step Batched AoSoA engine (zero-copy Pass 2, 64 B cache-line batching)
    └── execute.rs         # Top-level CFFT (L1/Stockham/Hybrid/Bailey) & fallback RFFT execution dispatch
```

## 2. Architecture-Aware Execution Tiers

| Target Width | Tier 0 (L1 Small-`N` & Native RFFT) | Tier 1 (Small & Stockham) | Tier 2 (Hybrid DIF + Tiled Transpose) | Tier 3 (Bailey 4-Step Batched AoSoA) |
| :--- | :--- | :--- | :--- | :--- |
| **128-bit** (`aarch64` NEON, pure `x86_64` `Level::Sse4_2`, `wasm32` SIMD128) | `CFFT N=64` (`8×8` L1 stack), `CFFT N=512` (`8×8×8` NEON), fused `RFFT N=128`, native `rfft_native` (`f32`: `order <= 14` on `aarch64` / `<= 15` on `x86_64`; `f64`: `order <= 13`; L1 stack `64/256/512`) | `order <= 14` (`f32`), `order <= 12` (`f64`) via `small.rs` + `radix128.rs` (`KB = 2` unrolled `radix4_aosoa` on `aarch64`; `allow_128_radix16_first = false` on `x86_64`) | `order = 15` (`f32`), `order = 13..=15` (`f64`) via `execute.rs` + `radix128.rs` | `order >= 16` (`N >= 65536`) via `bailey.rs` (2-block 64 B full-cache-line gather/scatter + zero-copy Pass 2) |
| **256-bit** (`x86_64` AVX2+FMA, AVX-512 — static `x86-64-v3` or `+sse4.2` runtime dispatch) | `CFFT N=64..512` (`N=256` `16×16` L1 codelet), fused `RFFT N=128`, native `rfft_native` (`f32`: `order <= 15`, `f64`: `order <= 13`; L1 stack `64/256/512`) | `order <= 14` (`f32`, `N <= 16384`) and `order <= 15` (`f64`, `N <= 32768`) via `small.rs` + `radix256.rs` (`{R8, R4}` / L1D-safe `R4*` schedule) | *Bypassed* — avoids dropping from 256-bit YMM down to 128-bit Hybrid DIF | `order >= 15` (`f32`, `N >= 32768`) and `order >= 16` (`f64`, `N >= 65536`) via 256-bit `bailey.rs` (`B = 1` L1d-safe batch + zero-spill R4 vertical FFT) |

### 2.1 Native Real-FFT Pipeline (`src/kernels/rfft_native.rs`)

Instead of routing real transforms through an `N/2` complex FFT plus separate pre/post trigonometric unpacking, `Rfft<F>` uses a dedicated native real-data Stockham pipeline up to `ArchTuning::native_rfft_max_order` (`f32`: `order = 6..=14` on `aarch64` and `order = 6..=15` on `x86_64`; `f64`: `order = 6..=13`, except `N = 128` which uses the fused L1 codelet in `rfft_codelets.rs`). Above those cutoffs (`N = 32768..65536` `f32` on AArch64, `N = 65536` `f32` on x86-64, and `N = 16384..65536` `f64`), ordered `Rfft<F>` routes through the cache-blocked `N/2` `Cfft<F>` + fused radix-2 real unpack/pack to avoid L1/L2 thrashing:

- **Forward (`radf4_first` / `radf8_first` → `radf4_stage` → `radf4_last`)**: Real-only first pass with zero twiddle multiplications, const-generic `L1_OUT` intermediate radix-4 passes eliminating GPR spills on 16-register x86-64, and a vectorized final pass emitting ordered Hermitian output (`AoS` or `SoA`).
- **Backward (`radb4_first` → `radb4_stage` → `radb4_last` / `radb8_last`)**: Dual real-data inverse stages with `.as_chunks::<L1_IN>()` bounds-check elimination (keeping x86-64 stack frames `<= 2048 B`) and split-slice `radf8_first`/`radb8_last` loops with zero dynamic indexing inside inner loops.
- **L1-Resident Fast Paths (`N = 64, 256, 512`)**: Operate entirely on fixed stack arrays (`[F; 64]`, `[F; 256]`, `[F; 512]`) with zero `state.workspace` heap traffic.
- **Native Ordered Convolution (`convolve_aos`, `convolve_soa`, `convolve_real`)**: Executes `rfft_native` forward → in-place vectorized spectral multiply (`execute_rfft_native_spec_mul`) reusing `rfft_buf_re`/`rfft_buf_im` (zero extra heap allocation) → `rfft_native` backward, delivering **`1.219×`** (`f32`) / **`1.197×`** (`f64`) geometric-mean speedup on Zen 1 AVX2 (slashing `ls_stlf` stalls by >10× at `N = 65536`) and **`1.046×`** (`f32`) / **`1.055×`** (`f64`) on Cortex-A78 NEON.

### 2.2 Unordered Frequency-Domain Convolution (`forward_unordered` / `zconvolve_accumulate` / `backward_unordered`)

For circular and partitioned real-time convolution (Overlap-Save / UPOLS with a Frequency-Domain Delay Line), the caller never needs ordered Hermitian frequency bins. `Rfft<F>` exposes three zero-allocation methods:

- `forward_unordered(&mut self, input: &[F], output: &mut [F])`
- `zconvolve_accumulate(&self, dft_a: &[F], dft_b: &[F], dft_ab: &mut [F], scaling: F)`
- `backward_unordered(&mut self, input: &[F], output: &mut [F])`

`radf4_last_unordered` and `radb4_first_unordered` read and write contiguous SIMD-width (`W = plan.last_lanes`) SoA blocks directly (`[DC, Nyq, X_{N/4}.re, X_{N/4}.im, re_blk[W], im_blk[W], ...]`) with **zero `reverse(simd)`**, **zero AoS interleaving**, and **zero 4-quadrant scatter/gather**. `zconvolve_accumulate` fuses complex multiply-accumulate and scaling (`dft_ab += (dft_a * dft_b) * scaling`) directly over those contiguous SoA blocks (`scaling = 2.0 / N` yields unitary circular convolution). The buffer layout is intentionally **opaque and plan-specific** (do not mix buffers across different `Rfft` sizes or SIMD levels).

### 2.3 `f32` Valley Elimination, AArch64 `KB = 2` & Bailey 4-Step

- **AArch64 `KB = 2` & L1D-Safe Stockham**: Untwiddled `Radix16FirstPass` removes one memory pass within AArch64's 32 NEON registers (`peak_stack = 960 B <= 1024 B`), while `KB = 2` unrolling in `radix4_aosoa` hides 4-cycle `fmla`/`fmls` latency with zero spills (`x86_64` stays at `KB = 1` for its 16 YMM registers).
- **256-Bit AVX2 Stockham & Bailey 4-Step**: Isolating 256-bit Stockham to `{R8, R4}` with L1D-safe `R4*` stages for `order >= 12`, zero-copy Pass 2 (`run_vert_fft_from_slice`), and 2-block 64 B full-cache-line gather/scatter (`pair_blocks` on 128-bit backends) eliminate both mid-`N` cache-conflict valleys and large-`N` transpose bottlenecks.
- **L1 Small-`N` Codelets & Zero-`vinsertps` AVX2**: Closed `N = 64` (`8×8`) and specialized `N = 128..512` L1 codelets plus native 256-bit `f32x8` shuffles reduce `vinsertps` to `0` across all hot AVX2 kernels.

## 3. Metrological Verification & Assembly Guarantees

Every PR runs a three-layer verification suite:

1. **Ergün (1995) Algebraic $O(N \log N)$ Verifier (`tests/ergun_verify.rs`)**: Verifies linearity, circular-shift modulation, impulse response, and round-trip identities across **every** power-of-two `order = 1..=16` (`N = 2..65536`), both `f32` and `f64`, covering `Cfft`, `Rfft` ordered, and `Rfft` unordered + `zconvolve_accumulate` across 5 BMOA stress families (cancellation, large dynamic range, mixed magnitude, near-threshold, near-zero).
2. **169-Bit `mpmath` (`gmpy2`) Golden Oracle (`scripts/verify_oracle_mpmath.py`)**: `f64` kernels are **never** validated against an `f64` oracle. `mp.dps = 50` (169-bit significand > IEEE 754 `binary128`) validates **32/32** raw IEEE 754 binary dumps from `examples/oracle_dump.rs` (including Bailey `N = 65536`, 2 exact dyadic `b-dyad` checks, and 8 `rfft_uconv` circular convolution cases):

| Engine / Dtype | Tested `N` | `SNR_fwd` / `SNR_conv` (169-bit `mpmath`) | `SNR_rt` (169-bit `mpmath`) | Parseval Rel. Err |
| :--- | :---: | :---: | :---: | :---: |
| `CFFT f32` (L1 / Stockham / Hybrid) | 64–4096 | `138.20–141.11 dB` | `135.19–137.75 dB` | `4.51e-8–9.76e-8` |
| `CFFT f64` (Stockham / Hybrid) | 64–4096 | `312.46–316.64 dB` | `308.64–312.65 dB` | `1.61e-17–2.25e-16` |
| `RFFT f32` (Native / Fused L1) | 64–2048 | `135.45–142.32 dB` | `133.48–137.40 dB` | `1.04e-8–2.02e-7` |
| `RFFT f64` (Native) | 64–2048 | `311.60–317.11 dB` | `308.96–313.80 dB` | `4.54e-18–1.92e-16` |
| `Bailey f32` / `f64` (4-Step AoSoA) | 65536 | `140.48 dB` / `314.78 dB` | `138.39 dB` / `312.48 dB` | `7.65e-10` / `6.43e-19` |
| `RFFT Unordered Conv f32` / `f64` | 64–4096 | `132.42–136.27 dB` / `306.23–314.66 dB` | — | — |

3. **Multi-ISA Assembly Audit (`scripts/check_asm.py`)**: Enforced in CI on `aarch64-neon`, `x86_64-avx2-fma`, and `x86_64-sse42`:
   - **Zero** inner-loop panic/bounds-check edges and **zero** heap allocation calls.
   - **Zero** NEON `fneg` (`aarch64`) and **zero** `vinsertps` scalar lane inserts in hot 256-bit AVX2 kernels (`x86_64`).
   - Bounded stack frames: `peak_stack = 960 B <= 1024 B` across hot AArch64 kernels; `peak_stack <= 2048 B` across hot x86-64 kernels (`1448 B` in `+sse4.2` multi-tier builds and `2024 B` in `x86-64-v3` builds).

## 4. Known Limitations

1. **Power-of-Two Lengths Only**: `Cfft` and `Rfft` support `N = 2^order` exclusively. Non-power-of-two sizes (mixed-radix 3/5/7 or Bluestein) are intentionally out of scope.
2. **Heap Allocation at Plan Construction (`alloc`)**: Execution (`forward_*`, `backward_*`, `zconvolve_accumulate`, `convolve_*`) is strictly zero-allocation and real-time safe, while `Cfft::new` and `Rfft::new` allocate twiddle tables and scratch workspaces via `alloc::vec::Vec`. Zero-`alloc` static embedded targets should use a static-buffer FFT crate (such as `rtfft-rs`).
3. **256-Bit Cap on AVX-512**: On AVX-512 CPUs, `radix256.rs` and `rfft_native.rs` execute 256-bit `f32x8`/`f64x4` vectors (benefiting from EVEX 32-register encoding without 512-bit clock downclocking), rather than dedicated 512-bit `f32x16`/`f64x8` kernels.
4. **Single-Threaded Execution**: All kernels are single-threaded; there is no internal thread pool.
5. **Unnormalized Backward Scaling**: Matching `ZL-Audio/zldsp_fft`, `Cfft::backward_*` scales by `N` and `Rfft::backward_*` scales by `N / 2`. Callers must apply `1 / N` (or `2 / N` for `Rfft`) for unit round-trip gain.
6. **Opaque Unordered Layout**: Buffers produced by `Rfft::forward_unordered` are specific to the plan's size and SIMD level and must only be consumed by `zconvolve_accumulate` and `backward_unordered` on a matching `Rfft` plan (enforced at runtime via `UnorderedSpectrum<F>`'s `order` and `layout_id`).
7. **Microarchitectural Sensitivity (`CFFT f64 4k..32k` on Intel vs. AMD)**: While 256-bit Stockham achieves `50.6 GFLOPS` (`1.23×` `zldsp_fft`, `0.95–1.04×` `RustFFT`) on AMD Zen 4/5 (`EPYC 9V45`/`9V74`), power-of-two 4-quadrant Stockham strides in `CFFT f64` (`N = 4096..32768`) are more exposed to Intel L1d 4K-aliasing/set-associativity pressure on Intel Granite Rapids (`Xeon 6975P-C`) than `PFFFT`/`RustFFT`'s mixed-radix or four-step schedules.
8. **Benchmarking Noise Floor (Cloud VMs vs. Pinned Hosts)**: Shared cloud CI runners can show `±11–26%` A/A noise-floor drift (reported explicitly on every chart and `summary.md`), whereas single-core pinned physical hosts (`taskset`) stay much tighter (`±7.9%` on Cortex-A78 NEON; `±4.8%` in short pinned runs and `±14.7%` across 31-round mobile 15 W Zen 1 runs due to laptop thermal/DVFS drift).
