# Architecture, Metrology, and Known Limitations

This document records the modular `src/` architecture, execution tiers, native real-FFT (`rfft_native`) and unordered convolution pipelines, L1 small-`N` codelets (including the x86-64 interleaved `N = 64` kernel), Bailey 4-Step cache blocking, microarchitecture-aware planning (`PlanMode` / `Wisdom`), exact dyadic `*_normalized` scaling and `UnorderedSpectrum<F>` bridging, algebraic and 169-bit metrological verification, assembly guarantees, and explicit limitations of `TimeLessFFT`.

## 1. Modular Organization (`src/`)

The crate is organized into four clean, cohesive layers under `#![no_std]` (`alloc`) and `#![forbid(unsafe_code)]`, with every active kernel and API module kept compact (`<= 800 LOC`, aside from static twiddle lookup tables in `constants.rs`, trait plumbing in `simd/mod.rs`, and `rfft_native/unordered.rs`):

```text
src/
├── lib.rs                           # Crate root facade & public re-exports (136 LOC)
├── error.rs                         # FftError (InvalidOrder, LengthMismatch, IncompatibleSpectrum, InvalidWisdom)
├── spectrum.rs                      # Plan-tagged UnorderedSpectrum<F> (order, layout_id)
├── types.rs                         # Sealed Float trait, Complex<F>, AoS / Interleaved / SoA views
├── api/
│   ├── mod.rs                       # Public API exports + detect_level()
│   ├── cfft.rs                      # Cfft<F> (try_new, try_with_plan, forward/backward, *_normalized)
│   ├── rfft.rs                      # Rfft<F> ordered transforms, sqr_mag, convolve_*, *_normalized
│   ├── rfft_unordered.rs            # Unordered RFFT, zconvolve_accumulate, *_normalized, ordered bridge
│   ├── scale.rs                     # Branchless zero-alloc fearless_simd dyadic scaling pass
│   ├── dispatch_rfft.rs             # Width-parameterized RFFT SIMD dispatch helpers
│   └── dispatch_sealed.rs           # Sealed FloatSimdSealed dispatch! bridge
├── plan/
│   ├── mod.rs                       # CfftState, StageType, Stockham/Hybrid/Bailey planner & thresholds
│   ├── microarch.rs                 # 100% safe host CPU & L1d/L2 cache geometry detection + fingerprint
│   ├── tuning.rs                    # ArchTuning per-profile policies (AmdZen1/Zen3Plus/IntelModern/Aarch64Neon)
│   ├── wisdom.rs                    # PlanMode::{Deterministic, Measure} & timeless-fft-wisdom-v1 text codec
│   ├── measure.rs                   # Bounded (< ~20 ms) runtime candidate benchmarking (feature = "std")
│   ├── twiddle.rs                   # Double-double SplitTable, 8-octant roots, dense R4/R8/RFFT twiddles
│   └── constants.rs                 # Precomputed double-double twiddle anchors (LUT)
├── simd/
│   └── mod.rs                       # SimdVec, FloatSimd (128-bit & 256-bit), native AoS deinterleave/interleave
└── kernels/
    ├── mod.rs                       # Kernel exports + build.rs generated symbolic codelets (R8=4x2, R16=4x4)
    ├── small.rs                     # Hard-coded small-order CFFT kernels (orders 0..=5)
    ├── rfft_codelets.rs             # Fused L1 RFFT N=128 (NEON/AVX2, SoA/AoS) single-dispatch codelets
    ├── l1_codelets/
    │   ├── mod.rs                   # L1 CFFT dispatch (N = 64..512)
    │   ├── order6.rs                # 8x8 L1 stack codelet (NEON/AVX2) + x86_64 interleaved route
    │   ├── order6_interleaved.rs    # x86_64 f32x8 4x4x4 DIF interleaved L1 codelet (zero AoS<->AoSoA repack)
    │   ├── order7.rs                # 16x8 2-pass L1 codelet (N = 128)
    │   └── order8.rs                # 16x16 2-pass L1 codelet (N = 256)
    ├── radix128/                    # 128-bit AoSoA Stockham (KB=2 on AArch64) & DIF (dif, radix4, radix8, radix8_last, radix16)
    ├── radix256/                    # 256-bit AoSoA Stockham (±256 B 4K coloring + +64 B quad pad) & fused RFFT unpack
    ├── bailey/                      # Bailey 4-Step Batched AoSoA (state, transpose, vertical, execute)
    ├── execute/                     # Top-level CFFT (stockham, hybrid) & fallback RFFT post/convolve dispatch
    └── rfft_native/                 # Native real-data RFFT (plan, l1, forward_{stages,last}, backward_{stages,last}, unordered, unordered_reorder)
```

## 2. Architecture-Aware Execution Tiers

| Target Width | Tier 0 (L1 Small-`N` & Native RFFT) | Tier 1 (Small & Stockham) | Tier 2 (Hybrid DIF + Tiled Transpose) | Tier 3 (Bailey 4-Step Batched AoSoA) |
| :--- | :--- | :--- | :--- | :--- |
| **128-bit** (`aarch64` NEON, pure `x86_64` `Level::Sse4_2`, `wasm32` SIMD128) | `CFFT N=64` (`8×8` L1 stack), `CFFT N=512` (`8×8×8` NEON), fused `RFFT N=128`, native `rfft_native` (`f32`: `order <= 14` on `aarch64` / `<= 15` on `x86_64`; `f64`: `order <= 13`; L1 stack `64/256/512`) | `order <= 14` (`f32`), `order <= 12` (`f64`) via `small.rs` + `radix128/` (`KB = 2` unrolled `radix4_aosoa` on `aarch64`; `allow_128_radix16_first = false` on `x86_64`) | `order = 15` (`f32`), `order = 13..=15` (`f64`) via `execute/hybrid.rs` + `radix128/` | `order >= 16` (`N >= 65536`) via `bailey/` (2-block 64 B full-cache-line gather/scatter + zero-copy Pass 2) |
| **256-bit** (`x86_64` AVX2+FMA, AVX-512 — static `x86-64-v3` or `+sse4.2` runtime dispatch) | `CFFT N=64` (`order6_interleaved.rs` `f32x8` 4×4×4 DIF), `N=128` (`16×8`), `N=256` (`16×16`), fused `RFFT N=128`, native `rfft_native` (`f32`: `order <= 15`, `f64`: `order <= 13`; L1 stack `64/256/512`) | `order <= 14` (`f32`, `N <= 16384`) and `order <= 15` (`f64`, `N <= 32768`) via `small.rs` + `radix256/stockham.rs` (`±256 B` 4K coloring + `+64 B` quadrant read padding, overridable by `PlanMode::Measure` / `Wisdom`) | *Bypassed* — avoids dropping from 256-bit YMM down to 128-bit Hybrid DIF | `order >= 15` (`f32`, `N >= 32768`) and `order >= 16` (`f64`, `N >= 65536`) via 256-bit `bailey/` (L1d-bounded `B = 1/2` batch + zero-spill R4 vertical FFT) |

### 2.1 Native Real-FFT Pipeline (`src/kernels/rfft_native/`)

Instead of routing real transforms through an `N/2` complex FFT plus separate pre/post trigonometric unpacking, `Rfft<F>` uses a dedicated native real-data Stockham pipeline up to `ArchTuning::native_rfft_max_order` (`f32`: `order = 6..=14` on `aarch64` and `order = 6..=15` on `x86_64`; `f64`: `order = 6..=13`, except `N = 128` which uses the fused L1 codelet in `rfft_codelets.rs`). Above those deterministic cutoffs (or when overridden by `PlanMode::Measure` / `Wisdom`), `Rfft<F>` routes through the cache-blocked `N/2` `Cfft<F>` + fused radix-2 real unpack/pack (`radix256/rfft_fused.rs`):

- **Forward (`radf4_first` / `radf8_first` → `radf4_stage` → `radf4_last`)**: Real-only first pass with zero twiddle multiplications, const-generic `L1_OUT` intermediate radix-4 passes eliminating GPR spills on 16-register x86-64, and a vectorized final pass emitting ordered Hermitian output (`AoS` or `SoA`).
- **Backward (`radb4_first` → `radb4_stage` → `radb4_last` / `radb8_last`)**: Dual real-data inverse stages with `.as_chunks::<L1_IN>()` bounds-check elimination (keeping x86-64 stack frames `<= 2048 B`) and split-slice `radf8_first`/`radb8_last` loops with zero dynamic indexing inside inner loops.
- **L1-Resident Fast Paths (`N = 64, 256, 512`)**: Operate on fixed stack arrays (`[F; 64]`) or cache-colored L1 slices (`256`, `512`) with zero heap allocations on execution.
- **Native Ordered Convolution (`convolve_aos`, `convolve_soa`, `convolve_real`)**: Executes `rfft_native` forward → in-place vectorized spectral multiply (`execute_rfft_native_spec_mul`) reusing `rfft_buf_re`/`rfft_buf_im` → `rfft_native` backward.

### 2.2 Unordered Frequency-Domain Convolution & Ordered Bridge (`src/api/rfft_unordered.rs`, `src/kernels/rfft_native/unordered*.rs`)

For circular and partitioned real-time convolution (Overlap-Save / UPOLS with a Frequency-Domain Delay Line), `Rfft<F>` exposes zero-allocation unordered methods (both raw slice and plan-tagged `UnorderedSpectrum<F>` variants):

- `try_forward_unordered_into` / `forward_unordered`
- `try_zconvolve_accumulate_typed` / `zconvolve_accumulate`
- `try_backward_unordered_from` / `try_backward_unordered_from_normalized` / `backward_unordered`

`radf4_last_unordered` and `radb4_first_unordered` read and write contiguous SIMD-width (`W = plan.last_lanes`) SoA blocks directly (`[DC, Nyq, X_{N/4}.re, X_{N/4}.im, re_blk[W], im_blk[W], ...]`) with **zero `reverse(simd)`**, **zero AoS interleaving**, and **zero 4-quadrant scatter/gather**. `zconvolve_accumulate` fuses complex multiply-accumulate and scaling (`dft_ab += (dft_a * dft_b) * scaling`; pass `scaling = 2.0 / N` for unitary circular convolution).

When a pipeline needs to inspect an unordered accumulator or inject an arbitrary frequency-domain filter (e.g., an analytical EQ curve or FIR transfer function), `Rfft<F>` provides exact, zero-allocation bidirectional bridges (`src/kernels/rfft_native/unordered_reorder.rs`):

- `Rfft::try_unordered_to_ordered_aos` / `try_unordered_to_ordered_soa`
- `Rfft::try_ordered_aos_to_unordered` / `try_ordered_soa_to_unordered`

All four methods enforce `(order, layout_id)` validation (`FftError::IncompatibleSpectrum`) and buffer length checks (`FftError::LengthMismatch`), and transparently handle both the native `radf4_last_unordered` layout and the fallback contiguous SoA layout (`layout_id == 0`).

### 2.3 Exact Dyadic `*_normalized` Backward Scaling (`src/api/scale.rs`)

Raw `backward_*` transforms remain unnormalized by default (`Cfft`: `N * x`; `Rfft`: `(N / 2) * x`) so convolution paths pay zero extra multiplications. For direct unit-gain inverse transforms, `Cfft<F>` and `Rfft<F>` provide `try_backward_*_normalized` and `backward_*_normalized` across AoS, SoA, mixed, and unordered paths:

- Because every transform length is a strict power of two ($N = 2^{\text{order}}$), `1.0 / N` ($2^{-\text{order}}$) and `2.0 / N` ($2^{1-\text{order}}$) are **exact IEEE-754 dyadic powers of two**.
- Scaling the hot output buffer via a branchless zero-alloc `fearless_simd` pass (`src/api/scale.rs`) shifts only the floating-point exponent (**0 extra ULP** outside subnormals) without touching unnormalized hot kernels or duplicating twiddle tables.

### 2.4 Microarchitecture-Aware Planner, `PlanMode::Measure` & Host-Scoped `Wisdom` (`src/plan/`)

- **100% Safe Host Detection (`src/plan/microarch.rs`)**: Under `#![forbid(unsafe_code)]`, `std` builds inspect `/proc/cpuinfo` and `/sys/devices/system/cpu/cpu0/cache/index*` once via `OnceLock` (falling back cleanly to static `target_arch` profiles on Windows, macOS, sandboxes, or `#![no_std]` builds) to classify `MicroarchProfile` (`AmdZen1`, `AmdZen3Plus`, `IntelModern`, `Aarch64Neon`, `GenericX86_64`, `Generic`) and `CacheGeometry` (`l1d_bytes`, `l2_bytes`).
- **Explicit Per-Plan `ArchTuning` (`src/plan/tuning.rs`)**: Resolved tuning parameters are stored inside each plan at construction time (zero global reads or runtime branches inside hot loops), keeping `Aarch64Neon` strictly frozen and isolated from `x86_64`.
- **`PlanMode` & `Wisdom` (`src/plan/wisdom.rs`, `src/plan/measure.rs`)**:
  - `PlanMode::Deterministic` (default for `new` / `try_new` / `with_level` / `try_with_level`): zero plan-time benchmarking, deterministic for real-time audio startup.
  - `PlanMode::Measure` (`feature = "std"`): runs a bounded (`< ~20 ms`) interleaved median benchmark over candidate schedules (`order6-interleaved` vs. `order6-aosoa`, `stockham256-pad` vs. `stockham256-nopad` vs. `bailey256-b1/b2`, `native-rfft` vs. `cfft-backed`) on temporary buffers discarded before returning.
  - `Wisdom` (`timeless-fft-wisdom-v1` text format, works in `#![no_std]` + `alloc` for loading offline-measured schedules): tags entries with `arch_fingerprint()` (e.g., `x86_64:amd-zen1:l1=32k:l2=512k`). Following FFTW3 cross-CPU safety rules, valid wisdom from a different CPU parses cleanly (`Ok`) and is silently ignored on lookup; malformed payloads or incompatible `(order, schedule)` pairs return `FftError::InvalidWisdom`.

### 2.5 L1 Small-`N` Codelets, AArch64 `KB = 2`, 4K-Aliasing Hardening & Bailey 4-Step

- **AArch64 `KB = 2` & L1D-Safe Stockham**: Untwiddled `Radix16FirstPass` removes one memory pass within AArch64's 32 NEON registers (`peak_stack = 960 B <= 1024 B`), while `KB = 2` unrolling in `radix4_aosoa` hides 4-cycle `fmla`/`fmls` latency with zero spills (`x86_64` stays at `KB = 1` for its 16 YMM registers).
- **x86-64 Interleaved `f32x8` `N = 64` Codelet (`l1_codelets/order6_interleaved.rs`)**: Eliminates `AoS <-> AoSoA` repacking via a 4×4×4 DIF radix-4 schedule operating directly on 4 complex `f32` elements per YMM, lifting vector efficiency $\eta_{\text{vec}}$ from `0.530` to `0.619` (`+35–38%` on Zen 1, `1.922× PFFFT` on EPYC 7763).
- **256-Bit Stockham 4K-Aliasing Hardening (`radix256/stockham.rs`)**: `CFFT_COLOR_SLOTS = 16` with `±256 B mod 4096 B` avoidance across all four quadrant bases (`+0..+192 B`) and `+64 B` quadrant read-stride padding (`use_stockham_quad_pad`) break AMD Zen L1d set-aliasing in `CFFT f64 4k..32k`.
- **Bailey 4-Step (`bailey/`)**: Zero-copy Pass 2 (`run_vert_fft_from_slice`), 2-block 64 B full-cache-line gather/scatter on 128-bit backends, and L1d-bounded `B = 1/2` batching with zero-spill `Radix4` vertical schedules on 16-YMM `x86_64`.

## 3. Metrological Verification & Assembly Guarantees

Every PR runs a four-layer verification suite across x86-64 and AArch64 CI runners:

1. **Ergün (1995) Algebraic $O(N \log N)$ Verifier + Bit-Exact Dyadic Checks (`tests/ergun_verify.rs`)**: Verifies linearity, circular-shift modulation, impulse response, round-trip, and unordered `zconvolve_accumulate` across `order = 1..=20` (`N = 2..1,048,576`) plus bit-exact dyadic tones (`k in {0, N/4, N/2, 3N/4}`, zero rounding error) across `f32`/`f64` and 5 BMOA stress families.
2. **Full-ISA 169-Bit `mpmath` / `gmpy2` Golden Oracle (`scripts/verify_oracle_mpmath.py`)**: `f64` kernels are **never** validated against an `f64` oracle. `mp.dps = 50` (169-bit significand > IEEE 754 `binary128`) validates **32/32** raw IEEE 754 binary dumps from `examples/oracle_dump.rs` (`#![forbid(unsafe_code)]`) across **all three CI ISA tiers** (`--level auto` AVX2+FMA, `--level sse42` forced pure 128-bit SSE4.2, and `aarch64-neon` on `ubuntu-24.04-arm`):

| Engine / Dtype | Tested `N` | `SNR_fwd` / `SNR_conv` (169-bit `mpmath`) | `SNR_rt` (169-bit `mpmath`) | Parseval Rel. Err |
| :--- | :---: | :---: | :---: | :---: |
| `CFFT f32` (L1 / Stockham / Hybrid) | 64–4096 | `138.20–141.11 dB` | `135.19–137.75 dB` | `4.51e-8–9.76e-8` |
| `CFFT f64` (Stockham / Hybrid) | 64–4096 | `312.46–316.64 dB` | `308.64–312.65 dB` | `1.61e-17–2.25e-16` |
| `RFFT f32` (Native / Fused L1) | 64–2048 | `135.45–144.66 dB` | `133.48–137.40 dB` | `1.04e-8–2.02e-7` |
| `RFFT f64` (Native) | 64–2048 | `311.60–318.00 dB` | `308.96–313.80 dB` | `4.54e-18–1.92e-16` |
| `Bailey f32` / `f64` (4-Step AoSoA + `b-dyad`) | 65536 | `140.88 dB` / `314.77 dB` | `138.39 dB` / `312.48 dB` | `7.65e-10` / `6.43e-19` |
| `RFFT Unordered Conv f32` / `f64` | 64–4096 | `133.19–136.74 dB` / `307.13–313.03 dB` | — | — |

3. **Planner, `Wisdom`, `*_normalized` & Bridge Suites (`tests/planner_wisdom.rs`, `tests/normalized_and_bridge.rs`, `tests/api_errors.rs`)**: Validates `Wisdom` serialization/error handling/cross-CPU isolation, numerical equivalence of every candidate schedule, exact dyadic round-trip across `order = 1..=16`, ordered↔unordered equivalence (`< 1e-6` `f32`, `< 1e-14` `f64`), and direct $O(N^2)$ circular convolution parity across `detect_level()`, `Level::baseline()`, and `Level::Sse4_2`.
4. **Multi-ISA Assembly Audit (`scripts/check_asm.py`)**: Enforced in CI on `aarch64-neon` (`118` hot kernels), `x86_64-avx2-fma` (`371` hot kernels), and `x86_64-sse42` (`882` hot kernels):
   - **Zero** inner-loop panic/bounds-check edges and **zero** heap allocation calls.
   - **Zero** NEON `fneg` (`aarch64`) and **zero** `vinsertps` scalar lane inserts in hot 256-bit AVX2 kernels (`x86_64`).
   - Bounded stack frames: `peak_stack = 960 B <= 1024 B` on AArch64; `<= 2048 B` on x86-64 (`1448 B` in `+sse4.2` multi-tier builds and `2024 B` in `x86-64-v3` builds).

## 4. Known Limitations

1. **Power-of-Two Lengths Only**: `Cfft` and `Rfft` support `N = 2^order` (`order <= 26`) exclusively. Non-power-of-two sizes (mixed-radix 3/5/7 or Bluestein) are intentionally out of scope for this Audio-DSP-focused crate.
2. **Heap Allocation at Plan Construction (`alloc`)**: Execution (`forward_*`, `backward_*`, `zconvolve_accumulate`, `convolve_*`, `try_unordered_to_ordered_*`, `try_ordered_*_to_unordered`) is strictly zero-allocation and real-time safe, while plan construction allocates twiddle tables and scratch workspaces via `alloc::vec::Vec`. Bare-metal zero-`alloc` targets should use a static-buffer crate (such as `rtfft-rs`).
3. **256-Bit Cap on AVX-512**: On AVX-512 CPUs, `radix256/` and `rfft_native/` currently execute 256-bit `f32x8`/`f64x4` vectors rather than dedicated 512-bit `f32x16`/`f64x8` kernels (planned for `v0.2.0`).
4. **Single-Threaded Execution**: All kernels are single-threaded; multi-channel audio parallelism belongs at the DAW / audio-graph level.
5. **Unnormalized Default Backward Scaling (`*_normalized` Opt-In)**: Matching `ZL-Audio/zldsp_fft`, raw `Cfft::backward_*` scales by `N` and `Rfft::backward_*` scales by `N / 2` to avoid redundant passes in convolution pipelines. Callers wanting unit-gain inverses should call `Cfft::{try_,}backward_*_normalized` or `Rfft::{try_,}backward_*_normalized` (exact dyadic scaling, 0 extra ULP outside subnormals).
6. **Opaque Unordered Layout (Bridged on Demand)**: Buffers produced by `Rfft::forward_unordered` are plan-specific (`UnorderedSpectrum<F>` enforces `(order, layout_id)` at runtime). Callers needing canonical Hermitian bins (`N / 2 + 1`) can either use `forward_aos`/`forward_soa` directly or convert via `Rfft::try_unordered_to_ordered_{aos,soa}` and `Rfft::try_ordered_{aos,soa}_to_unordered`.
7. **Microarchitectural Sensitivity (`CFFT f64 4k..32k` on Intel Xeon vs. AMD Zen)**: On AMD Zen 4/5 (`EPYC 9V45`/`9V74`), 256-bit Stockham achieves `50.6 GFLOPS` (`1.23×` `zldsp_fft`, `0.95–1.04×` `RustFFT`), and H2 (`±256 B` coloring + `+64 B` read-stride padding) lifts AMD Zen 1/3 `CFFT f64 4k..32k`. On Intel Emerald/Granite Rapids (`Xeon 8573C`/`6975P-C`, 48 KiB 12-way L1d), power-of-two 4-quadrant write strides in `radix4_stage_256_inner` remain sensitive to set-associativity pressure (`use_stockham_quad_pad = false` conservatively on `IntelModern`); a write-side stride or Six-Step path is tracked in Issue #25.
8. **Benchmarking Noise Floor (Cloud VMs vs. Pinned Hosts)**: Shared cloud CI runners can show `±11–26%` (occasionally higher on Xeon runners) A/A noise-floor drift (reported explicitly on every chart and `summary.md`), whereas single-core pinned physical hosts (`taskset`) stay much tighter (`±7.9%` on Cortex-A78 NEON; `±2.7%` in short pinned Zen 1 runs and `±14.7%` across 31-round mobile 15 W Zen 1 runs due to laptop thermal/DVFS drift).
