# Architecture, Metrology, and Known Limitations

This document records the modular `src/` architecture, execution tiers, microarchitecture-aware planner and `Wisdom` format, native real-FFT (`rfft_native`) and unordered convolution pipelines, exact dyadic `*_normalized` backward scaling, bidirectional `UnorderedSpectrum<F>` bridge, algebraic and 169-bit metrological verification, assembly guarantees, and explicit limitations of `TimeLessFFT` (`v0.1.0`).

## 1. Module Organization (`src/`)

The crate is organized into focused, cohesive modules (`<= 800 LOC` for logic modules, excluding pure LUT constants in `constants.rs` and trait boilerplate in `simd/mod.rs`) under `#![no_std]` (`alloc`) and `#![forbid(unsafe_code)]`:

```text
src/
├── lib.rs                          # Clean crate root & public re-export facade (136 LOC)
├── error.rs                        # FftError (InvalidOrder, LengthMismatch, IncompatibleSpectrum, InvalidWisdom)
├── spectrum.rs                     # Plan-tagged UnorderedSpectrum<F> (order, layout_id)
├── types.rs                        # Float + sealed::Sealed, Complex<F>, AoS / Interleaved / SoA views
├── api/
│   ├── mod.rs                      # API module exports & runtime SIMD level detection
│   ├── cfft.rs                     # Cfft<F> constructors (new/try_new/try_with_plan), forward/backward & *_normalized
│   ├── rfft.rs                     # Rfft<F> ordered API, forward_sqr_mag, convolve_* & *_normalized
│   ├── rfft_unordered.rs           # Unordered RFFT API, zconvolve_accumulate, *_normalized & ordered bridge
│   ├── rfft_fdl.rs                 # Ordered Hermitian SoA FDL multiply-accumulate (zconvolve_accumulate_soa)
│   ├── scale.rs                    # Branchless zero-alloc fearless_simd in-place dyadic scaling
│   ├── dispatch_rfft.rs            # RFFT SIMD dispatch helpers (native, fused, fallback)
│   └── dispatch_sealed.rs          # FloatSimdSealed bridge to fearless_simd::dispatch!
├── simd/
│   └── mod.rs                      # SimdVec, FloatSimd (128-bit & 256-bit), native f32x8/f64x2 AoS deinterleave/interleave
├── plan/
│   ├── mod.rs                      # CfftState, StageType, Stockham/Hybrid/Bailey planner & workspace sizing
│   ├── microarch.rs                # Safe (#![forbid(unsafe_code)]) CPU/cache geometry detection & host fingerprint
│   ├── tuning.rs                   # ArchTuning per-MicroarchProfile heuristics (explicitly passed to plans)
│   ├── wisdom.rs                   # PlanMode::{Deterministic, Measure} & serializable Wisdom (timeless-fft-wisdom-v1)
│   ├── measure.rs                  # Bounded (< 20 ms) interleaved runtime schedule measurement (feature = "std")
│   ├── twiddle.rs                  # Double-double SplitTable, 8-octant roots, dense R4/R8/RFFT twiddles
│   └── constants.rs                # Precomputed double-double twiddle anchor tables (pure LUT)
└── kernels/
    ├── mod.rs                      # Kernel exports + build.rs generated symbolic codelets (R8=4x2, R16=4x4)
    ├── small.rs                    # Hard-coded small-order CFFT kernels (orders 0..=5, vectorized 4/5)
    ├── rfft_codelets.rs            # Fused L1 RFFT N=128 (NEON/AVX2, SoA/AoS) single-dispatch codelets
    ├── l1_codelets/
    │   ├── mod.rs                  # L1 small-N CFFT dispatch (orders 6..=9)
    │   ├── order6.rs               # 8x8 L1 codelet (NEON/SSE/AVX2 AoSoA) + interleaved dispatch
    │   ├── order6_interleaved.rs   # Safe x86-64 AVX2 interleaved f32x8 (4 complex/YMM) 4x4x4 DIF codelet
    │   ├── order7.rs               # 2-pass 16x8 L1 codelet (N=128)
    │   └── order8.rs               # Specialized 2-pass 16x16 L1 codelet (N=256)
    ├── radix128/
    │   ├── mod.rs, dif.rs, radix4.rs, radix8.rs, radix8_last.rs, radix16.rs
    ├── radix256/
    │   ├── mod.rs, stockham.rs, rfft_fused.rs
    ├── bailey/
    │   ├── mod.rs, state.rs, transpose.rs, vertical.rs, execute.rs
    ├── execute/
    │   ├── mod.rs, stockham.rs, hybrid.rs, rfft_post.rs, rfft_conv.rs
    └── rfft_native/
        ├── mod.rs, plan.rs, l1.rs
        ├── forward_stages.rs, forward_last.rs
        ├── backward_stages.rs, backward_last.rs
        ├── unordered.rs            # Native unordered radf4/radb4
        ├── cmac.rs                 # CMAC (unit-scale 4-FMA fast path) & spec_mul kernels
        └── unordered_reorder.rs    # Bidirectional UnorderedSpectrum<F> <-> ordered Hermitian bridge
```

## 2. Architecture-Aware Execution Tiers & Microarchitecture Planner

| Target Width | Tier 0 (L1 Small-`N` & Native RFFT) | Tier 1 (Small & Stockham) | Tier 2 (Hybrid DIF + Tiled Transpose) | Tier 3 (Bailey 4-Step Batched AoSoA) |
| :--- | :--- | :--- | :--- | :--- |
| **128-bit** (`aarch64` NEON, pure `x86_64` `Level::Sse4_2`, `wasm32` SIMD128) | `CFFT N=64` (`8×8` L1 stack), `CFFT N=512` (`8×8×8` NEON), fused `RFFT N=128`, native `rfft_native/` (`order <= 16` for `f32`/`f64` on `aarch64` and `x86_64`; L1 stack `64/256/512`) | `order <= 14` (`f32`), `order <= 12` (`f64`) via `small.rs` + `radix128/` (`KB = 2` unrolled `radix4_aosoa` on `aarch64`; `allow_128_radix16_first = false` on `x86_64`) | `order = 15` (`f32`), `order = 13..=15` (`f64`) via `execute/hybrid.rs` + `radix128/` | `order >= 16` (`N >= 65536`) via `bailey/` (2-block 64 B full-cache-line gather/scatter + zero-copy Pass 2) |
| **256-bit** (`x86_64` AVX2+FMA, AVX-512 — static `x86-64-v3` or `+sse4.2` runtime dispatch) | `CFFT N=64` (`order6_interleaved.rs` `f32x8` 4×4×4 DIF), `N=128` (`16×8`), `N=256` (`16×16`), fused `RFFT N=128`, native `rfft_native/` (`f32`/`f64`: `order <= 16`; L1 stack `64/256/512`) | `order <= 14` (`f32`, `N <= 16384`) and `order <= 15` (`f64`, `N <= 32768`) via `small.rs` + `radix256/stockham.rs` (`±256 B` 16-slot 4K coloring + optional `+64 B` quadrant read padding) | *Bypassed* — avoids dropping from 256-bit YMM down to 128-bit Hybrid DIF | `order >= 15` (`f32`, `N >= 32768`) and `order >= 16` (`f64`, `N >= 65536`) via 256-bit `bailey/` (L1d-bounded `B = 1`/`2` batch + zero-spill R4 vertical FFT; configurable via `PlanMode::Measure` / `Wisdom`) |

### 2.1 Microarchitecture-Aware Planner, `PlanMode::Measure` & `Wisdom` (`src/plan/`)

- **100% Safe Host Detection (`src/plan/microarch.rs`):** Under `#![forbid(unsafe_code)]` (no `unsafe` `__cpuid`), `std` builds inspect `/proc/cpuinfo` and `/sys/devices/system/cpu/cpu0/cache/index*` once via `OnceLock`, resolving `MicroarchProfile` (`AmdZen1`, `AmdZen3Plus`, `IntelModern`, `Aarch64Neon`, `GenericX86_64`, `Generic`) and `CacheGeometry { l1d_bytes, l2_bytes }` with panic-free fallback on Windows/macOS/sandboxes. In `no_std` builds, profiles resolve statically from `target_arch`.
- **Explicit Per-Plan Plumbing (`src/plan/tuning.rs`):** Resolved `ArchTuning` flags (`stockham_256_limit`, `use_stockham_quad_pad`, `use_x86_interleaved_order6`, `bailey_256_batch`, `native_rfft_max_order`) are stored inside each constructed plan — zero global lookups or extra branches in hot execution paths.
- **Bounded Empirical Planning (`PlanMode::Measure`, `src/plan/measure.rs`):** Default `Cfft::new` / `Rfft::new` use `PlanMode::Deterministic` (zero measurement cost, deterministic for real-time audio). Opting into `PlanMode::Measure` via `try_with_plan` runs a `< 20 ms` interleaved median microbenchmark over the small real candidate set (`Order6Interleaved` vs. `Order6AoSoA`; `Stockham256(pad=true/false)` vs. `Bailey256(b1/b2)`; `NativeRfft` vs. `CfftBacked`) on temporary buffers discarded before returning.
- **Host-Scoped Serializable `Wisdom` (`src/plan/wisdom.rs`):** Works in `#![no_std]` (`alloc`) for loading and replaying pre-measured schedules (`timeless-fft-wisdom-v1` text format, zero external serialization crates). Following the FFTW3 cross-CPU safety rule, wisdom recorded on another CPU fingerprint parses cleanly (`Ok`) and is silently ignored at lookup time; malformed or out-of-range schedule entries return `FftError::InvalidWisdom { line, reason }`.

### 2.2 Native Real-FFT Pipeline (`src/kernels/rfft_native/`)

Instead of routing real transforms through an `N/2` complex FFT plus separate pre/post trigonometric unpacking, `Rfft<F>` uses a dedicated native real-data Stockham pipeline up to `ArchTuning::native_rfft_max_order` (`order = 6..=16` for `f32` and `f64` on `aarch64` and `x86_64`; including `N = 128`). Above those cutoffs (or when `CfftBacked` is chosen via `PlanMode::Measure` / `Wisdom`, which dispatches the fused L1 codelet in `rfft_codelets.rs` at `N = 128`), `Rfft<F>` routes through cache-blocked `N/2` `Cfft<F>` + fused radix-2 real unpack/pack:

- **Forward (`radf4_first` / `radf8_first` → `radf4_stage` → `radf4_last`)**: Real-only first pass with zero twiddle multiplications, const-generic `L1_OUT` intermediate radix-4 passes minimizing GPR spills on 16-register x86-64, and a vectorized final pass emitting canonical Hermitian output (`AoS` or `SoA`).
- **Backward (`radb4_first` → `radb4_stage` → `radb4_last` / `radb8_last`)**: Dual real-data inverse stages with `.as_chunks::<L1_IN>()` bounds-check elimination (keeping x86-64 stack frames `<= 2048 B`) and split-slice `radf8_first`/`radb8_last` loops with zero dynamic indexing inside inner loops.
- **L1-Resident Fast Paths (`N = 64, 256, 512`)**: Operate on fixed stack arrays (`[F; 64]`) or cache-colored workspace slices with zero heap allocation during execution.
- **Native Ordered Convolution (`convolve_aos`, `convolve_soa`, `convolve_real`)**: Executes `rfft_native` forward → in-place vectorized spectral multiply (`execute_rfft_native_spec_mul`) reusing `rfft_buf_re`/`rfft_buf_im` → `rfft_native` backward.

### 2.3 Unordered Convolution & Bidirectional Ordered Bridge (`src/api/rfft_unordered.rs`, `src/kernels/rfft_native/unordered_reorder.rs`)

For circular and partitioned real-time convolution (Overlap-Save / UPOLS with a Frequency-Domain Delay Line), `Rfft<F>` exposes zero-allocation unordered methods — both raw slice and plan-tagged `UnorderedSpectrum<F>` (`order`, `layout_id`) forms:

- `try_forward_unordered_into` / `forward_unordered`
- `try_zconvolve_accumulate_typed` / `zconvolve_accumulate` (`dft_ab += (dft_a * dft_b) * scaling`, with `scaling = 2.0 / N` for unitary circular convolution)
- `try_backward_unordered_from` / `backward_unordered` (and `*_normalized`)

`radf4_last_unordered` and `radb4_first_unordered` stream contiguous SIMD-width (`W = plan.last_lanes`) SoA blocks directly (`[DC, Nyq, X_{N/4}.re, X_{N/4}.im, re_blk[W], im_blk[W], ...]`) with **zero `reverse(simd)`**, **zero AoS interleaving**, and **zero 4-quadrant scatter/gather**.

Whenever callers need to inspect frequency bins (metering, spectral analysis) or inject a synthesized EQ/FIR transfer function directly into an FDL partition without an extra IFFT+FFT round-trip, `Rfft<F>` provides a zero-allocation bidirectional bridge enforcing `(order, layout_id)` and length validation across both native and fallback layouts:

- `try_unordered_to_ordered_aos(&self, spec: &UnorderedSpectrum<F>, output: &mut [Complex<F>])`
- `try_ordered_aos_to_unordered(&self, input: &[Complex<F>], spec: &mut UnorderedSpectrum<F>)`
- `try_unordered_to_ordered_soa(&self, spec: &UnorderedSpectrum<F>, out_re: &mut [F], out_im: &mut [F])`
- `try_ordered_soa_to_unordered(&self, in_re: &[F], in_im: &[F], spec: &mut UnorderedSpectrum<F>)`

### 2.4 Exact Dyadic `*_normalized` Backward Scaling (`src/api/scale.rs`)

Matching `ZL-Audio/zldsp_fft`, raw `backward_*` methods remain unnormalized (`N` for `Cfft`, `N / 2` for `Rfft`) so convolution pipelines pay zero scaling overhead. Explicit normalized variants (`try_backward_*_normalized` / `backward_*_normalized` on both `Cfft<F>` and `Rfft<F>`, including `try_backward_unordered_from_normalized`) call the unnormalized kernel and apply a branchless zero-alloc `fearless_simd` scaling pass (`1 / N = 2^{-order}` or `2 / N = 2^{1 - order}`). Because every transform size is a power of two, the scale factor is an exact IEEE-754 dyadic exponent shift (**0 extra ULP** outside subnormal underflow) without duplicating twiddle tables (`plan.last_w`).

### 2.5 Small-`N` L1 Codelets, AArch64 `KB = 2`, 4K Coloring & Bailey 4-Step

- **x86-64 Interleaved `f32x8` `N = 64` Codelet (`l1_codelets/order6_interleaved.rs`)**: Operates directly on 4 interleaved complex values per YMM register (`4×4×4` DIF radix-4, canonicalized exact `0.0` twiddles, zero `AoS ↔ AoSoA` repack), raising vector efficiency `eta_vec` from `0.530` to `0.619` and delivering `+35–38%` on AMD Zen 1 and `1.922×` vs. `PFFFT` on EPYC 7763 (`+sse4.2` runtime AVX2; PR #30 CI run, while archived CSVs in `docs/benchmarks/ci/` reflect PR #29 run `48926885043`).
- **AArch64 `KB = 2` & L1D-Safe Stockham**: Untwiddled `Radix16FirstPass` removes one memory pass within AArch64's 32 NEON registers (`peak_stack = 960 B <= 1024 B`), while `KB = 2` unrolling in `radix4_aosoa` hides 4-cycle `fmla`/`fmls` latency with zero spills (`x86_64` stays at `KB = 1` for its 16 YMM registers).
- **256-Bit AVX2 Stockham & Bailey 4-Step**: Hardened `±256 B` 16-slot workspace coloring with quadrant guards (`radix256/stockham.rs`) plus `+64 B` quadrant read-stride padding (`use_stockham_quad_pad`) mitigate 4K-aliasing on AMD Zen (`+3.7%..+7.9%` vs. `PFFFT`/`zldsp_fft` at `CFFT f64 4k..32k`), while L1d-bounded 256-bit Bailey (`B = 1`/`2`, zero-spill `Radix4` vertical schedule) handles large sizes cleanly. The Bailey orchestrator (`bailey/execute.rs`, #35) only loops over block groups: `pass1_group`/`pass2_group<const B>` gather or scatter `B` column/row blocks per 64 B-line sweep around the out-of-line vertical FFTs, so it carries no SIMD state across calls (`0` in-loop spills / `vzeroupper` on `x86-64-v3`, bit-identical output).

## 3. Metrological Verification & Assembly Guarantees

Every PR runs a four-layer verification suite across 9 GitHub Actions jobs:

1. **Ergün (1995) Algebraic $O(N \log N)$ Verifier & Bit-Exact Dyadic Suite (`tests/ergun_verify.rs`)**: Verifies linearity, circular-shift modulation, impulse response, unordered `zconvolve_accumulate`, and bit-exact dyadic stimuli (`k ∈ {0, N/4, N/2, 3N/4}`, zero rounding error) across `order = 1..=20` (`N = 2..1,048,576`, `order = 1..=18` in debug and `1..=20` in `--release`), `f32`/`f64`, and 5 BMOA stress families.
2. **Full-ISA 169-Bit `mpmath` (`gmpy2`) Golden Oracle (`scripts/verify_oracle_mpmath.py`)**: `f64` kernels are never validated against an `f64` oracle. `mp.dps = 50` (169-bit significand > IEEE 754 `binary128`) validates **70/70** raw IEEE 754 binary dumps from `examples/oracle_dump.rs` (`#![forbid(unsafe_code)]`) across **all three CI ISA tiers**: AVX2+FMA (`--level auto`), forced pure 128-bit `Level::Sse4_2` (`--level sse42`), and AArch64 NEON (`ubuntu-24.04-arm`):

| Engine / Dtype | Tested `N` | `SNR_fwd` / `SNR_conv` (169-bit `mpmath`) | `SNR_rt` (169-bit `mpmath`) | Parseval Rel. Err |
| :--- | :---: | :---: | :---: | :---: |
| `CFFT f32` (L1 / Stockham / Hybrid) | 64–4096 | `138.20–141.11 dB` | `135.19–137.75 dB` | `4.51e-8–9.76e-8` |
| `CFFT f64` (Stockham / Hybrid) | 64–4096 | `312.46–316.64 dB` | `308.64–312.65 dB` | `1.61e-17–2.25e-16` |
| `RFFT f32` (Native / Fused L1) | 64–2048 | `138.48–144.66 dB` | `135.65–139.19 dB` | `1.53e-8–1.27e-7` |
| `RFFT f64` (Native) | 64–2048 | `314.59–318.00 dB` | `310.79–317.56 dB` | `1.71e-17–7.62e-17` |
| `CFFT f32` / `f64` (Hybrid DIF, measured on NEON) | 32768 | `136.87 dB` / `311.74 dB` | `133.93 dB` / `308.35 dB` | `6.12e-8` / `1.15e-16` |
| `Bailey f32` / `f64` (4-Step AoSoA + `b-dyad`) | 65536 | `140.88 dB` / `314.77 dB` | `138.13 dB` / `312.10 dB` | `7.65e-10` / `3.91e-19` |
| `RFFT Unordered Conv f32` / `f64` | 64–2048 | `133.19–136.74 dB` / `307.13–313.03 dB` | — | — |

3. **Planner, Normalized & Bridge Integration Suites (`tests/planner_wisdom.rs`, `tests/normalized_and_bridge.rs`)**: Validates `Wisdom` round-trip serialization, `InvalidWisdom` rejection (including incompatible `(domain, order, schedule)` pairs), cross-CPU fingerprint isolation, numerical equivalence across all candidate schedules, Schatzman-bounded `*_normalized` round-trips, and bidirectional `UnorderedSpectrum<F>` bridge + direct $O(N^2)$ circular convolution across `order = 1..=16`, `f32`/`f64`, and multiple SIMD levels.
4. **Multi-ISA Assembly Audit (`scripts/check_asm.py`)**: Enforced in CI on `aarch64-neon`, `x86_64-avx2-fma`, and `x86_64-sse42`:
   - **Zero** inner-loop panic/bounds-check edges and **zero** heap allocation calls.
   - **Zero** NEON `fneg` (`aarch64`) and **zero** `vinsertps` scalar lane inserts in hot 256-bit AVX2 kernels (`x86_64`).
   - **Zero** unexpected calls on hot-loop CFG cycles (`--check-hot-calls`, #56): outlined closures, iterator adapters (`Zip::next` / `ZipImpl::new`), `memcpy`/`memset`/`memmove`, outlined `fearless_simd` op kernels and indirect calls always fail; only outer orchestrators may call the audited `#[inline(never)]` stage kernels listed in `HOT_CALL_ALLOWLIST` (Bailey `execute_bailey_cfft -> pass{1,2}_group -> run_vert_fft* / twiddle_transpose_scatter -> vert_*`, Stockham/hybrid stage passes, native RFFT `radf4`/`radb4` stage loops, depth-first DIF recursion). x86-64 GOT-routed calls (`callq *X(%rip)`, rustc's non-relaxable `R_X86_64_GOTPCREL`) are resolved through the dynamic relocations of `llvm-objdump -d -R`.
   - Bounded stack frames: `peak_stack = 960 B <= 1024 B` across hot AArch64 kernels; `peak_stack <= 2048 B` across hot x86-64 kernels (`1448 B` in `+sse4.2` multi-tier builds and `2024 B` in `x86-64-v3` builds).

## 4. Known Limitations

1. **Power-of-Two Lengths Only**: `Cfft` supports `order = 0..=26` (`N = 1..=67_108_864`) and `Rfft` supports `order = 1..=26` (`N = 2..=67_108_864`, spectrum length `N / 2 + 1`); out-of-range orders return `FftError::InvalidOrder`. Non-power-of-two sizes (mixed-radix 3/5/7 or Bluestein) are intentionally out of scope.
2. **Heap Allocation at Plan Construction (`alloc`)**: Execution (`forward_*`, `backward_*`, `zconvolve_accumulate`, `convolve_*`, `try_*_to_*`) is strictly zero-allocation and real-time safe, while plan constructors allocate twiddle tables and scratch workspaces via `alloc::vec::Vec`. Zero-`alloc` static embedded targets should use a static-buffer FFT crate (such as `rtfft-rs`).
3. **256-Bit Cap on AVX-512**: On AVX-512 CPUs, `radix256/` and `rfft_native/` execute 256-bit `f32x8`/`f64x4` vectors (benefiting from EVEX 32-register encoding without 512-bit clock downclocking), rather than dedicated 512-bit `f32x16`/`f64x8` kernels (planned for `v0.2.0`).
4. **Single-Threaded Execution & Multi-Channel Concurrency**: All kernels are single-threaded with no internal thread pool. Each `Cfft<F>` / `Rfft<F>` instance owns its internal scratch workspace and requires `&mut self` for transform execution (`forward_*`, `backward_*`, `convolve_*`, `forward_sqr_mag`), whereas read-only spectral helpers (`zconvolve_accumulate*`, `try_unordered_to_ordered_*`, `try_ordered_*_to_unordered`) take `&self`. Because execution holds zero global mutable state, multi-channel audio pipelines (e.g., stereo or 7.1.4) can run independent plan instances in parallel across worker threads with zero lock contention.
5. **Unnormalized Default Backward Scaling**: Matching `ZL-Audio/zldsp_fft`, raw `Cfft::backward_*` scales by `N` and `Rfft::backward_*` scales by `N / 2`. Callers wanting unit round-trip gain without managing manual scaling can use the explicit dyadic `*_normalized` variants (`try_backward_*_normalized` / `backward_*_normalized`).
6. **Opaque Unordered Layout**: Buffers produced by `Rfft::forward_unordered` are plan-specific (`(order, layout_id)` enforced by `UnorderedSpectrum<F>`). Callers needing canonical Hermitian frequency bins can use the zero-allocation bidirectional bridge (`try_unordered_to_ordered_{aos,soa}`, `try_ordered_{aos,soa}_to_unordered`).
7. **Microarchitectural Sensitivity (`CFFT f64 4k..32k` on Intel Xeon vs. AMD Zen)**: While 256-bit Stockham achieves `50.6 GFLOPS` (`1.23×` `zldsp_fft`, `0.95–1.04×` `RustFFT`) on AMD Zen 4/5 (`EPYC 9V45`/`9V74`) and quadrant read-stride padding (`H2` in [`ADR_X86_64_CACHE_AND_MICROKERNELS.md`](./ADR_X86_64_CACHE_AND_MICROKERNELS.md)) improves AMD Zen 1/3 by `+3.7%..+7.9%`, power-of-two write strides inside `radix4_stage_256_inner` remain sensitive to Intel Xeon (`6975P-C` / `8573C`, 48 KiB 12-way L1d) set conflicts. `IntelModern` conservatively disables read-only quadrant padding by default, and `PlanMode::Measure` + `Wisdom` allows empirical selection per host; write-side stride padding and an L1-tiled Six-Step path are tracked for a post-`v0.1.0` update (Issues #25 / #34).
8. **Benchmarking Noise Floor (Cloud VMs vs. Pinned Hosts)**: Shared cloud CI runners can show `±11–26%` (occasionally higher on busy Xeon VMs) A/A noise-floor drift, reported transparently on every chart and `summary.md`. Single-core pinned physical hosts (`taskset`) stay much tighter (`±7.9%` on Cortex-A78 NEON; `<= ±2.7%` in focused Zen 1 ablations, `±4.8%` in short pinned multi-library Zen 1 runs, and `±14.7%` across full 31-round mobile 15 W Zen 1 sweeps under WSL2/Windows DVFS).
9. **Toolchain-Dependent Codegen**: The asm guarantees (`peak_stack`, zero in-loop panics/allocs, zero NEON `fneg`) are verified on the official stable toolchain used by CI (`rustc 1.100.1`, LLVM 23). A `rustc` linked against a different LLVM (for example a distribution build on LLVM 21) can schedule, spill and size frames differently (the NEON order-7 codelet: 672 B vs. 1184 B before `v0.1.1` added sub-pass fences).
10. **Large RFFT Allocation Sensitivity**: In CI, two independently allocated `Rfft` plans at `N = 8k..64k` can differ by `0.70–1.43×` (CFFT stays within about `±3%`), consistent with 4K-aliasing between native RFFT stage buffers. Tracked as a post-`v0.1.1` follow-up; single-run per-size comparisons at those sizes should use both A/A instances.
11. **x86-64 Hot-Loop Panic Audit Blind Spot**: rustc calls cross-crate panic stubs on `x86_64-unknown-linux-gnu` through non-relaxable `R_X86_64_GOTPCREL` GOT slots, whose objdump comment names an unrelated symbol, so `--check-hot-panics` cannot see them on x86-64 (AArch64 uses direct `bl` and is unaffected). Resolving the slots (as `--check-hot-calls` does) exposes on-cycle panic edges in `147` (`+sse4.2` multi-tier) / `105` (`x86-64-v3`) matched kernels of the `v0.1.1` bench binary (rustc 1.100.1, LLVM 23), and the hybrid tile transpose (`execute::hybrid::transpose_hybrid_tile`, allowlisted as a stage callee but not yet in `HOT_KERNEL_RE`) has `6`-`8` in-loop bounds checks per instantiation on AArch64. Both are tracked as a post-#56 follow-up.
11. **NEON `CFFT f32` vs. `zldsp_fft`**: `0.85–0.95×` on Cortex-A78 (`N = 64..4096`) and a `0.937×` peak on Neoverse-V3, while `CFFT f64` and `RFFT` lead. The AoS deinterleave lowers to per-lane `ld1` because `fearless_simd` exposes no safe `ld2` for `f32x4` (Issue #37).
12. **128-Bit Bailey Start Is Not Host-Adaptive**: `bailey_128_start = 16` on `aarch64` is the Neoverse-N2-safe choice. Cortex-A78 would gain `+31%` (`CFFT f64 N = 32768`) at `15`, but `PlanMode::Measure` / `Wisdom` do not yet offer 128-bit schedule candidates.
