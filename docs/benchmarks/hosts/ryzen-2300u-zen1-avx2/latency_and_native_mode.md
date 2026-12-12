# AMD Ryzen 3 PRO 2300U (Zen 1, AVX2+FMA) — Per-Call Tail Latency & Native In-Place Mode

- **Protocol**: `compare_rs` (`--mode both --rounds 31 --seed 20260410 --latency-samples 10000`, `taskset -c 2`, `RUSTFLAGS="-C target-cpu=x86-64-v3"`, 100% numerical SNR gate **PASS**).
- **Environment note**: Measured inside WSL2 on Windows (`governor` sysfs is not exposed to WSL2; Windows power plan / DVFS active; core pinned via `taskset -c 2`).

## 1. API Out-of-Place vs. Native In-Place Kernel Separation (`N = 64..65536`)

Isolates the `copy_from_slice` input-copy overhead imposed on in-place libraries (`realfft`, `PhastFT` CFFT, `RustFFT` in-place) vs. uniform out-of-place API calls.

| Domain / Type | Library | Out-of-Place Mode | Native Kernel Mode | Geo Copy Overhead | `TimeLessFFT` vs. Out-of-Place | `TimeLessFFT` vs. Native |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `CFFT f32` | `rustfft` | `out_of_place_ordered` | `in_place_native` | +9.9% | **1.103×** | **0.985×** |
| `CFFT f32` | `phastft` | `out_of_place_copy_soa` | `in_place_native_soa` | +4.7% | **1.360×** | **1.275×** |
| `CFFT f64` | `rustfft` | `out_of_place_ordered` | `in_place_native` | +7.8% | **1.062×** | **0.976×** |
| `CFFT f64` | `phastft` | `out_of_place_copy_soa` | `in_place_native_soa` | +6.4% | **1.415×** | **1.318×** |
| `RFFT f32` | `realfft` | `out_of_place_copy_in` | `in_place_native` | +8.3% | **1.518×** | **1.409×** |
| `RFFT f64` | `realfft` | `out_of_place_copy_in` | `in_place_native` | +5.5% | **1.345×** | **1.252×** |

## 2. Per-Call Tail Latency Profile (`TimeLessFFT`, Out-of-Place Ordered, `10,000` samples)

| Domain / Type | `N` | `p50` (ns) | `p95` (ns) | `p99` (ns) | `p99.9` (ns) | `max` (ns) | `p99 / p50` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CFFT f32` | 64 | 100.0 | 110.0 | 111.0 | 111.0 | 31309.0 | 1.11× |
| `CFFT f32` | 128 | 241.0 | 251.0 | 251.0 | 311.0 | 17206.0 | 1.04× |
| `CFFT f32` | 256 | 501.0 | 502.0 | 512.0 | 732.1 | 55611.0 | 1.02× |
| `CFFT f32` | 512 | 983.0 | 993.0 | 1003.0 | 16003.0 | 50567.0 | 1.02× |
| `CFFT f32` | 1024 | 2466.0 | 2507.0 | 2657.2 | 20272.1 | 6242124.0 | 1.08× |
| `CFFT f32` | 2048 | 4756.0 | 4905.0 | 6010.2 | 24276.6 | 36553.0 | 1.26× |
| `CFFT f32` | 4096 | 11432.0 | 13983.0 | 31824.7 | 105868.4 | 8122905.0 | 2.78× |
| `CFFT f64` | 64 | 190.0 | 191.0 | 191.0 | 241.0 | 16356.0 | 1.01× |
| `CFFT f64` | 128 | 411.0 | 421.0 | 422.0 | 522.0 | 17147.0 | 1.03× |
| `CFFT f64` | 256 | 933.0 | 943.0 | 953.0 | 10880.7 | 29901.0 | 1.02× |
| `CFFT f64` | 512 | 1875.0 | 1915.0 | 1926.0 | 14118.4 | 36759.0 | 1.03× |
| `CFFT f64` | 1024 | 4541.0 | 4712.0 | 5775.0 | 32565.2 | 47835.0 | 1.27× |
| `CFFT f64` | 2048 | 10075.0 | 10568.0 | 18699.4 | 40529.9 | 133697.0 | 1.86× |
| `CFFT f64` | 4096 | 21158.0 | 26919.0 | 43682.7 | 62728.1 | 114692.0 | 2.06× |
| `RFFT f32` | 64 | 90.0 | 91.0 | 91.0 | 100.0 | 40234.0 | 1.01× |
| `RFFT f32` | 128 | 170.0 | 171.0 | 181.0 | 211.0 | 17889.0 | 1.06× |
| `RFFT f32` | 256 | 311.0 | 311.0 | 321.0 | 391.0 | 30182.0 | 1.03× |
| `RFFT f32` | 512 | 521.0 | 522.0 | 522.0 | 722.0 | 24533.0 | 1.00× |
| `RFFT f32` | 1024 | 1016.0 | 1026.0 | 1027.0 | 14310.8 | 42089.0 | 1.01× |
| `RFFT f32` | 2048 | 1934.0 | 1954.0 | 2022.0 | 17060.2 | 25486.0 | 1.05× |
| `RFFT f32` | 4096 | 5331.0 | 5443.0 | 6562.1 | 35036.6 | 254769.0 | 1.23× |
| `RFFT f64` | 64 | 120.0 | 121.0 | 121.0 | 151.0 | 311.0 | 1.01× |
| `RFFT f64` | 128 | 201.0 | 211.0 | 250.0 | 261.0 | 582.0 | 1.24× |
| `RFFT f64` | 256 | 421.0 | 422.0 | 422.0 | 712.0 | 35346.0 | 1.00× |
| `RFFT f64` | 512 | 1033.0 | 1234.0 | 1424.0 | 19010.4 | 138712.0 | 1.38× |
| `RFFT f64` | 1024 | 1648.0 | 1687.0 | 2033.0 | 13700.1 | 51256.0 | 1.23× |
| `RFFT f64` | 2048 | 3888.0 | 3976.0 | 4371.2 | 26800.0 | 119132.0 | 1.12× |
| `RFFT f64` | 4096 | 9024.0 | 11638.0 | 22759.4 | 41651.3 | 114660.0 | 2.52× |
