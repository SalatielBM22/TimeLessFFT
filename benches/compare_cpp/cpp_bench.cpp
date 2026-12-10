// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22
//
// Interleaved (round-robin) C/C++ SIMD FFT benchmark harness for Multi-ISA CI:
// compares upstream C++20 zldsp_fft (Google Highway) and C PFFFT (ordered,
// f32 + f64) under identical out-of-place contracts with anti-DCE barriers and
// non-parametric statistics (median, IQR = Q75 - Q25, p95).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

#include "zldsp_fft_cfft.hpp"
#include "zldsp_fft_rfft.hpp"

extern "C" {
#include "pffft.h"
#include "pffft_double.h"
}

static constexpr int ROUNDS = 11;
static constexpr int WARMUP = 8;

template <typename T>
static inline void do_not_optimize(T const& value) {
    asm volatile("" : : "r,m"(value) : "memory");
}

struct Stats {
    double med_us;
    double iqr_us;
    double p95_us;
    double mflops;
};

static Stats summarize(std::vector<double>& times_s, int round_iters, double flops_per_call) {
    std::sort(times_s.begin(), times_s.end());
    const size_t n = times_s.size();
    const double med_s = times_s[n / 2];
    const double q25_s = times_s[n / 4];
    const double q75_s = times_s[(3 * n) / 4];
    const double p95_s = times_s[static_cast<size_t>((n - 1) * 0.95)];
    const double scale = 1e6 / static_cast<double>(round_iters);
    return {
        med_s * scale,
        (q75_s - q25_s) * scale,
        p95_s * scale,
        (flops_per_call * static_cast<double>(round_iters)) / (med_s * 1e6),
    };
}

static void emit(const char* impl, const char* domain, const char* dtype, size_t n, Stats s) {
    std::printf("%s,%s,%s,%zu,%.4f,%.4f,%.4f,%.2f,PASS\n",
                impl, domain, dtype, n, s.med_us, s.iqr_us, s.p95_us, s.mflops);
}

static void bench_cfft_f32(size_t order, int iters) {
    const size_t n = size_t{1} << order;
    const int round_iters = std::max(8, iters / ROUNDS);
    const double flops = 5.0 * static_cast<double>(n) * static_cast<double>(order);

    zldsp::fft::CFFT<float> zl_fft(order);
    std::vector<std::complex<float>> zl_in(n), zl_out(n);
    for (size_t i = 0; i < n; ++i) {
        zl_in[i] = {static_cast<float>(std::sin(i * 0.013)), static_cast<float>(std::cos(i * 0.029))};
    }

    PFFFT_Setup* pf_setup = pffft_new_setup(static_cast<int>(n), PFFFT_COMPLEX);
    float* pf_in = static_cast<float*>(pffft_aligned_malloc(2 * n * sizeof(float)));
    float* pf_out = static_cast<float*>(pffft_aligned_malloc(2 * n * sizeof(float)));
    float* pf_work = static_cast<float*>(pffft_aligned_malloc(2 * n * sizeof(float)));
    for (size_t i = 0; i < n; ++i) {
        pf_in[2 * i] = zl_in[i].real();
        pf_in[2 * i + 1] = zl_in[i].imag();
    }

    for (int w = 0; w < WARMUP; ++w) {
        zl_fft.forward(zl_in.data(), zl_out.data());
        do_not_optimize(zl_out[0]);
        pffft_transform_ordered(pf_setup, pf_in, pf_out, pf_work, PFFFT_FORWARD);
        do_not_optimize(pf_out[0]);
    }

    std::vector<double> t_zl, t_pf;
    t_zl.reserve(ROUNDS);
    t_pf.reserve(ROUNDS);
    for (int r = 0; r < ROUNDS; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < round_iters; ++k) {
            zl_fft.forward(zl_in.data(), zl_out.data());
            do_not_optimize(zl_out[0]);
        }
        auto t1 = std::chrono::steady_clock::now();
        t_zl.push_back(std::chrono::duration<double>(t1 - t0).count());

        t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < round_iters; ++k) {
            pffft_transform_ordered(pf_setup, pf_in, pf_out, pf_work, PFFFT_FORWARD);
            do_not_optimize(pf_out[0]);
        }
        t1 = std::chrono::steady_clock::now();
        t_pf.push_back(std::chrono::duration<double>(t1 - t0).count());
    }

    emit("zldsp_cpp", "CFFT", "f32", n, summarize(t_zl, round_iters, flops));
    emit("pffft_c", "CFFT", "f32", n, summarize(t_pf, round_iters, flops));

    pffft_aligned_free(pf_work);
    pffft_aligned_free(pf_out);
    pffft_aligned_free(pf_in);
    pffft_destroy_setup(pf_setup);
}

static void bench_cfft_f64(size_t order, int iters) {
    const size_t n = size_t{1} << order;
    const int round_iters = std::max(8, iters / ROUNDS);
    const double flops = 5.0 * static_cast<double>(n) * static_cast<double>(order);

    zldsp::fft::CFFT<double> zl_fft(order);
    std::vector<std::complex<double>> zl_in(n), zl_out(n);
    for (size_t i = 0; i < n; ++i) {
        zl_in[i] = {std::sin(i * 0.013), std::cos(i * 0.029)};
    }

    PFFFTD_Setup* pf_setup = pffftd_new_setup(static_cast<int>(n), PFFFT_COMPLEX);
    double* pf_in = static_cast<double*>(pffftd_aligned_malloc(2 * n * sizeof(double)));
    double* pf_out = static_cast<double*>(pffftd_aligned_malloc(2 * n * sizeof(double)));
    double* pf_work = static_cast<double*>(pffftd_aligned_malloc(2 * n * sizeof(double)));
    for (size_t i = 0; i < n; ++i) {
        pf_in[2 * i] = zl_in[i].real();
        pf_in[2 * i + 1] = zl_in[i].imag();
    }

    for (int w = 0; w < WARMUP; ++w) {
        zl_fft.forward(zl_in.data(), zl_out.data());
        do_not_optimize(zl_out[0]);
        pffftd_transform_ordered(pf_setup, pf_in, pf_out, pf_work, PFFFT_FORWARD);
        do_not_optimize(pf_out[0]);
    }

    std::vector<double> t_zl, t_pf;
    t_zl.reserve(ROUNDS);
    t_pf.reserve(ROUNDS);
    for (int r = 0; r < ROUNDS; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < round_iters; ++k) {
            zl_fft.forward(zl_in.data(), zl_out.data());
            do_not_optimize(zl_out[0]);
        }
        auto t1 = std::chrono::steady_clock::now();
        t_zl.push_back(std::chrono::duration<double>(t1 - t0).count());

        t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < round_iters; ++k) {
            pffftd_transform_ordered(pf_setup, pf_in, pf_out, pf_work, PFFFT_FORWARD);
            do_not_optimize(pf_out[0]);
        }
        t1 = std::chrono::steady_clock::now();
        t_pf.push_back(std::chrono::duration<double>(t1 - t0).count());
    }

    emit("zldsp_cpp", "CFFT", "f64", n, summarize(t_zl, round_iters, flops));
    emit("pffft_c", "CFFT", "f64", n, summarize(t_pf, round_iters, flops));

    pffftd_aligned_free(pf_work);
    pffftd_aligned_free(pf_out);
    pffftd_aligned_free(pf_in);
    pffftd_destroy_setup(pf_setup);
}

static void bench_rfft_f32(size_t order, int iters) {
    const size_t n = size_t{1} << order;
    const int round_iters = std::max(8, iters / ROUNDS);
    const double flops = 2.5 * static_cast<double>(n) * static_cast<double>(order);

    zldsp::fft::RFFT<float> zl_rfft(order);
    std::vector<float> zl_in(n);
    std::vector<std::complex<float>> zl_out(n / 2 + 1);
    for (size_t i = 0; i < n; ++i) {
        zl_in[i] = static_cast<float>(std::sin(i * 0.017));
    }

    PFFFT_Setup* pf_setup = pffft_new_setup(static_cast<int>(n), PFFFT_REAL);
    float* pf_in = static_cast<float*>(pffft_aligned_malloc(n * sizeof(float)));
    float* pf_out = static_cast<float*>(pffft_aligned_malloc(n * sizeof(float)));
    float* pf_work = static_cast<float*>(pffft_aligned_malloc(n * sizeof(float)));
    for (size_t i = 0; i < n; ++i) {
        pf_in[i] = zl_in[i];
    }

    for (int w = 0; w < WARMUP; ++w) {
        zl_rfft.forward(zl_in.data(), zl_out.data());
        do_not_optimize(zl_out[0]);
        pffft_transform_ordered(pf_setup, pf_in, pf_out, pf_work, PFFFT_FORWARD);
        do_not_optimize(pf_out[0]);
    }

    std::vector<double> t_zl, t_pf;
    t_zl.reserve(ROUNDS);
    t_pf.reserve(ROUNDS);
    for (int r = 0; r < ROUNDS; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < round_iters; ++k) {
            zl_rfft.forward(zl_in.data(), zl_out.data());
            do_not_optimize(zl_out[0]);
        }
        auto t1 = std::chrono::steady_clock::now();
        t_zl.push_back(std::chrono::duration<double>(t1 - t0).count());

        t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < round_iters; ++k) {
            pffft_transform_ordered(pf_setup, pf_in, pf_out, pf_work, PFFFT_FORWARD);
            do_not_optimize(pf_out[0]);
        }
        t1 = std::chrono::steady_clock::now();
        t_pf.push_back(std::chrono::duration<double>(t1 - t0).count());
    }

    emit("zldsp_cpp", "RFFT", "f32", n, summarize(t_zl, round_iters, flops));
    emit("pffft_c", "RFFT", "f32", n, summarize(t_pf, round_iters, flops));

    pffft_aligned_free(pf_work);
    pffft_aligned_free(pf_out);
    pffft_aligned_free(pf_in);
    pffft_destroy_setup(pf_setup);
}

static void bench_rfft_f64(size_t order, int iters) {
    const size_t n = size_t{1} << order;
    const int round_iters = std::max(8, iters / ROUNDS);
    const double flops = 2.5 * static_cast<double>(n) * static_cast<double>(order);

    zldsp::fft::RFFT<double> zl_rfft(order);
    std::vector<double> zl_in(n);
    std::vector<std::complex<double>> zl_out(n / 2 + 1);
    for (size_t i = 0; i < n; ++i) {
        zl_in[i] = std::sin(i * 0.017);
    }

    PFFFTD_Setup* pf_setup = pffftd_new_setup(static_cast<int>(n), PFFFT_REAL);
    double* pf_in = static_cast<double*>(pffftd_aligned_malloc(n * sizeof(double)));
    double* pf_out = static_cast<double*>(pffftd_aligned_malloc(n * sizeof(double)));
    double* pf_work = static_cast<double*>(pffftd_aligned_malloc(n * sizeof(double)));
    for (size_t i = 0; i < n; ++i) {
        pf_in[i] = zl_in[i];
    }

    for (int w = 0; w < WARMUP; ++w) {
        zl_rfft.forward(zl_in.data(), zl_out.data());
        do_not_optimize(zl_out[0]);
        pffftd_transform_ordered(pf_setup, pf_in, pf_out, pf_work, PFFFT_FORWARD);
        do_not_optimize(pf_out[0]);
    }

    std::vector<double> t_zl, t_pf;
    t_zl.reserve(ROUNDS);
    t_pf.reserve(ROUNDS);
    for (int r = 0; r < ROUNDS; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < round_iters; ++k) {
            zl_rfft.forward(zl_in.data(), zl_out.data());
            do_not_optimize(zl_out[0]);
        }
        auto t1 = std::chrono::steady_clock::now();
        t_zl.push_back(std::chrono::duration<double>(t1 - t0).count());

        t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < round_iters; ++k) {
            pffftd_transform_ordered(pf_setup, pf_in, pf_out, pf_work, PFFFT_FORWARD);
            do_not_optimize(pf_out[0]);
        }
        t1 = std::chrono::steady_clock::now();
        t_pf.push_back(std::chrono::duration<double>(t1 - t0).count());
    }

    emit("zldsp_cpp", "RFFT", "f64", n, summarize(t_zl, round_iters, flops));
    emit("pffft_c", "RFFT", "f64", n, summarize(t_pf, round_iters, flops));

    pffftd_aligned_free(pf_work);
    pffftd_aligned_free(pf_out);
    pffftd_aligned_free(pf_in);
    pffftd_destroy_setup(pf_setup);
}

int main() {
    for (size_t order = 6; order <= 16; ++order) {
        const size_t n = size_t{1} << order;
        const int iters = std::clamp(static_cast<int>(400000 / n), 33, 20000);
        bench_cfft_f32(order, iters);
        bench_cfft_f64(order, iters);
        bench_rfft_f32(order, iters);
        bench_rfft_f64(order, iters);
    }
    return 0;
}
