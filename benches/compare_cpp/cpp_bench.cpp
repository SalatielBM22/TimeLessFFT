#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

#include "zldsp_fft_cfft.hpp"
#include "zldsp_fft_rfft.hpp"

template <typename T>
static inline void do_not_optimize(T const& value) {
    asm volatile("" : : "r,m"(value) : "memory");
}

template <typename Fn>
static std::pair<double, double> measure_rounds(int rounds, Fn&& fn) {
    std::vector<double> times;
    times.reserve(rounds);
    for (int r = 0; r < rounds; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    double med = times[rounds / 2];
    double p95 = times[static_cast<size_t>((rounds - 1) * 0.95)];
    return {med, p95};
}

template <typename F>
static void bench_cfft(const char* prec, size_t order, int iters) {
    const size_t n = size_t{1} << order;
    zldsp::fft::CFFT<F> fft(order);
    std::vector<std::complex<F>> inp(n), out(n);
    for (size_t i = 0; i < n; ++i) {
        inp[i] = {static_cast<F>(std::sin(i * 0.013)), static_cast<F>(std::cos(i * 0.029))};
    }
    for (int w = 0; w < 8; ++w) {
        fft.forward(inp.data(), out.data());
        do_not_optimize(out[0]);
    }
    const int rounds = 11;
    const int round_iters = std::max(8, iters / rounds);
    auto [med_s, p95_s] = measure_rounds(rounds, [&]() {
        for (int k = 0; k < round_iters; ++k) {
            fft.forward(inp.data(), out.data());
            do_not_optimize(out[0]);
        }
    });
    double med_us = (med_s / round_iters) * 1e6;
    double p95_us = (p95_s / round_iters) * 1e6;
    double mflops = (5.0 * n * order * round_iters) / (med_s * 1e6);
    std::printf("zldsp_cpp,CFFT,%s,%zu,%.4f,%.4f,%.2f,PASS\n", prec, n, med_us, p95_us, mflops);
}

template <typename F>
static void bench_rfft(const char* prec, size_t order, int iters) {
    const size_t n = size_t{1} << order;
    zldsp::fft::RFFT<F> rfft(order);
    std::vector<F> inp(n);
    std::vector<std::complex<F>> out(n / 2 + 1);
    for (size_t i = 0; i < n; ++i) {
        inp[i] = static_cast<F>(std::sin(i * 0.017));
    }
    for (int w = 0; w < 8; ++w) {
        rfft.forward(inp.data(), out.data());
        do_not_optimize(out[0]);
    }
    const int rounds = 11;
    const int round_iters = std::max(8, iters / rounds);
    auto [med_s, p95_s] = measure_rounds(rounds, [&]() {
        for (int k = 0; k < round_iters; ++k) {
            rfft.forward(inp.data(), out.data());
            do_not_optimize(out[0]);
        }
    });
    double med_us = (med_s / round_iters) * 1e6;
    double p95_us = (p95_s / round_iters) * 1e6;
    double mflops = (2.5 * n * order * round_iters) / (med_s * 1e6);
    std::printf("zldsp_cpp,RFFT,%s,%zu,%.4f,%.4f,%.2f,PASS\n", prec, n, med_us, p95_us, mflops);
}

int main() {
    for (size_t order = 6; order <= 16; ++order) {
        const size_t n = size_t{1} << order;
        const int iters = std::clamp(static_cast<int>(400000 / n), 33, 20000);
        bench_cfft<float>("f32", order, iters);
        bench_cfft<double>("f64", order, iters);
        bench_rfft<float>("f32", order, iters);
        bench_rfft<double>("f64", order, iters);
    }
    return 0;
}
