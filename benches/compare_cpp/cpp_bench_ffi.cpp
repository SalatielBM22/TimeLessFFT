// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22
//
// C-ABI static library wrapper for upstream C++20 zldsp_fft (Google Highway)
// and C PFFFT (ordered f32 + f64) so benches/compare_rs can execute all C, C++,
// and Rust FFT libraries inside a single process with global Fisher-Yates
// per-round interleaving and shared thermal/DVFS state.

#include <complex>
#include <cstddef>
#include <cstring>
#include <vector>

#include "zldsp_fft_cfft.hpp"
#include "zldsp_fft_rfft.hpp"

extern "C" {
#include "pffft.h"
#include "pffft_double.h"
}

template <typename T>
static inline void do_not_optimize(T const& value) {
    asm volatile("" : : "r,m"(value) : "memory");
}

namespace {

template <typename F>
struct ZlCfftHandle {
    size_t n;
    zldsp::fft::CFFT<F> fft;
    std::vector<std::complex<F>> in;
    std::vector<std::complex<F>> out;

    ZlCfftHandle(size_t order, const F* in_interleaved)
        : n(size_t{1} << order), fft(order), in(n), out(n) {
        for (size_t i = 0; i < n; ++i) {
            in[i] = {in_interleaved[2 * i], in_interleaved[2 * i + 1]};
        }
    }
};

template <typename F>
struct ZlRfftHandle {
    size_t n;
    zldsp::fft::RFFT<F> rfft;
    std::vector<F> in;
    std::vector<std::complex<F>> out;

    ZlRfftHandle(size_t order, const F* in_real)
        : n(size_t{1} << order), rfft(order), in(n), out(n / 2 + 1) {
        std::memcpy(in.data(), in_real, n * sizeof(F));
    }
};

struct PfCfftF32Handle {
    size_t n;
    PFFFT_Setup* setup;
    float* in;
    float* out;
    float* work;

    PfCfftF32Handle(size_t order, const float* in_interleaved)
        : n(size_t{1} << order),
          setup(pffft_new_setup(static_cast<int>(n), PFFFT_COMPLEX)),
          in(static_cast<float*>(pffft_aligned_malloc(2 * n * sizeof(float)))),
          out(static_cast<float*>(pffft_aligned_malloc(2 * n * sizeof(float)))),
          work(static_cast<float*>(pffft_aligned_malloc(2 * n * sizeof(float)))) {
        std::memcpy(in, in_interleaved, 2 * n * sizeof(float));
    }

    ~PfCfftF32Handle() {
        pffft_aligned_free(work);
        pffft_aligned_free(out);
        pffft_aligned_free(in);
        pffft_destroy_setup(setup);
    }
};

struct PfCfftF64Handle {
    size_t n;
    PFFFTD_Setup* setup;
    double* in;
    double* out;
    double* work;

    PfCfftF64Handle(size_t order, const double* in_interleaved)
        : n(size_t{1} << order),
          setup(pffftd_new_setup(static_cast<int>(n), PFFFT_COMPLEX)),
          in(static_cast<double*>(pffftd_aligned_malloc(2 * n * sizeof(double)))),
          out(static_cast<double*>(pffftd_aligned_malloc(2 * n * sizeof(double)))),
          work(static_cast<double*>(pffftd_aligned_malloc(2 * n * sizeof(double)))) {
        std::memcpy(in, in_interleaved, 2 * n * sizeof(double));
    }

    ~PfCfftF64Handle() {
        pffftd_aligned_free(work);
        pffftd_aligned_free(out);
        pffftd_aligned_free(in);
        pffftd_destroy_setup(setup);
    }
};

struct PfRfftF32Handle {
    size_t n;
    PFFFT_Setup* setup;
    float* in;
    float* out;
    float* work;

    PfRfftF32Handle(size_t order, const float* in_real)
        : n(size_t{1} << order),
          setup(pffft_new_setup(static_cast<int>(n), PFFFT_REAL)),
          in(static_cast<float*>(pffft_aligned_malloc(n * sizeof(float)))),
          out(static_cast<float*>(pffft_aligned_malloc(n * sizeof(float)))),
          work(static_cast<float*>(pffft_aligned_malloc(n * sizeof(float)))) {
        std::memcpy(in, in_real, n * sizeof(float));
    }

    ~PfRfftF32Handle() {
        pffft_aligned_free(work);
        pffft_aligned_free(out);
        pffft_aligned_free(in);
        pffft_destroy_setup(setup);
    }
};

struct PfRfftF64Handle {
    size_t n;
    PFFFTD_Setup* setup;
    double* in;
    double* out;
    double* work;

    PfRfftF64Handle(size_t order, const double* in_real)
        : n(size_t{1} << order),
          setup(pffftd_new_setup(static_cast<int>(n), PFFFT_REAL)),
          in(static_cast<double*>(pffftd_aligned_malloc(n * sizeof(double)))),
          out(static_cast<double*>(pffftd_aligned_malloc(n * sizeof(double)))),
          work(static_cast<double*>(pffftd_aligned_malloc(n * sizeof(double)))) {
        std::memcpy(in, in_real, n * sizeof(double));
    }

    ~PfRfftF64Handle() {
        pffftd_aligned_free(work);
        pffftd_aligned_free(out);
        pffftd_aligned_free(in);
        pffftd_destroy_setup(setup);
    }
};

}  // namespace

extern "C" {

// --- zldsp_fft CFFT f32 ---
void* zl_cfft_f32_new(size_t order, const float* in_interleaved) {
    return new ZlCfftHandle<float>(order, in_interleaved);
}
void zl_cfft_f32_run(void* h, size_t iters) {
    auto* ctx = static_cast<ZlCfftHandle<float>*>(h);
    for (size_t k = 0; k < iters; ++k) {
        ctx->fft.forward(ctx->in.data(), ctx->out.data());
        do_not_optimize(ctx->out[0]);
    }
}
void zl_cfft_f32_copy_out(void* h, float* out_interleaved) {
    auto* ctx = static_cast<ZlCfftHandle<float>*>(h);
    for (size_t i = 0; i < ctx->n; ++i) {
        out_interleaved[2 * i] = ctx->out[i].real();
        out_interleaved[2 * i + 1] = ctx->out[i].imag();
    }
}
void zl_cfft_f32_free(void* h) {
    delete static_cast<ZlCfftHandle<float>*>(h);
}

// --- zldsp_fft CFFT f64 ---
void* zl_cfft_f64_new(size_t order, const double* in_interleaved) {
    return new ZlCfftHandle<double>(order, in_interleaved);
}
void zl_cfft_f64_run(void* h, size_t iters) {
    auto* ctx = static_cast<ZlCfftHandle<double>*>(h);
    for (size_t k = 0; k < iters; ++k) {
        ctx->fft.forward(ctx->in.data(), ctx->out.data());
        do_not_optimize(ctx->out[0]);
    }
}
void zl_cfft_f64_copy_out(void* h, double* out_interleaved) {
    auto* ctx = static_cast<ZlCfftHandle<double>*>(h);
    for (size_t i = 0; i < ctx->n; ++i) {
        out_interleaved[2 * i] = ctx->out[i].real();
        out_interleaved[2 * i + 1] = ctx->out[i].imag();
    }
}
void zl_cfft_f64_free(void* h) {
    delete static_cast<ZlCfftHandle<double>*>(h);
}

// --- zldsp_fft RFFT f32 ---
void* zl_rfft_f32_new(size_t order, const float* in_real) {
    return new ZlRfftHandle<float>(order, in_real);
}
void zl_rfft_f32_run(void* h, size_t iters) {
    auto* ctx = static_cast<ZlRfftHandle<float>*>(h);
    for (size_t k = 0; k < iters; ++k) {
        ctx->rfft.forward(ctx->in.data(), ctx->out.data());
        do_not_optimize(ctx->out[0]);
    }
}
void zl_rfft_f32_copy_out(void* h, float* out_interleaved) {
    auto* ctx = static_cast<ZlRfftHandle<float>*>(h);
    const size_t bins = ctx->n / 2 + 1;
    for (size_t i = 0; i < bins; ++i) {
        out_interleaved[2 * i] = ctx->out[i].real();
        out_interleaved[2 * i + 1] = ctx->out[i].imag();
    }
}
void zl_rfft_f32_free(void* h) {
    delete static_cast<ZlRfftHandle<float>*>(h);
}

// --- zldsp_fft RFFT f64 ---
void* zl_rfft_f64_new(size_t order, const double* in_real) {
    return new ZlRfftHandle<double>(order, in_real);
}
void zl_rfft_f64_run(void* h, size_t iters) {
    auto* ctx = static_cast<ZlRfftHandle<double>*>(h);
    for (size_t k = 0; k < iters; ++k) {
        ctx->rfft.forward(ctx->in.data(), ctx->out.data());
        do_not_optimize(ctx->out[0]);
    }
}
void zl_rfft_f64_copy_out(void* h, double* out_interleaved) {
    auto* ctx = static_cast<ZlRfftHandle<double>*>(h);
    const size_t bins = ctx->n / 2 + 1;
    for (size_t i = 0; i < bins; ++i) {
        out_interleaved[2 * i] = ctx->out[i].real();
        out_interleaved[2 * i + 1] = ctx->out[i].imag();
    }
}
void zl_rfft_f64_free(void* h) {
    delete static_cast<ZlRfftHandle<double>*>(h);
}

// --- PFFFT CFFT f32 ---
void* pf_cfft_f32_new(size_t order, const float* in_interleaved) {
    return new PfCfftF32Handle(order, in_interleaved);
}
void pf_cfft_f32_run(void* h, size_t iters) {
    auto* ctx = static_cast<PfCfftF32Handle*>(h);
    for (size_t k = 0; k < iters; ++k) {
        pffft_transform_ordered(ctx->setup, ctx->in, ctx->out, ctx->work, PFFFT_FORWARD);
        do_not_optimize(ctx->out[0]);
    }
}
void pf_cfft_f32_copy_out(void* h, float* out_interleaved) {
    auto* ctx = static_cast<PfCfftF32Handle*>(h);
    std::memcpy(out_interleaved, ctx->out, 2 * ctx->n * sizeof(float));
}
void pf_cfft_f32_free(void* h) {
    delete static_cast<PfCfftF32Handle*>(h);
}

// --- PFFFT CFFT f64 ---
void* pf_cfft_f64_new(size_t order, const double* in_interleaved) {
    return new PfCfftF64Handle(order, in_interleaved);
}
void pf_cfft_f64_run(void* h, size_t iters) {
    auto* ctx = static_cast<PfCfftF64Handle*>(h);
    for (size_t k = 0; k < iters; ++k) {
        pffftd_transform_ordered(ctx->setup, ctx->in, ctx->out, ctx->work, PFFFT_FORWARD);
        do_not_optimize(ctx->out[0]);
    }
}
void pf_cfft_f64_copy_out(void* h, double* out_interleaved) {
    auto* ctx = static_cast<PfCfftF64Handle*>(h);
    std::memcpy(out_interleaved, ctx->out, 2 * ctx->n * sizeof(double));
}
void pf_cfft_f64_free(void* h) {
    delete static_cast<PfCfftF64Handle*>(h);
}

// --- PFFFT RFFT f32 ---
void* pf_rfft_f32_new(size_t order, const float* in_real) {
    return new PfRfftF32Handle(order, in_real);
}
void pf_rfft_f32_run(void* h, size_t iters) {
    auto* ctx = static_cast<PfRfftF32Handle*>(h);
    for (size_t k = 0; k < iters; ++k) {
        pffft_transform_ordered(ctx->setup, ctx->in, ctx->out, ctx->work, PFFFT_FORWARD);
        do_not_optimize(ctx->out[0]);
    }
}
void pf_rfft_f32_copy_out(void* h, float* out_interleaved) {
    auto* ctx = static_cast<PfRfftF32Handle*>(h);
    const size_t half = ctx->n / 2;
    out_interleaved[0] = ctx->out[0];
    out_interleaved[1] = 0.0f;
    for (size_t k = 1; k < half; ++k) {
        out_interleaved[2 * k] = ctx->out[2 * k];
        out_interleaved[2 * k + 1] = ctx->out[2 * k + 1];
    }
    out_interleaved[2 * half] = ctx->out[1];
    out_interleaved[2 * half + 1] = 0.0f;
}
void pf_rfft_f32_free(void* h) {
    delete static_cast<PfRfftF32Handle*>(h);
}

// --- PFFFT RFFT f64 ---
void* pf_rfft_f64_new(size_t order, const double* in_real) {
    return new PfRfftF64Handle(order, in_real);
}
void pf_rfft_f64_run(void* h, size_t iters) {
    auto* ctx = static_cast<PfRfftF64Handle*>(h);
    for (size_t k = 0; k < iters; ++k) {
        pffftd_transform_ordered(ctx->setup, ctx->in, ctx->out, ctx->work, PFFFT_FORWARD);
        do_not_optimize(ctx->out[0]);
    }
}
void pf_rfft_f64_copy_out(void* h, double* out_interleaved) {
    auto* ctx = static_cast<PfRfftF64Handle*>(h);
    const size_t half = ctx->n / 2;
    out_interleaved[0] = ctx->out[0];
    out_interleaved[1] = 0.0;
    for (size_t k = 1; k < half; ++k) {
        out_interleaved[2 * k] = ctx->out[2 * k];
        out_interleaved[2 * k + 1] = ctx->out[2 * k + 1];
    }
    out_interleaved[2 * half] = ctx->out[1];
    out_interleaved[2 * half + 1] = 0.0;
}
void pf_rfft_f64_free(void* h) {
    delete static_cast<PfRfftF64Handle*>(h);
}

}  // extern "C"
