// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#include "bench.h"
#include "chibi/kernels.h"

#include <cstring>

namespace corep4x {

BenchResult run_matmul_bench() {
    BenchResult r;
    const int T = 280, K = 192, N = 640;
    const double gmac = (double)T * K * N / 1e9;
    const int ITERS = 10;

    auto *xq = static_cast<int8_t *>(chibi::alloc_aligned((size_t)T * K, false));
    auto *xs = static_cast<float *>(chibi::alloc_aligned((size_t)T * sizeof(float), false));
    auto *wp = static_cast<int8_t *>(chibi::alloc_aligned((size_t)N * K, false));
    auto *ws = static_cast<float *>(chibi::alloc_aligned((size_t)N * sizeof(float), false));
    auto *out = static_cast<float *>(chibi::alloc_aligned((size_t)T * N * sizeof(float), false));
    constexpr size_t STG_SZ = 64 * 1024;
    auto *stg = static_cast<int8_t *>(chibi::alloc_aligned(STG_SZ, true));
    if (!xq || !xs || !wp || !ws || !out || !stg) {
        if (xq) chibi::free_aligned(xq);
        if (xs) chibi::free_aligned(xs);
        if (wp) chibi::free_aligned(wp);
        if (ws) chibi::free_aligned(ws);
        if (out) chibi::free_aligned(out);
        if (stg) chibi::free_aligned(stg);
        return r;
    }

    std::memset(xq, 1, (size_t)T * K);
    std::memset(wp, 1, (size_t)N * K);
    for (int i = 0; i < T; i++) xs[i] = 0.01f;
    for (int i = 0; i < N; i++) ws[i] = 0.01f;

    {
        int64_t t0 = chibi::now_us();
        for (int i = 0; i < 64; i++) std::memcpy(stg, wp, STG_SZ);
        int64_t t1 = chibi::now_us();
        r.psram_copy_mbs = (64.0 * STG_SZ) / ((t1 - t0) * 1.0);
    }

    bool saved_pie = chibi::pie_is_enabled();
    int saved_thr = chibi::get_num_threads();

    if (saved_pie) {
        alignas(16) int8_t x_sram[192];
        std::memset(x_sram, 1, sizeof(x_sram));
        std::memset(stg, 1, 192 * 16);
        const int CALLS = 20000;
        const double raw_gmac = (double)CALLS * 192 * 16 / 1e9;
        {
            alignas(16) int32_t acc[16];
            int64_t t0 = chibi::now_us();
            for (int i = 0; i < CALLS; i++) chibi::pie_gemv_s8_16(x_sram, stg, 192 / 16, acc);
            int64_t t1 = chibi::now_us();
            r.raw_pie_1c_gmacs = raw_gmac / ((t1 - t0) / 1e6);
        }
        {
            chibi::set_num_threads(2);
            int64_t t0 = chibi::now_us();
            chibi::parallel_pair(
                [&]() {
                    alignas(16) int32_t acc[16];
                    for (int i = 0; i < CALLS; i++) chibi::pie_gemv_s8_16(x_sram, stg, 192 / 16, acc);
                },
                [&]() {
                    alignas(16) int32_t acc[16];
                    for (int i = 0; i < CALLS; i++) chibi::pie_gemv_s8_16(x_sram, stg + 16384, 192 / 16, acc);
                });
            int64_t t1 = chibi::now_us();
            r.raw_pie_2c_gmacs = (2.0 * raw_gmac) / ((t1 - t0) / 1e6);
        }
    }

    chibi::pie_set_enabled(false);
    chibi::set_num_threads(1);
    {
        int64_t t0 = chibi::now_us();
        for (int i = 0; i < 3; i++)
            chibi::matmul_q8_packed(xq, xs, nullptr, T, K, wp, ws, nullptr, nullptr, N, N, out, N, stg, STG_SZ);
        int64_t t1 = chibi::now_us();
        r.c_1core_gmacs = (3.0 * gmac) / ((t1 - t0) / 1e6);
    }

    if (saved_pie) {
        chibi::pie_set_enabled(true);
        chibi::set_num_threads(1);
        {
            int64_t t0 = chibi::now_us();
            for (int i = 0; i < ITERS; i++)
                chibi::matmul_q8_packed(xq, xs, nullptr, T, K, wp, ws, nullptr, nullptr, N, N, out, N, stg, STG_SZ);
            int64_t t1 = chibi::now_us();
            r.pie_1core_gmacs = (ITERS * gmac) / ((t1 - t0) / 1e6);
        }
        chibi::set_num_threads(2);
        {
            int64_t t0 = chibi::now_us();
            for (int i = 0; i < ITERS; i++)
                chibi::matmul_q8_packed(xq, xs, nullptr, T, K, wp, ws, nullptr, nullptr, N, N, out, N, stg, STG_SZ);
            int64_t t1 = chibi::now_us();
            r.pie_2core_gmacs = (ITERS * gmac) / ((t1 - t0) / 1e6);
        }
    }

    chibi::pie_set_enabled(saved_pie);
    chibi::set_num_threads(saved_thr);
    chibi::free_aligned(xq);
    chibi::free_aligned(xs);
    chibi::free_aligned(wp);
    chibi::free_aligned(ws);
    chibi::free_aligned(out);
    chibi::free_aligned(stg);
    return r;
}

}  // namespace corep4x
