// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#include "chibi/kernels.h"
#include "chibi/fast_math.h"
#include "chibi/model_format.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

#ifdef ESP_PLATFORM
#include <esp_attr.h>
#include <esp_heap_caps.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/semphr.h>
#include <freertos/task.h>
#else
#define IRAM_ATTR
#include <chrono>
#include <thread>
#include <vector>
#endif

namespace chibi {

namespace {
std::atomic<size_t> g_min_free_psram{SIZE_MAX};
std::atomic<size_t> g_min_free_int{SIZE_MAX};
}  // namespace

void mem_sample_peak() {
#ifdef ESP_PLATFORM
    size_t fp = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    size_t fi = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    size_t cur = g_min_free_psram.load(std::memory_order_relaxed);
    while (fp < cur && !g_min_free_psram.compare_exchange_weak(cur, fp, std::memory_order_relaxed)) {}
    cur = g_min_free_int.load(std::memory_order_relaxed);
    while (fi < cur && !g_min_free_int.compare_exchange_weak(cur, fi, std::memory_order_relaxed)) {}
#endif
}

void mem_reset_peak() {
#ifdef ESP_PLATFORM
    g_min_free_psram.store(heap_caps_get_free_size(MALLOC_CAP_SPIRAM), std::memory_order_relaxed);
    g_min_free_int.store(heap_caps_get_free_size(MALLOC_CAP_INTERNAL), std::memory_order_relaxed);
#else
    g_min_free_psram.store(0, std::memory_order_relaxed);
    g_min_free_int.store(0, std::memory_order_relaxed);
#endif
}

size_t mem_min_free_psram() { return g_min_free_psram.load(std::memory_order_relaxed); }
size_t mem_min_free_internal() { return g_min_free_int.load(std::memory_order_relaxed); }

void *alloc_aligned(size_t bytes, bool prefer_internal) {
    if (bytes == 0) bytes = 32;
    size_t sz = (bytes + 31) & ~size_t(31);
#ifdef ESP_PLATFORM
    void *p = nullptr;
    if (prefer_internal) {
        p = heap_caps_aligned_alloc(32, sz, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    }
    if (!p) {
        p = heap_caps_aligned_alloc(32, sz, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    }
    mem_sample_peak();
    return p;
#else
    (void)prefer_internal;
    void *p = nullptr;
    if (posix_memalign(&p, 32, sz) != 0) return nullptr;
    return p;
#endif
}

void *alloc_internal_only(size_t bytes) {
    if (bytes == 0) return nullptr;
    size_t sz = (bytes + 31) & ~size_t(31);
#ifdef ESP_PLATFORM
    void *p = heap_caps_aligned_alloc(32, sz, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    mem_sample_peak();
    return p;
#else
    void *p = nullptr;
    if (posix_memalign(&p, 32, sz) != 0) return nullptr;
    return p;
#endif
}

void free_aligned(void *ptr) {
#ifdef ESP_PLATFORM
    heap_caps_free(ptr);
#else
    std::free(ptr);
#endif
}

int64_t now_us() {
#ifdef ESP_PLATFORM
    return esp_timer_get_time();
#else
    using clock = std::chrono::steady_clock;
    return std::chrono::duration_cast<std::chrono::microseconds>(clock::now().time_since_epoch()).count();
#endif
}

namespace {

int g_num_threads =
#ifdef ESP_PLATFORM
    2;
#else
    1;
#endif

#ifdef ESP_PLATFORM
struct WorkerState {
    TaskHandle_t task = nullptr;
    SemaphoreHandle_t start_sem = nullptr;
    SemaphoreHandle_t done_sem = nullptr;
    std::function<void()> job;
    bool initialized = false;
};

WorkerState g_worker;

void worker_loop(void *) {
    while (true) {
        xSemaphoreTake(g_worker.start_sem, portMAX_DELAY);
        if (g_worker.job) g_worker.job();
        xSemaphoreGive(g_worker.done_sem);
    }
}

void ensure_worker() {
    if (g_worker.initialized) return;
    g_worker.start_sem = xSemaphoreCreateBinary();
    g_worker.done_sem = xSemaphoreCreateBinary();
    int target_core = xPortGetCoreID() == 0 ? 1 : 0;
    xTaskCreatePinnedToCore(worker_loop, "chibi_w", 20480, nullptr,
                            uxTaskPriorityGet(nullptr), &g_worker.task, target_core);
    g_worker.initialized = true;
}
#endif

}  // namespace

void set_num_threads(int threads) {
    g_num_threads = std::max(1, threads);
#ifdef ESP_PLATFORM
    if (g_num_threads <= 1 && g_worker.initialized) {
        if (g_worker.task) {
            vTaskDelete(g_worker.task);
            g_worker.task = nullptr;
        }
        if (g_worker.start_sem) {
            vSemaphoreDelete(g_worker.start_sem);
            g_worker.start_sem = nullptr;
        }
        if (g_worker.done_sem) {
            vSemaphoreDelete(g_worker.done_sem);
            g_worker.done_sem = nullptr;
        }
        g_worker.initialized = false;
    }
#endif
}
int get_num_threads() { return g_num_threads; }

// ---------------------------------------------------------------- 省メモリモード & LUT / スクラッチ動的再配置
namespace {
struct KernelScratch {
    alignas(16) float ws[1024];
    alignas(16) float rs[1024];
    alignas(16) float bp[1024];
};

bool g_low_memory = false;
SinCosLut *g_sincos_lut = nullptr;
ExpClampedLut *g_exp_clamped_lut = nullptr;
ExpNegLut *g_exp_neg_lut = nullptr;
GeluLut *g_gelu_lut = nullptr;
KernelScratch *g_kscratch = nullptr;

template <typename T>
T *alloc_obj(bool prefer_internal) {
    void *mem = alloc_aligned(sizeof(T), prefer_internal);
    return mem ? new (mem) T() : nullptr;
}

template <typename T>
void free_obj(T *&p) {
    if (p) {
        p->~T();
        free_aligned(p);
        p = nullptr;
    }
}

KernelScratch &kernel_scratch() {
    if (!g_kscratch) g_kscratch = alloc_obj<KernelScratch>(!g_low_memory);
    return *g_kscratch;
}
}  // namespace

const SinCosLut &sincos_lut() {
    if (!g_sincos_lut) g_sincos_lut = alloc_obj<SinCosLut>(!g_low_memory);
    return *g_sincos_lut;
}
const ExpClampedLut &exp_clamped_lut() {
    if (!g_exp_clamped_lut) g_exp_clamped_lut = alloc_obj<ExpClampedLut>(!g_low_memory);
    return *g_exp_clamped_lut;
}
const ExpNegLut &exp_neg_lut() {
    if (!g_exp_neg_lut) g_exp_neg_lut = alloc_obj<ExpNegLut>(!g_low_memory);
    return *g_exp_neg_lut;
}
const GeluLut &gelu_lut() {
    if (!g_gelu_lut) g_gelu_lut = alloc_obj<GeluLut>(!g_low_memory);
    return *g_gelu_lut;
}

bool is_low_memory() { return g_low_memory; }

void set_low_memory(bool en) {
    if (g_low_memory == en && g_kscratch != nullptr) return;
    g_low_memory = en;
    const bool in_sram = !en;
    free_obj(g_kscratch);
    free_obj(g_sincos_lut);
    free_obj(g_exp_clamped_lut);
    free_obj(g_exp_neg_lut);
    free_obj(g_gelu_lut);
    relocate_vocoder_luts(en);

    g_kscratch = alloc_obj<KernelScratch>(in_sram);
    g_sincos_lut = alloc_obj<SinCosLut>(in_sram);
    g_exp_clamped_lut = alloc_obj<ExpClampedLut>(in_sram);
    g_exp_neg_lut = alloc_obj<ExpNegLut>(in_sram);
    g_gelu_lut = alloc_obj<GeluLut>(in_sram);
}

void parallel_for_chunks(int total, int chunk_size, const std::function<void(int, int)> &fn) {
    if (total <= 0) return;
    if (g_num_threads <= 1 || total <= chunk_size) {
        for (int a = 0; a < total; a += chunk_size) fn(a, std::min(a + chunk_size, total));
        return;
    }

    std::atomic<int> next_idx{0};
    auto worker = [&]() {
        while (true) {
            int a = next_idx.fetch_add(chunk_size, std::memory_order_relaxed);
            if (a >= total) break;
            fn(a, std::min(a + chunk_size, total));
        }
    };

#ifdef ESP_PLATFORM
    ensure_worker();
    g_worker.job = worker;
    xSemaphoreGive(g_worker.start_sem);
    worker();
    xSemaphoreTake(g_worker.done_sem, portMAX_DELAY);
    g_worker.job = nullptr;
#else
    int n_extra = std::min(g_num_threads - 1, (total + chunk_size - 1) / chunk_size - 1);
    std::vector<std::thread> pool;
    pool.reserve(n_extra);
    for (int i = 0; i < n_extra; i++) pool.emplace_back(worker);
    worker();
    for (auto &t : pool) t.join();
#endif
}

void parallel_pair(const std::function<void()> &fn0, const std::function<void()> &fn1) {
    if (g_num_threads <= 1) {
        fn0();
        fn1();
        return;
    }
#ifdef ESP_PLATFORM
    ensure_worker();
    g_worker.job = fn1;
    xSemaphoreGive(g_worker.start_sem);
    fn0();
    xSemaphoreTake(g_worker.done_sem, portMAX_DELAY);
    g_worker.job = nullptr;
#else
    std::thread t(fn1);
    fn0();
    t.join();
#endif
}

IRAM_ATTR float quantize_row_s8(const float * __restrict x, int k, int k_pad, int8_t * __restrict q) {
    float max_abs = 0.0f;
    int i = 0;
    for (; i + 4 <= k; i += 4) {
        float a0 = std::fabs(x[i + 0]);
        float a1 = std::fabs(x[i + 1]);
        float a2 = std::fabs(x[i + 2]);
        float a3 = std::fabs(x[i + 3]);
        float m0 = std::fmax(a0, a1);
        float m1 = std::fmax(a2, a3);
        max_abs = std::fmax(max_abs, std::fmax(m0, m1));
    }
    for (; i < k; i++) max_abs = std::fmax(max_abs, std::fabs(x[i]));
    if (max_abs == 0.0f) {
        std::memset(q, 0, k_pad);
        return 1.0f;
    }
    float scale = max_abs / 127.0f;
    float inv = 127.0f / max_abs;
    i = 0;
    for (; i + 4 <= k; i += 4) {
        int v0 = (int)(x[i + 0] * inv + 127.5f) - 127;
        int v1 = (int)(x[i + 1] * inv + 127.5f) - 127;
        int v2 = (int)(x[i + 2] * inv + 127.5f) - 127;
        int v3 = (int)(x[i + 3] * inv + 127.5f) - 127;
        q[i + 0] = (int8_t)(v0 > 127 ? 127 : (v0 < -127 ? -127 : v0));
        q[i + 1] = (int8_t)(v1 > 127 ? 127 : (v1 < -127 ? -127 : v1));
        q[i + 2] = (int8_t)(v2 > 127 ? 127 : (v2 < -127 ? -127 : v2));
        q[i + 3] = (int8_t)(v3 > 127 ? 127 : (v3 < -127 ? -127 : v3));
    }
    for (; i < k; i++) {
        int v = (int)(x[i] * inv + 127.5f) - 127;
        q[i] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v));
    }
    for (int j = k; j < k_pad; j++) q[j] = 0;
    return scale;
}

IRAM_ATTR float quantize_row_asym_s8(const float * __restrict x, int k, int k_pad, int8_t * __restrict q, float *out_mid) {
    float mn = x[0], mx = x[0];
    int i = 1;
    for (; i + 4 <= k; i += 4) {
        float x0 = x[i + 0], x1 = x[i + 1], x2 = x[i + 2], x3 = x[i + 3];
        mn = std::fmin(mn, std::fmin(std::fmin(x0, x1), std::fmin(x2, x3)));
        mx = std::fmax(mx, std::fmax(std::fmax(x0, x1), std::fmax(x2, x3)));
    }
    for (; i < k; i++) {
        mn = std::fmin(mn, x[i]);
        mx = std::fmax(mx, x[i]);
    }
    float mid = 0.5f * (mn + mx);
    float half = 0.5f * (mx - mn);
    *out_mid = mid;
    if (half < 1e-12f) {
        std::memset(q, 0, k_pad);
        return 1.0f;
    }
    float scale = half / 127.0f;
    float inv = 127.0f / half;
    i = 0;
    for (; i + 4 <= k; i += 4) {
        int v0 = (int)((x[i + 0] - mn) * inv + 0.5f) - 127;
        int v1 = (int)((x[i + 1] - mn) * inv + 0.5f) - 127;
        int v2 = (int)((x[i + 2] - mn) * inv + 0.5f) - 127;
        int v3 = (int)((x[i + 3] - mn) * inv + 0.5f) - 127;
        q[i + 0] = (int8_t)(v0 > 127 ? 127 : (v0 < -127 ? -127 : v0));
        q[i + 1] = (int8_t)(v1 > 127 ? 127 : (v1 < -127 ? -127 : v1));
        q[i + 2] = (int8_t)(v2 > 127 ? 127 : (v2 < -127 ? -127 : v2));
        q[i + 3] = (int8_t)(v3 > 127 ? 127 : (v3 < -127 ? -127 : v3));
    }
    for (; i < k; i++) {
        int v = (int)((x[i] - mn) * inv + 0.5f) - 127;
        q[i] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v));
    }
    for (int j = k; j < k_pad; j++) q[j] = 0;
    return scale;
}

void gemv_s8_16_c(const int8_t *x_q, const int8_t *w_blk, int k_chunks16, int32_t *acc16) {
    int32_t acc[16] = {};
    int K = k_chunks16 * 16;
    for (int k = 0; k < K; k++) {
        int32_t xv = x_q[k];
        const int8_t *wp = w_blk + k * 16;
        for (int o = 0; o < 16; o++) acc[o] += xv * wp[o];
    }
    std::memcpy(acc16, acc, sizeof(acc));
}

void gemv_s8_16_multi_c(const int8_t *x_q, const int8_t *w_base, int k_chunks16, int n_blocks, int32_t *acc_out) {
    const size_t block_bytes = (size_t)k_chunks16 * 16 * 16;
    for (int b = 0; b < n_blocks; b++) {
        gemv_s8_16_c(x_q, w_base + (size_t)b * block_bytes, k_chunks16, acc_out + (size_t)b * 16);
    }
}

void gemm_s8_16_mf_c(const int8_t *x_q_base, const int8_t *w_blk, int k_chunks16, int n_frames, int32_t *acc_out) {
    const size_t k_bytes = (size_t)k_chunks16 * 16;
    for (int f = 0; f < n_frames; f++) {
        gemv_s8_16_c(x_q_base + (size_t)f * k_bytes, w_blk, k_chunks16, acc_out + (size_t)f * 16);
    }
}

void gemm_q4_grp_mf_c(const int8_t *x_q_base, const uint8_t *w_q4_grp, int x_stride, int g_chunks16, int n_frames, int32_t *acc_out) {
    const int G = g_chunks16 * 16;
    const int half_g = G / 2;
    for (int f = 0; f < n_frames; f++) {
        const int8_t *x = x_q_base + (size_t)f * x_stride;
        int32_t acc[16] = {};
        for (int j = 0; j < half_g; j++) {
            const uint8_t *wp = w_q4_grp + (size_t)j * 16;
            int32_t x0 = x[2 * j];
            int32_t x1 = x[2 * j + 1];
            for (int o = 0; o < 16; o++) {
                uint8_t b = wp[o];
                acc[o] += x0 * (int32_t)(b & 0x0Fu) + x1 * (int32_t)(b >> 4);
            }
        }
        std::memcpy(acc_out + (size_t)f * 16, acc, sizeof(acc));
    }
}

void unpack_q4_to_s8_c(const uint8_t *src_q4, int8_t *dst_s8, int n_vecs16) {
    for (int v = 0; v < n_vecs16; v++) {
        const uint8_t *s = src_q4 + (size_t)v * 16;
        int8_t *d0 = dst_s8 + (size_t)v * 32;
        int8_t *d1 = d0 + 16;
        for (int o = 0; o < 16; o++) {
            d0[o] = (int8_t)(s[o] & 0x0Fu);
            d1[o] = (int8_t)(s[o] >> 4);
        }
    }
}

static inline int16_t sat_s16(int32_t v) {
    return (int16_t)(v > 32767 ? 32767 : (v < -32768 ? -32768 : v));
}

void fft_s16_stage_c(int16_t *z, const int16_t *tw, int N, int len, int shift) {
    const int step = len * 2;
    for (int i = 0; i < N; i += step) {
        int16_t *pa = z + i * 2;
        int16_t *pb = z + (i + len) * 2;
        for (int k = 0; k < len; k++) {
            int32_t ar = pa[2 * k], ai = pa[2 * k + 1];
            int32_t br = pb[2 * k], bi = pb[2 * k + 1];
            int32_t wr = tw[2 * k], wi = tw[2 * k + 1];
            int32_t tr = (br * wr - bi * wi) >> 15;
            int32_t ti = (br * wi + bi * wr) >> 15;
            if (shift) {
                ar = (ar * 16384) >> 15;
                ai = (ai * 16384) >> 15;
            }
            pa[2 * k]     = sat_s16(ar + tr);
            pa[2 * k + 1] = sat_s16(ai + ti);
            pb[2 * k]     = sat_s16(ar - tr);
            pb[2 * k + 1] = sat_s16(ai - ti);
        }
    }
}

int max_abs_s16_c(const int16_t *z, int n_elems) {
    int m = 0;
    for (int i = 0; i < n_elems; i++) {
        int v = z[i] < 0 ? -(int)z[i] : (int)z[i];
        if (v > m) m = v;
    }
    return m;
}

int fft_s16_all_c(int16_t *z, const int16_t *tw_q15, const int16_t *tw_q14, int N, int init_ma) {
    int ma = init_ma;
    int total_shift = 0;
    for (int len = 4; len < N; len *= 2) {
        int sh = (ma >= 12500) ? 1 : 0;
        total_shift += sh;
        const int16_t *tw = (sh ? tw_q14 : tw_q15) + (len - 4) * 2;
        fft_s16_stage_c(z, tw, N, len, sh);
        if (len * 2 < N) ma = max_abs_s16_c(z, 2 * N);
    }
    return total_shift;
}

namespace {
bool g_pie_enabled = false;

// 2 コアで端数による偏りをなくすバランス分割チャンク長
inline int balanced_chunk(int T, int max_chunk) {
    if (g_num_threads <= 1 || T <= 1) return max_chunk;
    int n_chunks = (T + max_chunk - 1) / max_chunk;
    if (n_chunks < 2) n_chunks = 2;
    else if (n_chunks & 1) n_chunks++;
    return std::min(max_chunk, std::max(1, (T + n_chunks - 1) / n_chunks));
}

// 一括逆量子化カーネル（IRAM 配置・4 要素アンロール・残差加算融合版あり）
IRAM_ATTR void dequant_sym_bias_n(const int32_t * __restrict acc, const float * __restrict ws,
                                  const float * __restrict bp, float xs, int n, float * __restrict dst) {
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        dst[i + 0] = (float)acc[i + 0] * (xs * ws[i + 0]) + bp[i + 0];
        dst[i + 1] = (float)acc[i + 1] * (xs * ws[i + 1]) + bp[i + 1];
        dst[i + 2] = (float)acc[i + 2] * (xs * ws[i + 2]) + bp[i + 2];
        dst[i + 3] = (float)acc[i + 3] * (xs * ws[i + 3]) + bp[i + 3];
    }
    for (; i < n; i++) dst[i] = (float)acc[i] * (xs * ws[i]) + bp[i];
}

IRAM_ATTR void dequant_sym_add_n(const int32_t * __restrict acc, const float * __restrict ws,
                                 const float * __restrict bp, float xs, int n, float * __restrict dst) {
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        dst[i + 0] += (float)acc[i + 0] * (xs * ws[i + 0]) + bp[i + 0];
        dst[i + 1] += (float)acc[i + 1] * (xs * ws[i + 1]) + bp[i + 1];
        dst[i + 2] += (float)acc[i + 2] * (xs * ws[i + 2]) + bp[i + 2];
        dst[i + 3] += (float)acc[i + 3] * (xs * ws[i + 3]) + bp[i + 3];
    }
    for (; i < n; i++) dst[i] += (float)acc[i] * (xs * ws[i]) + bp[i];
}

IRAM_ATTR void dequant_asym_bias_n(const int32_t * __restrict acc, const float * __restrict ws,
                                   const float * __restrict rs, const float * __restrict bp,
                                   float xs, float xm, int n, float * __restrict dst) {
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        dst[i + 0] = (float)acc[i + 0] * (xs * ws[i + 0]) + xm * rs[i + 0] + bp[i + 0];
        dst[i + 1] = (float)acc[i + 1] * (xs * ws[i + 1]) + xm * rs[i + 1] + bp[i + 1];
        dst[i + 2] = (float)acc[i + 2] * (xs * ws[i + 2]) + xm * rs[i + 2] + bp[i + 2];
        dst[i + 3] = (float)acc[i + 3] * (xs * ws[i + 3]) + xm * rs[i + 3] + bp[i + 3];
    }
    for (; i < n; i++) dst[i] = (float)acc[i] * (xs * ws[i]) + xm * rs[i] + bp[i];
}

IRAM_ATTR void dequant_asym_add_n(const int32_t * __restrict acc, const float * __restrict ws,
                                  const float * __restrict rs, const float * __restrict bp,
                                  float xs, float xm, int n, float * __restrict dst) {
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        dst[i + 0] += (float)acc[i + 0] * (xs * ws[i + 0]) + xm * rs[i + 0] + bp[i + 0];
        dst[i + 1] += (float)acc[i + 1] * (xs * ws[i + 1]) + xm * rs[i + 1] + bp[i + 1];
        dst[i + 2] += (float)acc[i + 2] * (xs * ws[i + 2]) + xm * rs[i + 2] + bp[i + 2];
        dst[i + 3] += (float)acc[i + 3] * (xs * ws[i + 3]) + xm * rs[i + 3] + bp[i + 3];
    }
    for (; i < n; i++) dst[i] += (float)acc[i] * (xs * ws[i]) + xm * rs[i] + bp[i];
}

IRAM_ATTR void dequant_gelu_minmax_n(const int32_t * __restrict acc, const float * __restrict ws,
                                     const float * __restrict bp, float xs, int n,
                                     const float * __restrict gtab, float * __restrict dst,
                                     float &mn, float &mx) {
    for (int i = 0; i < n; i += 4) {
        float v0 = (float)acc[i + 0] * (xs * ws[i + 0]) + bp[i + 0];
        float v1 = (float)acc[i + 1] * (xs * ws[i + 1]) + bp[i + 1];
        float v2 = (float)acc[i + 2] * (xs * ws[i + 2]) + bp[i + 2];
        float v3 = (float)acc[i + 3] * (xs * ws[i + 3]) + bp[i + 3];
        if (v0 <= GeluLut::XMIN) v0 = 0.0f; else if (v0 < GeluLut::XMAX) v0 = gtab[(int)((v0 - GeluLut::XMIN) * GeluLut::INV_STEP + 0.5f)];
        if (v1 <= GeluLut::XMIN) v1 = 0.0f; else if (v1 < GeluLut::XMAX) v1 = gtab[(int)((v1 - GeluLut::XMIN) * GeluLut::INV_STEP + 0.5f)];
        if (v2 <= GeluLut::XMIN) v2 = 0.0f; else if (v2 < GeluLut::XMAX) v2 = gtab[(int)((v2 - GeluLut::XMIN) * GeluLut::INV_STEP + 0.5f)];
        if (v3 <= GeluLut::XMIN) v3 = 0.0f; else if (v3 < GeluLut::XMAX) v3 = gtab[(int)((v3 - GeluLut::XMIN) * GeluLut::INV_STEP + 0.5f)];
        dst[i + 0] = v0; dst[i + 1] = v1; dst[i + 2] = v2; dst[i + 3] = v3;
        mn = std::fmin(mn, std::fmin(std::fmin(v0, v1), std::fmin(v2, v3)));
        mx = std::fmax(mx, std::fmax(std::fmax(v0, v1), std::fmax(v2, v3)));
    }
}

IRAM_ATTR void dequant_relu_minmax_n(const int32_t * __restrict acc, const float * __restrict ws,
                                     const float * __restrict bp, float xs, int n,
                                     float * __restrict dst, float &mn, float &mx) {
    for (int i = 0; i < n; i += 4) {
        float v0 = std::fmax(0.0f, (float)acc[i + 0] * (xs * ws[i + 0]) + bp[i + 0]);
        float v1 = std::fmax(0.0f, (float)acc[i + 1] * (xs * ws[i + 1]) + bp[i + 1]);
        float v2 = std::fmax(0.0f, (float)acc[i + 2] * (xs * ws[i + 2]) + bp[i + 2]);
        float v3 = std::fmax(0.0f, (float)acc[i + 3] * (xs * ws[i + 3]) + bp[i + 3]);
        dst[i + 0] = v0; dst[i + 1] = v1; dst[i + 2] = v2; dst[i + 3] = v3;
        mn = std::fmin(mn, std::fmin(std::fmin(v0, v1), std::fmin(v2, v3)));
        mx = std::fmax(mx, std::fmax(std::fmax(v0, v1), std::fmax(v2, v3)));
    }
}

IRAM_ATTR void quantize_minmax_row_s8(const float * __restrict work, int N, float mn, float inv, int8_t * __restrict oq) {
    for (int i = 0; i < N; i += 4) {
        int q0 = (int)((work[i + 0] - mn) * inv + 0.5f) - 127;
        int q1 = (int)((work[i + 1] - mn) * inv + 0.5f) - 127;
        int q2 = (int)((work[i + 2] - mn) * inv + 0.5f) - 127;
        int q3 = (int)((work[i + 3] - mn) * inv + 0.5f) - 127;
        oq[i + 0] = (int8_t)(q0 > 127 ? 127 : (q0 < -127 ? -127 : q0));
        oq[i + 1] = (int8_t)(q1 > 127 ? 127 : (q1 < -127 ? -127 : q1));
        oq[i + 2] = (int8_t)(q2 > 127 ? 127 : (q2 < -127 ? -127 : q2));
        oq[i + 3] = (int8_t)(q3 > 127 ? 127 : (q3 < -127 ? -127 : q3));
    }
}
}  // namespace

bool pie_is_enabled() { return g_pie_enabled; }
void pie_set_enabled(bool en) { g_pie_enabled = en; }

#if !(defined(ESP_PLATFORM) && CONFIG_IDF_TARGET_ESP32P4)
extern "C" void pie_gemv_s8_16(const int8_t *x_q, const int8_t *w_blk, int k_chunks16, int32_t *acc16) {
    gemv_s8_16_c(x_q, w_blk, k_chunks16, acc16);
}
extern "C" void pie_gemv_s8_16_multi(const int8_t *x_q, const int8_t *w_base, int k_chunks16, int n_blocks, int32_t *acc_out) {
    gemv_s8_16_multi_c(x_q, w_base, k_chunks16, n_blocks, acc_out);
}
extern "C" void pie_gemm_s8_16_mf(const int8_t *x_q_base, const int8_t *w_blk, int k_chunks16, int n_frames, int32_t *acc_out) {
    gemm_s8_16_mf_c(x_q_base, w_blk, k_chunks16, n_frames, acc_out);
}
extern "C" void pie_gemm_q4_grp_mf(const int8_t *x_q_base, const uint8_t *w_q4_grp, int x_stride, int g_chunks16, int n_frames, int32_t *acc_out) {
    gemm_q4_grp_mf_c(x_q_base, w_q4_grp, x_stride, g_chunks16, n_frames, acc_out);
}
extern "C" void pie_unpack_q4_to_s8(const uint8_t *src_q4, int8_t *dst_s8, int n_vecs16) {
    unpack_q4_to_s8_c(src_q4, dst_s8, n_vecs16);
}
extern "C" void pie_fft_s16_stage(int16_t *z, const int16_t *tw, int N, int len, int shift) {
    fft_s16_stage_c(z, tw, N, len, shift);
}
extern "C" int pie_fft_s16_all(int16_t *z, const int16_t *tw_q15, const int16_t *tw_q14, int N, int init_ma) {
    return fft_s16_all_c(z, tw_q15, tw_q14, N, init_ma);
}
extern "C" int pie_max_abs_s16(const int16_t *z, int n_elems) {
    return max_abs_s16_c(z, n_elems);
}
#endif

bool pie_self_test(bool verbose) {
#if !(defined(ESP_PLATFORM) && CONFIG_IDF_TARGET_ESP32P4)
    g_pie_enabled = false;
    if (verbose) std::printf("[PIE] host build: using C kernel\n");
    return false;
#else
    const int ks[] = {1, 2, 3, 4, 12, 16, 40, 64};
    alignas(16) int8_t x[1024];
    auto *w = static_cast<int8_t *>(alloc_aligned(1024 * 16, true));
    alignas(16) int32_t ref[16], got[16];
    if (!w) return false;

    uint32_t rng = 0x12345678u;
    auto next_s8 = [&]() -> int8_t {
        rng = rng * 1664525u + 1013904223u;
        int v = (int)((rng >> 24) & 0xFF) - 128;
        if (v < -127) v = -127;
        return (int8_t)v;
    };

    bool ok = true;
    for (int kc : ks) {
        int K = kc * 16;
        for (int i = 0; i < K; i++) x[i] = next_s8();
        for (int i = 0; i < K * 16; i++) w[i] = next_s8();
        gemv_s8_16_c(x, w, kc, ref);
        pie_gemv_s8_16(x, w, kc, got);
        for (int o = 0; o < 16; o++) {
            if (ref[o] != got[o]) {
                if (verbose) std::printf("[PIE] FAIL rand K=%d lane=%d ref=%ld got=%ld\n", K, o, (long)ref[o], (long)got[o]);
                ok = false;
                break;
            }
        }
        if (!ok) break;

        for (int i = 0; i < K; i++) x[i] = (i & 1) ? 127 : -127;
        for (int k = 0; k < K; k++)
            for (int o = 0; o < 16; o++)
                w[k * 16 + o] = ((o & 1) ? 1 : -1) * ((k & 1) ? 127 : -127);
        gemv_s8_16_c(x, w, kc, ref);
        pie_gemv_s8_16(x, w, kc, got);
        for (int o = 0; o < 16; o++) {
            if (ref[o] != got[o]) {
                if (verbose) std::printf("[PIE] FAIL extreme K=%d lane=%d ref=%ld got=%ld\n", K, o, (long)ref[o], (long)got[o]);
                ok = false;
                break;
            }
        }
        if (!ok) break;
    }

    // multi-block カーネルのセルフテスト (k_chunks=3, n_blocks=8 / k_chunks=12, n_blocks=4)
    if (ok) {
        auto *wm = static_cast<int8_t *>(alloc_aligned(12 * 16 * 16 * 8, true));
        alignas(16) int32_t ref_m[8 * 16], got_m[8 * 16];
        if (!wm) ok = false;
        if (ok) {
            const int pairs[][2] = {{1, 4}, {3, 8}, {12, 4}};
            for (auto &pr : pairs) {
                int kc = pr[0], nb = pr[1];
                int K = kc * 16;
                for (int i = 0; i < K; i++) x[i] = next_s8();
                for (int i = 0; i < nb * K * 16; i++) wm[i] = next_s8();
                gemv_s8_16_multi_c(x, wm, kc, nb, ref_m);
                pie_gemv_s8_16_multi(x, wm, kc, nb, got_m);
                for (int o = 0; o < nb * 16; o++) {
                    if (ref_m[o] != got_m[o]) {
                        if (verbose) std::printf("[PIE] FAIL multi K=%d nb=%d o=%d ref=%ld got=%ld\n", K, nb, o, (long)ref_m[o], (long)got_m[o]);
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
            }
            free_aligned(wm);
        }
    }

    // multi-frame カーネル (pie_gemm_s8_16_mf) のセルフテスト
    if (ok) {
        auto *xm = static_cast<int8_t *>(alloc_aligned(16 * 1024, true));
        alignas(16) int32_t ref_f[16 * 16], got_f[16 * 16];
        if (!xm) ok = false;
        if (ok) {
            const int pairs[][2] = {{1, 7}, {12, 16}, {16, 12}, {40, 8}};
            for (auto &pr : pairs) {
                int kc = pr[0], nf = pr[1];
                int K = kc * 16;
                for (int i = 0; i < nf * K; i++) xm[i] = next_s8();
                for (int i = 0; i < K * 16; i++) w[i] = next_s8();
                gemm_s8_16_mf_c(xm, w, kc, nf, ref_f);
                pie_gemm_s8_16_mf(xm, w, kc, nf, got_f);
                for (int o = 0; o < nf * 16; o++) {
                    if (ref_f[o] != got_f[o]) {
                        if (verbose) std::printf("[PIE] FAIL mf K=%d nf=%d o=%d ref=%ld got=%ld\n", K, nf, o, (long)ref_f[o], (long)got_f[o]);
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
            }
            free_aligned(xm);
        }
    }

    // Q4_1 グループマルチフレームカーネル (pie_gemm_q4_grp_mf) のセルフテスト (G=32, G=64)
    if (ok) {
        auto *xm = static_cast<int8_t *>(alloc_aligned(16 * 256, true));
        auto *wq4 = static_cast<uint8_t *>(alloc_aligned(64 * 8, true));
        alignas(16) int32_t ref_q[16 * 16], got_q[16 * 16];
        if (!xm || !wq4) {
            ok = false;
        } else {
            const int cfgs[][3] = {{2, 1, 256}, {2, 11, 192}, {4, 7, 256}, {4, 16, 256}};
            for (auto &cf : cfgs) {
                int gc = cf[0], nf = cf[1], xst = cf[2];
                for (int i = 0; i < nf * xst; i++) xm[i] = next_s8();
                for (int i = 0; i < gc * 128; i++) wq4[i] = (uint8_t)next_s8();
                gemm_q4_grp_mf_c(xm, wq4, xst, gc, nf, ref_q);
                pie_gemm_q4_grp_mf(xm, wq4, xst, gc, nf, got_q);
                for (int o = 0; o < nf * 16; o++) {
                    if (ref_q[o] != got_q[o]) {
                        if (verbose) std::printf("[PIE] FAIL q4 gc=%d nf=%d o=%d ref=%ld got=%ld\n", gc, nf, o, (long)ref_q[o], (long)got_q[o]);
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
            }
            if (verbose && ok) std::printf("[PIE] gemm_q4_grp_mf (G=32,64): max_diff=0\n");
            if (ok) {
                alignas(16) int8_t uref[1024], ugot[1024];
                unpack_q4_to_s8_c(wq4, uref, 32);
                pie_unpack_q4_to_s8(wq4, ugot, 32);
                if (std::memcmp(uref, ugot, 1024) != 0) {
                    if (verbose) std::printf("[PIE] FAIL unpack_q4_to_s8\n");
                    ok = false;
                } else if (verbose) {
                    std::printf("[PIE] unpack_q4_to_s8: max_diff=0\n");
                }
            }
        }
        free_aligned(xm);
        free_aligned(wq4);
    }

    // PIE s16 FFT ステージ + max_abs セルフテスト (shift=0, 1)
    if (ok) {
        alignas(16) int16_t z_ref[64], z_got[64], tw[32];
        for (int sh = 0; sh <= 1 && ok; sh++) {
            for (int i = 0; i < 64; i++) z_ref[i] = z_got[i] = (int16_t)((int)next_s8() * 80);
            int scale_tw = sh ? 16384 : 32767;
            for (int k = 0; k < 16; k++) {
                float ang = -6.2831853f * (float)k / 32.0f;
                tw[2 * k]     = (int16_t)std::lround(std::cos(ang) * scale_tw);
                tw[2 * k + 1] = (int16_t)std::lround(std::sin(ang) * scale_tw);
            }
            int ma_ref = max_abs_s16_c(z_ref, 64);
            int ma_got = pie_max_abs_s16(z_got, 64);
            if (ma_ref != ma_got) {
                if (verbose) std::printf("[PIE] FAIL max_abs_s16 ref=%d got=%d\n", ma_ref, ma_got);
                ok = false;
                break;
            }
            fft_s16_stage_c(z_ref, tw, 32, 16, sh);
            pie_fft_s16_stage(z_got, tw, 32, 16, sh);
            int max_diff = 0;
            for (int i = 0; i < 64; i++) {
                int d = std::abs((int)z_ref[i] - (int)z_got[i]);
                if (d > max_diff) max_diff = d;
            }
            if (verbose) std::printf("[PIE] fft_s16_stage sh=%d max_diff=%d\n", sh, max_diff);
            if (max_diff > 1) {
                if (verbose) {
                    for (int i = 0; i < 16; i++)
                        std::printf("  [%d] ref=%d got=%d\n", i, (int)z_ref[i], (int)z_got[i]);
                }
                ok = false;
            }
        }
        // pie_fft_s16_all (N=256 全ステージ融合) ビット一致検証
        if (ok) {
            constexpr int TN = 256;
            auto *zr = static_cast<int16_t *>(alloc_aligned(2 * TN * sizeof(int16_t), true));
            auto *zg = static_cast<int16_t *>(alloc_aligned(2 * TN * sizeof(int16_t), true));
            auto *tq15 = static_cast<int16_t *>(alloc_aligned((TN - 4) * 2 * sizeof(int16_t), true));
            auto *tq14 = static_cast<int16_t *>(alloc_aligned((TN - 4) * 2 * sizeof(int16_t), true));
            if (!zr || !zg || !tq15 || !tq14) {
                ok = false;
            } else {
                for (int i = 0; i < 2 * TN; i++) zr[i] = zg[i] = (int16_t)((int)next_s8() * 140);
                for (int len = 4; len < TN; len *= 2) {
                    int off = (len - 4) * 2;
                    for (int k = 0; k < len; k++) {
                        float ang = -6.283185307179586f * (float)k / (float)(len * 2);
                        tq15[off + 2 * k]     = (int16_t)std::lround(std::cos(ang) * 32767.0f);
                        tq15[off + 2 * k + 1] = (int16_t)std::lround(std::sin(ang) * 32767.0f);
                        tq14[off + 2 * k]     = (int16_t)std::lround(std::cos(ang) * 16384.0f);
                        tq14[off + 2 * k + 1] = (int16_t)std::lround(std::sin(ang) * 16384.0f);
                    }
                }
                int init_ma = max_abs_s16_c(zr, 2 * TN);
                int sh_r = fft_s16_all_c(zr, tq15, tq14, TN, init_ma);
                int sh_g = pie_fft_s16_all(zg, tq15, tq14, TN, init_ma);
                int md = 0;
                for (int i = 0; i < 2 * TN; i++) {
                    int d = std::abs((int)zr[i] - (int)zg[i]);
                    if (d > md) md = d;
                }
                if (verbose) std::printf("[PIE] fft_s16_all N=%d sh=%d/%d max_diff=%d\n", TN, sh_r, sh_g, md);
                if (sh_r != sh_g || md > 0) ok = false;
            }
            free_aligned(zr); free_aligned(zg); free_aligned(tq15); free_aligned(tq14);
        }
    }

    free_aligned(w);
    g_pie_enabled = ok;
    if (verbose) std::printf("[PIE] self-test: %s\n", ok ? "PASS (PIE enabled)" : "FAIL (fallback to C)");
    return ok;
#endif
}

// ---------------------------------------------------------------- 標準行列積（マルチフレーム L1 ブロック化 + 小 T 出力チャネル分割）
void matmul_q8_packed(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad,
                      const int8_t *w_pack, const float *w_scale, const float *w_row_sum, const float *bias,
                      int N, int N_pad, float *out, int out_stride,
                      int8_t *staging_buf, size_t staging_bytes, bool add_to_out) {
    const int k_chunks = K_pad / 16;
    const int n_blocks = N_pad / 16;
    const size_t block_bytes = (size_t)K_pad * 16;
    const bool use_pie = g_pie_enabled;
    const bool use_asym = (x_mid != nullptr && w_row_sum != nullptr);

    // 小 T (yomi / enc) では 1 コア memcpy を避け、出力チャネル方向 (N) に 2 分割して
    // 各コアが重みの半分のみを PSRAM から読み込む（PSRAM 帯域 2× 削減 + L2 競合解消）
    int max_tile_blocks = std::min(n_blocks, 64);
    bool use_staging = (staging_buf != nullptr && staging_bytes >= block_bytes && T > 48);
    if (use_staging) {
        int fit = (int)(staging_bytes / block_bytes);
        max_tile_blocks = std::min(max_tile_blocks, std::max(1, fit));
    }

    auto &ks = kernel_scratch();
    float *ws_sram = ks.ws;
    float *rs_sram = ks.rs;
    float *bp_sram = ks.bp;

    const int max_fchunk = (K_pad <= 256) ? 16 : ((K_pad <= 640) ? 12 : 8);
    const int frame_chunk = balanced_chunk(T, max_fchunk);

    for (int nb0 = 0; nb0 < n_blocks; nb0 += max_tile_blocks) {
        int nb_cnt = std::min(max_tile_blocks, n_blocks - nb0);
        int tile_o0 = nb0 * 16;
        int tile_n = std::min(nb_cnt * 16, N - tile_o0);
        const int8_t *w_base = w_pack + (size_t)nb0 * block_bytes;
        if (use_staging) {
            std::memcpy(staging_buf, w_base, (size_t)nb_cnt * block_bytes);
            w_base = staging_buf;
        }
        std::memcpy(ws_sram, w_scale + tile_o0, (size_t)tile_n * sizeof(float));
        if (use_asym) std::memcpy(rs_sram, w_row_sum + tile_o0, (size_t)tile_n * sizeof(float));
        if (bias) std::memcpy(bp_sram, bias + tile_o0, (size_t)tile_n * sizeof(float));
        else std::memset(bp_sram, 0, (size_t)tile_n * sizeof(float));

        // 小 T (yomi encoder 等): 出力チャネル方向 (N) 2 分割 + 内部 SRAM 連続バッファ出力
        constexpr int SRAM_OUT_MAX = 2048;  // 8 KB/core
        int mid_b = ((nb_cnt / 2) + 1) & ~1;
        if (mid_b >= nb_cnt) mid_b = nb_cnt / 2;
        int max_half_cols = std::max(mid_b, nb_cnt - mid_b) * 16;
        const bool use_sram_nsplit = (T <= 24 && nb_cnt >= 8 && g_num_threads > 1 && !use_staging &&
                                      T * max_half_cols <= SRAM_OUT_MAX);
        if (use_sram_nsplit) {
            auto run_n_half = [&](int b0, int b1) {
                const int o_off = b0 * 16;
                const int h_cols = std::min((b1 - b0) * 16, tile_n - o_off);
                alignas(16) float out_sram[SRAM_OUT_MAX];
                alignas(16) int32_t acc_mf[24 * 16];
                for (int bi = b0; bi < b1; bi++) {
                    const int loc_o = bi * 16;
                    const int rel_o = loc_o - o_off;
                    const int sub_n = std::min(16, h_cols - rel_o);
                    const int8_t *w_blk = w_base + (size_t)bi * block_bytes;
                    if (use_pie) pie_gemm_s8_16_mf(x_q, w_blk, k_chunks, T, acc_mf);
                    else gemm_s8_16_mf_c(x_q, w_blk, k_chunks, T, acc_mf);

                    const float *ws_p = ws_sram + loc_o;
                    const float *rs_p = rs_sram + loc_o;
                    const float *bp_p = bp_sram + loc_o;
                    for (int t = 0; t < T; t++) {
                        float *dst_s = out_sram + (size_t)t * h_cols + rel_o;
                        if (use_asym) dequant_asym_bias_n(acc_mf + (size_t)t * 16, ws_p, rs_p, bp_p, x_scale[t], x_mid[t], sub_n, dst_s);
                        else dequant_sym_bias_n(acc_mf + (size_t)t * 16, ws_p, bp_p, x_scale[t], sub_n, dst_s);
                    }
                }
                for (int t = 0; t < T; t++) {
                    const float *src_s = out_sram + (size_t)t * h_cols;
                    float *dst = out + (size_t)t * out_stride + tile_o0 + o_off;
                    if (add_to_out) {
                        int c = 0;
                        for (; c + 4 <= h_cols; c += 4) {
                            dst[c + 0] += src_s[c + 0]; dst[c + 1] += src_s[c + 1];
                            dst[c + 2] += src_s[c + 2]; dst[c + 3] += src_s[c + 3];
                        }
                        for (; c < h_cols; c++) dst[c] += src_s[c];
                    } else {
                        std::memcpy(dst, src_s, (size_t)h_cols * sizeof(float));
                    }
                }
            };
            parallel_pair([&]() { run_n_half(0, mid_b); },
                          [&]() { run_n_half(mid_b, nb_cnt); });
            continue;
        }

        // 1 フレームあたり連続複数ブロックを PSRAM バースト書込みする multi-block PIE
        const int b_l1_tile = std::max(1, std::min(16, (int)(32768 / block_bytes)));
        parallel_for_chunks(T, frame_chunk, [&](int t0, int t1) {
            const int cnt = t1 - t0;
            alignas(16) int8_t xq_batch[4096];
            alignas(16) int32_t acc_sub[16 * 16];
            const bool batch_fits = ((size_t)cnt * K_pad <= sizeof(xq_batch));
            if (batch_fits) {
                std::memcpy(xq_batch, x_q + (size_t)t0 * K_pad, (size_t)cnt * K_pad);
            }

            for (int bi0 = 0; bi0 < nb_cnt; bi0 += b_l1_tile) {
                const int b_cnt = std::min(b_l1_tile, nb_cnt - bi0);
                const int loc_o = bi0 * 16;
                const int sub_n = std::min(b_cnt * 16, tile_n - loc_o);
                const int8_t *w_sub = w_base + (size_t)bi0 * block_bytes;
                const float *ws_p = ws_sram + loc_o;
                const float *rs_p = rs_sram + loc_o;
                const float *bp_p = bp_sram + loc_o;

                for (int ti = 0; ti < cnt; ti++) {
                    const int t = t0 + ti;
                    const int8_t *xq = batch_fits ? (xq_batch + (size_t)ti * K_pad) : (x_q + (size_t)t * K_pad);
                    const float xs = x_scale[t];
                    const float xm = use_asym ? x_mid[t] : 0.0f;

                    if (use_pie) pie_gemv_s8_16_multi(xq, w_sub, k_chunks, b_cnt, acc_sub);
                    else gemv_s8_16_multi_c(xq, w_sub, k_chunks, b_cnt, acc_sub);

                    float *dst = out + (size_t)t * out_stride + tile_o0 + loc_o;
                    if (add_to_out) {
                        if (use_asym) dequant_asym_add_n(acc_sub, ws_p, rs_p, bp_p, xs, xm, sub_n, dst);
                        else dequant_sym_add_n(acc_sub, ws_p, bp_p, xs, sub_n, dst);
                    } else {
                        if (use_asym) dequant_asym_bias_n(acc_sub, ws_p, rs_p, bp_p, xs, xm, sub_n, dst);
                        else dequant_sym_bias_n(acc_sub, ws_p, bp_p, xs, sub_n, dst);
                    }
                }
            }
        });
    }
}

// ---------------------------------------------------------------- FFN 融合カーネル: MatMul + ReLU/GELU + 出力 int8 量子化
// [T, 640] / [T, 1024] の fp32 テンソルを PSRAM に一切書かず、内部 SRAM 上で活性化＋量子化して直接 int8 出力する！
void matmul_q8_fused_act_quant(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad,
                               const int8_t *w_pack, const float *w_scale, const float *w_row_sum, const float *bias,
                               int N, ActKind act,
                               int8_t *out_q, float *out_scale, float *out_mid,
                               int8_t *staging_buf, size_t staging_bytes) {
    const int k_chunks = K_pad / 16;
    const int n_blocks = N / 16;
    const size_t block_bytes = (size_t)K_pad * 16;
    const size_t total_w_bytes = (size_t)n_blocks * block_bytes;
    const bool use_pie = g_pie_enabled;
    const bool use_asym = (x_mid != nullptr && w_row_sum != nullptr);

    // yomi linear1 (K=256, N=1024, ACT_RELU): 2 タイル融合パス + マルチフレーム PIE
    const bool use_two_tile_relu = (act == ACT_RELU && !use_asym && N == 1024 && K_pad == 256);
    if (use_two_tile_relu) {
        constexpr int HALF_N = 512;
        constexpr int HALF_BLK = HALF_N / 16;  // 32 blocks = 128 KB
        const size_t half_w_bytes = (size_t)HALF_BLK * block_bytes;
        const bool use_stg = (staging_buf != nullptr && staging_bytes >= half_w_bytes && T > 48);
        auto &ks = kernel_scratch();
        float *ws_t = ks.ws;
        float *bp_t = ks.bp;
        float *tmp_half = static_cast<float *>(alloc_aligned((size_t)T * HALF_N * sizeof(float), false));
        float *mn_arr_all = static_cast<float *>(alloc_aligned((size_t)T * sizeof(float), false));
        float *mx_arr_all = static_cast<float *>(alloc_aligned((size_t)T * sizeof(float), false));
        constexpr int T0_CHUNK = 16;
        constexpr int FUSED_CHUNK = 4;
        const int eff_t0_chunk = balanced_chunk(T, T0_CHUNK);
        const int eff_fchunk = balanced_chunk(T, FUSED_CHUNK);

        // Tile 0: columns 0..511 (1 ブロック 4 KB 固定で 16 フレーム一括計算!)
        const int8_t *w0 = w_pack;
        if (use_stg) { std::memcpy(staging_buf, w0, half_w_bytes); w0 = staging_buf; }
        std::memcpy(ws_t, w_scale, HALF_N * sizeof(float));
        if (bias) std::memcpy(bp_t, bias, HALF_N * sizeof(float));
        else std::memset(bp_t, 0, HALF_N * sizeof(float));

        parallel_for_chunks(T, eff_t0_chunk, [&](int t0, int t1) {
            const int cnt = t1 - t0;
            alignas(16) int8_t xq_batch[T0_CHUNK * 256];
            alignas(16) int32_t acc_mf[T0_CHUNK * 16];
            float mn_loc[T0_CHUNK], mx_loc[T0_CHUNK];
            for (int ti = 0; ti < cnt; ti++) { mn_loc[ti] = 1e30f; mx_loc[ti] = -1e30f; }
            std::memcpy(xq_batch, x_q + (size_t)t0 * K_pad, (size_t)cnt * K_pad);

            for (int bi = 0; bi < HALF_BLK; bi++) {
                const int loc_o = bi * 16;
                const int8_t *w_blk = w0 + (size_t)bi * block_bytes;
                if (use_pie) pie_gemm_s8_16_mf(xq_batch, w_blk, k_chunks, cnt, acc_mf);
                else gemm_s8_16_mf_c(xq_batch, w_blk, k_chunks, cnt, acc_mf);
                for (int ti = 0; ti < cnt; ti++) {
                    const int t = t0 + ti;
                    dequant_relu_minmax_n(acc_mf + (size_t)ti * 16, ws_t + loc_o, bp_t + loc_o, x_scale[t], 16,
                                          tmp_half + (size_t)t * HALF_N + loc_o, mn_loc[ti], mx_loc[ti]);
                }
            }
            for (int ti = 0; ti < cnt; ti++) {
                mn_arr_all[t0 + ti] = mn_loc[ti];
                mx_arr_all[t0 + ti] = mx_loc[ti];
            }
        });

        // Tile 1: columns 512..1023 → SRAM 上で ReLU 後に全 1024 列を一括非対称 int8 量子化
        const int8_t *w1 = w_pack + half_w_bytes;
        if (use_stg) { std::memcpy(staging_buf, w1, half_w_bytes); w1 = staging_buf; }
        std::memcpy(ws_t, w_scale + HALF_N, HALF_N * sizeof(float));
        if (bias) std::memcpy(bp_t, bias + HALF_N, HALF_N * sizeof(float));
        else std::memset(bp_t, 0, HALF_N * sizeof(float));

        parallel_for_chunks(T, eff_fchunk, [&](int t0, int t1) {
            const int cnt = t1 - t0;
            alignas(16) int8_t xq_batch[FUSED_CHUNK * 256];
            alignas(16) int32_t acc_mf[FUSED_CHUNK * 16];
            alignas(16) float work_hi[FUSED_CHUNK][HALF_N];  // 8 KB
            alignas(16) int8_t oq_sram[N];                   // 1 KB
            float mn_loc[FUSED_CHUNK], mx_loc[FUSED_CHUNK];
            for (int ti = 0; ti < cnt; ti++) {
                mn_loc[ti] = mn_arr_all[t0 + ti];
                mx_loc[ti] = mx_arr_all[t0 + ti];
            }
            std::memcpy(xq_batch, x_q + (size_t)t0 * K_pad, (size_t)cnt * K_pad);

            for (int bi = 0; bi < HALF_BLK; bi++) {
                const int loc_o = bi * 16;
                const int8_t *w_blk = w1 + (size_t)bi * block_bytes;
                if (use_pie) pie_gemm_s8_16_mf(xq_batch, w_blk, k_chunks, cnt, acc_mf);
                else gemm_s8_16_mf_c(xq_batch, w_blk, k_chunks, cnt, acc_mf);
                for (int ti = 0; ti < cnt; ti++) {
                    const int t = t0 + ti;
                    dequant_relu_minmax_n(acc_mf + (size_t)ti * 16, ws_t + loc_o, bp_t + loc_o, x_scale[t], 16,
                                          work_hi[ti] + loc_o, mn_loc[ti], mx_loc[ti]);
                }
            }

            for (int ti = 0; ti < cnt; ti++) {
                const int t = t0 + ti;
                float mn = mn_loc[ti], mx = mx_loc[ti];
                float mid = 0.5f * (mn + mx);
                float half = 0.5f * (mx - mn);
                out_mid[t] = mid;
                if (half < 1e-12f) {
                    out_scale[t] = 1.0f;
                    std::memset(out_q + (size_t)t * N, 0, (size_t)N);
                } else {
                    out_scale[t] = half / 127.0f;
                    float inv = 127.0f / half;
                    quantize_minmax_row_s8(tmp_half + (size_t)t * HALF_N, HALF_N, mn, inv, oq_sram);
                    quantize_minmax_row_s8(work_hi[ti], HALF_N, mn, inv, oq_sram + HALF_N);
                    std::memcpy(out_q + (size_t)t * N, oq_sram, (size_t)N);
                }
            }
        });

        free_aligned(mx_arr_all);
        free_aligned(mn_arr_all);
        free_aligned(tmp_half);
        return;
    }

    // tts expand [640, 192] = 120 KB は省メモリモード (staging_buf==nullptr) でも L1/L2 キャッシュ経由で 1 パス完全融合！
    const bool fits_single = (N <= 640 && K_pad <= 256);
    if (!fits_single) {
        float *tmp = static_cast<float *>(alloc_aligned((size_t)T * N * sizeof(float), false));
        matmul_q8_packed(x_q, x_scale, x_mid, T, K_pad, w_pack, w_scale, w_row_sum, bias,
                         N, N, tmp, N, staging_buf, staging_bytes, false);
        const auto &glut = gelu_lut();
        parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
            for (int t = t0; t < t1; t++) {
                float *row = tmp + (size_t)t * N;
                if (act == ACT_RELU) {
                    for (int i = 0; i < N; i++) if (row[i] < 0.0f) row[i] = 0.0f;
                } else if (act == ACT_GELU) {
                    const float *gtab = glut.tab;
                    for (int i = 0; i < N; i++) {
                        float v = row[i];
                        if (v <= GeluLut::XMIN) v = 0.0f;
                        else if (v < GeluLut::XMAX) v = gtab[(int)((v - GeluLut::XMIN) * GeluLut::INV_STEP + 0.5f)];
                        row[i] = v;
                    }
                }
                out_scale[t] = quantize_row_asym_s8(row, N, N, out_q + (size_t)t * N, &out_mid[t]);
            }
        });
        free_aligned(tmp);
        return;
    }

    auto &ks = kernel_scratch();
    float *ws_sram = ks.ws;
    float *rs_sram = ks.rs;
    float *bp_sram = ks.bp;

    const bool use_stg = (staging_buf != nullptr && total_w_bytes <= staging_bytes && T > 48);
    const int8_t *w_base = w_pack;
    if (use_stg) {
        std::memcpy(staging_buf, w_pack, total_w_bytes);
        w_base = staging_buf;
    }
    std::memcpy(ws_sram, w_scale, (size_t)N * sizeof(float));
    if (use_asym) std::memcpy(rs_sram, w_row_sum, (size_t)N * sizeof(float));
    if (bias) std::memcpy(bp_sram, bias, (size_t)N * sizeof(float));
    else std::memset(bp_sram, 0, (size_t)N * sizeof(float));

    const auto &glut = gelu_lut();
    // 1 出力ブロック (3 KB) 固定マルチフレーム PIE + 4 フレーム融合計算
    constexpr int FUSED_CHUNK = 4;
    const int eff_fchunk = balanced_chunk(T, FUSED_CHUNK);
    parallel_for_chunks(T, eff_fchunk, [&](int t0, int t1) {
        const int cnt = t1 - t0;
        alignas(16) int8_t xq_batch[FUSED_CHUNK * 256];     // 1 KB
        alignas(16) int32_t acc_mf[FUSED_CHUNK * 16];       // 256 B
        alignas(16) float work_batch[FUSED_CHUNK][640];     // 10 KB
        alignas(16) int8_t oq_sram[640];                    // 0.6 KB
        float mn_arr[FUSED_CHUNK], mx_arr[FUSED_CHUNK];
        for (int ti = 0; ti < cnt; ti++) {
            mn_arr[ti] = 1e30f;
            mx_arr[ti] = -1e30f;
        }
        std::memcpy(xq_batch, x_q + (size_t)t0 * K_pad, (size_t)cnt * K_pad);

        const float *gtab = glut.tab;
        for (int bi = 0; bi < n_blocks; bi++) {
            const int loc_o = bi * 16;
            const int8_t *w_blk = w_base + (size_t)bi * block_bytes;
            const float *ws_p = ws_sram + loc_o;
            const float *rs_p = rs_sram + loc_o;
            const float *bp_p = bp_sram + loc_o;

            if (use_pie) pie_gemm_s8_16_mf(xq_batch, w_blk, k_chunks, cnt, acc_mf);
            else gemm_s8_16_mf_c(xq_batch, w_blk, k_chunks, cnt, acc_mf);

            for (int ti = 0; ti < cnt; ti++) {
                const int t = t0 + ti;
                const float xs = x_scale[t];
                const float xm = use_asym ? x_mid[t] : 0.0f;
                const int32_t *acc_p = acc_mf + (size_t)ti * 16;
                float *dst = work_batch[ti] + loc_o;
                float mn = mn_arr[ti], mx = mx_arr[ti];
                if (act == ACT_GELU && !use_asym) {
                    dequant_gelu_minmax_n(acc_p, ws_p, bp_p, xs, 16, gtab, dst, mn, mx);
                } else {
                    for (int i = 0; i < 16; i++) {
                        float v = (float)acc_p[i] * (xs * ws_p[i]) + bp_p[i];
                        if (use_asym) v += xm * rs_p[i];
                        if (act == ACT_GELU) v = glut(v);
                        else if (act == ACT_RELU) v = std::fmax(0.0f, v);
                        dst[i] = v;
                        mn = std::fmin(mn, v);
                        mx = std::fmax(mx, v);
                    }
                }
                mn_arr[ti] = mn;
                mx_arr[ti] = mx;
            }
        }

        // 各フレームを SRAM 上のまま非対称 int8 量子化して PSRAM へ一括書き出し
        for (int ti = 0; ti < cnt; ti++) {
            const int t = t0 + ti;
            float mn = mn_arr[ti], mx = mx_arr[ti];
            float mid = 0.5f * (mn + mx);
            float half = 0.5f * (mx - mn);
            out_mid[t] = mid;
            if (half < 1e-12f) {
                out_scale[t] = 1.0f;
                std::memset(out_q + (size_t)t * N, 0, (size_t)N);
            } else {
                out_scale[t] = half / 127.0f;
                float inv = 127.0f / half;
                quantize_minmax_row_s8(work_batch[ti], N, mn, inv, oq_sram);
                std::memcpy(out_q + (size_t)t * N, oq_sram, (size_t)N);
            }
        }
    });
}

// ---------------------------------------------------------------- Q4_1 グループ量子化行列積（G = 32 / 64, PIE L1 展開 + マルチフレーム内積）
namespace {
IRAM_ATTR void compute_xsum_groups(const int8_t * __restrict x_q, int T, int K_pad, int group_size,
                                   int32_t * __restrict xsum_grp) {
    const int n_groups = K_pad / group_size;
    for (int t = 0; t < T; t++) {
        const int8_t *xr = x_q + (size_t)t * K_pad;
        int32_t *dst = xsum_grp + (size_t)t * n_groups;
        for (int g = 0; g < n_groups; g++) {
            const int8_t *xg = xr + (size_t)g * group_size;
            int32_t s = 0;
            for (int j = 0; j < group_size; j += 4) {
                s += (int32_t)xg[j + 0] + (int32_t)xg[j + 1] + (int32_t)xg[j + 2] + (int32_t)xg[j + 3];
            }
            dst[g] = s;
        }
    }
}

IRAM_ATTR void q4_accum_group(const int32_t * __restrict acc_mf, const float * __restrict sc, const float * __restrict mn,
                              const int32_t * __restrict xsum_grp, int n_groups, int g, int cnt,
                              float (* __restrict sum_blk)[16]) {
    for (int ti = 0; ti < cnt; ti++) {
        const int32_t *ap = acc_mf + (size_t)ti * 16;
        const float xg = (float)xsum_grp[(size_t)ti * n_groups + g];
        float *sp = sum_blk[ti];
        for (int o = 0; o < 16; o += 4) {
            sp[o + 0] += (float)ap[o + 0] * sc[o + 0] + xg * mn[o + 0];
            sp[o + 1] += (float)ap[o + 1] * sc[o + 1] + xg * mn[o + 1];
            sp[o + 2] += (float)ap[o + 2] * sc[o + 2] + xg * mn[o + 2];
            sp[o + 3] += (float)ap[o + 3] * sc[o + 3] + xg * mn[o + 3];
        }
    }
}
}  // namespace

void matmul_q4_packed(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad, int group_size,
                      const uint8_t *w_pack, const uint16_t *w_sm_f16, const float *w_row_sum, const float *bias,
                      int N, int N_pad, float *out, int out_stride,
                      int8_t * /*staging_buf*/, size_t /*staging_bytes*/, bool add_to_out) {
    const int n_blocks = N_pad / 16;
    const int n_groups = K_pad / group_size;
    const int g_chunks = group_size / 16;
    const size_t grp_bytes = (size_t)group_size * 8;   // 16 cols * (G/2) bytes
    const size_t blk_bytes = (size_t)n_groups * grp_bytes;
    const size_t blk_sm_u16 = (size_t)n_groups * 32;   // [n_groups][2][16] fp16
    const bool use_pie = g_pie_enabled;
    const bool use_asym = (x_mid != nullptr && w_row_sum != nullptr);

    int32_t xsum_stack[1024];
    int32_t *xsum_heap = nullptr;
    int32_t *xsum_grp = xsum_stack;
    if ((size_t)T * n_groups > 1024) {
        xsum_heap = static_cast<int32_t *>(alloc_aligned((size_t)T * n_groups * sizeof(int32_t), false));
        xsum_grp = xsum_heap;
    }
    compute_xsum_groups(x_q, T, K_pad, group_size, xsum_grp);

    auto run_block_range = [&](int t0, int cnt, int b0, int b1) {
        alignas(16) int32_t acc_mf[16 * 16];
        alignas(16) float sum_blk[16][16];
        float sc[16], mn[16];
        const int8_t *xq_t0 = x_q + (size_t)t0 * K_pad;
        const int32_t *xs_t0 = xsum_grp + (size_t)t0 * n_groups;

        for (int bi = b0; bi < b1; bi++) {
            const int o0 = bi * 16;
            const int sub_n = std::min(16, N - o0);
            const uint8_t *w_blk = w_pack + (size_t)bi * blk_bytes;
            const uint16_t *sm_blk = w_sm_f16 + (size_t)bi * blk_sm_u16;
            std::memset(sum_blk, 0, (size_t)cnt * 16 * sizeof(float));

            for (int g = 0; g < n_groups; g++) {
                const uint16_t *sm_g = sm_blk + (size_t)g * 32;
                for (int o = 0; o < 16; o++) {
                    sc[o] = fp16_to_f32(sm_g[o]);
                    mn[o] = fp16_to_f32(sm_g[16 + o]);
                }
                if (use_pie) pie_gemm_q4_grp_mf(xq_t0 + (size_t)g * group_size, w_blk + (size_t)g * grp_bytes, K_pad, g_chunks, cnt, acc_mf);
                else gemm_q4_grp_mf_c(xq_t0 + (size_t)g * group_size, w_blk + (size_t)g * grp_bytes, K_pad, g_chunks, cnt, acc_mf);
                q4_accum_group(acc_mf, sc, mn, xs_t0, n_groups, g, cnt, sum_blk);
            }

            const float *rs_p = use_asym ? (w_row_sum + o0) : nullptr;
            const float *bp_p = bias ? (bias + o0) : nullptr;
            for (int ti = 0; ti < cnt; ti++) {
                const int t = t0 + ti;
                const float xs = x_scale[t];
                const float xm = use_asym ? x_mid[t] : 0.0f;
                const float *sp = sum_blk[ti];
                float *dst = out + (size_t)t * out_stride + o0;
                if (add_to_out) {
                    if (use_asym) {
                        for (int o = 0; o < sub_n; o++) dst[o] += sp[o] * xs + xm * rs_p[o] + (bp_p ? bp_p[o] : 0.0f);
                    } else {
                        for (int o = 0; o < sub_n; o++) dst[o] += sp[o] * xs + (bp_p ? bp_p[o] : 0.0f);
                    }
                } else {
                    if (use_asym) {
                        for (int o = 0; o < sub_n; o++) dst[o] = sp[o] * xs + xm * rs_p[o] + (bp_p ? bp_p[o] : 0.0f);
                    } else {
                        for (int o = 0; o < sub_n; o++) dst[o] = sp[o] * xs + (bp_p ? bp_p[o] : 0.0f);
                    }
                }
            }
        }
    };

    // 小 T (T <= 16: yomi encoder 等) は出力チャネル方向 (N) 2 分割で重み読込をさらに半減
    if (T <= 16 && n_blocks >= 8 && g_num_threads > 1) {
        int mid_b = ((n_blocks / 2) + 1) & ~1;
        if (mid_b >= n_blocks) mid_b = n_blocks / 2;
        parallel_pair([&]() { run_block_range(0, T, 0, mid_b); },
                      [&]() { run_block_range(0, T, mid_b, n_blocks); });
    } else {
        const int fchunk = balanced_chunk(T, 16);
        parallel_for_chunks(T, fchunk, [&](int t0, int t1) {
            run_block_range(t0, t1 - t0, 0, n_blocks);
        });
    }

    if (xsum_heap) free_aligned(xsum_heap);
}
void matmul_q4_fused_act_quant(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad, int group_size,
                               const uint8_t *w_pack, const uint16_t *w_sm_f16, const float *w_row_sum, const float *bias,
                               int N, ActKind act,
                               int8_t *out_q, float *out_scale, float *out_mid,
                               int8_t *staging_buf, size_t staging_bytes) {
    const int n_blocks = N / 16;
    const int n_groups = K_pad / group_size;
    const int g_chunks = group_size / 16;
    const size_t grp_bytes = (size_t)group_size * 8;
    const size_t blk_bytes = (size_t)n_groups * grp_bytes;
    const size_t blk_sm_u16 = (size_t)n_groups * 32;
    const bool use_pie = g_pie_enabled;
    const bool use_asym = (x_mid != nullptr && w_row_sum != nullptr);

    // N > 640 (yomi linear1 N=1024): 16 フレーム高償却 Q4 GEMM → 2 コア並列 ReLU/GELU + 非対称量子化
    if (N > 640) {
        float *tmp = static_cast<float *>(alloc_aligned((size_t)T * N * sizeof(float), false));
        matmul_q4_packed(x_q, x_scale, x_mid, T, K_pad, group_size, w_pack, w_sm_f16, w_row_sum, bias,
                         N, N, tmp, N, staging_buf, staging_bytes, false);
        const auto &glut = gelu_lut();
        parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
            alignas(16) int8_t oq_sram[1024];
            for (int t = t0; t < t1; t++) {
                float *row = tmp + (size_t)t * N;
                float mn = 1e30f, mx = -1e30f;
                if (act == ACT_RELU) {
                    for (int i = 0; i < N; i += 4) {
                        float v0 = std::fmax(0.0f, row[i + 0]);
                        float v1 = std::fmax(0.0f, row[i + 1]);
                        float v2 = std::fmax(0.0f, row[i + 2]);
                        float v3 = std::fmax(0.0f, row[i + 3]);
                        row[i + 0] = v0; row[i + 1] = v1; row[i + 2] = v2; row[i + 3] = v3;
                        mn = std::fmin(mn, std::fmin(std::fmin(v0, v1), std::fmin(v2, v3)));
                        mx = std::fmax(mx, std::fmax(std::fmax(v0, v1), std::fmax(v2, v3)));
                    }
                } else if (act == ACT_GELU) {
                    const float *gtab = glut.tab;
                    for (int i = 0; i < N; i++) {
                        float v = row[i];
                        if (v <= GeluLut::XMIN) v = 0.0f;
                        else if (v < GeluLut::XMAX) v = gtab[(int)((v - GeluLut::XMIN) * GeluLut::INV_STEP + 0.5f)];
                        row[i] = v;
                        mn = std::fmin(mn, v);
                        mx = std::fmax(mx, v);
                    }
                } else {
                    for (int i = 0; i < N; i++) { mn = std::fmin(mn, row[i]); mx = std::fmax(mx, row[i]); }
                }
                float mid = 0.5f * (mn + mx);
                float half = 0.5f * (mx - mn);
                out_mid[t] = mid;
                if (half < 1e-12f) {
                    out_scale[t] = 1.0f;
                    std::memset(out_q + (size_t)t * N, 0, (size_t)N);
                } else {
                    out_scale[t] = half / 127.0f;
                    quantize_minmax_row_s8(row, N, mn, 127.0f / half, oq_sram);
                    std::memcpy(out_q + (size_t)t * N, oq_sram, (size_t)N);
                }
            }
        });
        free_aligned(tmp);
        return;
    }

    // N <= 640 (tts expand N=640): 1 パス完全 SRAM 融合 (PSRAM 中間 fp32 書き出しゼロ)
    int32_t xsum_stack[1024];
    int32_t *xsum_heap = nullptr;
    int32_t *xsum_grp = xsum_stack;
    if ((size_t)T * n_groups > 1024) {
        xsum_heap = static_cast<int32_t *>(alloc_aligned((size_t)T * n_groups * sizeof(int32_t), false));
        xsum_grp = xsum_heap;
    }
    compute_xsum_groups(x_q, T, K_pad, group_size, xsum_grp);

    const auto &glut = gelu_lut();
    const float *gtab = glut.tab;
    constexpr int FUSED_CHUNK = 4;
    const int eff_fchunk = balanced_chunk(T, FUSED_CHUNK);
    parallel_for_chunks(T, eff_fchunk, [&](int t0, int t1) {
        const int cnt = t1 - t0;
        alignas(16) int32_t acc_mf[FUSED_CHUNK * 16];
        alignas(16) float sum_blk[FUSED_CHUNK][16];
        alignas(16) float work_batch[FUSED_CHUNK][640];  // 10 KB
        alignas(16) int8_t oq_sram[640];
        float sc[16], mn_g[16];
        float mn_arr[FUSED_CHUNK], mx_arr[FUSED_CHUNK];
        for (int ti = 0; ti < cnt; ti++) { mn_arr[ti] = 1e30f; mx_arr[ti] = -1e30f; }

        const int8_t *xq_t0 = x_q + (size_t)t0 * K_pad;
        const int32_t *xs_t0 = xsum_grp + (size_t)t0 * n_groups;

        for (int bi = 0; bi < n_blocks; bi++) {
            const int loc_o = bi * 16;
            const uint8_t *w_blk = w_pack + (size_t)bi * blk_bytes;
            const uint16_t *sm_blk = w_sm_f16 + (size_t)bi * blk_sm_u16;
            std::memset(sum_blk, 0, (size_t)cnt * 16 * sizeof(float));

            for (int g = 0; g < n_groups; g++) {
                const uint16_t *sm_g = sm_blk + (size_t)g * 32;
                for (int o = 0; o < 16; o++) {
                    sc[o] = fp16_to_f32(sm_g[o]);
                    mn_g[o] = fp16_to_f32(sm_g[16 + o]);
                }
                if (use_pie) pie_gemm_q4_grp_mf(xq_t0 + (size_t)g * group_size, w_blk + (size_t)g * grp_bytes, K_pad, g_chunks, cnt, acc_mf);
                else gemm_q4_grp_mf_c(xq_t0 + (size_t)g * group_size, w_blk + (size_t)g * grp_bytes, K_pad, g_chunks, cnt, acc_mf);
                q4_accum_group(acc_mf, sc, mn_g, xs_t0, n_groups, g, cnt, sum_blk);
            }

            const float *rs_p = use_asym ? (w_row_sum + loc_o) : nullptr;
            const float *bp_p = bias ? (bias + loc_o) : nullptr;
            for (int ti = 0; ti < cnt; ti++) {
                const int t = t0 + ti;
                const float xs = x_scale[t];
                const float xm = use_asym ? x_mid[t] : 0.0f;
                const float *sp = sum_blk[ti];
                float *dst = work_batch[ti] + loc_o;
                float mn = mn_arr[ti], mx = mx_arr[ti];
                for (int o = 0; o < 16; o++) {
                    float v = sp[o] * xs + (bp_p ? bp_p[o] : 0.0f);
                    if (use_asym) v += xm * rs_p[o];
                    if (act == ACT_GELU) {
                        if (v <= GeluLut::XMIN) v = 0.0f;
                        else if (v < GeluLut::XMAX) v = gtab[(int)((v - GeluLut::XMIN) * GeluLut::INV_STEP + 0.5f)];
                    } else if (act == ACT_RELU) {
                        v = std::fmax(0.0f, v);
                    }
                    dst[o] = v;
                    mn = std::fmin(mn, v);
                    mx = std::fmax(mx, v);
                }
                mn_arr[ti] = mn;
                mx_arr[ti] = mx;
            }
        }

        for (int ti = 0; ti < cnt; ti++) {
            const int t = t0 + ti;
            float mn = mn_arr[ti], mx = mx_arr[ti];
            float mid = 0.5f * (mn + mx);
            float half = 0.5f * (mx - mn);
            out_mid[t] = mid;
            if (half < 1e-12f) {
                out_scale[t] = 1.0f;
                std::memset(out_q + (size_t)t * N, 0, (size_t)N);
            } else {
                out_scale[t] = half / 127.0f;
                quantize_minmax_row_s8(work_batch[ti], N, mn, 127.0f / half, oq_sram);
                std::memcpy(out_q + (size_t)t * N, oq_sram, (size_t)N);
            }
        }
    });
    if (xsum_heap) free_aligned(xsum_heap);
}

// ---------------------------------------------------------------- Q4_1 per-row 量子化行列積（group_size == K_pad, 4.0 bit/param）
// PIE ニブル展開 (2 KB → 4 KB L1) + 既存 4.5 GMAC/s pie_gemm_s8_16_mf をそのまま活用！
namespace {
IRAM_ATTR void compute_xsum_rows(const int8_t * __restrict x_q, const float * __restrict x_scale,
                                 int T, int K_pad, float * __restrict xm_eff) {
    for (int t = 0; t < T; t++) {
        const int8_t *xr = x_q + (size_t)t * K_pad;
        int32_t s = 0;
        for (int k = 0; k < K_pad; k += 4) {
            s += (int32_t)xr[k + 0] + (int32_t)xr[k + 1] + (int32_t)xr[k + 2] + (int32_t)xr[k + 3];
        }
        xm_eff[t] = x_scale[t] * (float)s;
    }
}

IRAM_ATTR void q4_row_gemm_block(const int8_t * __restrict x_q_t0, const uint8_t * __restrict w_blk,
                                 int K_pad, int cnt, bool use_pie, int32_t * __restrict acc_out) {
    alignas(16) int8_t w_s8[4096];  // 256 * 16 B (L1 常駐)
    if (K_pad <= 256) {
        if (use_pie) {
            pie_unpack_q4_to_s8(w_blk, w_s8, K_pad / 2);
            pie_gemm_s8_16_mf(x_q_t0, w_s8, K_pad / 16, cnt, acc_out);
        } else {
            unpack_q4_to_s8_c(w_blk, w_s8, K_pad / 2);
            gemm_s8_16_mf_c(x_q_t0, w_s8, K_pad / 16, cnt, acc_out);
        }
        return;
    }
    alignas(16) int8_t xq_sub[16 * 256];
    alignas(16) int32_t acc_part[16 * 16];
    std::memset(acc_out, 0, (size_t)cnt * 16 * sizeof(int32_t));
    for (int k0 = 0; k0 < K_pad; k0 += 256) {
        const int k_len = std::min(256, K_pad - k0);
        for (int ti = 0; ti < cnt; ti++) {
            std::memcpy(xq_sub + (size_t)ti * k_len, x_q_t0 + (size_t)ti * K_pad + k0, (size_t)k_len);
        }
        if (use_pie) {
            pie_unpack_q4_to_s8(w_blk + (size_t)k0 * 8, w_s8, k_len / 2);
            pie_gemm_s8_16_mf(xq_sub, w_s8, k_len / 16, cnt, acc_part);
        } else {
            unpack_q4_to_s8_c(w_blk + (size_t)k0 * 8, w_s8, k_len / 2);
            gemm_s8_16_mf_c(xq_sub, w_s8, k_len / 16, cnt, acc_part);
        }
        for (int i = 0; i < cnt * 16; i += 4) {
            acc_out[i + 0] += acc_part[i + 0];
            acc_out[i + 1] += acc_part[i + 1];
            acc_out[i + 2] += acc_part[i + 2];
            acc_out[i + 3] += acc_part[i + 3];
        }
    }
}
}  // namespace

void matmul_q4_row_packed(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad,
                          const uint8_t *w_pack, const float *w_scale, const float *w_min, const float *w_row_sum, const float *bias,
                          int N, int N_pad, float *out, int out_stride,
                          int8_t * /*staging_buf*/, size_t /*staging_bytes*/, bool add_to_out) {
    const int n_blocks = N_pad / 16;
    const size_t blk_bytes = (size_t)K_pad * 8;
    const bool use_pie = g_pie_enabled;
    const bool use_asym = (x_mid != nullptr && w_row_sum != nullptr);

    float xm_eff_stack[512];
    float *xm_eff_heap = nullptr;
    float *xm_eff = xm_eff_stack;
    if (T > 512) {
        xm_eff_heap = static_cast<float *>(alloc_aligned((size_t)T * sizeof(float), false));
        xm_eff = xm_eff_heap;
    }
    compute_xsum_rows(x_q, x_scale, T, K_pad, xm_eff);

    auto run_range = [&](int t0, int cnt, int b0, int b1) {
        alignas(16) int32_t acc_mf[16 * 16];
        const int8_t *xq_t0 = x_q + (size_t)t0 * K_pad;
        for (int bi = b0; bi < b1; bi++) {
            const int o0 = bi * 16;
            const int sub_n = std::min(16, N - o0);
            const uint8_t *w_blk = w_pack + (size_t)bi * blk_bytes;
            q4_row_gemm_block(xq_t0, w_blk, K_pad, cnt, use_pie, acc_mf);

            const float *ws_p = w_scale + o0;
            const float *wm_p = w_min + o0;
            const float *rs_p = use_asym ? (w_row_sum + o0) : nullptr;
            const float *bp_p = bias ? (bias + o0) : nullptr;
            for (int ti = 0; ti < cnt; ti++) {
                const int t = t0 + ti;
                const float xs = x_scale[t];
                const float xme = xm_eff[t];
                const float xm = use_asym ? x_mid[t] : 0.0f;
                const int32_t *ap = acc_mf + (size_t)ti * 16;
                float *dst = out + (size_t)t * out_stride + o0;
                if (add_to_out) {
                    if (use_asym) {
                        for (int o = 0; o < sub_n; o++)
                            dst[o] += (float)ap[o] * (xs * ws_p[o]) + xme * wm_p[o] + xm * rs_p[o] + (bp_p ? bp_p[o] : 0.0f);
                    } else {
                        for (int o = 0; o < sub_n; o++)
                            dst[o] += (float)ap[o] * (xs * ws_p[o]) + xme * wm_p[o] + (bp_p ? bp_p[o] : 0.0f);
                    }
                } else {
                    if (use_asym) {
                        for (int o = 0; o < sub_n; o++)
                            dst[o] = (float)ap[o] * (xs * ws_p[o]) + xme * wm_p[o] + xm * rs_p[o] + (bp_p ? bp_p[o] : 0.0f);
                    } else {
                        for (int o = 0; o < sub_n; o++)
                            dst[o] = (float)ap[o] * (xs * ws_p[o]) + xme * wm_p[o] + (bp_p ? bp_p[o] : 0.0f);
                    }
                }
            }
        }
    };

    if (T <= 16 && n_blocks >= 8 && g_num_threads > 1) {
        int mid_b = ((n_blocks / 2) + 1) & ~1;
        if (mid_b >= n_blocks) mid_b = n_blocks / 2;
        parallel_pair([&]() { run_range(0, T, 0, mid_b); },
                      [&]() { run_range(0, T, mid_b, n_blocks); });
    } else {
        const int fchunk = balanced_chunk(T, 16);
        parallel_for_chunks(T, fchunk, [&](int t0, int t1) {
            run_range(t0, t1 - t0, 0, n_blocks);
        });
    }
    if (xm_eff_heap) free_aligned(xm_eff_heap);
}

void matmul_q4_row_fused_act_quant(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad,
                                   const uint8_t *w_pack, const float *w_scale, const float *w_min, const float *w_row_sum, const float *bias,
                                   int N, ActKind act,
                                   int8_t *out_q, float *out_scale, float *out_mid,
                                   int8_t * /*staging_buf*/, size_t /*staging_bytes*/) {
    const size_t blk_bytes = (size_t)K_pad * 8;
    const bool use_pie = g_pie_enabled;
    const bool use_asym = (x_mid != nullptr && w_row_sum != nullptr);

    float xm_eff_stack[512];
    float *xm_eff_heap = nullptr;
    float *xm_eff = xm_eff_stack;
    if (T > 512) {
        xm_eff_heap = static_cast<float *>(alloc_aligned((size_t)T * sizeof(float), false));
        xm_eff = xm_eff_heap;
    }
    compute_xsum_rows(x_q, x_scale, T, K_pad, xm_eff);

    // yomi linear1 (N=1024, K=256, ACT_RELU): 2 タイル融合 SRAM パス（PSRAM 重み 50% 削減！）
    if (act == ACT_RELU && !use_asym && N == 1024 && K_pad == 256) {
        constexpr int HALF_N = 512;
        constexpr int HALF_BLK = HALF_N / 16;
        float *tmp_half = static_cast<float *>(alloc_aligned((size_t)T * HALF_N * sizeof(float), false));
        float *mn_all = static_cast<float *>(alloc_aligned((size_t)T * sizeof(float), false));
        float *mx_all = static_cast<float *>(alloc_aligned((size_t)T * sizeof(float), false));

        // Tile 0: cols 0..511 (16 フレーム一括)
        parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
            const int cnt = t1 - t0;
            alignas(16) int32_t acc_mf[16 * 16];
            float mn_loc[16], mx_loc[16];
            for (int ti = 0; ti < cnt; ti++) { mn_loc[ti] = 1e30f; mx_loc[ti] = -1e30f; }
            const int8_t *xq_t0 = x_q + (size_t)t0 * K_pad;

            for (int bi = 0; bi < HALF_BLK; bi++) {
                const int o0 = bi * 16;
                q4_row_gemm_block(xq_t0, w_pack + (size_t)bi * blk_bytes, K_pad, cnt, use_pie, acc_mf);
                const float *ws_p = w_scale + o0;
                const float *wm_p = w_min + o0;
                const float *bp_p = bias ? (bias + o0) : nullptr;
                for (int ti = 0; ti < cnt; ti++) {
                    const int t = t0 + ti;
                    const float xs = x_scale[t], xme = xm_eff[t];
                    const int32_t *ap = acc_mf + (size_t)ti * 16;
                    float *dst = tmp_half + (size_t)t * HALF_N + o0;
                    float mn = mn_loc[ti], mx = mx_loc[ti];
                    for (int o = 0; o < 16; o += 4) {
                        float v0 = std::fmax(0.0f, (float)ap[o + 0] * (xs * ws_p[o + 0]) + xme * wm_p[o + 0] + (bp_p ? bp_p[o + 0] : 0.0f));
                        float v1 = std::fmax(0.0f, (float)ap[o + 1] * (xs * ws_p[o + 1]) + xme * wm_p[o + 1] + (bp_p ? bp_p[o + 1] : 0.0f));
                        float v2 = std::fmax(0.0f, (float)ap[o + 2] * (xs * ws_p[o + 2]) + xme * wm_p[o + 2] + (bp_p ? bp_p[o + 2] : 0.0f));
                        float v3 = std::fmax(0.0f, (float)ap[o + 3] * (xs * ws_p[o + 3]) + xme * wm_p[o + 3] + (bp_p ? bp_p[o + 3] : 0.0f));
                        dst[o + 0] = v0; dst[o + 1] = v1; dst[o + 2] = v2; dst[o + 3] = v3;
                        mn = std::fmin(mn, std::fmin(std::fmin(v0, v1), std::fmin(v2, v3)));
                        mx = std::fmax(mx, std::fmax(std::fmax(v0, v1), std::fmax(v2, v3)));
                    }
                    mn_loc[ti] = mn; mx_loc[ti] = mx;
                }
            }
            for (int ti = 0; ti < cnt; ti++) { mn_all[t0 + ti] = mn_loc[ti]; mx_all[t0 + ti] = mx_loc[ti]; }
        });

        // Tile 1: cols 512..1023 → SRAM 融合量子化
        parallel_for_chunks(T, balanced_chunk(T, 4), [&](int t0, int t1) {
            const int cnt = t1 - t0;
            alignas(16) int32_t acc_mf[4 * 16];
            alignas(16) float work_hi[4][HALF_N];  // 8 KB
            alignas(16) int8_t oq_sram[1024];
            float mn_loc[4], mx_loc[4];
            for (int ti = 0; ti < cnt; ti++) { mn_loc[ti] = mn_all[t0 + ti]; mx_loc[ti] = mx_all[t0 + ti]; }
            const int8_t *xq_t0 = x_q + (size_t)t0 * K_pad;

            for (int bi = 0; bi < HALF_BLK; bi++) {
                const int o0 = bi * 16;
                const int go = HALF_N + o0;
                q4_row_gemm_block(xq_t0, w_pack + (size_t)(HALF_BLK + bi) * blk_bytes, K_pad, cnt, use_pie, acc_mf);
                const float *ws_p = w_scale + go;
                const float *wm_p = w_min + go;
                const float *bp_p = bias ? (bias + go) : nullptr;
                for (int ti = 0; ti < cnt; ti++) {
                    const int t = t0 + ti;
                    const float xs = x_scale[t], xme = xm_eff[t];
                    const int32_t *ap = acc_mf + (size_t)ti * 16;
                    float *dst = work_hi[ti] + o0;
                    float mn = mn_loc[ti], mx = mx_loc[ti];
                    for (int o = 0; o < 16; o += 4) {
                        float v0 = std::fmax(0.0f, (float)ap[o + 0] * (xs * ws_p[o + 0]) + xme * wm_p[o + 0] + (bp_p ? bp_p[o + 0] : 0.0f));
                        float v1 = std::fmax(0.0f, (float)ap[o + 1] * (xs * ws_p[o + 1]) + xme * wm_p[o + 1] + (bp_p ? bp_p[o + 1] : 0.0f));
                        float v2 = std::fmax(0.0f, (float)ap[o + 2] * (xs * ws_p[o + 2]) + xme * wm_p[o + 2] + (bp_p ? bp_p[o + 2] : 0.0f));
                        float v3 = std::fmax(0.0f, (float)ap[o + 3] * (xs * ws_p[o + 3]) + xme * wm_p[o + 3] + (bp_p ? bp_p[o + 3] : 0.0f));
                        dst[o + 0] = v0; dst[o + 1] = v1; dst[o + 2] = v2; dst[o + 3] = v3;
                        mn = std::fmin(mn, std::fmin(std::fmin(v0, v1), std::fmin(v2, v3)));
                        mx = std::fmax(mx, std::fmax(std::fmax(v0, v1), std::fmax(v2, v3)));
                    }
                    mn_loc[ti] = mn; mx_loc[ti] = mx;
                }
            }
            for (int ti = 0; ti < cnt; ti++) {
                const int t = t0 + ti;
                float mn = mn_loc[ti], mx = mx_loc[ti];
                float mid = 0.5f * (mn + mx);
                float half = 0.5f * (mx - mn);
                out_mid[t] = mid;
                if (half < 1e-12f) {
                    out_scale[t] = 1.0f;
                    std::memset(out_q + (size_t)t * N, 0, (size_t)N);
                } else {
                    out_scale[t] = half / 127.0f;
                    float inv = 127.0f / half;
                    quantize_minmax_row_s8(tmp_half + (size_t)t * HALF_N, HALF_N, mn, inv, oq_sram);
                    quantize_minmax_row_s8(work_hi[ti], HALF_N, mn, inv, oq_sram + HALF_N);
                    std::memcpy(out_q + (size_t)t * N, oq_sram, (size_t)N);
                }
            }
        });
        free_aligned(mx_all);
        free_aligned(mn_all);
        free_aligned(tmp_half);
        if (xm_eff_heap) free_aligned(xm_eff_heap);
        return;
    }

    // 汎用フォールバック
    float *tmp = static_cast<float *>(alloc_aligned((size_t)T * N * sizeof(float), false));
    matmul_q4_row_packed(x_q, x_scale, x_mid, T, K_pad, w_pack, w_scale, w_min, w_row_sum, bias,
                         N, N, tmp, N, nullptr, 0, false);
    const auto &glut = gelu_lut();
    parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
        for (int t = t0; t < t1; t++) {
            float *row = tmp + (size_t)t * N;
            if (act == ACT_RELU) {
                for (int i = 0; i < N; i++) if (row[i] < 0.0f) row[i] = 0.0f;
            } else if (act == ACT_GELU) {
                for (int i = 0; i < N; i++) row[i] = glut(row[i]);
            }
            out_scale[t] = quantize_row_asym_s8(row, N, N, out_q + (size_t)t * N, &out_mid[t]);
        }
    });
    free_aligned(tmp);
    if (xm_eff_heap) free_aligned(xm_eff_heap);
}

}  // namespace chibi
