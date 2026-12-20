// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
// ランタイム基盤: アライン確保・ピークメモリ計測・2 コアスレッドプール・省メモリ LUT 再配置
#include "chibi/fast_math.h"
#include "chibi/kernels.h"
#include "matmul_internal.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <new>

#ifdef ESP_PLATFORM
#include <esp_heap_caps.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/semphr.h>
#include <freertos/task.h>
#else
#include <chrono>
#include <thread>
#include <vector>
#endif

namespace chibi {

// ---------------------------------------------------------------- メモリ管理・ピーク計測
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

// ---------------------------------------------------------------- スレッドプール・2 コア並列実行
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

// ---------------------------------------------------------------- 省メモリモード & LUT / スクラッチ動的再配置
namespace {
bool g_low_memory = false;
SinCosLut *g_sincos_lut = nullptr;
ExpClampedLut *g_exp_clamped_lut = nullptr;
ExpNegLut *g_exp_neg_lut = nullptr;
GeluLut *g_gelu_lut = nullptr;
detail::KernelScratch *g_kscratch = nullptr;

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
}  // namespace

namespace detail {
KernelScratch &kernel_scratch() {
    if (!g_kscratch) g_kscratch = alloc_obj<KernelScratch>(!g_low_memory);
    return *g_kscratch;
}
}  // namespace detail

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

    g_kscratch = alloc_obj<detail::KernelScratch>(in_sram);
    g_sincos_lut = alloc_obj<SinCosLut>(in_sram);
    g_exp_clamped_lut = alloc_obj<ExpClampedLut>(in_sram);
    g_exp_neg_lut = alloc_obj<ExpNegLut>(in_sram);
    g_gelu_lut = alloc_obj<GeluLut>(in_sram);
}

}  // namespace chibi
