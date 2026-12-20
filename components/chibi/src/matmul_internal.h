// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// 内部行列積カーネル共有ヘルパー（IRAM 逆量子化・融合量子化・スタック/ヒープ兼用バッファ）
#include "chibi/fast_math.h"
#include "chibi/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef ESP_PLATFORM
#include <esp_attr.h>
#else
#ifndef IRAM_ATTR
#define IRAM_ATTR
#endif
#endif

namespace chibi {
namespace detail {

struct KernelScratch {
    alignas(16) float ws[1024];
    alignas(16) float rs[1024];
    alignas(16) float bp[1024];
};

KernelScratch &kernel_scratch();

// 2 コアで端数偏りを防ぐバランス分割チャンク長
inline int balanced_chunk(int T, int max_chunk) {
    if (get_num_threads() <= 1 || T <= 1) return max_chunk;
    int n_chunks = (T + max_chunk - 1) / max_chunk;
    if (n_chunks < 2) n_chunks = 2;
    else if (n_chunks & 1) n_chunks++;
    return std::min(max_chunk, std::max(1, (T + n_chunks - 1) / n_chunks));
}

// 小サイズはスタック、大サイズのみ PSRAM へ自動退避する RAII バッファ
template <typename T, size_t STACK_N>
struct SmallBuf {
    alignas(16) T stack[STACK_N];
    T *heap = nullptr;
    T *ptr = stack;

    explicit SmallBuf(size_t n) {
        if (n > STACK_N) {
            heap = static_cast<T *>(alloc_aligned(n * sizeof(T), false));
            ptr = heap;
        }
    }
    ~SmallBuf() {
        if (heap) free_aligned(heap);
    }
    SmallBuf(const SmallBuf &) = delete;
    SmallBuf &operator=(const SmallBuf &) = delete;
    T *data() { return ptr; }
    const T *data() const { return ptr; }
};

// 一括逆量子化カーネル（IRAM 配置・4 要素アンロール・残差加算融合版あり）
IRAM_ATTR inline void dequant_sym_bias_n(const int32_t * __restrict acc, const float * __restrict ws,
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

IRAM_ATTR inline void dequant_sym_add_n(const int32_t * __restrict acc, const float * __restrict ws,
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

IRAM_ATTR inline void dequant_asym_bias_n(const int32_t * __restrict acc, const float * __restrict ws,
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

IRAM_ATTR inline void dequant_asym_add_n(const int32_t * __restrict acc, const float * __restrict ws,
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

IRAM_ATTR inline void dequant_gelu_minmax_n(const int32_t * __restrict acc, const float * __restrict ws,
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

IRAM_ATTR inline void dequant_relu_minmax_n(const int32_t * __restrict acc, const float * __restrict ws,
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

IRAM_ATTR inline void quantize_minmax_row_s8(const float * __restrict work, int N, float mn, float inv, int8_t * __restrict oq) {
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

// 1 行（または前後 2 タイル分割）の非対称 int8 量子化＋PSRAM バースト書き出し
IRAM_ATTR inline void finalize_asym_quant_row(const float * __restrict src, int N, float mn, float mx,
                                              int8_t * __restrict oq_sram, int8_t * __restrict out_q_row,
                                              float &out_s, float &out_m) {
    float mid = 0.5f * (mn + mx);
    float half = 0.5f * (mx - mn);
    out_m = mid;
    if (half < 1e-12f) {
        out_s = 1.0f;
        std::memset(out_q_row, 0, (size_t)N);
    } else {
        out_s = half / 127.0f;
        quantize_minmax_row_s8(src, N, mn, 127.0f / half, oq_sram);
        std::memcpy(out_q_row, oq_sram, (size_t)N);
    }
}

IRAM_ATTR inline void finalize_asym_quant_split_row(const float * __restrict lo, const float * __restrict hi, int half_n,
                                                    float mn, float mx, int8_t * __restrict oq_sram,
                                                    int8_t * __restrict out_q_row, float &out_s, float &out_m) {
    const int N = half_n * 2;
    float mid = 0.5f * (mn + mx);
    float half = 0.5f * (mx - mn);
    out_m = mid;
    if (half < 1e-12f) {
        out_s = 1.0f;
        std::memset(out_q_row, 0, (size_t)N);
    } else {
        out_s = half / 127.0f;
        float inv = 127.0f / half;
        quantize_minmax_row_s8(lo, half_n, mn, inv, oq_sram);
        quantize_minmax_row_s8(hi, half_n, mn, inv, oq_sram + half_n);
        std::memcpy(out_q_row, oq_sram, (size_t)N);
    }
}

// 汎用フォールバック: fp32 出力行に活性化 (ReLU / GELU) を適用し非対称 int8 量子化
inline void apply_act_and_quant_rows(float *tmp, int T, int N, ActKind act,
                                     int8_t *out_q, float *out_scale, float *out_mid) {
    const auto &glut = gelu_lut();
    const float *gtab = glut.tab;
    parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
        alignas(16) int8_t oq_sram[1024];
        const bool use_sram = (N <= 1024);
        for (int t = t0; t < t1; t++) {
            float *row = tmp + (size_t)t * N;
            if (act == ACT_RELU) {
                for (int i = 0; i < N; i++) if (row[i] < 0.0f) row[i] = 0.0f;
            } else if (act == ACT_GELU) {
                for (int i = 0; i < N; i++) {
                    float v = row[i];
                    if (v <= GeluLut::XMIN) v = 0.0f;
                    else if (v < GeluLut::XMAX) v = gtab[(int)((v - GeluLut::XMIN) * GeluLut::INV_STEP + 0.5f)];
                    row[i] = v;
                }
            }
            if (use_sram) {
                out_scale[t] = quantize_row_asym_s8(row, N, N, oq_sram, &out_mid[t]);
                std::memcpy(out_q + (size_t)t * N, oq_sram, (size_t)N);
            } else {
                out_scale[t] = quantize_row_asym_s8(row, N, N, out_q + (size_t)t * N, &out_mid[t]);
            }
        }
    });
}

}  // namespace detail
}  // namespace chibi
