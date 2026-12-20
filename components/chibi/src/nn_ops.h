// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// 内部 NN 演算プリミティブ（LayerNorm / Depthwise Conv / Linear / Embedding / RoPE）
#include "chibi/fast_math.h"
#include "chibi/kernels.h"
#include "chibi/model_format.h"
#include "matmul_internal.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

#ifdef ESP_PLATFORM
#include <esp_attr.h>
#else
#ifndef IRAM_ATTR
#define IRAM_ATTR
#endif
#endif

namespace chibi {
namespace detail {

constexpr int ROTARY = 24;
constexpr float LN_EPS = 1e-5f;

inline int align16(int n) { return (n + 15) & ~15; }

template <typename T>
struct AlignedBuf {
    T *ptr = nullptr;
    size_t count = 0;

    AlignedBuf() = default;
    explicit AlignedBuf(size_t n, bool prefer_internal = false) { reset(n, prefer_internal); }
    ~AlignedBuf() { if (ptr) free_aligned(ptr); }
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf &operator=(const AlignedBuf &) = delete;
    AlignedBuf(AlignedBuf &&o) noexcept : ptr(o.ptr), count(o.count) { o.ptr = nullptr; o.count = 0; }
    AlignedBuf &operator=(AlignedBuf &&o) noexcept {
        if (this != &o) {
            if (ptr) free_aligned(ptr);
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }
    void reset(size_t n, bool prefer_internal = false) {
        if (ptr) free_aligned(ptr);
        count = n;
        ptr = static_cast<T *>(alloc_aligned(n * sizeof(T), prefer_internal));
        if (!ptr) throw std::bad_alloc();
    }
    T *data() { return ptr; }
    const T *data() const { return ptr; }
    T &operator[](size_t i) { return ptr[i]; }
    const T &operator[](size_t i) const { return ptr[i]; }
};

struct RotaryTable {
    AlignedBuf<float> cos_tab, sin_tab;
    int len = 0;
    explicit RotaryTable(int n, float pos_scale = 1.0f, float pos_offset = 0.0f);
};

// 1 ヘッド分の RoPE を SRAM 上の tmp_f[D] に直接適用
IRAM_ATTR inline void apply_rotary_vec(float * __restrict v,
                                       const float * __restrict cp, const float * __restrict sp) {
    for (int i = 0; i < ROTARY; i++) {
        float a = v[2 * i], b = v[2 * i + 1];
        v[2 * i] = a * cp[i] - b * sp[i];
        v[2 * i + 1] = a * sp[i] + b * cp[i];
    }
}

// 隣接 2 フレーム平均の厳密 RoPE: 0.5*(R(k) + R(k+1)) * v
IRAM_ATTR inline void apply_rotary_avg_vec(float * __restrict v,
                                           const float * __restrict cp0, const float * __restrict sp0,
                                           const float * __restrict cp1, const float * __restrict sp1) {
    for (int i = 0; i < ROTARY; i++) {
        float a = v[2 * i], b = v[2 * i + 1];
        float c = 0.5f * (cp0[i] + cp1[i]);
        float s = 0.5f * (sp0[i] + sp1[i]);
        v[2 * i] = a * c - b * s;
        v[2 * i + 1] = a * s + b * c;
    }
}

void layer_norm(const float *x, float *out, int T, int C, const float *w, const float *b);
void layer_norm_quant_sym(const float *x, int T, int C, const float *w, const float *b,
                          int8_t *out_q, float *out_s);
void layer_norm_dw_conv1d_quant_sym(const float *x, int T, int C,
                                    const float *ln_w, const float *ln_b,
                                    const TensorView &dw_w, const float *dw_b,
                                    int8_t *out_q, float *out_s, int out_step = 1, int out_phase = 0,
                                    bool half_rate_dw = false);

void add_inplace(float *dst, const float *src, size_t n);
void apply_gelu_inplace(float *x, size_t n);
void embed_lookup(const TensorView &w, const int *ids, int T, float *out, bool accumulate);
void embed_add_broadcast(const TensorView &w, int id, int T, float *out);

// 量子化済み入力 X_q → TensorView (Q4_1 per-row / Q4_1 group / Q8) 統一ディスパッチ
void matmul_packed(const int8_t *x_q, const float *x_scale, const float *x_mid, int T,
                   const TensorView &w, const float *bias, float *out, int out_stride,
                   int8_t *staging, size_t staging_bytes,
                   int row_offset = 0, int row_count = -1, bool add_to_out = false);

void matmul_fused_act_quant(const int8_t *x_q, const float *x_scale, const float *x_mid, int T,
                            const TensorView &w, const float *bias, ActKind act,
                            int8_t *out_q, float *out_scale, float *out_mid,
                            int8_t *staging, size_t staging_bytes);

void linear_f32(const float *x, int T, const TensorView &w, const float *bias, float *out,
                int8_t *staging = nullptr, size_t staging_bytes = 0);
void linear_q8(const float *x, int T, const TensorView &w, const float *bias, float *out,
               int8_t *staging, size_t staging_bytes,
               int row_offset = 0, int row_count = -1, bool asym = false, bool add_to_out = false);
void conv1d_k3_q8(const float *x, int T, int in_c, const TensorView &w, const float *bias,
                  float *out, int8_t *staging, size_t staging_bytes);

std::vector<int> argmax_rows(const float *m, int T, int C);
float rise(float x);

}  // namespace detail
}  // namespace chibi
