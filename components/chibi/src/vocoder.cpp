// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
// source-filter ボコーダ（Stage 5 Wave 2 超高速版）
// - IRAM 配置ゼロコピー置換 Radix-4 / Mixed Radix-2+4 FFT（メモリコピー全廃）
// - 単精度 pulses（RV32F ソフトウェア double エミュレーション排除 + 等比漸化式 amp で fdiv/fsqrt 全廃）
// - 完全バランス 3 段並列スケジュール:
//     Step 1: Core 0 = pulses || Core 1 = random + jitter 全サブフレーム事前計算
//     Step 2: 2 コア並列 Filter<256> (breath)
//     Step 3: 2 コア並列 Filter<512> (voiced)
// - SRAM リングバッファ OLA + 定常状態 1/1.5 乗算（fdiv・memmove 排除）
#include "chibi/chibi.h"
#include "chibi/fast_math.h"
#include "chibi/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <random>

#ifdef ESP_PLATFORM
#include <esp_attr.h>
#else
#define IRAM_ATTR
#endif

namespace chibi {
namespace {

constexpr int BLOCK = 64, WAYS = 2, PAR_BATCHES = 16;  // 16 複素 FFT = 32 サブフレームを 8+8 で 2 コア並列
constexpr int MAX_VOICED_SUBS = 144;                   // 1 BLOCK(64f) あたり最大 ~132 サブフレーム
constexpr float TAU = 6.283185307179586f, LIMIT = 0.47f;
constexpr int STEPS = 1 << 24;
constexpr int PHASE_WIDTH = 5, BINS = 257;
constexpr float PHASE_START = 500.f, PHASE_FULL = 2000.f;

// Box-Muller の r(u) = sqrt(-2*log(1-u)) 高速 LUT (u in [0, 0.996), 4 KB SRAM)
struct BoxMullerRLut {
    static constexpr int N = 1024;
    static constexpr float UMAX = 0.99609375f;  // 255/256
    static constexpr float INV_STEP = (float)N / UMAX;
    float tab[N + 1];
    BoxMullerRLut() {
        for (int i = 0; i <= N; i++) {
            float u = (float)i / INV_STEP;
            tab[i] = std::sqrt(-2.0f * fast_logf(1.0f - u));
        }
    }
    inline float operator()(float u) const {
        if (u >= UMAX) return std::sqrt(-2.0f * fast_logf(1.0f - u));
        float p = u * INV_STEP;
        int idx = (int)p;
        return tab[idx] + (p - (float)idx) * (tab[idx + 1] - tab[idx]);
    }
    inline float fast(float u) const {
        if (u >= UMAX) return std::sqrt(-2.0f * fast_logf(1.0f - u));
        return tab[(int)(u * INV_STEP + 0.5f)];
    }
};
BoxMullerRLut *g_bm_r_lut = nullptr;
inline const BoxMullerRLut &bm_r_lut() {
    if (!g_bm_r_lut) {
        void *m = alloc_aligned(sizeof(BoxMullerRLut), !is_low_memory());
        g_bm_r_lut = new (m) BoxMullerRLut();
    }
    return *g_bm_r_lut;
}

// pulses 用 1 / (2 * sin(pi * u)) 逆数 LUT (u in [U_MIN, 0.5], 4 KB): 97% のサンプルで fdiv + sin を全廃
struct Inv2SinHalfLut {
    static constexpr int N = 1024;
    static constexpr float U_MIN = 1.0f / 64.0f;  // 0.015625
    static constexpr float U_SPAN = 0.5f - U_MIN;
    static constexpr float INV_STEP = (float)N / U_SPAN;
    float tab[N + 1];
    Inv2SinHalfLut() {
        for (int i = 0; i <= N; i++) {
            float u = U_MIN + (float)i / INV_STEP;
            tab[i] = 0.5f / std::sin(3.14159265358979323846f * u);
        }
    }
    inline float operator()(float u) const {
        float p = (u - U_MIN) * INV_STEP;
        int idx = (int)p;
        if (idx >= N) return tab[N];
        return tab[idx] + (p - (float)idx) * (tab[idx + 1] - tab[idx]);
    }
    inline float fast(float u) const {
        int idx = (int)((u - U_MIN) * INV_STEP + 0.5f);
        return tab[idx > N ? N : idx];
    }
};
Inv2SinHalfLut *g_inv2sin_lut = nullptr;
inline const Inv2SinHalfLut &inv2sin_lut() {
    if (!g_inv2sin_lut) {
        void *m = alloc_aligned(sizeof(Inv2SinHalfLut), !is_low_memory());
        g_inv2sin_lut = new (m) Inv2SinHalfLut();
    }
    return *g_inv2sin_lut;
}

IRAM_ATTR void box_muller(const float * __restrict u, float * __restrict out, bool fast_mode = false) {
    const auto &sc = sincos_lut();
    const auto &rl = bm_r_lut();
    if (fast_mode) {
        for (int i = 0; i < 8; i++) {
            float r = rl.fast(u[i]);
            float s, c;
            sc.sincos_fast(TAU * u[i + 8], &s, &c);
            out[i] = r * c;
            out[i + 8] = r * s;
        }
    } else {
        for (int i = 0; i < 8; i++) {
            float r = rl(u[i]);
            float s, c;
            sc.sincos(TAU * u[i + 8], &s, &c);
            out[i] = r * c;
            out[i + 8] = r * s;
        }
    }
}

class Randn {
public:
    Randn(uint32_t seed, int64_t size) : state_(seed), body_(size / 16), tail_(size % 16) {}
    IRAM_ATTR void read(float *out, int n, bool fast_mode = false) {
        while (n) {
            if (at_ == count_) refill(fast_mode);
            int m = std::min(n, count_ - at_);
            std::memcpy(out, ready_ + at_, m * sizeof(float));
            at_ += m, out += m, n -= m;
        }
    }

private:
    IRAM_ATTR void draw(float *out, bool fast_mode) {
        float u[16];
        for (int i = 0; i < 16; i++) u[i] = (state_() & 0xFFFFFF) * (1.f / (1 << 24));
        box_muller(u, out, fast_mode);
    }
    IRAM_ATTR void refill(bool fast_mode) {
        draw(ready_, fast_mode);
        at_ = 0, count_ = 16;
        if (--body_ == 0 && tail_) {
            for (int i = 0; i < tail_; i++) state_();
            draw(ready_ + tail_, fast_mode);
            count_ += tail_;
        }
    }
    std::mt19937 state_;
    int64_t body_;
    int tail_, at_ = 0, count_ = 0;
    float ready_[32];
};

// ---------------------------------------------------------------- Radix-4 / Mixed-Radix FFT (N=256, 512)
template <int N> struct Fft {
    float c[N], s[N];      // W_N^k (k = 0..N-1)
    float win[N], win2[N]; // Hann 窓・二乗窓（75% 重複用、内部 SRAM 常駐）
    float win_sqrt[N];     // sqrt-Hann 窓 sin(pi*i/N)（50% 重複 COLA 高速モード用、w^2 の和 = 1.0 厳密）
    uint16_t perm[N];      // DIT 入力順: re[i] = X[perm[i]]
    uint16_t inv_perm[N];  // 逆写像: inv_perm[perm[i]] = i
    Fft() {
        for (int i = 0; i < N; i++) {
            float sv, cv;
            fast_sincosf(TAU * (float)i / (float)N, &sv, &cv);
            c[i] = cv;
            s[i] = -sv;
            float w = 0.5f - 0.5f * cv;
            win[i] = w;
            win2[i] = w * w;
            win_sqrt[i] = fast_sinf(3.14159265358979323846f * (float)i / (float)N);
        }
        for (int i = 0; i < N; i++) {
            int n = 0;
            if constexpr (N == 512) {
                n = ((i & 1) << 8) |
                    (((i >> 1) & 3) << 6) |
                    (((i >> 3) & 3) << 4) |
                    (((i >> 5) & 3) << 2) |
                    (((i >> 7) & 3) << 0);
            } else {
                n = (((i >> 0) & 3) << 6) |
                    (((i >> 2) & 3) << 4) |
                    (((i >> 4) & 3) << 2) |
                    (((i >> 6) & 3) << 0);
            }
            perm[i] = (uint16_t)n;
            inv_perm[n] = (uint16_t)i;
        }
    }
};

Fft<256> *g_fft256 = nullptr;
Fft<512> *g_fft512 = nullptr;

template <int N> const Fft<N> &fft_table() {
    if constexpr (N == 256) {
        if (!g_fft256) {
            void *m = alloc_aligned(sizeof(Fft<256>), !is_low_memory());
            g_fft256 = new (m) Fft<256>();
        }
        return *g_fft256;
    } else {
        if (!g_fft512) {
            void *m = alloc_aligned(sizeof(Fft<512>), !is_low_memory());
            g_fft512 = new (m) Fft<512>();
        }
        return *g_fft512;
    }
}

// DIT Radix-4 + (N=512 先頭 Radix-2) バタフライ本体（入力は既に perm 順・コピーなし・IRAM 配置）
template <int N>
IRAM_ATTR void fft_butterflies(const Fft<N> &t, float * __restrict re, float * __restrict im) {
    int len = 1;
    if constexpr (N == 512) {
        for (int i = 0; i < N; i += 2) {
            float ar = re[i], ai = im[i], br = re[i + 1], bi = im[i + 1];
            re[i] = ar + br; im[i] = ai + bi;
            re[i + 1] = ar - br; im[i + 1] = ai - bi;
        }
        len = 2;
    } else {
        for (int i = 0; i < N; i += 4) {
            float r0 = re[i], i0 = im[i];
            float r1 = re[i + 1], i1 = im[i + 1];
            float r2 = re[i + 2], i2 = im[i + 2];
            float r3 = re[i + 3], i3 = im[i + 3];
            float t0r = r0 + r2, t0i = i0 + i2;
            float t1r = r0 - r2, t1i = i0 - i2;
            float t2r = r1 + r3, t2i = i1 + i3;
            float t3r = r1 - r3, t3i = i1 - i3;
            re[i]     = t0r + t2r; im[i]     = t0i + t2i;
            re[i + 1] = t1r + t3i; im[i + 1] = t1i - t3r;
            re[i + 2] = t0r - t2r; im[i + 2] = t0i - t2i;
            re[i + 3] = t1r - t3i; im[i + 3] = t1i + t3r;
        }
        len = 4;
    }

    for (; len < N; len *= 4) {
        int q = len;
        int stride = len * 4;
        int step = N / stride;
        for (int i = 0; i < N; i += stride) {
            {
                int i0 = i, i1 = i + q, i2 = i + 2 * q, i3 = i + 3 * q;
                float r0 = re[i0], a0 = im[i0];
                float r1 = re[i1], a1 = im[i1];
                float r2 = re[i2], a2 = im[i2];
                float r3 = re[i3], a3 = im[i3];
                float t0r = r0 + r2, t0i = a0 + a2;
                float t1r = r0 - r2, t1i = a0 - a2;
                float t2r = r1 + r3, t2i = a1 + a3;
                float t3r = r1 - r3, t3i = a1 - a3;
                re[i0] = t0r + t2r; im[i0] = t0i + t2i;
                re[i1] = t1r + t3i; im[i1] = t1i - t3r;
                re[i2] = t0r - t2r; im[i2] = t0i - t2i;
                re[i3] = t1r - t3i; im[i3] = t1i + t3r;
            }
            for (int k = 1; k < q; k++) {
                int k1 = k * step, k2 = k1 * 2, k3 = k1 * 3;
                float c1 = t.c[k1], s1 = t.s[k1];
                float c2 = t.c[k2], s2 = t.s[k2];
                float c3 = t.c[k3], s3 = t.s[k3];
                int i0 = i + k, i1 = i0 + q, i2 = i1 + q, i3 = i2 + q;

                float r0 = re[i0], a0 = im[i0];
                float x1r = re[i1], x1i = im[i1];
                float x2r = re[i2], x2i = im[i2];
                float x3r = re[i3], x3i = im[i3];

                float r1 = x1r * c1 - x1i * s1, a1 = x1r * s1 + x1i * c1;
                float r2 = x2r * c2 - x2i * s2, a2 = x2r * s2 + x2i * c2;
                float r3 = x3r * c3 - x3i * s3, a3 = x3r * s3 + x3i * c3;

                float t0r = r0 + r2, t0i = a0 + a2;
                float t1r = r0 - r2, t1i = a0 - a2;
                float t2r = r1 + r3, t2i = a1 + a3;
                float t3r = r1 - r3, t3i = a1 - a3;

                re[i0] = t0r + t2r; im[i0] = t0i + t2i;
                re[i1] = t1r + t3i; im[i1] = t1i - t3r;
                re[i2] = t0r - t2r; im[i2] = t0i - t2i;
                re[i3] = t1r - t3i; im[i3] = t1i + t3r;
            }
        }
    }
}

// 指定ステージ (start_len = 8 or 16) からの Radix-4 バタフライ（疎ケプストラム FFT 用・厳密等価）
template <int N>
IRAM_ATTR void fft_butterflies_from(const Fft<N> &t, float * __restrict re, float * __restrict im, int start_len) {
    for (int len = start_len; len < N; len *= 4) {
        int q = len;
        int stride = len * 4;
        int step = N / stride;
        for (int i = 0; i < N; i += stride) {
            {
                int i0 = i, i1 = i + q, i2 = i + 2 * q, i3 = i + 3 * q;
                float r0 = re[i0], a0 = im[i0];
                float r1 = re[i1], a1 = im[i1];
                float r2 = re[i2], a2 = im[i2];
                float r3 = re[i3], a3 = im[i3];
                float t0r = r0 + r2, t0i = a0 + a2;
                float t1r = r0 - r2, t1i = a0 - a2;
                float t2r = r1 + r3, t2i = a1 + a3;
                float t3r = r1 - r3, t3i = a1 - a3;
                re[i0] = t0r + t2r; im[i0] = t0i + t2i;
                re[i1] = t1r + t3i; im[i1] = t1i - t3r;
                re[i2] = t0r - t2r; im[i2] = t0i - t2i;
                re[i3] = t1r - t3i; im[i3] = t1i + t3r;
            }
            for (int k = 1; k < q; k++) {
                int k1 = k * step, k2 = k1 * 2, k3 = k1 * 3;
                float c1 = t.c[k1], s1 = t.s[k1];
                float c2 = t.c[k2], s2 = t.s[k2];
                float c3 = t.c[k3], s3 = t.s[k3];
                int i0 = i + k, i1 = i0 + q, i2 = i1 + q, i3 = i2 + q;

                float r0 = re[i0], a0 = im[i0];
                float x1r = re[i1], x1i = im[i1];
                float x2r = re[i2], x2i = im[i2];
                float x3r = re[i3], x3i = im[i3];

                float r1 = x1r * c1 - x1i * s1, a1 = x1r * s1 + x1i * c1;
                float r2 = x2r * c2 - x2i * s2, a2 = x2r * s2 + x2i * c2;
                float r3 = x3r * c3 - x3i * s3, a3 = x3r * s3 + x3i * c3;

                float t0r = r0 + r2, t0i = a0 + a2;
                float t1r = r0 - r2, t1i = a0 - a2;
                float t2r = r1 + r3, t2i = a1 + a3;
                float t3r = r1 - r3, t3i = a1 - a3;

                re[i0] = t0r + t2r; im[i0] = t0i + t2i;
                re[i1] = t1r + t3i; im[i1] = t1i - t3r;
                re[i2] = t0r - t2r; im[i2] = t0i - t2i;
                re[i3] = t1r - t3i; im[i3] = t1i + t3r;
            }
        }
    }
}

// ---------------------------------------------------------------- 単一バッチ FFT フィルタ（全 3 FFT ゼロコピー置換 + IRAM 配置）
template <int N>
IRAM_ATTR void filter_batch_one(const Fft<N> &fft,
                                const float * __restrict in, const float * __restrict cep0, const float * __restrict cep1,
                                const float * __restrict phase0, const float * __restrict phase1,
                                float * __restrict out0, float * __restrict out1) {
    constexpr int hop = N / 4;
    const auto &sc = sincos_lut();
    const auto &ex = exp_clamped_lut();
    const float *win = fft.win;
    const uint16_t *perm = fft.perm;
    const uint16_t *inv_perm = fft.inv_perm;

    float x_re[N], x_im[N], h_re[N], h_im[N];

    // 順方向 FFT 2 本分の入力を直接 perm 順でロード（置換コピー不要！）
    for (int i = 0; i < N; i++) {
        int p = perm[i];
        float w = win[p];
        x_re[i] = in[p] * w;
        x_im[i] = in[hop + p] * w;
        h_re[i] = cep0[p];
        h_im[i] = cep1[p];
    }
    fft_butterflies(fft, x_re, x_im);
    fft_butterflies(fft, h_re, h_im);

    float y_re[N], y_im[N];
    for (int k = 0; k <= N / 2; k++) {
        int m = (k == 0) ? 0 : (N - k);
        float ar = x_re[k], ai = x_im[k], br = x_re[m], bi = x_im[m];
        float cr = h_re[k], ci = h_im[k], dr = h_re[m], di = h_im[m];

        float g0 = ex(0.5f * (cr + dr));
        float g1 = ex(0.5f * (ci + di));
        float t0 = 0.5f * (ci - di) + (phase0 ? phase0[k] : 0.f);
        float t1 = 0.5f * (dr - cr) + (phase1 ? phase1[k] : 0.f);

        float r0 = 0.5f * (ar + br), i0 = 0.5f * (ai - bi);
        float r1 = 0.5f * (ai + bi), i1 = 0.5f * (br - ar);

        float s0, c0, s1, c1;
        sc.sincos(t0, &s0, &c0);
        sc.sincos(t1, &s1, &c1);
        c0 *= g0; s0 *= g0;
        c1 *= g1; s1 *= g1;

        float yr0 = r0 * c0 - i0 * s0, yi0 = r0 * s0 + i0 * c0;
        float yr1 = r1 * c1 - i1 * s1, yi1 = r1 * s1 + i1 * c1;
        if (k == 0 || k == N / 2) {
            yi0 = 0.f;
            yi1 = 0.f;
        }
        int pk = inv_perm[k];
        int pm = inv_perm[m];
        y_re[pk] = yr0 - yi1;
        y_im[pk] = -(yi0 + yr1);
        y_re[pm] = yr0 + yi1;
        y_im[pm] = -(yr1 - yi0);
    }
    fft_butterflies(fft, y_re, y_im);

    const float pos_scale = 1.0f / (float)N;
    const float neg_scale = -1.0f / (float)N;
    for (int i = 0; i < N; i += 4) {
        float w0 = win[i + 0], w1 = win[i + 1], w2 = win[i + 2], w3 = win[i + 3];
        out0[i + 0] = y_re[i + 0] * pos_scale * w0;
        out0[i + 1] = y_re[i + 1] * pos_scale * w1;
        out0[i + 2] = y_re[i + 2] * pos_scale * w2;
        out0[i + 3] = y_re[i + 3] * pos_scale * w3;
        out1[i + 0] = y_im[i + 0] * neg_scale * w0;
        out1[i + 1] = y_im[i + 1] * neg_scale * w1;
        out1[i + 2] = y_im[i + 2] * neg_scale * w2;
        out1[i + 3] = y_im[i + 3] * neg_scale * w3;
    }
}

// ---------------------------------------------------------------- 高速モード用単一バッチ FFT フィルタ
// - 50% 重複 sqrt-Hann COLA・位相ジッタなし・最近傍 LUT
// - 疎ケプストラム FFT（N=256 は len=16 から、N=512 は len=8 から開始し先頭 2 段を厳密スキップ！）
template <int N>
IRAM_ATTR void filter_batch_one_fast(const Fft<N> &fft,
                                     const float * __restrict in, const float * __restrict cep0, const float * __restrict cep1,
                                     float * __restrict out0, float * __restrict out1) {
    constexpr int hop = N / 2;
    const auto &sc = sincos_lut();
    const auto &ex = exp_clamped_lut();
    const float *win = fft.win_sqrt;
    const uint16_t *perm = fft.perm;
    const uint16_t *inv_perm = fft.inv_perm;

    float x_re[N], x_im[N], h_re[N], h_im[N];
    for (int i = 0; i < N; i++) {
        int p = perm[i];
        float w = win[p];
        x_re[i] = in[p] * w;
        x_im[i] = in[hop + p] * w;
    }
    fft_butterflies(fft, x_re, x_im);

    if constexpr (N == 256) {
        // noise ケプストラム: cep0 と cep1 は同一フレームで c[0] のみ異なる（厳密同形）場合、
        // h_im=0 の実入力 FFT 1 回から exp/sincos を半減して厳密に両サブフレームを計算可能！
        bool same_shape = (cep0[1] == cep1[1] && cep0[2] == cep1[2] && cep0[3] == cep1[3]);
        if (same_shape) {
            for (int m = 0; m < 16; m++) {
                int low4 = ((m & 3) << 2) | (m >> 2);
                float ar = cep0[low4], br = cep0[16 + low4];
                float *hr = h_re + m * 16;
                float *hi = h_im + m * 16;
                hr[0]  = ar + br; hi[0]  = 0.f;
                hr[4]  = ar;      hi[4]  = -br;
                hr[8]  = ar - br; hi[8]  = 0.f;
                hr[12] = ar;      hi[12] = br;
                for (int k = 1; k < 4; k++) {
                    float c1 = fft.c[k * 16], s1 = fft.s[k * 16];
                    float r1r = br * c1, r1i = br * s1;
                    hr[k]      = ar + r1r; hi[k]      = r1i;
                    hr[k + 4]  = ar + r1i; hi[k + 4]  = -r1r;
                    hr[k + 8]  = ar - r1r; hi[k + 8]  = -r1i;
                    hr[k + 12] = ar - r1i; hi[k + 12] = r1r;
                }
            }
            fft_butterflies_from(fft, h_re, h_im, 16);

            float exp_dg = fast_expf(cep1[0] - cep0[0]);
            float y_re[N], y_im[N];
            {
                float g0 = ex.fast(h_re[0]), g1 = g0 * exp_dg;
                int p0 = inv_perm[0];
                y_re[p0] = x_re[0] * g0;
                y_im[p0] = -(x_im[0] * g1);
            }
            {
                constexpr int H = N / 2;
                float g0 = ex.fast(h_re[H]), g1 = g0 * exp_dg;
                int pH = inv_perm[H];
                y_re[pH] = x_re[H] * g0;
                y_im[pH] = -(x_im[H] * g1);
            }
            for (int k = 1; k < N / 2; k++) {
                int m = N - k;
                float ar = x_re[k], ai = x_im[k], br = x_re[m], bi = x_im[m];
                float g0 = ex.fast(h_re[k]);
                float s0, c0;
                sc.sincos_fast(h_im[k], &s0, &c0);
                c0 *= g0; s0 *= g0;
                float c1 = c0 * exp_dg, s1 = s0 * exp_dg;

                float r0 = 0.5f * (ar + br), i0 = 0.5f * (ai - bi);
                float r1 = 0.5f * (ai + bi), i1 = 0.5f * (br - ar);

                float yr0 = r0 * c0 - i0 * s0, yi0 = r0 * s0 + i0 * c0;
                float yr1 = r1 * c1 - i1 * s1, yi1 = r1 * s1 + i1 * c1;
                int pk = inv_perm[k], pm = inv_perm[m];
                y_re[pk] = yr0 - yi1;
                y_im[pk] = -(yi0 + yr1);
                y_re[pm] = yr0 + yi1;
                y_im[pm] = -(yr1 - yi0);
            }
            fft_butterflies(fft, y_re, y_im);
            const float pos_scale = 1.0f / (float)N;
            const float neg_scale = -1.0f / (float)N;
            for (int i = 0; i < N; i += 4) {
                float w0 = win[i + 0], w1 = win[i + 1], w2 = win[i + 2], w3 = win[i + 3];
                out0[i + 0] = y_re[i + 0] * pos_scale * w0;
                out0[i + 1] = y_re[i + 1] * pos_scale * w1;
                out0[i + 2] = y_re[i + 2] * pos_scale * w2;
                out0[i + 3] = y_re[i + 3] * pos_scale * w3;
                out1[i + 0] = y_im[i + 0] * neg_scale * w0;
                out1[i + 1] = y_im[i + 1] * neg_scale * w1;
                out1[i + 2] = y_im[i + 2] * neg_scale * w2;
                out1[i + 3] = y_im[i + 3] * neg_scale * w3;
            }
            return;
        }

        // 末尾奇数フレーム用フォールバック
        for (int m = 0; m < 16; m++) {
            int low4 = ((m & 3) << 2) | (m >> 2);
            float ar = cep0[low4], ai = cep1[low4];
            float br = cep0[16 + low4], bi = cep1[16 + low4];
            float *hr = h_re + m * 16;
            float *hi = h_im + m * 16;
            hr[0]  = ar + br; hi[0]  = ai + bi;
            hr[4]  = ar + bi; hi[4]  = ai - br;
            hr[8]  = ar - br; hi[8]  = ai - bi;
            hr[12] = ar - bi; hi[12] = ai + br;
            for (int k = 1; k < 4; k++) {
                float c1 = fft.c[k * 16], s1 = fft.s[k * 16];
                float r1r = br * c1 - bi * s1;
                float r1i = br * s1 + bi * c1;
                hr[k]      = ar + r1r; hi[k]      = ai + r1i;
                hr[k + 4]  = ar + r1i; hi[k + 4]  = ai - r1r;
                hr[k + 8]  = ar - r1r; hi[k + 8]  = ai - r1i;
                hr[k + 12] = ar - r1i; hi[k + 12] = ai + r1r;
            }
        }
        fft_butterflies_from(fft, h_re, h_im, 16);
    } else {
        // harmonic ケプストラムは p ∈ [0, 79] (CAUSAL=80) ∪ [496, 511] (ANTI=16) のみ非ゼロ → 先頭 2 段を厳密スキップ！
        constexpr float SQRT1_2 = 0.7071067811865476f;
        for (int m = 0; m < 64; m++) {
            int low6 = ((m & 3) << 4) | (((m >> 2) & 3) << 2) | (m >> 4);
            float *hr = h_re + m * 8;
            float *hi = h_im + m * 8;
            float ar = cep0[low6], ai = cep1[low6];
            if (low6 < CAUSAL - 64) {
                float cr = cep0[64 + low6], ci = cep1[64 + low6];
                float r1r = (cr + ci) * SQRT1_2;
                float r1i = (ci - cr) * SQRT1_2;
                hr[0] = ar + cr;  hi[0] = ai + ci;
                hr[1] = ar + r1r; hi[1] = ai + r1i;
                hr[2] = ar + ci;  hi[2] = ai - cr;
                hr[3] = ar + r1i; hi[3] = ai - r1r;
                hr[4] = ar - cr;  hi[4] = ai - ci;
                hr[5] = ar - r1r; hi[5] = ai - r1i;
                hr[6] = ar - ci;  hi[6] = ai + cr;
                hr[7] = ar - r1i; hi[7] = ai + r1r;
            } else if (low6 >= 64 - ANTI) {
                int p = 448 + low6;
                float br = cep0[p], bi = cep1[p];
                float r3r = (br - bi) * SQRT1_2;
                float r3i = (br + bi) * SQRT1_2;
                hr[0] = ar + br;  hi[0] = ai + bi;
                hr[1] = ar + r3r; hi[1] = ai + r3i;
                hr[2] = ar - bi;  hi[2] = ai + br;
                hr[3] = ar - r3i; hi[3] = ai + r3r;
                hr[4] = ar - br;  hi[4] = ai - bi;
                hr[5] = ar - r3r; hi[5] = ai - r3i;
                hr[6] = ar + bi;  hi[6] = ai - br;
                hr[7] = ar + r3i; hi[7] = ai - r3r;
            } else {
                hr[0] = ar; hr[1] = ar; hr[2] = ar; hr[3] = ar;
                hr[4] = ar; hr[5] = ar; hr[6] = ar; hr[7] = ar;
                hi[0] = ai; hi[1] = ai; hi[2] = ai; hi[3] = ai;
                hi[4] = ai; hi[5] = ai; hi[6] = ai; hi[7] = ai;
            }
        }
        fft_butterflies_from(fft, h_re, h_im, 8);
    }

    float y_re[N], y_im[N];
    // k = 0 (DC) と k = N/2 (Nyquist) は実数のみなのでループ外で処理
    {
        float g0 = ex.fast(h_re[0]), g1 = ex.fast(h_im[0]);
        int p0 = inv_perm[0];
        y_re[p0] = x_re[0] * g0;
        y_im[p0] = -(x_im[0] * g1);
    }
    {
        constexpr int H = N / 2;
        float g0 = ex.fast(h_re[H]), g1 = ex.fast(h_im[H]);
        int pH = inv_perm[H];
        y_re[pH] = x_re[H] * g0;
        y_im[pH] = -(x_im[H] * g1);
    }
    for (int k = 1; k < N / 2; k++) {
        int m = N - k;
        float ar = x_re[k], ai = x_im[k], br = x_re[m], bi = x_im[m];
        float cr = h_re[k], ci = h_im[k], dr = h_re[m], di = h_im[m];

        float g0 = ex.fast(0.5f * (cr + dr));
        float g1 = ex.fast(0.5f * (ci + di));
        float t0 = 0.5f * (ci - di);
        float t1 = 0.5f * (dr - cr);

        float r0 = 0.5f * (ar + br), i0 = 0.5f * (ai - bi);
        float r1 = 0.5f * (ai + bi), i1 = 0.5f * (br - ar);

        float s0, c0, s1, c1;
        sc.sincos_fast(t0, &s0, &c0);
        sc.sincos_fast(t1, &s1, &c1);
        c0 *= g0; s0 *= g0;
        c1 *= g1; s1 *= g1;

        float yr0 = r0 * c0 - i0 * s0, yi0 = r0 * s0 + i0 * c0;
        float yr1 = r1 * c1 - i1 * s1, yi1 = r1 * s1 + i1 * c1;
        int pk = inv_perm[k];
        int pm = inv_perm[m];
        y_re[pk] = yr0 - yi1;
        y_im[pk] = -(yi0 + yr1);
        y_re[pm] = yr0 + yi1;
        y_im[pm] = -(yr1 - yi0);
    }
    fft_butterflies(fft, y_re, y_im);

    const float pos_scale = 1.0f / (float)N;
    const float neg_scale = -1.0f / (float)N;
    for (int i = 0; i < N; i += 4) {
        float w0 = win[i + 0], w1 = win[i + 1], w2 = win[i + 2], w3 = win[i + 3];
        out0[i + 0] = y_re[i + 0] * pos_scale * w0;
        out0[i + 1] = y_re[i + 1] * pos_scale * w1;
        out0[i + 2] = y_re[i + 2] * pos_scale * w2;
        out0[i + 3] = y_re[i + 3] * pos_scale * w3;
        out1[i + 0] = y_im[i + 0] * neg_scale * w0;
        out1[i + 1] = y_im[i + 1] * neg_scale * w1;
        out1[i + 2] = y_im[i + 2] * neg_scale * w2;
        out1[i + 3] = y_im[i + 3] * neg_scale * w3;
    }
}

// 50% 重複 sqrt-Hann COLA 用 OLA（重み和 = 1.0 厳密なので除算ゼロ！）
template <int N>
IRAM_ATTR int ola_group_fast_sram(const float (* __restrict out_par)[N], int g_subs,
                                  float * __restrict tail_psram,
                                  int &skip, int64_t &left, float * __restrict out) {
    constexpr int hop = N / 2;
    float tail[hop];
    std::memcpy(tail, tail_psram, hop * sizeof(float));
    int made = 0;
    for (int j = 0; j < g_subs; j++) {
        const float *y = out_par[j];
        if (skip) {
            skip -= hop;
        } else if (left > 0) {
            int n_out = (int)std::min<int64_t>(hop, left);
            int i = 0;
            for (; i + 4 <= n_out; i += 4) {
                out[made + i + 0] = tail[i + 0] + y[i + 0];
                out[made + i + 1] = tail[i + 1] + y[i + 1];
                out[made + i + 2] = tail[i + 2] + y[i + 2];
                out[made + i + 3] = tail[i + 3] + y[i + 3];
            }
            for (; i < n_out; i++) out[made + i] = tail[i] + y[i];
            made += n_out;
            left -= n_out;
        }
        std::memcpy(tail, y + hop, hop * sizeof(float));
    }
    std::memcpy(tail_psram, tail, hop * sizeof(float));
    return made;
}

// SRAM リングバッファ OLA（memmove ゼロ・定常状態 fdiv ゼロ・IRAM 配置）
template <int N>
IRAM_ATTR int ola_group_sram(const float * __restrict win2,
                             const float (* __restrict out_par)[N], int g_subs,
                             float * __restrict sum_psram, float * __restrict weight_psram,
                             int &skip, int64_t &left, int64_t sub_base,
                             float * __restrict out) {
    constexpr int hop = N / 4;
    constexpr int MASK = N - 1;
    constexpr float INV_STEADY_W = 2.0f / 3.0f;  // 75% 重ね Hann 二乗窓の厳密和 = 1.5

    float s_loc[N], w_loc[N];
    std::memcpy(s_loc, sum_psram, N * sizeof(float));
    std::memcpy(w_loc, weight_psram, N * sizeof(float));

    int pos = 0;
    int made = 0;
    for (int j = 0; j < g_subs; j++) {
        const float *y = out_par[j];
        int first = N - pos;
        for (int i = 0; i < first; i++) {
            s_loc[pos + i] += y[i];
            w_loc[pos + i] += win2[i];
        }
        for (int i = first; i < N; i++) {
            s_loc[i - first] += y[i];
            w_loc[i - first] += win2[i];
        }

        if (skip) {
            skip -= hop;
        } else if (left > 0) {
            int n_out = (int)std::min<int64_t>(hop, left);
            bool steady = (sub_base + j >= 3) && (left > N);
            if (steady) {
                for (int i = 0; i < n_out; i++) out[made++] = s_loc[pos + i] * INV_STEADY_W;
            } else {
                for (int i = 0; i < n_out; i++) out[made++] = s_loc[pos + i] / w_loc[pos + i];
            }
            left -= n_out;
        }

        std::memset(s_loc + pos, 0, hop * sizeof(float));
        std::memset(w_loc + pos, 0, hop * sizeof(float));
        pos = (pos + hop) & MASK;
    }

    // リングバッファを線形配列へ戻して PSRAM に保存（1 グループに 1 回だけ）
    int first = N - pos;
    std::memcpy(sum_psram, s_loc + pos, first * sizeof(float));
    std::memcpy(weight_psram, w_loc + pos, first * sizeof(float));
    if (pos > 0) {
        std::memcpy(sum_psram + first, s_loc, pos * sizeof(float));
        std::memcpy(weight_psram + first, w_loc, pos * sizeof(float));
    }
    return made;
}

template <int N> struct Filter {
    const Fft<N> &fft;
    float source[N + BLOCK * HOP + N], sum[N] = {}, weight[N] = {};
    float cep_par[PAR_BATCHES * 2][N];
    float out_par[PAR_BATCHES * 2][N];
    float padded[N + WAYS * (N / 4)];
    int held = N / 2, skip = N / 2;
    int64_t left, at = 0;

    explicit Filter(int64_t samples) : fft(fft_table<N>()), left(samples) {
        std::fill(source, source + held, 0.f);
    }

    template <class FillRange>
    int push(const float *in, int n, bool end, float *out, bool use_parallel, FillRange fill_range) {
        constexpr int hop = N / 4;
        std::memcpy(source + held, in, n * sizeof(float));
        held += n;
        if (end) std::fill(source + held, source + held + N, 0.f), held += N;
        int count = std::max((held - N) / hop + 1, 0), made = 0;

        constexpr int GROUP_SUB = PAR_BATCHES * 2;  // 32 サブフレームずつ処理
        for (int g = 0; g < count; g += GROUP_SUB) {
            int g_end = std::min(g + GROUP_SUB, count);
            int g_subs = g_end - g;
            int n_batches = (g_subs + 1) / 2;

            const float (*phases)[BINS] = fill_range(at + g, at + g_end, g, cep_par);

            // 末尾の奇数バッチのみ padded を事前構築（スタック節約）
            bool has_odd_tail = (g_subs & 1) != 0;
            if (has_odd_tail) {
                int last_a = g + (n_batches - 1) * 2;
                int have = std::min(held - last_a * hop, N + WAYS * hop);
                std::memcpy(padded, source + last_a * hop, have * sizeof(float));
                std::fill(padded + have, padded + N + WAYS * hop, 0.f);
            }

            auto run_batches = [&](int b0, int b1) {
                for (int bi = b0; bi < b1; bi++) {
                    int a = g + bi * 2;
                    bool is_odd_last = has_odd_tail && (bi == n_batches - 1);
                    const float *from = is_odd_last ? padded : (source + a * hop);
                    const float *p0 = phases ? phases[bi * 2] : nullptr;
                    const float *p1 = (phases && bi * 2 + 1 < g_subs) ? phases[bi * 2 + 1] : nullptr;
                    filter_batch_one(fft, from,
                                     cep_par[bi * 2], cep_par[bi * 2 + 1],
                                     p0, p1,
                                     out_par[bi * 2], out_par[bi * 2 + 1]);
                }
            };

            if (use_parallel && n_batches >= 2) {
                int mid = n_batches / 2;
                parallel_pair([&]() { run_batches(0, mid); },
                              [&]() { run_batches(mid, n_batches); });
            } else {
                run_batches(0, n_batches);
            }

            made += ola_group_sram<N>(fft.win2, out_par, g_subs, sum, weight, skip, left, at + g, out + made);
        }
        at += count;
        held -= count * hop;
        std::memmove(source, source + count * hop, held * sizeof(float));
        return made;
    }

    template <class FillRange>
    int push_fast(const float *in, int n, bool end, float *out, bool use_parallel, FillRange fill_range) {
        constexpr int hop = N / 2;
        std::memcpy(source + held, in, n * sizeof(float));
        held += n;
        if (end) std::fill(source + held, source + held + N, 0.f), held += N;
        int count = std::max((held - N) / hop + 1, 0), made = 0;

        constexpr int GROUP_SUB = PAR_BATCHES * 2;
        for (int g = 0; g < count; g += GROUP_SUB) {
            int g_end = std::min(g + GROUP_SUB, count);
            int g_subs = g_end - g;
            int n_batches = (g_subs + 1) / 2;

            fill_range(at + g, at + g_end, g, cep_par);

            bool has_odd_tail = (g_subs & 1) != 0;
            if (has_odd_tail) {
                int last_a = g + (n_batches - 1) * 2;
                int have = std::min(held - last_a * hop, N + hop);
                std::memcpy(padded, source + last_a * hop, have * sizeof(float));
                std::fill(padded + have, padded + N + hop, 0.f);
            }

            auto run_batches = [&](int b0, int b1) {
                for (int bi = b0; bi < b1; bi++) {
                    int a = g + bi * 2;
                    bool is_odd_last = has_odd_tail && (bi == n_batches - 1);
                    const float *from = is_odd_last ? padded : (source + a * hop);
                    filter_batch_one_fast(fft, from,
                                          cep_par[bi * 2], cep_par[bi * 2 + 1],
                                          out_par[bi * 2], out_par[bi * 2 + 1]);
                }
            };

            if (use_parallel && n_batches >= 2) {
                int mid = n_batches / 2;
                parallel_pair([&]() { run_batches(0, mid); },
                              [&]() { run_batches(mid, n_batches); });
            } else {
                run_batches(0, n_batches);
            }

            made += ola_group_fast_sram<N>(out_par, g_subs, sum, skip, left, out + made);
        }
        at += count;
        held -= count * hop;
        std::memmove(source, source + count * hop, held * sizeof(float));
        return made;
    }
};

inline float lifter(int i) { return i ? 1.f / (1.f + i / 4.f) : 2.f; }

// 単精度パルス列生成（IRAM 配置・double 排除・等比漸化式 amp & harmonics でサンプル毎 fdiv/fsqrt 全廃）
// 閉形式の等比和で pulses のフレーム間位相オフセットを O(frames) 事前計算（2 コア並列分割用）
IRAM_ATTR int64_t advance_pulses_phase(const float * __restrict f0, float following, int frames, int64_t phase) {
    constexpr float INV_RATE = 1.0f / (float)RATE;
    for (int t = 0; t < frames; t++) {
        float f_a = std::max(f0[t], 1.f);
        float f_b = std::max(t + 1 < frames ? f0[t + 1] : following, 1.f);
        float ratio = fast_expf((fast_logf(f_b) - fast_logf(f_a)) * (1.0f / (float)HOP));
        float sum;
        if (std::fabs(ratio - 1.0f) < 1e-5f) {
            sum = (float)HOP * f_a * INV_RATE;
        } else {
            sum = (f_b - f_a) / ((float)RATE * (ratio - 1.0f));
        }
        float frac_last = sum - (float)(int)sum;
        phase = (phase + (int64_t)fast_round_i(frac_last * (float)STEPS)) % STEPS;
    }
    return phase;
}

IRAM_ATTR void pulses(const float * __restrict f0, float following, int frames, int64_t &phase,
                      float * __restrict out, bool fast_mode = false) {
    const auto &sc = sincos_lut();
    const auto &idl = inv2sin_lut();
    constexpr float INV_RATE = 1.0f / (float)RATE;
    constexpr float LIM_RATE = LIMIT * (float)RATE;
    constexpr float AMP_COEF = 2.0f / LIM_RATE;

    for (int t = 0; t < frames; t++, out += HOP) {
        float f_a = std::max(f0[t], 1.f);
        float f_b = std::max(t + 1 < frames ? f0[t + 1] : following, 1.f);
        float ratio = fast_expf((fast_logf(f_b) - fast_logf(f_a)) * (1.0f / (float)HOP));
        float inv_ratio = 1.0f / ratio;
        float sqrt_ratio = std::sqrt(ratio);
        float start = phase / (float)STEPS;

        float f = f_a;
        float harmonics = LIM_RATE / f_a;
        float amp = std::sqrt(f_a * AMP_COEF);
        float sum = 0.0f;
        if (fast_mode) {
            for (int i = 0; i < HOP; i++) {
                sum += f * INV_RATE;
                float c = sum + start;
                float frac = c - (float)(int)c;
                float theta = TAU * frac;
                float whole = (float)(int)harmonics;
                float u = (frac <= 0.5f) ? frac : (1.0f - frac);

                float core;
                if (u >= Inv2SinHalfLut::U_MIN) {
                    core = sc.sin_pos_fast((whole + 0.5f) * theta) * idl.fast(u) - 0.5f;
                } else {
                    float d = 2.0f * sc.sin_pos_fast(theta * 0.5f);
                    core = (std::fabs(d) < 1e-6f) ? whole : (sc.sin_pos_fast((whole + 0.5f) * theta) / d - 0.5f);
                }
                float top = (harmonics - whole) * sc.cos_pos_fast((whole + 1.0f) * theta);
                out[i] = (core + top) * amp;

                f *= ratio;
                harmonics *= inv_ratio;
                amp *= sqrt_ratio;
            }
        } else {
            for (int i = 0; i < HOP; i++) {
                sum += f * INV_RATE;
                float c = sum + start;
                float frac = c - (float)(int)c;
                float theta = TAU * frac;
                float whole = (float)(int)harmonics;
                float u = (frac <= 0.5f) ? frac : (1.0f - frac);

                float core;
                if (u >= Inv2SinHalfLut::U_MIN) {
                    core = sc.sin_pos((whole + 0.5f) * theta) * idl(u) - 0.5f;
                } else {
                    float d = 2.0f * sc.sin_pos(theta * 0.5f);
                    core = (std::fabs(d) < 1e-6f) ? whole : (sc.sin_pos((whole + 0.5f) * theta) / d - 0.5f);
                }
                float top = (harmonics - whole) * sc.cos_pos((whole + 1.0f) * theta);
                out[i] = (core + top) * amp;

                f *= ratio;
                harmonics *= inv_ratio;
                amp *= sqrt_ratio;
            }
        }
        float frac_last = sum - (float)(int)sum;
        phase = (phase + (int64_t)fast_round_i(frac_last * (float)STEPS)) % STEPS;
    }
}

struct Vocoder {
    const float *harmonic, *noise;
    int frames;
    Filter<512> voiced;
    Filter<256> breath;
    Randn random, jitter;
    float depth, kernel[PHASE_WIDTH], ramp[BINS];
    float white[PHASE_WIDTH - 1 + MAX_VOICED_SUBS][BINS];
    float phase_block[MAX_VOICED_SUBS][BINS];
    float source_v[BLOCK * HOP], source_n[BLOCK * HOP];
    float ready[2][(BLOCK + 4) * HOP];
    float out_buf[(BLOCK + 4) * HOP];
    int64_t cycle = 0;

    Vocoder(const float *h, const float *n, int frames, uint32_t seed, float depth)
        : harmonic(h), noise(n), frames(frames), voiced((int64_t)frames * HOP), breath((int64_t)frames * HOP),
          random(seed, (int64_t)frames * HOP),
          jitter(seed + 104729, (int64_t)(2 * frames + 3 + PHASE_WIDTH - 1) * BINS), depth(depth) {
        (void)sincos_lut();
        (void)exp_clamped_lut();
        float norm = 0.0f;
        for (int i = 0; i < PHASE_WIDTH; i++) {
            kernel[i] = 0.5f - 0.5f * fast_cosf(TAU * (float)(i + 1) / (float)(PHASE_WIDTH + 2));
            norm += kernel[i] * kernel[i];
        }
        float inv_norm = 1.0f / std::sqrt(norm);
        for (float &k : kernel) k *= inv_norm;
        for (int i = 0; i < BINS; i++) {
            ramp[i] = depth * std::min(std::max((i * (RATE / 512.f) - PHASE_START) / (PHASE_FULL - PHASE_START), 0.f), 1.f);
        }
        if (depth > 0) jitter.read(white[0], (PHASE_WIDTH - 1) * BINS);
    }

    // Core 1 で pulses と完全に並列実行する位相ジッタ事前計算
    void precompute_jitter(int count) {
        if (depth <= 0 || count <= 0) return;
        jitter.read(white[PHASE_WIDTH - 1], count * BINS);
        const float k0 = kernel[0], k1 = kernel[1], k2 = kernel[2], k3 = kernel[3], k4 = kernel[4];
        for (int j = 0; j < count; j++) {
            const float *w0 = white[j + 0], *w1 = white[j + 1], *w2 = white[j + 2], *w3 = white[j + 3], *w4 = white[j + 4];
            float *ph = phase_block[j];
            for (int i = 0; i < BINS; i++) {
                ph[i] = (k0 * w0[i] + k1 * w1[i] + k2 * w2[i] + k3 * w3[i] + k4 * w4[i]) * ramp[i];
            }
        }
        std::memmove(white[0], white[count], (PHASE_WIDTH - 1) * BINS * sizeof(float));
    }

    const float (*harmonic_filter(int64_t a, int64_t b, int g_rel, float (*cep)[512]))[BINS] {
        int n = (int)(b - a);
        for (int j = 0; j < n; j++) {
            int sub = (int)std::min<int64_t>(a + j, 2 * frames - 1), next = std::min((sub + 1) / 2, frames - 1);
            const float *p = harmonic + (size_t)(sub / 2) * HARMONIC;
            const float *q = harmonic + (size_t)next * HARMONIC;
            float *c = cep[j];
            std::memset(c, 0, 512 * sizeof(float));
            for (int i = 0; i < CAUSAL; i++) c[i] = 0.5f * (p[i] + q[i]) * lifter(i);
            for (int i = 1; i <= ANTI; i++) c[512 - i] = 0.5f * (p[CAUSAL + i - 1] + q[CAUSAL + i - 1]) * lifter(i);
            c[0] += p[CAUSAL + ANTI + sub % 2];
        }
        if (n & 1) std::memset(cep[n], 0, 512 * sizeof(float));
        return (depth > 0) ? &phase_block[g_rel] : nullptr;
    }

    const float (*noise_filter(int64_t a, int64_t b, int /*g_rel*/, float (*cep)[256]))[BINS] {
        int n = (int)(b - a);
        for (int j = 0; j < n; j++) {
            int sub = (int)std::min<int64_t>(a + j, 4 * frames - 1);
            const float *p = noise + (size_t)(sub / 4) * NOISE;
            float *c = cep[j];
            std::memset(c, 0, 256 * sizeof(float));
            for (int i = 0; i < NOISE_CEP; i++) c[i] = p[i] * lifter(i);
            c[0] += p[NOISE_CEP + sub % 4];
        }
        if (n & 1) std::memset(cep[n], 0, 256 * sizeof(float));
        return nullptr;
    }

    const float (*harmonic_filter_fast(int64_t a, int64_t b, int /*g_rel*/, float (*cep)[512]))[BINS] {
        int n = (int)(b - a);
        for (int j = 0; j < n; j++) {
            int f = (int)std::min<int64_t>(a + j, frames - 1);
            const float *p = harmonic + (size_t)f * HARMONIC;
            float *c = cep[j];
            for (int i = 0; i < CAUSAL; i++) c[i] = p[i] * lifter(i);
            for (int i = 1; i <= ANTI; i++) c[512 - i] = p[CAUSAL + i - 1] * lifter(i);
            c[0] += 0.5f * (p[CAUSAL + ANTI] + p[CAUSAL + ANTI + 1]);
        }
        if (n & 1) {
            float *c = cep[n];
            for (int i = 0; i < CAUSAL; i++) c[i] = 0.f;
            for (int i = 1; i <= ANTI; i++) c[512 - i] = 0.f;
        }
        return nullptr;
    }

    const float (*noise_filter_fast(int64_t a, int64_t b, int /*g_rel*/, float (*cep)[256]))[BINS] {
        int n = (int)(b - a);
        for (int j = 0; j < n; j++) {
            int sub = (int)std::min<int64_t>(a + j, 2 * frames - 1);
            const float *p = noise + (size_t)(sub / 2) * NOISE;
            float *c = cep[j];
            for (int i = 0; i < NOISE_CEP; i++) c[i] = p[i] * lifter(i);
            int gi = (sub & 1) * 2;
            c[0] += 0.5f * (p[NOISE_CEP + gi] + p[NOISE_CEP + gi + 1]);
        }
        if (n & 1) {
            float *c = cep[n];
            for (int i = 0; i < NOISE_CEP; i++) c[i] = 0.f;
        }
        return nullptr;
    }

    void run(const float *f0, const Sink &sink, bool fast_mode) {
        int held[2] = {};
        for (int a = 0; a < frames; a += BLOCK) {
            int b = std::min(a + BLOCK, frames), n = (b - a) * HOP;
            bool is_end = (b == frames);
            int v_held_after = voiced.held + n + (is_end ? 512 : 0);
            int v_count = std::max((v_held_after - 512) / 128 + 1, 0);

            // Step 1: 2 コア負荷平準化（pulses 前半を Core 0、pulses 後半 + random を Core 1 で並列実行）
            int nf = b - a;
            if (!fast_mode && depth > 0.f) {
                parallel_pair(
                    [&]() {
                        pulses(f0 + a, f0[std::min(b, frames - 1)], nf, cycle, source_v, false);
                        random.read(source_n, n);
                    },
                    [&]() {
                        precompute_jitter(v_count);
                    });
            } else if (nf >= 4) {
                int nf0 = (nf * 58) / 100;
                int nf1 = nf - nf0;
                int64_t cyc0 = cycle;
                int64_t cyc1 = advance_pulses_phase(f0 + a, f0[a + nf0], nf0, cycle);
                parallel_pair(
                    [&]() {
                        pulses(f0 + a, f0[a + nf0], nf0, cyc0, source_v, fast_mode);
                    },
                    [&]() {
                        pulses(f0 + a + nf0, f0[std::min(b, frames - 1)], nf1, cyc1, source_v + nf0 * HOP, fast_mode);
                        random.read(source_n, n, fast_mode);
                    });
                cycle = cyc1;
            } else {
                parallel_pair(
                    [&]() {
                        pulses(f0 + a, f0[std::min(b, frames - 1)], nf, cycle, source_v, fast_mode);
                    },
                    [&]() {
                        random.read(source_n, n, fast_mode);
                    });
            }

            int made1 = 0, made0 = 0;
            if (fast_mode) {
                // 高速モード: 50% 重複 sqrt-Hann COLA（FFT・OLA 半減）
                made1 = breath.push_fast(source_n, n, is_end, ready[1] + held[1], true,
                                         [&](int64_t x, int64_t y, int g_rel, float (*c)[256]) { return noise_filter_fast(x, y, g_rel, c); });
                made0 = voiced.push_fast(source_v, n, is_end, ready[0] + held[0], true,
                                         [&](int64_t x, int64_t y, int g_rel, float (*c)[512]) { return harmonic_filter_fast(x, y, g_rel, c); });
            } else {
                // 通常モード: 75% 重複 Hann（公式と完全一致）
                made1 = breath.push(source_n, n, is_end, ready[1] + held[1], true,
                                    [&](int64_t x, int64_t y, int g_rel, float (*c)[256]) { return noise_filter(x, y, g_rel, c); });
                made0 = voiced.push(source_v, n, is_end, ready[0] + held[0], true,
                                    [&](int64_t x, int64_t y, int g_rel, float (*c)[512]) { return harmonic_filter(x, y, g_rel, c); });
            }

            held[0] += made0;
            held[1] += made1;
            int size = std::min(held[0], held[1]);
            int si = 0;
            for (; si + 4 <= size; si += 4) {
                out_buf[si + 0] = ready[0][si + 0] + ready[1][si + 0];
                out_buf[si + 1] = ready[0][si + 1] + ready[1][si + 1];
                out_buf[si + 2] = ready[0][si + 2] + ready[1][si + 2];
                out_buf[si + 3] = ready[0][si + 3] + ready[1][si + 3];
            }
            for (; si < size; si++) out_buf[si] = ready[0][si] + ready[1][si];
            sink(out_buf, size);
            for (int k = 0; k < 2; k++) {
                held[k] -= size;
                std::memmove(ready[k], ready[k] + size, held[k] * sizeof(float));
            }
        }
    }
};

}  // namespace

void relocate_vocoder_luts(bool in_psram) {
    if (g_bm_r_lut) { g_bm_r_lut->~BoxMullerRLut(); free_aligned(g_bm_r_lut); g_bm_r_lut = nullptr; }
    if (g_inv2sin_lut) { g_inv2sin_lut->~Inv2SinHalfLut(); free_aligned(g_inv2sin_lut); g_inv2sin_lut = nullptr; }
    if (g_fft256) { g_fft256->~Fft<256>(); free_aligned(g_fft256); g_fft256 = nullptr; }
    if (g_fft512) { g_fft512->~Fft<512>(); free_aligned(g_fft512); g_fft512 = nullptr; }
    const bool in_sram = !in_psram;
    if (void *m = alloc_aligned(sizeof(BoxMullerRLut), in_sram)) g_bm_r_lut = new (m) BoxMullerRLut();
    if (void *m = alloc_aligned(sizeof(Inv2SinHalfLut), in_sram)) g_inv2sin_lut = new (m) Inv2SinHalfLut();
    if (void *m = alloc_aligned(sizeof(Fft<256>), in_sram)) g_fft256 = new (m) Fft<256>();
    if (void *m = alloc_aligned(sizeof(Fft<512>), in_sram)) g_fft512 = new (m) Fft<512>();
}

void vocode(const float *f0, const float *harmonic, const float *noise, int frames,
            uint32_t seed, float phase_depth, const Sink &sink, bool fast_mode) {
    void *mem = alloc_aligned(sizeof(Vocoder), false);
    if (!mem) throw std::bad_alloc();
    Vocoder *v = new (mem) Vocoder(harmonic, noise, frames, seed, fast_mode ? 0.0f : phase_depth);
    try {
        v->run(f0, sink, fast_mode);
    } catch (...) {
        v->~Vocoder();
        free_aligned(mem);
        throw;
    }
    v->~Vocoder();
    free_aligned(mem);
}

}  // namespace chibi
