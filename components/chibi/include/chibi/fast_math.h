// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

namespace chibi {

// ポータブルかつ決定論的な高速単精度数学関数（x86 PC と ESP32-P4 RISC-V でビット単位で一致）

inline int fast_round_i(float x) {
    return (int)(x >= 0.0f ? (x + 0.5f) : (x - 0.5f));
}

inline float fast_expf(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2_HI = 0.693359375f;
    constexpr float LN2_LO = -2.12194440e-4f;

    float fx = x * LOG2E;
    int n = (int)(fx >= 0.0f ? (fx + 0.5f) : (fx - 0.5f));
    float fn = (float)n;
    float r = (x - fn * LN2_HI) - fn * LN2_LO;

    float p = 1.3888889e-3f;
    p = p * r + 8.3333333e-3f;
    p = p * r + 4.1666667e-2f;
    p = p * r + 1.6666667e-1f;
    p = p * r + 5.0000000e-1f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;

    uint32_t exp_bits = (uint32_t)(n + 127) << 23;
    float pow2n;
    std::memcpy(&pow2n, &exp_bits, sizeof(pow2n));
    return p * pow2n;
}

inline float fast_logf(float x) {
    if (x <= 0.0f) return -88.0f;
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    int e = (int)((bits >> 23) & 0xFF) - 127;
    bits = (bits & 0x007FFFFFu) | 0x3F800000u;
    float m;
    std::memcpy(&m, &bits, sizeof(m));

    if (m > 1.4142135623730951f) {
        m *= 0.5f;
        e += 1;
    }
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float p = 0.14285714f;
    p = p * t2 + 0.18181818f;
    p = p * t2 + 0.22222222f;
    p = p * t2 + 0.28571429f;
    p = p * t2 + 0.40000000f;
    p = p * t2 + 0.66666667f;
    p = p * t2 + 2.0f;
    constexpr float LN2 = 0.6931471805599453f;
    return p * t + (float)e * LN2;
}

inline void fast_sincosf(float x, float *out_s, float *out_c) {
    constexpr float INV_HALF_PI = 0.6366197723675814f;
    constexpr float HALF_PI_HI = 1.5707963705062866f;
    constexpr float HALF_PI_LO = -4.3711390001862428e-8f;

    float fn = x * INV_HALF_PI;
    int q = (int)(fn >= 0.0f ? (fn + 0.5f) : (fn - 0.5f));
    float fq = (float)q;
    float r = (x - fq * HALF_PI_HI) - fq * HALF_PI_LO;
    float r2 = r * r;

    float s = ((-1.9515295891e-4f * r2 + 8.3321608736e-3f) * r2 - 1.6666654611e-1f) * r2 * r + r;
    float c = ((2.4433157118e-5f * r2 - 1.3887316255e-3f) * r2 + 4.1666645683e-2f) * r2 * r2 - 0.5f * r2 + 1.0f;

    int quad = q & 3;
    if (quad == 0) {
        *out_s = s; *out_c = c;
    } else if (quad == 1) {
        *out_s = c; *out_c = -s;
    } else if (quad == 2) {
        *out_s = -s; *out_c = -c;
    } else {
        *out_s = -c; *out_c = s;
    }
}

inline float fast_sinf(float x) {
    float s, c;
    fast_sincosf(x, &s, &c);
    return s;
}

inline float fast_cosf(float x) {
    float s, c;
    fast_sincosf(x, &s, &c);
    return c;
}

inline float fast_erff(float x) {
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = x < 0.0f ? -x : x;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * fast_expf(-ax * ax);
    return sign * y;
}

// ---------------------------------------------------------------- 超高速 SRAM LUT (sin/cos 1024 点, exp[-14..6] 1024 点, GELU 2048 点)
struct SinCosLut {
    static constexpr int N = 1024;
    static constexpr int MASK = N - 1;
    static constexpr float INV_TAU_N = 1024.0f / 6.283185307179586f;
    float tab[N + 1];  // sin(2*pi*i/N), 4 KB

    SinCosLut() {
        for (int i = 0; i <= N; i++) {
            tab[i] = fast_sinf(6.283185307179586f * (float)i / (float)N);
        }
    }

    inline void sincos(float x, float *out_s, float *out_c) const {
        float p = x * INV_TAU_N;
        int ip = (int)p;
        if (p < (float)ip) ip--;
        float frac = p - (float)ip;
        int i0 = ip & MASK;
        int c0 = (ip + (N >> 2)) & MASK;
        *out_s = tab[i0] + frac * (tab[i0 + 1] - tab[i0]);
        *out_c = tab[c0] + frac * (tab[c0 + 1] - tab[c0]);
    }

    inline float sin(float x) const {
        float p = x * INV_TAU_N;
        int ip = (int)p;
        if (p < (float)ip) ip--;
        float frac = p - (float)ip;
        int i0 = ip & MASK;
        return tab[i0] + frac * (tab[i0 + 1] - tab[i0]);
    }

    inline float cos(float x) const {
        float p = x * INV_TAU_N;
        int ip = (int)p;
        if (p < (float)ip) ip--;
        float frac = p - (float)ip;
        int c0 = (ip + (N >> 2)) & MASK;
        return tab[c0] + frac * (tab[c0 + 1] - tab[c0]);
    }
    inline void sincos_fast(float x, float *out_s, float *out_c) const {
        float p = x * INV_TAU_N;
        int ip = (int)(p >= 0.0f ? (p + 0.5f) : (p - 0.5f));
        *out_s = tab[ip & MASK];
        *out_c = tab[(ip + (N >> 2)) & MASK];
    }

    // x >= 0 保証時の分岐なし線形補間 sin/cos（pulses 用）
    inline float sin_pos(float x) const {
        float p = x * INV_TAU_N;
        int ip = (int)p;
        float frac = p - (float)ip;
        int i0 = ip & MASK;
        return tab[i0] + frac * (tab[i0 + 1] - tab[i0]);
    }

    inline float cos_pos(float x) const {
        float p = x * INV_TAU_N;
        int ip = (int)p;
        float frac = p - (float)ip;
        int c0 = (ip + (N >> 2)) & MASK;
        return tab[c0] + frac * (tab[c0 + 1] - tab[c0]);
    }

    inline float sin_pos_fast(float x) const {
        int ip = (int)(x * INV_TAU_N + 0.5f);
        return tab[ip & MASK];
    }

    inline float cos_pos_fast(float x) const {
        int ip = (int)(x * INV_TAU_N + 0.5f);
        return tab[(ip + (N >> 2)) & MASK];
    }
};

struct ExpClampedLut {
    static constexpr int N = 1024;
    static constexpr float XMIN = -14.0f, XMAX = 6.0f;
    static constexpr float INV_STEP = (float)N / (XMAX - XMIN);  // 51.2
    float tab[N + 2];  // 4 KB

    ExpClampedLut() {
        for (int i = 0; i <= N; i++) {
            tab[i] = fast_expf(XMIN + (float)i / INV_STEP);
        }
        tab[N + 1] = tab[N];
    }

    inline float fast(float x) const {
        float xc = std::fmin(std::fmax(x, XMIN), XMAX);
        return tab[(int)((xc - XMIN) * INV_STEP + 0.5f)];
    }

    inline float operator()(float x) const {
        if (x <= XMIN) return tab[0];
        if (x >= XMAX) return tab[N];
        float p = (x - XMIN) * INV_STEP;
        int idx = (int)p;
        float frac = p - (float)idx;
        return tab[idx] + frac * (tab[idx + 1] - tab[idx]);
    }
};

struct ExpNegLut {
    static constexpr int N = 2048;
    static constexpr float XMIN = -16.0f;
    static constexpr float INV_STEP = (float)N / 16.0f;  // 128.0f (exact power of 2)
    float tab[N + 2];  // tab[0]=0, tab[i]=fast_expf(-16+i/128), tab[N]=1.0f, 8 KB

    ExpNegLut() {
        tab[0] = 0.0f;
        for (int i = 1; i < N; i++) {
            tab[i] = fast_expf(XMIN + (float)i / INV_STEP);
        }
        tab[N] = 1.0f;
        tab[N + 1] = 1.0f;
    }

    inline float operator()(float x) const {
        if (x <= XMIN) return 0.0f;
        float p = (x - XMIN) * INV_STEP;
        int idx = (int)p;
        if (idx >= N) return 1.0f;
        float frac = p - (float)idx;
        return tab[idx] + frac * (tab[idx + 1] - tab[idx]);
    }
};

struct GeluLut {
    static constexpr int N = 2048;
    static constexpr float XMIN = -8.0f, XMAX = 8.0f;
    static constexpr float INV_STEP = (float)N / (XMAX - XMIN);  // 128.0
    float tab[N + 2];  // 8 KB

    GeluLut() {
        for (int i = 0; i <= N; i++) {
            float x = XMIN + (float)i / INV_STEP;
            tab[i] = 0.5f * x * (1.0f + fast_erff(x * 0.7071067811865475244f));
        }
        tab[N + 1] = tab[N];
    }

    inline float operator()(float x) const {
        if (x <= XMIN) return 0.0f;
        if (x >= XMAX) return x;
        float p = (x - XMIN) * INV_STEP;
        int idx = (int)p;
        float frac = p - (float)idx;
        return tab[idx] + frac * (tab[idx + 1] - tab[idx]);
    }
};

// 動的再配置可能な LUT アクセサ（通常時は内部 SRAM、省メモリモード時は PSRAM に配置）
const SinCosLut &sincos_lut();
const ExpClampedLut &exp_clamped_lut();
const ExpNegLut &exp_neg_lut();
const GeluLut &gelu_lut();

}  // namespace chibi
