// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
// 純 C リファレンスカーネル群・ホスト用 PIE フォールバック・ESP32-P4 PIE 起動時自己テスト
#include "chibi/kernels.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace chibi {

// ---------------------------------------------------------------- 純 C リファレンスカーネル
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

void gemm_s8_16_blk_mf_c(const int8_t *x_q_base, const int8_t *w_base, int k_chunks16, int n_blocks, int n_frames, int32_t *acc_out) {
    const size_t k_bytes = (size_t)k_chunks16 * 16;
    const size_t out_row = (size_t)n_blocks * 16;
    for (int f = 0; f < n_frames; f++) {
        gemv_s8_16_multi_c(x_q_base + (size_t)f * k_bytes, w_base, k_chunks16, n_blocks, acc_out + (size_t)f * out_row);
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

void gemm_q4_row_mf_c(const int8_t *x_q_base, const uint8_t *w_q4_blk, int x_stride, int k_chunks16, int n_frames, int32_t *acc_out, int8_t * /*w_s8_scratch*/) {
    gemm_q4_grp_mf_c(x_q_base, w_q4_blk, x_stride, k_chunks16, n_frames, acc_out);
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

namespace {
inline int16_t sat_s16(int32_t v) {
    return (int16_t)(v > 32767 ? 32767 : (v < -32768 ? -32768 : v));
}

bool g_pie_enabled = false;
}  // namespace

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

// ---------------------------------------------------------------- PIE 状態管理 & ホスト用フォールバック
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
extern "C" void pie_gemm_s8_16_blk_mf(const int8_t *x_q_base, const int8_t *w_base, int k_chunks16, int n_blocks, int n_frames, int32_t *acc_out) {
    gemm_s8_16_blk_mf_c(x_q_base, w_base, k_chunks16, n_blocks, n_frames, acc_out);
}
extern "C" void pie_gemm_q4_grp_mf(const int8_t *x_q_base, const uint8_t *w_q4_grp, int x_stride, int g_chunks16, int n_frames, int32_t *acc_out) {
    gemm_q4_grp_mf_c(x_q_base, w_q4_grp, x_stride, g_chunks16, n_frames, acc_out);
}
extern "C" void pie_gemm_q4_row_mf(const int8_t *x_q_base, const uint8_t *w_q4_blk, int x_stride, int k_chunks16, int n_frames, int32_t *acc_out, int8_t *w_s8_scratch) {
    gemm_q4_row_mf_c(x_q_base, w_q4_blk, x_stride, k_chunks16, n_frames, acc_out, w_s8_scratch);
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

// ---------------------------------------------------------------- ESP32-P4 PIE 起動時自己テスト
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
        return (int8_t)(v < -127 ? -127 : v);
    };

    bool ok = true;
    // 1. pie_gemv_s8_16 (乱数・極値)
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

    // 2. pie_gemv_s8_16_multi
    if (ok) {
        auto *wm = static_cast<int8_t *>(alloc_aligned(12 * 16 * 16 * 8, true));
        alignas(16) int32_t ref_m[8 * 16], got_m[8 * 16];
        if (!wm) ok = false;
        if (ok) {
            const int pairs[][2] = {{1, 4}, {3, 8}, {12, 4}};
            for (auto &pr : pairs) {
                int kc = pr[0], nb = pr[1], K = kc * 16;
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

    // 3. pie_gemm_s8_16_mf
    if (ok) {
        auto *xm = static_cast<int8_t *>(alloc_aligned(16 * 1024, true));
        alignas(16) int32_t ref_f[16 * 16], got_f[16 * 16];
        if (!xm) ok = false;
        if (ok) {
            const int pairs[][2] = {{1, 7}, {12, 16}, {16, 12}, {40, 8}};
            for (auto &pr : pairs) {
                int kc = pr[0], nf = pr[1], K = kc * 16;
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

    // 3b. pie_gemm_s8_16_blk_mf (Attention Q@K^T & P@V マルチクエリ)
    if (ok) {
        auto *xb = static_cast<int8_t *>(alloc_aligned(4 * 256, true));
        auto *wb = static_cast<int8_t *>(alloc_aligned(16 * 48 * 16, true));
        auto *rb = static_cast<int32_t *>(alloc_aligned(4 * 256 * sizeof(int32_t), true));
        auto *gb = static_cast<int32_t *>(alloc_aligned(4 * 256 * sizeof(int32_t), true));
        if (!xb || !wb || !rb || !gb) {
            ok = false;
        } else {
            const int bcfgs[][3] = {{3, 16, 4}, {16, 3, 4}, {4, 7, 3}};
            for (auto &cf : bcfgs) {
                int kc = cf[0], nb = cf[1], nf = cf[2];
                for (int i = 0; i < nf * kc * 16; i++) xb[i] = next_s8();
                for (int i = 0; i < nb * kc * 256; i++) wb[i] = next_s8();
                gemm_s8_16_blk_mf_c(xb, wb, kc, nb, nf, rb);
                pie_gemm_s8_16_blk_mf(xb, wb, kc, nb, nf, gb);
                for (int o = 0; o < nf * nb * 16; o++) {
                    if (rb[o] != gb[o]) {
                        if (verbose) std::printf("[PIE] FAIL blk_mf kc=%d nb=%d nf=%d o=%d ref=%ld got=%ld\n", kc, nb, nf, o, (long)rb[o], (long)gb[o]);
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
            }
            if (verbose && ok) std::printf("[PIE] gemm_s8_16_blk_mf: max_diff=0\n");
        }
        free_aligned(xb); free_aligned(wb); free_aligned(rb); free_aligned(gb);
    }

    // 4. Q4_1 カーネル (pie_gemm_q4_grp_mf & pie_unpack_q4_to_s8)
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
            if (ok) {
                // pie_gemm_q4_row_mf: K=256 (1 タイル) と K=1024 (4 タイル QACC 累算) のビット一致検証
                auto *xr = static_cast<int8_t *>(alloc_aligned(16 * 1024, true));
                auto *wr = static_cast<uint8_t *>(alloc_aligned(64 * 128, true));
                auto *ws = static_cast<int8_t *>(alloc_aligned(4096, true));
                if (!xr || !wr || !ws) {
                    ok = false;
                } else {
                    const int rcfgs[][3] = {{16, 1, 256}, {16, 12, 256}, {64, 5, 1024}, {64, 16, 1024}};
                    for (auto &cf : rcfgs) {
                        int kc = cf[0], nf = cf[1], xst = cf[2];
                        for (int i = 0; i < nf * xst; i++) xr[i] = next_s8();
                        for (int i = 0; i < kc * 128; i++) wr[i] = (uint8_t)next_s8();
                        gemm_q4_row_mf_c(xr, wr, xst, kc, nf, ref_q, ws);
                        pie_gemm_q4_row_mf(xr, wr, xst, kc, nf, got_q, ws);
                        for (int o = 0; o < nf * 16; o++) {
                            if (ref_q[o] != got_q[o]) {
                                if (verbose) std::printf("[PIE] FAIL q4_row kc=%d nf=%d o=%d ref=%ld got=%ld\n", kc, nf, o, (long)ref_q[o], (long)got_q[o]);
                                ok = false;
                                break;
                            }
                        }
                        if (!ok) break;
                    }
                    if (verbose && ok) std::printf("[PIE] gemm_q4_row_mf (K=256,1024): max_diff=0\n");
                }
                free_aligned(xr);
                free_aligned(wr);
                free_aligned(ws);
            }
        }
        free_aligned(xm);
        free_aligned(wq4);
    }

    // 5. PIE s16 FFT (pie_max_abs_s16, pie_fft_s16_stage, pie_fft_s16_all)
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
            if (max_diff > 1) ok = false;
        }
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

}  // namespace chibi
