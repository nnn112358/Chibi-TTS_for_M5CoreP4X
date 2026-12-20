// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
// 対称/非対称 int8 量子化・Q8 パック行列積・FFN 活性化融合カーネル
#include "chibi/kernels.h"
#include "matmul_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace chibi {

using namespace detail;

// ---------------------------------------------------------------- 行単位 int8 量子化（対称・非対称）
IRAM_ATTR float quantize_row_s8(const float * __restrict x, int k, int k_pad, int8_t * __restrict q) {
    float max_abs = 0.0f;
    int i = 0;
    for (; i + 4 <= k; i += 4) {
        float a0 = std::fabs(x[i + 0]), a1 = std::fabs(x[i + 1]);
        float a2 = std::fabs(x[i + 2]), a3 = std::fabs(x[i + 3]);
        max_abs = std::fmax(max_abs, std::fmax(std::fmax(a0, a1), std::fmax(a2, a3)));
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

// ---------------------------------------------------------------- Q8 パック行列積
void matmul_q8_packed(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad,
                      const int8_t *w_pack, const float *w_scale, const float *w_row_sum, const float *bias,
                      int N, int N_pad, float *out, int out_stride,
                      int8_t *staging_buf, size_t staging_bytes, bool add_to_out) {
    const int k_chunks = K_pad / 16;
    const int n_blocks = N_pad / 16;
    const size_t block_bytes = (size_t)K_pad * 16;
    const bool use_pie = pie_is_enabled();
    const bool use_asym = (x_mid != nullptr && w_row_sum != nullptr);

    int max_tile_blocks = std::min(n_blocks, 64);
    const bool use_staging = (staging_buf != nullptr && staging_bytes >= block_bytes && T > 48);
    if (use_staging) {
        int fit = (int)(staging_bytes / block_bytes);
        max_tile_blocks = std::min(max_tile_blocks, std::max(1, fit));
    }

    auto &ks = kernel_scratch();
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
        std::memcpy(ks.ws, w_scale + tile_o0, (size_t)tile_n * sizeof(float));
        if (use_asym) std::memcpy(ks.rs, w_row_sum + tile_o0, (size_t)tile_n * sizeof(float));
        if (bias) std::memcpy(ks.bp, bias + tile_o0, (size_t)tile_n * sizeof(float));
        else std::memset(ks.bp, 0, (size_t)tile_n * sizeof(float));

        // 小 T (yomi encoder 等): 出力チャネル方向 2 分割 + SRAM 連続バッファ出力
        constexpr int SRAM_OUT_MAX = 2048;  // 8 KB/core
        int mid_b = ((nb_cnt / 2) + 1) & ~1;
        if (mid_b >= nb_cnt) mid_b = nb_cnt / 2;
        int max_half_cols = std::max(mid_b, nb_cnt - mid_b) * 16;
        const bool use_sram_nsplit = (T <= 24 && nb_cnt >= 8 && get_num_threads() > 1 && !use_staging &&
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

                    for (int t = 0; t < T; t++) {
                        float *dst_s = out_sram + (size_t)t * h_cols + rel_o;
                        if (use_asym) dequant_asym_bias_n(acc_mf + (size_t)t * 16, ks.ws + loc_o, ks.rs + loc_o, ks.bp + loc_o, x_scale[t], x_mid[t], sub_n, dst_s);
                        else dequant_sym_bias_n(acc_mf + (size_t)t * 16, ks.ws + loc_o, ks.bp + loc_o, x_scale[t], sub_n, dst_s);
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

        // L1 ブロック化 multi-block PIE + 連続バースト書込み（32 KB L1 D-cache に厳密収容）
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

                for (int ti = 0; ti < cnt; ti++) {
                    const int t = t0 + ti;
                    const int8_t *xq = batch_fits ? (xq_batch + (size_t)ti * K_pad) : (x_q + (size_t)t * K_pad);
                    const float xs = x_scale[t];
                    const float xm = use_asym ? x_mid[t] : 0.0f;

                    if (use_pie) pie_gemv_s8_16_multi(xq, w_sub, k_chunks, b_cnt, acc_sub);
                    else gemv_s8_16_multi_c(xq, w_sub, k_chunks, b_cnt, acc_sub);

                    float *dst = out + (size_t)t * out_stride + tile_o0 + loc_o;
                    if (add_to_out) {
                        if (use_asym) dequant_asym_add_n(acc_sub, ks.ws + loc_o, ks.rs + loc_o, ks.bp + loc_o, xs, xm, sub_n, dst);
                        else dequant_sym_add_n(acc_sub, ks.ws + loc_o, ks.bp + loc_o, xs, sub_n, dst);
                    } else {
                        if (use_asym) dequant_asym_bias_n(acc_sub, ks.ws + loc_o, ks.rs + loc_o, ks.bp + loc_o, xs, xm, sub_n, dst);
                        else dequant_sym_bias_n(acc_sub, ks.ws + loc_o, ks.bp + loc_o, xs, sub_n, dst);
                    }
                }
            }
        });
    }
}

// ---------------------------------------------------------------- FFN 融合カーネル: Q8 MatMul + ReLU/GELU + 非対称 int8 量子化
void matmul_q8_fused_act_quant(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad,
                               const int8_t *w_pack, const float *w_scale, const float *w_row_sum, const float *bias,
                               int N, ActKind act,
                               int8_t *out_q, float *out_scale, float *out_mid,
                               int8_t *staging_buf, size_t staging_bytes) {
    const int k_chunks = K_pad / 16;
    const int n_blocks = N / 16;
    const size_t block_bytes = (size_t)K_pad * 16;
    const size_t total_w_bytes = (size_t)n_blocks * block_bytes;
    const bool use_pie = pie_is_enabled();
    const bool use_asym = (x_mid != nullptr && w_row_sum != nullptr);

    // yomi linear1 (K=256, N=1024, ACT_RELU): 2 タイル融合 + マルチフレーム PIE
    if (act == ACT_RELU && !use_asym && N == 1024 && K_pad == 256) {
        constexpr int HALF_N = 512;
        constexpr int HALF_BLK = HALF_N / 16;
        const size_t half_w_bytes = (size_t)HALF_BLK * block_bytes;
        const bool use_stg = (staging_buf != nullptr && staging_bytes >= half_w_bytes && T > 48);
        auto &ks = kernel_scratch();
        float *tmp_half = static_cast<float *>(alloc_aligned((size_t)T * HALF_N * sizeof(float), false));
        float *mn_all = static_cast<float *>(alloc_aligned((size_t)T * sizeof(float), false));
        float *mx_all = static_cast<float *>(alloc_aligned((size_t)T * sizeof(float), false));

        // Tile 0: cols 0..511
        const int8_t *w0 = w_pack;
        if (use_stg) { std::memcpy(staging_buf, w0, half_w_bytes); w0 = staging_buf; }
        std::memcpy(ks.ws, w_scale, HALF_N * sizeof(float));
        if (bias) std::memcpy(ks.bp, bias, HALF_N * sizeof(float));
        else std::memset(ks.bp, 0, HALF_N * sizeof(float));

        parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
            const int cnt = t1 - t0;
            alignas(16) int8_t xq_batch[16 * 256];
            alignas(16) int32_t acc_mf[16 * 16];
            float mn_loc[16], mx_loc[16];
            for (int ti = 0; ti < cnt; ti++) { mn_loc[ti] = 1e30f; mx_loc[ti] = -1e30f; }
            std::memcpy(xq_batch, x_q + (size_t)t0 * K_pad, (size_t)cnt * K_pad);

            for (int bi = 0; bi < HALF_BLK; bi++) {
                const int loc_o = bi * 16;
                const int8_t *w_blk = w0 + (size_t)bi * block_bytes;
                if (use_pie) pie_gemm_s8_16_mf(xq_batch, w_blk, k_chunks, cnt, acc_mf);
                else gemm_s8_16_mf_c(xq_batch, w_blk, k_chunks, cnt, acc_mf);
                for (int ti = 0; ti < cnt; ti++) {
                    const int t = t0 + ti;
                    dequant_relu_minmax_n(acc_mf + (size_t)ti * 16, ks.ws + loc_o, ks.bp + loc_o, x_scale[t], 16,
                                          tmp_half + (size_t)t * HALF_N + loc_o, mn_loc[ti], mx_loc[ti]);
                }
            }
            for (int ti = 0; ti < cnt; ti++) { mn_all[t0 + ti] = mn_loc[ti]; mx_all[t0 + ti] = mx_loc[ti]; }
        });

        // Tile 1: cols 512..1023 → SRAM 融合量子化
        const int8_t *w1 = w_pack + half_w_bytes;
        if (use_stg) { std::memcpy(staging_buf, w1, half_w_bytes); w1 = staging_buf; }
        std::memcpy(ks.ws, w_scale + HALF_N, HALF_N * sizeof(float));
        if (bias) std::memcpy(ks.bp, bias + HALF_N, HALF_N * sizeof(float));
        else std::memset(ks.bp, 0, HALF_N * sizeof(float));

        parallel_for_chunks(T, balanced_chunk(T, 4), [&](int t0, int t1) {
            const int cnt = t1 - t0;
            alignas(16) int8_t xq_batch[4 * 256];
            alignas(16) int32_t acc_mf[4 * 16];
            alignas(16) float work_hi[4][HALF_N];
            alignas(16) int8_t oq_sram[1024];
            float mn_loc[4], mx_loc[4];
            for (int ti = 0; ti < cnt; ti++) { mn_loc[ti] = mn_all[t0 + ti]; mx_loc[ti] = mx_all[t0 + ti]; }
            std::memcpy(xq_batch, x_q + (size_t)t0 * K_pad, (size_t)cnt * K_pad);

            for (int bi = 0; bi < HALF_BLK; bi++) {
                const int loc_o = bi * 16;
                const int8_t *w_blk = w1 + (size_t)bi * block_bytes;
                if (use_pie) pie_gemm_s8_16_mf(xq_batch, w_blk, k_chunks, cnt, acc_mf);
                else gemm_s8_16_mf_c(xq_batch, w_blk, k_chunks, cnt, acc_mf);
                for (int ti = 0; ti < cnt; ti++) {
                    const int t = t0 + ti;
                    dequant_relu_minmax_n(acc_mf + (size_t)ti * 16, ks.ws + loc_o, ks.bp + loc_o, x_scale[t], 16,
                                          work_hi[ti] + loc_o, mn_loc[ti], mx_loc[ti]);
                }
            }
            for (int ti = 0; ti < cnt; ti++) {
                const int t = t0 + ti;
                finalize_asym_quant_split_row(tmp_half + (size_t)t * HALF_N, work_hi[ti], HALF_N,
                                              mn_loc[ti], mx_loc[ti], oq_sram,
                                              out_q + (size_t)t * N, out_scale[t], out_mid[t]);
            }
        });

        free_aligned(mx_all);
        free_aligned(mn_all);
        free_aligned(tmp_half);
        return;
    }

    // 汎用フォールバック (N > 640 or K_pad > 256)
    if (N > 640 || K_pad > 256) {
        float *tmp = static_cast<float *>(alloc_aligned((size_t)T * N * sizeof(float), false));
        matmul_q8_packed(x_q, x_scale, x_mid, T, K_pad, w_pack, w_scale, w_row_sum, bias,
                         N, N, tmp, N, staging_buf, staging_bytes, false);
        apply_act_and_quant_rows(tmp, T, N, act, out_q, out_scale, out_mid);
        free_aligned(tmp);
        return;
    }

    // tts expand [640, 192]: 1 パス完全 SRAM 融合 (PSRAM 中間 fp32 書き出しゼロ)
    auto &ks = kernel_scratch();
    const bool use_stg = (staging_buf != nullptr && total_w_bytes <= staging_bytes && T > 48);
    const int8_t *w_base = w_pack;
    if (use_stg) {
        std::memcpy(staging_buf, w_pack, total_w_bytes);
        w_base = staging_buf;
    }
    std::memcpy(ks.ws, w_scale, (size_t)N * sizeof(float));
    if (use_asym) std::memcpy(ks.rs, w_row_sum, (size_t)N * sizeof(float));
    if (bias) std::memcpy(ks.bp, bias, (size_t)N * sizeof(float));
    else std::memset(ks.bp, 0, (size_t)N * sizeof(float));

    const auto &glut = gelu_lut();
    const float *gtab = glut.tab;
    constexpr int FUSED_CHUNK = 4;
    parallel_for_chunks(T, balanced_chunk(T, FUSED_CHUNK), [&](int t0, int t1) {
        const int cnt = t1 - t0;
        alignas(16) int8_t xq_batch[FUSED_CHUNK * 256];
        alignas(16) int32_t acc_mf[FUSED_CHUNK * 16];
        alignas(16) float work_batch[FUSED_CHUNK][640];
        alignas(16) int8_t oq_sram[640];
        float mn_arr[FUSED_CHUNK], mx_arr[FUSED_CHUNK];
        for (int ti = 0; ti < cnt; ti++) { mn_arr[ti] = 1e30f; mx_arr[ti] = -1e30f; }
        std::memcpy(xq_batch, x_q + (size_t)t0 * K_pad, (size_t)cnt * K_pad);

        for (int bi = 0; bi < n_blocks; bi++) {
            const int loc_o = bi * 16;
            const int8_t *w_blk = w_base + (size_t)bi * block_bytes;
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
                    dequant_gelu_minmax_n(acc_p, ks.ws + loc_o, ks.bp + loc_o, xs, 16, gtab, dst, mn, mx);
                } else {
                    for (int i = 0; i < 16; i++) {
                        float v = (float)acc_p[i] * (xs * ks.ws[loc_o + i]) + ks.bp[loc_o + i];
                        if (use_asym) v += xm * ks.rs[loc_o + i];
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

        for (int ti = 0; ti < cnt; ti++) {
            const int t = t0 + ti;
            finalize_asym_quant_row(work_batch[ti], N, mn_arr[ti], mx_arr[ti], oq_sram,
                                    out_q + (size_t)t * N, out_scale[t], out_mid[t]);
        }
    });
}

}  // namespace chibi
