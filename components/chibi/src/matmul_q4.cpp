// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
// Q4_1 量子化行列積（per-row: PIE L1 展開 + 4.5 GMAC/s GEMM / グループ版: G = 32, 64）
#include "chibi/kernels.h"
#include "chibi/model_format.h"
#include "matmul_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace chibi {

using namespace detail;

namespace {

// ---------------------------------------------------------------- Q4_1 共通ヘルパー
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

// 1 出力ブロック（16 列）の全グループ積和を実行
IRAM_ATTR void q4_grp_gemm_block(const int8_t * __restrict xq_t0, const uint8_t * __restrict w_blk,
                                 const uint16_t * __restrict sm_blk, const int32_t * __restrict xs_t0,
                                 int K_pad, int group_size, int n_groups, int cnt, bool use_pie,
                                 float (* __restrict sum_blk)[16]) {
    const int g_chunks = group_size / 16;
    const size_t grp_bytes = (size_t)group_size * 8;
    alignas(16) int32_t acc_mf[16 * 16];
    float sc[16], mn[16];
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
}

// per-row Q4_1 1 出力ブロック: 融合 PIE カーネル (256-K タイル展開 + QACC 直接累算・1 回 fence・コピーゼロ)
IRAM_ATTR void q4_row_gemm_block(const int8_t * __restrict x_q_t0, const uint8_t * __restrict w_blk,
                                 int K_pad, int cnt, bool use_pie, int32_t * __restrict acc_out,
                                 int8_t * __restrict w_s8_scratch) {
    if (use_pie) {
        pie_gemm_q4_row_mf(x_q_t0, w_blk, K_pad, K_pad / 16, cnt, acc_out, w_s8_scratch);
    } else {
        gemm_q4_row_mf_c(x_q_t0, w_blk, K_pad, K_pad / 16, cnt, acc_out, w_s8_scratch);
    }
}

IRAM_ATTR void q4_row_dequant_relu_minmax_16(const int32_t * __restrict ap, const float * __restrict ws_p,
                                             const float * __restrict wm_p, const float * __restrict bp_p,
                                             float xs, float xme, float * __restrict dst,
                                             float &mn, float &mx) {
    for (int o = 0; o < 16; o += 4) {
        float v0 = std::fmax(0.0f, (float)ap[o + 0] * (xs * ws_p[o + 0]) + xme * wm_p[o + 0] + (bp_p ? bp_p[o + 0] : 0.0f));
        float v1 = std::fmax(0.0f, (float)ap[o + 1] * (xs * ws_p[o + 1]) + xme * wm_p[o + 1] + (bp_p ? bp_p[o + 1] : 0.0f));
        float v2 = std::fmax(0.0f, (float)ap[o + 2] * (xs * ws_p[o + 2]) + xme * wm_p[o + 2] + (bp_p ? bp_p[o + 2] : 0.0f));
        float v3 = std::fmax(0.0f, (float)ap[o + 3] * (xs * ws_p[o + 3]) + xme * wm_p[o + 3] + (bp_p ? bp_p[o + 3] : 0.0f));
        dst[o + 0] = v0; dst[o + 1] = v1; dst[o + 2] = v2; dst[o + 3] = v3;
        mn = std::fmin(mn, std::fmin(std::fmin(v0, v1), std::fmin(v2, v3)));
        mx = std::fmax(mx, std::fmax(std::fmax(v0, v1), std::fmax(v2, v3)));
    }
}

template <typename Fn>
void dispatch_small_t_or_frames(int T, int n_blocks, Fn &&run_range) {
    if (T <= 16 && n_blocks >= 8 && get_num_threads() > 1) {
        int mid_b = ((n_blocks / 2) + 1) & ~1;
        if (mid_b >= n_blocks) mid_b = n_blocks / 2;
        parallel_pair([&]() { run_range(0, T, 0, mid_b); },
                      [&]() { run_range(0, T, mid_b, n_blocks); });
    } else {
        parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
            run_range(t0, t1 - t0, 0, n_blocks);
        });
    }
}

}  // namespace

// ---------------------------------------------------------------- Q4_1 グループ量子化行列積（G = 32 / 64）
void matmul_q4_packed(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad, int group_size,
                      const uint8_t *w_pack, const uint16_t *w_sm_f16, const float *w_row_sum, const float *bias,
                      int N, int N_pad, float *out, int out_stride,
                      int8_t * /*staging_buf*/, size_t /*staging_bytes*/, bool add_to_out) {
    const int n_blocks = N_pad / 16;
    const int n_groups = K_pad / group_size;
    const size_t blk_bytes = (size_t)n_groups * (size_t)group_size * 8;
    const size_t blk_sm_u16 = (size_t)n_groups * 32;
    const bool use_pie = pie_is_enabled();
    const bool use_asym = (x_mid != nullptr && w_row_sum != nullptr);

    SmallBuf<int32_t, 1024> xsum_buf((size_t)T * n_groups);
    compute_xsum_groups(x_q, T, K_pad, group_size, xsum_buf.data());

    dispatch_small_t_or_frames(T, n_blocks, [&](int t0, int cnt, int b0, int b1) {
        alignas(16) float sum_blk[16][16];
        const int8_t *xq_t0 = x_q + (size_t)t0 * K_pad;
        const int32_t *xs_t0 = xsum_buf.data() + (size_t)t0 * n_groups;

        for (int bi = b0; bi < b1; bi++) {
            const int o0 = bi * 16;
            const int sub_n = std::min(16, N - o0);
            q4_grp_gemm_block(xq_t0, w_pack + (size_t)bi * blk_bytes, w_sm_f16 + (size_t)bi * blk_sm_u16,
                              xs_t0, K_pad, group_size, n_groups, cnt, use_pie, sum_blk);

            const float *rs_p = use_asym ? (w_row_sum + o0) : nullptr;
            const float *bp_p = bias ? (bias + o0) : nullptr;
            for (int ti = 0; ti < cnt; ti++) {
                const int t = t0 + ti;
                const float xs = x_scale[t];
                const float xm = use_asym ? x_mid[t] : 0.0f;
                const float *sp = sum_blk[ti];
                float *dst = out + (size_t)t * out_stride + o0;
                for (int o = 0; o < sub_n; o++) {
                    float v = sp[o] * xs + (bp_p ? bp_p[o] : 0.0f);
                    if (use_asym) v += xm * rs_p[o];
                    if (add_to_out) dst[o] += v;
                    else dst[o] = v;
                }
            }
        }
    });
}

void matmul_q4_fused_act_quant(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad, int group_size,
                               const uint8_t *w_pack, const uint16_t *w_sm_f16, const float *w_row_sum, const float *bias,
                               int N, ActKind act,
                               int8_t *out_q, float *out_scale, float *out_mid,
                               int8_t *staging_buf, size_t staging_bytes) {
    if (N > 640) {
        float *tmp = static_cast<float *>(alloc_aligned((size_t)T * N * sizeof(float), false));
        matmul_q4_packed(x_q, x_scale, x_mid, T, K_pad, group_size, w_pack, w_sm_f16, w_row_sum, bias,
                         N, N, tmp, N, staging_buf, staging_bytes, false);
        apply_act_and_quant_rows(tmp, T, N, act, out_q, out_scale, out_mid);
        free_aligned(tmp);
        return;
    }

    const int n_blocks = N / 16;
    const int n_groups = K_pad / group_size;
    const size_t blk_bytes = (size_t)n_groups * (size_t)group_size * 8;
    const size_t blk_sm_u16 = (size_t)n_groups * 32;
    const bool use_pie = pie_is_enabled();
    const bool use_asym = (x_mid != nullptr && w_row_sum != nullptr);

    SmallBuf<int32_t, 1024> xsum_buf((size_t)T * n_groups);
    compute_xsum_groups(x_q, T, K_pad, group_size, xsum_buf.data());

    const auto &glut = gelu_lut();
    const float *gtab = glut.tab;
    constexpr int FUSED_CHUNK = 4;
    parallel_for_chunks(T, balanced_chunk(T, FUSED_CHUNK), [&](int t0, int t1) {
        const int cnt = t1 - t0;
        alignas(16) float sum_blk[FUSED_CHUNK][16];
        alignas(16) float work_batch[FUSED_CHUNK][640];
        alignas(16) int8_t oq_sram[640];
        float mn_arr[FUSED_CHUNK], mx_arr[FUSED_CHUNK];
        for (int ti = 0; ti < cnt; ti++) { mn_arr[ti] = 1e30f; mx_arr[ti] = -1e30f; }

        const int8_t *xq_t0 = x_q + (size_t)t0 * K_pad;
        const int32_t *xs_t0 = xsum_buf.data() + (size_t)t0 * n_groups;

        for (int bi = 0; bi < n_blocks; bi++) {
            const int loc_o = bi * 16;
            q4_grp_gemm_block(xq_t0, w_pack + (size_t)bi * blk_bytes, w_sm_f16 + (size_t)bi * blk_sm_u16,
                              xs_t0, K_pad, group_size, n_groups, cnt, use_pie, sum_blk);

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
            finalize_asym_quant_row(work_batch[ti], N, mn_arr[ti], mx_arr[ti], oq_sram,
                                    out_q + (size_t)t * N, out_scale[t], out_mid[t]);
        }
    });
}

// ---------------------------------------------------------------- Q4_1 per-row 量子化行列積（group_size == K_pad, 4.0 bit/param）
void matmul_q4_row_packed(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad,
                          const uint8_t *w_pack, const float *w_scale, const float *w_min, const float *w_row_sum, const float *bias,
                          int N, int N_pad, float *out, int out_stride,
                          int8_t * /*staging_buf*/, size_t /*staging_bytes*/, bool add_to_out) {
    const int n_blocks = N_pad / 16;
    const size_t blk_bytes = (size_t)K_pad * 8;
    const bool use_pie = pie_is_enabled();
    const bool use_asym = (x_mid != nullptr && w_row_sum != nullptr);

    SmallBuf<float, 512> xm_eff_buf((size_t)T);
    compute_xsum_rows(x_q, x_scale, T, K_pad, xm_eff_buf.data());
    const float *xm_eff = xm_eff_buf.data();

    dispatch_small_t_or_frames(T, n_blocks, [&](int t0, int cnt, int b0, int b1) {
        alignas(16) int8_t xq_batch[4096];
        alignas(16) int8_t w_s8[4096];
        alignas(16) int32_t acc_mf[16 * 16];
        const bool batch_fits = ((size_t)cnt * K_pad <= sizeof(xq_batch));
        if (batch_fits) {
            std::memcpy(xq_batch, x_q + (size_t)t0 * K_pad, (size_t)cnt * K_pad);
        }
        const int8_t *xq_src = batch_fits ? xq_batch : (x_q + (size_t)t0 * K_pad);

        for (int bi = b0; bi < b1; bi++) {
            const int o0 = bi * 16;
            const int sub_n = std::min(16, N - o0);
            q4_row_gemm_block(xq_src, w_pack + (size_t)bi * blk_bytes, K_pad, cnt, use_pie, acc_mf, w_s8);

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
    });
}

void matmul_q4_row_fused_act_quant(const int8_t *x_q, const float *x_scale, const float *x_mid, int T, int K_pad,
                                   const uint8_t *w_pack, const float *w_scale, const float *w_min, const float *w_row_sum, const float *bias,
                                   int N, ActKind act,
                                   int8_t *out_q, float *out_scale, float *out_mid,
                                   int8_t * /*staging_buf*/, size_t /*staging_bytes*/) {
    const size_t blk_bytes = (size_t)K_pad * 8;
    const bool use_pie = pie_is_enabled();
    const bool use_asym = (x_mid != nullptr && w_row_sum != nullptr);

    // yomi linear1 (N=1024, K=256, ACT_RELU): 2 タイル融合 SRAM パス
    if (act == ACT_RELU && !use_asym && N == 1024 && K_pad == 256) {
        constexpr int HALF_N = 512;
        constexpr int HALF_BLK = HALF_N / 16;
        SmallBuf<float, 512> xm_eff_buf((size_t)T);
        compute_xsum_rows(x_q, x_scale, T, K_pad, xm_eff_buf.data());
        const float *xm_eff = xm_eff_buf.data();

        float *tmp_half = static_cast<float *>(alloc_aligned((size_t)T * HALF_N * sizeof(float), false));
        float *mn_all = static_cast<float *>(alloc_aligned((size_t)T * sizeof(float), false));
        float *mx_all = static_cast<float *>(alloc_aligned((size_t)T * sizeof(float), false));

        // Tile 0: cols 0..511
        parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
            const int cnt = t1 - t0;
            alignas(16) int8_t xq_batch[16 * 256];
            alignas(16) int8_t w_s8[4096];
            alignas(16) int32_t acc_mf[16 * 16];
            float mn_loc[16], mx_loc[16];
            for (int ti = 0; ti < cnt; ti++) { mn_loc[ti] = 1e30f; mx_loc[ti] = -1e30f; }
            std::memcpy(xq_batch, x_q + (size_t)t0 * K_pad, (size_t)cnt * K_pad);

            for (int bi = 0; bi < HALF_BLK; bi++) {
                const int o0 = bi * 16;
                q4_row_gemm_block(xq_batch, w_pack + (size_t)bi * blk_bytes, K_pad, cnt, use_pie, acc_mf, w_s8);
                const float *bp_p = bias ? (bias + o0) : nullptr;
                for (int ti = 0; ti < cnt; ti++) {
                    const int t = t0 + ti;
                    q4_row_dequant_relu_minmax_16(acc_mf + (size_t)ti * 16, w_scale + o0, w_min + o0, bp_p,
                                                  x_scale[t], xm_eff[t], tmp_half + (size_t)t * HALF_N + o0,
                                                  mn_loc[ti], mx_loc[ti]);
                }
            }
            for (int ti = 0; ti < cnt; ti++) { mn_all[t0 + ti] = mn_loc[ti]; mx_all[t0 + ti] = mx_loc[ti]; }
        });

        // Tile 1: cols 512..1023 → SRAM 融合量子化
        parallel_for_chunks(T, balanced_chunk(T, 4), [&](int t0, int t1) {
            const int cnt = t1 - t0;
            alignas(16) int8_t xq_batch[4 * 256];
            alignas(16) int8_t w_s8[4096];
            alignas(16) int32_t acc_mf[4 * 16];
            alignas(16) float work_hi[4][HALF_N];
            alignas(16) int8_t oq_sram[1024];
            float mn_loc[4], mx_loc[4];
            for (int ti = 0; ti < cnt; ti++) { mn_loc[ti] = mn_all[t0 + ti]; mx_loc[ti] = mx_all[t0 + ti]; }
            std::memcpy(xq_batch, x_q + (size_t)t0 * K_pad, (size_t)cnt * K_pad);

            for (int bi = 0; bi < HALF_BLK; bi++) {
                const int o0 = bi * 16;
                const int go = HALF_N + o0;
                q4_row_gemm_block(xq_batch, w_pack + (size_t)(HALF_BLK + bi) * blk_bytes, K_pad, cnt, use_pie, acc_mf, w_s8);
                const float *bp_p = bias ? (bias + go) : nullptr;
                for (int ti = 0; ti < cnt; ti++) {
                    const int t = t0 + ti;
                    q4_row_dequant_relu_minmax_16(acc_mf + (size_t)ti * 16, w_scale + go, w_min + go, bp_p,
                                                  x_scale[t], xm_eff[t], work_hi[ti] + o0,
                                                  mn_loc[ti], mx_loc[ti]);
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

    // 汎用フォールバック
    float *tmp = static_cast<float *>(alloc_aligned((size_t)T * N * sizeof(float), false));
    matmul_q4_row_packed(x_q, x_scale, x_mid, T, K_pad, w_pack, w_scale, w_min, w_row_sum, bias,
                         N, N, tmp, N, nullptr, 0, false);
    apply_act_and_quant_rows(tmp, T, N, act, out_q, out_scale, out_mid);
    free_aligned(tmp);
}

}  // namespace chibi
