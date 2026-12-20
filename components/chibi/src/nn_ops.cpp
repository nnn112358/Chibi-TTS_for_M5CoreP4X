// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#include "nn_ops.h"

#include <cmath>
#include <cstring>

namespace chibi {
namespace detail {

namespace {

IRAM_ATTR void layer_norm_row(const float * __restrict src, float * __restrict dst,
                              int C, float inv_c, const float * __restrict w, const float * __restrict b) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 4 <= C; i += 4) {
        s0 += src[i + 0]; s1 += src[i + 1]; s2 += src[i + 2]; s3 += src[i + 3];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; i < C; i++) sum += src[i];
    float mean = sum * inv_c;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    i = 0;
    for (; i + 4 <= C; i += 4) {
        float d0 = src[i + 0] - mean, d1 = src[i + 1] - mean;
        float d2 = src[i + 2] - mean, d3 = src[i + 3] - mean;
        v0 += d0 * d0; v1 += d1 * d1; v2 += d2 * d2; v3 += d3 * d3;
    }
    float var = (v0 + v1) + (v2 + v3);
    for (; i < C; i++) { float d = src[i] - mean; var += d * d; }
    float inv_std = 1.0f / std::sqrt(var * inv_c + LN_EPS);
    i = 0;
    for (; i + 4 <= C; i += 4) {
        dst[i + 0] = (src[i + 0] - mean) * inv_std * w[i + 0] + b[i + 0];
        dst[i + 1] = (src[i + 1] - mean) * inv_std * w[i + 1] + b[i + 1];
        dst[i + 2] = (src[i + 2] - mean) * inv_std * w[i + 2] + b[i + 2];
        dst[i + 3] = (src[i + 3] - mean) * inv_std * w[i + 3] + b[i + 3];
    }
    for (; i < C; i++) dst[i] = (src[i] - mean) * inv_std * w[i] + b[i];
}

// L1 キャッシュ常駐 4 行×複数フレーム FP32 行列積（IRAM 配置）
IRAM_ATTR void linear_f32_tile4(const float * __restrict x_batch, int cnt, int K,
                                const float * __restrict wf, const float * __restrict bias,
                                int tile_n, float * __restrict out_base, int out_stride) {
    int n = 0;
    for (; n + 4 <= tile_n; n += 4) {
        const float *w0 = wf + (size_t)(n + 0) * K;
        const float *w1 = wf + (size_t)(n + 1) * K;
        const float *w2 = wf + (size_t)(n + 2) * K;
        const float *w3 = wf + (size_t)(n + 3) * K;
        const float b0 = bias ? bias[n + 0] : 0.0f;
        const float b1 = bias ? bias[n + 1] : 0.0f;
        const float b2 = bias ? bias[n + 2] : 0.0f;
        const float b3 = bias ? bias[n + 3] : 0.0f;
        for (int ti = 0; ti < cnt; ti++) {
            const float *xp = x_batch + (size_t)ti * K;
            float s0 = b0, s1 = b1, s2 = b2, s3 = b3;
            int k = 0;
            for (; k + 4 <= K; k += 4) {
                float x0 = xp[k + 0], x1 = xp[k + 1], x2 = xp[k + 2], x3 = xp[k + 3];
                s0 += x0 * w0[k + 0] + x1 * w0[k + 1] + x2 * w0[k + 2] + x3 * w0[k + 3];
                s1 += x0 * w1[k + 0] + x1 * w1[k + 1] + x2 * w1[k + 2] + x3 * w1[k + 3];
                s2 += x0 * w2[k + 0] + x1 * w2[k + 1] + x2 * w2[k + 2] + x3 * w2[k + 3];
                s3 += x0 * w3[k + 0] + x1 * w3[k + 1] + x2 * w3[k + 2] + x3 * w3[k + 3];
            }
            for (; k < K; k++) {
                float xk = xp[k];
                s0 += xk * w0[k]; s1 += xk * w1[k]; s2 += xk * w2[k]; s3 += xk * w3[k];
            }
            float *yp = out_base + (size_t)ti * out_stride + n;
            yp[0] = s0; yp[1] = s1; yp[2] = s2; yp[3] = s3;
        }
    }
    for (; n < tile_n; n++) {
        const float *wp = wf + (size_t)n * K;
        const float bn = bias ? bias[n] : 0.0f;
        for (int ti = 0; ti < cnt; ti++) {
            const float *xp = x_batch + (size_t)ti * K;
            float sum = bn;
            for (int k = 0; k < K; k++) sum += xp[k] * wp[k];
            out_base[(size_t)ti * out_stride + n] = sum;
        }
    }
}

IRAM_ATTR void dw_conv_acc_row(const float * __restrict src, const float * __restrict wp,
                               int C, float * __restrict tmp) {
    for (int c = 0; c < C; c += 4) {
        tmp[c + 0] += src[c + 0] * wp[c + 0];
        tmp[c + 1] += src[c + 1] * wp[c + 1];
        tmp[c + 2] += src[c + 2] * wp[c + 2];
        tmp[c + 3] += src[c + 3] * wp[c + 3];
    }
}

}  // namespace

RotaryTable::RotaryTable(int n, float pos_scale, float pos_offset) : cos_tab((size_t)n * ROTARY), sin_tab((size_t)n * ROTARY), len(n) {
    constexpr float LN10000 = 9.210340371976184f;
    float inv_freq[ROTARY];
    for (int i = 0; i < ROTARY; i++) {
        inv_freq[i] = fast_expf(-((2.0f * (float)i) / (float)(2 * ROTARY)) * LN10000);
    }
    for (int t = 0; t < n; t++) {
        float pos = (float)t * pos_scale + pos_offset;
        float *cp = cos_tab.data() + (size_t)t * ROTARY;
        float *sp = sin_tab.data() + (size_t)t * ROTARY;
        for (int i = 0; i < ROTARY; i++) {
            float s, c;
            fast_sincosf(pos * inv_freq[i], &s, &c);
            cp[i] = c;
            sp[i] = s;
        }
    }
}

void layer_norm(const float *x, float *out, int T, int C, const float *w, const float *b) {
    alignas(16) float w_s[256], b_s[256];
    const float *wp = w, *bp = b;
    if (C <= 256) {
        std::memcpy(w_s, w, (size_t)C * sizeof(float));
        std::memcpy(b_s, b, (size_t)C * sizeof(float));
        wp = w_s; bp = b_s;
    }
    parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
        const float inv_c = 1.0f / (float)C;
        alignas(16) float src_s[256], dst_s[256];
        for (int t = t0; t < t1; t++) {
            const float *src = x + (size_t)t * C;
            float *dst = out + (size_t)t * C;
            if (C <= 256) {
                std::memcpy(src_s, src, (size_t)C * sizeof(float));
                layer_norm_row(src_s, dst_s, C, inv_c, wp, bp);
                std::memcpy(dst, dst_s, (size_t)C * sizeof(float));
            } else {
                layer_norm_row(src, dst, C, inv_c, wp, bp);
            }
        }
    });
}

void layer_norm_quant_sym(const float *x, int T, int C, const float *w, const float *b,
                          int8_t *out_q, float *out_s) {
    alignas(16) float w_s[256], b_s[256];
    std::memcpy(w_s, w, (size_t)C * sizeof(float));
    std::memcpy(b_s, b, (size_t)C * sizeof(float));
    parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
        const float inv_c = 1.0f / (float)C;
        alignas(16) float src_s[256], tmp[256];
        alignas(16) int8_t q_s[256];
        for (int t = t0; t < t1; t++) {
            std::memcpy(src_s, x + (size_t)t * C, (size_t)C * sizeof(float));
            layer_norm_row(src_s, tmp, C, inv_c, w_s, b_s);
            out_s[t] = quantize_row_s8(tmp, C, C, q_s);
            std::memcpy(out_q + (size_t)t * C, q_s, (size_t)C);
        }
    });
}

void layer_norm_dw_conv1d_quant_sym(const float *x, int T, int C,
                                    const float *ln_w, const float *ln_b,
                                    const TensorView &dw_w, const float *dw_b,
                                    int8_t *out_q, float *out_s, int out_step, int out_phase,
                                    bool half_rate_dw) {
    const int K_orig = dw_w.cols;  // 7
    const float *wf = dw_w.f32();
    alignas(16) float ln_ws[192], ln_bs[192], dw_bs[192], w_kc[7 * 192];
    int K = K_orig;
    if (half_rate_dw && K_orig == 7) {
        // 半フレームレート (T/2) 用に 7-tap 学習済みカーネルを物理時間軸一致の 5-tap へ厳密畳み込み
        K = 5;
        for (int c = 0; c < C; c++) {
            ln_ws[c] = ln_w[c];
            ln_bs[c] = ln_b[c];
            dw_bs[c] = dw_b[c];
            const float *wc = wf + c * 7;
            w_kc[0 * C + c] = 0.5f * wc[0];
            w_kc[1 * C + c] = 0.5f * wc[0] + wc[1] + 0.5f * wc[2];
            w_kc[2 * C + c] = 0.5f * wc[2] + wc[3] + 0.5f * wc[4];
            w_kc[3 * C + c] = 0.5f * wc[4] + wc[5] + 0.5f * wc[6];
            w_kc[4 * C + c] = 0.5f * wc[6];
        }
    } else {
        for (int c = 0; c < C; c++) {
            ln_ws[c] = ln_w[c];
            ln_bs[c] = ln_b[c];
            dw_bs[c] = dw_b[c];
            for (int k = 0; k < K; k++) w_kc[k * C + c] = wf[c * K + k];
        }
    }
    const int pad = K / 2;  // 3 (full) or 2 (half_rate_dw)

    if (out_step == 2 && T > 4) {
        const int ph = out_phase & 1;
        const int T_out = (T - ph + 1) / 2;
        parallel_for_chunks(T_out, balanced_chunk(T_out, 16), [&](int e0, int e1) {
            const float inv_c = 1.0f / (float)C;
            alignas(16) float ring[8][192];  // 6 KB L1 SRAM リングバッファ
            alignas(16) float src_s[192], tmp[192];
            alignas(16) int8_t q_s[192];

            int s_prev_end = -1;
            for (int e = e0; e < e1; e++) {
                int t = e * 2 + ph;
                int s_lo = std::max(0, t - pad);
                int s_hi = std::min(T - 1, t + pad);
                int s_start = (s_prev_end < s_lo) ? s_lo : (s_prev_end + 1);
                for (int s = s_start; s <= s_hi; s++) {
                    std::memcpy(src_s, x + (size_t)s * C, (size_t)C * sizeof(float));
                    layer_norm_row(src_s, ring[s & 7], C, inv_c, ln_ws, ln_bs);
                }
                s_prev_end = s_hi;

                std::memcpy(tmp, dw_bs, (size_t)C * sizeof(float));
                for (int k = 0; k < K; k++) {
                    int s = t + k - pad;
                    if (s < 0 || s >= T) continue;
                    dw_conv_acc_row(ring[s & 7], w_kc + k * C, C, tmp);
                }
                out_s[e] = quantize_row_s8(tmp, C, C, q_s);
                std::memcpy(out_q + (size_t)e * C, q_s, (size_t)C);
            }
        });
        return;
    }

    parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
        const float inv_c = 1.0f / (float)C;
        alignas(16) float ring[8][192];  // 6 KB L1 SRAM リングバッファ
        alignas(16) float src_s[192], tmp[192];
        alignas(16) int8_t q_s[192];

        int s_init0 = std::max(0, t0 - pad);
        int s_init1 = std::min(T - 1, t0 + pad - 1);
        for (int s = s_init0; s <= s_init1; s++) {
            std::memcpy(src_s, x + (size_t)s * C, (size_t)C * sizeof(float));
            layer_norm_row(src_s, ring[s & 7], C, inv_c, ln_ws, ln_bs);
        }

        for (int t = t0; t < t1; t++) {
            int s_new = t + pad;
            if (s_new < T) {
                std::memcpy(src_s, x + (size_t)s_new * C, (size_t)C * sizeof(float));
                layer_norm_row(src_s, ring[s_new & 7], C, inv_c, ln_ws, ln_bs);
            }
            std::memcpy(tmp, dw_bs, (size_t)C * sizeof(float));
            for (int k = 0; k < K; k++) {
                int s = t + k - pad;
                if (s < 0 || s >= T) continue;
                dw_conv_acc_row(ring[s & 7], w_kc + k * C, C, tmp);
            }
            out_s[t] = quantize_row_s8(tmp, C, C, q_s);
            std::memcpy(out_q + (size_t)t * C, q_s, (size_t)C);
        }
    });
}

void add_inplace(float *dst, const float *src, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] += src[i];
}

void apply_gelu_inplace(float *x, size_t n) {
    const auto &lut = gelu_lut();
    for (size_t i = 0; i < n; i++) x[i] = lut(x[i]);
}

void embed_lookup(const TensorView &w, const int *ids, int T, float *out, bool accumulate) {
    const int C = w.cols;
    if (w.dtype == DTYPE_F32) {
        const float *wf = w.f32();
        for (int t = 0; t < T; t++) {
            const float *src = wf + (size_t)ids[t] * C;
            float *dst = out + (size_t)t * C;
            if (accumulate) {
                for (int i = 0; i < C; i++) dst[i] += src[i];
            } else {
                std::memcpy(dst, src, C * sizeof(float));
            }
        }
    } else if (w.dtype == DTYPE_Q8_BLK32) {
        const int8_t *wq = w.i8();
        const float *ws = w.scale;
        const int nblk = C / 32;
        for (int t = 0; t < T; t++) {
            int id = ids[t];
            const int8_t *src = wq + (size_t)id * C;
            const float *sp = ws + (size_t)id * nblk;
            float *dst = out + (size_t)t * C;
            if (accumulate) {
                for (int b = 0; b < nblk; b++) {
                    float s = sp[b];
                    for (int i = 0; i < 32; i++) dst[b * 32 + i] += (float)src[b * 32 + i] * s;
                }
            } else {
                for (int b = 0; b < nblk; b++) {
                    float s = sp[b];
                    for (int i = 0; i < 32; i++) dst[b * 32 + i] = (float)src[b * 32 + i] * s;
                }
            }
        }
    } else {
        const int8_t *wq = w.i8();
        const float *ws = w.scale;
        for (int t = 0; t < T; t++) {
            int id = ids[t];
            const int8_t *src = wq + (size_t)id * C;
            float s = ws[id];
            float *dst = out + (size_t)t * C;
            if (accumulate) {
                for (int i = 0; i < C; i++) dst[i] += (float)src[i] * s;
            } else {
                for (int i = 0; i < C; i++) dst[i] = (float)src[i] * s;
            }
        }
    }
}

void embed_add_broadcast(const TensorView &w, int id, int T, float *out) {
    const int C = w.cols;
    if (w.dtype == DTYPE_F32) {
        const float *src = w.f32() + (size_t)id * C;
        for (int t = 0; t < T; t++) {
            float *dst = out + (size_t)t * C;
            for (int i = 0; i < C; i++) dst[i] += src[i];
        }
    } else {
        const int8_t *src = w.i8() + (size_t)id * C;
        float s = w.scale[id];
        for (int t = 0; t < T; t++) {
            float *dst = out + (size_t)t * C;
            for (int i = 0; i < C; i++) dst[i] += (float)src[i] * s;
        }
    }
}

void linear_f32(const float *x, int T, const TensorView &w, const float *bias, float *out,
                int8_t *staging, size_t staging_bytes) {
    const int N = w.rows, K = w.cols;
    const float *wf = w.f32();
    const size_t row_bytes = (size_t)K * sizeof(float);
    const bool use_staging = (staging != nullptr && staging_bytes >= row_bytes && T >= 8);
    const int tile_rows = use_staging ? std::min(N, (int)(staging_bytes / row_bytes)) : N;

    for (int n0 = 0; n0 < N; n0 += tile_rows) {
        int tn = std::min(tile_rows, N - n0);
        const float *w_src = wf + (size_t)n0 * K;
        const float *w_tile = w_src;
        if (use_staging) {
            std::memcpy(staging, w_src, (size_t)tn * row_bytes);
            w_tile = reinterpret_cast<const float *>(staging);
        }
        const float *b_tile = bias ? (bias + n0) : nullptr;
        alignas(16) float b_sram[256];
        if (b_tile && tn <= 256) {
            std::memcpy(b_sram, b_tile, (size_t)tn * sizeof(float));
            b_tile = b_sram;
        }
        constexpr int F32_CHUNK = 8;
        parallel_for_chunks(T, balanced_chunk(T, F32_CHUNK), [&](int t0, int t1) {
            int cnt = t1 - t0;
            alignas(16) float xp_batch[F32_CHUNK * 256];
            if (K <= 256) {
                std::memcpy(xp_batch, x + (size_t)t0 * K, (size_t)cnt * K * sizeof(float));
                linear_f32_tile4(xp_batch, cnt, K, w_tile, b_tile, tn, out + (size_t)t0 * N + n0, N);
            } else {
                linear_f32_tile4(x + (size_t)t0 * K, cnt, K, w_tile, b_tile, tn, out + (size_t)t0 * N + n0, N);
            }
        });
    }
}

void matmul_packed(const int8_t *x_q, const float *x_scale, const float *x_mid, int T,
                   const TensorView &w, const float *bias, float *out, int out_stride,
                   int8_t *staging, size_t staging_bytes,
                   int row_offset, int row_count, bool add_to_out) {
    const int K_pad = w.cols_pad;
    const int N = (row_count < 0) ? w.rows : row_count;
    const int N_pad = align16(N);
    const int block_off = row_offset / 16;
    const float *rs_ptr = (x_mid && w.row_sum) ? (w.row_sum + row_offset) : nullptr;
    const float *b_ptr = bias ? (bias + row_offset) : nullptr;

    if (w.dtype == DTYPE_Q4_PACKED && w.group_size == K_pad) {
        const size_t blk_bytes = (size_t)K_pad * 8;
        matmul_q4_row_packed(x_q, x_scale, x_mid, T, K_pad,
                             w.u8() + (size_t)block_off * blk_bytes,
                             w.scale + row_offset, w.scale + w.rows_pad + row_offset,
                             rs_ptr, b_ptr, N, N_pad,
                             out, out_stride, staging, staging_bytes, add_to_out);
    } else if (w.dtype == DTYPE_Q4_PACKED) {
        const int G = w.group_size;
        const int n_groups = K_pad / G;
        const size_t blk_bytes = (size_t)n_groups * (size_t)G * 8;
        const size_t blk_sm_u16 = (size_t)n_groups * 32;
        matmul_q4_packed(x_q, x_scale, x_mid, T, K_pad, G,
                         w.u8() + (size_t)block_off * blk_bytes,
                         w.scale_f16() + (size_t)block_off * blk_sm_u16,
                         rs_ptr, b_ptr, N, N_pad,
                         out, out_stride, staging, staging_bytes, add_to_out);
    } else {
        const int8_t *w_ptr = w.i8() + (size_t)block_off * K_pad * 16;
        matmul_q8_packed(x_q, x_scale, x_mid, T, K_pad,
                         w_ptr, w.scale + row_offset, rs_ptr, b_ptr, N, N_pad,
                         out, out_stride, staging, staging_bytes, add_to_out);
    }
}

void matmul_fused_act_quant(const int8_t *x_q, const float *x_scale, const float *x_mid, int T,
                            const TensorView &w, const float *bias, ActKind act,
                            int8_t *out_q, float *out_scale, float *out_mid,
                            int8_t *staging, size_t staging_bytes) {
    const int K_pad = w.cols_pad;
    const int N = w.rows;
    const float *rs_ptr = (x_mid && w.row_sum) ? w.row_sum : nullptr;
    if (w.dtype == DTYPE_Q4_PACKED && w.group_size == K_pad) {
        matmul_q4_row_fused_act_quant(x_q, x_scale, x_mid, T, K_pad,
                                      w.u8(), w.scale, w.scale + w.rows_pad, rs_ptr, bias,
                                      N, act, out_q, out_scale, out_mid, staging, staging_bytes);
    } else if (w.dtype == DTYPE_Q4_PACKED) {
        matmul_q4_fused_act_quant(x_q, x_scale, x_mid, T, K_pad, w.group_size,
                                  w.u8(), w.scale_f16(), rs_ptr, bias,
                                  N, act, out_q, out_scale, out_mid, staging, staging_bytes);
    } else {
        matmul_q8_fused_act_quant(x_q, x_scale, x_mid, T, K_pad,
                                  w.i8(), w.scale, rs_ptr, bias,
                                  N, act, out_q, out_scale, out_mid, staging, staging_bytes);
    }
}

void linear_q8(const float *x, int T, const TensorView &w, const float *bias, float *out,
               int8_t *staging, size_t staging_bytes,
               int row_offset, int row_count, bool asym, bool add_to_out) {
    if (w.dtype == DTYPE_F32) {
        linear_f32(x, T, w, bias, out, staging, staging_bytes);
        return;
    }
    const int K = w.cols;
    const int K_pad = w.cols_pad;
    const int N = (row_count < 0) ? w.rows : row_count;

    AlignedBuf<int8_t> x_q((size_t)T * K_pad, false);
    AlignedBuf<float> x_s((size_t)T, false);
    AlignedBuf<float> x_m;
    if (asym) x_m.reset((size_t)T, false);

    parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
        for (int t = t0; t < t1; t++) {
            if (asym) x_s[t] = quantize_row_asym_s8(x + (size_t)t * K, K, K_pad, x_q.data() + (size_t)t * K_pad, &x_m[t]);
            else x_s[t] = quantize_row_s8(x + (size_t)t * K, K, K_pad, x_q.data() + (size_t)t * K_pad);
        }
    });

    matmul_packed(x_q.data(), x_s.data(), asym ? x_m.data() : nullptr, T,
                  w, bias, out, N, staging, staging_bytes, row_offset, row_count, add_to_out);
}

void conv1d_k3_q8(const float *x, int T, int in_c, const TensorView &w, const float *bias,
                  float *out, int8_t *staging, size_t staging_bytes) {
    AlignedBuf<float> col((size_t)T * 3 * in_c);
    std::memset(col.data(), 0, (size_t)T * 3 * in_c * sizeof(float));
    for (int t = 0; t < T; t++) {
        float *dst = col.data() + (size_t)t * 3 * in_c;
        if (t > 0) std::memcpy(dst, x + (size_t)(t - 1) * in_c, in_c * sizeof(float));
        std::memcpy(dst + in_c, x + (size_t)t * in_c, in_c * sizeof(float));
        if (t + 1 < T) std::memcpy(dst + 2 * in_c, x + (size_t)(t + 1) * in_c, in_c * sizeof(float));
    }
    linear_q8(col.data(), T, w, bias, out, staging, staging_bytes, 0, -1, false, false);
}

std::vector<int> argmax_rows(const float *m, int T, int C) {
    std::vector<int> out(T);
    for (int t = 0; t < T; t++) {
        const float *p = m + (size_t)t * C;
        int best = 0;
        float best_v = p[0];
        for (int c = 1; c < C; c++) {
            if (p[c] > best_v) best_v = p[c], best = c;
        }
        out[t] = best;
    }
    return out;
}

float rise(float x) {
    return 0.5f - 0.5f * fast_cosf(3.14159265358979323846f * std::min(std::max(x, 0.f), 1.f));
}

}  // namespace detail
}  // namespace chibi
