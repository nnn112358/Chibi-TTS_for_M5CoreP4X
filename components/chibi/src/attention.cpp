// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#include "attention.h"

#include <cmath>
#include <cstring>

namespace chibi {
namespace detail {

namespace {

// FlashAttention-2 タイル用オンライン Softmax + V-scale 融合 + 非対称 int8 量子化
// 返り値: タイル全体が無視可能なら false（V 積和スキップ）
IRAM_ATTR bool sdpa_tile_softmax_quant(const int32_t * __restrict acc_k, const float * __restrict k_s,
                                       const float * __restrict v_s, float qs_scaled,
                                       int bk_cnt, int bk_pad, bool first_tile, float m_old,
                                       const ExpNegLut &elut, float * __restrict scores, int8_t * __restrict p_q,
                                       float &m_new, float &alpha, float &l_tile, float &pw_scale) {
    float m_tile = -1e30f;
    int k = 0;
    for (; k + 4 <= bk_cnt; k += 4) {
        float sc0 = (float)acc_k[k + 0] * (qs_scaled * k_s[k + 0]);
        float sc1 = (float)acc_k[k + 1] * (qs_scaled * k_s[k + 1]);
        float sc2 = (float)acc_k[k + 2] * (qs_scaled * k_s[k + 2]);
        float sc3 = (float)acc_k[k + 3] * (qs_scaled * k_s[k + 3]);
        scores[k + 0] = sc0; scores[k + 1] = sc1; scores[k + 2] = sc2; scores[k + 3] = sc3;
        m_tile = std::fmax(m_tile, std::fmax(std::fmax(sc0, sc1), std::fmax(sc2, sc3)));
    }
    for (; k < bk_cnt; k++) {
        float sc = (float)acc_k[k] * (qs_scaled * k_s[k]);
        scores[k] = sc;
        m_tile = std::fmax(m_tile, sc);
    }

    if (first_tile) {
        m_new = m_tile;
        alpha = 0.0f;
    } else {
        m_new = std::fmax(m_old, m_tile);
        if (m_tile - m_new <= ExpNegLut::XMIN) {
            alpha = 1.0f;
            l_tile = 0.0f;
            pw_scale = 0.0f;
            return false;
        }
        float dm = m_old - m_new;
        alpha = (dm <= ExpNegLut::XMIN) ? 0.0f : elut(dm);
    }

    const float *etab = elut.tab;
    const float bias_off = -ExpNegLut::XMIN;
    const float inv_step = ExpNegLut::INV_STEP;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    float max_pw = 0.0f;
    k = 0;
    for (; k + 4 <= bk_cnt; k += 4) {
        float x0 = std::fmax(scores[k + 0] - m_new, ExpNegLut::XMIN);
        float x1 = std::fmax(scores[k + 1] - m_new, ExpNegLut::XMIN);
        float x2 = std::fmax(scores[k + 2] - m_new, ExpNegLut::XMIN);
        float x3 = std::fmax(scores[k + 3] - m_new, ExpNegLut::XMIN);
        float e0 = etab[(int)((x0 + bias_off) * inv_step + 0.5f)];
        float e1 = etab[(int)((x1 + bias_off) * inv_step + 0.5f)];
        float e2 = etab[(int)((x2 + bias_off) * inv_step + 0.5f)];
        float e3 = etab[(int)((x3 + bias_off) * inv_step + 0.5f)];
        sum0 += e0; sum1 += e1; sum2 += e2; sum3 += e3;
        float pw0 = e0 * v_s[k + 0], pw1 = e1 * v_s[k + 1];
        float pw2 = e2 * v_s[k + 2], pw3 = e3 * v_s[k + 3];
        scores[k + 0] = pw0; scores[k + 1] = pw1; scores[k + 2] = pw2; scores[k + 3] = pw3;
        max_pw = std::fmax(max_pw, std::fmax(std::fmax(pw0, pw1), std::fmax(pw2, pw3)));
    }
    l_tile = (sum0 + sum1) + (sum2 + sum3);
    for (; k < bk_cnt; k++) {
        float x = std::fmax(scores[k] - m_new, ExpNegLut::XMIN);
        float e = etab[(int)((x + bias_off) * inv_step + 0.5f)];
        l_tile += e;
        float pw = e * v_s[k];
        scores[k] = pw;
        max_pw = std::fmax(max_pw, pw);
    }

    if (max_pw <= 0.0f || l_tile <= 0.0f) {
        pw_scale = 0.0f;
        return false;
    }
    float pw_inv = 254.0f / max_pw;
    k = 0;
    for (; k + 4 <= bk_cnt; k += 4) {
        int q0 = (int)(scores[k + 0] * pw_inv + 0.5f) - 127;
        int q1 = (int)(scores[k + 1] * pw_inv + 0.5f) - 127;
        int q2 = (int)(scores[k + 2] * pw_inv + 0.5f) - 127;
        int q3 = (int)(scores[k + 3] * pw_inv + 0.5f) - 127;
        p_q[k + 0] = (int8_t)(q0 > 127 ? 127 : q0);
        p_q[k + 1] = (int8_t)(q1 > 127 ? 127 : q1);
        p_q[k + 2] = (int8_t)(q2 > 127 ? 127 : q2);
        p_q[k + 3] = (int8_t)(q3 > 127 ? 127 : q3);
    }
    for (; k < bk_cnt; k++) {
        int qv = (int)(scores[k] * pw_inv + 0.5f) - 127;
        p_q[k] = (int8_t)(qv > 127 ? 127 : qv);
    }
    for (int j = bk_cnt; j < bk_pad; j++) p_q[j] = 0;
    pw_scale = max_pw / 254.0f;
    return true;
}

// 単一パス用 Softmax + V-scale 融合 + 非対称 int8 量子化
IRAM_ATTR float sdpa_softmax_quant(const int32_t * __restrict acc_k, const float * __restrict k_s,
                                   const float * __restrict v_s, float qs_scaled, int Tk, int Tk_pad,
                                   const ExpNegLut &elut, float * __restrict scores, int8_t * __restrict p_q) {
    float max_score = -1e30f;
    int k = 0;
    for (; k + 4 <= Tk; k += 4) {
        float sc0 = (float)acc_k[k + 0] * (qs_scaled * k_s[k + 0]);
        float sc1 = (float)acc_k[k + 1] * (qs_scaled * k_s[k + 1]);
        float sc2 = (float)acc_k[k + 2] * (qs_scaled * k_s[k + 2]);
        float sc3 = (float)acc_k[k + 3] * (qs_scaled * k_s[k + 3]);
        scores[k + 0] = sc0; scores[k + 1] = sc1; scores[k + 2] = sc2; scores[k + 3] = sc3;
        max_score = std::fmax(max_score, std::fmax(std::fmax(sc0, sc1), std::fmax(sc2, sc3)));
    }
    for (; k < Tk; k++) {
        float sc = (float)acc_k[k] * (qs_scaled * k_s[k]);
        scores[k] = sc;
        max_score = std::fmax(max_score, sc);
    }

    const float *etab = elut.tab;
    const float bias_off = -ExpNegLut::XMIN;
    const float inv_step = ExpNegLut::INV_STEP;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    float max_pw = 0.0f;
    k = 0;
    for (; k + 4 <= Tk; k += 4) {
        float x0 = std::fmax(scores[k + 0] - max_score, ExpNegLut::XMIN);
        float x1 = std::fmax(scores[k + 1] - max_score, ExpNegLut::XMIN);
        float x2 = std::fmax(scores[k + 2] - max_score, ExpNegLut::XMIN);
        float x3 = std::fmax(scores[k + 3] - max_score, ExpNegLut::XMIN);
        float e0 = etab[(int)((x0 + bias_off) * inv_step + 0.5f)];
        float e1 = etab[(int)((x1 + bias_off) * inv_step + 0.5f)];
        float e2 = etab[(int)((x2 + bias_off) * inv_step + 0.5f)];
        float e3 = etab[(int)((x3 + bias_off) * inv_step + 0.5f)];
        sum0 += e0; sum1 += e1; sum2 += e2; sum3 += e3;
        float pw0 = e0 * v_s[k + 0], pw1 = e1 * v_s[k + 1];
        float pw2 = e2 * v_s[k + 2], pw3 = e3 * v_s[k + 3];
        scores[k + 0] = pw0; scores[k + 1] = pw1; scores[k + 2] = pw2; scores[k + 3] = pw3;
        max_pw = std::fmax(max_pw, std::fmax(std::fmax(pw0, pw1), std::fmax(pw2, pw3)));
    }
    float sum_exp = (sum0 + sum1) + (sum2 + sum3);
    for (; k < Tk; k++) {
        float x = std::fmax(scores[k] - max_score, ExpNegLut::XMIN);
        float e = etab[(int)((x + bias_off) * inv_step + 0.5f)];
        sum_exp += e;
        float pw = e * v_s[k];
        scores[k] = pw;
        max_pw = std::fmax(max_pw, pw);
    }

    if (max_pw <= 0.0f || sum_exp <= 0.0f) {
        for (int j = 0; j < Tk; j++) p_q[j] = -127;
        for (int j = Tk; j < Tk_pad; j++) p_q[j] = 0;
        return 0.0f;
    }
    float pw_inv = 254.0f / max_pw;
    k = 0;
    for (; k + 4 <= Tk; k += 4) {
        int q0 = (int)(scores[k + 0] * pw_inv + 0.5f) - 127;
        int q1 = (int)(scores[k + 1] * pw_inv + 0.5f) - 127;
        int q2 = (int)(scores[k + 2] * pw_inv + 0.5f) - 127;
        int q3 = (int)(scores[k + 3] * pw_inv + 0.5f) - 127;
        p_q[k + 0] = (int8_t)(q0 > 127 ? 127 : q0);
        p_q[k + 1] = (int8_t)(q1 > 127 ? 127 : q1);
        p_q[k + 2] = (int8_t)(q2 > 127 ? 127 : q2);
        p_q[k + 3] = (int8_t)(q3 > 127 ? 127 : q3);
    }
    for (; k < Tk; k++) {
        int qv = (int)(scores[k] * pw_inv + 0.5f) - 127;
        p_q[k] = (int8_t)(qv > 127 ? 127 : qv);
    }
    for (int j = Tk; j < Tk_pad; j++) p_q[j] = 0;
    return max_pw / (254.0f * sum_exp);
}

}  // namespace

void attention_q8_prequant(const int8_t *q_in_q, const float *q_in_s, int Tq,
                           const float *kv_src, int Tk,
                           int C, int heads,
                           const TensorView &in_w, const float *in_b,
                           const TensorView &out_w, const float *out_b,
                           const RotaryTable *rot,
                           float *out,
                           int8_t *staging, size_t staging_bytes,
                           bool fp32_sdpa, bool add_to_out,
                           int kv_step) {
    const int D = C / heads;
    const int D_chunks = D / 16;
    const int step = (kv_step > 1 && Tk > kv_step * 16) ? kv_step : 1;
    const int Tk_eff = (step == 1) ? Tk : ((Tk - 1) / step + 1);
    const int Tk_pad = align16(Tk_eff);
    const int Tk_blocks = Tk_pad / 16;
    const float inv_sqrt_d = 1.0f / std::sqrt((float)D);
    const bool self_attn = (kv_src == nullptr);
    const bool half_q = (!fp32_sdpa && step == 2 && Tq > 4);
    const int Tq_eff = half_q ? ((Tq + 1) / 2) : Tq;
    const bool pre_halved_qkv = (self_attn && half_q && (C % 16 == 0));

    AlignedBuf<float> q_buf, kv_buf;
    const float *q_ptr = nullptr, *k_ptr = nullptr, *v_ptr = nullptr;
    int q_stride = 0, kv_stride = 0;

    auto matmul_in = [&](const int8_t *xq, const float *xs, int T_rows, int row_off, int N_out, float *dst, int dst_stride) {
        matmul_packed(xq, xs, nullptr, T_rows, in_w, in_b, dst, dst_stride,
                      staging, staging_bytes, row_off, N_out, false);
    };

    if (pre_halved_qkv) {
        // FAST モード最適化: Q は偶数フレームのみ、K/V は隣接 2 フレーム平均入力に対して射影（計算量・PSRAM 半減）
        AlignedBuf<int8_t> q_even_q((size_t)Tq_eff * in_w.cols_pad);
        AlignedBuf<float>  q_even_s((size_t)Tq_eff);
        AlignedBuf<int8_t> kv_pool_q((size_t)Tk_eff * in_w.cols_pad);
        AlignedBuf<float>  kv_pool_s((size_t)Tk_eff);
        const int K_pad = in_w.cols_pad;
        parallel_for_chunks(Tk_eff, balanced_chunk(Tk_eff, 32), [&](int e0, int e1) {
            alignas(16) float tmp_pool[256];
            for (int e = e0; e < e1; e++) {
                int t0 = e * 2;
                const int8_t *r0 = q_in_q + (size_t)t0 * K_pad;
                float s0 = q_in_s[t0];
                std::memcpy(q_even_q.data() + (size_t)e * K_pad, r0, (size_t)K_pad);
                q_even_s[e] = s0;
                if (t0 + 1 < Tk) {
                    const int8_t *r1 = q_in_q + (size_t)(t0 + 1) * K_pad;
                    float s1 = q_in_s[t0 + 1];
                    float hs0 = 0.5f * s0, hs1 = 0.5f * s1;
                    for (int c = 0; c < C; c += 4) {
                        tmp_pool[c + 0] = (float)r0[c + 0] * hs0 + (float)r1[c + 0] * hs1;
                        tmp_pool[c + 1] = (float)r0[c + 1] * hs0 + (float)r1[c + 1] * hs1;
                        tmp_pool[c + 2] = (float)r0[c + 2] * hs0 + (float)r1[c + 2] * hs1;
                        tmp_pool[c + 3] = (float)r0[c + 3] * hs0 + (float)r1[c + 3] * hs1;
                    }
                    kv_pool_s[e] = quantize_row_s8(tmp_pool, C, K_pad, kv_pool_q.data() + (size_t)e * K_pad);
                } else {
                    std::memcpy(kv_pool_q.data() + (size_t)e * K_pad, r0, (size_t)K_pad);
                    kv_pool_s[e] = s0;
                }
            }
        });

        q_buf.reset((size_t)Tq_eff * C);
        kv_buf.reset((size_t)Tk_eff * 2 * C);
        matmul_in(q_even_q.data(), q_even_s.data(), Tq_eff, 0, C, q_buf.data(), C);
        matmul_in(kv_pool_q.data(), kv_pool_s.data(), Tk_eff, C, 2 * C, kv_buf.data(), 2 * C);
        q_ptr = q_buf.data();
        k_ptr = kv_buf.data();
        v_ptr = kv_buf.data() + C;
        q_stride = C;
        kv_stride = 2 * C;
    } else if (self_attn) {
        q_buf.reset((size_t)Tq * 3 * C);
        matmul_in(q_in_q, q_in_s, Tq, 0, 3 * C, q_buf.data(), 3 * C);
        q_ptr = q_buf.data();
        k_ptr = q_buf.data() + C;
        v_ptr = q_buf.data() + 2 * C;
        q_stride = kv_stride = 3 * C;
    } else {
        q_buf.reset((size_t)Tq * C);
        kv_buf.reset((size_t)Tk * 2 * C);
        matmul_in(q_in_q, q_in_s, Tq, 0, C, q_buf.data(), C);
        linear_q8(kv_src, Tk, in_w, in_b, kv_buf.data(), staging, staging_bytes, C, 2 * C, false, false);
        q_ptr = q_buf.data();
        k_ptr = kv_buf.data();
        v_ptr = kv_buf.data() + C;
        q_stride = C;
        kv_stride = 2 * C;
    }

    AlignedBuf<float> ctx((size_t)Tq_eff * C);

    if (fp32_sdpa) {
        auto run_heads_fp32 = [&](int h0, int h1) {
            AlignedBuf<float> scores((size_t)Tk, false);
            for (int h = h0; h < h1; h++) {
                const int h_off = h * D;
                for (int t = 0; t < Tq; t++) {
                    const float *qp = q_ptr + (size_t)t * q_stride + h_off;
                    float max_s = -1e30f;
                    for (int k = 0; k < Tk; k++) {
                        const float *kp = k_ptr + (size_t)k * kv_stride + h_off;
                        float dot = 0.0f;
                        for (int d = 0; d < D; d++) dot += qp[d] * kp[d];
                        float sc = dot * inv_sqrt_d;
                        scores[k] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    float sum_e = 0.0f;
                    for (int k = 0; k < Tk; k++) {
                        float e = fast_expf(scores[k] - max_s);
                        scores[k] = e;
                        sum_e += e;
                    }
                    float inv_s = 1.0f / sum_e;
                    float *dst = ctx.data() + (size_t)t * C + h_off;
                    std::memset(dst, 0, D * sizeof(float));
                    for (int k = 0; k < Tk; k++) {
                        float w = scores[k] * inv_s;
                        const float *vp = v_ptr + (size_t)k * kv_stride + h_off;
                        for (int d = 0; d < D; d++) dst[d] += w * vp[d];
                    }
                }
            }
        };
        int half_h = heads / 2;
        parallel_pair([&]() { run_heads_fp32(0, half_h); },
                      [&]() { run_heads_fp32(half_h, heads); });
        linear_q8(ctx.data(), Tq, out_w, out_b, out, staging, staging_bytes, 0, -1, false, add_to_out);
        return;
    }

    constexpr int FLASH_BK = 256;
    const bool use_flash_tile = (Tk_eff > FLASH_BK);
    const size_t half_staging = (staging_bytes / 2) & ~size_t(31);
    const bool use_pie = pie_is_enabled();
    float *ctx_ptr = ctx.data();

    const size_t sz_qq = ((size_t)Tq_eff * D + 15) & ~size_t(15);
    const size_t sz_qs = ((size_t)Tq_eff * sizeof(float) + 15) & ~size_t(15);
    const size_t sz_kp = ((size_t)Tk_blocks * D * 16 + 15) & ~size_t(15);
    const size_t sz_ks = ((size_t)Tk_pad * sizeof(float) + 15) & ~size_t(15);
    const size_t sz_vp = ((size_t)D_chunks * Tk_pad * 16 + 15) & ~size_t(15);
    const size_t sz_vs = ((size_t)Tk_pad * sizeof(float) + 15) & ~size_t(15);
    const size_t need_per_core = sz_qq + sz_qs + sz_kp + sz_ks + sz_vp + sz_vs;
    const bool use_sram_half = (!use_flash_tile && staging != nullptr && need_per_core <= half_staging);

    const size_t tile_kp_sz = ((size_t)(FLASH_BK / 16) * D * 16 + 15) & ~size_t(15);
    const size_t tile_ks_sz = ((size_t)FLASH_BK * sizeof(float) + 15) & ~size_t(15);
    const size_t tile_vp_sz = ((size_t)D_chunks * FLASH_BK * 16 + 15) & ~size_t(15);
    const size_t tile_vs_sz = ((size_t)FLASH_BK * sizeof(float) + 15) & ~size_t(15);
    const size_t tile_arena_need = tile_kp_sz + tile_ks_sz + tile_vp_sz + tile_vs_sz;
    const bool use_sram_tile = (use_flash_tile && staging != nullptr && tile_arena_need <= half_staging);

    auto run_heads = [&](int core_slot, int h0, int h1) {
        const auto &elut = exp_neg_lut();
        const float *rot_c = rot ? rot->cos_tab.data() : nullptr;
        const float *rot_s = rot ? rot->sin_tab.data() : nullptr;
        alignas(16) int8_t tmp_kv[64];
        alignas(16) float tmp_f[64];
        alignas(16) float tmp_f2[64];

        auto pack_q_all = [&](int h_off, int8_t *q_q_out, float *q_s_out) {
            const int q_step = half_q ? 2 : 1;
            for (int qe = 0; qe < Tq_eff; qe++) {
                int t_rot = qe * q_step;
                int t_src = pre_halved_qkv ? qe : t_rot;
                std::memcpy(tmp_f, q_ptr + (size_t)t_src * q_stride + h_off, (size_t)D * sizeof(float));
                if (rot_c) apply_rotary_vec(tmp_f, rot_c + (size_t)t_rot * ROTARY, rot_s + (size_t)t_rot * ROTARY);
                q_s_out[qe] = quantize_row_s8(tmp_f, D, D, q_q_out + (size_t)qe * D);
            }
        };

        auto pack_kv_range = [&](int h_off, int ke0, int bk_cnt, int bk_pad, int bk_blocks,
                                 int8_t *k_pack_p, float *k_s_p, int8_t *v_pack_p, float *v_s_p,
                                 int32_t *v_col_sum) {
            std::memset(k_pack_p, 0, (size_t)bk_blocks * D * 16);
            std::memset(k_s_p, 0, (size_t)bk_pad * sizeof(float));
            for (int i = 0; i < bk_cnt; i++) {
                int ke = ke0 + i;
                int k = ke * step;
                if (pre_halved_qkv) {
                    std::memcpy(tmp_f, k_ptr + (size_t)ke * kv_stride + h_off, (size_t)D * sizeof(float));
                    if (rot_c) {
                        if (k + 1 < Tk) {
                            apply_rotary_avg_vec(tmp_f,
                                                 rot_c + (size_t)k * ROTARY, rot_s + (size_t)k * ROTARY,
                                                 rot_c + (size_t)(k + 1) * ROTARY, rot_s + (size_t)(k + 1) * ROTARY);
                        } else {
                            apply_rotary_vec(tmp_f, rot_c + (size_t)k * ROTARY, rot_s + (size_t)k * ROTARY);
                        }
                    }
                } else {
                    std::memcpy(tmp_f, k_ptr + (size_t)k * kv_stride + h_off, (size_t)D * sizeof(float));
                    if (rot_c) apply_rotary_vec(tmp_f, rot_c + (size_t)k * ROTARY, rot_s + (size_t)k * ROTARY);
                    if (step == 2 && k + 1 < Tk) {
                        std::memcpy(tmp_f2, k_ptr + (size_t)(k + 1) * kv_stride + h_off, (size_t)D * sizeof(float));
                        if (rot_c) apply_rotary_vec(tmp_f2, rot_c + (size_t)(k + 1) * ROTARY, rot_s + (size_t)(k + 1) * ROTARY);
                        for (int d = 0; d < D; d += 4) {
                            tmp_f[d + 0] = 0.5f * (tmp_f[d + 0] + tmp_f2[d + 0]);
                            tmp_f[d + 1] = 0.5f * (tmp_f[d + 1] + tmp_f2[d + 1]);
                            tmp_f[d + 2] = 0.5f * (tmp_f[d + 2] + tmp_f2[d + 2]);
                            tmp_f[d + 3] = 0.5f * (tmp_f[d + 3] + tmp_f2[d + 3]);
                        }
                    }
                }
                k_s_p[i] = quantize_row_s8(tmp_f, D, D, tmp_kv);
                int kb = i >> 4, ko = i & 15;
                int8_t *dst_blk = k_pack_p + (size_t)kb * D * 16 + ko;
                for (int d = 0; d < D; d += 4) {
                    dst_blk[(d + 0) * 16] = tmp_kv[d + 0];
                    dst_blk[(d + 1) * 16] = tmp_kv[d + 1];
                    dst_blk[(d + 2) * 16] = tmp_kv[d + 2];
                    dst_blk[(d + 3) * 16] = tmp_kv[d + 3];
                }
            }

            std::memset(v_pack_p, 0, (size_t)D_chunks * bk_pad * 16);
            std::memset(v_s_p, 0, (size_t)bk_pad * sizeof(float));
            std::memset(v_col_sum, 0, (size_t)D * sizeof(int32_t));
            for (int i = 0; i < bk_cnt; i++) {
                int ke = ke0 + i;
                int k = ke * step;
                if (pre_halved_qkv) {
                    std::memcpy(tmp_f, v_ptr + (size_t)ke * kv_stride + h_off, (size_t)D * sizeof(float));
                } else {
                    std::memcpy(tmp_f, v_ptr + (size_t)k * kv_stride + h_off, (size_t)D * sizeof(float));
                    if (step == 2 && k + 1 < Tk) {
                        std::memcpy(tmp_f2, v_ptr + (size_t)(k + 1) * kv_stride + h_off, (size_t)D * sizeof(float));
                        for (int d = 0; d < D; d += 4) {
                            tmp_f[d + 0] = 0.5f * (tmp_f[d + 0] + tmp_f2[d + 0]);
                            tmp_f[d + 1] = 0.5f * (tmp_f[d + 1] + tmp_f2[d + 1]);
                            tmp_f[d + 2] = 0.5f * (tmp_f[d + 2] + tmp_f2[d + 2]);
                            tmp_f[d + 3] = 0.5f * (tmp_f[d + 3] + tmp_f2[d + 3]);
                        }
                    }
                }
                v_s_p[i] = quantize_row_s8(tmp_f, D, D, tmp_kv);
                for (int d = 0; d < D; d += 4) {
                    v_col_sum[d + 0] += tmp_kv[d + 0];
                    v_col_sum[d + 1] += tmp_kv[d + 1];
                    v_col_sum[d + 2] += tmp_kv[d + 2];
                    v_col_sum[d + 3] += tmp_kv[d + 3];
                }
                for (int db = 0; db < D_chunks; db++) {
                    std::memcpy(v_pack_p + (size_t)db * bk_pad * 16 + (size_t)i * 16, tmp_kv + db * 16, 16);
                }
            }
        };

        if (use_flash_tile) {
            // FlashAttention-2 K/V タイル (BK=256, 34 KB SRAM / L1 常駐)
            AlignedBuf<uint8_t> tile_fb;
            uint8_t *t_arena = use_sram_tile
                                   ? (reinterpret_cast<uint8_t *>(staging) + core_slot * half_staging)
                                   : (tile_fb.reset(tile_arena_need, false), tile_fb.data());
            int8_t *k_pack_p = reinterpret_cast<int8_t *>(t_arena);
            float  *k_s_p    = reinterpret_cast<float  *>(t_arena + tile_kp_sz);
            int8_t *v_pack_p = reinterpret_cast<int8_t *>(t_arena + tile_kp_sz + tile_ks_sz);
            float  *v_s_p    = reinterpret_cast<float  *>(t_arena + tile_kp_sz + tile_ks_sz + tile_vp_sz);

            AlignedBuf<int8_t> q_q_head((size_t)Tq_eff * D, false);
            AlignedBuf<float>  q_s_head((size_t)Tq_eff, false);
            AlignedBuf<float>  m_row((size_t)Tq_eff, false);
            AlignedBuf<float>  l_row((size_t)Tq_eff, false);
            constexpr int Q_BATCH = 4;
            alignas(16) float   scores[FLASH_BK];
            alignas(16) int32_t acc_k_b[Q_BATCH * FLASH_BK];
            alignas(16) int8_t  p_q_b[Q_BATCH * FLASH_BK];
            alignas(16) int32_t acc_v_b[Q_BATCH * 64];

            for (int h = h0; h < h1; h++) {
                const int h_off = h * D;
                pack_q_all(h_off, q_q_head.data(), q_s_head.data());
                for (int qe = 0; qe < Tq_eff; qe++) {
                    m_row[qe] = -1e30f;
                    l_row[qe] = 0.0f;
                }

                for (int kb0 = 0; kb0 < Tk_eff; kb0 += FLASH_BK) {
                    const bool first_tile = (kb0 == 0);
                    const int bk_cnt = std::min(FLASH_BK, Tk_eff - kb0);
                    const int bk_pad = align16(bk_cnt);
                    const int bk_blocks = bk_pad / 16;
                    int32_t v_col_sum[64];
                    pack_kv_range(h_off, kb0, bk_cnt, bk_pad, bk_blocks,
                                  k_pack_p, k_s_p, v_pack_p, v_s_p, v_col_sum);

                    for (int qe0 = 0; qe0 < Tq_eff; qe0 += Q_BATCH) {
                        const int q_cnt = std::min(Q_BATCH, Tq_eff - qe0);
                        const int8_t *qq_b = q_q_head.data() + (size_t)qe0 * D;

                        if (use_pie) pie_gemm_s8_16_blk_mf(qq_b, k_pack_p, D_chunks, bk_blocks, q_cnt, acc_k_b);
                        else gemm_s8_16_blk_mf_c(qq_b, k_pack_p, D_chunks, bk_blocks, q_cnt, acc_k_b);

                        int act_idx[Q_BATCH];
                        float act_m[Q_BATCH], act_alpha[Q_BATCH], act_l[Q_BATCH], act_pw[Q_BATCH];
                        int n_act = 0;
                        for (int qi = 0; qi < q_cnt; qi++) {
                            const int qe = qe0 + qi;
                            float m_new = 0.0f, alpha = 0.0f, l_tile = 0.0f, pw_scale = 0.0f;
                            bool active = sdpa_tile_softmax_quant(acc_k_b + (size_t)qi * bk_pad, k_s_p, v_s_p,
                                                                  q_s_head[qe] * inv_sqrt_d,
                                                                  bk_cnt, bk_pad, first_tile, m_row[qe],
                                                                  elut, scores, p_q_b + (size_t)n_act * bk_pad,
                                                                  m_new, alpha, l_tile, pw_scale);
                            if (!active) {
                                if (first_tile) {
                                    std::memset(ctx_ptr + (size_t)qe * C + h_off, 0, (size_t)D * sizeof(float));
                                    m_row[qe] = m_new;
                                    l_row[qe] = 0.0f;
                                }
                                continue;
                            }
                            act_idx[n_act] = qe;
                            act_m[n_act] = m_new;
                            act_alpha[n_act] = alpha;
                            act_l[n_act] = l_tile;
                            act_pw[n_act] = pw_scale;
                            n_act++;
                        }
                        if (n_act == 0) continue;

                        if (use_pie) pie_gemm_s8_16_blk_mf(p_q_b, v_pack_p, bk_blocks, D_chunks, n_act, acc_v_b);
                        else gemm_s8_16_blk_mf_c(p_q_b, v_pack_p, bk_blocks, D_chunks, n_act, acc_v_b);

                        for (int ai = 0; ai < n_act; ai++) {
                            const int qe = act_idx[ai];
                            const float alpha = act_alpha[ai];
                            const float l_tile = act_l[ai];
                            const float pw_scale = act_pw[ai];
                            const int32_t *av = acc_v_b + (size_t)ai * D;
                            float *dst = ctx_ptr + (size_t)qe * C + h_off;
                            if (first_tile || alpha == 0.0f) {
                                for (int d = 0; d < D; d += 4) {
                                    dst[d + 0] = (float)(av[d + 0] + 127 * v_col_sum[d + 0]) * pw_scale;
                                    dst[d + 1] = (float)(av[d + 1] + 127 * v_col_sum[d + 1]) * pw_scale;
                                    dst[d + 2] = (float)(av[d + 2] + 127 * v_col_sum[d + 2]) * pw_scale;
                                    dst[d + 3] = (float)(av[d + 3] + 127 * v_col_sum[d + 3]) * pw_scale;
                                }
                                l_row[qe] = l_tile;
                            } else if (alpha == 1.0f) {
                                for (int d = 0; d < D; d += 4) {
                                    dst[d + 0] += (float)(av[d + 0] + 127 * v_col_sum[d + 0]) * pw_scale;
                                    dst[d + 1] += (float)(av[d + 1] + 127 * v_col_sum[d + 1]) * pw_scale;
                                    dst[d + 2] += (float)(av[d + 2] + 127 * v_col_sum[d + 2]) * pw_scale;
                                    dst[d + 3] += (float)(av[d + 3] + 127 * v_col_sum[d + 3]) * pw_scale;
                                }
                                l_row[qe] += l_tile;
                            } else {
                                for (int d = 0; d < D; d += 4) {
                                    dst[d + 0] = dst[d + 0] * alpha + (float)(av[d + 0] + 127 * v_col_sum[d + 0]) * pw_scale;
                                    dst[d + 1] = dst[d + 1] * alpha + (float)(av[d + 1] + 127 * v_col_sum[d + 1]) * pw_scale;
                                    dst[d + 2] = dst[d + 2] * alpha + (float)(av[d + 2] + 127 * v_col_sum[d + 2]) * pw_scale;
                                    dst[d + 3] = dst[d + 3] * alpha + (float)(av[d + 3] + 127 * v_col_sum[d + 3]) * pw_scale;
                                }
                                l_row[qe] = l_row[qe] * alpha + l_tile;
                            }
                            m_row[qe] = act_m[ai];
                        }
                    }
                }

                for (int qe = 0; qe < Tq_eff; qe++) {
                    float inv_l = (l_row[qe] > 0.0f) ? (1.0f / l_row[qe]) : 0.0f;
                    float *dst = ctx_ptr + (size_t)qe * C + h_off;
                    for (int d = 0; d < D; d += 4) {
                        dst[d + 0] *= inv_l; dst[d + 1] *= inv_l;
                        dst[d + 2] *= inv_l; dst[d + 3] *= inv_l;
                    }
                }
            }
            return;
        }

        // 単一パス高速経路 (Tk_eff <= 256)
        AlignedBuf<uint8_t> fallback;
        uint8_t *arena = use_sram_half
                             ? (reinterpret_cast<uint8_t *>(staging) + core_slot * half_staging)
                             : (fallback.reset(need_per_core, false), fallback.data());
        int8_t *q_q_ptr    = reinterpret_cast<int8_t *>(arena);
        float  *q_s_ptr    = reinterpret_cast<float  *>(arena + sz_qq);
        int8_t *k_pack_ptr = reinterpret_cast<int8_t *>(arena + sz_qq + sz_qs);
        float  *k_s_ptr    = reinterpret_cast<float  *>(arena + sz_qq + sz_qs + sz_kp);
        int8_t *v_pack_ptr = reinterpret_cast<int8_t *>(arena + sz_qq + sz_qs + sz_kp + sz_ks);
        float  *v_s_ptr    = reinterpret_cast<float  *>(arena + sz_qq + sz_qs + sz_kp + sz_ks + sz_vp);

        constexpr int Q_BATCH = 4;
        alignas(16) float scores[FLASH_BK];
        alignas(16) int32_t acc_k_b[Q_BATCH * FLASH_BK];
        alignas(16) int8_t p_q_b[Q_BATCH * FLASH_BK];
        alignas(16) int32_t acc_v_b[Q_BATCH * 64];

        for (int h = h0; h < h1; h++) {
            const int h_off = h * D;
            pack_q_all(h_off, q_q_ptr, q_s_ptr);
            int32_t v_col_sum[64];
            pack_kv_range(h_off, 0, Tk_eff, Tk_pad, Tk_blocks,
                          k_pack_ptr, k_s_ptr, v_pack_ptr, v_s_ptr, v_col_sum);

            for (int qe0 = 0; qe0 < Tq_eff; qe0 += Q_BATCH) {
                const int q_cnt = std::min(Q_BATCH, Tq_eff - qe0);
                const int8_t *qq_b = q_q_ptr + (size_t)qe0 * D;

                if (use_pie) pie_gemm_s8_16_blk_mf(qq_b, k_pack_ptr, D_chunks, Tk_blocks, q_cnt, acc_k_b);
                else gemm_s8_16_blk_mf_c(qq_b, k_pack_ptr, D_chunks, Tk_blocks, q_cnt, acc_k_b);

                float pw_s[Q_BATCH];
                for (int qi = 0; qi < q_cnt; qi++) {
                    pw_s[qi] = sdpa_softmax_quant(acc_k_b + (size_t)qi * Tk_pad, k_s_ptr, v_s_ptr,
                                                  q_s_ptr[qe0 + qi] * inv_sqrt_d, Tk_eff, Tk_pad,
                                                  elut, scores, p_q_b + (size_t)qi * Tk_pad);
                }

                if (use_pie) pie_gemm_s8_16_blk_mf(p_q_b, v_pack_ptr, Tk_blocks, D_chunks, q_cnt, acc_v_b);
                else gemm_s8_16_blk_mf_c(p_q_b, v_pack_ptr, Tk_blocks, D_chunks, q_cnt, acc_v_b);

                for (int qi = 0; qi < q_cnt; qi++) {
                    const float pw_scale = pw_s[qi];
                    const int32_t *av = acc_v_b + (size_t)qi * D;
                    float *dst = ctx_ptr + (size_t)(qe0 + qi) * C + h_off;
                    for (int d = 0; d < D; d += 4) {
                        dst[d + 0] = (float)(av[d + 0] + 127 * v_col_sum[d + 0]) * pw_scale;
                        dst[d + 1] = (float)(av[d + 1] + 127 * v_col_sum[d + 1]) * pw_scale;
                        dst[d + 2] = (float)(av[d + 2] + 127 * v_col_sum[d + 2]) * pw_scale;
                        dst[d + 3] = (float)(av[d + 3] + 127 * v_col_sum[d + 3]) * pw_scale;
                    }
                }
            }
        }
    };

    int half_h = heads / 2;
    parallel_pair([&]() { run_heads(0, 0, half_h); },
                  [&]() { run_heads(1, half_h, heads); });

    if (half_q) {
        AlignedBuf<float> proj_half((size_t)Tq_eff * C);
        linear_q8(ctx.data(), Tq_eff, out_w, out_b, proj_half.data(), staging, staging_bytes, 0, -1, false, false);
        parallel_for_chunks(Tq, balanced_chunk(Tq, 32), [&](int t0, int t1) {
            for (int t = t0; t < t1; t++) {
                float *dst = out + (size_t)t * C;
                if ((t & 1) == 0) {
                    const float *p0 = proj_half.data() + (size_t)(t >> 1) * C;
                    if (add_to_out) {
                        for (int c = 0; c < C; c += 4) {
                            dst[c + 0] += p0[c + 0]; dst[c + 1] += p0[c + 1];
                            dst[c + 2] += p0[c + 2]; dst[c + 3] += p0[c + 3];
                        }
                    } else {
                        std::memcpy(dst, p0, (size_t)C * sizeof(float));
                    }
                } else {
                    int qe0 = t >> 1;
                    int qe1 = std::min(qe0 + 1, Tq_eff - 1);
                    const float *p0 = proj_half.data() + (size_t)qe0 * C;
                    const float *p1 = proj_half.data() + (size_t)qe1 * C;
                    if (add_to_out) {
                        for (int c = 0; c < C; c += 4) {
                            dst[c + 0] += 0.5f * (p0[c + 0] + p1[c + 0]);
                            dst[c + 1] += 0.5f * (p0[c + 1] + p1[c + 1]);
                            dst[c + 2] += 0.5f * (p0[c + 2] + p1[c + 2]);
                            dst[c + 3] += 0.5f * (p0[c + 3] + p1[c + 3]);
                        }
                    } else {
                        for (int c = 0; c < C; c += 4) {
                            dst[c + 0] = 0.5f * (p0[c + 0] + p1[c + 0]);
                            dst[c + 1] = 0.5f * (p0[c + 1] + p1[c + 1]);
                            dst[c + 2] = 0.5f * (p0[c + 2] + p1[c + 2]);
                            dst[c + 3] = 0.5f * (p0[c + 3] + p1[c + 3]);
                        }
                    }
                }
            }
        });
    } else {
        linear_q8(ctx.data(), Tq, out_w, out_b, out, staging, staging_bytes, 0, -1, false, add_to_out);
    }
}

}  // namespace detail
}  // namespace chibi
