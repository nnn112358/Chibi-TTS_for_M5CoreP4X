// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Multi-Head Attention（2 コア・ヘッド並列 / FlashAttention-2 SRAM タイル化 / FAST 2× 間引き対応）
#include "nn_ops.h"

namespace chibi {
namespace detail {

void attention_q8_prequant(const int8_t *q_in_q, const float *q_in_s, int Tq,
                           const float *kv_src, int Tk,  // kv_src == nullptr のとき self-attention (Tk == Tq)
                           int C, int heads,
                           const TensorView &in_w, const float *in_b,
                           const TensorView &out_w, const float *out_b,
                           const RotaryTable *rot,
                           float *out,
                           int8_t *staging, size_t staging_bytes,
                           bool fp32_sdpa = false, bool add_to_out = true,
                           int kv_step = 1);

}  // namespace detail
}  // namespace chibi
