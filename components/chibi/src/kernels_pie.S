/* Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
 * Author: @nnn112358 (https://github.com/nnn112358)
 * SPDX-License-Identifier: Apache-2.0
 */
/* ESP32-P4 rev v3 (xespv) PIE int8 行列積カーネル。
 * IRAM 配置 (.iram1) で PSRAM XIP 命令キャッシュミスを排除。
 *
 * 重要なハードウェア / ESP-IDF v5.5.5 ワークアラウンド:
 *   1. portasm.S が q3 を保存しないため q3 は一切使用しない (q0, q1, q2, q4, q5 のみ)
 *   2. portasm.S (ESP32P4_REV_MIN_FULL=301) の hwlp_restore_if_used が LOOP_COUNT!=0 でも
 *      HWLP 状態を CLEAN に戻すバグがあるため、esp.lp.setup は使わず addi/bnez ループを使う
 *      （16 ステップ = 256 MAC あたり 2 命令なのでオーバーヘッド < 1%）
 */
    .section .iram1.pie_gemv_s8_16, "ax", @progbits
    .option norvc
    .global pie_gemv_s8_16
    .type   pie_gemv_s8_16, @function
    .balign 4
pie_gemv_s8_16:
    esp.zero.qacc
    beqz    a2, .Ldone
    esp.vld.128.ip  q1, a1, 16          # w[0][0..15]
    esp.vld.128.ip  q2, a1, 16          # w[1][0..15]
    addi    a4, a2, -1
    beqz    a4, .Llast

.Lchunk:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 14
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 15
    addi    a4, a4, -1
    bnez    a4, .Lchunk

.Llast:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc          q4, q0, 14
    esp.vsmulas.s8.qacc          q5, q0, 15

.Ldone:
    esp.st.qacc.l.l.128.ip  a3, 16
    esp.st.qacc.l.h.128.ip  a3, 16
    esp.st.qacc.h.l.128.ip  a3, 16
    esp.st.qacc.h.h.128.ip  a3, 16
    fence
    ret
    .size   pie_gemv_s8_16, .-pie_gemv_s8_16

/* 連続 n_blocks ブロック（16 出力 × n_blocks）を一括計算し、最後に 1 回だけ fence する高速版。
 *   a0: const int8_t *x_q     (16B aligned, K_pad bytes)
 *   a1: const int8_t *w_base  (16B aligned, n_blocks * K_pad * 16 bytes)
 *   a2: int k_chunks16        (K_pad / 16 >= 1)
 *   a3: int n_blocks          (>= 1)
 *   a4: int32_t *acc_out      (16B aligned, n_blocks * 16 int32s)
 */
    .section .iram1.pie_gemv_s8_16_multi, "ax", @progbits
    .option norvc
    .global pie_gemv_s8_16_multi
    .type   pie_gemv_s8_16_multi, @function
    .balign 4
pie_gemv_s8_16_multi:
    blez    a3, .Lm_exit
    blez    a2, .Lm_exit
    mv      t0, a0                      # t0 = x_q base
    addi    t2, a2, -1                  # t2 = k_chunks16 - 1

.Lm_block:
    esp.zero.qacc
    mv      a0, t0                      # reset x_q pointer
    esp.vld.128.ip  q1, a1, 16          # w[0][0..15]
    esp.vld.128.ip  q2, a1, 16          # w[1][0..15]
    mv      t1, t2
    beqz    t1, .Lm_last

.Lm_chunk:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 14
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 15
    addi    t1, t1, -1
    bnez    t1, .Lm_chunk

.Lm_last:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc          q4, q0, 14
    esp.vsmulas.s8.qacc          q5, q0, 15

    esp.st.qacc.l.l.128.ip  a4, 16
    esp.st.qacc.l.h.128.ip  a4, 16
    esp.st.qacc.h.l.128.ip  a4, 16
    esp.st.qacc.h.h.128.ip  a4, 16
    addi    a3, a3, -1
    bnez    a3, .Lm_block

    fence
.Lm_exit:
    ret
    .size   pie_gemv_s8_16_multi, .-pie_gemv_s8_16_multi

/* 1 出力ブロック (K_pad × 16 B) を L1 キャッシュに固定したまま連続 n_frames フレームを一括計算し、
 * 最後に 1 回だけ fence するマルチフレーム GEMM カーネル。
 *   a0: const int8_t *x_q_base (16B aligned, n_frames * K_pad bytes)
 *   a1: const int8_t *w_blk    (16B aligned, K_pad * 16 bytes)
 *   a2: int k_chunks16         (K_pad / 16 >= 1)
 *   a3: int n_frames           (>= 1)
 *   a4: int32_t *acc_out       (16B aligned, n_frames * 16 int32s)
 */
    .section .iram1.pie_gemm_s8_16_mf, "ax", @progbits
    .option norvc
    .global pie_gemm_s8_16_mf
    .type   pie_gemm_s8_16_mf, @function
    .balign 4
pie_gemm_s8_16_mf:
    blez    a3, .Lmf_exit
    blez    a2, .Lmf_exit
    mv      t0, a1                      # t0 = w_blk base
    addi    t2, a2, -1                  # t2 = k_chunks16 - 1

.Lmf_frame:
    esp.zero.qacc
    mv      a1, t0                      # reset w_blk pointer (L1 hot)
    esp.vld.128.ip  q1, a1, 16          # w[0][0..15]
    esp.vld.128.ip  q2, a1, 16          # w[1][0..15]
    mv      t1, t2
    beqz    t1, .Lmf_last

.Lmf_chunk:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 14
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 15
    addi    t1, t1, -1
    bnez    t1, .Lmf_chunk

.Lmf_last:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc          q4, q0, 14
    esp.vsmulas.s8.qacc          q5, q0, 15

    esp.st.qacc.l.l.128.ip  a4, 16
    esp.st.qacc.l.h.128.ip  a4, 16
    esp.st.qacc.h.l.128.ip  a4, 16
    esp.st.qacc.h.h.128.ip  a4, 16
    addi    a3, a3, -1
    bnez    a3, .Lmf_frame

    fence
.Lmf_exit:
    ret
    .size   pie_gemm_s8_16_mf, .-pie_gemm_s8_16_mf
