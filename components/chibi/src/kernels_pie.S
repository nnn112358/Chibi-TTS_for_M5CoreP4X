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

/* 複数ブロック × 複数フレーム一括 GEMM（Attention Q@K^T & P@V 向け・末尾 1 回 fence・転置不要）:
 *   a0: const int8_t *x_q_base (16B aligned, [n_frames, k_chunks16 * 16])
 *   a1: const int8_t *w_base   (16B aligned, [n_blocks, k_chunks16 * 256])
 *   a2: int k_chunks16         (K_pad / 16 >= 1)
 *   a3: int n_blocks           (>= 1)
 *   a4: int n_frames           (>= 1)
 *   a5: int32_t *acc_out       (16B aligned, [n_frames, n_blocks * 16] 行連続出力)
 *   使用レジスタ: q0, q1, q2, q4, q5 (q3 不使用, esp.lp.setup 不使用)
 */
    .section .iram1.pie_gemm_s8_16_blk_mf, "ax", @progbits
    .option norvc
    .global pie_gemm_s8_16_blk_mf
    .type   pie_gemm_s8_16_blk_mf, @function
    .balign 4
pie_gemm_s8_16_blk_mf:
    blez    a3, .Lbmf_ret_imm
    blez    a4, .Lbmf_ret_imm
    blez    a2, .Lbmf_ret_imm
    addi    sp, sp, -32
    sw      s0,  0(sp)
    sw      s1,  4(sp)
    sw      s2,  8(sp)
    sw      s3, 12(sp)
    sw      s4, 16(sp)
    sw      s5, 20(sp)

    mv      s0, a0                      # s0 = x_q_base
    mv      s1, a1                      # s1 = cur w_blk
    slli    s2, a3, 6                   # s2 = acc_row_stride = n_blocks * 64 B
    addi    s2, s2, -64                 # s2 = acc_step_after_st = (n_blocks - 1) * 64 B
    mv      s3, a3                      # s3 = blocks_rem
    mv      s4, a4                      # s4 = n_frames
    mv      s5, a5                      # s5 = acc_col_base (advances +64 per block)
    addi    t2, a2, -1                  # t2 = k_chunks16 - 1

.Lbmf_blk:
    mv      a0, s0                      # reset x_q_base
    mv      a5, s5                      # reset acc_col_base
    mv      t0, s4                      # frame_cnt = n_frames

.Lbmf_frame:
    esp.zero.qacc
    mv      a1, s1                      # reset w_blk (L1 hot across all n_frames!)
    esp.vld.128.ip  q1, a1, 16
    esp.vld.128.ip  q2, a1, 16
    mv      t1, t2
    beqz    t1, .Lbmf_last

.Lbmf_chunk:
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
    bnez    t1, .Lbmf_chunk

.Lbmf_last:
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

    esp.st.qacc.l.l.128.ip  a5, 16
    esp.st.qacc.l.h.128.ip  a5, 16
    esp.st.qacc.h.l.128.ip  a5, 16
    esp.st.qacc.h.h.128.ip  a5, 16
    add     a5, a5, s2                  # next frame's slot for this block
    addi    t0, t0, -1
    bnez    t0, .Lbmf_frame

    mv      s1, a1                      # a1 already points to next w_blk!
    addi    s5, s5, 64                  # acc_col_base += 16 int32s
    addi    s3, s3, -1
    bnez    s3, .Lbmf_blk

    fence
    lw      s0,  0(sp)
    lw      s1,  4(sp)
    lw      s2,  8(sp)
    lw      s3, 12(sp)
    lw      s4, 16(sp)
    lw      s5, 20(sp)
    addi    sp, sp, 32
.Lbmf_ret_imm:
    ret
    .size   pie_gemm_s8_16_blk_mf, .-pie_gemm_s8_16_blk_mf

/* 16-bit 複素 Radix-2 FFT ステージ (len >= 4, 4 複素バタフライ同時 PIE SIMD):
 *   a0: int16_t *z         (16B aligned, 2*N int16 = interleaved [re0,im0,re1,im1,...])
 *   a1: const int16_t *tw  (16B aligned, 2*len int16: shift=0 なら Q15, shift=1 なら Q14)
 *   a2: int N              (256 or 512)
 *   a3: int len            (4, 8, 16, 32, 64, 128, 256; multiple of 4)
 *   a4: int shift          (0: 無シフト, 1: a を >> 1 してオーバーフロー防止)
 *   使用レジスタ: q0, q1, q2, q4, q5, q6, q7 (q3 不使用, esp.lp.setup 不使用)
 */
    .section .data, "aw", @progbits
    .balign 16
.Lpie_half_s16:
    .hword 16384, 16384, 16384, 16384, 16384, 16384, 16384, 16384
    .balign 16
.Lpie_zero_s16:
    .hword 0, 0, 0, 0, 0, 0, 0, 0
    .balign 16
.Lpie_mask_0f:
    .byte 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15

    .section .iram1.pie_fft_s16_stage, "ax", @progbits
    .option norvc
    .global pie_fft_s16_stage
    .type   pie_fft_s16_stage, @function
    .balign 4
pie_fft_s16_stage:
    mv      t2, a1                      # t2 = tw_base
    slli    t3, a3, 2                   # t3 = len * 4 bytes (half-group stride)
    slli    t4, a2, 2                   # t4 = N * 4 bytes
    add     t4, a0, t4                  # t4 = z_end
    srli    t5, a3, 2                   # t5 = len / 4 (vector count per group)
    li      a2, 15
    esp.movx.w.sar  a2                  # SAR = 15 (Q15 / Q14>>1)

    bnez    a4, .Lfft_sh_setup

.Lfft_ns_grp:
    add     a5, a0, t3                  # a5 = ptr_b = ptr_a + len*4
    mv      a1, t2                      # a1 = ptr_tw = tw_base
    mv      t6, t5                      # t6 = cnt = len / 4
.Lfft_ns_vec:
    esp.vld.128.ip  q0, a0, 0
    esp.vld.128.ip  q1, a5, 0
    esp.vld.128.ip  q2, a1, 16
    esp.cmul.s16    q4, q1, q2, 0
    esp.cmul.s16    q4, q1, q2, 1
    esp.vadd.s16    q5, q0, q4
    esp.vsub.s16    q6, q0, q4
    esp.vst.128.ip  q5, a0, 16
    esp.vst.128.ip  q6, a5, 16
    addi    t6, t6, -1
    bnez    t6, .Lfft_ns_vec

    mv      a0, a5                      # next group starts at end of ptr_b
    bltu    a0, t4, .Lfft_ns_grp
    fence
    ret

.Lfft_sh_setup:
    la      a2, .Lpie_half_s16
    esp.vld.128.ip  q7, a2, 0           # q7 = {16384, ..., 16384}
.Lfft_sh_grp:
    add     a5, a0, t3
    mv      a1, t2
    mv      t6, t5
.Lfft_sh_vec:
    esp.vld.128.ip  q0, a0, 0
    esp.vld.128.ip  q1, a5, 0
    esp.vld.128.ip  q2, a1, 16
    esp.cmul.s16    q4, q1, q2, 0
    esp.cmul.s16    q4, q1, q2, 1
    esp.vmul.s16    q0, q0, q7          # a = (a * 16384) >> 15
    esp.vadd.s16    q5, q0, q4
    esp.vsub.s16    q6, q0, q4
    esp.vst.128.ip  q5, a0, 16
    esp.vst.128.ip  q6, a5, 16
    addi    t6, t6, -1
    bnez    t6, .Lfft_sh_vec

    mv      a0, a5
    bltu    a0, t4, .Lfft_sh_grp
    fence
    ret
    .size   pie_fft_s16_stage, .-pie_fft_s16_stage

/* int16 配列の最大絶対値を PIE SIMD (8 要素/回) で高速探索:
 *   a0: const int16_t *z (16B aligned, n_elems >= 8, multiple of 8)
 *   a1: int n_elems
 *   ret a0: max(|z[i]|)
 */
    .section .iram1.pie_max_abs_s16, "ax", @progbits
    .option norvc
    .global pie_max_abs_s16
    .type   pie_max_abs_s16, @function
    .balign 4
pie_max_abs_s16:
    addi    sp, sp, -32
    srli    t0, a1, 3                   # n_vecs = n_elems / 8
    esp.vld.128.ip  q4, a0, 0           # vmax = z[0..7]
    esp.vld.128.ip  q5, a0, 16          # vmin = z[0..7], a0 += 16
    addi    t0, t0, -1
    beqz    t0, .Lma_done
.Lma_loop:
    esp.vld.128.ip  q0, a0, 16
    esp.vmax.s16    q4, q4, q0
    esp.vmin.s16    q5, q5, q0
    addi    t0, t0, -1
    bnez    t0, .Lma_loop
.Lma_done:
    mv      a2, sp
    esp.vst.128.ip  q4, a2, 16          # sp[0..15]  = 8 maxes
    esp.vst.128.ip  q5, a2, 16          # sp[16..31] = 8 mins
    fence
    li      a0, 0
    li      t2, 8
    mv      t1, sp
.Lma_red:
    lh      t3, 0(t1)                   # max_lane
    lh      t4, 16(t1)                  # min_lane
    neg     t4, t4                      # -min_lane
    bge     a0, t3, 1f
    mv      a0, t3
1:
    bge     a0, t4, 2f
    mv      a0, t4
2:
    addi    t1, t1, 2
    addi    t2, t2, -1
    bnez    t2, .Lma_red
    addi    sp, sp, 32
    ret
    .size   pie_max_abs_s16, .-pie_max_abs_s16

/* 16-bit 複素 BFP FFT 全ステージ融合 (len = 4 .. N/2, インライン vmax/vmin 追跡):
 *   a0: int16_t *z            (16B aligned, 2*N int16, Stage 1+2 済)
 *   a1: const int16_t *tw_q15 (16B aligned, len=4..N/2 連続配置)
 *   a2: const int16_t *tw_q14 (16B aligned, len=4..N/2 連続配置)
 *   a3: int N                 (256 or 512)
 *   a4: int init_ma           (Stage 1+2 出力の max(|z|))
 *   ret a0: total_shift       (len=4..N/2 で実施した shift 回数合計)
 *   使用レジスタ: q0, q1, q2, q4, q5(vmax), q6(vmin), q7(16384) — q3 不使用, esp.lp.setup 不使用
 */
    .section .iram1.pie_fft_s16_all, "ax", @progbits
    .option norvc
    .global pie_fft_s16_all
    .type   pie_fft_s16_all, @function
    .balign 4
pie_fft_s16_all:
    addi    sp, sp, -64
    sw      s0, 32(sp)
    sw      s1, 36(sp)
    sw      s2, 40(sp)
    sw      s3, 44(sp)
    sw      s4, 48(sp)
    sw      s5, 52(sp)
    sw      s6, 56(sp)
    sw      s7, 60(sp)

    mv      s0, a0                      # s0 = z_base
    slli    t1, a3, 2                   # t1 = N * 4 bytes
    add     s1, a0, t1                  # s1 = z_end
    mv      s2, a1                      # s2 = tw_q15_base
    mv      s3, a2                      # s3 = tw_q14_base
    mv      s4, a3                      # s4 = N
    li      s5, 4                       # s5 = len = 4
    li      s6, 0                       # s6 = total_shift = 0
    mv      s7, a4                      # s7 = ma = init_ma
    li      t0, 12500                   # t0 = shift threshold

    li      a2, 15
    esp.movx.w.sar  a2                  # SAR = 15
    la      a2, .Lpie_half_s16
    esp.vld.128.ip  q7, a2, 0           # q7 = {16384, ...}

.Lfa_stage_loop:
    addi    t1, s5, -4
    slli    t1, t1, 2                   # t1 = (len - 4) * 4 bytes
    slli    t3, s5, 2                   # t3 = len * 4 bytes (half-group stride)
    srli    t5, s5, 2                   # t5 = len / 4 (vecs per group)
    mv      a0, s0                      # a0 = ptr_a = z_base

    la      a2, .Lpie_zero_s16
    esp.vld.128.ip  q5, a2, 0           # q5 = vmax = {0}
    esp.vld.128.ip  q6, a2, 0           # q6 = vmin = {0}

    bge     s7, t0, .Lfa_sh_stage

    add     t2, s2, t1                  # t2 = tw_q15 + (len-4)*4
.Lfa_ns_grp:
    add     a5, a0, t3                  # a5 = ptr_b
    mv      a1, t2                      # a1 = ptr_tw
    mv      t6, t5                      # t6 = cnt = len / 4
.Lfa_ns_vec:
    esp.vld.128.ip  q0, a0, 0
    esp.vld.128.ip  q1, a5, 0
    esp.vld.128.ip  q2, a1, 16
    esp.cmul.s16    q4, q1, q2, 0
    esp.cmul.s16    q4, q1, q2, 1
    esp.vadd.s16    q1, q0, q4
    esp.vsub.s16    q0, q0, q4
    esp.vst.128.ip  q1, a0, 16
    esp.vst.128.ip  q0, a5, 16
    esp.vmax.s16    q5, q5, q1
    esp.vmin.s16    q6, q6, q1
    esp.vmax.s16    q5, q5, q0
    esp.vmin.s16    q6, q6, q0
    addi    t6, t6, -1
    bnez    t6, .Lfa_ns_vec
    mv      a0, a5
    bltu    a0, s1, .Lfa_ns_grp
    j       .Lfa_stage_end

.Lfa_sh_stage:
    addi    s6, s6, 1                   # total_shift++
    add     t2, s3, t1                  # t2 = tw_q14 + (len-4)*4
.Lfa_sh_grp:
    add     a5, a0, t3
    mv      a1, t2
    mv      t6, t5
.Lfa_sh_vec:
    esp.vld.128.ip  q0, a0, 0
    esp.vld.128.ip  q1, a5, 0
    esp.vld.128.ip  q2, a1, 16
    esp.cmul.s16    q4, q1, q2, 0
    esp.cmul.s16    q4, q1, q2, 1
    esp.vmul.s16    q0, q0, q7
    esp.vadd.s16    q1, q0, q4
    esp.vsub.s16    q0, q0, q4
    esp.vst.128.ip  q1, a0, 16
    esp.vst.128.ip  q0, a5, 16
    esp.vmax.s16    q5, q5, q1
    esp.vmin.s16    q6, q6, q1
    esp.vmax.s16    q5, q5, q0
    esp.vmin.s16    q6, q6, q0
    addi    t6, t6, -1
    bnez    t6, .Lfa_sh_vec
    mv      a0, a5
    bltu    a0, s1, .Lfa_sh_grp

.Lfa_stage_end:
    slli    s5, s5, 1                   # len *= 2
    bge     s5, s4, .Lfa_done

    mv      a2, sp
    esp.vst.128.ip  q5, a2, 16          # sp[0..15]  = 8 maxes
    esp.vst.128.ip  q6, a2, 16          # sp[16..31] = 8 mins
    fence
    li      s7, 0
    li      t2, 8
    mv      t1, sp
.Lfa_red:
    lh      t3, 0(t1)
    lh      t4, 16(t1)
    neg     t4, t4
    bge     s7, t3, 1f
    mv      s7, t3
1:
    bge     s7, t4, 2f
    mv      s7, t4
2:
    addi    t1, t1, 2
    addi    t2, t2, -1
    bnez    t2, .Lfa_red
    j       .Lfa_stage_loop

.Lfa_done:
    fence
    mv      a0, s6
    lw      s0, 32(sp)
    lw      s1, 36(sp)
    lw      s2, 40(sp)
    lw      s3, 44(sp)
    lw      s4, 48(sp)
    lw      s5, 52(sp)
    lw      s6, 56(sp)
    lw      s7, 60(sp)
    addi    sp, sp, 64
    ret
    .size   pie_fft_s16_all, .-pie_fft_s16_all

/* Q4_1 グループ (G = 32 or 64, 16 出力列パック) を PIE SIMD でスタック L1 上へ一発展開し、
 * 連続 n_frames フレームを 16 MAC/命令で一括内積するカーネル。
 *   a0: const int8_t *x_q_base  (16B aligned, フレーム 0 の対象グループ先頭)
 *   a1: const uint8_t *w_q4_grp (16B aligned, g_chunks16 * 128 B: lo=k=2j, hi=k=2j+1)
 *   a2: int x_stride            (K_pad bytes, 16 の倍数)
 *   a3: int g_chunks16          (G / 16: 2 for G=32, 4 for G=64, max 4)
 *   a4: int n_frames            (>= 1)
 *   a5: int32_t *acc_out        (16B aligned, n_frames * 16 int32s)
 *   使用レジスタ: q0, q1, q2, q4, q5, q7 (q3 不使用, esp.lp.setup 不使用)
 */
    .section .iram1.pie_gemm_q4_grp_mf, "ax", @progbits
    .option norvc
    .global pie_gemm_q4_grp_mf
    .type   pie_gemm_q4_grp_mf, @function
    .balign 4
pie_gemm_q4_grp_mf:
    blez    a4, .Lq4_ret_imm
    blez    a3, .Lq4_ret_imm
    addi    sp, sp, -1040
    sw      s0, 1024(sp)
    sw      s1, 1028(sp)

    # Step 1: w_q4_grp (g_chunks16 * 8 × 16B) → sp[0 .. g_chunks16 * 256 - 1] (signed int8 0..15)
    li      s1, 4
    esp.movx.w.sar  s1                  # SAR = 4
    la      s1, .Lpie_mask_0f
    esp.vld.128.ip  q7, s1, 0           # q7 = {0x0F, ...}
    mv      s0, sp                      # s0 = dst ptr (w_s8 in L1 stack)
    slli    t0, a3, 3                   # t0 = g_chunks16 * 8 (16 for G=32, 32 for G=64)
.Lq4_unp:
    esp.vld.128.ip  q1, a1, 16          # load 16 packed bytes (rows 2j and 2j+1)
    esp.andq        q4, q1, q7          # q4 = low nibble  (row 2j)
    esp.vsr.u32     q5, q1              # >> 4
    esp.andq        q5, q5, q7          # q5 = high nibble (row 2j+1)
    esp.vst.128.ip  q4, s0, 16
    esp.vst.128.ip  q5, s0, 16
    addi    t0, t0, -1
    bnez    t0, .Lq4_unp

    # Step 2: n_frames × g_chunks16 フルスピード int8 PIE MAC (w_s8 は L1 常駐)
    slli    t3, a3, 4                   # t3 = g_chunks16 * 16 = G bytes
    sub     t3, a2, t3                  # t3 = x_stride - G (フレーム間オフセット)
    addi    t2, a3, -1                  # t2 = g_chunks16 - 1

.Lq4_frame:
    esp.zero.qacc
    mv      a1, sp                      # a1 = w_s8 base (L1 hot)
    esp.vld.128.ip  q1, a1, 16
    esp.vld.128.ip  q2, a1, 16
    mv      t1, t2
    beqz    t1, .Lq4_last

.Lq4_chunk:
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
    bnez    t1, .Lq4_chunk

.Lq4_last:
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

    esp.st.qacc.l.l.128.ip  a5, 16
    esp.st.qacc.l.h.128.ip  a5, 16
    esp.st.qacc.h.l.128.ip  a5, 16
    esp.st.qacc.h.h.128.ip  a5, 16

    add     a0, a0, t3
    addi    a4, a4, -1
    bnez    a4, .Lq4_frame

    fence
    lw      s0, 1024(sp)
    lw      s1, 1028(sp)
    addi    sp, sp, 1040
.Lq4_ret_imm:
    ret
    .size   pie_gemm_q4_grp_mf, .-pie_gemm_q4_grp_mf

/* Q4_1 パック配列 (n_vecs16 × 16 B) を PIE SIMD で符号付 int8 (0..15, n_vecs16 × 32 B) へ一括展開:
 *   a0: const uint8_t *src_q4 (16B aligned)
 *   a1: int8_t *dst_s8        (16B aligned)
 *   a2: int n_vecs16          (>= 1)
 *   使用レジスタ: q1, q4, q5, q7 (q3 不使用, esp.lp.setup 不使用)
 */
    .section .iram1.pie_unpack_q4_to_s8, "ax", @progbits
    .option norvc
    .global pie_unpack_q4_to_s8
    .type   pie_unpack_q4_to_s8, @function
    .balign 4
pie_unpack_q4_to_s8:
    blez    a2, .Luq4_done
    li      a3, 4
    esp.movx.w.sar  a3
    la      a3, .Lpie_mask_0f
    esp.vld.128.ip  q7, a3, 0
.Luq4_loop:
    esp.vld.128.ip  q1, a0, 16
    esp.andq        q4, q1, q7
    esp.vsr.u32     q5, q1
    esp.andq        q5, q5, q7
    esp.vst.128.ip  q4, a1, 16
    esp.vst.128.ip  q5, a1, 16
    addi    a2, a2, -1
    bnez    a2, .Luq4_loop
    fence
.Luq4_done:
    ret
    .size   pie_unpack_q4_to_s8, .-pie_unpack_q4_to_s8

/* Q4_1 per-row 融合マルチフレーム GEMM（256-K タイル展開 + QACC 直接累算・末尾 1 回 fence・コピーゼロ）:
 *   a0: const int8_t *x_q_base   (16B aligned, [n_frames, x_stride])
 *   a1: const uint8_t *w_q4_blk  (16B aligned, k_chunks16 * 128 bytes)
 *   a2: int x_stride             (フレーム間バイトストライド, 16 の倍数)
 *   a3: int k_chunks16           (K_pad / 16 >= 1, 例: 16 for K=256, 64 for K=1024)
 *   a4: int n_frames             (>= 1)
 *   a5: int32_t *acc_out         (16B aligned, [n_frames, 16] int32)
 *   a6: int8_t *w_s8_scratch     (16B aligned, min(k_chunks16, 16) * 256 bytes, L1 スタック)
 *   使用レジスタ: q0, q1, q2, q4, q5, q7 (q3 不使用, esp.lp.setup 不使用)
 */
    .section .iram1.pie_gemm_q4_row_mf, "ax", @progbits
    .option norvc
    .global pie_gemm_q4_row_mf
    .type   pie_gemm_q4_row_mf, @function
    .balign 4
pie_gemm_q4_row_mf:
    blez    a4, .Lq4r_ret_imm
    blez    a3, .Lq4r_ret_imm
    addi    sp, sp, -32
    sw      s0,  0(sp)
    sw      s1,  4(sp)
    sw      s2,  8(sp)
    sw      s3, 12(sp)
    sw      s4, 16(sp)
    sw      s5, 20(sp)

    mv      s2, a0                      # s2 = x_q_tile_base
    mv      s1, a1                      # s1 = w_q4_ptr
    mv      s3, a3                      # s3 = k_chunks_rem
    mv      s4, a4                      # s4 = n_frames
    mv      s5, a5                      # s5 = acc_out_base
    mv      t6, a6                      # t6 = w_s8_scratch
    li      t5, 1                       # t5 = first_tile_flag (1 -> zero qacc, 0 -> ld qacc)

    li      a0, 4
    esp.movx.w.sar  a0                  # SAR = 4
    la      a0, .Lpie_mask_0f
    esp.vld.128.ip  q7, a0, 0           # q7 = {0x0F, ...}

.Lq4r_ktile:
    li      t4, 16                      # tile_kc = min(k_chunks_rem, 16)
    bge     s3, t4, .Lq4r_kc_ok
    mv      t4, s3
.Lq4r_kc_ok:
    # Step 1: 4-bit パック重み (tile_kc * 8 × 16B) → L1 w_s8_scratch (fence なし)
    mv      a1, s1                      # a1 = w_q4_ptr
    mv      s0, t6                      # s0 = w_s8_scratch dst
    slli    t0, t4, 3                   # t0 = tile_kc * 8
.Lq4r_unp:
    esp.vld.128.ip  q1, a1, 16
    esp.andq        q4, q1, q7
    esp.vsr.u32     q5, q1
    esp.andq        q5, q5, q7
    esp.vst.128.ip  q4, s0, 16
    esp.vst.128.ip  q5, s0, 16
    addi            t0, t0, -1
    bnez            t0, .Lq4r_unp
    mv      s1, a1                      # 保存: 次タイル用 w_q4_ptr

    # Step 2: n_frames × tile_kc フルスピード int8 PIE MAC (ストライド直接読出し)
    mv      a0, s2                      # a0 = x_q_tile_base
    mv      a5, s5                      # a5 = acc_out_base
    slli    t3, t4, 4                   # t3 = tile_k_bytes = tile_kc * 16
    sub     t3, a2, t3                  # t3 = x_stride - tile_k_bytes
    addi    t2, t4, -1                  # t2 = tile_kc - 1
    mv      t0, s4                      # t0 = frame_cnt

.Lq4r_frame:
    beqz    t5, .Lq4r_ld_acc
    esp.zero.qacc
    j       .Lq4r_acc_ready
.Lq4r_ld_acc:
    mv                      a4, a5
    esp.ld.qacc.l.l.128.ip  a4, 16
    esp.ld.qacc.l.h.128.ip  a4, 16
    esp.ld.qacc.h.l.128.ip  a4, 16
    esp.ld.qacc.h.h.128.ip  a4, 16
.Lq4r_acc_ready:
    mv      a1, t6                      # a1 = w_s8_scratch (L1 hot)
    esp.vld.128.ip  q1, a1, 16
    esp.vld.128.ip  q2, a1, 16
    mv      t1, t2
    beqz    t1, .Lq4r_last

.Lq4r_chunk:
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
    bnez    t1, .Lq4r_chunk

.Lq4r_last:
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

    esp.st.qacc.l.l.128.ip  a5, 16
    esp.st.qacc.l.h.128.ip  a5, 16
    esp.st.qacc.h.l.128.ip  a5, 16
    esp.st.qacc.h.h.128.ip  a5, 16

    add     a0, a0, t3
    addi    t0, t0, -1
    bnez    t0, .Lq4r_frame

    slli    t0, t4, 4                   # tile_k_bytes
    add     s2, s2, t0                  # x_q_tile_base += tile_k_bytes
    sub     s3, s3, t4                  # k_chunks_rem -= tile_kc
    li      t5, 0                       # 次タイル以降は QACC 累算
    bnez    s3, .Lq4r_ktile

    fence
    lw      s0,  0(sp)
    lw      s1,  4(sp)
    lw      s2,  8(sp)
    lw      s3, 12(sp)
    lw      s4, 16(sp)
    lw      s5, 20(sp)
    addi    sp, sp, 32
.Lq4r_ret_imm:
    ret
    .size   pie_gemm_q4_row_mf, .-pie_gemm_q4_row_mf
