// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace chibi {

constexpr uint32_t OUTER_MAGIC = 0x31424843u;  // "CHB1"
constexpr uint32_t INNER_MAGIC = 0x42494843u;  // "CHIB"
constexpr uint32_t FORMAT_VERSION = 1u;

constexpr uint32_t FLAG_ZLIB = 1u;

constexpr uint32_t DTYPE_F32 = 0u;
constexpr uint32_t DTYPE_Q8_PACKED = 1u;
constexpr uint32_t DTYPE_Q8_ROW = 2u;
constexpr uint32_t DTYPE_Q8_BLK32 = 3u;  // 埋め込み用: int8[rows, cols] + float32 scale[rows, cols/32]
constexpr uint32_t DTYPE_Q4_PACKED = 4u; // Q4_1 パック（per-row: fp32 scale+min / group G=32,64: fp16 scale+min）
constexpr uint32_t DTYPE_Q8_PACKED_DELTA = 5u; // 追加モデル用: ベース t.* の Q8_PACKED からの int8 差分（起動時インプレース復元）

inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

struct OuterHeader {
    uint32_t magic;
    uint32_t flags;
    uint32_t uncompressed_size;
    uint32_t compressed_size;
    uint32_t payload_crc32;
    uint32_t reserved[3];
};
static_assert(sizeof(OuterHeader) == 32, "OuterHeader must be 32 bytes");

struct InnerHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_tensors;
    uint32_t toc_offset;
    uint32_t config_offset;
    uint32_t config_size;
    uint32_t words_offset;
    uint32_t words_size;
    uint32_t total_size;
    uint32_t reserved[7];
};
static_assert(sizeof(InnerHeader) == 64, "InnerHeader must be 64 bytes");

struct TensorRecord {
    char name[64];
    uint32_t dtype;
    uint32_t rows;
    uint32_t cols;
    uint32_t rows_pad;
    uint32_t cols_pad;
    uint32_t data_offset;
    uint32_t scale_offset;
    uint32_t reserved;
};
static_assert(sizeof(TensorRecord) == 96, "TensorRecord must be 96 bytes");

struct TensorView {
    uint32_t dtype = 0;
    int rows = 0;
    int cols = 0;
    int rows_pad = 0;
    int cols_pad = 0;
    int group_size = 0;              // DTYPE_Q4_PACKED 用: グループ長 (cols_pad=per-row, 32, or 64)
    const void *data = nullptr;
    const float *scale = nullptr;    // Q8: f32[N_pad] / Q4_1 row: f32[2*N_pad] / Q4_1 grp: f16[N_pad/16, K_pad/G, 2, 16]
    const float *row_sum = nullptr;  // Q8/Q4_1 用: row_sum[n] = sum_k dequant(w[n, k])

    const float *f32() const { return static_cast<const float *>(data); }
    const int8_t *i8() const { return static_cast<const int8_t *>(data); }
    const uint8_t *u8() const { return static_cast<const uint8_t *>(data); }
    const uint16_t *scale_f16() const { return reinterpret_cast<const uint16_t *>(scale); }
};

uint32_t crc32_ieee(const uint8_t *data, size_t len);

}  // namespace chibi
