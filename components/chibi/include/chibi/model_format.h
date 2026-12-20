// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>

namespace chibi {

constexpr uint32_t OUTER_MAGIC = 0x31424843u;  // "CHB1"
constexpr uint32_t INNER_MAGIC = 0x42494843u;  // "CHIB"
constexpr uint32_t FORMAT_VERSION = 1u;

constexpr uint32_t FLAG_ZLIB = 1u;

constexpr uint32_t DTYPE_F32 = 0u;
constexpr uint32_t DTYPE_Q8_PACKED = 1u;
constexpr uint32_t DTYPE_Q8_ROW = 2u;
constexpr uint32_t DTYPE_Q8_BLK32 = 3u;  // 埋め込み用: int8[rows, cols] + float32 scale[rows, cols/32]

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
    const void *data = nullptr;
    const float *scale = nullptr;
    const float *row_sum = nullptr;  // Q8_PACKED 用: row_sum[n] = scale[n] * sum_k w_q[n, k]

    const float *f32() const { return static_cast<const float *>(data); }
    const int8_t *i8() const { return static_cast<const int8_t *>(data); }
};

uint32_t crc32_ieee(const uint8_t *data, size_t len);

}  // namespace chibi
