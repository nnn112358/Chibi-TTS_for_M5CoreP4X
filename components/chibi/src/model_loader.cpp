// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#include "chibi/chibi.h"
#include "chibi/kernels.h"

#include <cstring>
#include <stdexcept>
#include <vector>

#ifdef ESP_PLATFORM
#include <esp_partition.h>
#include <esp_log.h>
#include <miniz.h>
#else
#include <fstream>
#include <zlib.h>
#endif

namespace chibi {

uint32_t crc32_ieee(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

ModelBuffer::~ModelBuffer() {
    if (data) free_aligned(data);
}

ModelBuffer &ModelBuffer::operator=(ModelBuffer &&o) noexcept {
    if (this != &o) {
        if (data) free_aligned(data);
        data = o.data;
        size = o.size;
        o.data = nullptr;
        o.size = 0;
    }
    return *this;
}

#ifndef ESP_PLATFORM

ModelBuffer load_model_file(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("model.bin を開けない: " + path);
    OuterHeader hdr{};
    f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (!f || hdr.magic != OUTER_MAGIC) throw std::runtime_error("model.bin のヘッダが不正: " + path);

    std::vector<uint8_t> comp(hdr.compressed_size);
    f.read(reinterpret_cast<char *>(comp.data()), comp.size());
    if (!f) throw std::runtime_error("model.bin の読み込みに失敗: " + path);

    ModelBuffer out;
    out.size = hdr.uncompressed_size;
    out.data = static_cast<uint8_t *>(alloc_aligned(out.size, false));
    if (!out.data) throw std::bad_alloc();

    if (hdr.flags & FLAG_ZLIB) {
        uLongf dst_len = hdr.uncompressed_size;
        int rc = uncompress(out.data, &dst_len, comp.data(), comp.size());
        if (rc != Z_OK || dst_len != hdr.uncompressed_size)
            throw std::runtime_error("model.bin の zlib 展開に失敗 (rc=" + std::to_string(rc) + ")");
    } else {
        if (hdr.compressed_size != hdr.uncompressed_size)
            throw std::runtime_error("無圧縮 model.bin のサイズが一致しない");
        std::memcpy(out.data, comp.data(), out.size);
    }

    uint32_t crc = crc32_ieee(out.data, out.size);
    if (crc != hdr.payload_crc32)
        throw std::runtime_error("model.bin の CRC32 が一致しない");
    return out;
}

#else

static const char *TAG = "chibi_load";

ModelBuffer load_model_file(const std::string &) {
    throw std::runtime_error("ESP32 では load_model_partition() を使用してください");
}

ModelBuffer load_model_partition(const char *label) {
    const esp_partition_t *part = esp_partition_find_first(
        ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, label);
    if (!part) throw std::runtime_error(std::string("パーティションが見つからない: ") + label);

    OuterHeader hdr{};
    if (esp_partition_read(part, 0, &hdr, sizeof(hdr)) != ESP_OK)
        throw std::runtime_error("model パーティションのヘッダ読み込み失敗");
    if (hdr.magic != OUTER_MAGIC)
        throw std::runtime_error("model パーティションのマジックが不正（model.bin 未書き込み？）");
    if (sizeof(hdr) + hdr.compressed_size > part->size)
        throw std::runtime_error("model.bin のサイズがパーティションを超えている");

    ESP_LOGI(TAG, "Decompressing model: %u B -> %u B (flags=%u)...",
             (unsigned)hdr.compressed_size, (unsigned)hdr.uncompressed_size, (unsigned)hdr.flags);
    int64_t t0 = now_us();

    ModelBuffer out;
    out.size = hdr.uncompressed_size;
    out.data = static_cast<uint8_t *>(alloc_aligned(out.size, false));
    if (!out.data) throw std::runtime_error("PSRAM にモデル領域を確保できない");

    if (!(hdr.flags & FLAG_ZLIB)) {
        if (esp_partition_read(part, sizeof(hdr), out.data, out.size) != ESP_OK)
            throw std::runtime_error("無圧縮 model の読み込み失敗");
    } else {
        // ESP32 ROM の tinfl_decompress でチャンク読み込みしながら PSRAM に直接展開
        auto *decomp = static_cast<tinfl_decompressor *>(alloc_aligned(sizeof(tinfl_decompressor), false));
        constexpr size_t IN_BUF_SIZE = 32 * 1024;
        auto *in_buf = static_cast<uint8_t *>(alloc_aligned(IN_BUF_SIZE, true));
        if (!decomp || !in_buf) {
            if (decomp) free_aligned(decomp);
            if (in_buf) free_aligned(in_buf);
            throw std::runtime_error("展開用ワーク領域の確保失敗");
        }
        tinfl_init(decomp);

        size_t flash_off = sizeof(hdr);
        size_t comp_rem = hdr.compressed_size;
        size_t in_pos = 0, in_avail = 0;
        size_t out_pos = 0;
        tinfl_status status = TINFL_STATUS_NEEDS_MORE_INPUT;

        while (true) {
            if (in_avail == 0 && comp_rem > 0) {
                size_t to_read = comp_rem < IN_BUF_SIZE ? comp_rem : IN_BUF_SIZE;
                if (esp_partition_read(part, flash_off, in_buf, to_read) != ESP_OK) {
                    free_aligned(decomp);
                    free_aligned(in_buf);
                    throw std::runtime_error("フラッシュ読み込みエラー");
                }
                flash_off += to_read;
                comp_rem -= to_read;
                in_pos = 0;
                in_avail = to_read;
            }
            size_t in_bytes = in_avail;
            size_t out_bytes = out.size - out_pos;
            uint32_t flags = TINFL_FLAG_PARSE_ZLIB_HEADER | TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF |
                             (comp_rem > 0 ? TINFL_FLAG_HAS_MORE_INPUT : 0);
            status = tinfl_decompress(decomp, in_buf + in_pos, &in_bytes,
                                      out.data, out.data + out_pos, &out_bytes, flags);
            in_pos += in_bytes;
            in_avail -= in_bytes;
            out_pos += out_bytes;
            if (status == TINFL_STATUS_DONE) break;
            if (status < 0) {
                free_aligned(decomp);
                free_aligned(in_buf);
                throw std::runtime_error("tinfl_decompress エラー: " + std::to_string((int)status));
            }
            if (status == TINFL_STATUS_NEEDS_MORE_INPUT && in_avail == 0 && comp_rem == 0) {
                free_aligned(decomp);
                free_aligned(in_buf);
                throw std::runtime_error("tinfl_decompress: 圧縮データが途中で終了");
            }
        }
        free_aligned(decomp);
        free_aligned(in_buf);
        if (out_pos != out.size)
            throw std::runtime_error("展開後サイズが一致しない");
    }

    int64_t t1 = now_us();
    uint32_t crc = crc32_ieee(out.data, out.size);
    int64_t t2 = now_us();
    if (crc != hdr.payload_crc32)
        throw std::runtime_error("展開後データの CRC32 不一致");

    ESP_LOGI(TAG, "Model loaded in %.1f ms (decompress %.1f ms, crc %.1f ms)",
             (t2 - t0) / 1000.0, (t1 - t0) / 1000.0, (t2 - t1) / 1000.0);
    return out;
}

#endif

}  // namespace chibi
