// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// USB Serial/JTAG 制御プロトコル & Base64 波形転送
#include <cstddef>
#include <cstdint>

namespace corep4x {

void send_base64(const uint8_t *data, size_t len);
void serial_task(void *);

}  // namespace corep4x
