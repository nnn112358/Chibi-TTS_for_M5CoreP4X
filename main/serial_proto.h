#pragma once
// USB Serial/JTAG 制御プロトコル & Base64 波形転送
#include <cstddef>
#include <cstdint>

namespace corep4x {

void send_base64(const uint8_t *data, size_t len);
void serial_task(void *);

}  // namespace corep4x
