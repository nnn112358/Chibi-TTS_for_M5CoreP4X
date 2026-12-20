// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// PIE / 行列積 / PSRAM マイクロベンチマーク

namespace corep4x {

struct BenchResult {
    double c_1core_gmacs = 0;
    double pie_1core_gmacs = 0;
    double pie_2core_gmacs = 0;
    double raw_pie_1c_gmacs = 0;
    double raw_pie_2c_gmacs = 0;
    double psram_copy_mbs = 0;
};

BenchResult run_matmul_bench();

}  // namespace corep4x
