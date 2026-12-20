// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// M5Unified 480×480 タッチ UI 描画・入力処理
#include "app_state.h"

namespace corep4x {

void draw_ui();
void update_stats_ui(const chibi::Timings &t, double dur, const std::string &status);
void handle_touch(int tx, int ty);

}  // namespace corep4x
