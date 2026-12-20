// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// CoreP4X アプリ共有状態・4 動作モード定義・発話リクエストキュー
#include "chibi/chibi.h"

#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

namespace corep4x {

// 4 動作モード: NORMAL / FAST / ECO / FAST+ECO
enum RunMode : int {
    MODE_NORMAL   = 0,  // 標準（高音質・SRAM 128KB ステージング）
    MODE_FAST     = 1,  // 高速（U-Net T/2 声スタック・50% 重複ボコーダ・SRAM 128KB）
    MODE_ECO      = 2,  // 省メモリ（高音質・SRAM ステージング/LUT 解放で約 255KB 空き）
    MODE_FAST_ECO = 3,  // 高速＋省メモリ（最速・最小メモリ）
};

inline const char *mode_label(RunMode m) {
    switch (m) {
        case MODE_NORMAL:   return "NORMAL";
        case MODE_FAST:     return "FAST";
        case MODE_ECO:      return "ECO";
        case MODE_FAST_ECO: return "FAST+ECO";
    }
    return "NORMAL";
}

inline const char *mode_slug(RunMode m) {
    switch (m) {
        case MODE_NORMAL:   return "normal";
        case MODE_FAST:     return "fast";
        case MODE_ECO:      return "eco";
        case MODE_FAST_ECO: return "fast_eco";
    }
    return "normal";
}

inline uint32_t mode_color(RunMode m) {
    switch (m) {
        case MODE_NORMAL:   return 0x334155u;  // slate
        case MODE_FAST:     return 0xB45309u;  // amber
        case MODE_ECO:      return 0x0F766Eu;  // teal
        case MODE_FAST_ECO: return 0x1D4ED8u;  // royal blue
    }
    return 0x334155u;
}

inline constexpr const char *PRESETS[] = {
    "今日はとてもいい天気ですね。",
    "駅の近くに新しいパン屋ができました。",
    "明日の会議は午後三時から始まります。",
    "窓を開けると、涼しい風が入ってきた。今日は散歩日和ですね。",
    "冷たい水を一杯いただけますか？",
    "Thank you と言って、iPhoneでGoogleを開いた！",
};
inline constexpr int NUM_PRESETS = sizeof(PRESETS) / sizeof(PRESETS[0]);

struct SpeakRequest {
    std::string text;
    std::string voice;
    uint32_t seed = 0;
    bool play = false;
    bool dump_wav = false;
    bool from_serial = false;
    bool fast_mode = false;
    bool read_only = false;
};

struct AppState {
    std::unique_ptr<chibi::ChibiTTS> tts;
    bool pie_ok = false;
    bool model_ok = false;
    bool spk_enabled = false;  // スピーカーはデフォルト OFF
    RunMode mode = MODE_NORMAL;
    bool fast_mode = false;
    bool low_mem = false;
    std::string error_msg;
    std::string voice = "yamato";
    std::string status = "起動中...";
    std::string cur_text;
    std::string cur_headline;
    std::string cur_detail;
    int selected_preset = -1;
    int volume = 200;

    std::mutex ui_mtx;
    std::mutex tts_mtx;
    QueueHandle_t req_queue = nullptr;
};

AppState &app_state();
void apply_mode(RunMode m, bool update_status = true);

}  // namespace corep4x
