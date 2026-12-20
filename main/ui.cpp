// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#include "ui.h"

#include <M5Unified.h>
#include <lgfx/v1/lgfx_fonts.hpp>

#include <cstdio>

namespace corep4x {
namespace {

constexpr int W = 480;
constexpr uint32_t COL_BG       = 0x10141Cu;
constexpr uint32_t COL_HEADER   = 0x161D2Au;
constexpr uint32_t COL_CARD     = 0x1B2230u;
constexpr uint32_t COL_CARD_ACT = 0x263A5Cu;
constexpr uint32_t COL_ACCENT   = 0x3B82F6u;
constexpr uint32_t COL_OK       = 0x22C55Eu;
constexpr uint32_t COL_WARN     = 0xF59E0Bu;
constexpr uint32_t COL_ERR      = 0xEF4444u;
constexpr uint32_t COL_TEXT     = 0xF1F5F9u;
constexpr uint32_t COL_SUB      = 0x94A3B8u;

}  // namespace

void draw_ui() {
    auto &st = app_state();
    std::lock_guard<std::mutex> lk(st.ui_mtx);
    auto &d = M5.Display;
    d.startWrite();
    d.fillScreen(COL_BG);

    // ヘッダ (y: 0..56)
    d.fillRect(0, 0, W, 56, COL_HEADER);
    d.setFont(&fonts::lgfxJapanGothic_24);
    d.setTextColor(COL_TEXT);
    d.setCursor(10, 16);
    d.print("chibi");

    d.setFont(&fonts::Font2);
    d.setTextDatum(middle_center);

    // 1. 4 モード循環切替ボタン: NORMAL → FAST → ECO → FAST+ECO (x: 96..220)
    d.fillRoundRect(96, 10, 124, 36, 8, mode_color(st.mode));
    d.setTextColor(st.mode == MODE_NORMAL ? COL_SUB : COL_TEXT);
    d.drawString(mode_label(st.mode), 158, 28);

    // 2. スピーカー ON/OFF ボタン (x: 228..344)
    d.fillRoundRect(228, 10, 116, 36, 8, st.spk_enabled ? 0x15803Du : 0x334155u);
    d.setTextColor(st.spk_enabled ? COL_TEXT : COL_SUB);
    d.drawString(st.spk_enabled ? "SPK ON" : "SPK OFF", 286, 28);

    // 3. 声切替ボタン (x: 352..468)
    d.fillRoundRect(352, 10, 116, 36, 8, COL_ACCENT);
    d.setTextColor(COL_TEXT);
    d.drawString(st.voice.c_str(), 410, 28);
    d.setTextDatum(top_left);

    // ステータス・計測カード (y: 64..202)
    d.fillRoundRect(12, 64, W - 24, 138, 10, COL_CARD);

    d.setFont(&fonts::lgfxJapanGothic_20);
    d.setTextColor(st.model_ok ? COL_OK : COL_ERR);
    d.setCursor(22, 72);
    d.print(st.status.c_str());

    if (!st.cur_text.empty()) {
        d.setFont(&fonts::lgfxJapanGothic_20);
        d.setTextColor(COL_TEXT);
        d.setClipRect(22, 98, W - 44, 26);
        d.setCursor(22, 100);
        d.print(st.cur_text.c_str());
        d.clearClipRect();
    }

    if (!st.cur_headline.empty()) {
        d.setFont(&fonts::lgfxJapanGothic_24);
        d.setTextColor(COL_WARN);
        d.setCursor(22, 132);
        d.print(st.cur_headline.c_str());
    }

    if (!st.cur_detail.empty()) {
        d.setFont(&fonts::lgfxJapanGothic_20);
        d.setTextColor(COL_SUB);
        d.setCursor(22, 168);
        d.print(st.cur_detail.c_str());
    }

    // 例文ボタン 6 件 (y: 210..474)
    d.setFont(&fonts::lgfxJapanGothic_20);
    for (int i = 0; i < NUM_PRESETS; i++) {
        int y = 210 + i * 44;
        uint32_t bg = (i == st.selected_preset) ? COL_CARD_ACT : COL_CARD;
        d.fillRoundRect(12, y, W - 24, 38, 8, bg);
        if (i == st.selected_preset) {
            d.drawRoundRect(12, y, W - 24, 38, 8, COL_ACCENT);
        }
        d.setTextColor(COL_TEXT);
        d.setClipRect(22, y + 6, W - 44, 28);
        d.setCursor(22, y + 8);
        d.print(PRESETS[i]);
        d.clearClipRect();
    }
    d.endWrite();
}

void update_stats_ui(const chibi::Timings &t, double dur, const std::string &status) {
    double rtf = dur > 0 ? (t.total_ms() / 1000.0 / dur) : 0;
    char head[128], det[128];
    std::snprintf(head, sizeof(head), "計 %.0f ms / %.2f s  RTF %.2f", t.total_ms(), dur, rtf);
    std::snprintf(det, sizeof(det), "読み %.0f + 声 %.0f + 波形 %.0f ms",
                  t.yomi_ms(), t.tts_nn_ms(), t.vocoder_ms);
    auto &st = app_state();
    std::lock_guard<std::mutex> lk(st.ui_mtx);
    st.status = status;
    st.cur_headline = head;
    st.cur_detail = det;
}

void handle_touch(int tx, int ty) {
    auto &st = app_state();
    if (ty < 56) {
        if (tx >= 92 && tx < 224) {
            apply_mode((RunMode)(((int)st.mode + 1) & 3));
        } else if (tx >= 224 && tx < 348) {
            st.spk_enabled = !st.spk_enabled;
            if (!st.spk_enabled) M5.Speaker.stop();
            draw_ui();
        } else if (tx >= 348) {
            if (st.tts && !st.tts->voices().empty()) {
                st.voice = st.tts->next_voice(st.voice);
            } else {
                st.voice = (st.voice == "yamato") ? "mio" : "yamato";
            }
            draw_ui();
        }
    } else if (ty >= 210) {
        int idx = (ty - 210) / 44;
        if (idx >= 0 && idx < NUM_PRESETS && st.model_ok) {
            st.selected_preset = idx;
            auto *req = new SpeakRequest{PRESETS[idx], st.voice, 0, st.spk_enabled, false, false, st.fast_mode, false};
            xQueueSend(st.req_queue, &req, 0);
            draw_ui();
        }
    }
}

}  // namespace corep4x
