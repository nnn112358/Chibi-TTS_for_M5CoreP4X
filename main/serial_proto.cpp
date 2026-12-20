// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#include "serial_proto.h"
#include "app_state.h"
#include "bench.h"
#include "ui.h"
#include "chibi/kernels.h"

#include <M5Unified.h>
#include <driver/usb_serial_jtag.h>
#include <esp_chip_info.h>
#include <esp_heap_caps.h>
#include <esp_psram.h>

#include <algorithm>
#include <cstdio>
#include <sstream>
#include <string>

namespace corep4x {

void send_base64(const uint8_t *data, size_t len) {
    static const char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    char line[1024];
    size_t pos = 0;
    while (pos < len) {
        size_t chunk = std::min<size_t>(576, len - pos);
        size_t out = 0;
        for (size_t i = 0; i < chunk; i += 3) {
            uint32_t v = ((uint32_t)data[pos + i]) << 16;
            if (i + 1 < chunk) v |= ((uint32_t)data[pos + i + 1]) << 8;
            if (i + 2 < chunk) v |= (uint32_t)data[pos + i + 2];
            line[out++] = B64[(v >> 18) & 63];
            line[out++] = B64[(v >> 12) & 63];
            line[out++] = (i + 1 < chunk) ? B64[(v >> 6) & 63] : '=';
            line[out++] = (i + 2 < chunk) ? B64[v & 63] : '=';
        }
        line[out] = '\0';
        std::printf("@WAV_DATA %s\n", line);
        std::fflush(stdout);
        pos += chunk;
    }
}

namespace {

void handle_serial_line(const std::string &line) {
    if (line.empty()) return;
    auto &st = app_state();
    std::istringstream iss(line);
    std::string cmd;
    iss >> cmd;

    if (cmd == "PING") {
        std::printf("@PONG\n");
    } else if (cmd == "INFO") {
        esp_chip_info_t ci;
        esp_chip_info(&ci);
        std::string vlist;
        if (st.tts) {
            const auto &vs = st.tts->voices();
            for (size_t i = 0; i < vs.size(); i++) {
                if (i) vlist += ',';
                vlist += vs[i];
            }
        }
        std::printf("@INFO cores=%d rev=%d psram=%u pie=%d model=%d spk=%d mode=%s fast=%d lowmem=%d staging=%u free_int=%u largest_int=%u free_psram=%u voice=%s voices=%s\n",
                    ci.cores, ci.revision, (unsigned)esp_psram_get_size(),
                    chibi::pie_is_enabled() ? 1 : 0, st.model_ok ? 1 : 0, st.spk_enabled ? 1 : 0,
                    mode_slug(st.mode), st.fast_mode ? 1 : 0, st.low_mem ? 1 : 0,
                    (unsigned)(st.tts ? st.tts->staging_bytes() : 0),
                    (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                    (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
                    (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
                    st.voice.c_str(), vlist.c_str());
    } else if (cmd == "BENCH") {
        auto b = run_matmul_bench();
        std::printf("@BENCH raw_1c=%.3f raw_2c=%.3f c_1core=%.3f pie_1core=%.3f pie_2core=%.3f psram_mbs=%.1f\n",
                    b.raw_pie_1c_gmacs, b.raw_pie_2c_gmacs, b.c_1core_gmacs,
                    b.pie_1core_gmacs, b.pie_2core_gmacs, b.psram_copy_mbs);
    } else if (cmd == "PIE") {
        int en = 1;
        iss >> en;
        chibi::pie_set_enabled(en != 0 && st.pie_ok);
        std::printf("@OK pie=%d\n", chibi::pie_is_enabled() ? 1 : 0);
    } else if (cmd == "THREADS") {
        int thr = 2;
        iss >> thr;
        chibi::set_num_threads(thr);
        std::printf("@OK threads=%d\n", chibi::get_num_threads());
    } else if (cmd == "SPK") {
        int en = 0;
        iss >> en;
        st.spk_enabled = (en != 0);
        if (!st.spk_enabled) M5.Speaker.stop();
        draw_ui();
        std::printf("@OK spk=%d\n", st.spk_enabled ? 1 : 0);
    } else if (cmd == "MODE") {
        std::string arg;
        iss >> arg;
        RunMode target = st.mode;
        bool valid = true;
        if (arg == "0" || arg == "normal" || arg == "NORMAL") target = MODE_NORMAL;
        else if (arg == "1" || arg == "fast" || arg == "FAST") target = MODE_FAST;
        else if (arg == "2" || arg == "eco" || arg == "ECO") target = MODE_ECO;
        else if (arg == "3" || arg == "fast_eco" || arg == "FAST+ECO" || arg == "fast+eco") target = MODE_FAST_ECO;
        else valid = false;

        if (!valid) {
            std::printf("@ERR unknown mode (use 0..3 or normal|fast|eco|fast_eco)\n");
        } else {
            apply_mode(target);
            std::printf("@OK mode=%s fast=%d lowmem=%d staging=%u free_int=%u largest_int=%u free_psram=%u\n",
                        mode_slug(st.mode), st.fast_mode ? 1 : 0, st.low_mem ? 1 : 0,
                        (unsigned)(st.tts ? st.tts->staging_bytes() : 0),
                        (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                        (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
                        (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
        }
    } else if (cmd == "FAST") {
        int en = 1;
        iss >> en;
        apply_mode((RunMode)((st.low_mem ? 2 : 0) | (en != 0 ? 1 : 0)), false);
        std::printf("@OK fast=%d mode=%s\n", st.fast_mode ? 1 : 0, mode_slug(st.mode));
    } else if (cmd == "LOWMEM") {
        int en = 1;
        iss >> en;
        apply_mode((RunMode)((en != 0 ? 2 : 0) | (st.fast_mode ? 1 : 0)));
        std::printf("@OK lowmem=%d mode=%s staging=%u free_int=%u largest_int=%u free_psram=%u\n",
                    st.low_mem ? 1 : 0, mode_slug(st.mode),
                    (unsigned)(st.tts ? st.tts->staging_bytes() : 0),
                    (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                    (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
                    (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    } else if (cmd == "READ") {
        std::string text;
        std::getline(iss >> std::ws, text);
        auto *req = new SpeakRequest{text, st.voice, 0, false, false, true, st.fast_mode, true};
        xQueueSend(st.req_queue, &req, portMAX_DELAY);
        return;
    } else if (cmd == "SPEAK") {
        std::string voice;
        int play = 0, dump_wav = 0;
        uint32_t seed = 0;
        std::string text;
        iss >> voice >> play >> dump_wav >> seed;
        std::getline(iss >> std::ws, text);
        auto *req = new SpeakRequest{text, voice, seed, play != 0, dump_wav != 0, true, st.fast_mode, false};
        xQueueSend(st.req_queue, &req, portMAX_DELAY);
        return;
    } else if (cmd == "SAY") {
        std::string text;
        std::getline(iss >> std::ws, text);
        auto *req = new SpeakRequest{text, st.voice, 0, st.spk_enabled, false, true, st.fast_mode, false};
        xQueueSend(st.req_queue, &req, portMAX_DELAY);
        return;
    } else if (cmd == "VOICE") {
        std::string v;
        iss >> v;
        bool ok = st.tts ? st.tts->has_voice(v) : (v == "yamato" || v == "mio");
        if (ok) {
            st.voice = v;
            draw_ui();
            std::printf("@OK voice=%s\n", st.voice.c_str());
        } else {
            std::printf("@ERR unknown voice: %s\n", v.c_str());
        }
    } else {
        std::printf("@ERR unknown cmd: %s\n", cmd.c_str());
    }
    std::fflush(stdout);
}

}  // namespace

void serial_task(void *) {
    std::string line;
    uint8_t ch = 0;
    while (true) {
        int n = usb_serial_jtag_read_bytes(&ch, 1, pdMS_TO_TICKS(50));
        if (n > 0) {
            if (ch == '\n' || ch == '\r') {
                if (!line.empty()) {
                    handle_serial_line(line);
                    line.clear();
                }
            } else {
                line.push_back((char)ch);
            }
        }
    }
}

}  // namespace corep4x
