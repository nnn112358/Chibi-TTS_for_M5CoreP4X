// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#include "app_state.h"
#include "bench.h"
#include "serial_proto.h"
#include "ui.h"

#include "chibi/chibi.h"
#include "chibi/kernels.h"

#include <M5Unified.h>
#include <driver/usb_serial_jtag.h>
#include <esp_chip_info.h>
#include <esp_heap_caps.h>
#include <esp_log.h>
#include <esp_psram.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <freertos/task.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace corep4x {

static const char *TAG = "corep4x";

AppState &app_state() {
    static AppState st;
    return st;
}

void apply_mode(RunMode m, bool update_status) {
    auto &st = app_state();
    bool fast = (m == MODE_FAST || m == MODE_FAST_ECO);
    bool eco = (m == MODE_ECO || m == MODE_FAST_ECO);
    {
        std::lock_guard<std::mutex> tts_lk(st.tts_mtx);
        st.mode = m;
        st.fast_mode = fast;
        st.low_mem = eco;
        if (st.tts) st.tts->set_low_memory(eco);
        else chibi::set_low_memory(eco);
    }
    if (update_status) {
        std::lock_guard<std::mutex> lk(st.ui_mtx);
        char sbuf[96];
        std::snprintf(sbuf, sizeof(sbuf), "モード: %s (SRAM %uKB空き)",
                      mode_label(m), (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024));
        st.status = sbuf;
    }
    draw_ui();
}

namespace {

void print_time_line(const chibi::Timings &t, double dur, double rtf, bool fast_mode, bool low_mem, size_t psram_before) {
    size_t min_psram = chibi::mem_min_free_psram();
    size_t min_int = chibi::mem_min_free_internal();
    size_t work_psram = (psram_before > min_psram) ? (psram_before - min_psram) : 0;
    std::printf("@TIME yomi_r=%.1f yomi_a=%.1f enc=%.1f pros=%.1f acou=%.1f voc=%.1f total=%.1f audio_s=%.3f rtf=%.3f fast=%d lowmem=%d work_psram=%u min_psram=%u min_int=%u free_int=%u free_psram=%u\n",
                t.yomi_reader_ms, t.yomi_accent_ms,
                t.tts_encoder_ms, t.tts_prosody_ms,
                t.tts_acoustic_ms, t.vocoder_ms,
                t.total_ms(), dur, rtf, fast_mode ? 1 : 0, low_mem ? 1 : 0,
                (unsigned)work_psram, (unsigned)min_psram, (unsigned)min_int,
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    std::fflush(stdout);
}

void tts_worker_task(void *) {
    auto &st = app_state();
    std::vector<int16_t> pcm_buf[2];
    int buf_idx = 0;

    while (true) {
        SpeakRequest *req = nullptr;
        if (xQueueReceive(st.req_queue, &req, portMAX_DELAY) != pdTRUE || !req) continue;
        std::unique_ptr<SpeakRequest> guard(req);

        if (!st.tts) {
            if (req->from_serial) {
                std::printf("@ERR model not loaded: %s\n", st.error_msg.c_str());
                std::fflush(stdout);
            }
            continue;
        }

        if (req->read_only) {
            try {
                std::lock_guard<std::mutex> tts_lk(st.tts_mtx);
                std::u32string reading;
                chibi::Timings t;
                auto l1 = st.tts->read(chibi::decode(req->text), &reading, &t, req->fast_mode);
                std::string syms, pits;
                for (size_t i = 0; i < l1.symbols.size(); i++) {
                    if (i) syms += ' ';
                    syms += chibi::symbol_name(l1.symbols[i]);
                }
                for (uint8_t p : l1.pitch) pits += char('0' + p);
                std::printf("@READ %s\t%s\t%s\tyomi_ms=%.1f\n",
                            chibi::encode(reading).c_str(), syms.c_str(), pits.c_str(), t.yomi_ms());
                std::fflush(stdout);
            } catch (const std::exception &e) {
                std::printf("@ERR %s\n", e.what());
                std::fflush(stdout);
            }
            continue;
        }

        const char *mtag = mode_label((RunMode)((st.low_mem ? 2 : 0) | (req->fast_mode ? 1 : 0)));
        {
            std::lock_guard<std::mutex> lk(st.ui_mtx);
            st.cur_text = req->text;
            st.status = "合成中 (" + req->voice + " / " + mtag + ")";
        }
        draw_ui();

        try {
            std::lock_guard<std::mutex> tts_lk(st.tts_mtx);
            chibi::Options opt;
            opt.voice = req->voice;
            opt.seed = req->seed;
            opt.fast_mode = req->fast_mode;
            chibi::Timings total_t;
            size_t psram_before = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
            chibi::mem_reset_peak();

            if (req->dump_wav) {
                auto wave = st.tts->speak(req->text, opt, &total_t);
                chibi::mem_sample_peak();
                double dur = (double)wave.size() / chibi::RATE;
                double rtf = dur > 0 ? (total_t.total_ms() / 1000.0 / dur) : 0;

                if (req->play && !wave.empty()) {
                    auto &pcm = pcm_buf[buf_idx];
                    pcm.resize(wave.size());
                    for (size_t i = 0; i < wave.size(); i++) {
                        float v = std::max(-1.f, std::min(1.f, wave[i]));
                        pcm[i] = (int16_t)std::lrintf(v * 32767.f);
                    }
                    M5.Speaker.playRaw(pcm.data(), pcm.size(), chibi::RATE, false, 1, 0, true);
                    buf_idx ^= 1;
                }

                std::printf("@WAV_BEGIN %zu %d\n", wave.size(), chibi::RATE);
                std::fflush(stdout);
                send_base64(reinterpret_cast<const uint8_t *>(wave.data()), wave.size() * sizeof(float));
                std::printf("@WAV_END\n");
                print_time_line(total_t, dur, rtf, req->fast_mode, st.low_mem, psram_before);

                std::string done_st = std::string("完了 [") + mtag + "] " + (req->play ? "(再生中)" : "(無音)");
                update_stats_ui(total_t, dur, done_st);
                draw_ui();
            } else {
                auto pieces = chibi::sentences(chibi::finished(chibi::decode(req->text)));
                std::reverse(pieces.begin(), pieces.end());
                chibi::Options one = opt;
                size_t total_samples = 0;

                while (!pieces.empty()) {
                    std::u32string piece = pieces.back();
                    pieces.pop_back();
                    std::vector<float> wave;
                    const bool keep_wave = req->play || !st.low_mem;
                    if (keep_wave) wave.reserve(96000);
                    size_t piece_samples = 0;
                    try {
                        auto l1 = st.tts->read(piece, nullptr, &total_t, one.fast_mode);
                        st.tts->synthesize(l1, one, [&](const float *blk, int sz) {
                            if (keep_wave) wave.insert(wave.end(), blk, blk + sz);
                            piece_samples += (size_t)sz;
                        }, &total_t);
                        chibi::mem_sample_peak();
                    } catch (const chibi::NothingToRead &) {
                        continue;
                    } catch (const chibi::TooLong &) {
                        auto parts = chibi::shorter(piece);
                        if (parts.empty()) throw;
                        pieces.insert(pieces.end(), parts.rbegin(), parts.rend());
                        continue;
                    }
                    one.seed++;

                    total_samples += piece_samples;
                    if (req->play && !wave.empty()) {
                        float peak = 0.f;
                        for (float v : wave) peak = std::max(peak, std::fabs(v));
                        float scale = (peak > 0.99f) ? (0.99f / peak) : 1.0f;

                        while (M5.Speaker.isPlaying(0) >= 2) {
                            vTaskDelay(pdMS_TO_TICKS(10));
                        }
                        auto &pcm = pcm_buf[buf_idx];
                        pcm.resize(wave.size());
                        for (size_t i = 0; i < wave.size(); i++) {
                            float v = std::max(-1.f, std::min(1.f, wave[i] * scale));
                            pcm[i] = (int16_t)std::lrintf(v * 32767.f);
                        }
                        M5.Speaker.playRaw(pcm.data(), pcm.size(), chibi::RATE, false, 1, 0, false);
                        buf_idx ^= 1;
                    }
                }

                double dur = (double)total_samples / chibi::RATE;
                double rtf = dur > 0 ? (total_t.total_ms() / 1000.0 / dur) : 0;
                if (req->from_serial) {
                    print_time_line(total_t, dur, rtf, req->fast_mode, st.low_mem, psram_before);
                }
                char sbuf[96];
                std::snprintf(sbuf, sizeof(sbuf), "完了 [%s] SRAM %uKB空き",
                              mtag, (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024));
                update_stats_ui(total_t, dur, sbuf);
                draw_ui();
            }
        } catch (const std::exception &e) {
            if (req->from_serial) {
                std::printf("@ERR %s\n", e.what());
                std::fflush(stdout);
            }
            {
                std::lock_guard<std::mutex> lk(st.ui_mtx);
                st.status = std::string("エラー: ") + e.what();
            }
            draw_ui();
        }
    }
}

}  // namespace
}  // namespace corep4x

extern "C" void app_main() {
    using namespace corep4x;
    auto &st = app_state();

    usb_serial_jtag_driver_config_t usj_cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    usj_cfg.rx_buffer_size = 2048;
    usj_cfg.tx_buffer_size = 2048;
    usb_serial_jtag_driver_install(&usj_cfg);

    auto cfg = M5.config();
    cfg.internal_spk = true;
    M5.begin(cfg);
    M5.Display.setRotation(0);
    M5.Speaker.setVolume(st.volume);
    st.spk_enabled = false;

    ESP_LOGI(TAG, "=== Chibi-TTS for M5CoreP4X Boot ===");
    esp_chip_info_t ci;
    esp_chip_info(&ci);
    ESP_LOGI(TAG, "Chip rev=%d, cores=%d, PSRAM=%u bytes", ci.revision, ci.cores, (unsigned)esp_psram_get_size());

    st.status = "PIE 自己テスト中...";
    draw_ui();

    st.pie_ok = chibi::pie_self_test(true);
    auto bench = run_matmul_bench();
    ESP_LOGI(TAG, "Bench: C_1c=%.3f, PIE_1c=%.3f, PIE_2c=%.3f GMAC/s, PSRAM=%.1f MB/s",
             bench.c_1core_gmacs, bench.pie_1core_gmacs, bench.pie_2core_gmacs, bench.psram_copy_mbs);

    st.status = "モデル展開中 (Flash -> PSRAM)...";
    draw_ui();

    try {
        auto model_buf = chibi::load_model_partition("model");
        size_t largest_int = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL);
        size_t staging = (largest_int >= 180 * 1024) ? (128 * 1024) : (64 * 1024);
        ESP_LOGI(TAG, "Internal SRAM largest=%u, staging=%u", (unsigned)largest_int, (unsigned)staging);
        st.tts = std::make_unique<chibi::ChibiTTS>(std::move(model_buf), staging);
        st.model_ok = true;
        char head[128], det[128];
        std::snprintf(head, sizeof(head), "PIE %.2f GMAC/s (2コア)", bench.pie_2core_gmacs);
        std::snprintf(det, sizeof(det), "PSRAM %.0f MB/s | 空き %.1f MB",
                      bench.psram_copy_mbs, heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1e6);
        st.cur_headline = head;
        st.cur_detail = det;
        st.status = st.pie_ok ? "待機中 (例文をタッチ)" : "警告: PIE失敗・C動作中";
    } catch (const std::exception &e) {
        st.model_ok = false;
        st.error_msg = e.what();
        st.status = std::string("読込エラー: ") + e.what();
        ESP_LOGE(TAG, "Model load failed: %s", e.what());
    }
    draw_ui();

    st.req_queue = xQueueCreate(8, sizeof(SpeakRequest *));
    xTaskCreatePinnedToCore(tts_worker_task, "chibi_tts", 24576, nullptr, 5, nullptr, 0);
    xTaskCreatePinnedToCore(serial_task, "chibi_ser", 8192, nullptr, 4, nullptr, 0);

    while (true) {
        M5.update();
        auto t = M5.Touch.getDetail();
        if (t.wasClicked()) {
            handle_touch(t.x, t.y);
        }
        vTaskDelay(pdMS_TO_TICKS(20));
    }
}
