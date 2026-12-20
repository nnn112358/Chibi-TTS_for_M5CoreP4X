// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#include "chibi/chibi.h"
#include "chibi/kernels.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace {
thread_local std::string g_err, g_buf;
bool g_fast_mode = false;

template <class F>
auto guard(F &&fn) -> decltype(fn()) {
    try {
        return fn();
    } catch (const std::exception &e) {
        g_err = e.what();
        return {};
    }
}
}  // namespace

extern "C" {

const char *chibi_error() { return g_err.c_str(); }

void *chibi_open(const char *model_path, int threads) {
    return guard([&]() -> void * {
        chibi::set_num_threads(threads > 0 ? threads : 1);
        auto buf = chibi::load_model_file(model_path);
        return new chibi::ChibiTTS(std::move(buf), 0);
    });
}

void chibi_close(void *h) {
    delete static_cast<chibi::ChibiTTS *>(h);
}

void chibi_set_fast_mode(int en) { g_fast_mode = (en != 0); }

const char *chibi_read(void *h, const char *sentence) {
    return guard([&]() -> const char * {
        auto *tts = static_cast<chibi::ChibiTTS *>(h);
        std::u32string reading;
        auto l1 = tts->read(chibi::decode(sentence), &reading, nullptr, g_fast_mode);
        auto dev = chibi::devoice(l1);
        g_buf = chibi::encode(reading) + "\t";
        for (size_t i = 0; i < l1.symbols.size(); i++) {
            if (i) g_buf += ' ';
            g_buf += chibi::symbol_name(l1.symbols[i]);
        }
        g_buf += '\t';
        for (uint8_t p : l1.pitch) g_buf += char('0' + p);
        g_buf += '\t';
        for (size_t i = 0; i < dev.size(); i++) {
            if (i) g_buf += ' ';
            g_buf += chibi::symbol_name(dev[i]);
        }
        return g_buf.c_str();
    });
}

long chibi_speak(void *h, const char *text, const char *voice,
                 float speed, float pitch_shift, float pitch_range, uint32_t seed,
                 float *out, long max_samples) {
    try {
        auto *tts = static_cast<chibi::ChibiTTS *>(h);
        chibi::Options o;
        o.voice = voice;
        o.speed = speed;
        o.pitch_shift = pitch_shift;
        o.pitch_range = pitch_range;
        o.seed = seed;
        o.fast_mode = g_fast_mode;
        auto wave = tts->speak(text, o);
        long n = std::min<long>((long)wave.size(), max_samples);
        std::memcpy(out, wave.data(), n * sizeof(float));
        return n;
    } catch (const std::exception &e) {
        g_err = e.what();
        return -1;
    }
}

// 1 文の Layer1（symbol ids, pitch）を直接渡して f0 と harmonic ケプストラムを取り出す（精度評価用）
long chibi_synth_features(void *h, const uint8_t *symbols, const uint8_t *pitch, int n_sym,
                          const char *voice, float speed, float pitch_shift, float pitch_range,
                          float *out_f0, float *out_harmonic, long max_frames) {
    try {
        auto *tts = static_cast<chibi::ChibiTTS *>(h);
        chibi::Layer1 l1;
        l1.symbols.assign(symbols, symbols + n_sym);
        l1.pitch.assign(pitch, pitch + n_sym);
        chibi::Options o;
        o.voice = voice;
        o.speed = speed;
        o.pitch_shift = pitch_shift;
        o.pitch_range = pitch_range;
        o.fast_mode = g_fast_mode;
        std::vector<float> f0, harm;
        tts->synthesize(l1, o, nullptr, nullptr, &f0, &harm);
        long frames = std::min<long>((long)f0.size(), max_frames);
        if (out_f0) std::memcpy(out_f0, f0.data(), frames * sizeof(float));
        if (out_harmonic) std::memcpy(out_harmonic, harm.data(), frames * chibi::HARMONIC * sizeof(float));
        return frames;
    } catch (const std::exception &e) {
        g_err = e.what();
        return -1;
    }
}

}  // extern "C"
