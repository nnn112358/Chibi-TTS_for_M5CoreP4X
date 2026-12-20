// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#include "chibi/chibi.h"
#include "chibi/kernels.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

static void write_wav(const std::string &path, const std::vector<float> &wave, int rate) {
    std::ofstream f(path, std::ios::binary);
    uint32_t data_bytes = (uint32_t)wave.size() * 2;
    uint32_t chunk_size = 36 + data_bytes;
    uint16_t audio_fmt = 1, channels = 1, block_align = 2, bits = 16;
    uint32_t byte_rate = rate * 2, sub1 = 16;
    f.write("RIFF", 4);
    f.write((char *)&chunk_size, 4);
    f.write("WAVEfmt ", 8);
    f.write((char *)&sub1, 4);
    f.write((char *)&audio_fmt, 2);
    f.write((char *)&channels, 2);
    f.write((char *)&rate, 4);
    f.write((char *)&byte_rate, 4);
    f.write((char *)&block_align, 2);
    f.write((char *)&bits, 2);
    f.write("data", 4);
    f.write((char *)&data_bytes, 4);
    for (float v : wave) {
        float c = v > 1.f ? 1.f : (v < -1.f ? -1.f : v);
        int16_t s = (int16_t)std::lrintf(c * 32767.f);
        f.write((char *)&s, 2);
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <model.bin> <text> [-o out.wav] [--voice yamato|mio] [--threads N] [--fast]\n", argv[0]);
        return 1;
    }
    std::string model_path = argv[1];
    std::string text = argv[2];
    std::string out_path = "out.wav";
    chibi::Options opt;
    int threads = 1;
    for (int i = 3; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-o" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--voice" && i + 1 < argc) opt.voice = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) opt.seed = (uint32_t)std::stoul(argv[++i]);
        else if (a == "--fast") opt.fast_mode = true;
    }
    chibi::set_num_threads(threads);
    auto buf = chibi::load_model_file(model_path);
    chibi::ChibiTTS tts(std::move(buf), 0);
    chibi::Timings t;
    auto wave = tts.speak(text, opt, &t);
    write_wav(out_path, wave, chibi::RATE);
    double dur = (double)wave.size() / chibi::RATE;
    std::printf("OK: %.2fs audio (%zu samples) -> %s\n", dur, wave.size(), out_path.c_str());
    std::printf("Timings: yomi=%.1fms (reader=%.1f, accent=%.1f) voice=%.1fms (enc=%.1f, pros=%.1f, acou=%.1f, voc=%.1f) total=%.1fms RTF=%.3f\n",
                t.yomi_ms(), t.yomi_reader_ms, t.yomi_accent_ms,
                t.voice_ms(), t.tts_encoder_ms, t.tts_prosody_ms, t.tts_acoustic_ms, t.vocoder_ms,
                t.total_ms(), t.total_ms() / 1000.0 / dur);
    return 0;
}
