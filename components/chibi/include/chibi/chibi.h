// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "chibi/model_format.h"

namespace chibi {

// ---------------------------------------------------------------- 文字処理（text.cpp）
struct NothingToRead : std::runtime_error { using runtime_error::runtime_error; };
struct TooLong : std::runtime_error { using runtime_error::runtime_error; };

std::u32string decode(const std::string &utf8);
std::string encode(const std::u32string &text);
std::u32string normalize(const std::u32string &text);
std::u32string finished(const std::u32string &text);
std::vector<std::u32string> sentences(const std::u32string &text);
std::vector<std::u32string> shorter(const std::u32string &text);
std::vector<std::u32string> split_moras(const std::u32string &kana);

class Words {
public:
    void load(const std::string &path);
    void load_memory(const char *data, size_t len);
    std::u32string substitute(const std::u32string &text) const;

private:
    const char *find(const std::string &key) const;
    std::string data_;
    std::vector<uint32_t> at_;
    int longest_ = 1;
};

struct Layer1 {
    std::vector<uint8_t> symbols, pitch;
};

Layer1 layer1(const std::u32string &text, const std::u32string &reading, const std::vector<bool> &long_vowel);
std::vector<uint8_t> devoice(const Layer1 &x);
const char *symbol_name(int id);
bool is_phone(int id);
bool is_vowel(int id);
bool is_edge(int id);

// ---------------------------------------------------------------- ボコーダ（vocoder.cpp）
constexpr int RATE = 24000, HOP = 256, CAUSAL = 80, ANTI = 16, NOISE_CEP = 32;
constexpr int HARMONIC = CAUSAL + ANTI + 2, NOISE = NOISE_CEP + 4;

using Sink = std::function<void(const float *, int)>;
void vocode(const float *f0, const float *harmonic, const float *noise, int frames,
            uint32_t seed, float phase_depth, const Sink &sink, bool fast_mode = false);

// ---------------------------------------------------------------- 計測
struct Timings {
    double yomi_reader_ms = 0;
    double yomi_accent_ms = 0;
    double tts_encoder_ms = 0;
    double tts_prosody_ms = 0;
    double tts_acoustic_ms = 0;
    double vocoder_ms = 0;
    int frames = 0;

    double yomi_ms() const { return yomi_reader_ms + yomi_accent_ms; }
    double tts_nn_ms() const { return tts_encoder_ms + tts_prosody_ms + tts_acoustic_ms; }
    double voice_ms() const { return tts_nn_ms() + vocoder_ms; }
    double total_ms() const { return yomi_ms() + voice_ms(); }
    double audio_s() const { return (double)frames * HOP / RATE; }
};

// ---------------------------------------------------------------- 本体（engine.cpp）
struct Options {
    std::string voice = "yamato";
    float speed = 1.0f, pitch_shift = 0.0f, pitch_range = 1.0f;
    uint32_t seed = 0;
    bool skip_phase_noise = false;  // 位相ジッタ省略オプション
    bool fast_mode = false;         // 高速モード（U-Net T/2 声スタック・int8 ヘッド・50% 重複ボコーダ）
};

struct ModelBuffer {
    uint8_t *data = nullptr;
    size_t size = 0;
    ~ModelBuffer();
    ModelBuffer() = default;
    ModelBuffer(const ModelBuffer &) = delete;
    ModelBuffer &operator=(const ModelBuffer &) = delete;
    ModelBuffer(ModelBuffer &&o) noexcept : data(o.data), size(o.size) { o.data = nullptr; o.size = 0; }
    ModelBuffer &operator=(ModelBuffer &&o) noexcept;
};

// model.bin を展開して読み込む（PC はファイルから、ESP32-P4 はパーティションから）
ModelBuffer load_model_file(const std::string &path);
#ifdef ESP_PLATFORM
ModelBuffer load_model_partition(const char *label = "model");
#endif

class ChibiTTS {
public:
    // buffer の所有権を受け取り、推論エンジンを初期化する
    explicit ChibiTTS(ModelBuffer &&buffer, size_t sram_staging_bytes = 256 * 1024,
                      bool start_low_memory = false);
    ~ChibiTTS();

    Layer1 read(const std::u32string &sentence, std::u32string *reading = nullptr,
                Timings *timings = nullptr, bool fast_mode = false) const;
    void synthesize(const Layer1 &x, const Options &o, const Sink &sink, Timings *timings = nullptr,
                    std::vector<float> *out_f0 = nullptr, std::vector<float> *out_harmonic = nullptr) const;
    void speak_stream(const std::string &text, const Options &o, const Sink &sink, Timings *timings = nullptr) const;
    std::vector<float> speak(const std::string &text, const Options &o, Timings *timings = nullptr) const;

    const std::vector<std::string> &voices() const { return voices_; }
    bool has_voice(const std::string &name) const;
    std::string next_voice(const std::string &cur) const;
    void set_low_memory(bool en);
    bool is_low_memory() const { return low_memory_; }
    size_t staging_bytes() const { return staging_bytes_; }
    Words words;

private:
    struct Codes {
        std::vector<std::pair<std::u32string, int>> table;
        int operator()(const std::u32string &key) const;
    };

    const TensorView &tensor(const std::string &name) const;
    bool has_tensor(const std::string &name) const;

    ModelBuffer buf_;
    std::unordered_map<std::string, TensorView> tensors_;
    std::vector<std::u32string> tokens_, boundaries_;
    std::vector<std::string> voices_;
    struct VoiceSpec {
        std::string name;
        std::string prefix;  // "t.", "t1.", ...
        int local_id = 0;
        float phase_noise = 0.0f;
    };
    std::vector<VoiceSpec> voice_specs_;
    Codes chars_, moras_;
    int yomi_enc_layers_ = 0, yomi_slot_layers_ = 0, yomi_acc_layers_ = 0;

    mutable int8_t *staging_ = nullptr;
    size_t staging_bytes_ = 0;
    size_t default_staging_bytes_ = 0;
    bool low_memory_ = false;
    float *row_sums_buf_ = nullptr;

    // 高速モード用の起動時 int8 パック済みヘッド重み（y.out / 各モデルの vocoder.harmonic & noise）
    struct FastHead {
        TensorView tv;
        int8_t *w = nullptr;
        float *s = nullptr;
        FastHead() = default;
        FastHead(const FastHead &) = delete;
        FastHead &operator=(const FastHead &) = delete;
        FastHead(FastHead &&o) noexcept : tv(o.tv), w(o.w), s(o.s) { o.w = nullptr; o.s = nullptr; }
        FastHead &operator=(FastHead &&o) noexcept {
            if (this != &o) {
                reset();
                tv = o.tv; w = o.w; s = o.s;
                o.w = nullptr; o.s = nullptr;
            }
            return *this;
        }
        void reset() noexcept;
        ~FastHead();
    };
    struct TtsModelMeta {
        int enc_layers = 0, pros_layers = 0, acou_layers = 0;
        FastHead fast_voc_harm, fast_voc_noise;
    };
    FastHead fast_y_out_;
    std::unordered_map<std::string, TtsModelMeta> tts_models_;
};

}  // namespace chibi
