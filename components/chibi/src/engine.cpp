// Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
// Author: @nnn112358 (https://github.com/nnn112358)
// SPDX-License-Identifier: Apache-2.0
#include "chibi/chibi.h"
#include "chibi/fast_math.h"
#include "chibi/kernels.h"
#include "attention.h"
#include "nn_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <sstream>
#include <stdexcept>

namespace chibi {
namespace {

using namespace detail;

constexpr int MAX_CHARS = 512, MAX_MORAS = 1024, MAX_TOKENS = 512 - 12, MAX_FRAMES = 3000;
constexpr int SLOTS = 6;
constexpr float F0_MIN = 50.f, F0_MAX = 1100.f, F0_REFERENCE = 200.f, PEAK = 0.99f;

}  // namespace

int ChibiTTS::Codes::operator()(const std::u32string &key) const {
    auto it = std::lower_bound(table.begin(), table.end(), key,
                               [](const auto &a, const std::u32string &k) { return a.first < k; });
    return it != table.end() && it->first == key ? it->second : 1;
}

const TensorView &ChibiTTS::tensor(const std::string &name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("テンソルが見つからない: " + name);
    return it->second;
}

bool ChibiTTS::has_tensor(const std::string &name) const {
    return tensors_.find(name) != tensors_.end();
}

ChibiTTS::ChibiTTS(ModelBuffer &&buffer, size_t sram_staging_bytes) : buf_(std::move(buffer)) {
    if (!buf_.data || buf_.size < sizeof(InnerHeader))
        throw std::runtime_error("ModelBuffer が不正");

    const auto *hdr = reinterpret_cast<const InnerHeader *>(buf_.data);
    if (hdr->magic != INNER_MAGIC || hdr->version != FORMAT_VERSION)
        throw std::runtime_error("model.bin 内側ヘッダが不正");

    const auto *toc = reinterpret_cast<const TensorRecord *>(buf_.data + hdr->toc_offset);
    tensors_.reserve(hdr->num_tensors * 2);
    size_t total_row_sums = 0;
    for (uint32_t i = 0; i < hdr->num_tensors; i++) {
        if (toc[i].dtype == DTYPE_Q8_PACKED || toc[i].dtype == DTYPE_Q4_PACKED)
            total_row_sums += toc[i].rows_pad;
    }
    row_sums_buf_ = static_cast<float *>(alloc_aligned(total_row_sums * sizeof(float), false));
    size_t rs_off = 0;

    for (uint32_t i = 0; i < hdr->num_tensors; i++) {
        TensorView tv;
        tv.dtype = toc[i].dtype;
        tv.rows = (int)toc[i].rows;
        tv.cols = (int)toc[i].cols;
        tv.rows_pad = (int)toc[i].rows_pad;
        tv.cols_pad = (int)toc[i].cols_pad;
        tv.group_size = (tv.dtype == DTYPE_Q4_PACKED) ? (toc[i].reserved ? (int)toc[i].reserved : 32) : 0;
        tv.data = buf_.data + toc[i].data_offset;
        tv.scale = toc[i].scale_offset ? reinterpret_cast<const float *>(buf_.data + toc[i].scale_offset) : nullptr;
        if (tv.dtype == DTYPE_Q8_PACKED && row_sums_buf_) {
            float *dst = row_sums_buf_ + rs_off;
            rs_off += tv.rows_pad;
            const int n_blocks = tv.rows_pad / 16;
            const int8_t *wp = tv.i8();
            for (int nb = 0; nb < n_blocks; nb++) {
                int32_t sums[16] = {};
                const int8_t *blk = wp + (size_t)nb * tv.cols_pad * 16;
                for (int k = 0; k < tv.cols; k++) {
                    for (int o = 0; o < 16; o++) sums[o] += blk[k * 16 + o];
                }
                for (int o = 0; o < 16; o++) dst[nb * 16 + o] = (float)sums[o] * tv.scale[nb * 16 + o];
            }
            tv.row_sum = dst;
        } else if (tv.dtype == DTYPE_Q4_PACKED && row_sums_buf_) {
            float *dst = row_sums_buf_ + rs_off;
            rs_off += tv.rows_pad;
            const int n_blocks = tv.rows_pad / 16;
            const int G = tv.group_size;
            const uint8_t *wp = tv.u8();
            if (G == tv.cols_pad) {
                // per-row Q4_1: scale[0..rows_pad-1], min[rows_pad..2*rows_pad-1] (fp32)
                const float *sc_all = tv.scale;
                const float *mn_all = tv.scale + tv.rows_pad;
                const size_t blk_bytes = (size_t)tv.cols_pad * 8;
                for (int nb = 0; nb < n_blocks; nb++) {
                    int32_t qsum[16] = {};
                    const uint8_t *blk = wp + (size_t)nb * blk_bytes;
                    for (int j = 0; j < tv.cols_pad / 2; j++) {
                        int k0 = 2 * j, k1 = 2 * j + 1;
                        const uint8_t *rowp = blk + (size_t)j * 16;
                        if (k0 < tv.cols) {
                            for (int o = 0; o < 16; o++) qsum[o] += (int32_t)(rowp[o] & 0x0Fu);
                        }
                        if (k1 < tv.cols) {
                            for (int o = 0; o < 16; o++) qsum[o] += (int32_t)(rowp[o] >> 4);
                        }
                    }
                    for (int o = 0; o < 16; o++) {
                        dst[nb * 16 + o] = (float)qsum[o] * sc_all[nb * 16 + o] + (float)tv.cols * mn_all[nb * 16 + o];
                    }
                }
            } else {
                const int n_groups = tv.cols_pad / G;
                const size_t grp_bytes = (size_t)G * 8;
                const uint16_t *sm = tv.scale_f16();
                for (int nb = 0; nb < n_blocks; nb++) {
                    float rsum[16] = {};
                    const uint8_t *blk = wp + (size_t)nb * n_groups * grp_bytes;
                    const uint16_t *smb = sm + (size_t)nb * n_groups * 32;
                    for (int g = 0; g < n_groups; g++) {
                        const uint8_t *wg = blk + (size_t)g * grp_bytes;
                        const uint16_t *smg = smb + (size_t)g * 32;
                        int32_t qsum[16] = {};
                        int k_base = g * G;
                        int k_lim = std::min(G, tv.cols - k_base);
                        for (int j = 0; j < G / 2; j++) {
                            int k0 = 2 * j, k1 = 2 * j + 1;
                            const uint8_t *rowp = wg + (size_t)j * 16;
                            if (k0 < k_lim) {
                                for (int o = 0; o < 16; o++) qsum[o] += (int32_t)(rowp[o] & 0x0Fu);
                            }
                            if (k1 < k_lim) {
                                for (int o = 0; o < 16; o++) qsum[o] += (int32_t)(rowp[o] >> 4);
                            }
                        }
                        for (int o = 0; o < 16; o++) {
                            float sc = fp16_to_f32(smg[o]);
                            float mn = fp16_to_f32(smg[16 + o]);
                            rsum[o] += (float)qsum[o] * sc + (float)k_lim * mn;
                        }
                    }
                    for (int o = 0; o < 16; o++) dst[nb * 16 + o] = rsum[o];
                }
            }
            tv.row_sum = dst;
        }
        tensors_.emplace(std::string(toc[i].name), tv);
    }

    auto count_layers = [&](const std::string &prefix, const std::string &suffix) {
        int n = 0;
        while (has_tensor(prefix + std::to_string(n) + suffix)) n++;
        return n;
    };
    tts_enc_layers_ = count_layers("t.encoder.blocks.", ".norm1.weight");
    tts_pros_layers_ = count_layers("t.prosody_stack.blocks.", ".norm1.weight");
    tts_acou_layers_ = count_layers("t.acoustic_stack.blocks.", ".norm1.weight");
    yomi_enc_layers_ = count_layers("y.encoder.layers.", ".norm1.weight");
    yomi_slot_layers_ = count_layers("y.slot_encoder.layers.", ".norm1.weight");
    yomi_acc_layers_ = count_layers("y.accent.decoder.layers.", ".norm1.weight");

    std::string cfg_str(reinterpret_cast<const char *>(buf_.data + hdr->config_offset), hdr->config_size);
    std::istringstream f(cfg_str);
    std::map<std::string, std::vector<std::string>> config;
    for (std::string line; std::getline(f, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t tab = line.find('\t');
        if (tab == line.npos) continue;
        auto &values = config[line.substr(0, tab)];
        while (tab != line.npos) {
            size_t next = line.find('\t', tab + 1);
            values.push_back(line.substr(tab + 1, next == line.npos ? next : next - tab - 1));
            tab = next;
        }
    }
    for (auto &[key, expected] : std::map<std::string, int>{
             {"sample_rate", RATE}, {"hop", HOP}, {"cep_causal", CAUSAL},
             {"cep_anti", ANTI}, {"noise_cep", NOISE_CEP}, {"max_frames", MAX_FRAMES}}) {
        if (config[key].empty() || std::stoi(config[key][0]) != expected)
            throw std::runtime_error("config の " + key + " が一致しない");
    }
    for (size_t i = 0; i < config["symbols"].size(); i++) {
        if (config["symbols"][i] != symbol_name((int)i))
            throw std::runtime_error("config の記号表が一致しない");
    }
    for (auto &s : config["tokens"]) tokens_.push_back(decode(s));
    for (auto &s : config["boundaries"]) boundaries_.push_back(decode(s));
    for (auto &s : config["phase_noise"]) phase_noise_.push_back(std::stof(s));
    voices_ = config["voices"];
    auto load_codes = [&](Codes &codes, const char *name) {
        for (auto &s : config[name]) codes.table.emplace_back(decode(s), (int)codes.table.size());
        std::sort(codes.table.begin(), codes.table.end());
    };
    load_codes(chars_, "chars");
    load_codes(moras_, "moras");

    words.load_memory(reinterpret_cast<const char *>(buf_.data + hdr->words_offset), hdr->words_size);

    default_staging_bytes_ = sram_staging_bytes;
    low_memory_ = (sram_staging_bytes == 0);
    if (!low_memory_ && sram_staging_bytes > 0) {
        size_t want = sram_staging_bytes;
        staging_ = static_cast<int8_t *>(alloc_internal_only(want));
        if (!staging_ && want > 64 * 1024) {
            want = 64 * 1024;
            staging_ = static_cast<int8_t *>(alloc_internal_only(want));
        }
        staging_bytes_ = staging_ ? want : 0;
    }
    chibi::set_low_memory(low_memory_);

    (void)gelu_lut();
    (void)sincos_lut();
    (void)exp_clamped_lut();
    (void)exp_neg_lut();

    // 高速モード用: F32 ヘッド 3 本を起動時に int8 パック（計 ~55 KB PSRAM）
    auto pack_fast_head = [&](const std::string &tname, FastHead &fh) {
        const auto &src = tensor(tname);
        if (src.dtype != DTYPE_F32) return;
        int N = src.rows, K = src.cols;
        int N_pad = align16(N), K_pad = align16(K);
        int n_blocks = N_pad / 16;
        fh.w = static_cast<int8_t *>(alloc_aligned((size_t)n_blocks * K_pad * 16, false));
        fh.s = static_cast<float *>(alloc_aligned((size_t)N_pad * sizeof(float), false));
        if (!fh.w || !fh.s) return;
        std::memset(fh.w, 0, (size_t)n_blocks * K_pad * 16);
        std::memset(fh.s, 0, (size_t)N_pad * sizeof(float));
        const float *wf = src.f32();
        for (int n = 0; n < N; n++) {
            const float *row = wf + (size_t)n * K;
            float max_abs = 0.0f;
            for (int k = 0; k < K; k++) max_abs = std::fmax(max_abs, std::fabs(row[k]));
            float sc = (max_abs > 0.0f) ? (max_abs / 127.0f) : 1.0f;
            float inv = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
            fh.s[n] = sc;
            int nb = n >> 4, o = n & 15;
            int8_t *blk = fh.w + (size_t)nb * K_pad * 16;
            for (int k = 0; k < K; k++) {
                int v = fast_round_i(row[k] * inv);
                if (v > 127) v = 127;
                else if (v < -127) v = -127;
                blk[k * 16 + o] = (int8_t)v;
            }
        }
        fh.tv.dtype = DTYPE_Q8_PACKED;
        fh.tv.rows = N;
        fh.tv.cols = K;
        fh.tv.rows_pad = N_pad;
        fh.tv.cols_pad = K_pad;
        fh.tv.data = reinterpret_cast<const uint8_t *>(fh.w);
        fh.tv.scale = fh.s;
        fh.tv.row_sum = nullptr;
    };
    pack_fast_head("y.out.weight", fast_y_out_);
    pack_fast_head("t.vocoder.harmonic.weight", fast_voc_harm_);
    pack_fast_head("t.vocoder.noise.weight", fast_voc_noise_);
}

ChibiTTS::FastHead::~FastHead() {
    if (w) free_aligned(w);
    if (s) free_aligned(s);
}

ChibiTTS::~ChibiTTS() {
    if (staging_) free_aligned(staging_);
    if (row_sums_buf_) free_aligned(row_sums_buf_);
}

void ChibiTTS::set_low_memory(bool en) {
    if (low_memory_ == en) return;
    low_memory_ = en;
    if (en) {
        if (staging_) {
            free_aligned(staging_);
            staging_ = nullptr;
            staging_bytes_ = 0;
        }
        chibi::set_low_memory(true);
    } else {
        // 断片化防止のため内部 SRAM 専用で連続 128 KB の staging_ を先に確保（PSRAM へは絶対にフォールバックしない）
        size_t want = default_staging_bytes_;
        if (want > 0) {
            staging_ = static_cast<int8_t *>(alloc_internal_only(want));
            if (!staging_ && want > 64 * 1024) {
                want = 64 * 1024;
                staging_ = static_cast<int8_t *>(alloc_internal_only(want));
            }
            staging_bytes_ = staging_ ? want : 0;
        }
        chibi::set_low_memory(false);
    }
}

Layer1 ChibiTTS::read(const std::u32string &sentence, std::u32string *reading,
                      Timings *timings, bool fast_mode) const {
    int64_t t0 = now_us();

    std::u32string text = words.substitute(normalize(sentence));
    if (text.size() > MAX_CHARS) throw TooLong("文字が多すぎる");
    if (text.empty()) throw NothingToRead("空の文");

    const int L = (int)text.size();
    const int C = 256, HEADS = 4, FF = 1024;
    std::vector<int> char_ids(L), pos_ids(L);
    for (int i = 0; i < L; i++) {
        char_ids[i] = chars_(std::u32string(1, text[i]));
        pos_ids[i] = i;
    }

    AlignedBuf<float> emb96((size_t)L * 96);
    AlignedBuf<float> x((size_t)L * C);
    embed_lookup(tensor("y.embed.0.weight"), char_ids.data(), L, emb96.data(), false);
    linear_f32(emb96.data(), L, tensor("y.embed.1.weight"), nullptr, x.data());
    embed_lookup(tensor("y.pos.weight"), pos_ids.data(), L, x.data(), true);

    auto run_torch_layers = [&](float *buf, int T, const std::string &prefix, int n_layers,
                                const float *memory, int T_mem, int attn_step) {
        AlignedBuf<int8_t> norm_q((size_t)T * C);
        AlignedBuf<float> norm_s((size_t)T);
        AlignedBuf<int8_t> ff_q((size_t)T * FF);
        AlignedBuf<float> ff_s((size_t)T), ff_m((size_t)T);

        for (int i = 0; i < n_layers; i++) {
            std::string p = prefix + std::to_string(i) + ".";
            const bool use_fp32_sdpa = (memory != nullptr && !fast_mode);

            layer_norm_quant_sym(buf, T, C, tensor(p + "norm1.weight").f32(), tensor(p + "norm1.bias").f32(),
                                 norm_q.data(), norm_s.data());
            attention_q8_prequant(norm_q.data(), norm_s.data(), T, nullptr, T, C, HEADS,
                                  tensor(p + "self_attn.in_proj_weight"), tensor(p + "self_attn.in_proj_bias").f32(),
                                  tensor(p + "self_attn.out_proj.weight"), tensor(p + "self_attn.out_proj.bias").f32(),
                                  nullptr, buf, staging_, staging_bytes_, use_fp32_sdpa, true, attn_step);

            int ffn_norm_idx = 2;
            if (memory) {
                layer_norm_quant_sym(buf, T, C, tensor(p + "norm2.weight").f32(), tensor(p + "norm2.bias").f32(),
                                     norm_q.data(), norm_s.data());
                attention_q8_prequant(norm_q.data(), norm_s.data(), T, memory, T_mem, C, HEADS,
                                      tensor(p + "multihead_attn.in_proj_weight"), tensor(p + "multihead_attn.in_proj_bias").f32(),
                                      tensor(p + "multihead_attn.out_proj.weight"), tensor(p + "multihead_attn.out_proj.bias").f32(),
                                      nullptr, buf, staging_, staging_bytes_, !fast_mode, true, 1);
                ffn_norm_idx = 3;
            }

            std::string np = p + "norm" + std::to_string(ffn_norm_idx);
            layer_norm_quant_sym(buf, T, C, tensor(np + ".weight").f32(), tensor(np + ".bias").f32(),
                                 norm_q.data(), norm_s.data());
            const auto &w1 = tensor(p + "linear1.weight");
            if (w1.dtype == DTYPE_Q4_PACKED && w1.group_size == w1.cols_pad) {
                matmul_q4_row_fused_act_quant(norm_q.data(), norm_s.data(), nullptr, T, w1.cols_pad,
                                              w1.u8(), w1.scale, w1.scale + w1.rows_pad, nullptr, tensor(p + "linear1.bias").f32(),
                                              FF, ACT_RELU, ff_q.data(), ff_s.data(), ff_m.data(),
                                              staging_, staging_bytes_);
            } else if (w1.dtype == DTYPE_Q4_PACKED) {
                matmul_q4_fused_act_quant(norm_q.data(), norm_s.data(), nullptr, T, w1.cols_pad, w1.group_size,
                                          w1.u8(), w1.scale_f16(), nullptr, tensor(p + "linear1.bias").f32(),
                                          FF, ACT_RELU, ff_q.data(), ff_s.data(), ff_m.data(),
                                          staging_, staging_bytes_);
            } else {
                matmul_q8_fused_act_quant(norm_q.data(), norm_s.data(), nullptr, T, w1.cols_pad,
                                          w1.i8(), w1.scale, nullptr, tensor(p + "linear1.bias").f32(),
                                          FF, ACT_RELU, ff_q.data(), ff_s.data(), ff_m.data(),
                                          staging_, staging_bytes_);
            }
            const auto &w2 = tensor(p + "linear2.weight");
            if (w2.dtype == DTYPE_Q4_PACKED && w2.group_size == w2.cols_pad) {
                matmul_q4_row_packed(ff_q.data(), ff_s.data(), ff_m.data(), T, w2.cols_pad,
                                     w2.u8(), w2.scale, w2.scale + w2.rows_pad, w2.row_sum, tensor(p + "linear2.bias").f32(),
                                     C, align16(C), buf, C, staging_, staging_bytes_, true);
            } else if (w2.dtype == DTYPE_Q4_PACKED) {
                matmul_q4_packed(ff_q.data(), ff_s.data(), ff_m.data(), T, w2.cols_pad, w2.group_size,
                                 w2.u8(), w2.scale_f16(), w2.row_sum, tensor(p + "linear2.bias").f32(),
                                 C, align16(C), buf, C, staging_, staging_bytes_, true);
            } else {
                matmul_q8_packed(ff_q.data(), ff_s.data(), ff_m.data(), T, w2.cols_pad,
                                 w2.i8(), w2.scale, w2.row_sum, tensor(p + "linear2.bias").f32(),
                                 C, align16(C), buf, C, staging_, staging_bytes_, true);
            }
        }
    };

    run_torch_layers(x.data(), L, "y.encoder.layers.", yomi_enc_layers_, nullptr, 0, 1);

    const int S = L * SLOTS;
    AlignedBuf<float> y((size_t)S * C);
    linear_q8(x.data(), L, tensor("y.expand.weight"), tensor("y.expand.bias").f32(),
              y.data(), staging_, staging_bytes_, 0, -1, false, false);

    run_torch_layers(y.data(), S, "y.slot_encoder.layers.", yomi_slot_layers_, nullptr, 0, 1);
    AlignedBuf<float> y_norm((size_t)S * C);
    layer_norm(y.data(), y_norm.data(), S, C, tensor("y.norm.weight").f32(), tensor("y.norm.bias").f32());
    const auto &out_w = (fast_mode && fast_y_out_.w) ? fast_y_out_.tv : tensor("y.out.weight");
    AlignedBuf<float> logits((size_t)S * out_w.rows);
    linear_q8(y_norm.data(), S, out_w, tensor("y.out.bias").f32(), logits.data(), staging_, staging_bytes_);

    std::u32string kana;
    int prev = 0;
    for (int tok : argmax_rows(logits.data(), S, out_w.rows)) {
        if (tok && tok != prev) kana += tokens_[tok];
        prev = tok;
    }

    int64_t t1 = now_us();
    if (timings) timings->yomi_reader_ms += (t1 - t0) / 1000.0;

    auto moras = split_moras(kana);
    if (moras.empty()) throw NothingToRead("読むかなが無い");
    if (moras.size() > MAX_MORAS) throw TooLong("モーラが多すぎる");

    const int M = (int)moras.size();
    std::vector<int> mora_ids(M), mpos_ids(M);
    for (int i = 0; i < M; i++) {
        mora_ids[i] = moras_(moras[i]);
        mpos_ids[i] = i;
    }
    AlignedBuf<float> m_h((size_t)M * C);
    embed_lookup(tensor("y.accent.embed.weight"), mora_ids.data(), M, m_h.data(), false);
    embed_lookup(tensor("y.accent.pos.weight"), mpos_ids.data(), M, m_h.data(), true);

    run_torch_layers(m_h.data(), M, "y.accent.decoder.layers.", yomi_acc_layers_, x.data(), L, 1);
    AlignedBuf<float> m_norm((size_t)M * C);
    layer_norm(m_h.data(), m_norm.data(), M, C, tensor("y.accent.norm.weight").f32(), tensor("y.accent.norm.bias").f32());

    auto head_argmax = [&](const std::string &hname) {
        const auto &hw = tensor("y.accent." + hname + ".weight");
        AlignedBuf<float> lg((size_t)M * hw.rows);
        linear_f32(m_norm.data(), M, hw, tensor("y.accent." + hname + ".bias").f32(), lg.data());
        return argmax_rows(lg.data(), M, hw.rows);
    };
    auto fall = head_argmax("fall");
    auto boundary = head_argmax("boundary");
    auto longs = head_argmax("long");

    std::u32string marked;
    for (int i = 0; i < M; i++) {
        marked += moras[i];
        if (fall[i]) marked += U'\'';
        if (i + 1 < M && boundary[i]) marked += boundaries_[boundary[i]];
    }
    if (reading) *reading = marked;

    int64_t t2 = now_us();
    if (timings) timings->yomi_accent_ms += (t2 - t1) / 1000.0;

    return layer1(text, marked, std::vector<bool>(longs.begin(), longs.end()));
}

void ChibiTTS::synthesize(const Layer1 &x_in, const Options &o, const Sink &sink, Timings *timings,
                          std::vector<float> *out_f0, std::vector<float> *out_harmonic) const {
    if (!(o.speed >= 0.25f && o.speed <= 4.f) || !std::isfinite(o.pitch_shift) || !(o.pitch_range >= 0.f && o.pitch_range <= 3.f))
        throw std::invalid_argument("speed は 0.25〜4、pitch_shift は有限、pitch_range は 0〜3");
    auto found = std::find(voices_.begin(), voices_.end(), o.voice);
    if (found == voices_.end()) throw std::invalid_argument("声が無い: " + o.voice);
    const int voice = (int)(found - voices_.begin());

    auto symbols = devoice(x_in);
    const int N = (int)symbols.size();
    if (N > MAX_TOKENS) throw TooLong("音素が多すぎる");

    const int C = 192, HEADS = 4, FF = 640;

    auto run_tts_stack = [&](float *buf, int T, const std::string &name, int start_layer, int end_layer,
                             const RotaryTable &rot, int kv_step, int ffn_half_layers,
                             bool half_rate_dw = false, bool apply_final_norm = true) {
        const int n_layers = end_layer - start_layer;
        if (n_layers > 0) {
            AlignedBuf<int8_t> q_buf((size_t)T * C);
            AlignedBuf<float> s_buf((size_t)T);
            const int T_half = (T + 1) / 2;
            const int ff_rows = (ffn_half_layers >= n_layers && T > 4) ? T_half : T;
            AlignedBuf<int8_t> ff_q((size_t)ff_rows * FF);
            AlignedBuf<float> ff_s((size_t)ff_rows), ff_m((size_t)ff_rows);
            AlignedBuf<float> ff_out_half;
            if (ffn_half_layers > 0 && T > 4) ff_out_half.reset((size_t)T_half * C);

            for (int i = start_layer; i < end_layer; i++) {
                const int rel = i - start_layer;
                std::string p = name + ".blocks." + std::to_string(i) + ".";
                layer_norm_quant_sym(buf, T, C, tensor(p + "norm1.weight").f32(), tensor(p + "norm1.bias").f32(),
                                     q_buf.data(), s_buf.data());
                attention_q8_prequant(q_buf.data(), s_buf.data(), T, nullptr, T, C, HEADS,
                                      tensor(p + "attention.qkv.weight"), tensor(p + "attention.qkv.bias").f32(),
                                      tensor(p + "attention.out.weight"), tensor(p + "attention.out.bias").f32(),
                                      &rot, buf, staging_, staging_bytes_, false, true, kv_step);

                const bool half_ffn = (rel < ffn_half_layers && T > 4);
                const int ph = i & 1;
                const int T_ffn = half_ffn ? ((T - ph + 1) / 2) : T;
                layer_norm_dw_conv1d_quant_sym(buf, T, C,
                                               tensor(p + "norm2.weight").f32(), tensor(p + "norm2.bias").f32(),
                                               tensor(p + "depthwise.weight"), tensor(p + "depthwise.bias").f32(),
                                               q_buf.data(), s_buf.data(), half_ffn ? 2 : 1, ph, half_rate_dw);
                const auto &we = tensor(p + "expand.weight");
                if (we.dtype == DTYPE_Q4_PACKED) {
                    matmul_q4_fused_act_quant(q_buf.data(), s_buf.data(), nullptr, T_ffn, we.cols_pad, we.group_size,
                                              we.u8(), we.scale_f16(), nullptr, tensor(p + "expand.bias").f32(),
                                              FF, ACT_GELU, ff_q.data(), ff_s.data(), ff_m.data(),
                                              staging_, staging_bytes_);
                } else {
                    matmul_q8_fused_act_quant(q_buf.data(), s_buf.data(), nullptr, T_ffn, we.cols_pad,
                                              we.i8(), we.scale, nullptr, tensor(p + "expand.bias").f32(),
                                              FF, ACT_GELU, ff_q.data(), ff_s.data(), ff_m.data(),
                                              staging_, staging_bytes_);
                }
                const auto &wp = tensor(p + "project.weight");
                if (half_ffn) {
                    if (wp.dtype == DTYPE_Q4_PACKED) {
                        matmul_q4_packed(ff_q.data(), ff_s.data(), ff_m.data(), T_ffn, wp.cols_pad, wp.group_size,
                                         wp.u8(), wp.scale_f16(), wp.row_sum, tensor(p + "project.bias").f32(),
                                         C, align16(C), ff_out_half.data(), C, staging_, staging_bytes_, false);
                    } else {
                        matmul_q8_packed(ff_q.data(), ff_s.data(), ff_m.data(), T_ffn, wp.cols_pad,
                                         wp.i8(), wp.scale, wp.row_sum, tensor(p + "project.bias").f32(),
                                         C, align16(C), ff_out_half.data(), C, staging_, staging_bytes_, false);
                    }
                    parallel_for_chunks(T, balanced_chunk(T, 32), [&](int t0, int t1) {
                        for (int t = t0; t < t1; t++) {
                            float *dst = buf + (size_t)t * C;
                            if ((t & 1) == ph) {
                                int e = (t - ph) >> 1;
                                const float *p0 = ff_out_half.data() + (size_t)e * C;
                                for (int c = 0; c < C; c += 4) {
                                    dst[c + 0] += p0[c + 0]; dst[c + 1] += p0[c + 1];
                                    dst[c + 2] += p0[c + 2]; dst[c + 3] += p0[c + 3];
                                }
                            } else {
                                int e0 = std::max(0, (t - 1 - ph) >> 1);
                                int e1 = std::min(T_ffn - 1, (t + 1 - ph) >> 1);
                                const float *p0 = ff_out_half.data() + (size_t)e0 * C;
                                const float *p1 = ff_out_half.data() + (size_t)e1 * C;
                                for (int c = 0; c < C; c += 4) {
                                    dst[c + 0] += 0.5f * (p0[c + 0] + p1[c + 0]);
                                    dst[c + 1] += 0.5f * (p0[c + 1] + p1[c + 1]);
                                    dst[c + 2] += 0.5f * (p0[c + 2] + p1[c + 2]);
                                    dst[c + 3] += 0.5f * (p0[c + 3] + p1[c + 3]);
                                }
                            }
                        }
                    });
                } else {
                    if (wp.dtype == DTYPE_Q4_PACKED) {
                        matmul_q4_packed(ff_q.data(), ff_s.data(), ff_m.data(), T, wp.cols_pad, wp.group_size,
                                         wp.u8(), wp.scale_f16(), wp.row_sum, tensor(p + "project.bias").f32(),
                                         C, align16(C), buf, C, staging_, staging_bytes_, true);
                    } else {
                        matmul_q8_packed(ff_q.data(), ff_s.data(), ff_m.data(), T, wp.cols_pad,
                                         wp.i8(), wp.scale, wp.row_sum, tensor(p + "project.bias").f32(),
                                         C, align16(C), buf, C, staging_, staging_bytes_, true);
                    }
                }
            }
        }
        if (apply_final_norm) {
            AlignedBuf<float> norm_buf((size_t)T * C);
            layer_norm(buf, norm_buf.data(), T, C, tensor(name + ".norm.weight").f32(), tensor(name + ".norm.bias").f32());
            std::memcpy(buf, norm_buf.data(), (size_t)T * C * sizeof(float));
        }
    };

    // Stage 1: TTS Encoder + Duration
    int64_t t0 = now_us();
    std::vector<int> tok_ids(symbols.begin(), symbols.end());
    std::vector<int> stress_ids(x_in.pitch.begin(), x_in.pitch.end());

    AlignedBuf<float> enc((size_t)N * C);
    embed_lookup(tensor("t.tokens.weight"), tok_ids.data(), N, enc.data(), false);
    embed_lookup(tensor("t.stress.weight"), stress_ids.data(), N, enc.data(), true);
    embed_add_broadcast(tensor("t.voices.weight"), voice, N, enc.data());
    {
        RotaryTable rot_n(N);
        run_tts_stack(enc.data(), N, "t.encoder", 0, tts_enc_layers_, rot_n, 1, 0);
    }

    const int P = 128;
    AlignedBuf<float> d1((size_t)N * P), d2((size_t)N * P);
    conv1d_k3_q8(enc.data(), N, C, tensor("t.duration.conv1.weight"), tensor("t.duration.conv1.bias").f32(),
                 d1.data(), staging_, staging_bytes_);
    apply_gelu_inplace(d1.data(), (size_t)N * P);
    layer_norm(d1.data(), d2.data(), N, P, tensor("t.duration.norm1.weight").f32(), tensor("t.duration.norm1.bias").f32());

    conv1d_k3_q8(d2.data(), N, P, tensor("t.duration.conv2.weight"), tensor("t.duration.conv2.bias").f32(),
                 d1.data(), staging_, staging_bytes_);
    apply_gelu_inplace(d1.data(), (size_t)N * P);
    layer_norm(d1.data(), d2.data(), N, P, tensor("t.duration.norm2.weight").f32(), tensor("t.duration.norm2.bias").f32());

    AlignedBuf<float> dur((size_t)N * 2);
    linear_f32(d2.data(), N, tensor("t.duration.out.weight"), tensor("t.duration.out.bias").f32(), dur.data());

    std::vector<int> length(N, 0);
    int frames = 0;
    for (int i = 0; i < N; i++) {
        const float *p = dur.data() + (size_t)i * 2;
        if (is_phone(symbols[i]) || is_edge(symbols[i]) || p[1] > 0.f) {
            float log_len = std::min(std::max(p[0], 0.f), fast_logf(401.f));
            length[i] = std::max(fast_round_i((fast_expf(log_len) - 1.0f) / o.speed), 1);
        }
        frames += length[i];
    }
    if (frames > MAX_FRAMES) throw TooLong("フレームが多すぎる");

    int64_t t1 = now_us();
    if (timings) {
        timings->tts_encoder_ms += (t1 - t0) / 1000.0;
        timings->frames += frames;
    }

    // Stage 2: Frame Expand + Prosody Stack (FAST は U-Net 型 T/2 ボトルネック → 最終層フル解像度復元)
    const bool use_unet_half = (o.fast_mode && frames > 8);
    const int T_half = (frames + 1) / 2;

    auto upsample_center2 = [](const float *src, float *dst, int T_full, int D) {
        const int T_h = (T_full + 1) / 2;
        parallel_for_chunks(T_full, balanced_chunk(T_full, 32), [&](int t0, int t1) {
            for (int t = t0; t < t1; t++) {
                int e = t >> 1;
                int enb = ((t & 1) == 0) ? std::max(0, e - 1) : std::min(T_h - 1, e + 1);
                const float *p_cur = src + (size_t)e * D;
                const float *p_nb = src + (size_t)enb * D;
                float *dp = dst + (size_t)t * D;
                int d = 0;
                for (; d + 4 <= D; d += 4) {
                    dp[d + 0] = 0.75f * p_cur[d + 0] + 0.25f * p_nb[d + 0];
                    dp[d + 1] = 0.75f * p_cur[d + 1] + 0.25f * p_nb[d + 1];
                    dp[d + 2] = 0.75f * p_cur[d + 2] + 0.25f * p_nb[d + 2];
                    dp[d + 3] = 0.75f * p_cur[d + 3] + 0.25f * p_nb[d + 3];
                }
                for (; d < D; d++) dp[d] = 0.75f * p_cur[d] + 0.25f * p_nb[d];
            }
        });
    };

    const int T_work = use_unet_half ? T_half : frames;
    AlignedBuf<float> h((size_t)T_work * C);
    AlignedBuf<float> offset((size_t)T_work * 3);
    std::vector<uint8_t> vowel(frames, 0);

    if (use_unet_half) {
        std::vector<int> frame_tok(frames);
        AlignedBuf<float> off_full((size_t)frames * 3);
        for (int i = 0, t = 0; i < N; i++) {
            for (int j = 0; j < length[i]; j++, t++) {
                frame_tok[t] = i;
                float at = (j + 0.5f) / (float)length[i];
                float *op = off_full.data() + (size_t)t * 3;
                op[0] = at;
                op[1] = 1.0f - at;
                op[2] = fast_logf(1.0f + (float)length[i]) / 4.0f;
                vowel[t] = is_vowel(symbols[i]) ? 1 : 0;
            }
        }
        for (int e = 0; e < T_work; e++) {
            int t0 = e * 2, t1 = std::min(t0 + 1, frames - 1);
            int i0 = frame_tok[t0], i1 = frame_tok[t1];
            float *hd = h.data() + (size_t)e * C;
            if (i0 == i1) {
                std::memcpy(hd, enc.data() + (size_t)i0 * C, C * sizeof(float));
            } else {
                const float *e0 = enc.data() + (size_t)i0 * C;
                const float *e1 = enc.data() + (size_t)i1 * C;
                for (int c = 0; c < C; c += 4) {
                    hd[c + 0] = 0.5f * (e0[c + 0] + e1[c + 0]);
                    hd[c + 1] = 0.5f * (e0[c + 1] + e1[c + 1]);
                    hd[c + 2] = 0.5f * (e0[c + 2] + e1[c + 2]);
                    hd[c + 3] = 0.5f * (e0[c + 3] + e1[c + 3]);
                }
            }
            const float *o0 = off_full.data() + (size_t)t0 * 3;
            const float *o1 = off_full.data() + (size_t)t1 * 3;
            float *od = offset.data() + (size_t)e * 3;
            od[0] = 0.5f * (o0[0] + o1[0]);
            od[1] = 0.5f * (o0[1] + o1[1]);
            od[2] = 0.5f * (o0[2] + o1[2]);
        }
    } else {
        for (int i = 0, t = 0; i < N; i++) {
            for (int j = 0; j < length[i]; j++, t++) {
                std::memcpy(h.data() + (size_t)t * C, enc.data() + (size_t)i * C, C * sizeof(float));
                float at = (j + 0.5f) / (float)length[i];
                float *op = offset.data() + (size_t)t * 3;
                op[0] = at;
                op[1] = 1.0f - at;
                op[2] = fast_logf(1.0f + (float)length[i]) / 4.0f;
                vowel[t] = is_vowel(symbols[i]) ? 1 : 0;
            }
        }
    }
    enc = AlignedBuf<float>();

    AlignedBuf<float> pos_proj((size_t)T_work * C);
    linear_f32(offset.data(), T_work, tensor("t.frame_position.weight"), tensor("t.frame_position.bias").f32(), pos_proj.data());
    add_inplace(h.data(), pos_proj.data(), (size_t)T_work * C);
    embed_add_broadcast(tensor("t.frame_voices.weight"), voice, T_work, h.data());
    pos_proj = AlignedBuf<float>();
    offset = AlignedBuf<float>();

    RotaryTable rot_h = use_unet_half ? RotaryTable(T_half, 2.0f, 0.5f) : RotaryTable(frames);
    run_tts_stack(h.data(), T_work, "t.prosody_stack", 0, tts_pros_layers_, rot_h,
                  (!use_unet_half && o.fast_mode) ? 2 : 1,
                  (!use_unet_half && o.fast_mode) ? tts_pros_layers_ : 0,
                  use_unet_half, true);

    AlignedBuf<float> prosody((size_t)frames * 3);
    if (use_unet_half) {
        AlignedBuf<float> prosody_h((size_t)T_work * 3);
        linear_f32(h.data(), T_work, tensor("t.prosody_head.weight"), tensor("t.prosody_head.bias").f32(), prosody_h.data());
        upsample_center2(prosody_h.data(), prosody.data(), frames, 3);
    } else {
        linear_f32(h.data(), frames, tensor("t.prosody_head.weight"), tensor("t.prosody_head.bias").f32(), prosody.data());
    }

    std::vector<float> f0(frames);
    double sum = 0.0;
    int count = 0;
    for (int t = 0; t < frames; t++) {
        const float *p = prosody.data() + (size_t)t * 3;
        if (vowel[t] || p[1] > 0.f) {
            sum += p[0];
            count++;
        }
    }
    float mean = (float)(sum / std::max(count, 1));
    for (int t = 0; t < frames; t++) {
        float *p = prosody.data() + (size_t)t * 3;
        float pitch = mean + (p[0] - mean) * o.pitch_range;
        f0[t] = std::min(std::max(F0_REFERENCE * fast_expf(pitch + o.pitch_shift), F0_MIN), F0_MAX);
        p[0] = std::min(std::max(pitch, -2.f), 1.8f);
        p[1] = (vowel[t] || p[1] > 0.f) ? 1.0f : 0.0f;
        p[2] = std::min(std::max(p[2], -4.5f), 3.f);
    }

    int64_t t2 = now_us();
    if (timings) timings->tts_prosody_ms += (t2 - t1) / 1000.0;

    // Stage 3: Acoustic Stack (U-Net: 前半 4 層を T/2 ボトルネック、最終 1 層をフル T で復元)
    AlignedBuf<float> cond_proj((size_t)T_work * C);
    if (use_unet_half) {
        AlignedBuf<float> prosody_h((size_t)T_work * 3);
        for (int e = 0; e < T_work; e++) {
            int t0 = e * 2, t1 = std::min(t0 + 1, frames - 1);
            const float *p0 = prosody.data() + (size_t)t0 * 3;
            const float *p1 = prosody.data() + (size_t)t1 * 3;
            float *pd = prosody_h.data() + (size_t)e * 3;
            pd[0] = 0.5f * (p0[0] + p1[0]);
            pd[1] = 0.5f * (p0[1] + p1[1]);
            pd[2] = 0.5f * (p0[2] + p1[2]);
        }
        linear_f32(prosody_h.data(), T_work, tensor("t.prosody_projection.weight"), tensor("t.prosody_projection.bias").f32(), cond_proj.data());
    } else {
        linear_f32(prosody.data(), frames, tensor("t.prosody_projection.weight"), tensor("t.prosody_projection.bias").f32(), cond_proj.data());
    }
    add_inplace(h.data(), cond_proj.data(), (size_t)T_work * C);
    cond_proj = AlignedBuf<float>();
    prosody = AlignedBuf<float>();

    AlignedBuf<float> harmonic((size_t)frames * HARMONIC);
    AlignedBuf<float> noise((size_t)frames * NOISE);
    const auto &harm_w = (o.fast_mode && fast_voc_harm_.w) ? fast_voc_harm_.tv : tensor("t.vocoder.harmonic.weight");
    const auto &noise_w = (o.fast_mode && fast_voc_noise_.w) ? fast_voc_noise_.tv : tensor("t.vocoder.noise.weight");

    if (use_unet_half && tts_acou_layers_ >= 2) {
        // ボトルネック: acou 層 0..(L-2) を T/2 で高速計算（norm なし）
        run_tts_stack(h.data(), T_half, "t.acoustic_stack", 0, tts_acou_layers_ - 1, rot_h, 1, 0, true, false);
        // フル解像度復元: T/2 → T へアップサンプルし最終層 (blocks.4) をフル T (2× Attn + 2× FFN) で仕上げ
        AlignedBuf<float> h_full((size_t)frames * C);
        upsample_center2(h.data(), h_full.data(), frames, C);
        h = AlignedBuf<float>();
        RotaryTable rot_full(frames);
        run_tts_stack(h_full.data(), frames, "t.acoustic_stack", tts_acou_layers_ - 1, tts_acou_layers_,
                      rot_full, 2, 1, false, true);
        linear_q8(h_full.data(), frames, harm_w, tensor("t.vocoder.harmonic.bias").f32(), harmonic.data(), staging_, staging_bytes_);
        linear_q8(h_full.data(), frames, noise_w, tensor("t.vocoder.noise.bias").f32(), noise.data(), staging_, staging_bytes_);
    } else {
        run_tts_stack(h.data(), frames, "t.acoustic_stack", 0, tts_acou_layers_, rot_h,
                      o.fast_mode ? 2 : 1, o.fast_mode ? tts_acou_layers_ : 0);
        linear_q8(h.data(), frames, harm_w, tensor("t.vocoder.harmonic.bias").f32(), harmonic.data(), staging_, staging_bytes_);
        linear_q8(h.data(), frames, noise_w, tensor("t.vocoder.noise.bias").f32(), noise.data(), staging_, staging_bytes_);
        h = AlignedBuf<float>();
    }

    if (out_f0) *out_f0 = f0;
    if (out_harmonic) out_harmonic->assign(harmonic.data(), harmonic.data() + (size_t)frames * HARMONIC);

    int64_t t3 = now_us();
    if (timings) timings->tts_acoustic_ms += (t3 - t2) / 1000.0;

    // Stage 4: Vocoder + Edge Fade
    if (sink) {
        const float lead = is_edge(symbols[0]) ? length[0] * HOP / 4.f : 0.f;
        const float trail = is_edge(symbols[N - 1]) ? length[N - 1] * HOP / 4.f : 0.f;
        const int64_t samples = (int64_t)frames * HOP;
        const int64_t lead_end = (lead > 0.f) ? (int64_t)(2.0f * lead) : 0;
        const int64_t trail_start = (trail > 0.f) ? (samples - (int64_t)(2.0f * trail)) : samples;
        int64_t at = 0;
        std::vector<float> wave;
        float depth = (o.skip_phase_noise || o.fast_mode) ? 0.0f : phase_noise_[voice];
        vocode(f0.data(), harmonic.data(), noise.data(), frames, o.seed, depth, [&](const float *block, int size) {
            int64_t block_end = at + size;
            bool need_lead = (lead > 0.f && at < lead_end);
            bool need_trail = (trail > 0.f && block_end > trail_start);
            if (!need_lead && !need_trail) {
                at = block_end;
                sink(block, size);
                return;
            }
            wave.assign(block, block + size);
            if (need_lead) {
                int i_end = (int)std::min<int64_t>(size, lead_end - at);
                float inv_lead = 1.0f / lead;
                for (int i = 0; i < i_end; i++) {
                    wave[i] *= rise(((float)(at + i) - lead) * inv_lead);
                }
            }
            if (need_trail) {
                int i_start = (int)std::max<int64_t>(0, trail_start - at);
                float inv_trail = 1.0f / trail;
                for (int i = i_start; i < size; i++) {
                    wave[i] *= rise(((float)(samples - (at + i)) - trail) * inv_trail);
                }
            }
            at = block_end;
            sink(wave.data(), size);
        }, o.fast_mode);
    }

    int64_t t4 = now_us();
    if (timings) timings->vocoder_ms += (t4 - t3) / 1000.0;
}

void ChibiTTS::speak_stream(const std::string &text, const Options &o, const Sink &sink, Timings *timings) const {
    auto pieces = sentences(finished(decode(text)));
    std::reverse(pieces.begin(), pieces.end());
    Options one = o;
    int count = 0;
    while (!pieces.empty()) {
        std::u32string piece = pieces.back();
        pieces.pop_back();
        try {
            synthesize(read(piece, nullptr, timings, one.fast_mode), one, sink, timings);
        } catch (const NothingToRead &) {
            continue;
        } catch (const TooLong &) {
            auto parts = shorter(piece);
            if (parts.empty()) throw;
            pieces.insert(pieces.end(), parts.rbegin(), parts.rend());
            continue;
        }
        one.seed++;
        count++;
    }
    if (!count) throw NothingToRead("読める文がない");
}

std::vector<float> ChibiTTS::speak(const std::string &text, const Options &o, Timings *timings) const {
    std::vector<float> wave;
    speak_stream(text, o, [&](const float *block, int size) {
        wave.insert(wave.end(), block, block + size);
    }, timings);
    float loudest = 0.f;
    for (float v : wave) loudest = std::max(loudest, std::fabs(v));
    if (loudest > PEAK)
        for (float &v : wave) v *= PEAK / loudest;
    return wave;
}

}  // namespace chibi
