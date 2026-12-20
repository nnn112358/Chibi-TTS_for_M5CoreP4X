# Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
# Author: @nnn112358 (https://github.com/nnn112358)
# SPDX-License-Identifier: Apache-2.0
"""Stage 1 検証: CoreP4X 用 C++ int8 エンジンと公式 PyTorch fp32 版を比較する。

合格基準 (PLAN.md §6):
  - コーパス 1,500 文で fp32 と読み・アクセントが違うのは 10 文以下
  - F0 の差（中央値）<= 5 cent
  - 包絡（スペクトル包絡）の差（中央値）<= 0.3 dB

実行例:
  uv run --no-project --python 3.12 --with torch==2.12.0 --with numpy --with safetensors \
    python host/verify.py --library host/build/libchibi_corep4x.so --model model.bin \
      --repos ../../../../repos --weights ../../../../repos/chibi-weights
"""
import argparse
import ctypes
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class HostEngine:
    def __init__(self, lib_path: Path, model_path: Path, threads: int = 4):
        self.c = c = ctypes.CDLL(str(lib_path.resolve()))
        c.chibi_error.restype = ctypes.c_char_p
        c.chibi_open.restype = ctypes.c_void_p
        c.chibi_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
        c.chibi_close.argtypes = [ctypes.c_void_p]
        c.chibi_set_fast_mode.argtypes = [ctypes.c_int]
        c.chibi_read.restype = ctypes.c_char_p
        c.chibi_read.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        c.chibi_speak.restype = ctypes.c_long
        c.chibi_speak.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_uint,
            ctypes.c_void_p, ctypes.c_long,
        ]
        c.chibi_synth_features.restype = ctypes.c_long
        c.chibi_synth_features.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_char_p, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long,
        ]
        self.h = ctypes.c_void_p(c.chibi_open(str(model_path).encode(), threads))
        if not self.h:
            raise RuntimeError(c.chibi_error().decode())

    def close(self):
        if self.h:
            self.c.chibi_close(self.h)
            self.h = None

    def set_fast_mode(self, enabled: bool):
        self.c.chibi_set_fast_mode(1 if enabled else 0)

    def read(self, sentence: str):
        res = self.c.chibi_read(self.h, sentence.encode("utf-8"))
        if res is None:
            raise RuntimeError(self.c.chibi_error().decode())
        tokens, symbols, pitch, devoiced = res.decode("utf-8").split("\t")
        return tokens, symbols.split(" "), [int(p) for p in pitch], devoiced.split(" ")

    def synth_features(self, sym_ids: np.ndarray, pitch: np.ndarray, voice: str = "yamato"):
        s = np.ascontiguousarray(sym_ids, dtype=np.uint8)
        p = np.ascontiguousarray(pitch, dtype=np.uint8)
        f0 = np.zeros(3000, dtype=np.float32)
        harm = np.zeros((3000, 98), dtype=np.float32)
        n = self.c.chibi_synth_features(
            self.h, s.ctypes.data, p.ctypes.data, len(s),
            voice.encode("utf-8"), 1.0, 0.0, 1.0,
            f0.ctypes.data, harm.ctypes.data, 3000,
        )
        if n < 0:
            raise RuntimeError(self.c.chibi_error().decode())
        return f0[:n], harm[:n]

    def speak(self, text: str, voice: str = "yamato", speed=1.0, pitch_shift=0.0, pitch_range=1.0, seed=0):
        out = np.zeros(24000 * 120, dtype=np.float32)
        n = self.c.chibi_speak(
            self.h, text.encode("utf-8"), voice.encode("utf-8"),
            speed, pitch_shift, pitch_range, seed, out.ctypes.data, len(out),
        )
        if n < 0:
            raise RuntimeError(self.c.chibi_error().decode())
        return out[:n]


def harmonic_envelope_db(harm: np.ndarray) -> np.ndarray:
    """harm [T, 98] → 各フレームの対数振幅スペクトル (dB) [T, 257]"""
    T = len(harm)
    cep = np.zeros((T, 512), dtype=np.float32)
    lifter = np.array([2.0 if i == 0 else 1.0 / (1.0 + i / 4.0) for i in range(80)], dtype=np.float32)
    anti_lifter = np.array([1.0 / (1.0 + (i + 1) / 4.0) for i in range(16)], dtype=np.float32)
    cep[:, :80] = harm[:, :80] * lifter[None, :]
    for i in range(16):
        cep[:, 512 - (i + 1)] = harm[:, 80 + i] * anti_lifter[i]
    # ゲイン（2 サブフレーム平均）を DC に足す
    cep[:, 0] += 0.5 * (harm[:, 96] + harm[:, 97])
    log_mag = np.clip(np.fft.rfft(cep, axis=-1).real, -14.0, 6.0)
    return log_mag * (20.0 / np.log(10.0))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--repos", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--reading-count", type=int, default=1500, help="読み比較の文数")
    p.add_argument("--voice-count", type=int, default=200, help="F0・包絡比較の文数（×2 声）")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--fast", action="store_true", help="高速モードを検証")
    a = p.parse_args()

    import torch
    sys.path[:0] = [str(a.repos / "chibi-tts/src"), str(a.repos / "chibi-yomi/src")]
    from chibi_tts.infer import load
    from chibi_tts.model import length_mask, rotary_table, rotate
    from chibi_tts.text import BOS, EOS, PHONE_IDS, SYMBOL_TO_ID, VOWELS, devoice, reader
    is_edge = lambda sid: sid in (BOS, EOS)  # noqa: E731
    is_phone = lambda sid: sid in PHONE_IDS  # noqa: E731
    is_vowel = lambda sid: sid in VOWELS  # noqa: E731

    torch.set_num_threads(a.threads)
    model = load(a.weights / "tts")
    yomi = reader(a.weights / "yomi", a.weights / "yomi/words.tsv")
    eng = HostEngine(a.library, a.model, threads=a.threads)
    eng.set_fast_mode(a.fast)

    corpus_path = a.repos / "chibi-tts/src/chibi_tts/corpus/texts.jsonl"
    texts = [json.loads(line)["text"] for line in open(corpus_path, encoding="utf-8")]
    print(f"コーパス読込: {len(texts)} 文")

    # -------------------------------- 1) 読み・アクセント比較 (1,500 文)
    n_read = min(a.reading_count, len(texts))
    yomi_diff = 0
    kana_diff = 0
    layer1_cache = []
    for idx, text in enumerate(texts[:n_read]):
        ref = yomi.read(text)
        got = eng.read(text)
        if got[:3] != (ref.tokens, list(ref.symbols), list(ref.pitch)):
            yomi_diff += 1
            ref_kana = ref.tokens.replace("'", "").replace("/", "").replace("_", "")
            got_kana = got[0].replace("'", "").replace("/", "").replace("_", "")
            if ref_kana != got_kana:
                kana_diff += 1
            if yomi_diff <= 10:
                print(f"  [読み差 #{yomi_diff}] idx={idx} {text[:30]!r}\n    ref={ref.tokens}\n    got={got[0]}")
        if idx < a.voice_count:
            sym_ids = np.array([SYMBOL_TO_ID[s] for s in ref.symbols], dtype=np.uint8)
            pitch = np.array(ref.pitch, dtype=np.uint8)
            layer1_cache.append((text, ref, sym_ids, pitch))
        if (idx + 1) % 300 == 0:
            print(f"  読み進捗: {idx + 1}/{n_read} (不一致 {yomi_diff})")
    print(f"読み・アクセント一致結果: 違い {yomi_diff} / {n_read} 文（うちかな違い {kana_diff} 文） [基準: <= 10]")

    # -------------------------------- 2) 声の F0・包絡比較（fp32 vs CoreP4X int8）
    f0_diffs_cent = []
    env_diffs_db = []
    len_diff_count = 0
    total_utts = 0

    @torch.no_grad()
    def fp32_features(ref, voice_name):
        c = model.config
        voice_id = c.voices.index(voice_name)
        syms = devoice(ref.symbols, ref.pitch)
        toks = torch.tensor([[SYMBOL_TO_ID[s] for s in syms]], dtype=torch.long)
        stress = torch.tensor([list(ref.pitch)], dtype=torch.long)
        voice = torch.tensor([voice_id], dtype=torch.long)
        mask = torch.ones_like(toks, dtype=torch.bool)
        h = model.encoder(model.tokens(toks) + model.stress(stress) + model.voices(voice)[:, None], mask)
        dur = model.duration(h, mask)[0]
        lengths = []
        for i, s in enumerate(syms):
            sid = SYMBOL_TO_ID[s]
            if is_phone(sid) or is_edge(sid) or float(dur[i, 1]) > 0.0:
                lv = min(max(float(dur[i, 0]), 0.0), float(np.log1p(400.0)))
                lengths.append(max(int(round(float(np.expm1(lv)))), 1))
            else:
                lengths.append(0)
        frames = sum(lengths)
        h_exp = torch.zeros(1, frames, c.channels)
        pos = torch.zeros(1, frames, 3)
        vowel = torch.zeros(1, frames, dtype=torch.bool)
        t = 0
        for i, ln in enumerate(lengths):
            sid = SYMBOL_TO_ID[syms[i]]
            vflag = is_vowel(sid)
            for j in range(ln):
                h_exp[0, t] = h[0, i]
                at = (j + 0.5) / ln
                pos[0, t, 0] = at
                pos[0, t, 1] = 1.0 - at
                pos[0, t, 2] = np.log1p(ln) / 4.0
                vowel[0, t] = vflag
                t += 1
        fmask = torch.ones(1, frames, dtype=torch.bool)
        x = h_exp + model.frame_position(pos) + model.frame_voices(voice)[:, None]
        hp = model.prosody_stack(x, fmask)
        pr = model.prosody_head(hp)
        pitch, voicing, energy = pr[..., 0], pr[..., 1], pr[..., 2]
        voicing = torch.where(vowel, voicing.clamp_min(2.0), voicing)
        on = (voicing > 0).to(pr.dtype)
        mean = (pitch * on).sum(1, keepdim=True) / on.sum(1, keepdim=True).clamp_min(1)
        pitch = mean + (pitch - mean) * 1.0
        f0 = torch.clamp(c.pitch_reference_hz * torch.exp(pitch), c.f0_min, c.f0_max)[0].numpy()
        cond = torch.stack((pitch.clamp(-2.0, 1.8), on, energy.clamp(-4.5, 3.0)), dim=-1)
        ac = model.acoustic_stack(hp + model.prosody_projection(cond), fmask)
        harm = model.vocoder.harmonic(ac)[0].numpy()
        return f0, harm, on[0].numpy() > 0.5

    for idx, (text, ref, sym_ids, pitch) in enumerate(layer1_cache):
        for voice in ("yamato", "mio"):
            ref_f0, ref_harm, ref_voiced = fp32_features(ref, voice)
            got_f0, got_harm = eng.synth_features(sym_ids, pitch, voice)
            total_utts += 1
            if len(ref_f0) != len(got_f0):
                len_diff_count += 1
            m = min(len(ref_f0), len(got_f0))
            if len(ref_f0) == len(got_f0):
                # 同じフレーム数の発話でフレーム単位の F0 (cent) と包絡 (dB) の差を測る
                v = ref_voiced[:m]
                if np.any(v):
                    cent = np.abs(1200.0 * np.log2(got_f0[:m][v] / ref_f0[:m][v]))
                    f0_diffs_cent.append(float(np.median(cent)))
                ref_env = harmonic_envelope_db(ref_harm[:m])
                got_env = harmonic_envelope_db(got_harm[:m])
                env_diffs_db.append(float(np.median(np.abs(got_env - ref_env))))
        if (idx + 1) % 50 == 0:
            print(f"  声進捗: {idx + 1}/{len(layer1_cache)}")

    med_f0 = float(np.median(f0_diffs_cent)) if f0_diffs_cent else float("inf")
    med_env = float(np.median(env_diffs_db)) if env_diffs_db else float("inf")
    print(f"声の精度結果 ({total_utts} 発話, 同一長 {len(env_diffs_db)} 発話, 長さ変化 {len_diff_count}/{total_utts}):")
    print(f"  F0 の差（中央値）:   {med_f0:.2f} cent  [基準: <= 5.0 cent]")
    print(f"  包絡の差（中央値）:  {med_env:.3f} dB    [基準: <= 0.300 dB]")

    eng.close()
    ok = (yomi_diff <= 10) and (med_f0 <= 5.0) and (med_env <= 0.3)
    print(f"Stage 1 総合判定: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
