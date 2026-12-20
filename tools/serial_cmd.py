# Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
# Author: @nnn112358 (https://github.com/nnn112358)
# SPDX-License-Identifier: Apache-2.0
"""CoreP4X とのシリアル通信ツール（文送信・計測・波形受信・PC 版との比較）。

使い方:
  # ボード情報・PIE テスト・ベンチマーク確認 (Stage 2)
  uv run --no-project --with pyserial python tools/serial_cmd.py --port /dev/ttyACM0 info
  uv run --no-project --with pyserial python tools/serial_cmd.py --port /dev/ttyACM0 bench

  # 実機で読み上げて計測
  uv run --no-project --with pyserial python tools/serial_cmd.py --port /dev/ttyACM0 speak "今日はとてもいい天気ですね。" --play

  # 実機合成波形を受信し、PC ホストエンジンと比較 (Stage 3: 読み・長さ一致 + SNR >= 40 dB)
  uv run --no-project --with pyserial --with numpy python tools/serial_cmd.py --port /dev/ttyACM0 verify \
      --library host/build/libchibi_corep4x.so --model model.bin
"""
import argparse
import base64
import sys
import time
from pathlib import Path

import serial

HERE = Path(__file__).resolve().parent


class Device:
    def __init__(self, port: str, baud: int = 115200, timeout: float = 30.0):
        self.ser = serial.Serial(port, baud, timeout=0.5)
        self.timeout = timeout
        time.sleep(0.2)
        self.ser.reset_input_buffer()

    def close(self):
        self.ser.close()

    def send(self, cmd: str):
        time.sleep(0.02)
        self.ser.reset_input_buffer()
        self.ser.write((cmd + "\n").encode("utf-8"))
        self.ser.flush()

    def read_until_prefix(self, prefixes, timeout=None):
        deadline = time.time() + (timeout or self.timeout)
        buf = b""
        while time.time() < deadline:
            chunk = self.ser.read(4096)
            if chunk:
                buf += chunk
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    line = raw.decode("utf-8", errors="replace").strip()
                    for p in prefixes:
                        if line.startswith(p):
                            return line
        raise TimeoutError(f"Timeout waiting for {prefixes}")

    def info(self):
        self.send("INFO")
        return self.read_until_prefix(["@INFO", "@ERR"])

    def bench(self):
        self.send("BENCH")
        return self.read_until_prefix(["@BENCH", "@ERR"], timeout=60.0)

    def read_text(self, text: str):
        self.send(f"READ {text}")
        return self.read_until_prefix(["@READ", "@ERR"])

    def speak(self, text: str, voice: str = "yamato", play: bool = True, dump_wav: bool = False, seed: int = 0):
        self.send(f"SPEAK {voice} {int(play)} {int(dump_wav)} {seed} {text}")
        if not dump_wav:
            return None, self.read_until_prefix(["@TIME", "@ERR"], timeout=60.0)
        import numpy as np
        deadline = time.time() + 120.0
        buf = b""
        b64_chunks = []
        expected_samples = 0
        in_wav = False
        time_line = None
        while time.time() < deadline:
            chunk = self.ser.read(8192)
            if chunk:
                buf += chunk
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    line = raw.decode("utf-8", errors="replace").strip()
                    if line.startswith("@ERR"):
                        raise RuntimeError(line)
                    elif line.startswith("@WAV_BEGIN"):
                        parts = line.split()
                        expected_samples = int(parts[1])
                        in_wav = True
                    elif line.startswith("@WAV_DATA") and in_wav:
                        b64_chunks.append(line[len("@WAV_DATA "):])
                    elif line.startswith("@WAV_END"):
                        in_wav = False
                    elif line.startswith("@TIME"):
                        time_line = line
                        raw_bytes = b"".join(base64.b64decode(c) for c in b64_chunks)
                        wave = np.frombuffer(raw_bytes, dtype=np.float32)
                        assert len(wave) == expected_samples, f"got {len(wave)} vs expected {expected_samples}"
                        return wave, time_line
        raise TimeoutError("Timeout waiting for @WAV/@TIME")


def write_wav(path: Path, wave, rate: int = 24000):
    import numpy as np
    import wave as wave_mod
    pcm = np.clip(np.rint(wave * 32767.0), -32768, 32767).astype(np.int16)
    with wave_mod.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", default="/dev/ttyACM0")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")
    sub.add_parser("bench")

    mp = sub.add_parser("mode")
    mp.add_argument("target", choices=("normal", "fast", "eco", "fast_eco", "0", "1", "2", "3"))

    vcp = sub.add_parser("voice")
    vcp.add_argument("name", help="切替先の話者名 (例: yamato, mio, sasayaki, oneesan)")

    sp = sub.add_parser("speak")
    sp.add_argument("text")
    sp.add_argument("--voice", default="yamato")
    sp.add_argument("--play", action="store_true")
    sp.add_argument("--mode", choices=("normal", "fast", "eco", "fast_eco"), help="4 動作モード指定")
    sp.add_argument("--fast", action="store_true", help="--mode fast のショートカット")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("-o", "--out", type=Path, help="波形を受信して WAV 保存")

    vp = sub.add_parser("verify")
    vp.add_argument("--library", type=Path, default=HERE.parent / "host/build/libchibi_corep4x.so")
    vp.add_argument("--model", type=Path, default=HERE.parent / "model.bin")
    vp.add_argument("--play", action="store_true")
    vp.add_argument("--mode", choices=("normal", "fast", "eco", "fast_eco"), help="4 動作モード指定")
    vp.add_argument("--fast", action="store_true", help="--mode fast のショートカット")

    a = p.parse_args()
    dev = Device(a.port)
    try:
        if a.cmd == "info":
            print(dev.info())
        elif a.cmd == "bench":
            print(dev.bench())
        elif a.cmd == "mode":
            dev.send(f"MODE {a.target}")
            print(dev.read_until_prefix(["@OK", "@ERR"]))
        elif a.cmd == "voice":
            dev.send(f"VOICE {a.name}")
            print(dev.read_until_prefix(["@OK", "@ERR"]))
        elif a.cmd == "speak":
            mode = a.mode or ("fast" if a.fast else "normal")
            dev.send(f"MODE {mode}")
            dev.read_until_prefix(["@OK", "@ERR"])
            wave, tline = dev.speak(a.text, voice=a.voice, play=a.play, dump_wav=(a.out is not None), seed=a.seed)
            print(tline)
            if a.out is not None and wave is not None:
                write_wav(a.out, wave)
                print(f"Saved {len(wave)} samples ({len(wave)/24000:.2f}s) -> {a.out}")
        elif a.cmd == "verify":
            import numpy as np
            sys.path.insert(0, str(HERE.parent / "host"))
            from verify import HostEngine
            mode = a.mode or ("fast" if a.fast else "normal")
            use_fast = mode in ("fast", "fast_eco")
            dev.send(f"MODE {mode}")
            dev.read_until_prefix(["@OK", "@ERR"])
            eng = HostEngine(a.library, a.model, threads=4)
            eng.set_fast_mode(use_fast)
            info_line = dev.info()
            dev_voices = []
            for tok in info_line.split():
                if tok.startswith("voices="):
                    dev_voices = [v for v in tok[len("voices="):].split(",") if v]
            cases = [
                ("今日はとてもいい天気ですね。", "yamato", 0),
                ("駅の近くに新しいパン屋ができました。", "mio", 0),
                ("明日の会議は午後三時から始まります。", "yamato", 7),
                ("冷たい水を一杯いただけますか？", "mio", 3),
            ]
            if "sasayaki" in dev_voices:
                cases.append(("そっと耳元でお話ししますね。", "sasayaki", 0))
            if "oneesan" in dev_voices:
                cases.append(("ゆっくり休んでいってくださいね。", "oneesan", 0))
            worst_snr = float("inf")
            failed = 0
            for text, voice, seed in cases:
                # 1) 読みの一致確認
                pc_read = eng.read(text)
                dev_read_line = dev.read_text(text)
                parts = dev_read_line[len("@READ "):].split("\t")
                dev_tokens, dev_syms, dev_pitch = parts[0], parts[1].split(" "), [int(c) for c in parts[2]]
                if (dev_tokens, dev_syms, dev_pitch) != pc_read[:3]:
                    failed += 1
                    print(f"FAIL reading: {text!r}\n  PC ={pc_read[0]}\n  DEV={dev_tokens}")
                # 2) 波形一致確認
                pc_wave = eng.speak(text, voice=voice, seed=seed)
                dev_wave, tline = dev.speak(text, voice=voice, play=a.play, dump_wav=True, seed=seed)
                if len(pc_wave) != len(dev_wave):
                    failed += 1
                    print(f"FAIL length: {text!r} PC={len(pc_wave)} DEV={len(dev_wave)}")
                    continue
                err = np.sum((pc_wave.astype(np.float64) - dev_wave.astype(np.float64)) ** 2)
                sig = np.sum(pc_wave.astype(np.float64) ** 2)
                snr = 10.0 * np.log10(sig / max(err, 1e-20))
                worst_snr = min(worst_snr, snr)
                print(f"SNR={snr:6.1f} dB  len={len(dev_wave)/24000:.2f}s  {voice}  {text[:20]!r}\n  {tline}")
            eng.close()
            ok = (failed == 0) and (worst_snr >= 40.0)
            print(f"Stage 3 総合判定: {'PASS' if ok else 'FAIL'} (不一致 {failed} 件, 最小 SNR {worst_snr:.1f} dB)")
            return 0 if ok else 1
    finally:
        dev.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
