# Chibi-TTS for M5Stack CoreP4X (ESP32-P4)

<img width="538" height="446" alt="image" src="https://github.com/user-attachments/assets/29b95bee-29d0-46ae-bfdf-49e03f934e48" />
https://x.com/nnn112358/status/2134531322555277809?a=qNXiY3AaAZHWg9FgBUs&s=20

日本語 TTS [chibi-tts](https://github.com/simulacra-inc/chibi-tts)（24 kHz、声 `yamato` / `mio`）と読み・アクセント推定 [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) を、**M5Stack CoreP4X**（ESP32-P4 rev v3.2、400 MHz × 2 コア、Flash 16 MB、HEX PSRAM 32 MB、480×480 タッチ液晶、ES8311 + 1W スピーカー）単体でリアルタイム動作させるスタンドアロン実装です。

- **モデル再学習・縮小なし**: 公式 `chibi-tts` (4.5M) + `chibi-yomi` (10.3M) を int8 量子化・16 列パック・zlib 圧縮した 1 本の `model.bin` (14.69 MB) として内蔵 Flash に格納し、起動時に PSRAM へ展開（約 4.3 秒）。
- **ESP32-P4 PIE SIMD (`xespv`) + デュアルコア並列 + FlashAttention-2 SRAM タイル化 + 位相交互 2× FFN**:
  - 合成のみ **RTF 0.194〜0.195（実時間の 5.14〜5.15 倍）**、読み＋合成込み **RTF 0.263〜0.274（実時間の 3.66〜3.80 倍）**。
  - 単文 25 秒は `NORMAL` でも 23.1 秒（RTF 0.925）、`FAST+ECO` では **9.3 秒（RTF 0.373・2.68×）**。モデル上限手前の **29.3 秒単文も 11.8 秒（RTF 0.402・2.49×）** で合成可能。
- **4 動作モード（UI ボタン 1 つ / シリアル `MODE 0..3` で循環切替）**: `NORMAL` / `FAST` / `ECO` / `FAST+ECO`。省メモリ系（`ECO` / `FAST+ECO`）では内部 SRAM 空きを **262 KiB（最大連続 136 KiB、1 コア併用で 282 KiB）** まで確保しながら速度低下ほぼゼロで動作。
- **M5Unified (`0.3.1`) UI**: 480×480 タッチ画面で例文選択・4 モード切替・`SPK OFF`/`SPK ON`（デフォルト OFF）・声切替（`yamato` / `mio`）、読み＋合成時間・RTF・空き内部 SRAM を表示。

![NORMAL vs FAST 比較](docs/corep4x_normal_vs_fast.svg)

---

## 4 動作モード比較（CoreP4X 実測 / PIE 2 コア / `yamato`）

標準 6 文（合計 15.382 秒、`mio` は 17.035 秒）および 25.0 秒単文の実測値です。待機時ベース消費は PSRAM `18.00 MiB / 32.00 MiB`（空き `14.00 MiB`）。

| # | モード | UI 色 | 概要 | 6 文 RTF 合成 / 全体 (実時間比) | 25s 単文 全体 RTF | 空き内部 SRAM (待機 / 最小) | 作業 PSRAM (6 文 / 25s) | 音質 (PyTorch fp32 比 F0 / 包絡) |
| :-: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | **`NORMAL`** | グレー | 標準・高音質（SRAM 128 KiB 確保） | 0.361 / 0.443 (2.26×) | 0.925 (1.08×) | 75.7 / 72.1 KiB | 1.79 / 12.03 MiB | **2.41 cent / 0.078 dB** |
| 1 | **`FAST`** | アンバー | 高速（2× Attn + 位相交互 2× FFN + 50% 重複ボコーダ） | 0.197 / **0.272 (3.68×)** | 0.373 (2.68×) | 75.5 / 72.1 KiB | 1.55 / 9.24 MiB | 21.17 cent / 1.225 dB |
| 2 | **`ECO`** | ティール | 省メモリ・高音質（SRAM ステージング/LUT 解放） | 0.359 / 0.445 (2.25×) | 0.912 (1.10×) | **261.7 / 258.3 KiB** | 1.46 / 11.66 MiB | **2.41 cent / 0.078 dB** |
| 3 | **`FAST+ECO`** | ブルー | **最速・最小メモリ**（高速＋省 SRAM/PSRAM） | **0.195 (5.14×)** / 0.274 (3.66×) | **0.373 (2.68×)** | **261.6 / 258.4 KiB** | **1.19 / 9.01 MiB** | 21.17 cent / 1.225 dB |

- **`mio`（6 文 17.035 秒）**: `FAST+ECO` で合成のみ **RTF 0.194（5.15×）** / 全体 **RTF 0.265（3.77×）**、`FAST` で全体 **RTF 0.263（3.80×）**、`NORMAL` で合成 **0.356（2.81×）** / 全体 **0.429（2.33×）**。
- `THREADS 1` を併用すると Core 1 ワーカースタック（20 KiB）も自動解放され、`FAST+ECO` 1 コアでも **空き内部 SRAM 282 KiB・合成 RTF 0.308（3.25×）・全体 RTF 0.423（2.37×）** で動作します。
- PC 版との波形一致検証（Stage 3）: 全モードで **不一致 0 件・SNR 228.9〜232.2 dB（PASS）**。

![RTF 計測結果](docs/corep4x_rtf.svg)

---

## ディレクトリ構成

```text
Chibi-TTS_for_M5CoreP4X/
├── CMakeLists.txt              # ESP-IDF プロジェクト定義
├── partitions.csv              # 16 MB Flash パーティション (factory 1.8 MB + model 14.4 MB)
├── sdkconfig.defaults          # PSRAM 200 MHz / L2 256 KB / -O3 等
├── components/chibi/           # 共有 C++17 推論エンジン（PC と ESP32-P4 で完全共用）
│   ├── include/chibi/
│   │   ├── chibi.h             # 公開 API (ChibiTTS / Options / Timings)
│   │   ├── kernels.h           # 行列積・量子化・並列・省メモリ管理 API
│   │   ├── fast_math.h         # 決定論的高速数学関数 + 動的再配置可能 LUT
│   │   └── model_format.h      # model.bin バイナリフォーマット定義
│   └── src/
│       ├── engine.cpp          # ChibiTTS 本体 (load / read / synthesize / speak)
│       ├── attention.h/.cpp    # Multi-Head Attention + FlashAttention-2 タイル化 + FAST QKV 半減
│       ├── nn_ops.h/.cpp       # LayerNorm / Depthwise Conv / Linear / Embedding / RoPE
│       ├── kernels_c.cpp       # L1 ブロック化行列積・FFN 融合・スレッドプール・LUT 再配置
│       ├── kernels_pie.S       # ESP32-P4 PIE SIMD (xespv) int8 GEMV カーネル
│       ├── vocoder.cpp         # Source-Filter ボコーダ（Radix-4 / 疎ケプストラム FFT / OLA）
│       ├── model_loader.cpp    # model.bin zlib ストリーミング展開 + CRC32 検証
│       └── text.cpp / tables.h # 日本語正規化・辞書置換・音素/アクセント記号化
├── main/                       # M5Stack CoreP4X アプリケーション層
│   ├── main.cpp                # app_main & TTS ワーカータスク
│   ├── app_state.h             # 4 動作モード定義・共有状態
│   ├── ui.h/.cpp               # M5Unified 480×480 タッチ UI
│   ├── serial_proto.h/.cpp     # USB Serial/JTAG コマンド解析・Base64 波形転送
│   └── bench.h/.cpp            # PIE / 行列積 / PSRAM マイクロベンチマーク
├── host/                       # PC ホスト版ビルド（libchibi_corep4x.so / chibi_host / verify.py）
├── tools/
│   ├── convert.py              # 公式 safetensors 重み → model.bin 変換
│   └── serial_cmd.py           # USB シリアル制御・計測・実機検証 CLI
└── docs/                       # 実装・ベンチマークレポート (REPORT.md)、JSON & SVG グラフ
```

> 実装計画・事前試算・アーキテクチャ詳細・全ベンチマーク結果の詳細は [**docs/REPORT.md**](docs/REPORT.md) を参照してください。

---

## ビルドと書き込み

### 1. `model.bin` の生成

公式重み（`chibi-weights/{tts,yomi}/{model.safetensors,config.json,words.tsv}`）を用意して変換します。

```sh
uv run --no-project --with numpy --with safetensors \
  python3 tools/convert.py --weights /path/to/chibi-weights --out model.bin
```

### 2. PC 版ビルド & 精度検証（任意）

```sh
cmake -S host -B host/build -DCMAKE_BUILD_TYPE=Release
cmake --build host/build -j

# 単文合成テスト
./host/build/chibi_host model.bin "今日はとてもいい天気ですね。" -o out.wav
./host/build/chibi_host model.bin "今日はとてもいい天気ですね。" --fast -o out_fast.wav
```

### 3. CoreP4X ファームウェアのビルドと書き込み

ESP-IDF v5.5.x 環境でビルドします。初回のみ `model.bin` を `0x1F0000` へ書き込みます（2 回目以降はアプリ本体 `0x20000` のみ約 6 秒で更新可能）。

```sh
source ~/esp/esp-idf/export.sh
idf.py set-target esp32p4
idf.py build

# 初回書き込み（ブートローダ + パーティション + アプリ + model.bin）
idf.py -p /dev/ttyACM0 flash
python -m esptool --chip esp32p4 -p /dev/ttyACM0 -b 921600 \
  write_flash 0x1F0000 model.bin

# アプリのみ高速更新
python -m esptool --chip esp32p4 -p /dev/ttyACM0 -b 921600 \
  --before default_reset --after hard_reset write_flash 0x20000 build/chibi_corep4x.bin
```

### 4. USB シリアルからの操作・検証

```sh
# ボード情報・モード切替・発話
uv run --no-project --with pyserial python3 tools/serial_cmd.py info
uv run --no-project --with pyserial python3 tools/serial_cmd.py mode fast_eco
uv run --no-project --with pyserial python3 tools/serial_cmd.py speak "こんにちは、CoreP4X です。" --mode fast_eco --play

# PC 版との波形一致検証（各モード）
uv run --no-project --with pyserial --with numpy python3 tools/serial_cmd.py verify --mode normal
uv run --no-project --with pyserial --with numpy python3 tools/serial_cmd.py verify --mode fast_eco
```

対応シリアルコマンド: `PING`, `INFO`, `BENCH`, `MODE <0..3|normal|fast|eco|fast_eco>`, `FAST <0|1>`, `LOWMEM <0|1>`, `PIE <0|1>`, `THREADS <1|2>`, `SPK <0|1>`, `VOICE <yamato|mio>`, `READ <text>`, `SAY <text>`, `SPEAK <voice> <play> <dump_wav> <seed> <text>`。

---

## ライセンス・謝辞

- 本リポジトリのソースコードは Apache License 2.0（[LICENSE](LICENSE)）の下で公開しています。
- 元の日本語 TTS / 読み推定モデル・実装は [simulacra-inc/chibi-tts](https://github.com/simulacra-inc/chibi-tts) および [simulacra-inc/chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) に基づいています。
- ハードウェア制御には [M5Unified](https://github.com/m5stack/M5Unified) および [ESP-IDF](https://github.com/espressif/esp-idf) を使用しています。
