# Chibi-TTS for M5Stack CoreP4X (ESP32-P4)

<div align="center">

<img width="538" height="446" alt="M5Stack CoreP4X で動作する Chibi-TTS" src="https://github.com/user-attachments/assets/29b95bee-29d0-46ae-bfdf-49e03f934e48" />

**[動作デモ動画 (X)](https://x.com/nnn112358/status/2134531322555277809?a=qNXiY3AaAZHWg9FgBUs&s=20)** ・ **[実装＆ベンチマーク詳細レポート](docs/REPORT.md)** ・ **[実測データ (JSON)](docs/bench_chibi_corep4x.json)**

</div>

---

日本語 TTS [**chibi-tts**](https://github.com/simulacra-inc/chibi-tts)（24 kHz・話者 `yamato` / `mio`）と読み・アクセント推定 [**chibi-yomi**](https://github.com/simulacra-inc/chibi-yomi) を、**M5Stack CoreP4X**（ESP32-P4 rev v3.2 / 400 MHz × 2 コア / Flash 16 MB / HEX PSRAM 32 MB）単体でリアルタイム動作させるスタンドアロン実装です。

## 主な特長

- **完全スタンドアロン & モデル無改変**: 公式 `chibi-tts` (4.5M) + `chibi-yomi` (10.3M) を再学習・縮小なしで int8 量子化・16 列パック・zlib 圧縮した単一 `model.bin`（14.69 MB）として内蔵 Flash に格納し、起動時に PSRAM へ展開（約 4.3 秒）。
- **実時間の 5.91 倍で音声合成（PIE SIMD GEMM & FFT + デュアルコア + U-Net T/2）**: ESP32-P4 PIE (`xespv`) マルチフレーム int8 GEMM & 全ステージ融合 16-bit BFP FFT、FlashAttention-2 SRAM タイル化、U-Net 型 `T/2` 声スタック（5-tap 畳み込み DW + 最終層フル復元）、高速ボコーダ（`Inv2Sin` LUT + 疎ケプストラム FFT + 2 コア並列 `pulses`）により、合成のみ **RTF 0.169（5.91×）**、読み＋合成全体でも **RTF 0.239〜0.249（4.02〜4.18×）** を達成。
- **長文単文もリアルタイム**: 25.0 秒単文を `NORMAL` でも 22.7 秒（`ECO` は 22.1 秒・RTF 0.883）、`FAST+ECO` では **8.7 秒（RTF 0.349・2.86×）** で生成。モデル上限手前の **29.3 秒単文（158 文字）も 10.9 秒（RTF 0.371・2.70×）** で合成可能。
- **4 動作モード即時切替 & 省 SRAM 設計**: `NORMAL` / `FAST` / `ECO` / `FAST+ECO` を画面ボタン 1 つ（またはシリアル `MODE 0..3`）で切替可能。`ECO` 系は内部 SRAM 空き **259 KiB**（1 コア併用時 **280 KiB**）を確保しながら速度低下ほぼゼロ。
- **M5Unified (`0.3.1`) タッチ UI**: 480×480 液晶で例文選択・モード切替・スピーカー ON/OFF（デフォルト OFF）・話者切替ができ、読み・合成時間と RTF をリアルタイム表示。

---

## 動作モードとパフォーマンス

M5Stack CoreP4X 実測値（PIE 2 コア / `yamato` / 標準 6 文合計 15.382 秒 & 25.0 秒単文）。待機時ベース PSRAM 使用量は `18.00 / 32.00 MiB`（空き `14.00 MiB`）。

| モード | 特徴 | 6 文 合成 / 全体 RTF | 25s 単文 全体 RTF | 空き内部 SRAM (待機 / 最小) | 作業 PSRAM (6 文 / 25s) | 音質 (fp32 比 F0 / 包絡) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`NORMAL`** | 標準・高音質（PIE FFT + 疎ケプストラム） | 0.348 / 0.429 (2.33×) | 0.908 (1.10×) | 61.7 / 59.1 KiB | 1.94 / 13.23 MiB | **2.41 cent / 0.078 dB** |
| **`FAST`** | 高速（U-Net `T/2` + PIE FFT + 50% OLA） | 0.174 / **0.249 (4.02×)** | 0.349 (2.86×) | 61.7 / 59.1 KiB | 1.64 / 10.64 MiB | 27.68 cent / 1.459 dB |
| **`ECO`** | 省メモリ・高音質 | 0.351 / 0.436 (2.29×) | 0.883 (1.13×) | **259.4 / 256.7 KiB** | 1.60 / 12.86 MiB | **2.41 cent / 0.078 dB** |
| **`FAST+ECO`** | **最速・最小メモリ** | **0.171 (5.86×)** / 0.249 | **0.349 (2.86×)** | **259.4 / 256.8 KiB** | **1.27 / 10.42 MiB** | 27.68 cent / 1.459 dB |

- **`mio`（6 文 17.035 秒）**: `FAST+ECO` で合成のみ **RTF 0.169（5.91×）** / 全体 **RTF 0.240（4.17×）**、`FAST` で全体 **RTF 0.239（4.18×）**、`NORMAL` で合成 **0.343（2.92×）** / 全体 **0.415（2.41×）**。
- **1 コア運用（`THREADS 1`）**: Core 1 ワーカースタック（20 KiB）を自動解放し、`FAST+ECO` で **空き内部 SRAM 280 KiB・合成 RTF 0.270（3.71×）・全体 RTF 0.384（2.60×）**。
- **PC 版一致検証（Stage 3）**: 全 4 モードで **不一致 0 件・最小 SNR 229.4〜230.8 dB（PASS）**。

![NORMAL vs FAST+ECO 比較](docs/corep4x_normal_vs_fast.svg)

![RTF 計測結果](docs/corep4x_rtf.svg)

> 事前試算・実装詳細・全 10 条件の計測表・段階別内訳は [**docs/REPORT.md**](docs/REPORT.md) を参照してください。

---

## クイックスタート（ビルドと書き込み）

### 前提環境
- ハードウェア: M5Stack CoreP4X（USB-C 接続 `/dev/ttyACM0`）
- ツールチェイン: ESP-IDF `v5.5.x`（実機検証済み: `v5.5.5`）、Python 3（`uv` 推奨）
- 重みファイル: 公式 `chibi-weights/{tts,yomi}/{model.safetensors,config.json,words.tsv}`

### 1. `model.bin` の生成

```sh
uv run --no-project --with numpy --with safetensors \
  python3 tools/convert.py --weights /path/to/chibi-weights --out model.bin
```

### 2. CoreP4X ファームウェアのビルドと書き込み

初回のみ `model.bin` をパーティション `model`（`0x1F0000`）へ書き込みます。2 回目以降はアプリ本体（`0x20000`）のみ約 6 秒で更新できます。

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

<details>
<summary><strong>任意: PC ホスト版のビルドと単体テスト</strong></summary>

推論コア `components/chibi/` は PC と ESP32-P4 で完全共用です。

```sh
cmake -S host -B host/build -DCMAKE_BUILD_TYPE=Release
cmake --build host/build -j

./host/build/chibi_host model.bin "今日はとてもいい天気ですね。" -o out.wav
./host/build/chibi_host model.bin "今日はとてもいい天気ですね。" --fast -o out_fast.wav
```

</details>

---

## 操作方法

### タッチ UI（480×480）
- **ヘッダー左**: モード切替（`NORMAL` 灰 → `FAST` 琥珀 → `ECO` ティール → `FAST+ECO` 青）
- **ヘッダー中央**: スピーカー切替（`SPK OFF` / `SPK ON`、起動時デフォルト OFF）
- **ヘッダー右**: 話者切替（`yamato` / `mio`）
- **中央カード**: ステータス、テキスト、合計時間・音声長・RTF、内訳（読み＋声＋波形）を表示
- **下部リスト**: プリセット例文 6 件をタップして即時合成

### USB シリアル制御（`tools/serial_cmd.py`）

```sh
# ボード情報確認・モード切替・発話
uv run --no-project --with pyserial python3 tools/serial_cmd.py info
uv run --no-project --with pyserial python3 tools/serial_cmd.py mode fast_eco
uv run --no-project --with pyserial python3 tools/serial_cmd.py speak "こんにちは、CoreP4X です。" --mode fast_eco --play

# PC 版との波形一致検証（Stage 3）
uv run --no-project --with pyserial --with numpy python3 tools/serial_cmd.py verify --mode normal
uv run --no-project --with pyserial --with numpy python3 tools/serial_cmd.py verify --mode fast_eco
```

<details>
<summary><strong>対応シリアルプロトコルコマンド一覧</strong></summary>

| コマンド | 説明 |
| --- | --- |
| `PING` / `INFO` / `BENCH` | 疎通確認 / メモリ・設定情報表示 / PIE・行列積・PSRAM ベンチマーク |
| `MODE <0..3\|normal\|fast\|eco\|fast_eco>` | 4 動作モードの切替 |
| `FAST <0\|1>` / `LOWMEM <0\|1>` | 高速化 / 省メモリフラグの個別切替 |
| `PIE <0\|1>` / `THREADS <1\|2>` | PIE SIMD 有効・無効 / スレッド数（1〜2）の切替 |
| `SPK <0\|1>` / `VOICE <yamato\|mio>` | スピーカー出力 / 話者の切替 |
| `READ <text>` / `SAY <text>` | 読み・アクセント推定のみ / 現在の設定で合成 |
| `SPEAK <voice> <play> <dump_wav> <seed> <text>` | 詳細指定での合成（`dump_wav=1` で Base64 WAV を返送） |

</details>

---

## プロジェクト構成

```text
Chibi-TTS_for_M5CoreP4X/
├── CMakeLists.txt              # ESP-IDF プロジェクト定義
├── partitions.csv              # 16 MB Flash 割当 (factory 1.8 MB + model 14.4 MB)
├── sdkconfig.defaults          # 400 MHz / HEX PSRAM 200 MHz / L2 256 KB / -O3
├── components/chibi/           # 共有 C++17 推論エンジン（PC・ESP32-P4 共用）
│   ├── include/chibi/          # 公開 API (chibi.h / kernels.h / fast_math.h / model_format.h)
│   └── src/
│       ├── engine.cpp          # ChibiTTS 本体 (load / read / synthesize / speak)
│       ├── attention.h/.cpp    # Multi-Head Attention / FlashAttention-2 / FAST QKV 半減
│       ├── nn_ops.h/.cpp       # LayerNorm / Depthwise Conv / Linear / Embedding / RoPE
│       ├── kernels_c.cpp       # L1 ブロック化行列積・2 コア並列・LUT/SRAM 動的再配置
│       ├── kernels_pie.S       # ESP32-P4 PIE SIMD (xespv) int8 GEMV (IRAM 配置)
│       ├── vocoder.cpp         # Source-Filter ボコーダ (Radix-4 / 疎ケプストラム FFT / OLA)
│       ├── model_loader.cpp    # model.bin zlib ストリーミング展開 + CRC32 検証
│       └── text.cpp / tables.h # 日本語正規化・辞書置換・音素/アクセント記号化
├── main/                       # CoreP4X アプリ層 (main / app_state / ui / serial_proto / bench)
├── host/                       # PC ホスト版ビルド & 精度検証 (verify.py)
├── tools/                      # model.bin 変換 (convert.py) & シリアル CLI (serial_cmd.py)
└── docs/                       # レポート (REPORT.md)、実測 JSON、SVG グラフ
```

---

## ライセンス・作者・謝辞

- **作者**: [@nnn112358](https://github.com/nnn112358)
- 本リポジトリのソースコードは **Apache License 2.0**（[LICENSE](LICENSE)）の下で公開しています。
- 元の日本語 TTS / 読み推定モデルおよびアルゴリズムは [**simulacra-inc/chibi-tts**](https://github.com/simulacra-inc/chibi-tts) および [**simulacra-inc/chibi-yomi**](https://github.com/simulacra-inc/chibi-yomi) に基づいています。
- ハードウェア制御には [**M5Unified**](https://github.com/m5stack/M5Unified) および [**ESP-IDF**](https://github.com/espressif/esp-idf) を使用しています。
