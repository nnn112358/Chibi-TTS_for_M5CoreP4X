# Chibi-TTS for M5Stack CoreP4X (ESP32-P4)

<div align="center">

<img width="538" height="446" alt="M5Stack CoreP4X で動作する Chibi-TTS" src="https://github.com/user-attachments/assets/29b95bee-29d0-46ae-bfdf-49e03f934e48" />

**[動作デモ動画 (X)](https://x.com/nnn112358/status/2134531322555277809?a=qNXiY3AaAZHWg9FgBUs&s=20)** ・ **[実装＆ベンチマーク詳細レポート](docs/REPORT.md)** ・ **[実測データ (JSON)](docs/bench_chibi_corep4x.json)**

</div>

---

日本語 TTS [**chibi-tts**](https://github.com/simulacra-inc/chibi-tts)（24 kHz・話者 `yamato` / `mio` および `sasayaki` / `oneesan` 等の追加ファインチューンモデル）と読み・アクセント推定 [**chibi-yomi**](https://github.com/simulacra-inc/chibi-yomi) を、**M5Stack CoreP4X**（ESP32-P4 rev v3.2 / 400 MHz × 2 コア / Flash 16 MB / HEX PSRAM 32 MB）単体でリアルタイム動作させるスタンドアロン実装です。

## 主な特長

- **完全スタンドアロン & モデル無改変（Q4_1 Hybrid + 無劣化差分 Q8 マルチ話者パック）**: 公式 `chibi-tts` (4.5M) + `chibi-yomi` (10.3M) を再学習・縮小なしで **Q4_1 Hybrid 量子化**（`yomi` を 4-bit Q4_1、`tts` を 8-bit int8）・16 列パック・zlib 圧縮した単一 `model.bin`（標準 2 話者 **10.49 MB** / 起動 **3.14 秒** / PSRAM 空き **18.0 MiB**）として内蔵 Flash に格納。さらに追加ファインチューン TTS モデルを無劣化差分 int8（`DTYPE_Q8_PACKED_DELTA`）で統合でき、**4 話者（`yamato` / `mio` / `sasayaki` / `oneesan`）全収録でも 13.82 MB（起動 4.41 秒・PSRAM 空き 13.3 MiB）** で既存の 14.74 MB Flash パーティションにそのまま収容可能。用途に応じて `--quant hybrid`（推奨）/ `q4`（最小 **8.95 MB**）/ `q8`（全 int8）を同一ファームウェアで透過サポート。
- **実時間の 6.00 倍で音声合成（Q4_1 融合 PIE + マルチクエリ Attention PIE + PIE FFT + U-Net T/2）**: ESP32-P4 PIE (`xespv`) 融合 Q4_1 展開＋QACC 累算 GEMM（`pie_gemm_q4_row_mf`）、4 クエリ一括 Attention PIE GEMM（`pie_gemm_s8_16_blk_mf`）、全ステージ融合 16-bit BFP FFT、FlashAttention-2 SRAM タイル化、U-Net 型 `T/2` 声スタック（5-tap 畳み込み DW + 最終層フル復元）、高速ボコーダにより、合成のみ **RTF 0.167（6.00×）**、読み＋合成全体でも **RTF 0.227〜0.238（4.21〜4.41×）** を達成。
- **30 秒級の単文も全モードでリアルタイム**: Q4_1 導入による PSRAM +4 MiB 確保＋マルチクエリ FlashAttention-2 PIE により、モデル上限手前の **29.9 秒単文（158 文字）** を高音質 `NORMAL` でも **28.1 秒（RTF 0.940）**、`FAST+ECO` では **10.7 秒（RTF 0.356・2.81×）** で合成可能。
- **4 動作モード即時切替 & 省 SRAM 設計**: `NORMAL` / `FAST` / `ECO` / `FAST+ECO` を画面ボタン 1 つ（またはシリアル `MODE 0..3`）で切替可能。`ECO` 系は内部 SRAM 空き **255 KiB**（1 コア併用時 **275 KiB**）を確保しながら速度低下ほぼゼロ。
- **M5Unified (`0.3.1`) タッチ UI**: 480×480 液晶で例文選択・モード切替・スピーカー ON/OFF（デフォルト OFF）・話者切替ができ、読み・合成時間と RTF をリアルタイム表示。

---

## 動作モードとパフォーマンス

M5Stack CoreP4X 実測値（Q4_1 Hybrid `model.bin` 10.49 MB / PIE 2 コア / `yamato` / 標準 6 文合計 15.382 秒 & 29.9 秒単文）。待機時ベース PSRAM 使用量は `13.96 / 32.00 MiB`（空き **18.04 MiB**）。

| モード | 特徴 | 6 文 合成 / 全体 RTF | 29.9s 単文 全体 RTF | 空き内部 SRAM (待機 / 最小) | 作業 PSRAM (6 文 / 29.9s) | 音質 (fp32 比 F0 / 包絡) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`NORMAL`** | 標準・高音質（Q4_1 `yomi` + Q8 `tts` + PIE FFT） | 0.343 / 0.417 (2.40×) | **0.940 (28.1s)** | 59.8 / 57.1 KiB | 1.94 / 15.75 MiB | **2.41 cent / 0.078 dB** |
| **`FAST`** | 高速（U-Net `T/2` + Q4_1/PIE + 50% OLA） | **0.169 (5.93×)** / **0.236 (4.25×)** | **0.356 (10.7s)** | 59.8 / 57.2 KiB | 1.64 / 12.80 MiB | 27.68 cent / 1.459 dB |
| **`ECO`** | 省メモリ・高音質 | 0.345 / 0.419 (2.38×) | **0.940 (28.1s)** | **254.5 / 251.8 KiB** | 1.60 / 15.40 MiB | **2.41 cent / 0.078 dB** |
| **`FAST+ECO`** | **最速・最小メモリ** | **0.170 (5.88×)** / 0.238 (4.21×) | **0.356 (10.7s)** | **254.4 / 251.8 KiB** | **1.27 / 12.46 MiB** | 27.68 cent / 1.459 dB |

- **`mio`（6 文 17.035 秒）**: `FAST` で合成のみ **RTF 0.167（6.00×）** / 全体 **RTF 0.227（4.41×）**、`FAST+ECO` で合成 **0.168（5.94×）** / 全体 **0.229（4.36×）**、`NORMAL` で合成 **0.337（2.97×）** / 全体 **0.404（2.48×）**。
- **1 コア運用（`THREADS 1`）**: Core 1 ワーカースタック（20 KiB）を自動解放し、`FAST+ECO` で **空き内部 SRAM 275 KiB・合成 RTF 0.267（3.75×）・全体 RTF 0.372（2.69×）**。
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
# 推奨 (標準 2 話者: yamato / mio): Q4_1 Hybrid (10.49 MB, 起動 3.14s, 声は無劣化)
uv run --no-project --with numpy \
  python3 tools/convert.py --weights /path/to/chibi-weights --quant hybrid --out model.bin

# 拡張 4 話者 (yamato / mio / sasayaki / oneesan): zip から一括統合 (13.82 MB, 起動 4.41s, 全話者 Q8 無劣化)
uv run --no-project --with numpy \
  python3 tools/convert.py --weights /path/to/chibi-weights \
    --pack-zip /path/to/chibi-tts-sasayaki-oneesan.zip --quant hybrid --out model.bin

# 任意の追加ファインチューン TTS モデルを個別に同梱する場合:
#   python3 tools/convert.py --weights /path/to/chibi-weights \
#     --tts /path/to/primary_tts --extra-tts /path/to/extra_tts:voice_name --quant hybrid --out model.bin
# 最小サイズ: --quant q4 (2 話者 8.95 MB) / 従来全 int8: --quant q8 (2 話者 14.69 MB) も同一ファームウェアで動作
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
- **ヘッダー左**: モード切替（`NORMAL` 灰 → `FAST` 琥珀 → `ECO` ティール → `FAST+ECO` 青、起動時デフォルト **`FAST+ECO`**）
- **ヘッダー中央**: スピーカー切替（`SPK OFF` / `SPK ON`、起動時デフォルト OFF）
- **ヘッダー右**: 話者切替（`model.bin` 収録の全話者を動的循環: 例 `yamato` → `mio` → `sasayaki` → `oneesan`）
- **中央カード**: ステータス、テキスト、合計時間・音声長・RTF、内訳（読み＋声＋波形）を表示
- **下部リスト**: プリセット例文 6 件をタップして即時合成

### USB シリアル制御（`tools/serial_cmd.py`）

```sh
# ボード情報確認・モード切替・話者切替・発話
uv run --no-project --with pyserial python3 tools/serial_cmd.py info
uv run --no-project --with pyserial python3 tools/serial_cmd.py mode fast_eco
uv run --no-project --with pyserial python3 tools/serial_cmd.py voice sasayaki
uv run --no-project --with pyserial python3 tools/serial_cmd.py speak "こんにちは、CoreP4X です。" --voice oneesan --mode fast_eco --play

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
| `SPK <0\|1>` / `VOICE <name>` | スピーカー出力 / 収録話者（`INFO` の `voices=` 一覧）の切替 |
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
│       ├── engine.cpp          # ChibiTTS 本体 (load / read / synthesize / speak / U-Net T/2)
│       ├── attention.h/.cpp    # Multi-Head Attention / FlashAttention-2 / FAST QKV 半減
│       ├── nn_ops.h/.cpp       # LayerNorm / Depthwise Conv / Linear / 量子化ディスパッチ / RoPE
│       ├── runtime.cpp         # アライン確保・ピーク計測・2 コア並列・LUT 動的再配置
│       ├── matmul_q8.cpp       # int8 量子化・L1 ブロック化 Q8 GEMM・FFN 活性化融合
│       ├── matmul_q4.cpp       # Q4_1 (per-row / G=32,64) 行列積・PIE L1 展開融合
│       ├── kernels_ref.cpp     # 純 C リファレンスカーネル・ホスト用フォールバック・PIE 自己テスト
│       ├── kernels_pie.S       # ESP32-P4 PIE SIMD (xespv): Q4_1 展開 / int8 GEMM / 16-bit BFP FFT
│       ├── vocoder.cpp         # Source-Filter ボコーダ (PIE s16 FFT / 疎ケプストラム / OLA)
│       ├── model_loader.cpp    # model.bin zlib ストリーミング展開 + CRC32 検証
│       └── text.cpp / tables.h # 日本語正規化・辞書置換・音素/アクセント記号化
├── main/                       # CoreP4X アプリ層 (main / app_state / ui / serial_proto / bench)
├── host/                       # PC ホスト版ビルド & 精度検証 (verify.py)
├── tools/                      # model.bin 変換 (convert.py)・シリアル CLI (serial_cmd.py)・SVG 生成 (gen_charts.py)
└── docs/                       # レポート (REPORT.md)、実測 JSON、SVG グラフ
```

---

## ライセンス・作者・謝辞

- **作者**: [@nnn112358](https://github.com/nnn112358)
- 本リポジトリのソースコードは **Apache License 2.0**（[LICENSE](LICENSE)）の下で公開しています。
- 元の日本語 TTS / 読み推定モデルおよびアルゴリズムは [**simulacra-inc/chibi-tts**](https://github.com/simulacra-inc/chibi-tts) および [**simulacra-inc/chibi-yomi**](https://github.com/simulacra-inc/chibi-yomi) に基づいています。
- ハードウェア制御には [**M5Unified**](https://github.com/m5stack/M5Unified) および [**ESP-IDF**](https://github.com/espressif/esp-idf) を使用しています。
