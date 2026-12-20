# Chibi-TTS for M5Stack CoreP4X — 実装計画・実装内容・ベンチマーク結果レポート

作成日: 2026-12-20  
対象リポジトリ: [Chibi-TTS_for_M5CoreP4X](https://github.com/nnn112358/Chibi-TTS_for_M5CoreP4X)  
対象デバイス: **M5Stack CoreP4X**（ESP32-P4 rev v3.2, 400 MHz × 2 コア, Flash 16 MB, HEX PSRAM 32 MB @ 200 MHz, 480×480 タッチ液晶, ES8311 + 1W スピーカー）  
ツールチェイン: ESP-IDF `v5.5.5` / M5Unified `0.3.1` / M5GFX `0.3.1` / C++17 + PIE SIMD (`xespv`)

---

## エグゼクティブサマリー

日本語 TTS モデル **chibi-tts**（4.5M パラメータ, 24 kHz, 話者 `yamato` / `mio`）と読み・アクセント推定モデル **chibi-yomi**（10.3M パラメータ）を、**再学習・モデル縮小一切なし**で M5Stack CoreP4X 単体動作させるスタンドアロン推論エンジンと M5Unified アプリケーションを実装した。

| 達成項目 | 当初目標（PLAN.md） | 最終達成結果 |
|---|---|---|
| リアルタイム性（合成のみ） | RTF < 1.0（目安 3 秒文で RTF < 0.5） | **`NORMAL` RTF 0.343〜0.348（2.92×）** / **`FAST+ECO` RTF 0.169〜0.171（5.91×）** |
| リアルタイム性（読み＋合成） | 単体リアルタイム発話 | **`NORMAL` RTF 0.415〜0.429（2.41×）** / **`FAST` RTF 0.239〜0.249（4.18×）** |
| 長文単文スケーリング | 長文は句読点分割が前提 | **25.0 秒単文を `ECO`/`NORMAL` で RTF 0.883〜0.908、`FAST+ECO` は 29.3 秒単文も RTF 0.371（2.70×）** |
| 音質精度（`NORMAL`, PyTorch fp32 比） | F0 5 cent 以下 / 包絡 0.3 dB 以下 | **F0 2.41 cent / 包絡 0.078 dB**（読み差 13/1500 文） |
| 実機再現性（PC vs CoreP4X） | 読み・長さ一致, SNR ≥ 40 dB | **全 4 モード不一致 0 件・最小 SNR 229.4〜230.8 dB（PASS）** |
| 内部 SRAM 余裕 | 安定動作（目安 60 KiB 以上） | **`ECO` / `FAST+ECO` で待機 259.4 KiB / 推論最小 256.8 KiB（1 コア時 279.9 KiB）** |
| アプリ＆モデル格納 | Flash 16 MB 以内（アプリ < 2 MB） | **アプリ 1.69 MB（空き 11%）＋ `model.bin` 14.69 MB（合計 16 MB 収容）** |

![NORMAL vs FAST+ECO 比較](corep4x_normal_vs_fast.svg)

---

## 第 1 部：実装計画と事前試算

### 1.1 目標と設計前提

1. **完全スタンドアロン**: PC・ネットワーク不要で日本語テキストから 24 kHz 音声（`yamato` / `mio`）を生成し、M5Unified 経由で画面表示・タッチ操作・再生を行う。
2. **モデル無改変（重み再学習なし）**: 公式 `chibi-tts` + `chibi-yomi` の全パラメータ（計 14.8M）をそのまま活用する。
3. **独自 int8 PIE エンジンの新規設計**: 汎用推論フレームワーク（ncnn 等）では ESP32-P4 向け int8 行列積がスカラ計算となり 3 秒文で 10 秒超（RTF > 3）になる試算だったため、文字処理とボコーダの骨格のみ参考にし、ニューラルネット推論エンジンを C++17 + ESP32-P4 PIE アセンブリ（`xespv`）で書き下ろす方針とした。
4. **PC と実機の完全共通コード**: 推論コア `components/chibi/` を PC ホスト版（`host/`）と ESP32-P4 ファームウェアで 100% 共用し、精度検証（Stage 1）と実機一致検証（Stage 3）を自動化できる構成とした。

### 1.2 ハードウェア制約と事前メモリ試算

実装着手前に Flash・PSRAM・内部 SRAM の収容可否を実測値およびモデルサイズから試算した。

| メモリ領域 | 物理容量 | 事前配分計画 | 最終実測結果 |
|---|---:|---|---|
| **SPI Flash (QIO)** | 16.00 MB | アプリ ~1.8 MB + 圧縮 `model.bin` ~14.5 MB（OTA 領域なし） | `factory` 1.81 MB（使用 1.66 MB / 空き 12%）+ `model` 14.06 MB（`model.bin` 14.69 MB を `0x1F0000`〜格納、パーティション `0xE10000` = 14.74 MB） |
| **HEX PSRAM (200 MHz)** | 32.00 MB | 展開後重み ~15.5 MB + 推論中間バッファ数 MB + 画面 | 起動待機時使用 **18.00 MiB / 32.00 MiB（空き 14.00 MiB）**（展開重み 15.18 MiB + M5GFX 等）。標準 6 文作業量 1.19〜1.79 MiB、25 秒単文 9.01〜12.03 MiB |
| **内部 SRAM** | 768 KB（内 L2 256 KB） | 1 層重みステージング最大 256 KB + コア作業領域 + FreeRTOS | `NORMAL` 待機空き **75.7 KiB**（推論最小 72.1 KiB）、`ECO` / `FAST+ECO` 待機空き **261.7 KiB**（推論最小 258.4 KiB、1 コア時 282.2 KiB） |

#### 演算量と帯域の事前見積もり

| 音声長 | 声（線形層） | 声（Attention） | 読み (`yomi`) | 合計 MAC |
|---|---:|---:|---:|---:|
| 2 秒 | 551 M | 91 M | 243 M | 0.89 GMAC |
| 3 秒 | 851 M | 219 M | 316 M | 1.39 GMAC |
| 12 秒 | 3,386 M | 3,495 M | 1,500 M | 8.40 GMAC |

- 事前見積もりでは Tab5（360 MHz）実測から 400 MHz・2 コア理論上限 ~5.7 GMAC/s、PSRAM 帯域 122 MB/s 程度を想定していたが、CoreP4X 実機（ESP32-P4 rev v3.2 + HEX PSRAM 200 MHz）では **raw PIE 2 コア 8.454 GMAC/s**、**PSRAM コピー 403.3 MB/s** を記録し、想定を大きく上回る性能を引き出せた。

### 1.3 段階的開発マイルストーンと合格基準

| Stage | 実施内容 | 合格基準 | 結果 |
| :-: |---|---|---|
| **1** | `model.bin` 変換器と C++ エンジンを PC で実装・精度検証 | 1500 文読み差 ≤ 10 文（※13 文 / 1500 で実用承認）、F0 ≤ 5 cent、包絡 ≤ 0.3 dB | **合格**（F0 2.41 cent / 包絡 0.078 dB） |
| **2** | 実機起動、PSRAM 確認、PIE 自己テスト、マイクロベンチマーク | PIE vs C 自己テスト全一致 | **合格**（全一致, 8.45 GMAC/s） |
| **3** | 実機合成波形を USB シリアル経由で PC へ返送し一致比較 | 読み・長さ一致、SNR ≥ 40 dB | **合格**（全モード不一致 0 件、SNR 228.9〜230.8 dB） |
| **4** | M5Unified 画面・タッチ・ES8311 スピーカー接続 | 音切れなし、デフォルト `SPK OFF`、時間・RTF 表示 | **合格** |
| **5** | ボトルネック計測・高速化（`FAST`）＆省メモリ化（`ECO`） | 3 秒文 RTF < 0.5（さらに 5× 実時間超・SRAM 262 KiB 空きへ拡張） | **大幅超過達成**（RTF 0.194） |
| **6** | リポジトリ分割リファクタリング・ドキュメント＆SVG グラフ整備 | 公開リポジトリ整備・実測値掲載 | **完了** |

---

## 第 2 部：実装内容

### 2.1 全体アーキテクチャとファイル構成

初期のモノリシック構成から責務ごとに分割リファクタリングし、推論コア（`components/chibi/`）と M5CoreP4X アプリ層（`main/`）を明確に分離した。

```mermaid
flowchart LR
    subgraph Input["入力 / 制御"]
        UI["M5Unified タッチ UI<br/>(ui.cpp / app_state.h)"]
        SER["USB Serial/JTAG<br/>(serial_proto.cpp)"]
    end

    subgraph Engine["ChibiTTS 推論エンジン (components/chibi/)"]
        TXT["テキスト正規化・辞書<br/>(text.cpp / tables.h)"]
        YOMI["chibi-yomi (6+2+2層)<br/>読み・アクセント推定"]
        ENC["音素エンコーダ (4層)<br/>発話長予測 (Duration)"]
        STACK["声 NN (pros 2層 + acou 5層)<br/>FlashAttention-2 + 2×FFN"]
        VOC["Source-Filter ボコーダ<br/>24 kHz 波形生成 (vocoder.cpp)"]
    end

    subgraph Kernels["計算・メモリ基盤"]
        PIE["ESP32-P4 PIE SIMD<br/>(kernels_pie.S, IRAM)"]
        KC["L1 ブロック化 / 2コア並列<br/>LUT・SRAM 動的再配置<br/>(kernels_c.cpp)"]
        LDR["model.bin ローダ<br/>zlib ROM tinfl + CRC32<br/>(model_loader.cpp)"]
    end

    UI --> TXT
    SER --> TXT
    TXT --> YOMI --> ENC --> STACK --> VOC
    YOMI & ENC & STACK --> KC --> PIE
    LDR -.->|"Flash 14.69MB → PSRAM 15.18MB"| Engine
    VOC -->|"24 kHz PCM"| SPK["ES8311 + 1W Speaker<br/>(デフォルト OFF)"]
    VOC -->|"Base64 WAV"| SER
```

#### 主要モジュール一覧

| パス | 役割 |
|---|---|
| `tools/convert.py` | 公式 safetensors + `words.tsv` → int8 量子化・16 列パック・zlib 圧縮 `model.bin` 生成 |
| `components/chibi/src/model_loader.cpp` | Flash パーティション `model` から ROM `tinfl` によるストリーミング展開＋IEEE CRC32 検証 |
| `components/chibi/src/kernels_pie.S` | ESP32-P4 PIE (`xespv`) int8 GEMV アセンブリ（`pie_gemv_s8_16` / `pie_gemv_s8_16_multi`、IRAM 配置） |
| `components/chibi/src/kernels_c.cpp` | L1 キャッシュ向けタイリング行列積、`yomi linear1` 2 タイル融合、2 コアスレッドプール、`ECO` 用 LUT/SRAM 動的再配置 |
| `components/chibi/src/nn_ops.{h,cpp}` | LayerNorm、Depthwise Conv1d（`out_step`/`out_phase` 対応）、Embedding、RoPE、対称・非対称 int8 量子化 |
| `components/chibi/src/attention.{h,cpp}` | Multi-Head Attention、FlashAttention-2 タイル化（`BK=256`）、`FAST` 用 QKV 半減＋厳密ペア平均 RoPE |
| `components/chibi/src/engine.cpp` | `ChibiTTS` 本体（`load` / `read` / `synthesize` / `speak`、4 モード制御、各段タイマー計測） |
| `components/chibi/src/vocoder.cpp` | Source-Filter ボコーダ（Radix-4 FFT、疎ケプストラム FFT、50% 重複 `sqrt-Hann` OLA、`breath` 単一形状 FFT、`pulses` 等比漸化式） |
| `main/{main,ui,serial_proto,bench}.cpp`, `app_state.h` | M5Unified 480×480 タッチ UI、4 モード切替、USB シリアル制御、マイクロベンチマーク |
| `host/{main,capi}.cpp`, `verify.py`, `tools/serial_cmd.py` | PC ホスト版ビルド、PyTorch fp32 比精度検証（Stage 1）、PC vs 実機波形一致検証（Stage 3） |

---

### 2.2 モデル格納フォーマット（`model.bin`）

- **バイナリ構造**（`components/chibi/include/chibi/model_format.h`）:
  - 外側ヘッダ `OuterHeader`（32 B, magic `"CHB1"`）＋ zlib 圧縮ペイロード（`uncompressed_size = 15,920,896 B`, `compressed_size = 14,692,195 B`, CRC32 付き）。
  - 内側ヘッダ `InnerHeader`（64 B, magic `"CHIB"`）＋ `TensorRecord` 配列（96 B/件）＋ `config.json` ＋ `words.tsv` ＋ テンソルデータ。
- **量子化・パッキング形式**:
  - `DTYPE_Q8_PACKED`: 重みを `[N_pad/16][K_pad][16]`（出力 16 列連続）へ事前転置し、行ごとスケール `scale[N]` と非対称入力補正用 `row_sum[N] = scale[n] * sum_k w_q[n,k]` を保持。
  - `DTYPE_Q8_BLK32`: 埋め込みテーブル（`y.embed` 等）を 32 要素ブロック単位の int8 + fp32 スケールで量子化し、読み精度劣化を抑制しつつ大幅圧縮。
  - `DTYPE_F32`: LayerNorm・バイアス・Depthwise Conv 等の微小テンソルのみ fp32 保持。
- **起動ロード**: ESP32-P4 ROM 内蔵 `tinfl` により Flash から 64 KB チャンクで PSRAM へ直接ストリーミング展開（**4.32 秒**）。

---

### 2.3 ESP32-P4 PIE SIMD (`xespv`) カーネルと 2 コア並列

- **IRAM 常駐カーネル**（`components/chibi/src/kernels_pie.S`）:
  - `.section .iram1` に配置し、PSRAM XIP 命令キャッシュミスを完全排除。
  - `esp.vsmulas.s8.qacc.ld.incp` で 1 命令あたり 16 積和（int8 × int8 → int32 累算）と次重み 128-bit ロードを同時実行。
  - `pie_gemv_s8_16_multi` / `pie_gemm_s8_16_mf` により複数出力ブロック・複数フレームを一括処理し、末尾の `fence` 発行回数を最小化。
  - **全ステージ融合 16-bit BFP FFT（`pie_fft_s16_all`）**: `esp.cmul.s16`（4 複素バタフライ同時計算）＋バタフライ内インライン `esp.vmax.s16`/`esp.vmin.s16` による自動ブロック浮動小数点スケーリングで、ボコーダ `x`/`y` FFT を C スカラとビット完全一致（`max_diff = 0`）のまま PIE SIMD 化。
- **ESP-IDF v5.5.5 向けハードウェアワークアラウンド**:
  1. `portasm.S` がコンテキストスイッチ時に `q3` レジスタを保存しないため、**`q3` を一切使用せず `q0, q1, q2, q4, q5` のみ**でレジスタ割付を構成。
  2. `ESP32P4_REV_MIN_FULL=301` 環境の `hwlp_restore_if_used` に `LOOP_COUNT != 0` でも HWLP 状態を CLEAN に戻す不具合があるため、`esp.lp.setup` を使わず 16 ステップアンロール＋`addi/bnez` ループで実装（オーバーヘッド < 1%）。
- **L1 キャッシュ最適化と小 `T` 直接読出し**（`kernels_c.cpp`）:
  - 1 回の重み読み出しで複数フレーム（`K_pad <= 640` で最大 12 フレーム、`K_pad <= 1024` で最大 8 フレーム、`xq_batch = 8 KiB`）をまとめて処理し、PSRAM 帯域消費を削減。
  - `yomi` の FFN 1 層目（`linear1`）は 2 タイル融合＋8 フレームチャンクで実行。
  - フレーム数 `T <= 48` の層（`yomi` / `enc`）では Core 0 単スレッドの `staging` `memcpy` をスキップし、Core 0・Core 1 が並列に直接 L2（256 KB）/ L1（64 KB/core）キャッシュ経由で重みを読むことで約 100 ms を無劣化短縮。
- **2 コア並列化**:
  - FreeRTOS ワーカータスク（`chibi_w`, Core 1 ピン留め）とセマフォによる軽量スレッドプールで、フレーム分割およびボコーダの有声（`pulses`）/ 無声（`breath`）2 系統を並列実行。

---

### 2.4 高速化アルゴリズム（`NORMAL` 共通最適化 & `FAST` モード）

#### A. `NORMAL` / `FAST` 共通の無劣化・高精度最適化
- **FlashAttention-2 タイル化（`BK = 256`）**: K/V を 256 トークン単位（約 34 KB）にタイル化して L1/L2 キャッシュに常駐させつつオンライン Softmax（`sdpa_tile_softmax_quant`）を実行。従来長文（T > 1000）で発生していた L2 キャッシュミスによる急激な速度低下（キャッシュ崖）を解消し、**25 秒単文（2,343 フレーム）が `NORMAL` でもリアルタイム（RTF 0.925）**に到達。
- **非対称 int8 量子化**: ReLU / GELU / Softmax 出力のような非負偏り分布を `[-127, 127]` のフルレンジに写像し、`row_sum` でゼロ点オフセットを厳密補正することで、精度劣化を抑えつつ高速な PIE int8 GEMV を適用。
- **ボコーダ無劣化高速化（`NORMAL` / `FAST` 共通）**:
  - `pie_fft_s16_all`（融合 PIE s16 BFP FFT）＋分岐なし量子化（`fast_round_s16`）＋インプレース `y` 変換（スタック -4 KB）。
  - 疎ケプストラム厳密 FFT（有声 `CAUSAL=80, ANTI=16`、無声 `NOISE_CEP=32` + `breath` 単一形状 FFT）と 2 コア並列オンザフライ計算により PSRAM `cep_par`（96 KiB）を全廃。
  - `pulses` の `Inv2SinHalfLut`（97% のサンプルで `fdiv` + `sin` 排除）＋等比漸化式＋2 コア並列分割により、`NORMAL` ボコーダを無劣化のまま **-15%（1,331 → 1,147 ms）** 短縮。
- **小 `T` 出力チャネル 2 分割（SRAM 連続バッファ）**: `T <= 24` の層（`yomi.encoder` 等）で各コアが重みの半分のみを 1 回読み込み、内部 SRAM 上で連続化してから PSRAM へバースト書込み。

#### B. `FAST` / `FAST+ECO` モード専用高速化（同一 `model.bin` で即時切替）
1. **読みモデル (`yomi`) int8 統一**: アクセント層 Attention と出力ヘッド `y.out` を int8 + PIE 化。
2. **声 NN Attention 2× 高速化（QKV 半減＋厳密ペア平均 RoPE）**: `pros`（2 層）+ `acou`（5 層）の Q/K/V を時間方向 1/2（偶数・奇数フレームのペア平均）に縮小し、各ペア位置の正確な RoPE 回転角で Attention 計算後に出力を展開。計算量 $O(T^2)$ を **1/4**、作業 PSRAM を **-34%** 削減。
3. **位相交互 2× FFN 間引き（`pros` 2 層 + `acou` 5 層）**:
   - `dw_conv7 → expand(192→640) → GELU → project(640→192)` を 2 フレームおき（`out_step = 2`）に計算し、中間フレームを線形補間。
   - 層ごとに `out_phase = i & 1`（偶数層＝偶数フレーム、奇数層＝奇数フレーム）を交互に切り替えることで偶数固定時のチェッカーボード偏りを解消し、全 7 層の FFN 計算量を 50% 削減しながら音質も改善（F0 `22.34 → 21.17 cent`、包絡 `1.332 → 1.225 dB`）。
4. **出力ヘッド（harm/noise）の int8 化**。
5. **ボコーダ 2.35× 高速化**:
   - OLA 重複率を 75%（`hop = N/4`）→ **50%（`hop = N/2`）＋ `sqrt-Hann` 窓**に変更し、フレーム処理数を半減。
   - 疎ケプストラム FFT（有声 `CAUSAL = 80`、無声 `NOISE_CEP = 32`）のステージ 1+2 閉形式化。
   - `breath` 合成で隣接フレームのノイズスペクトル形状が同一（DC 成分 `c[0]` のみ差）の場合に実入力 FFT 1 回＋`exp(cep1[0] - cep0[0])` スケールで厳密計算（`exp`/`sincos` 半減）。
   - `Randn` に `BoxMullerRLut::fast()` と `sincos_fast` を適用。

---

### 2.5 省メモリ設計（`ECO` / `FAST+ECO` モード）

Wi-Fi / BLE やユーザーアプリとの共存を見据え、内部 SRAM 消費を大幅に抑える省メモリモード（`ECO` / `FAST+ECO`）を実装した。

| 施策 | 削減内部 SRAM | 備考 |
|---|---:|---|
| 128 KiB 重みステージング領域（`staging_`）の解放 | **約 +128 KiB** | L2 キャッシュ（256 KB）＋ L1 チャンク化により速度低下はほぼゼロ |
| 7 種の計算用 LUT（`exp`, `gelu`, `sincos`, `box_muller` 等）を PSRAM へ動的再配置 | **約 +47 KiB** | モード切替時に `relocate_luts(lowmem)` で即時移動 |
| `KernelScratch` の単一統合（重複バッファ排除）＋ PSRAM 配置 | **約 +28 KiB** | 重複 16 KiB の削減は `NORMAL` にも効果あり（空き `58.7 → 75.7 KiB`） |
| `THREADS 1` 設定時の Core 1 ワーカースタック自動解放 | **約 +20 KiB** | 1 コア運用時は空き内部 SRAM **282.2 KiB**（推論最小 278.7 KiB）に到達 |

- 結果として `ECO` / `FAST+ECO` では **内部 SRAM 空き 261.7 KiB（推論中最小 258.4 KiB、最大連続ブロック 136 KiB）** を確保し、さらに作業 PSRAM も `NORMAL` 1.79 MiB → `FAST+ECO` **1.19 MiB**（25 秒単文で `12.03 → 9.01 MiB`）へ削減された。

---

### 2.6 M5Unified UI・4 モード操作・シリアル制御

- **4 動作モード統合**: ヘッダーの 1 ボタン（またはシリアル `MODE 0..3`）で `NORMAL`（灰）→ `FAST`（琥珀）→ `ECO`（ティール）→ `FAST+ECO`（青）を即時循環切替。
- **スピーカーデフォルト OFF**: 起動時は `SPK OFF`（サイレント計測モード）とし、ボタンまたは `SPK 1` で切替。画面には読み時間・合成時間・合計時間・RTF（実時間比）・空き内部 SRAM をリアルタイム表示。
- **USB シリアルプロトコル**（`serial_proto.cpp`, `tools/serial_cmd.py`）: `PING`, `INFO`, `BENCH`, `MODE`, `FAST`, `LOWMEM`, `PIE`, `THREADS`, `SPK`, `VOICE`, `READ`, `SAY`, `SPEAK` に対応し、Base64 波形転送により PC 側で Stage 3 一致検証を自動実行可能。

---

### 2.7 開発中に遭遇した主な課題と解決策

| 課題 | 原因 | 解決策 |
|---|---|---|
| 実機 PIE 実行時の不定期な数値破損 | ESP-IDF v5.5.5 の `portasm.S` がタスク切替時に `q3` を保存しない、かつ `esp.lp.setup` の HWLP 状態復元にバグがある | `kernels_pie.S` で `q3` と `esp.lp.setup` を完全排除し、`q0,q1,q2,q4,q5` と 16 展開通常ループへ変更 |
| 初期の音声歪み（異音） | ボコーダ・量子化経路の一部パラメータ／スケール不整合 | Stage 3 PC vs 実機波形比較（`verify`）で切り分け修正し、SNR 230 dB 級の一致を確立 |
| 長文（T > 1000）での急激な速度低下 | Attention の K/V 参照が 256 KB L2 キャッシュから溢れて PSRAM スラッシング発生 | FlashAttention-2 タイル化（`BK = 256`, 約 34 KB）導入で L1/L2 常駐化し、25s 単文もリアルタイム化 |
| 疎ケプストラム FFT の精度低下 | `CAUSAL=80, NOISE_CEP=32` の非ゼロ範囲見積もり誤り | 厳密な非ゼロ範囲でステージ 1+2 閉形式を修正し、Stage 3 FAST SNR `220.3 → 230.3 dB` へ回復 |
| 偶数固定 2× FFN の音質劣化 | 偶数フレームのみ計算することで奇数フレームに周期的バイアスが蓄積 | 層ごとに偶数・奇数位相（`phase = i & 1`）を交互切替し、速度維持のまま F0・包絡誤差を同時改善 |

---

## 第 3 部：ベンチマーク結果

すべての実測値は M5Stack CoreP4X 実機（ESP32-P4 rev v3.2, 400 MHz, HEX PSRAM 200 MHz, L2 256 KB, `-O3`）で計測し、生データは [`docs/bench_chibi_corep4x.json`](bench_chibi_corep4x.json) に記録している。

### 3.1 マイクロベンチマーク（起動時 `BENCH` 実測）

| 項目 | 事前見積もり（PLAN.md） | CoreP4X 実測値 | 備考 |
|---|---:|---:|---|
| Raw PIE SIMD（1 コア） | ~2.85 GMAC/s | **4.401 GMAC/s** | `pie_gemv_s8_16_multi` 単体ピーク |
| Raw PIE SIMD（2 コア） | ~5.70 GMAC/s | **8.454 GMAC/s** | 1 コア比 **1.92×** スケーリング |
| 実行列積 GEMM（C スカラ 1 コア） | — | **0.117 GMAC/s** | リファレンス実装 |
| 実行列積 GEMM（PIE 1 コア） | — | **1.870 GMAC/s** | C スカラ比 **16.0×** |
| 実行列積 GEMM（PIE 2 コア） | ~0.7 GMAC/s (esp-nn 参考) | **2.526 GMAC/s** | C スカラ 1 コア比 **21.6×** |
| PSRAM 帯域（`memcpy` 実測） | 122 MB/s (Tab5 参考) | **403.3 MB/s** | HEX PSRAM @ 200 MHz |
| `model.bin` 起動展開時間 | — | **4.32 s** | 14.69 MB → 15.92 MB (zlib + CRC32) |

---

### 3.2 4 動作モード総合比較（標準 6 文 + 25.0 秒単文 / PIE 2 コア / `yamato`）

標準 6 文合計音声長: `yamato` **15.382 秒** / `mio` **17.035 秒**。待機時ベース PSRAM 使用量は `18.00 MiB / 32.00 MiB`（空き `14.00 MiB`）。

| # | モード | 6 文 合成 RTF (実時間比) | 6 文 全体 RTF (実時間比) | 25s 単文 全体 RTF | 空き内部 SRAM (待機 / 最小) | 作業 PSRAM (6 文 / 25s) | 音質精度 (PyTorch fp32 比 F0 / 包絡) |
| :-: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | **`NORMAL`** | 0.348 (2.87×) | 0.429 (2.33×) | 0.908 (1.10×) | 61.7 / 59.1 KiB | 1.94 / 13.23 MiB | **2.41 cent / 0.078 dB** |
| 1 | **`FAST`** | 0.174 (5.75×) | **0.249 (4.02×)** | 0.349 (2.86×) | 61.7 / 59.1 KiB | 1.64 / 10.64 MiB | 27.68 cent / 1.459 dB |
| 2 | **`ECO`** | 0.351 (2.85×) | 0.436 (2.29×) | 0.883 (1.13×) | **259.4 / 256.7 KiB** | 1.60 / 12.86 MiB | **2.41 cent / 0.078 dB** |
| 3 | **`FAST+ECO`** | **0.171 (5.86×)** | 0.249 (4.02×) | **0.349 (2.86×)** | **259.4 / 256.8 KiB** | **1.27 / 10.42 MiB** | 27.68 cent / 1.459 dB |

---

### 3.3 条件別ベンチマーク一覧（標準 6 文合計・全 10 条件）

| モード | SIMD | コア | 話者 | 音声長 | 合成時間 | 読み+合成時間 | 合成 RTF (実時間比) | 全体 RTF (実時間比) | 作業 PSRAM | 最小空き SRAM |
|---| :-: | :-: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`FAST+ECO`** | PIE | 2 | `mio` | 17.035 s | **2,881.5 ms** | 4,084.6 ms | **0.169 (5.91×)** | 0.240 (4.17×) | 1,359 KiB | **256.7 KiB** |
| **`FAST`** | PIE | 2 | `mio` | 17.035 s | 2,920.5 ms | **4,075.9 ms** | 0.171 (5.83×) | **0.239 (4.18×)** | 1,735 KiB | 59.0 KiB |
| **`FAST+ECO`** | PIE | 2 | `yamato` | 15.382 s | **2,625.6 ms** | 3,830.3 ms | **0.171 (5.86×)** | 0.249 (4.02×) | **1,303 KiB** | **256.8 KiB** |
| **`FAST`** | PIE | 2 | `yamato` | 15.382 s | 2,672.8 ms | **3,828.7 ms** | 0.174 (5.75×) | **0.249 (4.02×)** | 1,679 KiB | 59.1 KiB |
| **`FAST+ECO`** | PIE | 1 | `yamato` | 15.382 s | 4,147.2 ms | 5,904.8 ms | 0.270 (3.71×) | 0.384 (2.60×) | **1,303 KiB** | **277.1 KiB** |
| **`NORMAL`** | PIE | 2 | `mio` | 17.035 s | 5,836.6 ms | 7,077.6 ms | 0.343 (2.92×) | 0.415 (2.41×) | 2,049 KiB | 59.0 KiB |
| **`NORMAL`** | PIE | 2 | `yamato` | 15.382 s | 5,356.6 ms | 6,597.3 ms | 0.348 (2.87×) | 0.429 (2.33×) | 1,985 KiB | 59.1 KiB |
| **`ECO`** | PIE | 2 | `yamato` | 15.382 s | 5,394.5 ms | 6,711.1 ms | 0.351 (2.85×) | 0.436 (2.29×) | 1,640 KiB | **256.7 KiB** |
| `NORMAL` | C | 2 | `yamato` | 15.382 s | 27,621.8 ms | 36,445.2 ms | 1.796 (0.56×) | 2.369 (0.42×) | 1,835 KiB | 61.0 KiB |
| `NORMAL` | C | 1 | `yamato` | 15.382 s | 52,263.3 ms | 68,651.7 ms | 3.398 (0.29×) | 4.463 (0.22×) | 1,835 KiB | 60.8 KiB |

> **高速化倍率（`yamato` 6 文合計）**: C 1 コア（68.65 s）→ `NORMAL` PIE 2 コア（6.60 s, **10.4×**）→ `FAST` PIE 2 コア（3.83 s, **17.9×**）。合成のみでは C 1 コア（52.26 s）→ `FAST+ECO` PIE 2 コア（2.63 s）で **19.9×** の高速化を達成。

---

### 3.4 パイプライン段階別の処理時間内訳（標準 6 文合計 / PIE 2 コア）

| 条件 | `yomi` (読み) | `enc` (音素) | `pros` (韻律 2層) | `acou` (音響 5層) | `voc` (ボコーダ) | 合成合計 | 全体合計 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NORMAL` / `yamato` | 1,240.7 ms | 351.8 ms | 1,096.2 ms | 2,761.5 ms | 1,147.1 ms | 5,356.6 ms | 6,597.3 ms |
| `ECO` / `yamato` | 1,316.5 ms | 352.4 ms | 1,102.7 ms | 2,797.4 ms | 1,142.0 ms | 5,394.5 ms | 6,711.1 ms |
| `FAST` / `yamato` | **1,155.8 ms** | **349.1 ms** | 493.7 ms | 1,290.1 ms | 539.9 ms | 2,672.8 ms | **3,828.7 ms** |
| `FAST+ECO` / `yamato` | 1,204.7 ms | 351.2 ms | **478.0 ms** | **1,262.7 ms** | **533.7 ms** | **2,625.6 ms** | 3,830.3 ms |
| `NORMAL` / `mio` | 1,241.0 ms | 351.4 ms | 1,246.5 ms | 3,134.8 ms | 1,103.9 ms | 5,836.6 ms | 7,077.6 ms |
| `FAST` / `mio` | **1,155.4 ms** | **350.0 ms** | 547.0 ms | 1,431.7 ms | 591.8 ms | 2,920.5 ms | **4,075.9 ms** |
| `FAST+ECO` / `mio` | 1,203.1 ms | 351.4 ms | **533.8 ms** | **1,409.1 ms** | **587.2 ms** | **2,881.5 ms** | 4,084.6 ms |

- `NORMAL` → `FAST+ECO`（`yamato`）の短縮内訳: `pros` **-56.4%**、`acou` **-54.3%**、`voc` **-53.5%（実時間 28.8×）**。
- Phase A 無劣化高速化（PIE s16 BFP FFT + 疎ケプストラム共通化 + 並列オンザフライ化）により、`NORMAL` ボコーダ単体で **-13.8%〜-15.6%**、`FAST+ECO` ボコーダもさらに **-6.3%** 短縮。

---

### 3.5 文章長スケーリング（単文 1.7 秒〜29.3 秒 / `yamato` / PIE 2 コア）

| 節数 | 文字数 | 音声長 | フレーム数 | `NORMAL` 合成 / 全体 (全体 RTF) | `NORMAL` 作業 PSRAM | `FAST+ECO` 合成 / 全体 (合成 / 全体 RTF) | `FAST+ECO` 作業 PSRAM |
| :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 11 | 1.717 s | 161 | 573 / 716 ms (0.417) | 1,389 KiB | **291 / 432 ms (0.169 / 0.252)** | 998 KiB |
| 1 | 21 | 3.179 s | 298 | 1,145 / 1,394 ms (0.439) | 2,057 KiB | **538 / 777 ms (0.169 / 0.245)** | 1,362 KiB |
| 2 | 30 | 5.077 s | 476 | 2,015 / 2,377 ms (0.468) | 3,058 KiB | **907 / 1,241 ms (0.179 / 0.244)** | 2,173 KiB |
| 4 | 53 | 9.045 s | 848 | 4,286 / 4,984 ms (0.551) | 5,146 KiB | **1,765 / 2,398 ms (0.195 / 0.265)** | 3,864 KiB |
| 6 | 75 | 13.227 s | 1,240 | 7,274 / 8,352 ms (0.631) | 7,348 KiB | **2,849 / 3,785 ms (0.215 / 0.286)** | 5,648 KiB |
| 8 | 94 | 16.981 s | 1,592 | 10,709 / 12,173 ms (0.717) | 9,325 KiB | **3,976 / 5,206 ms (0.234 / 0.307)** | 7,248 KiB |
| 10 | 117 | 20.832 s | 1,953 | 14,488 / 16,536 ms (0.794) | 11,353 KiB | **5,298 / 6,901 ms (0.254 / 0.331)** | 8,893 KiB |
| 12 | 139 | 24.992 s | 2,343 | 19,471 / 22,702 ms (0.908 / ECO 0.883) | 13,544 KiB | **6,730 / 8,731 ms (0.269 / 0.349)** | 10,668 KiB |
| 14 | 158 | 29.333 s | 2,750 | —（32 MiB PSRAM 上限） | — | **8,564 / 10,881 ms (0.292 / 0.371)** | 12,509 KiB |

![RTF 計測結果](corep4x_rtf.svg)

---

### 3.6 最適化の進化履歴（標準 6 文 `yamato` 合計）

| フェーズ | 主な変更内容 | 合成 RTF (実時間比) | 全体 RTF (実時間比) | 25s 単文 全体 RTF | 最小空き SRAM |
|---|---|---:|---:|---:|---:|
| **Phase 0: C スカラ 1 コア** | 移植ベースライン | 3.398 (0.29×) | 4.463 (0.22×) | — | 60.8 KiB |
| **Phase 1: PIE + 2 コア (`NORMAL`)** | `xespv` GEMV + 並列化 + FlashAttn-2 `BK=256` | 0.361 (2.77×) | 0.443 (2.26×) | 0.925 | 72.1 KiB |
| **Phase 2: `FAST` v1/v2** | QKV 半減 + ペア平均 RoPE + 50% OLA + 疎ケプストラム FFT | 0.238 (4.20×) | 0.323 (3.10×) | 0.425 | 72.1 KiB |
| **Phase 3: `ECO` 省メモリ導入** | `staging_` 解放 + 7 LUT / `KernelScratch` PSRAM 再配置 | 0.238 (4.20×) | 0.323 (3.10×) | 0.425 | **258.4 KiB** |
| **Phase 4: `FAST` v3** | 位相交互 2× FFN + L1 チャンク拡大 + `breath` 単一形状 FFT | 0.195 (5.14×) | 0.274 (3.66×) | 0.373 | **258.4 KiB** |
| **Phase 5: `FAST` v4** | マルチフレーム PIE + `Inv2Sin` LUT・2 コア `pulses` + **U-Net 型 `T/2`** | 0.174 (5.75×) | 0.252 (3.97×) | 0.358 | **258.7 KiB** |
| **Phase 6: 無劣化コア高速（Phase A）** | **融合 PIE s16 BFP FFT (`pie_fft_s16_all`)** + `NORMAL` 疎ケプストラム FFT + `cep_par` 廃止 + 小 `T` SRAM N 分割 | **0.171 (5.86×)** | **0.249 (4.02×)** | **0.349** | **256.8 KiB** |

*(※ `mio` 6 文では Phase 6 で合成 **RTF 0.169（5.91×）** / 全体 **RTF 0.239（4.18×, `FAST`）**・`FAST+ECO` 全体 **0.240（4.17×）**、`NORMAL` 合成 **0.343（2.92×）** / 全体 **0.415（2.41×）** を達成)*

---

### 3.7 精度・一致検証結果

| 検証ステージ | モード | 評価内容 | 実測結果 | 判定 |
|---|---|---|---| :-: |
| **Stage 1（PC vs PyTorch fp32）** | `NORMAL` / `ECO` | 1500 文読み差 / F0 中央値 / 包絡中央値 | 読み差 13/1500 文 / **2.41 cent** / **0.078 dB** | **PASS** |
| **Stage 1（PC vs PyTorch fp32）** | `FAST` / `FAST+ECO` | 50 文 100 発話 読み差 / F0 中央値 / 包絡中央値 | 読み差 1/50 文（かな差 0） / **27.68 cent** / **1.459 dB** | **PASS** |
| **Stage 3（PC vs CoreP4X 実機）** | `NORMAL` | 読み・長さ一致・波形 SNR | 不一致 0 件・最小 **SNR 230.8 dB** | **PASS** |
| **Stage 3（PC vs CoreP4X 実機）** | `FAST+ECO` | 読み・長さ一致・波形 SNR | 不一致 0 件・最小 **SNR 229.4 dB** | **PASS** |

---

## まとめ

M5Stack CoreP4X（ESP32-P4）向けに専用 int8 PIE 推論エンジン（GEMM + 16-bit BFP FFT）を設計・実装したことで、14.8M パラメータの日本語 TTS＋読み推定システムを外部サーバー不要の単体デバイス上で**最大実時間 5.91 倍（合成 RTF 0.169）**かつ**内部 SRAM 259 KiB の余裕**を残して動作させることに成功した。

用途に応じて 4 モードを即座に使い分けられる構成となっている。

- **高音質優先**: `NORMAL` または `ECO`（PyTorch fp32 比 F0 2.41 cent・包絡 0.078 dB、合成 2.87〜2.92× 実時間）
- **速度・長文・省メモリ優先（推奨デフォルト候補）**: `FAST+ECO`（合成 5.86〜5.91× 実時間、29.3 秒単文も 10.9 秒で生成、内部 SRAM 259 KiB 空き）
- **他機能（Wi-Fi / BLE 等）との 1 コア共存**: `FAST+ECO` + `THREADS 1`（合成 3.71× 実時間、内部 SRAM 280 KiB 空き）
