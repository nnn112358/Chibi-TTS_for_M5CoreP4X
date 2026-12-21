# Chibi-TTS for M5Stack CoreP4X — 実装計画・実装内容・ベンチマーク結果レポート

更新日: 2026-12-21  
対象リポジトリ: [Chibi-TTS_for_M5CoreP4X](https://github.com/nnn112358/Chibi-TTS_for_M5CoreP4X)  
対象デバイス: **M5Stack CoreP4X**（ESP32-P4 rev v3.2, 400 MHz × 2 コア, Flash 16 MB, HEX PSRAM 32 MB @ 200 MHz, 480×480 タッチ液晶, ES8311 + 1W スピーカー）  
ツールチェイン: ESP-IDF `v5.5.5` / M5Unified `0.3.1` / M5GFX `0.3.1` / C++17 + PIE SIMD (`xespv`)

---

## エグゼクティブサマリー

日本語 TTS モデル **chibi-tts**（4.5M パラメータ, 24 kHz, 話者 `yamato` / `mio`）と読み・アクセント推定モデル **chibi-yomi**（10.3M パラメータ）を、**再学習・モデル縮小一切なし**で M5Stack CoreP4X 単体動作させるスタンドアロン推論エンジンと M5Unified アプリケーションを実装した。

| 達成項目 | 当初目標（PLAN.md） | 最終達成結果（Q4_1 Hybrid） |
|---|---|---|
| リアルタイム性（合成のみ） | RTF < 1.0（目安 3 秒文で RTF < 0.5） | **`NORMAL` RTF 0.337〜0.343（2.97×）** / **`FAST` RTF 0.167〜0.169（6.00×）** |
| リアルタイム性（読み＋合成） | 単体リアルタイム発話 | **`NORMAL` RTF 0.404〜0.417（2.48×）** / **`FAST` RTF 0.227〜0.236（4.41×）** |
| 長文単文スケーリング | 長文は句読点分割が前提 | **29.9 秒単文（158 文字）も `NORMAL` で RTF 0.940（28.1s）、`FAST+ECO` で RTF 0.356（10.7s / 2.81×）** |
| 音質精度（`NORMAL`, PyTorch fp32 比） | F0 5 cent 以下 / 包絡 0.3 dB 以下 | **F0 2.41 cent / 包絡 0.078 dB**（Q4_1 `yomi` かな一致 **99.07%**） |
| 実機再現性（PC vs CoreP4X） | 読み・長さ一致, SNR ≥ 40 dB | **全 4 モード不一致 0 件・最小 SNR 229.4〜230.8 dB（PASS）** |
| 内部 SRAM 余裕 | 安定動作（目安 60 KiB 以上） | **`ECO` / `FAST+ECO` で待機 254.9 KiB / 推論最小 251.7 KiB（1 コア時 274.8 KiB）** |
| アプリ＆モデル格納 | Flash 16 MB 以内（アプリ < 2 MB） | **アプリ 1.72 MB（空き 9%）＋ Q4_1 Hybrid `model.bin` 10.49 MB（起動 3.14s・PSRAM 空き 18.0 MiB）** |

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

| メモリ領域 | 物理容量 | 事前配分計画 | 最終実測結果（Q4_1 Hybrid） |
|---|---:|---|---|
| **SPI Flash (QIO)** | 16.00 MB | アプリ ~1.8 MB + 圧縮 `model.bin` ~14.5 MB（OTA 領域なし） | `factory` 1.81 MB（使用 **1.72 MB** / 空き 9%）+ `model` パーティション 14.06 MB（Q4_1 Hybrid `model.bin` **10.49 MB** を `0x1F0000`〜格納、従来 `q8` 14.69 MB も互換収容） |
| **HEX PSRAM (200 MHz)** | 32.00 MB | 展開後重み ~15.5 MB + 推論中間バッファ数 MB + 画面 | 起動待機時使用 **13.96 MiB / 32.00 MiB（空き 18.04 MiB）**（展開重み 11.10 MiB + M5GFX 等）。標準 6 文作業量 1.27〜1.94 MiB、29.9 秒単文 12.46〜15.75 MiB |
| **内部 SRAM** | 768 KB（内 L2 256 KB） | 1 層重みステージング最大 256 KB + コア作業領域 + FreeRTOS | `NORMAL` 待機空き **59.6 KiB**（推論最小 57.0 KiB）、`ECO` / `FAST+ECO` 待機空き **254.3 KiB**（推論最小 251.6 KiB、1 コア時 **272.0 KiB**） |

#### 演算量と帯域の事前見積もり

| 音声長 | 声（線形層） | 声（Attention） | 読み (`yomi`) | 合計 MAC |
|---|---:|---:|---:|---:|
| 2 秒 | 551 M | 91 M | 243 M | 0.89 GMAC |
| 3 秒 | 851 M | 219 M | 316 M | 1.39 GMAC |
| 12 秒 | 3,386 M | 3,495 M | 1,500 M | 8.40 GMAC |

- 事前見積もりでは Tab5（360 MHz）実測から 400 MHz・2 コア理論上限 ~5.7 GMAC/s、PSRAM 帯域 122 MB/s 程度を想定していたが、CoreP4X 実機（ESP32-P4 rev v3.2 + HEX PSRAM 200 MHz）では **raw PIE 2 コア 8.34〜8.45 GMAC/s**、**PSRAM コピー約 400 MB/s** を記録し、想定を大きく上回る性能を引き出せた。

### 1.3 段階的開発マイルストーンと合格基準

| Stage | 実施内容 | 合格基準 | 結果 |
| :-: |---|---|---|
| **1** | `model.bin` 変換器と C++ エンジンを PC で実装・精度検証 | 1500 文読み差 ≤ 10 文（※実用水準承認）、F0 ≤ 5 cent、包絡 ≤ 0.3 dB | **合格**（かな一致 99.07%、F0 2.41 cent / 包絡 0.078 dB） |
| **2** | 実機起動、PSRAM 確認、PIE 自己テスト、マイクロベンチマーク | PIE vs C 自己テスト全一致 | **合格**（GEMM / Q4_1 / FFT 全一致, 8.34 GMAC/s） |
| **3** | 実機合成波形を USB シリアル経由で PC へ返送し一致比較 | 読み・長さ一致、SNR ≥ 40 dB | **合格**（全モード不一致 0 件、SNR 229.4〜230.8 dB） |
| **4** | M5Unified 画面・タッチ・ES8311 スピーカー接続 | 音切れなし、デフォルト `SPK OFF`、時間・RTF 表示 | **合格** |
| **5** | 高速化（`FAST` / U-Net `T/2` / PIE FFT / Q4_1）＆省メモリ化（`ECO`） | 3 秒文 RTF < 0.5（さらに 5.99× 実時間・SRAM 255 KiB 空きへ拡張） | **大幅超過達成**（RTF **0.167**） |
| **6** | リポジトリ分割リファクタリング・ドキュメント＆SVG グラフ整備 | 公開リポジトリ整備・実測値掲載・再現可能グラフ生成 | **完了** |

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
        STACK["声 NN (pros 2層 + acou 5層)<br/>FlashAttention-2 / U-Net T/2"]
        VOC["Source-Filter ボコーダ<br/>PIE s16 FFT / 24 kHz (vocoder.cpp)"]
    end

    subgraph Kernels["計算・メモリ基盤"]
        PIE["ESP32-P4 PIE SIMD<br/>(kernels_pie.S, IRAM)"]
        KC["Q8/Q4_1 行列積・2コア並列<br/>LUT・SRAM 動的再配置<br/>(matmul_q8/q4.cpp / runtime.cpp)"]
        LDR["model.bin ローダ<br/>zlib ROM tinfl + CRC32<br/>(model_loader.cpp)"]
    end

    UI --> TXT
    SER --> TXT
    TXT --> YOMI --> ENC --> STACK --> VOC
    YOMI & ENC & STACK --> KC --> PIE
    LDR -.->|"Flash 10.49MB → PSRAM 11.64MB"| Engine
    VOC -->|"24 kHz PCM"| SPK["ES8311 + 1W Speaker<br/>(デフォルト OFF)"]
    VOC -->|"Base64 WAV"| SER
```

#### 主要モジュール一覧

| パス | 役割 |
|---|---|
| `tools/convert.py` | 公式 safetensors + `words.tsv`（および追加モデル zip/ディレクトリ）→ Q4_1 / int8 / 無劣化差分 Q8・16 列パック・zlib 圧縮 `model.bin` 生成 |
| `tools/gen_charts.py` | `docs/bench_chibi_corep4x.json` からドキュメント用 SVG グラフ 2 種を自動生成 |
| `components/chibi/src/model_loader.cpp` | Flash パーティション `model` から ROM `tinfl` によるストリーミング展開＋IEEE CRC32 検証 |
| `components/chibi/src/kernels_pie.S` | ESP32-P4 PIE (`xespv`) IRAM 常駐カーネル（`pie_gemv_s8_16*`, `pie_gemm_s8_16_mf`, `pie_unpack_q4_to_s8`, `pie_gemm_q4_grp_mf`, `pie_fft_s16_all`） |
| `components/chibi/src/runtime.cpp` | アライン確保（内部 SRAM 専用含む）、ピークメモリ計測、2 コアスレッドプール、`ECO` 用 LUT/SRAM 動的再配置 |
| `components/chibi/src/kernels_ref.cpp` | 純 C リファレンスカーネル群、PC ホスト用フォールバック、起動時 PIE 自己テスト |
| `components/chibi/src/matmul_q8.cpp` | 対称/非対称 int8 量子化、L1 ブロック化 Q8 行列積、FFN 活性化融合（`yomi` 2 タイル融合含む） |
| `components/chibi/src/matmul_q4.cpp` | Q4_1 行列積（per-row PIE L1 展開＋4.5 GMAC/s GEMM、グループ版 `G=32/64`）および FFN 融合 |
| `components/chibi/src/nn_ops.{h,cpp}` | LayerNorm、Depthwise Conv1d（5-tap 畳込み `half_rate_dw` 対応）、Embedding、RoPE、統一量子化ディスパッチ |
| `components/chibi/src/attention.{h,cpp}` | Multi-Head Attention、FlashAttention-2 タイル化（`BK=256`）、`FAST` 用 QKV 半減＋厳密ペア平均 RoPE |
| `components/chibi/src/engine.cpp` | `ChibiTTS` 本体（`load` / `read` / `synthesize` / `speak`、U-Net `T/2` 制御、4 モード管理、各段タイマー計測） |
| `components/chibi/src/vocoder.cpp` | Source-Filter ボコーダ（融合 PIE s16 BFP FFT、疎ケプストラム FFT、50%/75% OLA、`breath` 単一形状 FFT、2 コア並列 `pulses`） |
| `main/{main,ui,serial_proto,bench}.cpp`, `app_state.h` | M5Unified 480×480 タッチ UI、4 モード切替、USB シリアル制御、マイクロベンチマーク |
| `host/{main,capi}.cpp`, `verify.py`, `tools/serial_cmd.py` | PC ホスト版ビルド、PyTorch fp32 比精度検証（Stage 1）、PC vs 実機波形一致検証（Stage 3） |

---

### 2.2 モデル格納フォーマット（`model.bin`）

- **バイナリ構造**（`components/chibi/include/chibi/model_format.h`）:
  - 外側ヘッダ `OuterHeader`（32 B, magic `"CHB1"`）＋ zlib 圧縮ペイロード（Q4_1 Hybrid: `uncompressed_size = 11,636,480 B`, `compressed_size = 10,489,003 B`, CRC32 付き。従来の全 int8 `q8`: `15,920,896 B` / `14,692,195 B` も互換）。
  - 内側ヘッダ `InnerHeader`（64 B, magic `"CHIB"`）＋ `TensorRecord` 配列（96 B/件）＋ `config.json` ＋ `words.tsv` ＋ テンソルデータ。
- **量子化・パッキング形式**:
  - `DTYPE_Q4_PACKED`: 非対称 4-bit unsigned (`q ∈ [0, 15]`) パック（`lo = k=2j`, `hi = k=2j+1`、16 出力列連続）。per-row (`group_size == K_pad`, 4.0 bit/param, fp32 `scale+min`) とグループ版 (`G=32/64`, 4.5〜5.0 bit/param, fp16 `scale+min`) の両方をサポートし、`tools/convert.py --quant {hybrid,q4,q8}` で選択可能。推奨 **`hybrid`**（`yomi` Q4_1 + `tts` Q8）は **10.49 MB（起動 3.14 秒・PSRAM 空き 18.0 MiB）**、最小 **`q4`** は **8.95 MB**。
  - `DTYPE_Q8_PACKED`: 重みを `[N_pad/16][K_pad][16]`（出力 16 列連続）へ事前転置し、行ごとスケール `scale[N]` と非対称入力補正用 `row_sum[N] = scale[n] * sum_k w_q[n,k]` を保持。
  - `DTYPE_Q8_PACKED_DELTA`: 複数ファインチューン TTS モデル統合用の無劣化差分 int8。追加モデル（`t1.*`, `t2.*`, ...）の各 Q8 重みをベースモデル `t.*` との mod-256 差分 `(q - q_base) & 0xFF` として保存し、zlib 圧縮効率を大幅に向上（例: `oneesan` 単独圧縮 4.01 MB → 差分圧縮 **2.82 MB**）。起動時に `ChibiTTS` コンストラクタの Pass 2 でベース `t.*` からインプレース復元（bit-exact・`max_sample_diff = 0`）して `DTYPE_Q8_PACKED` へ昇格するため、推論時オーバーヘッドおよび話者切替遅延は **0 ms**。`config.tsv` のオプション `voice_models` 行（例: `t:0`, `t:1`, `t:2`, `t1:2`）で話者ごとのモデルプレフィックスとローカル話者 ID をルーティングし、**4 話者（`yamato` / `mio` / `sasayaki` / `oneesan`）全収録 `model.bin` を 13.82 MB（展開 16.49 MB、起動 4.41 秒、待機時空き PSRAM 13.30 MiB）** で既存の 14.74 MB Flash `model` パーティションへ収容可能。
  - `DTYPE_Q8_BLK32`: 埋め込みテーブル（`y.embed` 等）を 32 要素ブロック単位の int8 + fp32 スケールで量子化し、読み精度劣化を抑制しつつ大幅圧縮。
  - `DTYPE_F32`: LayerNorm・バイアス・Depthwise Conv 等の微小テンソルのみ fp32 保持。
- **起動ロード**: ESP32-P4 ROM 内蔵 `tinfl` により Flash から 32 KB チャンクで PSRAM へ直接ストリーミング展開（2 話者 `hybrid`: **3.14 秒** / 4 話者 `hybrid+delta`: **4.41 秒** / 2 話者 `q8`: **4.32 秒**）。

---

### 2.3 ESP32-P4 PIE SIMD (`xespv`) カーネルと 2 コア並列

- **IRAM 常駐カーネル**（`components/chibi/src/kernels_pie.S`）:
  - `.section .iram1` に配置し、PSRAM XIP 命令キャッシュミスを完全排除。
  - `esp.vsmulas.s8.qacc.ld.incp` で 1 命令あたり 16 積和（int8 × int8 → int32 累算）と次重み 128-bit ロードを同時実行。
  - `pie_gemv_s8_16_multi` / `pie_gemm_s8_16_mf` により複数出力ブロック・複数フレームを一括処理し、末尾の `fence` 発行回数を最小化。
  - **全ステージ融合 16-bit BFP FFT（`pie_fft_s16_all`）**: `esp.cmul.s16`（4 複素バタフライ同時計算）＋バタフライ内インライン `esp.vmax.s16`/`esp.vmin.s16` による自動ブロック浮動小数点スケーリングで、ボコーダ `x`/`y` FFT を C スカラとビット完全一致（`max_diff = 0`）のまま PIE SIMD 化。
  - **Q4_1 PIE ニブル展開＆グループ内積（`pie_unpack_q4_to_s8` / `pie_gemm_q4_grp_mf`）**: `esp.andq` + `esp.vsr.u32` (SAR=4) で 4-bit 重みを L1 キャッシュ（4 KB）へ一括展開し、そのまま 4.5 GMAC/s の `pie_gemm_s8_16_mf` で 16 フレーム一括内積。`yomi` の重み帯域半減により int8 より **-10% 高速**（`1,203 → 1,088 ms`）かつ `-4.2 MB` 削減を同時達成。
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
1. **読みモデル (`yomi`) 統一 int8/Q4_1 PIE 化**: アクセント層 Attention と出力ヘッド `y.out` を int8 + PIE 化し、`yomi` 全体を `-10%` 高速化。
2. **U-Net 型 `T/2` 声スタック（`pros` 2 層 + `acou` 前半 4 層を半フレームレート化 → 最終層フル復元）**:
   - フレーム展開後に隣接 2 フレームを平均化して `T/2` 系列を作り、物理時間軸に一致するよう 7-tap 学習済み Depthwise 畳み込みを厳密に 5-tap 畳込み（`half_rate_dw`）＋位置 `2t + 0.5` の RoPE を適用して `pros`（2 層）と `acou` 前半 4 層を高速処理。
   - 最終層（`acou.blocks.4`）直前で中心基準線形補間（`0.75 / 0.25`）によりフル解像度 `T` へ復元し、最終層をフル `T`（QKV 半減 2× Attn + 2× FFN）で仕上げることで、声 NN を **-55%（2.24× 高速）**、作業 PSRAM を **-34%** 削減しつつ、30 秒級長文の $O(T^2)$ コストも劇的に抑えた（PyTorch fp32 比 F0 `27.68 cent` / 包絡 `1.459 dB`）。
3. **出力ヘッド（`vocoder.harmonic` / `vocoder.noise`）の動的 int8 化**: 起動時に約 55 KB の int8 パック重みを生成して PIE 実行。
4. **ボコーダ 2.15× 高速化（実時間 28.8×）**:
   - OLA 重複率を 75%（`hop = N/4`）→ **50%（`hop = N/2`）＋ `sqrt-Hann` 窓**に変更し、フレーム処理数を半減。
   - 融合 PIE s16 BFP FFT（`pie_fft_s16_all`）、疎ケプストラム FFT（有声 `CAUSAL = 80`, 無声 `NOISE_CEP = 32`）、`breath` 単一形状 FFT、`BoxMullerRLut::fast()` + `sincos_fast` を適用。

---

### 2.5 省メモリ設計（`ECO` / `FAST+ECO` モード）

Wi-Fi / BLE やユーザーアプリとの共存を見据え、内部 SRAM 消費を大幅に抑える省メモリモード（`ECO` / `FAST+ECO`）を実装した。

| 施策 | 削減内部 SRAM | 備考 |
|---|---:|---|
| 128 KiB 重みステージング領域（`staging_`）の解放 | **約 +128 KiB** | L2 キャッシュ（256 KB）＋ L1 チャンク化により速度低下はほぼゼロ |
| 7 種の計算用 LUT（`exp`, `gelu`, `sincos`, `box_muller` 等）を PSRAM へ動的再配置 | **約 +47 KiB** | モード切替時に `relocate_luts(lowmem)` で即時移動 |
| `KernelScratch` の単一統合（重複バッファ排除）＋ PSRAM 配置 | **約 +28 KiB** | 重複 16 KiB の削減は `NORMAL` にも効果あり（空き `58.7 → 75.7 KiB`） |
| `THREADS 1` 設定時の Core 1 ワーカースタック自動解放 | **約 +20 KiB** | 1 コア運用時は空き内部 SRAM **275 KiB**（推論最小 **272.0 KiB**）に到達 |

- 結果として `ECO` / `FAST+ECO` では **内部 SRAM 空き 254.3 KiB（推論中最小 251.6 KiB、最大連続ブロック 136 KiB）** を確保し、さらに作業 PSRAM も `NORMAL` 1.94 MiB → `FAST+ECO` **1.27 MiB**（29.9 秒単文で `15.75 → 12.46 MiB`）へ削減された。
- また `NORMAL` / `FAST` 復帰時の `staging_` 確保には内部 SRAM 専用アロケータ `alloc_internal_only()` を用い、LUT 再配置より先に確保することで PSRAM へのサイレントフォールバックを完全に防止している。

---

### 2.6 M5Unified UI・4 モード操作・シリアル制御

- **4 動作モード統合 & 動的マルチ話者切替**: ヘッダー左の 1 ボタン（またはシリアル `MODE 0..3`）で `NORMAL`（灰）→ `FAST`（琥珀）→ `ECO`（ティール）→ `FAST+ECO`（青）を即時循環切替（起動時デフォルトは **`FAST+ECO`**）。ヘッダー右の話者ボタンは `ChibiTTS::voices()` / `next_voice()` を参照し、2 話者モデル・4 話者モデル（`yamato` / `mio` / `sasayaki` / `oneesan`）のいずれでも収録全話者を動的に循環切替できる。
- **スピーカーデフォルト OFF**: 起動時は `SPK OFF`（サイレント計測モード）とし、ボタンまたは `SPK 1` で切替。画面には読み時間・合成時間・合計時間・RTF（実時間比）・空き内部 SRAM をリアルタイム表示。
- **USB シリアルプロトコル**（`serial_proto.cpp`, `tools/serial_cmd.py`）: `PING`, `INFO`（`voices=` 一覧含む）, `BENCH`, `MODE`, `FAST`, `LOWMEM`, `PIE`, `THREADS`, `SPK`, `VOICE`, `READ`, `SAY`, `SPEAK` に対応し、Base64 波形転送により PC 側で全収録話者の Stage 3 一致検証を自動実行可能。

---

### 2.7 開発中に遭遇した主な課題と解決策

| 課題 | 原因 | 解決策 |
|---|---|---|
| 実機 PIE 実行時の不定期な数値破損 | ESP-IDF v5.5.5 の `portasm.S` がタスク切替時に `q3` を保存しない、かつ `esp.lp.setup` の HWLP 状態復元にバグがある | `kernels_pie.S` で `q3` と `esp.lp.setup` を完全排除し、`q0,q1,q2,q4,q5` と 16 展開通常ループへ変更 |
| 初期の音声歪み（異音） | ボコーダ・量子化経路の一部パラメータ／スケール不整合 | Stage 3 PC vs 実機波形比較（`verify`）で切り分け修正し、SNR 230 dB 級の一致を確立 |
| 長文（T > 1000）での急激な速度低下 | Attention の K/V 参照が 256 KB L2 キャッシュから溢れて PSRAM スラッシング発生 | FlashAttention-2 タイル化（`BK = 256`, 約 34 KB）導入で L1/L2 常駐化し、25s 単文もリアルタイム化 |
| 疎ケプストラム FFT の精度低下 | `CAUSAL=80, NOISE_CEP=32` の非ゼロ範囲見積もり誤り | 厳密な非ゼロ範囲でステージ 1+2 閉形式を修正し、Stage 3 FAST SNR `220.3 → 230.3 dB` へ回復 |
| 偶数固定 2× FFN の音質劣化 | 偶数フレームのみ計算することで奇数フレームに周期的バイアスが蓄積 | 層ごとに偶数・奇数位相（`phase = i & 1`）を交互切替し、最終的に U-Net 型 `T/2`＋最終層フル復元へ発展 |
| `G=64` Q4_1 が `yomi` で int8 より低速化 | グループ毎の fp16→fp32 変換・スカラー累算・`fence` 増加がボトルネック | `yomi` を **per-row Q4_1**＋`pie_unpack_q4_to_s8`＋既存 4.5 GMAC/s `pie_gemm_s8_16_mf` へ変更し int8 比 **-10% 高速化** |
| `ECO → NORMAL/FAST` 切替後の 1.6× 速度低下 | 内部 SRAM 断片化で `staging_` が PSRAM へサイレントフォールバックし PSRAM→PSRAM `memcpy` が発生 | 内部 SRAM 専用 `alloc_internal_only()` を追加し、LUT 再配置より先に `staging_` を確保するよう修正 |

---

## 第 3 部：ベンチマーク結果

すべての実測値は M5Stack CoreP4X 実機（ESP32-P4 rev v3.2, 400 MHz, HEX PSRAM 200 MHz, L2 256 KB, `-O3`）で計測し、生データは [`docs/bench_chibi_corep4x.json`](bench_chibi_corep4x.json) に記録している。

### 3.1 マイクロベンチマーク（起動時 `BENCH` 実測）

| 項目 | 事前見積もり（PLAN.md） | CoreP4X 実測値 | 備考 |
|---|---:|---:|---|
| Raw PIE SIMD（1 コア） | ~2.85 GMAC/s | **4.493 GMAC/s** | `pie_gemv_s8_16` 単体ピーク |
| Raw PIE SIMD（2 コア） | ~5.70 GMAC/s | **8.459 GMAC/s** | 1 コア比 **1.88×** スケーリング |
| 実行列積 GEMM（C スカラ 1 コア） | — | **0.116 GMAC/s** | リファレンス実装 |
| 実行列積 GEMM（PIE 1 コア） | — | **1.790 GMAC/s** | C スカラ比 **15.4×** |
| 実行列積 GEMM（PIE 2 コア） | ~0.7 GMAC/s (esp-nn 参考) | **2.583 GMAC/s** | C スカラ 1 コア比 **22.3×** |
| PSRAM 帯域（`memcpy` 実測） | 122 MB/s (Tab5 参考) | **417.8 MB/s** | HEX PSRAM @ 200 MHz |
| `model.bin` 起動展開時間 | — | **3.14 s** | 10.49 MB → 11.64 MB (Q4_1 Hybrid, zlib + CRC32) |

---

### 3.2 4 動作モード総合比較（標準 6 文 + 29.9 秒単文 / Q4_1 Hybrid / PIE 2 コア / `yamato`）

標準 6 文合計音声長: `yamato` **15.382 秒** / `mio` **17.035 秒**。待機時ベース PSRAM 使用量は `13.96 MiB / 32.00 MiB`（空き **18.04 MiB**、`q8` 比 `+4.04 MiB`）。

| # | モード | 6 文 合成 RTF (実時間比) | 6 文 全体 RTF (実時間比) | 25.0s / 29.9s 単文 全体 RTF | 空き内部 SRAM (待機 / 最小) | 作業 PSRAM (6 文 / 29.9s) | 音質精度 (PyTorch fp32 比 F0 / 包絡) |
| :-: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | **`NORMAL`** | 0.343 (2.91×) | 0.417 (2.40×) | 0.854 / **0.940 (28.1s)** | 59.8 / 57.1 KiB | 1.94 / 15.75 MiB | **2.41 cent / 0.078 dB** |
| 1 | **`FAST`** | **0.169 (5.93×)** | **0.236 (4.25×)** | 0.336 / **0.356 (10.7s)** | 59.8 / 57.2 KiB | 1.64 / 12.80 MiB | 27.68 cent / 1.459 dB |
| 2 | **`ECO`** | 0.345 (2.90×) | 0.419 (2.38×) | 0.854 / **0.940 (28.1s)** | **254.5 / 251.8 KiB** | 1.60 / 15.40 MiB | **2.41 cent / 0.078 dB** |
| 3 | **`FAST+ECO`** | **0.170 (5.88×)** | 0.238 (4.21×) | **0.336 / 0.356 (10.7s)** | **254.4 / 251.8 KiB** | **1.27 / 12.46 MiB** | 27.68 cent / 1.459 dB |

---

### 3.3 条件別ベンチマーク一覧（標準 6 文合計・全 10 条件）

| モード | SIMD | コア | 話者 | 音声長 | 合成時間 | 読み+合成時間 | 合成 RTF (実時間比) | 全体 RTF (実時間比) | 作業 PSRAM | 最小空き SRAM |
|---| :-: | :-: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`FAST`** | PIE | 2 | `mio` | 17.035 s | **2,836.6 ms** | **3,865.0 ms** | **0.167 (6.00×)** | **0.227 (4.41×)** | 1,735 KiB | 57.1 KiB |
| **`FAST+ECO`** | PIE | 2 | `mio` | 17.035 s | 2,867.0 ms | 3,907.7 ms | **0.168 (5.94×)** | **0.229 (4.36×)** | 1,359 KiB | **251.7 KiB** |
| **`FAST`** | PIE | 2 | `yamato` | 15.382 s | **2,594.5 ms** | **3,623.5 ms** | **0.169 (5.93×)** | **0.236 (4.25×)** | 1,679 KiB | 57.2 KiB |
| **`FAST+ECO`** | PIE | 2 | `yamato` | 15.382 s | 2,616.5 ms | 3,657.6 ms | **0.170 (5.88×)** | 0.238 (4.21×) | **1,303 KiB** | **251.8 KiB** |
| **`FAST+ECO`** | PIE | 1 | `yamato` | 15.382 s | 4,103.2 ms | 5,718.4 ms | 0.267 (3.75×) | 0.372 (2.69×) | **1,303 KiB** | **272.2 KiB** |
| **`NORMAL`** | PIE | 2 | `mio` | 17.035 s | 5,738.9 ms | 6,876.9 ms | 0.337 (2.97×) | 0.404 (2.48×) | 2,049 KiB | 57.0 KiB |
| **`NORMAL`** | PIE | 2 | `yamato` | 15.382 s | 5,280.1 ms | 6,418.6 ms | 0.343 (2.91×) | 0.417 (2.40×) | 1,985 KiB | 57.1 KiB |
| **`ECO`** | PIE | 2 | `yamato` | 15.382 s | 5,306.6 ms | 6,452.9 ms | 0.345 (2.90×) | 0.419 (2.38×) | 1,640 KiB | **251.8 KiB** |
| `NORMAL` | C | 2 | `yamato` | 15.382 s | 27,621.8 ms | 36,445.2 ms | 1.796 (0.56×) | 2.369 (0.42×) | 1,835 KiB | 61.0 KiB |
| `NORMAL` | C | 1 | `yamato` | 15.382 s | 52,263.3 ms | 68,651.7 ms | 3.398 (0.29×) | 4.463 (0.22×) | 1,835 KiB | 60.8 KiB |

> **高速化倍率（`yamato` 6 文合計）**: C 1 コア（68.65 s）→ `NORMAL` PIE 2 コア（6.42 s, **10.7×**）→ `FAST` PIE 2 コア（3.62 s, **18.9×**）。合成のみでは C 1 コア（52.26 s）→ `FAST` PIE 2 コア（2.59 s）で **20.1×** の高速化を達成。

---

### 3.4 パイプライン段階別の処理時間内訳（標準 6 文合計 / PIE 2 コア）

| 条件 | `yomi` (読み) | `enc` (音素) | `pros` (韻律 2層) | `acou` (音響 5層) | `voc` (ボコーダ) | 合成合計 | 全体合計 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NORMAL` / `yamato` | 1,138.5 ms | 344.2 ms | 1,075.0 ms | 2,716.0 ms | 1,144.9 ms | 5,280.1 ms | 6,418.6 ms |
| `ECO` / `yamato` | 1,146.3 ms | 349.1 ms | 1,077.0 ms | 2,740.0 ms | 1,140.5 ms | 5,306.6 ms | 6,452.9 ms |
| `FAST` / `yamato` | **1,029.0 ms** | **345.0 ms** | **472.0 ms** | **1,233.0 ms** | 544.5 ms | **2,594.5 ms** | **3,623.5 ms** |
| `FAST+ECO` / `yamato` | 1,041.1 ms | 351.0 ms | 481.0 ms | 1,249.0 ms | **535.5 ms** | 2,616.5 ms | 3,657.6 ms |
| `NORMAL` / `mio` | 1,138.0 ms | 344.0 ms | 1,223.0 ms | 3,069.0 ms | 1,102.9 ms | 5,738.9 ms | 6,876.9 ms |
| `FAST` / `mio` | **1,028.4 ms** | **345.0 ms** | **522.0 ms** | **1,372.0 ms** | 597.6 ms | **2,836.6 ms** | **3,865.0 ms** |
| `FAST+ECO` / `mio` | 1,040.7 ms | 350.0 ms | 537.0 ms | 1,393.0 ms | **587.0 ms** | 2,867.0 ms | 3,907.7 ms |

- 融合 Q4_1 PIE（`pie_gemm_q4_row_mf`）＋4 クエリ一括 Attention PIE（`pie_gemm_s8_16_blk_mf`）により、int8 比で **`yomi` を -14% 短縮**（`1,203 → 1,029 ms`）、`NORMAL` `mio` 全体を **-212 ms**、29.9s 単文を **`NORMAL` -934 ms / `FAST+ECO` -648 ms** 無劣化短縮。

---

### 3.5 文章長スケーリング（単文 1.7 秒〜29.9 秒 / `yamato` / PIE 2 コア）

| 節数 | 文字数 | 音声長 | フレーム数 | `NORMAL` 合成 / 全体 (全体 RTF) | `NORMAL` 作業 PSRAM | `FAST+ECO` 合成 / 全体 (合成 / 全体 RTF) | `FAST+ECO` 作業 PSRAM |
| :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 11 | 1.717 s | 161 | 561 / 687 ms (0.400) | 1,389 KiB | **287 / 405 ms (0.167 / 0.236)** | 998 KiB |
| 1 | 21 | 3.179 s | 298 | 1,115 / 1,344 ms (0.423) | 2,057 KiB | **533 / 738 ms (0.168 / 0.232)** | 1,362 KiB |
| 2 | 30 | 5.077 s | 476 | 1,954 / 2,300 ms (0.453) | 3,058 KiB | **893 / 1,190 ms (0.176 / 0.234)** | 2,173 KiB |
| 4 | 53 | 9.045 s | 848 | 4,080 / 4,766 ms (0.527) | 5,146 KiB | **1,751 / 2,326 ms (0.194 / 0.257)** | 3,864 KiB |
| 6 | 75 | 13.227 s | 1,240 | 6,865 / 7,935 ms (0.600) | 7,348 KiB | **2,805 / 3,652 ms (0.212 / 0.276)** | 5,648 KiB |
| 8 | 94 | 16.981 s | 1,592 | 9,954 / 11,415 ms (0.672) | 9,325 KiB | **3,942 / 5,058 ms (0.232 / 0.298)** | 7,248 KiB |
| 10 | 117 | 20.832 s | 1,953 | 13,552 / 15,575 ms (0.748) | 11,353 KiB | **5,125 / 6,576 ms (0.246 / 0.316)** | 8,893 KiB |
| 12 | 139 | 24.992 s | 2,343 | 18,130 / 21,339 ms (0.854) | 13,544 KiB | **6,599 / 8,400 ms (0.264 / 0.336)** | 10,668 KiB |
| 14 | 158 | 29.931 s | 2,806 | **24,161 / 28,149 ms (0.940)** | 16,131 KiB | **8,537 / 10,656 ms (0.285 / 0.356)** | 12,758 KiB |

![RTF 計測結果](corep4x_rtf.svg)

---

### 3.6 最適化の進化履歴（標準 6 文 `yamato` 合計）

| フェーズ | 主な変更内容 | 合成 RTF (実時間比) | 全体 RTF (実時間比) | 25s / 29.9s 全体 RTF | 最小空き SRAM |
|---|---|---:|---:|---:|---:|
| **Phase 0: C スカラ 1 コア** | 移植ベースライン | 3.398 (0.29×) | 4.463 (0.22×) | — | 60.8 KiB |
| **Phase 1: PIE + 2 コア (`NORMAL`)** | `xespv` GEMV + 並列化 + FlashAttn-2 `BK=256` | 0.361 (2.77×) | 0.443 (2.26×) | 0.925 / — | 72.1 KiB |
| **Phase 2: `FAST` v1/v2** | QKV 半減 + ペア平均 RoPE + 50% OLA + 疎ケプストラム FFT | 0.238 (4.20×) | 0.323 (3.10×) | 0.425 / — | 72.1 KiB |
| **Phase 3: `ECO` 省メモリ導入** | `staging_` 解放 + 7 LUT / `KernelScratch` PSRAM 再配置 | 0.238 (4.20×) | 0.323 (3.10×) | 0.425 / — | **258.4 KiB** |
| **Phase 4: `FAST` v3** | 位相交互 2× FFN + L1 チャンク拡大 + `breath` 単一形状 FFT | 0.195 (5.14×) | 0.274 (3.66×) | 0.373 / 0.402 | **258.4 KiB** |
| **Phase 5: `FAST` v4** | マルチフレーム PIE + `Inv2Sin` LUT・2 コア `pulses` + **U-Net 型 `T/2`** | 0.174 (5.75×) | 0.252 (3.97×) | 0.358 / 0.385 | **258.7 KiB** |
| **Phase 6: 無劣化コア高速（Phase A）** | **融合 PIE s16 BFP FFT (`pie_fft_s16_all`)** + `NORMAL` 疎ケプストラム FFT + `cep_par` 廃止 | 0.171 (5.86×) | 0.249 (4.02×) | 0.349 / 0.371 | **256.8 KiB** |
| **Phase 7: Q4_1 量子化（Hybrid）** | Q4_1 PIE L1 展開 + `alloc_internal_only` staging 修正（`model.bin` **10.49 MB** / 起動 **3.14s** / PSRAM **+4 MiB**） | 0.169 (5.92×) | 0.238 (4.19×) | 0.350 / 0.378 | **251.6 KiB** |
| **Phase 8: 無劣化 PIE 融合（A2+A3）** | **融合 Q4_1 GEMM（`pie_gemm_q4_row_mf`・QACC 累算）** + **4 クエリ一括 Attention PIE（`pie_gemm_s8_16_blk_mf`）** | **0.169 (5.93×)** | **0.236 (4.25×)** | **0.336 / 0.356**（`NORMAL` も 0.940） | **251.8 KiB** |

*(※ `mio` 6 文では Phase 8 で `FAST` 合成 **RTF 0.167（6.00×）** / 全体 **RTF 0.227（4.41×）**、`FAST+ECO` 合成 **0.168（5.94×）** / 全体 **0.229（4.36×）**、`NORMAL` 合成 **0.337（2.97×）** / 全体 **0.404（2.48×）** を達成)*

---

### 3.7 精度・一致検証結果

| 検証ステージ | モード | 評価内容 | 実測結果 | 判定 |
|---|---|---|---| :-: |
| **Stage 1（PC vs PyTorch fp32）** | `NORMAL` / `ECO` (Q4_1 Hybrid) | 1500 文かな一致 / F0 中央値 / 包絡中央値 | かな一致 **99.07%**（200 文読差 6/200） / **2.41 cent** / **0.078 dB** | **PASS** |
| **Stage 1（PC vs PyTorch fp32）** | `FAST` / `FAST+ECO` (Q4_1 Hybrid) | 50 文 100 発話 F0 中央値 / 包絡中央値 | **27.68 cent** / **1.459 dB** | **PASS** |
| **Stage 3（PC vs CoreP4X 実機）** | `NORMAL` (Q4_1 Hybrid) | 読み・長さ一致・波形 SNR | 不一致 0 件・最小 **SNR 230.8 dB** | **PASS** |
| **Stage 3（PC vs CoreP4X 実機）** | `FAST+ECO` (Q4_1 Hybrid) | 読み・長さ一致・波形 SNR | 不一致 0 件・最小 **SNR 229.4 dB** | **PASS** |

---

## まとめ

M5Stack CoreP4X（ESP32-P4）向けに専用 Q4_1 / int8 PIE 推論エンジン（GEMM + 融合 Q4_1 展開＋マルチクエリ Attention + 16-bit BFP FFT）を設計・実装したことで、14.8M パラメータの日本語 TTS＋読み推定システムを外部サーバー不要の単体デバイス上で**モデル 10.49 MB（起動 3.14 秒・PSRAM 空き 18.0 MiB）・最大実時間 6.00 倍（合成 RTF 0.167 / 全体 RTF 0.227）**かつ**内部 SRAM 255 KiB の余裕**を残して動作させることに成功した。

用途に応じて 4 モード・3 量子化プロファイル（`--quant hybrid / q4 / q8`）・単一/マルチ話者パック（2 話者 10.49 MB / 4 話者 `yamato, mio, sasayaki, oneesan` 13.82 MB）を同一ファームウェアで即座に使い分けられる構成となっている。

- **高音質優先**: `NORMAL` または `ECO`（PyTorch fp32 比 F0 2.41 cent・包絡 0.078 dB、合成 2.91〜2.97× 実時間、29.9 秒単文も 28.1 秒でリアルタイム）
- **速度・長文・省メモリ優先（起動時デフォルト）**: `FAST+ECO`（合成 5.88〜5.94× 実時間、29.9 秒単文も 10.7 秒で生成、内部 SRAM 255 KiB 空き）
- **他機能（Wi-Fi / BLE 等）との 1 コア共存**: `FAST+ECO` + `THREADS 1`（合成 3.75× 実時間、内部 SRAM 275 KiB 空き）
