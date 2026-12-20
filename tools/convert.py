# Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
# Author: @nnn112358 (https://github.com/nnn112358)
# SPDX-License-Identifier: Apache-2.0
"""公式の fp32 重み (safetensors) → CoreP4X / ホスト共用 model.bin（Q4_1 / int8、16 列パック、zlib 圧縮）。

  uv run --no-project --with numpy python3 tools/convert.py \
      --weights /path/to/chibi-weights --quant hybrid --out model.bin

フォーマット:
  外側コンテナ (32B):
    magic="CHB1" (4B), flags (4B: 1=zlib), uncompressed_size (4B), compressed_size (4B),
    payload_crc32 (4B), reserved[3] (12B)
    + zlib 圧縮ペイロード

  内側ペイロード (先頭 16B アライン):
    Header (64B):
      magic="CHIB" (4B), version=1 (4B), num_tensors (4B), toc_offset (4B),
      config_offset (4B), config_size (4B), words_offset (4B), words_size (4B),
      total_size (4B), reserved[7] (28B)
    Tensor TOC (num_tensors × 96B):
      name[64], dtype (0=F32, 1=Q8_PACKED, 2=Q8_ROW, 3=Q8_BLK32, 4=Q4_PACKED),
      rows, cols, rows_pad, cols_pad, data_offset, scale_offset, reserved (= Q4 group_size)
    Data (各エントリ 16B アライン):
      - F32: float32[rows * cols]
      - Q8_PACKED: int8[rows_pad/16, cols_pad, 16] + scale float32[rows_pad]
      - Q8_BLK32:  int8[rows, cols] + scale float32[rows, cols/32]
      - Q4_PACKED:
          per-row (reserved == cols_pad): uint8[rows_pad/16, cols_pad/2, 16] + fp32[2, rows_pad]
          group   (reserved == 32 or 64): uint8[rows_pad/16, cols_pad/G, G/2, 16] + fp16[rows_pad/16, cols_pad/G, 2, 16]
    config.tsv, words.tsv
"""
import argparse
import json
import struct
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

DTYPE_F32 = 0
DTYPE_Q8_PACKED = 1
DTYPE_Q8_ROW = 2
DTYPE_Q8_BLK32 = 3
DTYPE_Q4_PACKED = 4

# Q8_BLK32 (32 要素ごと倍率の埋め込みテーブル: ルックアップのみで高速かつ高精度)
Q8_ROW_TENSORS = {
    "t.tokens.weight",
    "y.embed.0.weight",
    "y.pos.weight",
    "y.accent.pos.weight",
    "y.accent.embed.weight",
}

# 小さな出力ヘッド・小さな埋め込み・畳み込みは fp32 のまま保持する
F32_2D_TENSORS = {
    "t.stress.weight",
    "t.voices.weight",
    "t.frame_voices.weight",
    "t.frame_position.weight",
    "t.prosody_projection.weight",
    "t.prosody_head.weight",
    "t.duration.out.weight",
    "t.vocoder.harmonic.weight",
    "t.vocoder.noise.weight",
    "y.embed.1.weight",
    "y.out.weight",
    "y.accent.fall.weight",
    "y.accent.boundary.weight",
    "y.accent.long.weight",
}


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    data = path.read_bytes()
    header_len, = struct.unpack_from("<Q", data, 0)
    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    base = 8 + header_len
    out = {}
    dtype_map = {"F32": np.float32, "F16": np.float16, "BF16": None}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dt = dtype_map.get(info["dtype"])
        if dt is None:
            raise ValueError(f"{path}: unsupported dtype {info['dtype']} for {name}")
        start, end = info["data_offsets"]
        arr = np.frombuffer(data, dtype=dt, offset=base + start, count=(end - start) // np.dtype(dt).itemsize)
        out[name] = np.array(arr.reshape(info["shape"]), dtype=np.float32)
    return out


def align16(n: int) -> int:
    return (n + 15) & ~15


def quantize_per_row(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2D float32 [N, K] → (int8 [N, K], float32 scale [N])"""
    assert w.ndim == 2
    max_abs = np.max(np.abs(w), axis=1)
    scale = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale


def pack_q8(q: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int]:
    """[N, K] → packed [N_pad/16, K_pad, 16], scale [N_pad]"""
    n, k = q.shape
    n_pad, k_pad = align16(n), align16(k)
    qp = np.zeros((n_pad, k_pad), dtype=np.int8)
    qp[:n, :k] = q
    packed = np.ascontiguousarray(qp.reshape(n_pad // 16, 16, k_pad).transpose(0, 2, 1))
    sp = np.zeros(n_pad, dtype=np.float32)
    sp[:n] = scale
    return packed, sp, n_pad, k_pad


def pack_q4_1(w: np.ndarray, group_size: int = 0) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """2D float32 [N, K] → Q4_1 packed uint8 + scale/min
    - group_size == 0 (per-row): group_size = K_pad, scale/min は float32[2, N_pad] (scale, min)
    - group_size in (32, 64):    scale/min は uint16(fp16)[N_pad/16, K_pad/G, 2, 16]
    """
    assert w.ndim == 2 and group_size in (0, 32, 64)
    n, k = w.shape
    n_pad = align16(n)
    if group_size == 0:
        k_pad = align16(k)
        eff_g = k_pad
        wp = np.zeros((n_pad, k_pad), dtype=np.float32)
        wp[:n, :k] = w
        mn = np.min(wp, axis=1)
        mx = np.max(wp, axis=1)
        mn[n:] = 0.0
        mx[n:] = 0.0
        sc = np.where(mx > mn, (mx - mn) / 15.0, 0.0).astype(np.float32)
        mn = mn.astype(np.float32)
        safe_sc = np.where(sc > 0.0, sc, 1.0)
        q = np.where(
            sc[:, None] > 0.0,
            np.clip(np.rint((wp - mn[:, None]) / safe_sc[:, None]), 0, 15),
            0,
        ).astype(np.uint8)
        q4 = q.reshape(n_pad // 16, 16, k_pad // 2, 2)
        packed = np.ascontiguousarray((q4[..., 0] | (q4[..., 1] << 4)).transpose(0, 2, 1))
        sm = np.ascontiguousarray(np.concatenate([sc, mn])).astype(np.float32)
        return packed, sm, n_pad, k_pad, eff_g

    k_pad = ((k + group_size - 1) // group_size) * group_size
    n_groups = k_pad // group_size
    wp = np.zeros((n_pad, k_pad), dtype=np.float32)
    wp[:n, :k] = w

    wb = wp.reshape(n_pad, n_groups, group_size)
    mn = np.min(wb, axis=2)
    mx = np.max(wb, axis=2)
    mn_f16 = mn.astype(np.float16)
    sc_f16 = np.where(mx > mn, (mx - mn) / 15.0, 0.0).astype(np.float16)

    mn_f32 = mn_f16.astype(np.float32)
    sc_f32 = sc_f16.astype(np.float32)
    safe_sc = np.where(sc_f32 > 0.0, sc_f32, 1.0)
    q = np.where(
        sc_f32[..., None] > 0.0,
        np.clip(np.rint((wb - mn_f32[..., None]) / safe_sc[..., None]), 0, 15),
        0,
    ).astype(np.uint8)

    q5 = q.reshape(n_pad // 16, 16, n_groups, group_size // 2, 2)
    packed = np.ascontiguousarray((q5[..., 0] | (q5[..., 1] << 4)).transpose(0, 2, 3, 1))

    sc_blk = sc_f16.reshape(n_pad // 16, 16, n_groups).transpose(0, 2, 1)
    mn_blk = mn_f16.reshape(n_pad // 16, 16, n_groups).transpose(0, 2, 1)
    sm = np.ascontiguousarray(np.stack([sc_blk, mn_blk], axis=2)).view(np.uint16)
    return packed, sm, n_pad, k_pad, group_size


def make_config_tsv(tts_cfg: dict, yomi_cfg: dict) -> bytes:
    keep_tts = (
        "sample_rate", "hop", "f0_min", "f0_max", "synth_fft", "synth_hop",
        "noise_fft", "noise_hop", "cep_causal", "cep_anti", "noise_cep",
        "harmonic_limit", "phase_noise", "phase_noise_start", "phase_noise_full",
        "phase_noise_smooth", "max_tokens", "max_frames", "pitch_reference_hz", "voices",
    )
    keep_yomi = ("chars", "tokens", "moras", "boundaries", "max_chars", "accent_max_moras")
    items = [(k, tts_cfg[k]) for k in keep_tts]
    items.append(("symbols", tts_cfg["input"]["symbols"]))
    items.extend((k, yomi_cfg[k]) for k in keep_yomi)
    lines = []
    for k, v in items:
        vals = [str(x) for x in (v if isinstance(v, list) else [v])]
        assert not any(set(x) & set("\t\n\r") for x in vals), k
        lines.append("\t".join([k, *vals]))
    return ("\n".join(lines) + "\n").encode("utf-8")


def build_model_bin(weights_dir: Path, out_path: Path, compress_level: int = 9, quant_mode: str = "q8"):
    tts_w = read_safetensors(weights_dir / "tts/model.safetensors")
    yomi_w = read_safetensors(weights_dir / "yomi/model.safetensors")
    tts_cfg = json.loads((weights_dir / "tts/config.json").read_text(encoding="utf-8"))
    yomi_cfg = json.loads((weights_dir / "yomi/config.json").read_text(encoding="utf-8"))
    words_bytes = (weights_dir / "yomi/words.tsv").read_bytes().replace(b"\r\n", b"\n")
    config_bytes = make_config_tsv(tts_cfg, yomi_cfg)

    # slot.weight [6, 256] を expand.bias [1536] に足し込む
    yomi_w["expand.bias"] = yomi_w["expand.bias"] + yomi_w.pop("slot.weight").reshape(-1)

    entries = []  # (name, dtype, rows, cols, rows_pad, cols_pad, data_bytes, scale_bytes, reserved)

    def q4_group_for(full_name: str) -> int | None:
        if quant_mode == "q8":
            return None
        if full_name.startswith("y."):
            return 0   # yomi: per-row Q4_1 (4.0 bit/param, 99.1% かな一致, int8 超えの高速性!)
        if quant_mode == "q4" and full_name.startswith("t."):
            return 32  # tts: G=32 Q4_1 (5.0 bit/param, chibi-runtime int4 相当)
        return None

    def add_tensor(full_name: str, arr: np.ndarray):
        assert len(full_name.encode("utf-8")) < 64, f"name too long: {full_name}"
        if full_name.endswith("depthwise.weight"):
            # [C, 1, K] -> [C, K] F32
            w = np.ascontiguousarray(arr.reshape(arr.shape[0], arr.shape[-1]), dtype=np.float32)
            entries.append((full_name, DTYPE_F32, w.shape[0], w.shape[1], w.shape[0], w.shape[1], w.tobytes(), b"", 0))
            return
        if full_name in ("t.duration.conv1.weight", "t.duration.conv2.weight"):
            # [out_ch, in_ch, 3] -> [out_ch, 3 * in_ch] (tap-major: [x[t-1], x[t], x[t+1]])
            w = np.ascontiguousarray(arr.transpose(0, 2, 1).reshape(arr.shape[0], -1), dtype=np.float32)
            g = q4_group_for(full_name)
            if g is not None:
                packed, sm, npad, kpad, eff_g = pack_q4_1(w, g)
                entries.append((full_name, DTYPE_Q4_PACKED, w.shape[0], w.shape[1], npad, kpad, packed.tobytes(), sm.tobytes(), eff_g))
            else:
                q, s = quantize_per_row(w)
                packed, sp, npad, kpad = pack_q8(q, s)
                entries.append((full_name, DTYPE_Q8_PACKED, w.shape[0], w.shape[1], npad, kpad, packed.tobytes(), sp.tobytes(), 0))
            return
        if arr.ndim == 1:
            w = np.ascontiguousarray(arr, dtype=np.float32)
            entries.append((full_name, DTYPE_F32, w.shape[0], 1, w.shape[0], 1, w.tobytes(), b"", 0))
            return
        assert arr.ndim == 2, f"unexpected shape {arr.shape} for {full_name}"
        if full_name in F32_2D_TENSORS:
            w = np.ascontiguousarray(arr, dtype=np.float32)
            entries.append((full_name, DTYPE_F32, w.shape[0], w.shape[1], w.shape[0], w.shape[1], w.tobytes(), b"", 0))
        elif full_name in Q8_ROW_TENSORS:
            assert arr.shape[1] % 32 == 0, f"expected cols%32==0 for {full_name}: {arr.shape}"
            w32 = arr.reshape(arr.shape[0], arr.shape[1] // 32, 32)
            max_abs = np.max(np.abs(w32), axis=2)
            s = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
            q = np.clip(np.rint(w32 / s[..., None]), -127, 127).astype(np.int8).reshape(arr.shape)
            entries.append((full_name, DTYPE_Q8_BLK32, arr.shape[0], arr.shape[1], arr.shape[0], arr.shape[1], q.tobytes(), s.tobytes(), 0))
        else:
            g = q4_group_for(full_name)
            if g is not None:
                packed, sm, npad, kpad, eff_g = pack_q4_1(arr, g)
                entries.append((full_name, DTYPE_Q4_PACKED, arr.shape[0], arr.shape[1], npad, kpad, packed.tobytes(), sm.tobytes(), eff_g))
            else:
                q, s = quantize_per_row(arr)
                packed, sp, npad, kpad = pack_q8(q, s)
                entries.append((full_name, DTYPE_Q8_PACKED, arr.shape[0], arr.shape[1], npad, kpad, packed.tobytes(), sp.tobytes(), 0))

    for name in sorted(tts_w):
        add_tensor("t." + name, tts_w[name])
    for name in sorted(yomi_w):
        add_tensor("y." + name, yomi_w[name])

    # レイアウト計算
    header_size = 64
    toc_entry_size = 96
    toc_offset = header_size
    cur = align16(toc_offset + len(entries) * toc_entry_size)

    toc_records = []
    data_chunks = []
    stats = {DTYPE_F32: 0, DTYPE_Q8_PACKED: 0, DTYPE_Q8_ROW: 0, DTYPE_Q8_BLK32: 0, DTYPE_Q4_PACKED: 0}
    scale_total = 0

    for name, dtype, rows, cols, rpad, cpad, dbytes, sbytes, reserved in entries:
        cur = align16(cur)
        data_offset = cur
        data_chunks.append((data_offset, dbytes))
        cur += len(dbytes)
        stats[dtype] += len(dbytes)
        scale_offset = 0
        if sbytes:
            cur = align16(cur)
            scale_offset = cur
            data_chunks.append((scale_offset, sbytes))
            cur += len(sbytes)
            scale_total += len(sbytes)
        toc_records.append((name, dtype, rows, cols, rpad, cpad, data_offset, scale_offset, reserved))

    cur = align16(cur)
    config_offset = cur
    data_chunks.append((config_offset, config_bytes))
    cur += len(config_bytes)

    cur = align16(cur)
    words_offset = cur
    data_chunks.append((words_offset, words_bytes))
    cur += len(words_bytes)

    total_size = align16(cur)
    payload = bytearray(total_size)

    struct.pack_into(
        "<9I28x", payload, 0,
        0x42494843, 1, len(entries), toc_offset,
        config_offset, len(config_bytes),
        words_offset, len(words_bytes),
        total_size,
    )
    for i, (name, dtype, rows, cols, rpad, cpad, doff, soff, resv) in enumerate(toc_records):
        name_b = name.encode("utf-8")
        name_padded = name_b + b"\0" * (64 - len(name_b))
        struct.pack_into("<64s8I", payload, toc_offset + i * toc_entry_size, name_padded, dtype, rows, cols, rpad, cpad, doff, soff, resv)
    for off, chunk in data_chunks:
        payload[off : off + len(chunk)] = chunk

    payload_bytes = bytes(payload)
    crc = zlib.crc32(payload_bytes) & 0xFFFFFFFF
    compressed = zlib.compress(payload_bytes, level=compress_level) if compress_level > 0 else payload_bytes
    flags = 1 if compress_level > 0 else 0

    outer_header = struct.pack(
        "<5I12x",
        0x31424843, flags, len(payload_bytes), len(compressed), crc,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(outer_header + compressed)

    print(f"量子化モード: {quant_mode} / テンソル数: {len(entries)}")
    print(f"  Q8_PACKED: {stats[DTYPE_Q8_PACKED] / 1e6:.2f} MB")
    print(f"  Q4_PACKED: {stats[DTYPE_Q4_PACKED] / 1e6:.2f} MB")
    print(f"  Q8_BLK32:  {stats[DTYPE_Q8_BLK32] / 1e6:.2f} MB")
    print(f"  F32:       {stats[DTYPE_F32] / 1e6:.2f} MB")
    print(f"  scales:    {scale_total / 1e6:.2f} MB")
    print(f"  config+words: {(len(config_bytes) + len(words_bytes)) / 1e6:.2f} MB")
    print(f"展開後合計: {len(payload_bytes) / 1e6:.2f} MB ({len(payload_bytes)} B)")
    print(f"圧縮後合計: {(len(outer_header) + len(compressed)) / 1e6:.2f} MB ({len(outer_header) + len(compressed)} B, {100.0 * len(compressed) / len(payload_bytes):.1f}%)")
    print(f"書き出し: {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=HERE.parents[4] / "repos/chibi-weights")
    p.add_argument("--out", type=Path, default=HERE.parent / "model.bin")
    p.add_argument("--level", type=int, default=9, help="zlib 圧縮レベル (0=無圧縮, 9=最大)")
    p.add_argument("--quant", choices=("q8", "hybrid", "q4"), default="hybrid",
                   help="量子化モード: hybrid=yomi per-row Q4_1 + tts Q8 (推奨), q4=全 Q4_1 (最小), q8=全 int8")
    a = p.parse_args()
    build_model_bin(a.weights, a.out, a.level, a.quant)


if __name__ == "__main__":
    main()
