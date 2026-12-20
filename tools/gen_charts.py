#!/usr/bin/env python3
# Chibi-TTS for M5Stack CoreP4X (ESP32-P4)
# Author: @nnn112358 (https://github.com/nnn112358)
# SPDX-License-Identifier: Apache-2.0
"""bench_chibi_corep4x.json からドキュメント用 SVG グラフ 2 種を生成するスクリプト。

使い方:
  python3 tools/gen_charts.py
  python3 tools/gen_charts.py --bench docs/bench_chibi_corep4x.json --out-dir docs
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent

FONT_STACK = (
    "'Noto Sans CJK JP', 'Hiragino Kaku Gothic ProN', 'Yu Gothic', "
    "'Meiryo', system-ui, -apple-system, sans-serif"
)

MODE_STYLE = {
    "FAST_ECO": ("#2563eb", "#93c5fd", "#1d4ed8"),
    "FAST":     ("#d97706", "#fcd34d", "#b45309"),
    "ECO":      ("#0d9488", "#99f6e4", "#0f766e"),
    "NORMAL":   ("#dc2626", "#fca5a5", "#b91c1c"),
}

STAGE_COLORS = {
    "yomi": "#6366f1",
    "enc":  "#64748b",
    "pros": "#f59e0b",
    "acou": "#ea580c",
    "voc":  "#10b981",
}


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def find_cond(bench: dict, mode: str, voice: str, threads: int = 2, simd: str = "PIE") -> dict:
    for row in bench["conditions_6_sentences"]:
        if (
            row["mode"] == mode
            and row["voice"] == voice
            and row["threads"] == threads
            and row["simd"] == simd
        ):
            return row
    raise KeyError(f"condition not found: {mode}/{voice}/{threads}c/{simd}")


def find_len_row(bench: dict, n_clauses: int) -> dict:
    for row in bench["length_scaling_yamato_pie2c"]:
        if row["n_clauses"] == n_clauses:
            return row
    raise KeyError(f"length row not found: n_clauses={n_clauses}")


def svg_header(w: int, h: int, extra_defs: str = "") -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        "  <defs>",
        "    <style>",
        f"      text {{ font-family: {FONT_STACK}; fill: #1e293b; }}",
        "      .title { font-size: 19.5px; font-weight: 700; fill: #0f172a; }",
        "      .subtitle { font-size: 12px; fill: #475569; }",
        "      .panel-title { font-size: 14.5px; font-weight: 700; fill: #0f172a; }",
        "      .panel-sub { font-size: 11px; fill: #64748b; }",
        "      .axis-label { font-size: 12px; font-weight: 600; fill: #334155; }",
        "      .tick { font-size: 10.8px; fill: #475569; }",
        "      .legend { font-size: 10.6px; fill: #334155; }",
        "      .val { font-size: 10.5px; font-weight: 700; }",
        "      .val-sub { font-size: 9.8px; font-weight: 600; }",
        "      .bar-label { font-size: 11px; font-weight: 600; fill: #1e293b; }",
        "      .annot { font-size: 10.8px; font-weight: 600; }",
        "      .pill { font-size: 10.8px; font-weight: 700; }",
        "      .stage-num { font-size: 11.5px; font-weight: 700; fill: #ffffff; }",
        "      .stage-name { font-size: 12.8px; font-weight: 700; fill: #0f172a; }",
        "      .badge { font-size: 10px; font-weight: 700; }",
        "      .body { font-size: 11px; fill: #334155; }",
        "      .small { font-size: 10px; fill: #475569; }",
        "      .tbl-h { font-size: 10.8px; font-weight: 700; fill: #475569; }",
        "      .tbl-k { font-size: 11px; font-weight: 600; fill: #1e293b; }",
        "      .tbl-v { font-size: 10.8px; font-weight: 700; }",
        "      .bar-in { font-size: 10px; font-weight: 700; fill: #ffffff; }",
        "      .bar-tot { font-size: 11.5px; font-weight: 700; fill: #0f172a; }",
        "      .bar-sub { font-size: 10.3px; fill: #475569; }",
        "    </style>",
        extra_defs,
        "  </defs>",
        f'  <rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="#f8fafc"/>',
    ]


def add_pill(p: list[str], x: int, y: int, w: int, text: str, bg: str, bd: str, dot: str, tc: str):
    p.append(f'  <rect x="{x}" y="{y}" width="{w}" height="26" rx="13" fill="{bg}" stroke="{bd}" stroke-width="1.2"/>')
    p.append(f'  <circle cx="{x + 13}" cy="{y + 13}" r="4.2" fill="{dot}"/>')
    p.append(f'  <text x="{x + 23}" y="{y + 17}" class="pill" style="fill:{tc};">{esc(text)}</text>')


def build_rtf_svg(bench: dict) -> str:
    W, H = 1240, 616
    p = svg_header(W, H)

    fm = find_cond(bench, "FAST", "mio", 2)
    c1 = find_cond(bench, "NORMAL", "yamato", 1, simd="C")
    c2 = find_cond(bench, "NORMAL", "yamato", 2, simd="C")
    fy = find_cond(bench, "FAST", "yamato", 2)
    speedup_voice = c1["voice_ms"] / fy["voice_ms"]
    len_max = bench["length_scaling_yamato_pie2c"][-1]

    p.append('  <text x="28" y="34" class="title">Chibi-TTS for M5Stack CoreP4X — RTF 計測結果 (Q4_1 Hybrid)</text>')
    p.append(
        '  <text x="28" y="54" class="subtitle">'
        f'ESP32-P4 (400 MHz × 2, Q4_1 + PIE GEMM/FFT, U-Net T/2)  |  '
        f'model.bin {bench["model_bin_bytes"] / 1e6:.2f} MB (起動 {bench["load_s"]:.2f} s)'
        "</text>"
    )

    # Header KPI chips
    add_pill(p, 772, 21, 142, f'合成 {fm["rtf_voice"]:.3f} ({fm["xrt_voice"]:.2f}×)', "#fffbeb", "#fcd34d", "#d97706", "#b45309")
    add_pill(p, 922, 21, 138, f'全体 {fm["rtf_total"]:.3f} ({fm["xrt_total"]:.2f}×)', "#eff6ff", "#93c5fd", "#2563eb", "#1d4ed8")
    add_pill(p, 1068, 21, 148, f'{len_max["audio_s"]:.1f}s 全モード RT < 1', "#ecfdf5", "#6ee7b7", "#059669", "#047857")

    # Panel A: Length scaling
    p.append('  <rect x="24" y="72" width="626" height="520" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    p.append('  <text x="42" y="98" class="panel-title">A. 文章長別 RTF の推移（単文・yamato・PIE 2 コア）</text>')
    p.append(
        '  <text x="42" y="116" class="panel-sub">'
        f'Q4_1 導入による PSRAM +4 MiB 確保で、1.7〜{len_max["audio_s"]:.1f} 秒の全領域で NORMAL / FAST+ECO ともに RT &lt; 1.0 を達成'
        "</text>"
    )

    ax0, ay0, ax1, ay1 = 86, 142, 626, 518
    xmax, ymax = 31.5, 1.15
    sx = lambda v: ax0 + (v / xmax) * (ax1 - ax0)
    sy = lambda v: ay1 - (v / ymax) * (ay1 - ay0)

    y_rt = sy(1.0)
    p.append(f'  <rect x="{ax0}" y="{y_rt:.1f}" width="{ax1 - ax0}" height="{ay1 - y_rt:.1f}" fill="#ecfdf5"/>')

    for yv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = sy(yv)
        if yv == 1.0:
            p.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="#10b981" stroke-width="1.6" stroke-dasharray="6,4"/>')
        elif yv == 0.0:
            p.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="#94a3b8" stroke-width="1.2"/>')
        else:
            p.append(f'  <line x1="{ax0}" y1="{yy:.1f}" x2="{ax1}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        p.append(f'  <text x="{ax0 - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{yv:.1f}</text>')

    for xv in range(0, 31, 5):
        xx = sx(xv)
        p.append(f'  <line x1="{xx:.1f}" y1="{ay0}" x2="{xx:.1f}" y2="{ay1}" stroke="#f1f5f9" stroke-width="1"/>')
        p.append(f'  <line x1="{xx:.1f}" y1="{ay1}" x2="{xx:.1f}" y2="{ay1 + 5}" stroke="#94a3b8" stroke-width="1.2"/>')
        p.append(f'  <text x="{xx:.1f}" y="{ay1 + 19}" text-anchor="middle" class="tick">{xv} s</text>')

    p.append(f'  <line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay1}" stroke="#94a3b8" stroke-width="1.2"/>')
    p.append(f'  <text x="{(ax0 + ax1)/2:.1f}" y="{ay1 + 44}" text-anchor="middle" class="axis-label">音声長（秒）</text>')
    p.append(f'  <text x="44" y="{(ay0 + ay1)/2:.1f}" text-anchor="middle" class="axis-label" transform="rotate(-90 44 {(ay0 + ay1)/2:.1f})">RTF</text>')
    p.append(f'  <text x="{ax1 - 6}" y="{y_rt - 7:.1f}" text-anchor="end" class="annot" style="fill:#059669;">RTF = 1.0（リアルタイム境界）</text>')

    lens = bench["length_scaling_yamato_pie2c"]
    norm_rows = [r for r in lens if r["normal"] is not None]

    def draw_series(rows, getter, color, width, dashed, filled):
        pts = [(sx(r["audio_s"]), sy(getter(r))) for r in rows]
        pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash = f' stroke-dasharray="{dashed}"' if dashed else ""
        p.append(f'  <polyline fill="none" stroke="{color}" stroke-width="{width}"{dash} stroke-linejoin="round" stroke-linecap="round" points="{pts_str}"/>')
        for x, y in pts:
            if filled:
                p.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="{color}" stroke="#ffffff" stroke-width="1.3"/>')
            else:
                p.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.0" fill="#ffffff" stroke="{color}" stroke-width="1.6"/>')

    draw_series(norm_rows, lambda r: r["normal"]["rtf_voice"], "#f87171", 2.0, "5,3", False)
    draw_series(norm_rows, lambda r: r["normal"]["rtf_total"], "#dc2626", 2.8, None, True)
    draw_series(lens,      lambda r: r["fast"]["rtf_voice"],   "#38bdf8", 2.0, "5,3", False)
    draw_series(lens,      lambda r: r["fast"]["rtf_total"],   "#2563eb", 2.8, None, True)

    # Data labels (zero-overlap placement)
    for idx, anchor, dx, dy in [(0, "middle", 0, -10), (3, "middle", 0, -10), (5, "middle", 0, -10), (7, "end", -6, -9), (8, "end", 4, 16)]:
        r = norm_rows[idx]
        x, y = sx(r["audio_s"]), sy(r["normal"]["rtf_total"])
        p.append(f'  <text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" class="val" style="fill:#b91c1c;">{r["normal"]["rtf_total"]:.2f}</text>')

    r0 = lens[0]
    p.append(f'  <text x="{sx(r0["audio_s"]) + 4:.1f}" y="{sy(r0["fast"]["rtf_voice"]) + 16:.1f}" text-anchor="start" class="val" style="fill:#0284c7;">{r0["fast"]["rtf_voice"]:.2f}</text>')
    for idx, anchor, dx, dy in [(3, "middle", 0, -10), (6, "middle", 0, -10), (8, "end", 4, -10)]:
        r = lens[idx]
        x, y = sx(r["audio_s"]), sy(r["fast"]["rtf_total"])
        p.append(f'  <text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" class="val" style="fill:#1d4ed8;">{r["fast"]["rtf_total"]:.2f}</text>')

    # Callout box
    p.append('  <rect x="342" y="454" width="260" height="40" rx="6" fill="#eff6ff" stroke="#bfdbfe" stroke-width="1"/>')
    p.append(
        '  <text x="352" y="471" class="annot" style="fill:#1d4ed8;">'
        f'{len_max["audio_s"]:.1f} s 単文: FAST+ECO RTF {len_max["fast"]["rtf_total"]:.2f} ({len_max["fast"]["total_ms"]/1000:.1f} s)'
        "</text>"
    )
    p.append(
        '  <text x="352" y="486" class="annot" style="fill:#1d4ed8;">'
        f'NORMAL も RTF {len_max["normal"]["rtf_total"]:.2f} ({len_max["normal"]["total_ms"]/1000:.1f} s) で完走'
        "</text>"
    )

    # Legend box
    p.append('  <rect x="96" y="150" width="208" height="86" rx="6" fill="#ffffff" fill-opacity="0.94" stroke="#e2e8f0" stroke-width="1"/>')
    leg_a = [
        ("#dc2626", None,  True,  "NORMAL 全体（読み+合成）"),
        ("#f87171", "5,3", False, "NORMAL 合成のみ"),
        ("#2563eb", None,  True,  "FAST+ECO 全体（読み+合成）"),
        ("#38bdf8", "5,3", False, "FAST+ECO 合成のみ"),
    ]
    for i, (col, dsh, fl, txt) in enumerate(leg_a):
        ly = 168 + i * 19
        dash = f' stroke-dasharray="{dsh}"' if dsh else ""
        p.append(f'  <line x1="106" y1="{ly}" x2="128" y2="{ly}" stroke="{col}" stroke-width="2.4"{dash}/>')
        if fl:
            p.append(f'  <circle cx="117" cy="{ly}" r="3.2" fill="{col}"/>')
        else:
            p.append(f'  <circle cx="117" cy="{ly}" r="2.6" fill="#ffffff" stroke="{col}" stroke-width="1.5"/>')
        p.append(f'  <text x="135" y="{ly + 4}" class="legend">{txt}</text>')

    # Panel B: 6-sentence conditions comparison
    p.append('  <rect x="666" y="72" width="550" height="520" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    p.append('  <text x="684" y="98" class="panel-title">B. 条件別 RTF 比較（標準 6 文合計・PIE 有効）</text>')
    p.append('  <text x="684" y="116" class="panel-sub">濃色バー＝合成のみ RTF ／ 淡色バー＝読み+合成 全体 RTF（低いほど高速）</text>')

    leg_b = [
        (684, "#2563eb", "FAST+ECO（省 SRAM）"),
        (824, "#d97706", "FAST"),
        (882, "#0d9488", "ECO"),
        (934, "#dc2626", "NORMAL"),
        (1008, "#cbd5e1", "淡色＝全体 (yomi 込)"),
    ]
    for lx, lcol, ltxt in leg_b:
        p.append(f'  <rect x="{lx}" y="126" width="12" height="10" rx="2" fill="{lcol}"/>')
        p.append(f'  <text x="{lx + 16}" y="135" class="legend">{ltxt}</text>')

    bx0, bx1, bmax = 836, 1188, 0.55
    bsx = lambda v: bx0 + (v / bmax) * (bx1 - bx0)

    for xv in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        xx = bsx(xv)
        col = "#94a3b8" if xv == 0.0 else "#e2e8f0"
        p.append(f'  <line x1="{xx:.1f}" y1="150" x2="{xx:.1f}" y2="518" stroke="{col}" stroke-width="1"/>')
        p.append(f'  <text x="{xx:.1f}" y="536" text-anchor="middle" class="tick">{xv:.1f}</text>')
    p.append(f'  <text x="{(bx0 + bx1)/2:.1f}" y="558" text-anchor="middle" class="axis-label">RTF（低いほど高速）</text>')

    pie_rows = [r for r in bench["conditions_6_sentences"] if r["simd"] == "PIE"]
    y_top, row_h = 158, 44.5
    for i, r in enumerate(pie_rows):
        yc = y_top + i * row_h
        dark, light, tcol = MODE_STYLE[r["mode"]]
        lbl = f'{r["mode"].replace("_", "+")} ({r["threads"]}c) {r["voice"]}'
        if i > 0:
            p.append(f'  <line x1="680" y1="{yc - 5:.1f}" x2="1196" y2="{yc - 5:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        p.append(f'  <text x="{bx0 - 10}" y="{yc + 18:.1f}" text-anchor="end" class="bar-label">{lbl}</text>')

        w_v = max(2.0, bsx(r["rtf_voice"]) - bx0)
        p.append(f'  <rect x="{bx0}" y="{yc + 1:.1f}" width="{w_v:.1f}" height="14" rx="3" fill="{dark}"/>')
        p.append(f'  <text x="{bx0 + w_v + 6:.1f}" y="{yc + 12:.1f}" class="val" style="fill:{tcol};">{r["rtf_voice"]:.3f} ({r["xrt_voice"]:.2f}×)</text>')

        w_t = max(2.0, bsx(r["rtf_total"]) - bx0)
        p.append(f'  <rect x="{bx0}" y="{yc + 18:.1f}" width="{w_t:.1f}" height="14" rx="3" fill="{light}"/>')
        p.append(f'  <text x="{bx0 + w_t + 6:.1f}" y="{yc + 29:.1f}" class="val-sub" style="fill:#475569;">{r["rtf_total"]:.3f} ({r["xrt_total"]:.2f}×)</text>')

    p.append('  <rect x="684" y="566" width="514" height="18" rx="4" fill="#f1f5f9"/>')
    p.append(
        '  <text x="692" y="579" class="tick">'
        f'※ 参考（PIE なし C スカラ）: 2c = 合成 {c2["rtf_voice"]:.2f} / 全体 {c2["rtf_total"]:.2f}、'
        f'1c = 合成 {c1["rtf_voice"]:.2f} / 全体 {c1["rtf_total"]:.2f}（最大 {speedup_voice:.1f}× 高速化）'
        "</text>"
    )
    p.append("</svg>")
    return "\n".join(p) + "\n"


def build_normal_vs_fast_svg(bench: dict) -> str:
    W, H = 1240, 724
    arrow_def = (
        '    <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">\n'
        '      <path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8"/>\n'
        "    </marker>"
    )
    p = svg_header(W, H, extra_defs=arrow_def)

    ny = find_cond(bench, "NORMAL", "yamato", 2)
    ey = find_cond(bench, "ECO", "yamato", 2)
    fy = find_cond(bench, "FAST", "yamato", 2)
    fey = find_cond(bench, "FAST_ECO", "yamato", 2)
    nm = find_cond(bench, "NORMAL", "mio", 2)
    fm = find_cond(bench, "FAST", "mio", 2)
    fem = find_cond(bench, "FAST_ECO", "mio", 2)
    acc = bench["accuracy"]
    len25 = find_len_row(bench, 12)
    len30 = find_len_row(bench, 14)

    p.append('  <text x="28" y="34" class="title">Chibi-TTS for M5Stack CoreP4X — 4 動作モード &amp; パイプライン比較</text>')
    p.append(
        '  <text x="28" y="54" class="subtitle">'
        f'Q4_1 Hybrid model.bin ({bench["model_bin_bytes"]/1e6:.2f} MB, 起動 {bench["load_s"]:.2f} s, PSRAM 空き 18.0 MiB)  |  '
        f'合成のみ RTF {fm["rtf_voice"]:.3f}（{fm["xrt_voice"]:.2f}×）＆ 全体 {fm["rtf_total"]:.3f}（{fm["xrt_total"]:.2f}×）'
        "</text>"
    )

    add_pill(p, 808, 21, 84,  "NORMAL",           "#fef2f2", "#fca5a5", "#dc2626", "#b91c1c")
    add_pill(p, 900, 21, 70,  "FAST",             "#fffbeb", "#fcd34d", "#d97706", "#b45309")
    add_pill(p, 978, 21, 68,  "ECO",              "#f0fdfa", "#5eead4", "#0f766e", "#0f766e")
    add_pill(p, 1054, 21, 162, "FAST+ECO（推奨）", "#eff6ff", "#93c5fd", "#2563eb", "#1d4ed8")

    # Section 1: Pipeline stages
    p.append('  <rect x="24" y="72" width="1192" height="280" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    p.append('  <text x="42" y="98" class="panel-title">1. パイプライン段階ごとの処理の違い（yamato 6 文合計での実測時間）</text>')

    yomi_red = round((1.0 - fy["yomi_ms"] / ny["yomi_ms"]) * 100)
    nn_norm = ny["pros_ms"] + ny["acou_ms"]
    nn_fast = fey["pros_ms"] + fey["acou_ms"]
    nn_red = round((1.0 - nn_fast / nn_norm) * 100)
    nn_x = nn_norm / nn_fast
    voc_red = round((1.0 - fey["voc_ms"] / ny["voc_ms"]) * 100)
    voc_xrt = ny["audio_s"] / (fey["voc_ms"] / 1000.0)

    stages = [
        (
            42, 266, "1", STAGE_COLORS["yomi"], "読み・アクセント (yomi)",
            f"Q4_1 PIE 展開 (-{yomi_red}%・-4.2MB)", "#eff6ff", "#1d4ed8",
            [
                f'・per-row Q4_1 PIE 展開 (かな一致 {acc["normal_stage1_yomi_kana_acc_1500_pct"]:.1f}%)',
                "・アクセント層 Attention: fp32 高精度保持",
                f'・所要時間: {ny["yomi_ms"]:,.0f} ms (ECO {ey["yomi_ms"]:,.0f} ms)',
            ],
            [
                "・Q4_1 PIE + アクセント層 int8 PIE 化",
                "・出力ヘッド y.out も動的 int8 化",
                f'・所要時間: {fy["yomi_ms"]:,.0f}〜{fey["yomi_ms"]:,.0f} ms（-{yomi_red}%）',
            ],
        ),
        (
            330, 224, "2", STAGE_COLORS["enc"], "音素エンコーダ (enc)",
            "共通（int8 PIE）", "#f1f5f9", "#475569",
            [
                "・int8 PIE + RoPE（4 層）",
                "・発話長予測（Duration）",
                f'・所要時間: {ny["enc_ms"]:,.0f} ms',
            ],
            [
                "・NORMAL と完全同一処理",
                "・音声長・リズム構造を維持",
                f'・所要時間: {fy["enc_ms"]:,.0f}〜{fey["enc_ms"]:,.0f} ms',
            ],
        ),
        (
            576, 324, "3", STAGE_COLORS["acou"], "声 NN (pros 2層 + acou 5層)",
            f"6文 -{nn_red}%（約 {nn_x:.2f}× 高速）", "#eff6ff", "#1d4ed8",
            [
                "・int8 フル T×T Attn (FlashAttn BK=256) + フル FFN",
                f'・{len30["audio_s"]:.1f}s 単文も PSRAM +4MiB 効果で RT {len30["normal"]["rtf_total"]:.2f} 完走',
                f'・所要時間: {nn_norm:,.0f} ms（25s 単文 {len25["normal"]["total_ms"]/1000:.1f}s）',
            ],
            [
                "・U-Net 型 T/2 (pros 2 + acou 4) + 最終層フル復元",
                "・5-tap 畳込 DW + FlashAttn + 動的 int8 出力ヘッド",
                f'・所要時間: {nn_fast:,.0f} ms（25s 単文 {len25["fast"]["total_ms"]/1000:.1f}s）',
            ],
        ),
        (
            922, 276, "4", "#059669", "ボコーダ (voc / 24 kHz)",
            f"融合 PIE s16 FFT (-{voc_red}%)", "#ecfdf5", "#047857",
            [
                "・75% 重複 + 融合 PIE s16 BFP FFT + 疎 FFT",
                "・Inv2Sin LUT + 2コア並列 pulses & cep",
                f'・所要時間: {ny["voc_ms"]:,.0f} ms（無劣化高速化）',
            ],
            [
                "・50% 重複 (sqrt-Hann) + 融合 PIE s16 FFT",
                "・疎ケプストラム + breath 単一 FFT + 2コア",
                f'・所要時間: {fey["voc_ms"]:,.0f} ms（実時間 {voc_xrt:.1f}×）',
            ],
        ),
    ]

    for idx, (x, w, num, ncol, name, btxt, bbg, btc, nlines, flines) in enumerate(stages):
        p.append(f'  <rect x="{x}" y="114" width="{w}" height="222" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
        p.append(f'  <circle cx="{x + 18}" cy="134" r="10" fill="{ncol}"/>')
        p.append(f'  <text x="{x + 18}" y="138" text-anchor="middle" class="stage-num">{num}</text>')
        p.append(f'  <text x="{x + 34}" y="138" class="stage-name">{esc(name)}</text>')
        p.append(f'  <rect x="{x + 12}" y="150" width="{w - 24}" height="20" rx="10" fill="{bbg}"/>')
        p.append(f'  <text x="{x + w/2:.1f}" y="164" text-anchor="middle" class="badge" style="fill:{btc};">{esc(btxt)}</text>')

        p.append(f'  <rect x="{x + 10}" y="178" width="{w - 20}" height="70" rx="6" fill="#ffffff" stroke="#fecaca" stroke-width="1"/>')
        p.append(f'  <rect x="{x + 10}" y="178" width="4" height="70" rx="2" fill="#dc2626"/>')
        p.append(f'  <text x="{x + 21}" y="192" class="badge" style="fill:#b91c1c;">NORMAL / ECO</text>')
        for j, line in enumerate(nlines):
            p.append(f'  <text x="{x + 18}" y="{208 + j * 16}" class="small">{esc(line)}</text>')

        p.append(f'  <rect x="{x + 10}" y="256" width="{w - 20}" height="70" rx="6" fill="#ffffff" stroke="#bfdbfe" stroke-width="1"/>')
        p.append(f'  <rect x="{x + 10}" y="256" width="4" height="70" rx="2" fill="#2563eb"/>')
        p.append(f'  <text x="{x + 21}" y="270" class="badge" style="fill:#1d4ed8;">FAST / FAST+ECO</text>')
        for j, line in enumerate(flines):
            p.append(f'  <text x="{x + 18}" y="{286 + j * 16}" class="small">{esc(line)}</text>')

        if idx < len(stages) - 1:
            nx = stages[idx + 1][0]
            p.append(f'  <line x1="{x + w + 3}" y1="224" x2="{nx - 4}" y2="224" stroke="#94a3b8" stroke-width="2" marker-end="url(#arrow)"/>')

    # Section 2: Stacked bar breakdown
    p.append('  <rect x="24" y="368" width="584" height="332" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    p.append('  <text x="42" y="394" class="panel-title">2. 処理時間内訳（標準 6 文合計・PIE 2 コア）</text>')
    p.append(f'  <text x="42" y="412" class="panel-sub">yamato: 音声 {ny["audio_s"]:.3f} 秒 ／ mio: 音声 {nm["audio_s"]:.3f} 秒</text>')

    for i, (sl, sc) in enumerate(STAGE_COLORS.items()):
        sx0 = 44 + i * 68
        p.append(f'  <rect x="{sx0}" y="422" width="12" height="12" rx="2.5" fill="{sc}"/>')
        p.append(f'  <text x="{sx0 + 16}" y="432" class="body">{sl}</text>')

    bx0, bx1 = 158.0, 514.0
    ms_scale = (bx1 - bx0) / 8500.0
    for s in [0, 2, 4, 6, 8]:
        xx = bx0 + s * 1000 * ms_scale
        p.append(f'  <line x1="{xx:.1f}" y1="448" x2="{xx:.1f}" y2="666" stroke="#f1f5f9" stroke-width="1"/>')
        p.append(f'  <text x="{xx:.1f}" y="682" text-anchor="middle" class="small">{s} s</text>')

    red_y = round((1.0 - fey["total_ms"] / ny["total_ms"]) * 100)
    red_m = round((1.0 - fem["total_ms"] / nm["total_ms"]) * 100)
    stacked = [
        ("NORMAL / yamato",   "#b91c1c", [ny["yomi_ms"], ny["enc_ms"], ny["pros_ms"], ny["acou_ms"], ny["voc_ms"]],
         f'{ny["total_ms"]:,.0f} ms', f'RTF {ny["rtf_total"]:.3f} (合成 {ny["rtf_voice"]:.3f} / {ny["xrt_voice"]:.2f}×)'),
        ("FAST+ECO / yamato", "#1d4ed8", [fey["yomi_ms"], fey["enc_ms"], fey["pros_ms"], fey["acou_ms"], fey["voc_ms"]],
         f'{fey["total_ms"]:,.0f} ms', f'RTF {fey["rtf_total"]:.3f} (合成 {fey["rtf_voice"]:.3f} / {fey["xrt_voice"]:.2f}×)  -{red_y}%'),
        ("NORMAL / mio",      "#b91c1c", [nm["yomi_ms"], nm["enc_ms"], nm["pros_ms"], nm["acou_ms"], nm["voc_ms"]],
         f'{nm["total_ms"]:,.0f} ms', f'RTF {nm["rtf_total"]:.3f} (合成 {nm["rtf_voice"]:.3f} / {nm["xrt_voice"]:.2f}×)'),
        ("FAST+ECO / mio",    "#1d4ed8", [fem["yomi_ms"], fem["enc_ms"], fem["pros_ms"], fem["acou_ms"], fem["voc_ms"]],
         f'{fem["total_ms"]:,.0f} ms', f'RTF {fem["rtf_total"]:.3f} (合成 {fem["rtf_voice"]:.3f} / {fem["xrt_voice"]:.2f}×)  -{red_m}%'),
    ]
    seg_cols = list(STAGE_COLORS.values())

    for i, (lbl, lcol, vals, tot_s, sub_s) in enumerate(stacked):
        yy = 454 + i * 56
        p.append(f'  <text x="{bx0 - 10:.1f}" y="{yy + 16}" text-anchor="end" class="bar-label" style="fill:{lcol};">{lbl}</text>')
        cx = bx0
        for v, sc in zip(vals, seg_cols):
            w = v * ms_scale
            p.append(f'  <rect x="{cx:.1f}" y="{yy}" width="{max(1.0, w - 0.8):.1f}" height="24" rx="2" fill="{sc}"/>')
            if w >= 22:
                p.append(f'  <text x="{cx + w/2:.1f}" y="{yy + 15.5}" text-anchor="middle" class="bar-in">{int(v + 0.5)}</text>')
            cx += w
        p.append(f'  <text x="{cx + 8:.1f}" y="{yy + 15.5}" class="bar-tot">{tot_s}</text>')
        p.append(f'  <text x="{bx0:.1f}" y="{yy + 40}" class="bar-sub">{sub_s}</text>')

    # Section 3: Tradeoff matrix (100% JSON-driven)
    p.append('  <rect x="624" y="368" width="592" height="332" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    p.append('  <text x="642" y="394" class="panel-title">3. 速度・音質精度・メモリのトレードオフ（モード比較）</text>')
    p.append(
        '  <text x="642" y="412" class="panel-sub">'
        f'緑文字は優位項目（FAST 単体は合成 {fm["rtf_voice"]:.3f} / {fm["xrt_voice"]:.2f}×・全体 {fm["rtf_total"]:.3f} / {fm["xrt_total"]:.2f}×）'
        "</text>"
    )

    c0, c1, c2, c3 = 640, 814, 938, 1062
    p.append('  <rect x="634" y="422" width="572" height="24" rx="4" fill="#f1f5f9"/>')
    p.append(f'  <text x="{c0}" y="438" class="tbl-h">評価項目</text>')
    p.append(f'  <text x="{c1}" y="438" class="tbl-h" style="fill:#b91c1c;">NORMAL</text>')
    p.append(f'  <text x="{c2}" y="438" class="tbl-h" style="fill:#0f766e;">ECO</text>')
    p.append(f'  <text x="{c3}" y="438" class="tbl-h" style="fill:#1d4ed8;">FAST+ECO</text>')

    rows = [
        ("RTF 合成のみ（6文）",
         f'{ny["rtf_voice"]:.3f} ({ny["xrt_voice"]:.2f}×)',
         f'{ey["rtf_voice"]:.3f} ({ey["xrt_voice"]:.2f}×)',
         f'{fem["rtf_voice"]:.3f}〜{fey["rtf_voice"]:.3f} ({fem["xrt_voice"]:.2f}×)',
         (False, False, True)),
        ("RTF 読み+合成（6文）",
         f'{ny["rtf_total"]:.3f} ({ny["xrt_total"]:.2f}×)',
         f'{ey["rtf_total"]:.3f} ({ey["xrt_total"]:.2f}×)',
         f'{fem["rtf_total"]:.3f}〜{fey["rtf_total"]:.3f} ({fem["xrt_total"]:.2f}×)',
         (False, False, True)),
        (f'{len25["audio_s"]:.1f} s 単文 全体 RTF',
         f'{len25["normal"]["rtf_total"]:.3f} ({len25["normal"]["total_ms"]/1000:.1f} s)',
         f'{len25["normal"]["rtf_total"]:.3f} ({len25["normal"]["total_ms"]/1000:.1f} s)',
         f'{len25["fast"]["rtf_total"]:.3f} ({len25["fast"]["total_ms"]/1000:.1f} s / {1.0/len25["fast"]["rtf_total"]:.1f}×)',
         (False, False, True)),
        (f'{len30["audio_s"]:.1f} s 単文 全体 RTF',
         f'{len30["normal"]["rtf_total"]:.3f} ({len30["normal"]["total_ms"]/1000:.1f} s)',
         f'{len30["normal"]["rtf_total"]:.3f} ({len30["normal"]["total_ms"]/1000:.1f} s)',
         f'{len30["fast"]["rtf_total"]:.3f} ({len30["fast"]["total_ms"]/1000:.1f} s / {1.0/len30["fast"]["rtf_total"]:.1f}×)',
         (False, False, True)),
        ("音質: F0 誤差 (fp32 比)",
         f'{acc["normal_stage1_f0_median_cent"]:.2f} cent',
         f'{acc["normal_stage1_f0_median_cent"]:.2f} cent',
         f'{acc["fast_stage1_f0_median_cent"]:.2f} cent',
         (True, True, False)),
        ("音質: 包絡差 (fp32 比)",
         f'{acc["normal_stage1_envelope_median_db"]:.3f} dB',
         f'{acc["normal_stage1_envelope_median_db"]:.3f} dB',
         f'{acc["fast_stage1_envelope_median_db"]:.3f} dB',
         (True, True, False)),
        ("空き内部 SRAM (待機/最小)",
         f'{ny["free_int_kib"]:.1f} / {ny["min_int_kib"]:.1f} KiB',
         f'{ey["free_int_kib"]:.1f} / {ey["min_int_kib"]:.1f} KiB',
         f'{fey["free_int_kib"]:.1f} / {fey["min_int_kib"]:.1f} KiB',
         (False, True, True)),
        ("作業 PSRAM (6文 / 29.9s)",
         f'{ny["work_psram_kib"]/1024:.2f} / {len30["normal"]["work_psram_kib"]/1024:.2f} MiB',
         f'{ey["work_psram_kib"]/1024:.2f} / {(len30["normal"]["work_psram_kib"]-355)/1024:.2f} MiB',
         f'{fey["work_psram_kib"]/1024:.2f} / {len30["fast"]["work_psram_kib"]/1024:.2f} MiB',
         (False, False, True)),
    ]

    for i, (k, v1, v2, v3, wins) in enumerate(rows):
        yy = 466 + i * 29
        if i > 0:
            p.append(f'  <line x1="638" y1="{yy - 16}" x2="1202" y2="{yy - 16}" stroke="#f1f5f9" stroke-width="1"/>')
        p.append(f'  <text x="{c0}" y="{yy}" class="tbl-k">{esc(k)}</text>')
        for cx, val, win in [(c1, v1, wins[0]), (c2, v2, wins[1]), (c3, v3, wins[2])]:
            col = "#047857" if win else "#475569"
            p.append(f'  <text x="{cx}" y="{yy}" class="tbl-v" style="fill:{col};">{esc(val)}</text>')

    p.append("</svg>")
    return "\n".join(p) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Generate benchmark SVG charts from bench_chibi_corep4x.json")
    ap.add_argument("--bench", type=Path, default=REPO_ROOT / "docs/bench_chibi_corep4x.json")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "docs")
    args = ap.parse_args()

    bench = json.loads(args.bench.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rtf_path = args.out_dir / "corep4x_rtf.svg"
    nvf_path = args.out_dir / "corep4x_normal_vs_fast.svg"
    rtf_path.write_text(build_rtf_svg(bench), encoding="utf-8")
    nvf_path.write_text(build_normal_vs_fast_svg(bench), encoding="utf-8")
    print(f"Generated {rtf_path}")
    print(f"Generated {nvf_path}")


if __name__ == "__main__":
    main()
