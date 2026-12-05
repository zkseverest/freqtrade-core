"""
PPRFreqAI_v5_M_T4_L2 — Feature Importance Visualization
Период: 2025-01-01 – 2026-03-24 | BTC/ETH/SOL 1h
"""

import re
import base64
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

MODELS_DIR = Path("/home/dev/trade/user-data-ai/models/ppr_v5_m_t4")
OUTPUT_PATH = Path("/home/dev/trade/analytics/charts/ppr_t4_fi_2025_2026.png")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

TARGETS = ["ret_4h", "ret_8h", "ret_12h", "ret_16h", "ret_20h"]
TARGET_COLORS = {
    "ret_4h":  "#2196F3",
    "ret_8h":  "#00BCD4",
    "ret_12h": "#4CAF50",
    "ret_16h": "#FF9800",
    "ret_20h": "#F44336",
}
N_LAST_WINDOWS = 6  # последние 6 окон (~6 недель)


# ── Имена признаков ───────────────────────────────────────────────────────────
SHORT_NAMES = {
    "%-4h_close_pct":          "4H Close%Δ",
    "%-4h_rsi":                "4H RSI",
    "%-4h_adx":                "4H ADX",
    "%-4h_atr_pct":            "4H ATR%",
    "%-4h_trend":              "4H Trend",
    "%-4h_ema_cross":          "4H EMA Cross",
    "%-1d_rsi":                "1D RSI",
    "%-1d_adx":                "1D ADX",
    "%-1d_atr_pct":            "1D ATR%",
    "%-1d_trend":              "1D Trend",
    "%-1d_ema_cross":          "1D EMA Cross",
    "%-hour_of_day":           "Hour of Day",
    "%-day_of_week":           "Day of Week",
    "%-is_weekend":            "Is Weekend",
    "%-dist_vwap":             "VWAP Dist",
    "%-vol_spike":             "Vol Spike",
    "%-vol_ma_ratio":          "Vol MA Ratio",
    "%-vol_trend":             "Vol Trend",
    "%-dist_supertrend":       "SuperTrend Dist",
    "%-dist_cloud_top":        "Cloud Top Dist",
    "%-dist_cloud_bot":        "Cloud Bot Dist",
    "%-ichi_tk_diff":          "Ichi TK Diff",
    "%-dist_kc_upper":         "KC Upper Dist",
    "%-dist_kc_lower":         "KC Lower Dist",
    "%-fractal_high":          "Fractal High",
    "%-fractal_low":           "Fractal Low",
    "%-dist_frac_high":        "Dist Frac High",
    "%-dist_frac_low":         "Dist Frac Low",
    "%-ppr_c2_body":           "PPR C2 Body",
    "%-ppr_c2_upper_wick":     "PPR C2 Up Wick",
    "%-ppr_c2_lower_wick":     "PPR C2 Low Wick",
    "%-ppr_c2_size_ratio":     "PPR C2 Size",
    "%-ppr_c1_body":           "PPR C1 Body",
    "%-ppr_c1_lower_wick":     "PPR C1 Low Wick",
    "%-ppr_c2_vs_c1":          "C2 vs C1 Size",
    "%-body_ratio":            "Body Ratio",
    "%-upper_wick_ratio":      "Upper Wick",
    "%-lower_wick_ratio":      "Lower Wick",
    "%-hlc3_vs_close":         "HLC3 vs Close",
    "%-volume_pct":            "Volume %Δ",
    "%-close_pct":             "Close%Δ",
    "%-high_pct":              "High %",
    "%-low_pct":               "Low %",
}


def clean_name(raw: str) -> str:
    """Нормализуем имя признака."""
    raw = raw.replace("\\u002f", "/")
    # Убираем суффикс пары/ТФ для expand_basic/standard
    raw = re.sub(r"_gen(?:_shift-\d+)?_[A-Z0-9/]+_\d[hd]$", "", raw)
    raw = re.sub(r"_gen(?:_shift-\d+)?_[A-Z0-9/]+$", "", raw)
    raw = re.sub(r"_gen_shift-\d+$", "", raw)
    # Убираем двойной период (10_10 → 10)
    raw = re.sub(r"_(\d+)_\1", r"_\1", raw)

    # Сначала проверим точное совпадение
    if raw in SHORT_NAMES:
        return SHORT_NAMES[raw]

    # Паттерны RSI/ADX/BB и т.п.
    m = re.match(r"%-?(rsi|adx|mfi|mom|dist_ema|bb_width|bb_pos|atr_pct)-(\d+)(?:_\d+)?_([A-Za-z0-9/]+)_(\w+)$", raw)
    if m:
        ind, period, pair, tf = m.groups()
        ind_map = {
            "rsi": "RSI", "adx": "ADX", "mfi": "MFI", "mom": "MOM",
            "dist_ema": "EMA Dist", "bb_width": "BB Width",
            "bb_pos": "BB Pos", "atr_pct": "ATR%",
        }
        return f"{ind_map.get(ind, ind)}({period}) {tf.upper()}"

    # shift версии
    m2 = re.match(r"%-?(.+)_shift-(\d+)_([A-Za-z0-9/]+)_(\w+)$", raw)
    if m2:
        feat, shift, pair, tf = m2.groups()
        inner = clean_name(f"%-{feat}")
        return f"{inner} lag{shift} {tf.upper()}"

    return raw.lstrip("%-")[:30]


def parse_html_fi(html_path: Path) -> dict[str, int]:
    """Парсим Plotly binary encoded feature importance из HTML."""
    text = html_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'\[\{\"orientation\".+?\}\]', text, re.DOTALL)
    if not m:
        return {}

    data_str = m.group(0)

    # Имена признаков (y)
    y_match = re.search(r'"y":\[([^\]]+)\]', data_str)
    if not y_match:
        return {}
    features = re.findall(r'"([^"]+)"', y_match.group(1))
    features = [f.replace("\\u002f", "/") for f in features]

    # Значения (x) — binary base64
    x_match = re.search(r'"x":\{"dtype":"(\w+)","bdata":"([^"]+)"', data_str)
    if not x_match:
        return {}

    dtype_str, bdata = x_match.group(1), x_match.group(2)
    raw = base64.b64decode(bdata)
    dtype_map = {"i4": np.int32, "i8": np.int64, "f4": np.float32, "f8": np.float64}
    dt = dtype_map.get(dtype_str, np.float32)
    if len(raw) % np.dtype(dt).itemsize != 0:
        # Попробуем i2 как fallback
        for fallback in [np.int16, np.int32, np.int64, np.float32]:
            if len(raw) % np.dtype(fallback).itemsize == 0:
                dt = fallback
                break
        else:
            return {}
    values = np.frombuffer(raw, dtype=dt).tolist()

    if len(features) != len(values):
        return {}

    return dict(zip(features, values))


def collect_all(pairs=("BTC", "ETH", "SOL")) -> dict[str, dict[str, list[float]]]:
    """Собираем FI по последним N окнам для всех пар."""
    fi: dict[str, dict[str, list[float]]] = {t: defaultdict(list) for t in TARGETS}

    for pair in pairs:
        dirs = sorted([
            d for d in MODELS_DIR.iterdir()
            if d.is_dir() and pair in d.name
        ])
        selected = dirs[-N_LAST_WINDOWS:]

        for sub_dir in selected:
            for target in TARGETS:
                html_files = list(sub_dir.glob(f"*--{target}.html"))
                if not html_files:
                    continue
                data = parse_html_fi(html_files[0])
                for raw_feat, val in data.items():
                    canonical = clean_name(raw_feat)
                    fi[target][canonical].append(float(val))

    return fi


def main():
    print("Собираем feature importance (BTC+ETH+SOL, последние 6 окон)...")
    fi = collect_all()

    # Среднее
    avg_fi: dict[str, dict[str, float]] = {}
    for target, fd in fi.items():
        avg_fi[target] = {f: np.mean(v) for f, v in fd.items() if v}

    # Суммарная важность (для сортировки)
    total: dict[str, float] = defaultdict(float)
    for fd in avg_fi.values():
        for f, v in fd.items():
            total[f] += v

    top20 = [f for f, _ in sorted(total.items(), key=lambda x: x[1], reverse=True)[:20]]

    # ── Построение ────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(22, 11), facecolor="#1E1E2E")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.4, 1], wspace=0.35)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ── Левый: grouped barh ───────────────────────────────────────────────────
    ax1.set_facecolor("#2A2A3E")
    n = len(top20)
    y = np.arange(n)
    bh = 0.13
    offsets = np.linspace(-0.3, 0.3, len(TARGETS))

    for i, tgt in enumerate(TARGETS):
        vals = [avg_fi[tgt].get(f, 0.0) for f in top20]
        ax1.barh(y + offsets[i], vals, height=bh,
                 color=TARGET_COLORS[tgt], alpha=0.87, label=f"&-{tgt}")

    ax1.set_yticks(y)
    ax1.set_yticklabels(top20, color="white", fontsize=8.5)
    ax1.set_xlabel("Важность (avg, 6 окон × 3 пары)", color="white", fontsize=10)
    ax1.set_title(
        "TOP-20 признаков | PPRFreqAI_v5_M_T4_L2\n"
        "BTC+ETH+SOL | 2025-01-01 → 2026-03-24 | 1h",
        color="white", fontsize=12, fontweight="bold"
    )
    ax1.tick_params(colors="white")
    for sp in ["top", "right"]:
        ax1.spines[sp].set_visible(False)
    for sp in ["bottom", "left"]:
        ax1.spines[sp].set_color("#444")
    ax1.legend(loc="lower right", facecolor="#2A2A3E", labelcolor="white",
               fontsize=9, framealpha=0.7)

    # Группировки фичей — вертикальные подписи
    groups = [
        ("4H/1D\nКонтекст", ["4H Close%Δ", "1D RSI", "4H RSI", "4H EMA Cross", "1D ADX", "4H ADX", "4H Trend", "1D Trend"]),
        ("BB/ATR\nВолатильность", ["BB Pos", "BB Width", "ATR%", "EMA Dist"]),
        ("Время", ["Hour of Day", "Day of Week"]),
        ("PPR\nПаттерн", ["PPR", "C2", "C1"]),
        ("Уровни", ["Frac", "VWAP", "Cloud", "Ichi", "SuperTrend", "KC"]),
        ("Свеча", ["Body", "Wick", "HLC3", "Close%Δ", "Volume"]),
    ]

    # ── Правый: heatmap горизонт × топ-10 ────────────────────────────────────
    ax2.set_facecolor("#2A2A3E")
    top10 = top20[:10]
    matrix = np.array([
        [avg_fi[t].get(f, 0.0) for f in top10]
        for t in TARGETS
    ], dtype=float)

    rmax = matrix.max(axis=1, keepdims=True)
    rmax[rmax == 0] = 1
    matrix_norm = matrix / rmax

    im = ax2.imshow(matrix_norm, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
    ax2.set_xticks(range(len(top10)))
    ax2.set_xticklabels(top10, rotation=45, ha="right", color="white", fontsize=8)
    ax2.set_yticks(range(len(TARGETS)))
    ax2.set_yticklabels([f"&-{t}" for t in TARGETS], color="white", fontsize=10)
    ax2.set_title(
        "Тепловая карта: важность по горизонтам\n(нормализовано по горизонту)",
        color="white", fontsize=11, fontweight="bold"
    )
    ax2.tick_params(colors="white")

    for i in range(len(TARGETS)):
        for j in range(len(top10)):
            val = matrix[i, j]
            ax2.text(j, i, f"{val:.0f}",
                     ha="center", va="center",
                     color="black" if matrix_norm[i, j] > 0.55 else "white",
                     fontsize=8, fontweight="bold")

    cb = plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cb.ax.tick_params(colors="white")
    cb.ax.yaxis.label.set_color("white")

    fig.text(0.5, 0.01,
             "Конфиг: config_ppr_m_t4.json | train=45d, test=7d | "
             "LightGBMRegressorMultiTarget | n_estimators=150, max_depth=4",
             ha="center", color="#777", fontsize=8)

    plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight", facecolor="#1E1E2E")
    plt.close()
    print(f"✅ Диаграмма: {OUTPUT_PATH}")

    # ── Консольный вывод ──────────────────────────────────────────────────────
    print("\n" + "="*65)
    print("FEATURE IMPORTANCE — ТОП-5 ПО КАЖДОМУ ГОРИЗОНТУ (avg BTC+ETH+SOL)")
    print("="*65)
    for target in TARGETS:
        top5 = sorted(avg_fi[target].items(), key=lambda x: x[1], reverse=True)[:5]
        print(f"\n  &-{target}:")
        for rank, (feat, val) in enumerate(top5, 1):
            bar = "█" * int(val / max(top5[0][1], 1) * 20)
            print(f"    {rank}. {feat:30s} {val:6.1f}  {bar}")


if __name__ == "__main__":
    main()
