"""
PPRFreqAI T4 — Визуализация таргетов и результатов бэктеста
Показывает:
1. Схему 5 таргетов Multi-Horizon с формулами
2. Распределение выходов из бэктеста 2025-01-01 → 2026-03-24
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch

OUTPUT = "/home/dev/trade/analytics/charts/ppr_t4_targets_2025_2026.png"

fig = plt.figure(figsize=(20, 12), facecolor="#1A1A2E")
fig.suptitle(
    "PPRFreqAI_v5_M_T4_L2 — Таргеты и результаты бэктеста\n"
    "BTC/ETH/SOL | 1h | 2025-01-01 → 2026-03-24",
    color="white", fontsize=14, fontweight="bold", y=0.97
)

gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.4,
                      left=0.06, right=0.97, top=0.90, bottom=0.05)

# ═══════════════════════════════════════════════════════════════════════════════
# 1. Схема таргетов (верхний левый — широкий)
# ═══════════════════════════════════════════════════════════════════════════════
ax_t = fig.add_subplot(gs[0, :2])
ax_t.set_facecolor("#1E1E3F")
ax_t.set_xlim(0, 100)
ax_t.set_ylim(0, 100)
ax_t.axis("off")

ax_t.set_title("Схема 5 таргетов Multi-Horizon Rolling Mean (T4)",
               color="white", fontsize=11, fontweight="bold", pad=8)

# Горизонты: 4h, 8h, 12h, 16h, 20h
horizons = [
    ("&-ret_4h",  4,  "#2196F3", "4 свечи = 4h",  "Краткосрочный разворот"),
    ("&-ret_8h",  8,  "#00BCD4", "8 свечей = 8h",  "Полусессия"),
    ("&-ret_12h", 12, "#4CAF50", "12 свечей = 12h", "Сессия"),
    ("&-ret_16h", 16, "#FF9800", "16 свечей = 16h", "Расширенная сессия"),
    ("&-ret_20h", 20, "#F44336", "20 свечей = 20h", "Торговый день"),
]

# Временная шкала (ось X) — условные позиции
entry_x = 12
for i, (name, n, color, label, desc) in enumerate(horizons):
    y = 82 - i * 14

    # Полоса горизонта
    bar_end = entry_x + n * 3.5
    ax_t.barh(y, bar_end - entry_x, left=entry_x, height=8,
              color=color, alpha=0.3, zorder=2)

    # Название таргета
    ax_t.text(2, y + 1, name, color=color, fontsize=9, fontweight="bold", va="center")

    # Стрелка к концу горизонта
    ax_t.annotate("", xy=(bar_end, y + 4), xytext=(entry_x, y + 4),
                  arrowprops=dict(arrowstyle="->", color=color, lw=1.5))

    # Формула
    formula = f"close.shift(-{n}).rolling({n}).mean() / close - 1"
    ax_t.text(entry_x + 1, y - 2.5, formula,
              color="#AAA", fontsize=7, family="monospace")

    # Метка длительности
    ax_t.text(bar_end + 1, y + 1, f"{label}",
              color=color, fontsize=8, va="center")

    # Описание
    ax_t.text(bar_end + 15, y + 1, f"← {desc}",
              color="#888", fontsize=8, va="center")

# Вертикальная линия входа
ax_t.axvline(x=entry_x, color="white", lw=2, ls="--", alpha=0.7)
ax_t.text(entry_x, 95, "Вход\n(close C2)", color="white",
          fontsize=8, ha="center", va="top", fontweight="bold")

# Условие входа
condition_text = (
    "Условие входа LONG:  ppr_long AND ret_4h > thr AND ret_8h > thr "
    "AND ret_12h > thr AND ret_16h > thr AND ret_20h > thr AND do_predict == 1"
)
ax_t.text(50, 2, condition_text, color="#FFD700",
          fontsize=7.5, ha="center", va="bottom",
          bbox=dict(boxstyle="round,pad=0.3", facecolor="#2A2A1E", edgecolor="#FFD700", alpha=0.8))

# Clip диапазоны
clip_info = "Clip: ret_4h/8h: ±8%  |  ret_12h: ±10%  |  ret_16h: ±12%  |  ret_20h: ±15%"
ax_t.text(50, 93, clip_info, color="#888",
          fontsize=7.5, ha="center", va="top")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. Pie chart выходов (верхний правый)
# ═══════════════════════════════════════════════════════════════════════════════
ax_pie = fig.add_subplot(gs[0, 2])
ax_pie.set_facecolor("#1E1E3F")

exit_data = {
    "TP Short\n(57 сд, WR 100%)":   57,
    "TP Long\n(57 сд, WR 100%)":    57,
    "Time Exit\n(26 сд, WR 76.9%)": 26,
    "Trailing SL\n(22 сд, WR 0%)":  22,
    "Stop Loss\n(89 сд, WR 0%)":    89,
}
colors_pie = ["#2196F3", "#4CAF50", "#FF9800", "#FF5722", "#F44336"]
explode = [0.03, 0.03, 0.03, 0.03, 0.05]

wedges, texts, autotexts = ax_pie.pie(
    exit_data.values(), labels=exit_data.keys(),
    colors=colors_pie, explode=explode,
    autopct="%1.0f%%", startangle=90,
    textprops={"color": "white", "fontsize": 8},
    wedgeprops={"linewidth": 1, "edgecolor": "#333"},
)
for at in autotexts:
    at.set_fontsize(8)
    at.set_fontweight("bold")

ax_pie.set_title("Распределение выходов\n(251 сделка)", color="white",
                 fontsize=10, fontweight="bold")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. Bar chart — прибыль по причинам выхода (нижний левый)
# ═══════════════════════════════════════════════════════════════════════════════
ax_profit = fig.add_subplot(gs[1, 0])
ax_profit.set_facecolor("#1E1E3F")

exits = ["TP Short", "TP Long", "Time Exit", "Trailing SL", "Stop Loss"]
profits = [5623.89, 4965.29, 1191.31, -1289.55, -4527.20]
avg_pcts = [5.33, 5.43, 2.46, -3.52, -2.85]
colors_bar = ["#2196F3", "#4CAF50", "#FF9800", "#FF5722", "#F44336"]

bars = ax_profit.bar(exits, profits, color=colors_bar, alpha=0.85,
                     edgecolor="#333", linewidth=0.8)

for bar, avg in zip(bars, avg_pcts):
    h = bar.get_height()
    y_pos = h + 80 if h >= 0 else h - 250
    ax_profit.text(bar.get_x() + bar.get_width() / 2,
                   y_pos, f"avg {avg:+.2f}%",
                   ha="center", va="bottom", color="white", fontsize=8)

ax_profit.axhline(0, color="#555", lw=1)
ax_profit.set_title("Прибыль по причинам выхода (USDT)",
                    color="white", fontsize=10, fontweight="bold")
ax_profit.tick_params(colors="white", labelsize=8)
ax_profit.set_xticklabels(exits, rotation=30, ha="right")
for sp in ["top", "right"]:
    ax_profit.spines[sp].set_visible(False)
for sp in ["bottom", "left"]:
    ax_profit.spines[sp].set_color("#444")
ax_profit.set_ylabel("Суммарная прибыль (USDT)", color="white", fontsize=9)

# ═══════════════════════════════════════════════════════════════════════════════
# 4. Long vs Short (нижний центр)
# ═══════════════════════════════════════════════════════════════════════════════
ax_ls = fig.add_subplot(gs[1, 1])
ax_ls.set_facecolor("#1E1E3F")

categories = ["BTC", "ETH", "SOL", "TOTAL\nLong", "TOTAL\nShort"]
profits_ls = [21.45, 86.18, 91.16, 76.05, 122.74]
colors_ls = ["#FF6B6B", "#FFD93D", "#6BCB77", "#4D96FF", "#FF6B6B"]

bars2 = ax_ls.bar(categories, profits_ls, color=colors_ls, alpha=0.85,
                  edgecolor="#333", linewidth=0.8)
for bar, val in zip(bars2, profits_ls):
    ax_ls.text(bar.get_x() + bar.get_width() / 2,
               bar.get_height() + 1.5, f"{val:.1f}%",
               ha="center", va="bottom", color="white", fontsize=9, fontweight="bold")

ax_ls.set_title("Прибыль по парам и направлениям",
                color="white", fontsize=10, fontweight="bold")
ax_ls.tick_params(colors="white", labelsize=8)
for sp in ["top", "right"]:
    ax_ls.spines[sp].set_visible(False)
for sp in ["bottom", "left"]:
    ax_ls.spines[sp].set_color("#444")
ax_ls.set_ylabel("Total Profit %", color="white", fontsize=9)
ax_ls.axhline(0, color="#555", lw=0.5)

# ═══════════════════════════════════════════════════════════════════════════════
# 5. Summary metrics (нижний правый)
# ═══════════════════════════════════════════════════════════════════════════════
ax_m = fig.add_subplot(gs[1, 2])
ax_m.set_facecolor("#1E1E3F")
ax_m.axis("off")

metrics = [
    ("Total Profit",    "+198.79%",  "#4CAF50"),
    ("CAGR",           "144.44%",   "#4CAF50"),
    ("Calmar",         "104.46",    "#4CAF50"),
    ("Sharpe",         "3.02",      "#4CAF50"),
    ("Sortino",        "8.53",      "#4CAF50"),
    ("SQN",            "4.45",      "#4CAF50"),
    ("Profit Factor",  "1.99",      "#4CAF50"),
    ("Win Rate",       "53.4%",     "#FFD700"),
    ("Max Drawdown",   "8.13%",     "#FF9800"),
    ("DD Duration",    "27 дней",   "#FF9800"),
    ("Trades (total)", "251",       "#AAA"),
    ("Market BH",      "-38.06%",   "#F44336"),
]

ax_m.set_title("SUMMARY METRICS\n2025-01-01 → 2026-03-24",
               color="white", fontsize=10, fontweight="bold")

for i, (name, val, color) in enumerate(metrics):
    y = 0.92 - i * 0.072
    ax_m.text(0.0, y, name + ":", color="#AAA", fontsize=9,
              transform=ax_m.transAxes, va="top")
    ax_m.text(1.0, y, val, color=color, fontsize=9, fontweight="bold",
              transform=ax_m.transAxes, ha="right", va="top")

# Разделитель
ax_m.plot([0, 1], [0.05, 0.05], color="#444", lw=0.7, transform=ax_m.transAxes)

plt.savefig(OUTPUT, dpi=150, bbox_inches="tight", facecolor="#1A1A2E")
plt.close()
print(f"✅ Диаграмма таргетов: {OUTPUT}")
