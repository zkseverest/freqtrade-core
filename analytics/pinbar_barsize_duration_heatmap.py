"""
PinBar barsize × duration heatmap analysis
==========================================
Загружает результаты бэктеста bot12_v3, джойнит с OHLCV 1h данными,
строит тепловые карты:
  - WR% по (bar_size_bin × duration_bin)
  - Avg profit% по (bar_size_bin × duration_bin)
  - Count по (bar_size_bin × duration_bin)
  - Profit Factor по (bar_size_bin × duration_bin)

Запуск: python analytics/pinbar_barsize_duration_heatmap.py
"""

import zipfile
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

# ── Пути ────────────────────────────────────────────────────────────────────
RESULTS_DIR   = Path("user-data-ai/backtest_results")
DATA_DIR      = Path("user-data-ai/data/binance/futures")
OUTPUT_DIR    = Path("analytics")

LAST_RESULT   = json.loads((RESULTS_DIR / ".last_result.json").read_text())["latest_backtest"]
RESULT_ZIP    = RESULTS_DIR / LAST_RESULT

# ── Загрузка сделок из ZIP ───────────────────────────────────────────────────
print(f"Загружаю результаты: {RESULT_ZIP.name}")

with zipfile.ZipFile(RESULT_ZIP) as z:
    names = z.namelist()
    # ищем файл без .meta
    result_file = next(n for n in names if n.endswith(".json") and "meta" not in n)
    with z.open(result_file) as f:
        bt_data = json.load(f)

# Достаём сделки первой стратегии
strategy_key = list(bt_data["strategy"].keys())[0]
print(f"Стратегия: {strategy_key}")

raw_trades = bt_data["strategy"][strategy_key]["trades"]
trades = pd.DataFrame(raw_trades)

print(f"Всего сделок: {len(trades)}")

# Базовые колонки
trades["open_date"]  = pd.to_datetime(trades["open_date"], utc=True)
trades["close_date"] = pd.to_datetime(trades["close_date"], utc=True)
trades["duration_h"] = trades["trade_duration"] / 60  # минуты → часы
trades["profit_pct"] = trades["profit_ratio"] * 100

# ── Загрузка OHLCV 1h для всех пар ───────────────────────────────────────────
print("Загружаю OHLCV 1h данные...")

ohlcv_map: dict[str, pd.DataFrame] = {}
pairs = trades["pair"].unique()

for pair in pairs:
    # BTC/USDT:USDT → BTC_USDT_USDT-1h-futures.feather
    safe = pair.replace("/", "_").replace(":", "_")
    fname = DATA_DIR / f"{safe}-1h-futures.feather"
    if fname.exists():
        df = pd.read_feather(fname)
        df["date"] = pd.to_datetime(df["date"], utc=True)
        df = df.set_index("date").sort_index()
        ohlcv_map[pair] = df
    else:
        print(f"  Нет данных: {fname.name}")

print(f"Загружено {len(ohlcv_map)} пар")

# ── Подтягиваем bar_size для каждой сделки ───────────────────────────────────
print("Рассчитываю bar_size для сигнальной свечи...")

bar_sizes = []
for _, row in trades.iterrows():
    pair      = row["pair"]
    open_date = row["open_date"]
    df        = ohlcv_map.get(pair)

    if df is None or df.empty:
        bar_sizes.append(np.nan)
        continue

    # Сигнальная свеча — та что закрылась перед входом
    # При лимитном входе open_date ≈ момент подачи ордера (после close сигнальной свечи)
    # Берём свечу, закрывшуюся ДО open_date (включительно)
    idx = df.index.searchsorted(open_date, side="right") - 1
    if idx < 0 or idx >= len(df):
        bar_sizes.append(np.nan)
        continue

    candle = df.iloc[idx]
    bar_size_pct = (candle["high"] - candle["low"]) / (candle["close"] + 1e-9)
    bar_sizes.append(bar_size_pct * 100)  # в процентах

trades["bar_size_pct"] = bar_sizes
trades = trades.dropna(subset=["bar_size_pct"])
print(f"Сделок после join: {len(trades)}")

# ── Создаём бины ─────────────────────────────────────────────────────────────
# Bar size bins: 0-0.5, 0.5-1, 1-1.5, 1.5-2, 2-2.5, 2.5-3, 3-3.5, 3.5-4, 4-4.5, 4.5-5, 5-5.5, 5.5-6, 6-6.5, 6.5-7, >7
bar_bins   = [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 100]
bar_labels = ["0–0.5", "0.5–1", "1–1.5", "1.5–2", "2–2.5", "2.5–3",
              "3–3.5", "3.5–4", "4–4.5", "4.5–5", "5–5.5", "5.5–6",
              "6–6.5", "6.5–7", ">7"]

# Duration bins: 0-4, 4-8, 8-12, 12-16, 16-20, 20-24, 24-32, 32-48, 48+
dur_bins   = [0, 4, 8, 12, 16, 20, 24, 32, 48, 9999]
dur_labels = ["0–4h", "4–8h", "8–12h", "12–16h", "16–20h", "20–24h", "24–32h", "32–48h", "48h+"]

trades["bar_bin"] = pd.cut(trades["bar_size_pct"], bins=bar_bins,
                            labels=bar_labels, right=False)
trades["dur_bin"] = pd.cut(trades["duration_h"],   bins=dur_bins,
                            labels=dur_labels, right=False)

trades["win"] = (trades["profit_ratio"] > 0).astype(int)

# ── Агрегация ─────────────────────────────────────────────────────────────────
grouped = trades.groupby(["bar_bin", "dur_bin"], observed=True)

wr_pivot    = grouped["win"].mean().unstack("dur_bin") * 100
count_pivot = grouped["win"].count().unstack("dur_bin")
profit_pivot = grouped["profit_pct"].mean().unstack("dur_bin")

# Profit Factor: sum(profit_pos) / abs(sum(profit_neg))
def profit_factor(x):
    pos = x[x > 0].sum()
    neg = abs(x[x < 0].sum())
    return pos / neg if neg > 0 else np.nan

pf_pivot = grouped["profit_pct"].apply(profit_factor).unstack("dur_bin")

# Оставляем только строки/столбцы с достаточным числом сделок
MIN_TRADES = 5
wr_pivot_masked    = wr_pivot.where(count_pivot >= MIN_TRADES)
profit_pivot_masked = profit_pivot.where(count_pivot >= MIN_TRADES)
pf_pivot_masked    = pf_pivot.where(count_pivot >= MIN_TRADES)

# ── ВИЗУАЛИЗАЦИЯ ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(22, 16))
fig.suptitle(
    f"PinBarFreqAI_bot12_v3 — Кластерный анализ: Bar Size × Trade Duration\n"
    f"n={len(trades):,} сделок | 2025 | 31 пара | (серый = n < {MIN_TRADES})",
    fontsize=14, fontweight="bold", y=0.98,
)

cmap_wr     = "RdYlGn"
cmap_profit = "RdYlGn"
cmap_count  = "Blues"
cmap_pf     = "RdYlGn"

def draw_heatmap(ax, data, title, fmt, cmap, vmin=None, vmax=None, center=None):
    mask = data.isna()
    sns.heatmap(
        data, ax=ax, mask=mask,
        cmap=cmap, annot=True, fmt=fmt,
        vmin=vmin, vmax=vmax, center=center,
        linewidths=0.5, linecolor="#333333",
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 8},
    )
    # Серый для NaN
    ax.patch.set_facecolor("#404040")
    ax.set_facecolor("#404040")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("Длительность сделки", fontsize=9)
    ax.set_ylabel("Размер пин-бара (H-L / close, %)", fontsize=9)
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.tick_params(axis="y", rotation=0,  labelsize=8)

# 1. Win Rate %
draw_heatmap(
    axes[0, 0], wr_pivot_masked,
    "Win Rate (%)",
    ".0f", cmap_wr, vmin=30, vmax=80, center=50,
)

# 2. Avg Profit %
draw_heatmap(
    axes[0, 1], profit_pivot_masked,
    "Avg Profit (% на сделку)",
    ".1f", cmap_profit, center=0,
)

# 3. Count
draw_heatmap(
    axes[1, 0], count_pivot.astype(float).replace(0, np.nan),
    "Количество сделок (n)",
    ".0f", cmap_count,
)

# 4. Profit Factor
draw_heatmap(
    axes[1, 1], pf_pivot_masked,
    "Profit Factor",
    ".1f", cmap_pf, vmin=0.5, vmax=4.0, center=1.0,
)

plt.tight_layout(rect=[0, 0, 1, 0.97])

out_path = OUTPUT_DIR / "pinbar_v3_barsize_duration_heatmap.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
print(f"\nСохранено: {out_path}")
plt.close()

# ── Дополнительно: маржинальный анализ по bar_size ───────────────────────────
fig2, axes2 = plt.subplots(1, 3, figsize=(20, 6))
fig2.suptitle("PinBarFreqAI_bot12_v3 — Маргинальный анализ по размеру пин-бара",
              fontsize=13, fontweight="bold")

bar_agg = trades.groupby("bar_bin", observed=True).agg(
    n=("win", "count"),
    wr=("win", "mean"),
    avg_profit=("profit_pct", "mean"),
    pf=("profit_pct", profit_factor),
).reset_index()
bar_agg["wr"] *= 100

colors_wr = ["#e74c3c" if w < 50 else "#2ecc71" for w in bar_agg["wr"]]
colors_pf = ["#e74c3c" if p < 1.0 else "#2ecc71" for p in bar_agg["pf"]]

# WR по barsize
axes2[0].bar(range(len(bar_agg)), bar_agg["wr"], color=colors_wr, edgecolor="white", linewidth=0.5)
axes2[0].axhline(50, color="white", linestyle="--", linewidth=1, alpha=0.5)
axes2[0].set_xticks(range(len(bar_agg)))
axes2[0].set_xticklabels(bar_agg["bar_bin"].astype(str), rotation=45, ha="right", fontsize=8)
axes2[0].set_title("Win Rate % по размеру бара", fontsize=10)
axes2[0].set_ylabel("WR %")
for i, (wr, n) in enumerate(zip(bar_agg["wr"], bar_agg["n"])):
    axes2[0].text(i, wr + 0.5, f"{wr:.0f}%\nn={n}", ha="center", va="bottom", fontsize=7)

# Profit Factor по barsize
axes2[1].bar(range(len(bar_agg)), bar_agg["pf"].fillna(0), color=colors_pf, edgecolor="white", linewidth=0.5)
axes2[1].axhline(1.0, color="white", linestyle="--", linewidth=1, alpha=0.5)
axes2[1].set_xticks(range(len(bar_agg)))
axes2[1].set_xticklabels(bar_agg["bar_bin"].astype(str), rotation=45, ha="right", fontsize=8)
axes2[1].set_title("Profit Factor по размеру бара", fontsize=10)
axes2[1].set_ylabel("Profit Factor")
for i, pf in enumerate(bar_agg["pf"].fillna(0)):
    axes2[1].text(i, pf + 0.02, f"{pf:.2f}", ha="center", va="bottom", fontsize=7)

# Count по barsize
axes2[2].bar(range(len(bar_agg)), bar_agg["n"], color="#3498db", edgecolor="white", linewidth=0.5)
axes2[2].set_xticks(range(len(bar_agg)))
axes2[2].set_xticklabels(bar_agg["bar_bin"].astype(str), rotation=45, ha="right", fontsize=8)
axes2[2].set_title("Количество сделок по размеру бара", fontsize=10)
axes2[2].set_ylabel("n сделок")
for i, n in enumerate(bar_agg["n"]):
    axes2[2].text(i, n + 5, str(n), ha="center", va="bottom", fontsize=7)

for ax in axes2:
    ax.set_facecolor("#1e1e2e")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#555555")

fig2.patch.set_facecolor("#1a1a2e")
plt.tight_layout()
out2 = OUTPUT_DIR / "pinbar_v3_barsize_marginal.png"
plt.savefig(out2, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
print(f"Сохранено: {out2}")
plt.close()

# ── Печатаем топ-10 ячеек по Profit Factor ───────────────────────────────────
print("\nТоп-10 ячеек (bar_size × duration) по Profit Factor:")
pf_long = (
    pf_pivot_masked.stack()
    .reset_index()
    .rename(columns={0: "pf", "bar_bin": "bar_size", "dur_bin": "duration"})
    .dropna()
    .sort_values("pf", ascending=False)
)
count_long = (
    count_pivot.stack()
    .reset_index()
    .rename(columns={0: "n", "bar_bin": "bar_size", "dur_bin": "duration"})
)
top_df = pf_long.merge(count_long, on=["bar_size", "duration"]).head(10)
print(top_df.to_string(index=False))

print("\nГотово!")
