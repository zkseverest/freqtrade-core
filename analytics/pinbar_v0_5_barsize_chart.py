"""
PinBarFreqAI v0_5 — Распределение P&L по размеру пин-бара на сигнальной свече.

Метрики размера (для каждой сделки):
  - bar_range_pct  : (high - low) / low * 100  — полный диапазон свечи (ось X)
  - signal_wick_pct: длина сигнальной тени / low * 100
  - body_pct       : |close - open| / low * 100

Формат: горизонтальные бары, ось Y = бины размера (шаг 0.5%),
левые бары (красные) = убыточные, правые (зелёные) = прибыльные,
подпись: WR% и n= на каждом бине.
"""

import zipfile, json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ─── ПУТИ ────────────────────────────────────────────────────────────────────
BT_ZIP  = Path("/home/dev/trade/user-data-ai/backtest_results/backtest-result-2026-04-20_13-49-08.zip")
BT_JSON = "backtest-result-2026-04-20_13-49-08.json"
DATA_DIR = Path("/home/dev/trade/user-data-ai/data/binance/futures")
OUT_PNG  = Path("/home/dev/trade/analytics/pinbar_v0_5_barsize_chart.png")

# ─── ЗАГРУЗКА СДЕЛОК ─────────────────────────────────────────────────────────
print("Загрузка сделок...")
with zipfile.ZipFile(BT_ZIP) as z:
    data   = json.loads(z.read(BT_JSON))
    trades = data["strategy"]["PinBarFreqAI_v0_5"]["trades"]

df_trades = pd.DataFrame(trades)
df_trades["open_dt"] = pd.to_datetime(df_trades["open_date"], utc=True).dt.floor("h")
df_trades["profit_pct"] = df_trades["profit_ratio"] * 100
df_trades["pair_norm"]  = df_trades["pair"].str.replace("/", "_").str.replace(":", "_")
print(f"  {len(df_trades)} сделок, пары: {df_trades['pair_norm'].nunique()}")

# ─── ЗАГРУЗКА OHLCV И ПОИСК СВЕЧИ ВХОДА ────────────────────────────────────
print("Загрузка OHLCV (1h)...")

rows = []
missing = 0

for pair_norm, grp in df_trades.groupby("pair_norm"):
    fpath = DATA_DIR / f"{pair_norm}-1h-futures.feather"
    if not fpath.exists():
        print(f"  [!] Нет файла: {fpath.name}")
        missing += len(grp)
        continue

    ohlcv = pd.read_feather(fpath)
    # Стандартные колонки freqtrade: date, open, high, low, close, volume
    ohlcv["date"] = pd.to_datetime(ohlcv["date"], utc=True)
    ohlcv = ohlcv.set_index("date")

    for _, trade in grp.iterrows():
        # Сигнальная свеча — ПРЕДЫДУЩАЯ (T-1): вход на открытии следующей свечи
        ts = trade["open_dt"] - pd.Timedelta(hours=1)
        if ts not in ohlcv.index:
            missing += 1
            continue

        candle = ohlcv.loc[ts]
        o, h, l, c = float(candle["open"]), float(candle["high"]), \
                     float(candle["low"]),  float(candle["close"])
        ref = (h + l) / 2  # середина свечи как база

        # Размер свечи
        bar_range_pct   = (h - l) / l * 100

        # Тело и тени
        body_size       = abs(c - o)
        body_pct        = body_size / l * 100
        upper_wick      = h - max(o, c)
        lower_wick      = min(o, c) - l

        is_short = bool(trade["is_short"])
        # Сигнальная тень: для лонга (bullish pin) — нижняя тень; для шорта — верхняя
        signal_wick     = lower_wick if not is_short else upper_wick
        opposite_wick   = upper_wick if not is_short else lower_wick
        signal_wick_pct = signal_wick / l * 100

        # Соотношение: сигнальная тень / диапазон
        wick_to_range   = signal_wick / (h - l) if (h - l) > 0 else 0

        rows.append({
            "bar_range_pct":   bar_range_pct,
            "signal_wick_pct": signal_wick_pct,
            "body_pct":        body_pct,
            "wick_to_range":   wick_to_range,
            "profit_pct":      trade["profit_pct"],
            "is_win":          trade["profit_pct"] > 0,
            "is_short":        is_short,
        })

df = pd.DataFrame(rows)
print(f"  Совпало: {len(df)}, пропущено: {missing}")

# ─── ПОСТРОЕНИЕ ДИАГРАММЫ ─────────────────────────────────────────────────────
def make_barsize_chart(df, size_col, bin_step, title, out_path, x_label):
    """
    Горизонтальная диаграмма P&L по размеру бара.
    Зелёные бары вправо = сумма P&L прибыльных сделок.
    Красные бары влево  = сумма P&L убыточных сделок.
    """
    # Определяем границы бинов
    vmin = max(0.0, np.floor(df[size_col].min() / bin_step) * bin_step)
    vmax = np.ceil(df[size_col].quantile(0.99) / bin_step) * bin_step  # 99-й перцентиль

    bins  = np.arange(vmin, vmax + bin_step, bin_step)
    labels = [f"{b:.1f}–{b+bin_step:.1f}%" for b in bins[:-1]]

    df["bin"] = pd.cut(df[size_col], bins=bins, labels=labels, right=False)
    df_f = df.dropna(subset=["bin"])

    # Агрегируем
    records = []
    for lbl in labels:
        grp = df_f[df_f["bin"] == lbl]
        if len(grp) == 0:
            continue
        wins   = grp[grp["is_win"]]
        losses = grp[~grp["is_win"]]
        records.append({
            "bin":       lbl,
            "n":         len(grp),
            "wr":        len(wins) / len(grp) * 100,
            "sum_win":   wins["profit_pct"].sum(),
            "sum_loss":  losses["profit_pct"].sum(),
        })

    agg = pd.DataFrame(records)
    if agg.empty:
        print("Нет данных для диаграммы!")
        return

    # Только бины с n >= 3
    agg = agg[agg["n"] >= 3].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(14, max(8, len(agg) * 0.55)))
    fig.patch.set_facecolor("#0d0d0d")
    ax.set_facecolor("#0d0d0d")

    y_pos = np.arange(len(agg))

    for i, row in agg.iterrows():
        # Прибыльный бар (вправо, зелёный)
        if row["sum_win"] > 0:
            ax.barh(i, row["sum_win"], color="#2ecc71", height=0.6, left=0)
            ax.text(row["sum_win"] + 1, i, f"WR {row['wr']:.0f}%  n={row['n']:.0f}",
                    va="center", ha="left", color="white", fontsize=9)
        else:
            ax.text(1, i, f"WR {row['wr']:.0f}%  n={row['n']:.0f}",
                    va="center", ha="left", color="white", fontsize=9)

        # Убыточный бар (влево, красный)
        if row["sum_loss"] < 0:
            ax.barh(i, row["sum_loss"], color="#e74c3c", height=0.6, left=0)
            ax.text(row["sum_loss"] - 1, i, f"{row['sum_loss']:.0f}%",
                    va="center", ha="right", color="#e74c3c", fontsize=9,
                    fontweight="bold")

    # Вертикальная линия x=0
    ax.axvline(0, color="white", linewidth=0.8, alpha=0.7)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(agg["bin"], color="white", fontsize=9)
    ax.set_xlabel(x_label, color="white", fontsize=10)
    ax.set_title(title, color="white", fontsize=13, fontweight="bold", pad=12)

    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")
    ax.xaxis.label.set_color("white")

    legend_handles = [
        mpatches.Patch(color="#2ecc71", label="Прибыльные (сумма P&L)"),
        mpatches.Patch(color="#e74c3c", label="Убыточные (сумма P&L)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right",
              facecolor="#1a1a1a", edgecolor="#555", labelcolor="white", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Сохранено: {out_path}")


# ─── 1. ПОЛНЫЙ ДИАПАЗОН СВЕЧИ ────────────────────────────────────────────────
print("\nДиаграмма 1: по полному диапазону свечи...")
make_barsize_chart(
    df.copy(),
    size_col  = "bar_range_pct",
    bin_step  = 0.5,
    title     = "PinBarFreqAI_v0_5 — P&L по размеру пин-бара (диапазон H–L, шаг 0.5%)",
    out_path  = OUT_PNG,
    x_label   = "Суммарный P&L (%)   ←убытки | прибыль→",
)

# ─── 2. СИГНАЛЬНАЯ ТЕНЬ ──────────────────────────────────────────────────────
print("Диаграмма 2: по длине сигнальной тени...")
make_barsize_chart(
    df.copy(),
    size_col  = "signal_wick_pct",
    bin_step  = 0.25,
    title     = "PinBarFreqAI_v0_5 — P&L по длине сигнальной тени (шаг 0.25%)",
    out_path  = OUT_PNG.parent / "pinbar_v0_5_wick_chart.png",
    x_label   = "Суммарный P&L (%)   ←убытки | прибыль→",
)

print("\nГотово!")
print(f"Статистика по диапазонам:")
print(df["bar_range_pct"].describe().round(2))
