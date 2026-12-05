"""
Filter Simulator — оффлайн перебор стратегий фильтра на готовых предсказаниях v7_n12.

Использует:
  - готовые predictions из models/ppr_1h_atr_v9_sw5x_2025/backtesting_predictions/
  - реальные исходы TP/SL First-Hit (как в стратегии: N=12, TP=2×ATR, SL=1×ATR)
  - PPR маску с истории цен

Симулирует разные фильтры за секунды без переобучения.

Каждая "сделка" = бинарный исход:
  WIN  = +RR (=2 в ATR-единицах)
  LOSS = -1
  PF = total_wins / total_losses = wins*2 / losses*1
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ──────────────────────────────────────────────────────────────────────────
# Конфиг
# ──────────────────────────────────────────────────────────────────────────
MODEL_DIR = Path("/home/dev/trade/user-data-ai/models/ppr_1h_atr_v9_sw5x_2025")
PRED_DIR  = MODEL_DIR / "backtesting_predictions"
DATA_DIR  = Path("/home/dev/trade/user-data-ai/data/binance/futures")
OUT_DIR   = Path("/home/dev/trade/analytics/filter_simulator_v9_sw5x")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_BARS = 12      # окно TP/SL First-Hit
TP_K   = 2.0
SL_K   = 1.0
RR     = TP_K / SL_K  # для PF расчёта

PAIRS = [
    "BTC","ETH","BNB","XRP","DOGE","DOT","AAVE","SOL","ADA","1000SHIB",
    "IOTA","NEAR","ZEC","FIL","TON","SUI","QTUM","SUSHI","HBAR","1INCH",
    "AVAX","EGLD","BAND","ATOM","BCH","XMR","LINK","TAO","ARPA","LTC","OP",
]
START = pd.Timestamp("2025-01-01", tz="UTC")
END   = pd.Timestamp("2026-01-01", tz="UTC")


# ──────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────
def atr_pandas(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([h-l, (h-pc).abs(), (l-pc).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def load_pair_data(pair: str) -> pd.DataFrame:
    """Загружает OHLCV + считает PPR + считает реальные исходы TP/SL."""
    p = DATA_DIR / f"{pair}_USDT_USDT-1h-futures.feather"
    df = pd.read_feather(p)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df[(df["date"] >= START - pd.Timedelta(days=5)) & (df["date"] < END + pd.Timedelta(days=2))].reset_index(drop=True)

    # PPR маска
    for c in ["open","high","low","close"]:
        df[f"prev_{c}"]  = df[c].shift(1)
        df[f"prev2_{c}"] = df[c].shift(2)

    df["ppr_long"] = (
        (df["prev_close"] < df["prev_open"])
        & (df["prev_low"]  < df["prev2_low"])
        & (df["close"]     > df["open"])
        & (df["close"]     > df["prev_high"])
        & (df["low"]       >= df["prev_low"])
    )
    df["ppr_short"] = (
        (df["prev_close"] > df["prev_open"])
        & (df["prev_high"] > df["prev2_high"])
        & (df["close"]     < df["open"])
        & (df["close"]     < df["prev_low"])
        & (df["high"]      <= df["prev_high"])
    )

    df["atr14"] = atr_pandas(df, 14)
    close = df["close"].values
    high  = df["high"].values
    low   = df["low"].values
    atr   = df["atr14"].values
    n_rows = len(close)
    y_long  = np.full(n_rows, np.nan, dtype=np.float32)
    y_short = np.full(n_rows, np.nan, dtype=np.float32)

    for i in range(n_rows - N_BARS):
        a = atr[i]
        if np.isnan(a) or a <= 0: continue
        entry = close[i]
        tp_l = entry + TP_K*a; sl_l = entry - SL_K*a
        tp_s = entry - TP_K*a; sl_s = entry + SL_K*a
        fh = high[i+1:i+1+N_BARS]; fl = low[i+1:i+1+N_BARS]

        tl = np.where(fh >= tp_l)[0]; sl = np.where(fl <= sl_l)[0]
        if len(tl) and len(sl): y_long[i]  = 1.0 if tl[0] < sl[0] else 0.0
        elif len(tl):           y_long[i]  = 1.0
        else:                   y_long[i]  = 0.0

        ts = np.where(fl <= tp_s)[0]; ss = np.where(fh >= sl_s)[0]
        if len(ts) and len(ss): y_short[i] = 1.0 if ts[0] < ss[0] else 0.0
        elif len(ts):           y_short[i] = 1.0
        else:                   y_short[i] = 0.0

    df["y_long"]  = y_long
    df["y_short"] = y_short
    return df[["date","ppr_long","ppr_short","y_long","y_short"]]


def load_predictions(pair: str) -> pd.DataFrame:
    """Объединяет все backtesting prediction файлы по паре."""
    files = sorted(PRED_DIR.glob(f"cb_{pair.lower()}_*_prediction.feather"))
    if not files: return pd.DataFrame()
    parts = [pd.read_feather(f) for f in files]
    df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["date"])
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df.sort_values("date").reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────
# Расчёт фильтров
# ──────────────────────────────────────────────────────────────────────────
def add_filter_columns(df: pd.DataFrame, side: str, lookback_hours: int = 720) -> pd.DataFrame:
    """
    Добавляет:
      - rolling_qXX columns: 80/85/90/95% перцентили за последние lookback часов
      - rolling_mean, rolling_std: для z-score
    """
    p_col = f"&-tp_{side}"
    out = df.copy()

    # Rolling quantile (только прошлое, без будущего)
    for q in [0.70, 0.80, 0.85, 0.90, 0.95]:
        out[f"q{int(q*100)}_{side}"] = out[p_col].rolling(lookback_hours, min_periods=200).quantile(q)

    # Rolling mean/std (z-score)
    out[f"rmean_{side}"] = out[p_col].rolling(lookback_hours, min_periods=200).mean()
    out[f"rstd_{side}"]  = out[p_col].rolling(lookback_hours, min_periods=200).std()
    return out


def simulate_filter(merged: pd.DataFrame, side: str, filter_spec: dict) -> dict:
    """
    Симулирует одну стратегию фильтра на одной паре.
    filter_spec: {'type': 'fixed'|'top_k'|'zscore', 'value': float}
    Возвращает {trades, wins, losses, pf, wr, profit, expectancy}
    """
    p_col = f"&-tp_{side}"
    y_col = f"y_{side}"
    ppr_col = f"ppr_{side}"

    df = merged.dropna(subset=[p_col, y_col, ppr_col]).copy()
    df = df[df[ppr_col].astype(bool)]   # только PPR-бары

    if filter_spec["type"] == "fixed":
        mask = df[p_col] >= filter_spec["value"]
    elif filter_spec["type"] == "top_k":
        col = f"q{int((1-filter_spec['value'])*100)}_{side}"
        if col not in df.columns:
            return {"trades": 0, "pf": np.nan, "wr": np.nan, "profit": 0, "wins":0, "losses":0}
        mask = df[p_col] >= df[col]
    elif filter_spec["type"] == "zscore":
        z = (df[p_col] - df[f"rmean_{side}"]) / (df[f"rstd_{side}"] + 1e-9)
        mask = z >= filter_spec["value"]
    else:
        raise ValueError(filter_spec["type"])

    selected = df[mask]
    n = len(selected)
    if n == 0:
        return {"trades": 0, "pf": np.nan, "wr": np.nan, "profit": 0, "wins":0, "losses":0,
                "expectancy": np.nan}

    wins   = int(selected[y_col].sum())
    losses = n - wins
    win_profit  = wins * TP_K
    loss_profit = losses * SL_K
    pf = win_profit / loss_profit if losses > 0 else (np.inf if wins>0 else np.nan)
    wr = wins / n
    profit = win_profit - loss_profit   # в ATR-единицах
    expectancy = profit / n
    return {
        "trades": n, "wins": wins, "losses": losses,
        "pf": pf, "wr": wr, "profit": profit, "expectancy": expectancy
    }


# ──────────────────────────────────────────────────────────────────────────
# Главный цикл
# ──────────────────────────────────────────────────────────────────────────
FILTER_SPECS = []
# Фиксированные пороги
for thr in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
    FILTER_SPECS.append((f"fixed_{thr:.2f}", {"type": "fixed", "value": thr}))
# Rolling top-K
for top in [0.30, 0.20, 0.15, 0.10, 0.05]:
    FILTER_SPECS.append((f"top_{int(top*100)}%", {"type": "top_k", "value": top}))
# Z-score
for k in [0.5, 1.0, 1.5, 2.0]:
    FILTER_SPECS.append((f"z{k:.1f}", {"type": "zscore", "value": k}))


def analyze_all():
    pair_data = {}     # pair → merged df (ppr, y, prediction, filter cols)
    print("Загрузка данных и предсказаний...")
    for pair in PAIRS:
        ohlcv = load_pair_data(pair)
        preds = load_predictions(pair)
        if preds.empty:
            print(f"  {pair}: нет предсказаний")
            continue
        merged = preds.merge(ohlcv, on="date", how="inner")
        merged = merged[(merged["date"] >= START) & (merged["date"] < END)].reset_index(drop=True)
        # rolling фичи фильтра
        merged = add_filter_columns(merged, "long")
        merged = add_filter_columns(merged, "short")
        pair_data[pair] = merged
        n_ppr_l = int(merged["ppr_long"].sum())
        n_ppr_s = int(merged["ppr_short"].sum())
        print(f"  {pair}: PPR long={n_ppr_l}, short={n_ppr_s}")

    # Симуляция всех фильтров
    rows = []
    print("\nСимуляция фильтров...")
    for filter_name, spec in FILTER_SPECS:
        for side in ["long", "short"]:
            agg = {"trades":0, "wins":0, "losses":0, "profit":0.0, "pf_pairs":[]}
            pair_stats = {}
            for pair, merged in pair_data.items():
                r = simulate_filter(merged, side, spec)
                agg["trades"] += r["trades"]
                agg["wins"]   += r["wins"]
                agg["losses"] += r["losses"]
                agg["profit"] += r["profit"]
                if r["trades"] >= 5: agg["pf_pairs"].append(r["pf"])
                pair_stats[pair] = r

            wr = agg["wins"]/agg["trades"] if agg["trades"]>0 else 0
            pf = agg["wins"]*TP_K / (agg["losses"]*SL_K) if agg["losses"]>0 else np.inf
            rows.append({
                "filter": filter_name, "side": side,
                "trades": agg["trades"], "wr": wr, "pf": pf,
                "profit_atr": agg["profit"],
                "expectancy": agg["profit"]/agg["trades"] if agg["trades"]>0 else 0,
                "pairs_pf>=1.5": sum(1 for p in agg["pf_pairs"] if not np.isinf(p) and p>=1.5),
                "pairs_pf>=2.0": sum(1 for p in agg["pf_pairs"] if not np.isinf(p) and p>=2.0),
                "pairs_with_trades>=20": sum(1 for p in pair_stats.values() if p["trades"]>=20),
                "pair_stats": pair_stats,
            })

    return pd.DataFrame(rows), pair_data


def report(df: pd.DataFrame):
    # Summary table
    summary = df[["filter","side","trades","wr","pf","expectancy",
                  "pairs_pf>=1.5","pairs_pf>=2.0","pairs_with_trades>=20"]].copy()
    summary["wr"] = summary["wr"].apply(lambda x: f"{x*100:.0f}%")
    summary["pf"] = summary["pf"].apply(lambda x: f"{x:.2f}")
    summary["expectancy"] = summary["expectancy"].apply(lambda x: f"{x:+.3f}")
    summary.to_csv(OUT_DIR/"summary.csv", index=False)

    print("\n" + "="*100)
    print("РЕЗУЛЬТАТЫ — ТОП по expectancy (с фильтром trades >= 50 на сторону)")
    print("="*100)
    df["pf_num"] = df["pf"].apply(lambda x: 999 if np.isinf(x) else x)
    top = df[df["trades"]>=50].sort_values("expectancy", ascending=False).head(20)
    print(f"{'filter':<14} {'side':<5} {'trades':>7} {'WR%':>6} {'PF':>6} {'EV/tr':>7} "
          f"{'PF≥1.5':>7} {'PF≥2.0':>7} {'tr≥20':>6}")
    for _, r in top.iterrows():
        pf_str = "inf" if np.isinf(r["pf"]) else f"{r['pf']:.2f}"
        print(f"{r['filter']:<14} {r['side']:<5} {r['trades']:>7d} "
              f"{r['wr']*100:>5.1f}% {pf_str:>6} {r['expectancy']:>+7.3f} "
              f"{int(r['pairs_pf>=1.5']):>7d} {int(r['pairs_pf>=2.0']):>7d} {int(r['pairs_with_trades>=20']):>6d}")

    return df


def plot_heatmap_pf(df: pd.DataFrame):
    """Heatmap PF: filter (rows) × side (cols)."""
    pivot = df.pivot_table(index="filter", columns="side",
                            values="pf", aggfunc="first").reindex(
        [f[0] for f in FILTER_SPECS])
    pivot_v = pivot.copy()
    pivot_v = pivot_v.where(~np.isinf(pivot_v), 5.0)  # cap для отображения

    fig, ax = plt.subplots(figsize=(6, 8))
    fig.patch.set_facecolor("#0e1117")
    im = ax.imshow(pivot_v.values, cmap="RdYlGn", vmin=0.6, vmax=2.0, aspect="auto")
    ax.set_yticks(range(len(pivot.index))); ax.set_yticklabels(pivot.index, color="white", fontsize=10)
    ax.set_xticks(range(len(pivot.columns))); ax.set_xticklabels(pivot.columns, color="white", fontsize=11)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            v = pivot.iloc[i,j]
            txt = "inf" if np.isinf(v) else f"{v:.2f}"
            ax.text(j, i, txt, ha="center", va="center",
                    color="black" if 0.9<pivot_v.iloc[i,j]<1.6 else "white", fontsize=9)
    ax.set_title("Profit Factor по фильтрам (PPR bars)", color="white", pad=10)
    plt.colorbar(im, ax=ax, label="PF")
    plt.tight_layout()
    plt.savefig(OUT_DIR/"heatmap_pf.png", dpi=140, facecolor=fig.get_facecolor())
    plt.close()


def plot_heatmap_metric(df: pd.DataFrame, metric: str, title: str, vmin: float, vmax: float, fname: str):
    pivot = df.pivot_table(index="filter", columns="side",
                            values=metric, aggfunc="first").reindex(
        [f[0] for f in FILTER_SPECS])
    fig, ax = plt.subplots(figsize=(6, 8))
    fig.patch.set_facecolor("#0e1117")
    im = ax.imshow(pivot.values, cmap="RdYlGn", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_yticks(range(len(pivot.index))); ax.set_yticklabels(pivot.index, color="white", fontsize=10)
    ax.set_xticks(range(len(pivot.columns))); ax.set_xticklabels(pivot.columns, color="white", fontsize=11)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            v = pivot.iloc[i,j]
            ax.text(j, i, f"{v:.2f}" if abs(v)<10 else f"{v:.0f}", ha="center", va="center",
                    color="black" if vmin < v < (vmax+vmin)/2 else "white", fontsize=9)
    ax.set_title(title, color="white", pad=10)
    plt.colorbar(im, ax=ax, label=metric)
    plt.tight_layout()
    plt.savefig(OUT_DIR/fname, dpi=140, facecolor=fig.get_facecolor())
    plt.close()


if __name__ == "__main__":
    df, pair_data = analyze_all()
    df = report(df)
    plot_heatmap_pf(df)
    plot_heatmap_metric(df, "wr", "Win Rate", 0.30, 0.55, "heatmap_wr.png")
    plot_heatmap_metric(df, "trades", "Total Trades", 0, 600, "heatmap_trades.png")
    plot_heatmap_metric(df, "expectancy", "Expectancy (ATR/trade)", -0.30, 0.30, "heatmap_ev.png")
    plot_heatmap_metric(df, "pairs_pf>=1.5", "Pairs PF >= 1.5", 0, 20, "heatmap_pairs15.png")

    df.to_csv(OUT_DIR/"full_results.csv", index=False)
    print(f"\nГотово: {OUT_DIR}")
