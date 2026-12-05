"""
ML Quality Analysis для PPRFreqAI_1h_ATR (v7_n12, 2025).

Что делает:
  1. Читает все predictions из backtesting_predictions/
  2. Восстанавливает реальные исходы TP/SL First-Hit на тех же барах
  3. Считает per-pair: AUC, calibration, quantile WR, precision@K
  4. Анализирует отдельно ВСЕ бары и ТОЛЬКО PPR-бары (то что реально торгуется)
  5. Предлагает оптимальный порог per-pair по precision@K
  6. Сохраняет графики и markdown отчёт

Это offline-анализ, не меняет ни модель ни стратегию.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss


def atr_pandas(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR через pandas (talib недоступен на хосте)."""
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([h-l, (h-pc).abs(), (l-pc).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()

# ──────────────────────────────────────────────────────────────────────────
# Конфиг
# ──────────────────────────────────────────────────────────────────────────
MODEL_DIR = Path("/home/dev/trade/user-data-ai/models/ppr_1h_atr_v9_sw5x_2025")
PRED_DIR  = MODEL_DIR / "backtesting_predictions"
DATA_DIR  = Path("/home/dev/trade/user-data-ai/data/binance/futures")
OUT_DIR   = Path("/home/dev/trade/analytics/ml_quality_v9_sw5x")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Параметры таргета (как в стратегии)
N_BARS = 12     # окно 12 свечей
TP_K   = 2.0
SL_K   = 1.0
ATR_P  = 14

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
def load_ohlcv(pair: str) -> pd.DataFrame:
    p = DATA_DIR / f"{pair}_USDT_USDT-1h-futures.feather"
    df = pd.read_feather(p)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df[(df["date"] >= START - pd.Timedelta(days=5)) & (df["date"] < END + pd.Timedelta(days=2))].reset_index(drop=True)
    return df


def add_ppr_signals(df: pd.DataFrame) -> pd.DataFrame:
    """PPR паттерн как в стратегии."""
    df = df.copy()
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
    return df


def add_targets(df: pd.DataFrame, n=N_BARS, tp_k=TP_K, sl_k=SL_K) -> pd.DataFrame:
    """TP/SL First-Hit binary labels (как в стратегии)."""
    df = df.copy()
    df["atr14"] = atr_pandas(df, ATR_P)

    close = df["close"].values
    high  = df["high"].values
    low   = df["low"].values
    atr   = df["atr14"].values
    n_rows = len(close)

    y_long  = np.full(n_rows, np.nan, dtype=np.float32)
    y_short = np.full(n_rows, np.nan, dtype=np.float32)

    for i in range(n_rows - n):
        a = atr[i]
        if np.isnan(a) or a <= 0:
            continue
        entry = close[i]
        tp_l = entry + tp_k*a; sl_l = entry - sl_k*a
        tp_s = entry - tp_k*a; sl_s = entry + sl_k*a
        fh = high[i+1:i+1+n]
        fl = low[i+1:i+1+n]

        tl = np.where(fh >= tp_l)[0]
        sl = np.where(fl <= sl_l)[0]
        if len(tl) and len(sl): y_long[i]  = 1.0 if tl[0] < sl[0] else 0.0
        elif len(tl):           y_long[i]  = 1.0
        else:                   y_long[i]  = 0.0

        ts = np.where(fl <= tp_s)[0]
        ss = np.where(fh >= sl_s)[0]
        if len(ts) and len(ss): y_short[i] = 1.0 if ts[0] < ss[0] else 0.0
        elif len(ts):           y_short[i] = 1.0
        else:                   y_short[i] = 0.0

    df["y_long"]  = y_long
    df["y_short"] = y_short
    return df


def load_predictions(pair: str) -> pd.DataFrame:
    """Объединяет все backtesting prediction файлы по паре."""
    pair_lc = pair.lower()
    files = sorted(PRED_DIR.glob(f"cb_{pair_lc}_*_prediction.feather"))
    if not files:
        return pd.DataFrame()
    parts = [pd.read_feather(f) for f in files]
    df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["date"]).reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date").reset_index(drop=True)
    return df


# ──────────────────────────────────────────────────────────────────────────
# Метрики per pair
# ──────────────────────────────────────────────────────────────────────────
def quality_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """AUC, brier, base rate, метрики качества предсказания.
    XGBRegressor может выдавать < 0 или > 1 на binary target — клипуем для brier."""
    mask = ~np.isnan(y) & ~np.isnan(p)
    y = y[mask].astype(int); p = p[mask]
    if len(y) < 30 or y.sum() == 0 or y.sum() == len(y):
        return {"n": len(y), "base_rate": float(y.mean()) if len(y) else np.nan,
                "auc": np.nan, "brier": np.nan}
    p_clip = np.clip(p, 0.0, 1.0)
    return {
        "n":         int(len(y)),
        "base_rate": float(y.mean()),
        "auc":       float(roc_auc_score(y, p)),
        "brier":     float(brier_score_loss(y, p_clip)),
    }


def quantile_table(y: np.ndarray, p: np.ndarray, q=10) -> pd.DataFrame:
    """WR по децилям предсказаний — растёт ли WR с ростом вероятности?"""
    mask = ~np.isnan(y) & ~np.isnan(p)
    y = y[mask].astype(int); p = p[mask]
    if len(y) < 30:
        return pd.DataFrame()
    qs = pd.qcut(p, q, duplicates="drop")
    df = pd.DataFrame({"p": p, "y": y, "q": qs})
    out = df.groupby("q", observed=True).agg(
        n=("y","size"), wr=("y","mean"),
        p_min=("p","min"), p_max=("p","max"), p_mean=("p","mean")
    ).reset_index(drop=True)
    return out


def precision_at_topk(y: np.ndarray, p: np.ndarray, k_pct=(0.20, 0.10, 0.05, 0.02)) -> dict:
    """Precision в топ-K% самых уверенных предсказаний."""
    mask = ~np.isnan(y) & ~np.isnan(p)
    y = y[mask].astype(int); p = p[mask]
    if len(y) < 50: return {}
    order = np.argsort(-p)
    out = {}
    for k in k_pct:
        n = max(1, int(len(y)*k))
        idx = order[:n]
        out[f"top_{int(k*100)}%"] = {
            "n":    int(n),
            "wr":   float(y[idx].mean()),
            "thr":  float(p[idx[-1]]),  # порог вероятности для этого K
        }
    return out


def suggest_threshold(y: np.ndarray, p: np.ndarray, rr=2.0) -> dict:
    """
    Оптимальный порог = тот при котором precision максимизирует EV.
    EV = WR*rr - (1-WR)*1 >0  ⇔  WR > 1/(1+rr) = 0.333 (для rr=2)
    Ищем порог где precision максимально превышает breakeven.
    """
    mask = ~np.isnan(y) & ~np.isnan(p)
    y = y[mask].astype(int); p = p[mask]
    if len(y) < 100: return {}

    be = 1.0/(1.0+rr)
    thrs = np.linspace(0.05, 0.95, 19)
    rows = []
    for t in thrs:
        sel = p >= t
        n = int(sel.sum())
        if n < 5: continue
        wr = float(y[sel].mean())
        ev = wr*rr - (1-wr)*1.0   # ожидаемая прибыль на сделку (в ATR)
        rows.append({"thr": float(t), "n": n, "wr": wr, "ev": ev, "edge": wr-be})
    if not rows: return {}
    rows_df = pd.DataFrame(rows)
    # выбираем порог с лучшим total EV (ev * n)
    rows_df["total_ev"] = rows_df["ev"] * rows_df["n"]
    best = rows_df.loc[rows_df["total_ev"].idxmax()].to_dict()
    return {"best": best, "table": rows_df}


# ──────────────────────────────────────────────────────────────────────────
# Per-pair analysis + plots
# ──────────────────────────────────────────────────────────────────────────
def analyze_pair(pair: str) -> dict:
    print(f"\n=== {pair} ===")
    ohlcv = load_ohlcv(pair)
    ohlcv = add_ppr_signals(ohlcv)
    ohlcv = add_targets(ohlcv)

    preds = load_predictions(pair)
    if preds.empty:
        print(f"  нет предсказаний"); return {}

    # merge на dates
    merged = preds.merge(
        ohlcv[["date","ppr_long","ppr_short","y_long","y_short"]],
        on="date", how="inner"
    )
    merged = merged[(merged["date"] >= START) & (merged["date"] < END)].reset_index(drop=True)
    if merged.empty:
        print(f"  пустой merge"); return {}

    results = {"pair": pair, "n_bars": len(merged)}

    for side in ["long", "short"]:
        y_col, p_col = f"y_{side}", f"&-tp_{side}"
        y = merged[y_col].values
        p = merged[p_col].values
        ppr_mask = merged[f"ppr_{side}"].values.astype(bool)

        # ALL bars
        m_all = quality_metrics(y, p)
        q_all = quantile_table(y, p)
        pk_all = precision_at_topk(y, p)

        # PPR-only bars (то что реально торгуется)
        m_ppr = quality_metrics(y[ppr_mask], p[ppr_mask])
        q_ppr = quantile_table(y[ppr_mask], p[ppr_mask])
        pk_ppr = precision_at_topk(y[ppr_mask], p[ppr_mask])
        sug = suggest_threshold(y[ppr_mask], p[ppr_mask])

        results[side] = {
            "all": {"metrics": m_all, "quantiles": q_all, "topk": pk_all},
            "ppr": {"metrics": m_ppr, "quantiles": q_ppr, "topk": pk_ppr, "suggest": sug},
            "n_ppr": int(ppr_mask.sum()),
        }
        print(f"  {side}: PPR={int(ppr_mask.sum())} bars, AUC_all={m_all['auc']:.3f}, AUC_ppr={m_ppr.get('auc', float('nan')):.3f}")

    plot_pair(pair, merged, results)
    return results


def plot_pair(pair: str, merged: pd.DataFrame, res: dict):
    """Calibration + quantile WR + distribution для long/short, all+ppr."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.patch.set_facecolor("#0e1117")
    fig.suptitle(f"ML Quality — {pair}", color="white", fontsize=14, y=0.99)

    for row, side in enumerate(["long","short"]):
        y = merged[f"y_{side}"].values
        p = merged[f"&-tp_{side}"].values
        ppr = merged[f"ppr_{side}"].values.astype(bool)

        # Col 0 — Distribution
        ax = axes[row][0]
        mask = ~np.isnan(p)
        ax.hist(p[mask], bins=40, color="#26a641", alpha=0.6, label=f"all (n={mask.sum()})")
        if ppr.sum() > 5:
            ax.hist(p[ppr & mask], bins=40, color="#eaab00", alpha=0.8,
                    label=f"PPR ({ppr.sum()})")
        ax.set_title(f"{side.upper()} — распределение P", color="white")
        ax.set_xlabel("predicted prob"); ax.legend(facecolor="#1e2130", labelcolor="white")
        ax.set_facecolor("#0e1117"); ax.tick_params(colors="white")
        for sp in ax.spines.values(): sp.set_color("#444")
        ax.title.set_color("white"); ax.xaxis.label.set_color("white")

        # Col 1 — Quantile WR (PPR-only)
        ax = axes[row][1]
        q_ppr = res[side]["ppr"]["quantiles"]
        if not q_ppr.empty:
            xs = q_ppr["p_mean"].values
            ys = q_ppr["wr"].values
            ax.plot(xs, ys, "o-", color="#26a641", label="PPR bars")
            ax.axhline(1/3, color="#888", ls="--", label="breakeven (RR=2)", lw=1)
        q_all = res[side]["all"]["quantiles"]
        if not q_all.empty:
            ax.plot(q_all["p_mean"].values, q_all["wr"].values, "s--",
                    color="#eaab00", alpha=0.6, label="all bars")
        ax.set_title(f"{side.upper()} — WR vs predicted (квантили)", color="white")
        ax.set_xlabel("predicted prob (mean)"); ax.set_ylabel("actual WR")
        ax.legend(facecolor="#1e2130", labelcolor="white")
        ax.set_facecolor("#0e1117"); ax.tick_params(colors="white")
        for sp in ax.spines.values(): sp.set_color("#444")
        ax.title.set_color("white"); ax.xaxis.label.set_color("white"); ax.yaxis.label.set_color("white")
        ax.set_ylim(-0.05, 1.05)

        # Col 2 — Calibration plot
        ax = axes[row][2]
        if not q_ppr.empty:
            ax.plot(q_ppr["p_mean"], q_ppr["wr"], "o-", color="#26a641", label="PPR")
        if not q_all.empty:
            ax.plot(q_all["p_mean"], q_all["wr"], "s--", color="#eaab00", alpha=0.6, label="all")
        ax.plot([0,1], [0,1], color="#888", ls=":", label="идеал")
        ax.set_xlim(0,1); ax.set_ylim(0,1)
        m_ppr = res[side]["ppr"]["metrics"]
        m_all = res[side]["all"]["metrics"]
        auc_p = m_ppr.get("auc", float("nan"))
        auc_a = m_all.get("auc", float("nan"))
        ax.set_title(f"{side.upper()} — Calibration  AUC: all={auc_a:.2f} ppr={auc_p:.2f}",
                     color="white")
        ax.set_xlabel("predicted"); ax.set_ylabel("actual WR")
        ax.legend(facecolor="#1e2130", labelcolor="white")
        ax.set_facecolor("#0e1117"); ax.tick_params(colors="white")
        for sp in ax.spines.values(): sp.set_color("#444")
        ax.title.set_color("white"); ax.xaxis.label.set_color("white"); ax.yaxis.label.set_color("white")

    plt.tight_layout()
    out = OUT_DIR / f"{pair}.png"
    plt.savefig(out, dpi=120, facecolor=fig.get_facecolor())
    plt.close()


# ──────────────────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────────────────
def summary_table(results: list) -> pd.DataFrame:
    rows = []
    for r in results:
        if not r: continue
        for side in ["long","short"]:
            m_ppr = r[side]["ppr"]["metrics"]
            sug = r[side]["ppr"].get("suggest", {})
            best = sug.get("best", {}) if sug else {}
            pk = r[side]["ppr"].get("topk", {}) or {}
            rows.append({
                "pair": r["pair"], "side": side,
                "n_ppr": r[side]["n_ppr"],
                "base_rate": m_ppr.get("base_rate", np.nan),
                "auc_ppr": m_ppr.get("auc", np.nan),
                "auc_all": r[side]["all"]["metrics"].get("auc", np.nan),
                "brier_ppr": m_ppr.get("brier", np.nan),
                # Precision@K — WR в верхних K% самых уверенных предсказаний (PPR-bars)
                "p_at_top20": pk.get("top_20%", {}).get("wr", np.nan),
                "p_at_top10": pk.get("top_10%", {}).get("wr", np.nan),
                "p_at_top5":  pk.get("top_5%",  {}).get("wr", np.nan),
                "p_at_top2":  pk.get("top_2%",  {}).get("wr", np.nan),
                "n_at_top10": pk.get("top_10%", {}).get("n",  np.nan),
                "thr_at_top10": pk.get("top_10%", {}).get("thr", np.nan),
                "best_thr": best.get("thr", np.nan),
                "best_wr":  best.get("wr",  np.nan),
                "best_n":   best.get("n",   np.nan),
                "best_ev":  best.get("ev",  np.nan),
            })
    return pd.DataFrame(rows)


def plot_precision_at_k(summary: pd.DataFrame):
    """Heatmap precision@K per pair × direction."""
    if summary.empty: return
    p_long  = summary[summary["side"]=="long"].set_index("pair")
    p_short = summary[summary["side"]=="short"].set_index("pair")
    pairs = sorted(set(p_long.index) | set(p_short.index))

    cols = ["p_at_top20", "p_at_top10", "p_at_top5", "p_at_top2"]
    col_labels = ["top 20%", "top 10%", "top 5%", "top 2%"]

    for direction, src, fname in [("LONG", p_long, "_SUMMARY_precision_long.png"),
                                   ("SHORT", p_short, "_SUMMARY_precision_short.png")]:
        M = np.full((len(pairs), len(cols)), np.nan)
        for i, pair in enumerate(pairs):
            if pair not in src.index: continue
            for j, c in enumerate(cols):
                v = src.loc[pair, c]
                if pd.notnull(v): M[i,j] = v

        fig, ax = plt.subplots(figsize=(7, len(pairs)*0.32))
        fig.patch.set_facecolor("#0e1117")
        im = ax.imshow(M, cmap="RdYlGn", vmin=0.20, vmax=0.65, aspect="auto")
        ax.set_yticks(range(len(pairs))); ax.set_yticklabels(pairs, color="white", fontsize=9)
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(col_labels, color="white", fontsize=10)
        for i in range(len(pairs)):
            for j in range(len(cols)):
                v = M[i,j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            color="black" if 0.3 < v < 0.55 else "white", fontsize=8)
        ax.axvline(-0.5, color="#444", lw=1)
        ax.set_title(f"Precision@K — {direction} (PPR bars)\nbreakeven WR=0.33 (RR=2)",
                     color="white", pad=10)
        plt.colorbar(im, ax=ax, label="precision (WR)")
        plt.tight_layout()
        plt.savefig(OUT_DIR/fname, dpi=130, facecolor=fig.get_facecolor())
        plt.close()


def plot_summary_heatmap(summary: pd.DataFrame):
    """Heatmap AUC + best threshold per pair."""
    if summary.empty:
        print("empty summary, skip heatmap"); return
    p_long  = summary[summary["side"]=="long"].set_index("pair")
    p_short = summary[summary["side"]=="short"].set_index("pair")
    pairs = sorted(set(p_long.index) | set(p_short.index))
    M = np.full((len(pairs), 2), np.nan)
    for i, pair in enumerate(pairs):
        if pair in p_long.index:  M[i,0] = p_long.loc[pair,"auc_ppr"]
        if pair in p_short.index: M[i,1] = p_short.loc[pair,"auc_ppr"]

    fig, ax = plt.subplots(figsize=(6, len(pairs)*0.32))
    fig.patch.set_facecolor("#0e1117")
    im = ax.imshow(M, cmap="RdYlGn", vmin=0.45, vmax=0.65, aspect="auto")
    ax.set_yticks(range(len(pairs))); ax.set_yticklabels(pairs, color="white", fontsize=9)
    ax.set_xticks([0,1]); ax.set_xticklabels(["LONG", "SHORT"], color="white", fontsize=11)
    for i in range(len(pairs)):
        for j in range(2):
            v = M[i,j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="black" if 0.5 < v < 0.6 else "white", fontsize=8)
    ax.set_title("AUC per pair (PPR bars, ROC)", color="white", pad=10)
    plt.colorbar(im, ax=ax, label="AUC")
    plt.tight_layout()
    out = OUT_DIR / "_SUMMARY_auc.png"
    plt.savefig(out, dpi=130, facecolor=fig.get_facecolor())
    plt.close()


# ──────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────
def main():
    all_results = []
    for pair in PAIRS:
        try:
            r = analyze_pair(pair)
            if r: all_results.append(r)
        except Exception as e:
            print(f"  ! {pair}: {e}")

    summary = summary_table(all_results)
    summary.to_csv(OUT_DIR/"summary.csv", index=False)
    plot_summary_heatmap(summary)
    plot_precision_at_k(summary)

    # Markdown report
    lines = ["# ML Quality v7_n12 — отчёт\n",
             f"Bars анализировано: {sum(r['n_bars'] for r in all_results)}",
             f"Период: 2025-01-01 — 2026-01-01",
             f"Цели: TP={TP_K}×ATR, SL={SL_K}×ATR, N={N_BARS}h\n",
             "## Сводка по AUC (PPR-bars)\n",
             "AUC <0.55 — модель почти не работает. 0.55-0.60 — слабая. 0.60+ — рабочая.\n",
             "| pair | long AUC | long n | best_thr | best_wr | short AUC | short n | best_thr | short_wr |",
             "|------|----------|--------|----------|---------|-----------|---------|----------|----------|"]
    for pair in sorted(summary.pair.unique()):
        l = summary[(summary.pair==pair)&(summary.side=="long")].iloc[0]
        s = summary[(summary.pair==pair)&(summary.side=="short")].iloc[0]
        lines.append(
            f"| {pair} | {l.auc_ppr:.3f} | {int(l.n_ppr)} | {l.best_thr:.2f} | {l.best_wr:.0%} | "
            f"{s.auc_ppr:.3f} | {int(s.n_ppr)} | {s.best_thr:.2f} | {s.best_wr:.0%} |"
        )

    # === Precision@K секция ===
    lines += ["\n## Precision@K (PPR-bars)\n",
              "Доля TP среди топ-K% самых уверенных предсказаний модели.",
              "Если top_5% даёт WR >0.50 — модель действительно различает сильные сигналы.\n",
              "### LONG",
              "| pair | top20% | top10% | top5% | top2% | n@top10 | thr@top10 |",
              "|------|--------|--------|-------|-------|---------|-----------|"]
    for pair in sorted(summary.pair.unique()):
        l = summary[(summary.pair==pair)&(summary.side=="long")].iloc[0]
        n10 = int(l.n_at_top10) if pd.notnull(l.n_at_top10) else 0
        thr10 = l.thr_at_top10 if pd.notnull(l.thr_at_top10) else float("nan")
        lines.append(
            f"| {pair} | {l.p_at_top20:.0%} | {l.p_at_top10:.0%} | "
            f"{l.p_at_top5:.0%} | {l.p_at_top2:.0%} | {n10} | {thr10:.2f} |"
        )
    lines += ["\n### SHORT",
              "| pair | top20% | top10% | top5% | top2% | n@top10 | thr@top10 |",
              "|------|--------|--------|-------|-------|---------|-----------|"]
    for pair in sorted(summary.pair.unique()):
        s = summary[(summary.pair==pair)&(summary.side=="short")].iloc[0]
        n10 = int(s.n_at_top10) if pd.notnull(s.n_at_top10) else 0
        thr10 = s.thr_at_top10 if pd.notnull(s.thr_at_top10) else float("nan")
        lines.append(
            f"| {pair} | {s.p_at_top20:.0%} | {s.p_at_top10:.0%} | "
            f"{s.p_at_top5:.0%} | {s.p_at_top2:.0%} | {n10} | {thr10:.2f} |"
        )
    (OUT_DIR/"REPORT.md").write_text("\n".join(lines))
    print(f"\nГотово: {OUT_DIR}")


if __name__ == "__main__":
    main()