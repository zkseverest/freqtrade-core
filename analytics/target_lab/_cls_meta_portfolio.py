"""
Портфельная симуляция PPR_CLS_Money: подтверждённые 2-периодные ячейки → общая эквити.

Ячейки (пре-рег из журнала, каждая живёт на 2025 И 2026-H1):
  1. XRP  long  · w10(t30)  · абс. порог 0.45          · PF 1.39/1.35
  2. ETH  short · t365      · перцентиль q50 (roll 30d) · PF 1.11/1.62
  3. SUI  short · t365      · перцентиль q60            · PF 1.12/1.13
  (вариант B: + AAVE short база@0.65 — тонкая N=22/12)

Сайзинг: риск 1% текущей эквити на сделку (R = 1×ATR стоп) → pnl = equity × 1% × R-multiple.
Сделки сортируются по времени входа; параллельные позиции на разных парах допустимы
(риск каждой от эквити на момент входа). Метрики: PF, годовой профит, maxDD, Calmar
по периодам 2025 / 2026-H1 и суммарно. Без плеча (риск 1% ≈ номинал ≤ эквити при ATR% ≥1%).

Запуск: python3 -m target_lab._cls_meta_portfolio
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import target_lab._cls_meta_thr_sim as base
from target_lab._cls_meta_thr_sim import DATA, wilder_atr, ppr_gates

M = "/home/dev/trade/user-data-ai/models"
RISK = 0.01  # доля эквити на сделку


def load_df(pair: str, ident: str) -> pd.DataFrame:
    base.MODELS = f"{M}/{ident}/backtesting_predictions"
    preds = base.load_preds(pair)
    ohlc = pd.read_feather(f"{DATA}/{pair}_USDT_USDT-1h-futures.feather").set_index("date").sort_index()
    df = ohlc.join(preds[["mwin", "do_predict"]], how="inner")
    df["atr"] = wilder_atr(df)
    return df


def trades(df: pd.DataFrame, sig: pd.Series, is_short: bool, tag: str) -> list[dict]:
    """Как base.simulate, но с датами и R-multiple."""
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    atr = df["atr"].values; s = sig.values; idx = df.index
    out, j_free, n = [], 0, len(df)
    for t in range(n - 1):
        if t + 1 < j_free or not s[t] or not np.isfinite(atr[t]) or atr[t] <= 0:
            continue
        entry = o[t + 1]; a = atr[t]
        sl = entry + a if is_short else entry - a
        tp = entry - 2 * a if is_short else entry + 2 * a
        exit_px = None
        j_end = min(t + 1 + 20, n - 1)
        for j in range(t + 1, j_end + 1):
            if is_short:
                if h[j] >= sl: exit_px = sl; break
                if l[j] <= tp: exit_px = tp; break
            else:
                if l[j] <= sl: exit_px = sl; break
                if h[j] >= tp: exit_px = tp; break
        else:
            j = j_end; exit_px = c[j]
        if exit_px is None:
            j = j_end; exit_px = c[j]
        pct = (entry - exit_px) / entry if is_short else (exit_px - entry) / entry
        pct -= 0.001
        r = pct / (a / entry)  # R-multiple (риск = 1×ATR)
        out.append({"entry": idx[t + 1], "exit": idx[j], "r": r, "cell": tag})
        j_free = j + 1
    return out


def cell_xrp_long(ident: str) -> list[dict]:
    df = load_df("XRP", ident)
    lg, _ = ppr_gates(df)
    sig = lg & (df["do_predict"] == 1) & (df["mwin"] > 0.45)
    return trades(df, sig, False, "XRP_long_w10@0.45")


def cell_pct_short(pair: str, ident: str, q: float, tag: str) -> list[dict]:
    df = load_df(pair, ident)
    _, sh = ppr_gates(df)
    thr = df["mwin"].rolling(720, min_periods=168).quantile(q).shift(1)
    sig = sh & (df["do_predict"] == 1) & (df["mwin"] > thr)
    return trades(df, sig, True, tag)


def metrics(tr: pd.DataFrame, label: str) -> None:
    tr = tr.sort_values("entry")
    eq = 1.0; curve = []
    for _, row in tr.iterrows():
        eq *= 1.0 + RISK * row["r"]
        curve.append((row["exit"], eq))
    s = pd.Series([c[1] for c in curve], index=[c[0] for c in curve])
    dd = (s / s.cummax() - 1.0).min()
    total = s.iloc[-1] - 1.0
    years = (s.index[-1] - s.index[0]).days / 365.25
    ann = (1 + total) ** (1 / years) - 1 if years > 0.1 else total
    wins = tr.loc[tr.r > 0, "r"].sum(); losses = -tr.loc[tr.r < 0, "r"].sum()
    pf = wins / losses if losses > 0 else float("inf")
    calmar = ann / abs(dd) if dd < 0 else float("inf")
    wr = 100 * (tr.r > 0).mean()
    print(f"{label:<22} N={len(tr):>4} WR={wr:4.1f}% PF={pf:4.2f} "
          f"профит={100*total:+7.1f}% (годовых {100*ann:+6.1f}%) maxDD={100*dd:5.2f}% Calmar={calmar:5.1f}")


def main() -> None:
    global RISK
    print(f"\n### ПОРТФЕЛЬ CLS-meta (риск {RISK:.0%}/сделку, без плеча) · ячейки из журнала")
    all_tr = []
    all_tr += cell_xrp_long("w10_2025") + cell_xrp_long("cls_meta_6p_w10")
    all_tr += cell_pct_short("ETH", "t365_2025", 0.50, "ETH_short_t365_q50")
    all_tr += cell_pct_short("ETH", "cls_meta_6p_t365", 0.50, "ETH_short_t365_q50")
    all_tr += cell_pct_short("SUI", "t365_2025", 0.60, "SUI_short_t365_q60")
    all_tr += cell_pct_short("SUI", "cls_meta_6p_t365", 0.60, "SUI_short_t365_q60")
    tr = pd.DataFrame(all_tr)

    print("\n— по ячейкам (18 мес):")
    for cell, g in tr.groupby("cell"):
        metrics(g, cell)
    print("\n— портфель по периодам:")
    metrics(tr[tr.entry < "2026-01-01"], "ПОРТФЕЛЬ 2025")
    metrics(tr[tr.entry >= "2026-01-01"], "ПОРТФЕЛЬ 2026-H1")
    metrics(tr, "ПОРТФЕЛЬ 18 мес")
    print("\n— чувствительность к риску (18 мес):")
    for r in (0.02, 0.03):
        RISK = r
        metrics(tr, f"риск {r:.0%}/сделку")


if __name__ == "__main__":
    main()
