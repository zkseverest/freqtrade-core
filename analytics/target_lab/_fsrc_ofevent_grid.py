#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OrderflowEvent Ф1 — СЕТКА: roll-модификации дисбаланса × горизонты × alt-таргеты (volbar).
После валидации (skip-1 срезал ~70% H=1: bid-ask bounce) все таргеты здесь SKIP-1 protected:
ret считается от close_{t+1} (вход следующим баром — единственно честная точка исполнения).

Фичи: одиночный бар (ofi/large_ofi/aggr_size_asym/poc_delta) + НАКОПЛЕННЫЕ за K событийных
баров (cvd8/24, persist8/24, large_cvd8/24, asym_ma8, poc_ma8) — инерция может складываться.
Таргеты:
  T1 ret_H = close_{t+1} → close_{t+1+H}, H ∈ {1,2,4,6,12,24};
  T2 exc12 = доминирующая экскурсия за 12 баров от close_{t+1} (up-excursion − down-excursion);
  T3 DA по децилям: P(ret_2>0 | фича в top-дециле) vs bottom-дециле (+deadzone 6бп).
ANCHOR: для roll-фич — partial ⊥ past_ret_K (окно накопления), для одиночных ⊥ past_ret_1.

Запуск:  python3 analytics/target_lab/_fsrc_ofevent_grid.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OF_DIR = "user-data-ai/data/binance/orderflow"
PAIRS = ["ETHUSDT", "SOLUSDT"]
KIND = "volbar"
HS = [1, 2, 4, 6, 12, 24]
EPS = 1e-9

# (имя, окно_накопления K для ANCHOR; 1 = одиночный бар)
FEATS = [
    ("ofi", 1), ("large_ofi", 1), ("aggr_size_asym", 1), ("poc_delta", 1),
    ("cvd8", 8), ("cvd24", 24), ("large_cvd8", 8), ("large_cvd24", 24),
    ("persist8", 8), ("persist24", 24), ("asym_ma8", 8), ("poc_ma8", 8),
]


def prep(p: str) -> pd.DataFrame:
    df = pd.read_feather(f"{OF_DIR}/{p}-um-{KIND}.feather").sort_values("date").reset_index(drop=True)
    # roll-модификации (только прошлое окно — lookahead-safe)
    df["cvd8"] = df["delta"].rolling(8).sum() / (df["total_vol"].rolling(8).sum() + EPS)
    df["cvd24"] = df["delta"].rolling(24).sum() / (df["total_vol"].rolling(24).sum() + EPS)
    lvol = (df["large_ofi"].abs() * 0 + 1)  # large_delta нормируем на total large ≈ large_frac*total
    df["large_cvd8"] = df["large_delta"].rolling(8).sum() / (df["total_vol"].rolling(8).sum() + EPS)
    df["large_cvd24"] = df["large_delta"].rolling(24).sum() / (df["total_vol"].rolling(24).sum() + EPS)
    sgn = np.sign(df["delta"])
    df["persist8"] = sgn.rolling(8).mean()
    df["persist24"] = sgn.rolling(24).mean()
    df["asym_ma8"] = df["aggr_size_asym"].rolling(8).mean()
    df["poc_ma8"] = df["poc_delta"].rolling(8).mean()
    # таргеты (skip-1: от close_{t+1})
    c1 = df["close"].shift(-1)
    for H in HS:
        df[f"ret{H}"] = df["close"].shift(-1 - H) / c1 - 1.0
    cum = np.log(df["close"])
    rev = cum[::-1]
    fmax = rev.rolling(12, min_periods=12).max()[::-1]   # max cum[t..t+11]
    fmin = rev.rolling(12, min_periods=12).min()[::-1]
    df["exc12"] = (fmax.shift(-1) + fmin.shift(-1) - 2 * cum.shift(-1))  # up_exc - dn_exc от t+1
    # past-returns для ANCHOR
    for K in sorted({k for _, k in FEATS}):
        df[f"past{K}"] = df["close"] / df["close"].shift(K) - 1.0
    df["oos"] = (df["date"] >= "2026-01-01") & (df["date"] < "2026-07-01")
    df["is25"] = df["date"].dt.year == 2025
    return df


def sp(a, b, m):
    if m.sum() < 300:
        return np.nan
    return a[m].rank().corr(b[m].rank())


def partial(f, y, z, m):
    r_fy, r_fz, r_yz = sp(f, y, m), sp(f, z, m), sp(y, z, m)
    den = np.sqrt((1 - r_fz**2) * (1 - r_yz**2))
    return (r_fy - r_fz * r_yz) / den if den > 1e-9 else np.nan


data = {p: prep(p) for p in PAIRS}
segs = [("ETHUSDT", "is25"), ("ETHUSDT", "oos"), ("SOLUSDT", "is25"), ("SOLUSDT", "oos")]

print("=== T1: skip-1 ret_H — ANCHOR partial IC (⊥ past_ret_K), 4 среза ===")
print("(в скобках raw; ✓ = знак 4/4 согласован и |anchor|>=0.01 на IS обеих пар)")
print(f"{'фича':<14}{'H':>3}  {'ETH_IS':>13}{'ETH_OOS':>13}{'SOL_IS':>13}{'SOL_OOS':>13}  флаг")
for f, K in FEATS:
    best = []
    for H in HS:
        cells = []
        for p, seg in segs:
            d = data[p]
            m = d[seg] & d[f].notna() & d[f"ret{H}"].notna() & d[f"past{K}"].notna()
            raw = sp(d[f], d[f"ret{H}"], m)
            anc = partial(d[f], d[f"ret{H}"], d[f"past{K}"], m)
            cells.append((raw, anc))
        ancs = [a for _, a in cells]
        signs = [np.sign(a) for a in ancs if not np.isnan(a)]
        ok = (len(signs) == 4 and len(set(signs)) == 1
              and abs(ancs[0]) >= 0.01 and abs(ancs[2]) >= 0.01)
        row = "".join(f"  {a:+.3f}({r:+.2f})"[:13].rjust(13) for r, a in cells)
        print(f"{f:<14}{H:>3}  {row}  {'✓' if ok else ''}")
    print()

print("=== T2: exc12 (доминирующая экскурсия, skip-1) — raw / anchor ===")
print(f"{'фича':<14}  {'ETH_IS':>13}{'ETH_OOS':>13}{'SOL_IS':>13}{'SOL_OOS':>13}")
for f, K in FEATS:
    cells = []
    for p, seg in segs:
        d = data[p]
        m = d[seg] & d[f].notna() & d["exc12"].notna() & d[f"past{K}"].notna()
        cells.append((sp(d[f], d["exc12"], m), partial(d[f], d["exc12"], d[f"past{K}"], m)))
    row = "".join(f"  {a:+.3f}({r:+.2f})"[:13].rjust(13) for r, a in cells)
    print(f"{f:<14}  {row}")

print("\n=== T3: DA по децилям (ret_2, skip-1): P(up|top10%) / P(up|bot10%), в скобках deadzone>6бп ===")
print(f"{'фича':<14}  {'ETH_IS':>17}{'ETH_OOS':>17}{'SOL_IS':>17}{'SOL_OOS':>17}")
for f, K in FEATS:
    cells = []
    for p, seg in segs:
        d = data[p]
        m = d[seg] & d[f].notna() & d["ret2"].notna()
        x, y = d.loc[m, f], d.loc[m, "ret2"]
        q1, q9 = x.quantile(0.1), x.quantile(0.9)
        top, bot = y[x >= q9], y[x <= q1]
        da_t, da_b = (top > 0).mean(), (bot > 0).mean()
        tz, bz = top[top.abs() > 6e-4], bot[bot.abs() > 6e-4]
        cells.append((da_t, da_b, (tz > 0).mean(), (bz > 0).mean()))
    row = "".join(f" {t:.3f}/{b:.3f}({tz:.2f}/{bz:.2f})"[:17].rjust(17) for t, b, tz, bz in cells)
    print(f"{f:<14}  {row}")
