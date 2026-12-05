#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OrderflowEvent Ф1/Ф2 — финальный слой по контр-тренду накопленного потока (volbar):
кандидаты cvd24 / large_cvd24 / persist24 (fade накопленного агрессора, H=4..12, skip-1).
1) ПЛАЦЕБО circular-shift для cvd24@H6 (фича автокоррелирована — шифт это учитывает).
2) РЕЖИМ: ER48 (эффициенси-рейшо на событийных барах) терцили (IS-пороги) — где живёт фейд:
   боковик (low ER) или тренд (high ER)?
3) MONEY-прикидка: контр-правило pos=-sign(cvd24) при |cvd24|>=q80(IS), вход close_{t+1},
   выход через H баров (non-overlap), косты roundtrip 0/6/12 бп. Средний gross бп/сделку —
   мгновенный ответ о жизнеспособности.

Запуск:  python3 analytics/target_lab/_fsrc_ofevent_regime_money.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OF_DIR = "user-data-ai/data/binance/orderflow"
PAIRS = ["ETHUSDT", "SOLUSDT"]
KIND = "volbar"
EPS = 1e-9
FEATS = ["cvd24", "large_cvd24", "persist24"]
H_MONEY = 6
rng = np.random.default_rng(7)


def prep(p: str) -> pd.DataFrame:
    df = pd.read_feather(f"{OF_DIR}/{p}-um-{KIND}.feather").sort_values("date").reset_index(drop=True)
    df["cvd24"] = df["delta"].rolling(24).sum() / (df["total_vol"].rolling(24).sum() + EPS)
    df["large_cvd24"] = df["large_delta"].rolling(24).sum() / (df["total_vol"].rolling(24).sum() + EPS)
    df["persist24"] = np.sign(df["delta"]).rolling(24).mean()
    c1 = df["close"].shift(-1)
    for H in [4, 6, 12]:
        df[f"ret{H}"] = df["close"].shift(-1 - H) / c1 - 1.0
    df["past24"] = df["close"] / df["close"].shift(24) - 1.0
    dabs = df["close"].diff().abs()
    df["er48"] = (df["close"] - df["close"].shift(48)).abs() / (dabs.rolling(48).sum() + EPS)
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

# --- 1) плацебо cvd24@H6 (raw IC, 199 циркулярных сдвигов) ---
print("=== 1) ПЛАЦЕБО cvd24 vs ret6 (skip-1): p-value ===")
for p, seg in segs:
    d = data[p]
    m = (d[seg] & d["cvd24"].notna() & d["ret6"].notna()).to_numpy()
    x = pd.Series(d.loc[m, "cvd24"]).rank().to_numpy()
    y = pd.Series(d.loc[m, "ret6"]).rank().to_numpy()
    x = (x - x.mean()) / x.std(); y = (y - y.mean()) / y.std()
    n = len(x)
    obs = float(x @ y) / n
    null = np.array([float(np.roll(x, int(rng.integers(100, n - 100))) @ y) / n
                     for _ in range(199)])
    print(f"  {p} {'IS' if seg=='is25' else 'OOS':<3}: IC={obs:+.4f}  p={float((np.abs(null)>=abs(obs)).mean()):.3f}")

# --- 2) режим ER48: терцили по IS-порогам пары ---
print("\n=== 2) РЕЖИМ ER48 (терцили IS): anchor IC (⊥past24), H=6 ===")
print(f"{'фича':<13}{'режим':<9}{'ETH_IS':>9}{'ETH_OOS':>9}{'SOL_IS':>9}{'SOL_OOS':>9}")
ter = {p: (data[p].loc[data[p].is25, "er48"].quantile(1/3),
           data[p].loc[data[p].is25, "er48"].quantile(2/3)) for p in PAIRS}
for f in FEATS:
    for rname, lo, hi in [("SIDE(low)", None, 0), ("MID", 0, 1), ("TREND(hi)", 1, None)]:
        cells = []
        for p, seg in segs:
            d = data[p]; q1, q2 = ter[p]
            if rname.startswith("SIDE"):
                rm = d["er48"] <= q1
            elif rname == "MID":
                rm = (d["er48"] > q1) & (d["er48"] <= q2)
            else:
                rm = d["er48"] > q2
            m = d[seg] & rm & d[f].notna() & d["ret6"].notna() & d["past24"].notna()
            cells.append(partial(d[f], d["ret6"], d["past24"], m))
        print(f"{f:<13}{rname:<9}" + "".join(f"{c:>9.3f}" for c in cells))
    print()

# --- 3) money-прикидка: fade cvd24, |cvd24|>=q80(IS), hold 6, non-overlap ---
print("=== 3) MONEY: pos=-sign(cvd24) при |cvd24|>=q80(IS), вход close_{t+1}, hold 6 барах ===")
print(f"{'пара':<9}{'seg':<5}{'N':>6}{'gross бп/сд':>12}{'net@6':>8}{'net@12':>8}{'сумм.net@6 %':>13}")
for p in PAIRS:
    d = data[p]
    thr = d.loc[d.is25, "cvd24"].abs().quantile(0.80)
    for seg in ["is25", "oos"]:
        dd = d[d[seg]].reset_index(drop=True)
        sig = dd["cvd24"].to_numpy(); ret = dd["ret6"].to_numpy()
        n = len(dd); i = 24; trades = []
        while i < n - 8:
            if not np.isnan(sig[i]) and abs(sig[i]) >= thr and not np.isnan(ret[i]):
                trades.append(-np.sign(sig[i]) * ret[i])
                i += 1 + H_MONEY   # non-overlap: вход t+1, выход t+1+H
            else:
                i += 1
        tr = np.array(trades) * 1e4  # бп
        for c, tag in [(0, "gross"), (6, "net6"), (12, "net12")]:
            pass
        g = tr.mean() if len(tr) else np.nan
        print(f"{p:<9}{'IS' if seg=='is25' else 'OOS':<5}{len(tr):>6}{g:>12.2f}"
              f"{g-6:>8.2f}{g-12:>8.2f}{(tr-6).sum()/1e4*100:>12.2f}%")
