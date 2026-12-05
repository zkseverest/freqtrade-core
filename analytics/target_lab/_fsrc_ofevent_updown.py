#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OrderflowEvent — хвост 1: UP/DOWN-ось режима (не только сила тренда).
Режимы: SIDE = ER48<=q1/3(IS); UP = ER>q1/3 & past48>0; DOWN = ER>q1/3 & past48<0.
Вопрос: получает ли дисбаланс направленную силу УСЛОВНО на направленный режим
(аналог lsr@DOWN long-squeeze)? Таргет skip-1 ret6, anchor ⊥ past_ret_K.
Если в ячейке |anchor|>=0.02 и знак 4/4 — прогнать плацебо внутри ячейки.

Запуск:  python3 analytics/target_lab/_fsrc_ofevent_updown.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OF_DIR = "user-data-ai/data/binance/orderflow"
PAIRS = ["ETHUSDT", "SOLUSDT"]
EPS = 1e-9
FEATS = [("ofi", 1), ("large_ofi", 1), ("aggr_size_asym", 1),
         ("cvd24", 24), ("large_cvd24", 24), ("persist24", 24)]
rng = np.random.default_rng(11)


def prep(p: str) -> pd.DataFrame:
    df = pd.read_feather(f"{OF_DIR}/{p}-um-volbar.feather").sort_values("date").reset_index(drop=True)
    df["cvd24"] = df["delta"].rolling(24).sum() / (df["total_vol"].rolling(24).sum() + EPS)
    df["large_cvd24"] = df["large_delta"].rolling(24).sum() / (df["total_vol"].rolling(24).sum() + EPS)
    df["persist24"] = np.sign(df["delta"]).rolling(24).mean()
    c1 = df["close"].shift(-1)
    df["ret6"] = df["close"].shift(-1 - 6) / c1 - 1.0
    for K in [1, 24]:
        df[f"past{K}"] = df["close"] / df["close"].shift(K) - 1.0
    df["past48"] = df["close"] / df["close"].shift(48) - 1.0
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


def placebo_cell(d, f, m, n_shift=199):
    """p-value IC в ячейке циркулярным сдвигом (по строкам ячейки)."""
    x = d.loc[m, f].rank().to_numpy(); y = d.loc[m, "ret6"].rank().to_numpy()
    x = (x - x.mean()) / (x.std() + EPS); y = (y - y.mean()) / (y.std() + EPS)
    n = len(x)
    if n < 500:
        return np.nan
    obs = float(x @ y) / n
    null = np.array([float(np.roll(x, int(rng.integers(50, n - 50))) @ y) / n
                     for _ in range(n_shift)])
    return float((np.abs(null) >= abs(obs)).mean())


data = {p: prep(p) for p in PAIRS}
segs = [("ETHUSDT", "is25"), ("ETHUSDT", "oos"), ("SOLUSDT", "is25"), ("SOLUSDT", "oos")]
q13 = {p: data[p].loc[data[p].is25, "er48"].quantile(1 / 3) for p in PAIRS}


def regime_mask(d, p, reg):
    if reg == "SIDE":
        return d["er48"] <= q13[p]
    if reg == "UP":
        return (d["er48"] > q13[p]) & (d["past48"] > 0)
    return (d["er48"] > q13[p]) & (d["past48"] < 0)


print("=== UP/DOWN/SIDE: anchor IC (⊥past_K), таргет skip-1 ret6, volbar ===")
print(f"{'фича':<14}{'режим':<6}{'ETH_IS':>9}{'ETH_OOS':>9}{'SOL_IS':>9}{'SOL_OOS':>9}   флаг")
hits = []
for f, K in FEATS:
    for reg in ["UP", "DOWN", "SIDE"]:
        cells = []
        for p, seg in segs:
            d = data[p]
            m = d[seg] & regime_mask(d, p, reg) & d[f].notna() & d["ret6"].notna() & d[f"past{K}"].notna()
            cells.append(partial(d[f], d["ret6"], d[f"past{K}"], m))
        signs = [np.sign(c) for c in cells if not np.isnan(c)]
        ok = len(signs) == 4 and len(set(signs)) == 1 and min(abs(c) for c in cells) >= 0.015
        if ok:
            hits.append((f, K, reg))
        print(f"{f:<14}{reg:<6}" + "".join(f"{c:>9.3f}" for c in cells) + ("   ✓ КАНДИДАТ" if ok else ""))
    print()

if hits:
    print("=== плацебо внутри ячеек-кандидатов ===")
    for f, K, reg in hits:
        for p, seg in segs:
            d = data[p]
            m = d[seg] & regime_mask(d, p, reg) & d[f].notna() & d["ret6"].notna()
            print(f"  {f}@{reg} {p} {'IS' if seg=='is25' else 'OOS'}: p={placebo_cell(d, f, m):.3f}")
else:
    print("Кандидатов (знак 4/4 и |anchor|>=0.015 во всех срезах) НЕТ.")
