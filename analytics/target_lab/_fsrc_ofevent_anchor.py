#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OrderflowEvent Ф1 второй слой — ANCHOR для кандидатов скрина.
Partial Spearman IC(фича, fwd_ret | own_past_ret): сохраняет ли дисбаланс предсказание
НАПРАВЛЕНИЯ, если убрать переупаковку уже случившегося хода. Особенно критично для
событийного МОМЕНТУМА на H=1 (риск: микроструктурная автокорреляция цены, не эдж потока).
raw ≈ anchor → настоящий сигнал; anchor → 0 → был прокси прошлого ретёрна.

Запуск:  python3 analytics/target_lab/_fsrc_ofevent_anchor.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OF_DIR = "user-data-ai/data/binance/orderflow"
PAIRS = ["ETHUSDT", "SOLUSDT"]
# кандидаты: (набор, H, [фичи])
CAND = [
    ("of15m",     1, ["absorb_asym", "delta", "ofi", "large_delta"]),
    ("volbar",    1, ["ofi", "large_ofi", "aggr_size_asym", "poc_delta"]),
    ("dollarbar", 1, ["ofi", "large_ofi", "aggr_size_asym", "poc_delta"]),
]


def prep(df: pd.DataFrame, H: int) -> pd.DataFrame:
    df = df.sort_values("date").reset_index(drop=True)
    df["absorb_asym"] = np.log1p(df["absorb_buy"]) - np.log1p(df["absorb_sell"])
    df["fwd"] = df["close"].shift(-H) / df["close"] - 1.0
    df["past"] = df["close"] / df["close"].shift(H) - 1.0   # own past return, горизонт H
    df["oos"] = (df["date"] >= "2026-01-01") & (df["date"] < "2026-07-01")
    df["is25"] = df["date"].dt.year == 2025
    return df


def sp(a, b, m):
    return a[m].rank().corr(b[m].rank())


def partial(f, fwd, past, m):
    """Частичная ранговая корреляция corr(f,fwd | past)."""
    if m.sum() < 300:
        return np.nan, np.nan
    r_ffwd = sp(f, fwd, m)
    r_fp = sp(f, past, m)
    r_fwdp = sp(fwd, past, m)
    denom = np.sqrt((1 - r_fp**2) * (1 - r_fwdp**2))
    pc = (r_ffwd - r_fp * r_fwdp) / denom if denom > 1e-9 else np.nan
    return r_ffwd, pc


for kind, H, feats in CAND:
    data = {p: prep(pd.read_feather(f"{OF_DIR}/{p}-um-{kind}.feather"), H) for p in PAIRS}
    print("=" * 84)
    print(f"НАБОР {kind} (H={H})   raw IC → ANCHOR (partial ⊥ own past_ret{H})")
    print(f"{'фича':<16}  {'ETH_IS raw→anc':>18} {'ETH_OOS':>14}   {'SOL_IS raw→anc':>18} {'SOL_OOS':>14}")
    for f in feats:
        cells = []
        for p in PAIRS:
            d = data[p]
            for seg in ["is25", "oos"]:
                m = d[seg] & d[f].notna() & d["fwd"].notna() & d["past"].notna()
                raw, anc = partial(d[f], d["fwd"], d["past"], m)
                cells.append((raw, anc))
        (eir, eia), (eor, eoa), (sir, sia), (sor, soa) = cells
        print(f"{f:<16}  {eir:>7.3f}→{eia:<7.3f} {eor:>6.3f}→{eoa:<6.3f}   "
              f"{sir:>7.3f}→{sia:<7.3f} {sor:>6.3f}→{soa:<6.3f}")
    print()
