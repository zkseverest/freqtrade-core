#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OrderflowEvent Ф1 — ВАЛИДАЦИЯ выживших volbar-кандидатов (ofi/large_ofi/aggr_size_asym/poc_delta).
1) ПЛАЦЕБО: circular-shift фичи (199 сдвигов) → p-value наблюдаемого IC. Сохраняет автокорреляцию
   обоих рядов, разрушает выравнивание. p<=0.05 = сигнал не артефакт больших N.
2) SKIP-1: IC(фича_t, ret[t+1 → t+1+H]) — пропускаем один бар. Защита от bid-ask bounce
   (бар покупок закрывается по ask → close_{t+1} механически выше). Выжил при пропуске = не bounce.
3) Санити: дубликаты/сортировка date.

Запуск:  python3 analytics/target_lab/_fsrc_ofevent_validate.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OF_DIR = "user-data-ai/data/binance/orderflow"
PAIRS = ["ETHUSDT", "SOLUSDT"]
KIND = "volbar"
FEATS = ["ofi", "large_ofi", "aggr_size_asym", "poc_delta"]
N_SHIFT = 199
HS_SKIP = [1, 2, 3, 6]
rng = np.random.default_rng(42)


def zrank(x: np.ndarray) -> np.ndarray:
    """Ранги, приведённые к z-score (для быстрого Spearman через dot)."""
    r = pd.Series(x).rank().to_numpy()
    return (r - r.mean()) / (r.std() + 1e-12)


def load(p: str) -> pd.DataFrame:
    df = pd.read_feather(f"{OF_DIR}/{p}-um-{KIND}.feather").sort_values("date").reset_index(drop=True)
    dup = int(df["date"].duplicated().sum())
    mono = bool(df["date"].is_monotonic_increasing)
    print(f"  санити {p}: строк={len(df)}, дубликатов date={dup}, монотонно={mono}")
    df["fwd1"] = df["close"].shift(-1) / df["close"] - 1.0
    for H in HS_SKIP:
        df[f"skip{H}"] = df["close"].shift(-1 - H) / df["close"].shift(-1) - 1.0
    df["oos"] = (df["date"] >= "2026-01-01") & (df["date"] < "2026-07-01")
    df["is25"] = df["date"].dt.year == 2025
    return df


print("=== санити ===")
data = {p: load(p) for p in PAIRS}

print("\n=== 1) ПЛАЦЕБО circular-shift (volbar, H=1): p-value наблюдаемого |IC| ===")
print(f"{'фича':<16}{'ETH_IS':>12}{'ETH_OOS':>12}{'SOL_IS':>12}{'SOL_OOS':>12}")
for f in FEATS:
    cells = []
    for p in PAIRS:
        d = data[p]
        for seg in ["is25", "oos"]:
            m = (d[seg] & d[f].notna() & d["fwd1"].notna()).to_numpy()
            x = zrank(d.loc[m, f].to_numpy())
            y = zrank(d.loc[m, "fwd1"].to_numpy())
            n = len(x)
            obs = float(x @ y) / n
            null = np.empty(N_SHIFT)
            for k in range(N_SHIFT):
                s = int(rng.integers(100, n - 100))
                null[k] = float(np.roll(x, s) @ y) / n
            pval = float((np.abs(null) >= abs(obs)).mean())
            cells.append((obs, pval))
    row = "".join(f"  {o:+.3f}/p{v:.3f}"[:12].rjust(12) for o, v in cells)
    print(f"{f:<16}{row}")

print("\n=== 2) SKIP-1 (volbar): IC(фича_t, ret[close_{t+1} → close_{t+1+H}]) ===")
print("(bid-ask bounce живёт только в t→t+1; выжил после пропуска бара = настоящий сигнал)")
print(f"{'фича':<16}{'H':>3}{'ETH_IS':>9}{'ETH_OOS':>9}{'SOL_IS':>9}{'SOL_OOS':>9}")
for f in FEATS:
    for H in HS_SKIP:
        cells = []
        for p in PAIRS:
            d = data[p]
            for seg in ["is25", "oos"]:
                m = d[seg] & d[f].notna() & d[f"skip{H}"].notna()
                cells.append(d.loc[m, f].rank().corr(d.loc[m, f"skip{H}"].rank()))
        print(f"{f:<16}{H:>3}" + "".join(f"{c:>9.3f}" for c in cells))
    print()
