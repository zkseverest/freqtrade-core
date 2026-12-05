"""
Кросс-ТФ скрининг трендовых целей. Запуск: ... -m target_lab._xtf_trend_screen <tf> [pairs...]

Горизонты в БАРАХ (структура цели сохраняется, масштаб тренда растёт с ТФ):
  trajectory 12-24-36-48 баров; persistence/slope_angle — 24 бара.
Цели: price_trajectory (slope/mono/h24), regime_persistence(binary EMA50/200),
ema_slope_angle(EMA50). IC = reference→target (честная past-only метрика).
"""
from __future__ import annotations

import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from target_lab.core.data import load_feather
from target_lab.core.tests import information_coefficient
from target_lab.targets import ema_slope_angle, price_trajectory

USERDATA = "/home/dev/trade/user-data-ai"
ALL_PAIRS = ["XMR/USDT:USDT", "AAVE/USDT:USDT", "XRP/USDT:USDT", "ETH/USDT:USDT", "SUI/USDT:USDT"]
TIMERANGE = "20250101-20260101"


def persist_ic(close: pd.Series, ef: int, es: int, H: int) -> float:
    r = np.sign((close.ewm(span=ef, adjust=False).mean() - close.ewm(span=es, adjust=False).mean()).values)
    n = len(r)
    tgt = np.full(n, np.nan)
    ref = np.full(n, np.nan)
    for t in range(n - H):
        if not np.isnan(r[t]) and not np.isnan(r[t + 1 : t + 1 + H]).any():
            tgt[t] = np.mean(r[t + 1 : t + 1 + H] == r[t])
    for t in range(H, n):
        if not np.isnan(r[t]) and not np.isnan(r[t - H : t]).any():
            ref[t] = np.mean(r[t - H : t] == r[t])
    d = r != 0
    return information_coefficient(pd.Series(ref, index=close.index).where(d), pd.Series(tgt, index=close.index).where(d))


def main() -> None:
    tf = sys.argv[1] if len(sys.argv) > 1 else "4h"
    pairs = sys.argv[2:] if len(sys.argv) > 2 else ALL_PAIRS
    cols = ["traj_slope", "traj_mono", "traj_h24", "persist50/200", "slope_ema50"]
    print(f"\n### ТФ = {tf}  (горизонты в барах; IC reference→target, медиана по {len(pairs)} парам)")
    print(f"{'pair':<8}" + "".join(f"{c:>14}" for c in cols))
    rows = {}
    for p in pairs:
        try:
            df = load_feather(USERDATA, "binance", p, tf, "futures", TIMERANGE)
        except Exception as ex:  # noqa: BLE001
            print(f"{p.split('/')[0]:<8}  (нет данных: {type(ex).__name__})")
            continue
        rec = {
            "traj_slope": information_coefficient(price_trajectory.reference_feature(df, mode="slope"), price_trajectory.compute(df, mode="slope")),
            "traj_mono": information_coefficient(price_trajectory.reference_feature(df, mode="mono"), price_trajectory.compute(df, mode="mono")),
            "traj_h24": information_coefficient(price_trajectory.reference_feature(df, mode="h24"), price_trajectory.compute(df, mode="h24")),
            "persist50/200": persist_ic(df["close"], 50, 200, 24),
            "slope_ema50": information_coefficient(ema_slope_angle.reference_feature(df, ema_period=50), ema_slope_angle.compute(df, ema_period=50, horizon=24)),
        }
        rows[p] = rec
        print(f"{p.split('/')[0]:<8}" + "".join(f"{rec[c]:>14.4f}" for c in cols))
    if rows:
        print("-" * (8 + 14 * len(cols)))
        print(f"{'MEDIAN':<8}" + "".join(f"{np.median([rows[p][c] for p in rows]):>14.4f}" for c in cols))


if __name__ == "__main__":
    main()
