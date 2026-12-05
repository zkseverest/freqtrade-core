"""
Широкий скрининг по ВСЕМ доступным парам на заданном ТФ.
Запуск: ... -m target_lab._broad_screen <tf>

Цели (IC reference→target, честная past-only метрика, горизонт 24 бара):
  трендовые (нормированные): traj_slope_n, traj_mono_n, traj_h24_n, persist_50/200
  направленные (РАВНОЕ сравнение): fwd_sharpe, fwd_sortino  ← ответ на вопрос про Шарп/Сортино
Вывод: медиана IC по парам + доля пар с IC>0 и IC>0.02.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from target_lab.core.data import load_feather
from target_lab.core.tests import information_coefficient
from target_lab.targets import forward_sharpe, forward_sortino
from target_lab.targets import price_trajectory as pt

USERDATA = "/home/dev/trade/user-data-ai"
DATADIR = Path(USERDATA) / "data" / "binance" / "futures"
TIMERANGE = "20250101-20260101"
H = 24


def list_pairs(tf: str) -> list[str]:
    names = sorted(p.name.split("_USDT_USDT")[0] for p in DATADIR.glob(f"*_USDT_USDT-{tf}-futures.feather"))
    return [f"{n}/USDT:USDT" for n in names]


def persist_ic(close: pd.Series, ef: int, es: int, hh: int) -> float:
    r = np.sign((close.ewm(span=ef, adjust=False).mean() - close.ewm(span=es, adjust=False).mean()).values)
    n = len(r)
    tgt = np.full(n, np.nan)
    ref = np.full(n, np.nan)
    for t in range(n - hh):
        if not np.isnan(r[t]) and not np.isnan(r[t + 1 : t + 1 + hh]).any():
            tgt[t] = np.mean(r[t + 1 : t + 1 + hh] == r[t])
    for t in range(hh, n):
        if not np.isnan(r[t]) and not np.isnan(r[t - hh : t]).any():
            ref[t] = np.mean(r[t - hh : t] == r[t])
    d = r != 0
    return information_coefficient(pd.Series(ref, index=close.index).where(d), pd.Series(tgt, index=close.index).where(d))


TARGETS = {
    "traj_slope_n": lambda df: information_coefficient(pt.reference_feature(df, mode="slope", normalize=True), pt.compute(df, mode="slope", normalize=True)),
    "traj_mono_n": lambda df: information_coefficient(pt.reference_feature(df, mode="mono", normalize=True), pt.compute(df, mode="mono", normalize=True)),
    "traj_h24_n": lambda df: information_coefficient(pt.reference_feature(df, mode="h24", normalize=True), pt.compute(df, mode="h24", normalize=True)),
    "persist50/200": lambda df: persist_ic(df["close"], 50, 200, H),
    "fwd_sharpe": lambda df: information_coefficient(forward_sharpe.reference_feature(df, horizon=H), forward_sharpe.compute(df, horizon=H)),
    "fwd_sortino": lambda df: information_coefficient(forward_sortino.reference_feature(df, horizon=H), forward_sortino.compute(df, horizon=H)),
}


def main() -> None:
    tf = sys.argv[1] if len(sys.argv) > 1 else "1h"
    pairs = list_pairs(tf)
    print(f"\n### ТФ={tf}  пар={len(pairs)}  (IC reference→target, горизонт {H} баров)")
    res = {k: [] for k in TARGETS}
    for p in pairs:
        try:
            df = load_feather(USERDATA, "binance", p, tf, "futures", TIMERANGE)
        except Exception:
            continue
        for k, fn in TARGETS.items():
            try:
                v = fn(df)
                if not np.isnan(v):
                    res[k].append(v)
            except Exception:
                pass
    print(f"{'target':<16}{'median IC':>11}{'%pairs>0':>11}{'%pairs>.02':>12}{'n':>5}")
    for k, vals in res.items():
        if not vals:
            print(f"{k:<16}  (нет данных)")
            continue
        a = np.array(vals)
        print(f"{k:<16}{np.median(a):>11.4f}{100*np.mean(a>0):>10.0f}%{100*np.mean(a>0.02):>11.0f}%{len(a):>5}")
    # корреляция Шарп↔Сортино по парам (по самим таргетам на BTC как пример)
    try:
        df = load_feather(USERDATA, "binance", "BTC/USDT:USDT", tf, "futures", TIMERANGE)
        sh = forward_sharpe.compute(df, horizon=H)
        so = forward_sortino.compute(df, horizon=H)
        c = pd.concat([sh, so], axis=1).dropna()
        print(f"\ncorr(fwd_sharpe, fwd_sortino) на BTC {tf}: {c.iloc[:,0].corr(c.iloc[:,1]):.3f} (таргеты); "
              f"corr ref: {forward_sharpe.reference_feature(df,horizon=H).corr(forward_sortino.reference_feature(df,horizon=H)):.3f}")
    except Exception as ex:  # noqa: BLE001
        print(f"corr check failed: {ex}")


if __name__ == "__main__":
    main()
