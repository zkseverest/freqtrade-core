"""
T41 — Чистая доходность сделки «крест → обратный крест» (нативный исход правила).

Ближайший к торговой логике таргет: сделка живёт ровно столько, сколько живёт состояние
средних. Выход по первому из двух событий:
  а) обратное пересечение (короткая вернулась на другую сторону длинной),
  б) временной барьер `max_bars` (защита от бесконечных трендовых холдов).

Метка = знаковая доходность сделки за вычетом издержек, нормированная на ATR14 входа
(R-единицы, сопоставимо между парами и режимами волатильности) либо в долях цены.

Плюс перед T40: метка совпадает с реальной механикой стратегии без ML-выхода.
Минус (учитывать при чтении IC): длительности переменные, окна соседних событий
перекрываются → эффективное число независимых наблюдений меньше номинального.

Вне баров пересечения метка = 0.0 (запрет #24). Хвост без завершённой сделки → NaN.
Lookahead: только будущие бары внутри окна собственной сделки.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/dev/trade")
from analytics.signals._ma_cross_core import (  # noqa: E402
    atr as _atr,
    cross_dir,
    primary_params,
    spread,
)

TARGET_TYPE = "regression"
HORIZON_TYPE = "event"


def compute(
    df: pd.DataFrame,
    max_bars: int = 60,
    cost_frac: float = 0.0012,
    mode: str = "atr",
    clip: float = 6.0,
) -> pd.Series:
    """
    mode: 'atr' — доходность в R (÷ ATR14 входа) | 'pct' — в долях цены.
    max_bars — временной барьер; cost_frac — round-trip издержки долей цены.
    """
    n = len(df)
    if n == 0:
        return pd.Series(dtype=float, index=df.index, name="ma_cross_netret")

    sp, lp, kind = primary_params()
    op = df["open"].to_numpy(float)
    a = _atr(df).to_numpy(float)
    cdir = cross_dir(df, sp, lp, kind).to_numpy(float)
    sprd = spread(df, sp, lp, kind).to_numpy(float)

    lab = np.full(n, 0.0, dtype=float)
    for t in range(n - 1):
        d = cdir[t]
        if d == 0.0:
            continue
        entry = op[t + 1]
        if not np.isfinite(entry) or entry <= 0:
            lab[t] = np.nan
            continue
        # ищем обратный крест: первый бар, где знак spread стал противоположен d
        exit_i = -1
        limit = min(t + max_bars, n - 2)
        for j in range(t + 1, limit + 1):
            if np.isfinite(sprd[j]) and np.sign(sprd[j]) == -d:
                exit_i = j
                break
        if exit_i < 0:
            exit_i = limit
            if exit_i <= t:
                lab[t] = np.nan
                continue
        exit_price = op[exit_i + 1]          # выход тоже на открытии следующего бара
        gross = d * (exit_price - entry) / entry
        net = gross - cost_frac
        if mode == "atr":
            risk = a[t]
            lab[t] = np.nan if not np.isfinite(risk) or risk <= 0 else net * entry / risk
        else:
            lab[t] = net
    # хвост: сделки, которые не успели завершиться внутри данных
    tail = max(0, n - max_bars - 2)
    unfinished = cdir[tail:] != 0
    lab[tail:][unfinished] = np.nan
    return pd.Series(lab, index=df.index, name=f"ma_cross_netret_{mode}").clip(-clip, clip)


def reference_feature(df: pd.DataFrame, **kwargs) -> pd.Series:
    """
    Past-only якорь: наклон длинной средней ÷ ATR — «есть ли вообще тренд под крестом».

    Если модель ≈ этот якорь, весь эдж сводится к «торгуй кресты по тренду старшей средней»,
    и ML не нужен — достаточно правила.
    """
    sp, lp, kind = primary_params()
    from analytics.signals._ma_cross_core import moving_average
    ma_l = moving_average(df["close"], lp, kind)
    return ((ma_l - ma_l.shift(10)) / (10 * _atr(df))).clip(-5, 5).rename("ref_long_slope_atr")
