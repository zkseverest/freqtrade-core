"""
Таргет: Forward Sortino — коэффициент Сортино будущих возвратов на горизонте N баров.

Гипотеза: как и Forward Sharpe, но в знаменателе только downside-волатильность
(LPM-2 относительно MAR=0). Идея — штрафовать таргет за просадки, но НЕ штрафовать
за резкий рост. Для лонг-режима это «более честный» risk-adjusted таргет: сильное
направленное движение вверх с малыми откатами даёт высокий Сортино, даже если общая
дисперсия большая.

Отличие от forward_sharpe:
- Sharpe: mean / std(всех возвратов) — штрафует любую дисперсию
- Sortino: mean / downside_dev — штрафует только дисперсию убыточных баров

⚠️ ВАЖНО (см. инструкцию агента 05): знак таргета = знак среднего будущего возврата,
поэтому оракул на этом таргете ТАВТОЛОГИЧЕН (Oracle Sharpe / WR искусственно завышены).
Единственная честная метрика предсказуемости — IC (past-only reference_feature → target).

⚠️ forward_sortino.reference_feature — past-only. Нет lookahead.
"""
import numpy as np
import pandas as pd

TARGET_TYPE  = "regression"
HORIZON_TYPE = "fixed"


def _downside_dev(window: np.ndarray, mar: float = 0.0) -> float:
    """
    LPM-2 (lower partial moment, порядок 2) относительно MAR.
    DD = sqrt( mean( min(r - MAR, 0)^2 ) ) по ВСЕМ наблюдениям окна.
    """
    neg = np.minimum(window - mar, 0.0)
    return float(np.sqrt(np.mean(neg ** 2)))


def compute(
    df: pd.DataFrame,
    horizon: int = 24,
    mar: float = 0.0,
    min_std: float = 1e-6,
    clip: float = 10.0,
    **kwargs,
) -> pd.Series:
    """
    Сортино возвратов на следующих horizon барах.

    Формула: mean(ret[t+1 .. t+horizon]) / downside_dev(ret[...]) * sqrt(horizon)
    sqrt(horizon) — нормировка на длину окна (сравнимость при разных horizon).

    Окна без единого убыточного бара (DD=0) → знаменатель = min_std (Сортино упрётся
    в clip). Итог клипуется в [-clip, +clip] для устойчивости ML-таргета.

    Знак = направление: положительный → long-режим, отрицательный → short-режим.
    """
    ret = df["close"].pct_change().values
    n = len(ret)
    labels = np.full(n, np.nan, dtype=np.float32)

    for i in range(n - horizon):
        window = ret[i + 1: i + 1 + horizon]
        if np.any(np.isnan(window)):
            continue
        dd = _downside_dev(window, mar)
        if dd < min_std:
            dd = min_std
        val = np.mean(window) / dd * np.sqrt(horizon)
        labels[i] = float(np.clip(val, -clip, clip))

    target = pd.Series(labels, index=df.index)
    # последние horizon баров невалидны
    target.iloc[-horizon:] = np.nan
    return target.rename(f"fwd_sortino_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int = 24,
    mar: float = 0.0,
    min_std: float = 1e-6,
    **kwargs,
) -> pd.Series:
    """
    Past-only аналог: Сортино возвратов на ПРЕДЫДУЩИХ horizon барах.
    Гипотеза: если рынок уже показывает направленное движение с малыми просадками
    (высокий прошлый Сортино), тренд может продолжиться → положительная IC.

    ⚠️ ТОЛЬКО прошлые данные. rolling по закрытым барам = ок, lookahead нет.
    """
    ret = df["close"].pct_change()

    def _roll_downside(x: np.ndarray) -> float:
        neg = np.minimum(x - mar, 0.0)
        dd = np.sqrt(np.mean(neg ** 2))
        return dd if dd >= min_std else min_std

    mean_w = ret.rolling(horizon).mean()
    dd_w = ret.rolling(horizon).apply(_roll_downside, raw=True)
    past_sortino = mean_w / dd_w * np.sqrt(horizon)
    return past_sortino.rename(f"past_sortino_h{horizon}")
