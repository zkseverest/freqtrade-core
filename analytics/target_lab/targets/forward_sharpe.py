"""
Таргет: Forward Sharpe — коэффициент Шарпа будущих возвратов на горизонте N баров.

Гипотеза: если на следующих N барах возвраты стабильно направленные (высокий Шарп
по модулю), то движение предсказуемо. Знак таргета совпадает со знаком среднего
возврата → модель учится предсказывать И качество И направление.

Отличие от atr_hit_21:
- atr_hit: дискретный {-1, 0, +1} — «TP сработало или нет»
- forward_sharpe: непрерывный ≈ [-5, +5] — «насколько хорошей была торговля long/short»

Комбинирование (в populate_entry_trend):
  signal = (atr_hit > tA) & (sharpe > tB)   # AND-правило (рекомендуется)
  — ИЛИ —
  signal = (atr_hit * sharpe_norm > t)       # PRODUCT (требует калибровки шкал)

⚠️ forward_sharpe.reference_feature — past-only. Нет lookahead.
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

TARGET_TYPE  = "regression"
HORIZON_TYPE = "fixed"

_SQRT_YEAR_1H = np.sqrt(24 * 365)   # аннуализация для 1h ТФ


def compute(
    df: pd.DataFrame,
    horizon: int = 24,
    min_std: float = 1e-6,
    **kwargs,
) -> pd.Series:
    """
    Шарп возвратов на следующих horizon барах.

    Формула: mean(ret[t+1 .. t+horizon]) / std(ret[t+1 .. t+horizon]) * sqrt(horizon)
    sqrt(horizon) — нормировка на длину окна (не аннуализация): делает таргет
    сравнимым при разных horizon.

    Диапазон: теоретически неограничен, практически ≈ [-5, +5].
    Знак = направление: положительный → long-режим, отрицательный → short-режим.
    """
    ret = df["close"].pct_change().values
    n = len(ret)
    labels = np.full(n, np.nan, dtype=np.float32)

    for i in range(n - horizon):
        window = ret[i + 1: i + 1 + horizon]
        if np.any(np.isnan(window)):
            continue
        std_w = np.std(window, ddof=1)
        if std_w < min_std:
            continue
        labels[i] = np.mean(window) / std_w * np.sqrt(horizon)

    target = pd.Series(labels, index=df.index)
    # последние horizon баров невалидны
    target.iloc[-horizon:] = np.nan
    return target.rename(f"fwd_sharpe_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int = 24,
    **kwargs,
) -> pd.Series:
    """
    Past-only аналог: Шарп возвратов на предыдущих horizon барах.
    Логика: если рынок уже демонстрирует направленный тренд (высокий Шарп прошлого),
    то с некоторой вероятностью тренд продолжится → положительная IC с таргетом.

    ⚠️ ТОЛЬКО прошлые данные. rolling().mean() / rolling().std() = ок.
    """
    ret = df["close"].pct_change()
    mean_w = ret.rolling(horizon).mean()
    std_w = ret.rolling(horizon).std().replace(0, np.nan)
    past_sharpe = mean_w / std_w * np.sqrt(horizon)
    return past_sharpe.rename(f"past_sharpe_h{horizon}")
