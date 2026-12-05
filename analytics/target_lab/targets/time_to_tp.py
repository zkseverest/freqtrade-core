"""
Таргет: Time-to-Profit — число баров до первого касания ATR-барьера прибыли.
Гипотеза: волатильные периоды → цена быстрее достигает целевого уровня →
короткий time_to_tp; затишье → долгий time_to_tp или тайм-аут (цензура).

⚠️ Цензурирование: бары без касания TP за horizon кодируются значением = horizon
(потолок-артефакт). Это known limitation чистой regression-рамки —
честная survival-оценка (Kaplan-Meier/Cox) в FreqAI не реализуема
(нет модели предсказывающей hazard/survival function, только point-estimate regressors).

⚠️ Oracle/Tradability в Target Lab бессмысленны для исходной (direction-agnostic) версии:
target всегда положителен (число баров), у него нет знака → oracle_regression трактует
"долгое время до TP" как "сигнал на лонг", что даёт Sharpe −8…−14 и Tradability >100%
(см. T15 первый прогон, ARCHIVE). Параметр `direction` фиксирует одну сторону —
это позволяет хотя бы корректно интерпретировать IC/Stability относительно
одного направления, но не делает oracle-метрики осмысленными (см. вердикт T15 rerun).
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

TARGET_TYPE = "regression"
HORIZON_TYPE = "barrier"


def compute(
    df: pd.DataFrame,
    horizon: int = 24,
    TP_K: float = 1.0,
    direction: str = "long",
    atr_period: int = 14,
) -> pd.Series:
    """
    direction='long':  TP = entry + TP_K × ATR(14), смотрим high (движение вверх).
    direction='short': TP = entry − TP_K × ATR(14), смотрим low  (движение вниз — профит шорта).
    target = индекс первого бара (1..horizon) где барьер пробит, иначе = horizon (censored).
    O(n) реализация через векторизованный np.where внутри окна (паттерн atr_hit_21).
    """
    close = df["close"].values
    high  = df["high"].values
    low   = df["low"].values
    atr   = ta.atr(df["high"], df["low"], df["close"], length=atr_period).values

    n = len(close)
    labels = np.full(n, np.nan, dtype=np.float32)

    for i in range(n - horizon):
        a = atr[i]
        if np.isnan(a) or a <= 0:
            continue
        if direction == "long":
            tp = close[i] + TP_K * a
            fwd = high[i + 1: i + 1 + horizon]
            hits = np.where(fwd >= tp)[0]
        else:  # short
            tp = close[i] - TP_K * a
            fwd = low[i + 1: i + 1 + horizon]
            hits = np.where(fwd <= tp)[0]
        labels[i] = (hits[0] + 1) if len(hits) > 0 else horizon  # censored → потолок

    target = pd.Series(labels, index=df.index)
    # первые atr_period баров невалидны (нет ATR)
    target.iloc[:atr_period] = np.nan
    # последние horizon баров невалидны (нет будущего окна)
    target.iloc[-horizon:] = np.nan
    return target.rename(f"time_to_tp_{direction}_K{TP_K}_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int = 24,
    direction: str = "long",
    atr_period: int = 14,
    **kwargs,
) -> pd.Series:
    """
    Past-only: текущая нормированная волатильность ATR/close (направление не влияет —
    волатильность симметрична, влияет только на скорость достижения барьера в любую сторону).
    Ожидание: высокая vol → быстрее достигается TP → ОТРИЦАТЕЛЬНАЯ корреляция с таргетом
    (большая vol → меньшее число баров до касания).
    """
    atr = ta.atr(df["high"], df["low"], df["close"], length=atr_period)
    feat = atr / df["close"]
    return feat.replace([np.inf, -np.inf], np.nan).rename(f"atr{atr_period}_ratio")
