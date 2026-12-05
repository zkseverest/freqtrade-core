"""
Target: Детектор локальных экстремумов (минимумов/максимумов) цены.

Логика:
  1. argrelextrema находит локальные минимумы по low и максимумы по high
     в окне ±ORDER баров (только в прошлом при инференсе).
  2. Метки: local_min → -1, local_max → +1, остальные → 0.
  3. Gaussian smoothing (σ = ORDER/4) размазывает сигнал вокруг экстремума
     чтобы регрессор обучался "подходить" к нему плавно.

Семантика:
  - target[t] < -0.3 → "текущая свеча близка к локальному минимуму" → ожидаем отскок вверх
  - target[t] > +0.3 → "текущая свеча близка к локальному максимуму" → ожидаем отскок вниз
  - |target[t]| < 0.3 → нейтральная зона

Look-ahead: присутствует только в target (uses ±ORDER future bars для разметки).
reference_feature: строго past-only — позиция цены в окне [t-ORDER, t].

Oracle (из batch_run_extrema.py):
  Открывает позицию против экстремума, TP = entry ± ATR_MULT × ATR(14),
  time_stop = параметр из VARIANTS. Без SL — верхняя граница возможностей.
"""
import numpy as np
import pandas as pd
import pandas_ta as ta
from scipy.signal import argrelextrema
from scipy.ndimage import gaussian_filter1d

TARGET_TYPE = "regression"
HORIZON_TYPE = "extrema"  # не фиксированный горизонт


def compute(
    df: pd.DataFrame,
    order: int,
    time_stop_h: int = 24,  # принимаем но не используем — для единообразия сигнатуры
    atr_period: int = 14,
) -> pd.Series:
    """
    Smoothed local extrema label.
    order — полуокно поиска экстремума (баров с каждой стороны).
    Gaussian σ = order / 4.
    """
    lows = df["low"].values
    highs = df["high"].values
    n = len(df)

    labels = np.zeros(n, dtype=float)

    min_idx = argrelextrema(lows, np.less_equal, order=order)[0]
    max_idx = argrelextrema(highs, np.greater_equal, order=order)[0]

    labels[min_idx] = -1.0
    labels[max_idx] = 1.0

    sigma = max(1.0, order / 4.0)
    labels_smooth = gaussian_filter1d(labels, sigma=sigma)

    # нормируем минимумы и максимумы независимо чтобы оба достигали ±1
    pos = np.where(labels_smooth > 0, labels_smooth, 0.0)
    neg = np.where(labels_smooth < 0, labels_smooth, 0.0)
    max_pos = pos.max()
    min_neg = abs(neg.min())
    if max_pos > 0:
        pos /= max_pos
    if min_neg > 0:
        neg /= min_neg
    labels_smooth = pos + neg

    target = pd.Series(labels_smooth, index=df.index)
    # первые order баров невалидны (нет истории для argrelextrema)
    target.iloc[:order] = np.nan

    return target.rename(f"target_extrema_order{order}")


def reference_feature(
    df: pd.DataFrame,
    order: int,
    **kwargs,
) -> pd.Series:
    """
    Past-only сигнал: позиция close в диапазоне [t-order, t], шкала [-1, 1].
    -1 = у нижней границы (потенциальный минимум), +1 = у верхней (потенциальный максимум).
    """
    window = order + 1
    past_high = df["high"].rolling(window).max()
    past_low = df["low"].rolling(window).min()
    rng = (past_high - past_low).replace(0, np.nan)
    pos = (df["close"] - past_low) / rng
    feature = 2.0 * pos - 1.0  # [-1, 1]
    return feature.rename(f"extrema_pos_order{order}")
