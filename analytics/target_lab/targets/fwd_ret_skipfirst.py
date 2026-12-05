"""
Таргет T22: Forward Return Skip-First — дрейф ПОСЛЕ шумового окна входа.

Гипотеза (ETH_Solo, 2026-07): все проваленные direct-direction таргеты (traj_slope,
fwd_sharpe, log_return, dual_barrier — Spearman IS↔OOS −0.14…−0.34) были endpoint-таргетами
от бара входа t. По статистике стопы выбивает в ПЕРВЫЕ часы после входа (стоп-хант/шум),
и этот шум «загрязняет» метку. Убираем первые `skip` баров из метки: предсказываем
дрейф close[t+skip] → close[t+horizon], нормированный на ATR.

  target = (close[t+horizon] − close[t+skip]) / ATR(atr_period)

Знаковый (направление), но очищенный от шумового окна. Если и это не переносится
на OOS — direct-direction на ETH закрывается окончательно.

⚠️ regression. Lookahead только через shift(-N). Хвост (нет будущего) → NaN.
"""
import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(
    df: pd.DataFrame,
    horizon: int = 24,
    skip: int = 4,
    atr_period: int = 14,
    clip: float = 6.0,
) -> pd.Series:
    """
    target = (close.shift(-horizon) − close.shift(-skip)) / ATR, clip ±clip.
    skip < horizon обязательно. ATR — Wilder-сглаживание не нужен, rolling mean TR
    (как в excursion_atr/dual_barrier — единый стиль лаборатории).
    """
    assert skip < horizon, "skip должен быть меньше horizon"
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean().replace(0, np.nan)

    drift = c.shift(-horizon) - c.shift(-skip)
    target = (drift / atr).clip(-clip, clip)
    return target.rename(f"fwd_ret_skip{skip}_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int = 24,
    skip: int = 4,
    atr_period: int = 14,
    **kwargs,
) -> pd.Series:
    """
    Past-only зеркало: прошлый дрейф той же длины (close[t−skip] − close[t−horizon]) / ATR.
    Проверяет момент-персистентность: если reference ≈ модель → таргет = автокорреляция
    тренда (та же ловушка, что ema_distance), а не эдж.
    """
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean().replace(0, np.nan)
    past_drift = (c.shift(skip) - c.shift(horizon)) / atr
    return past_drift.replace([np.inf, -np.inf], np.nan).rename(f"past_drift_skip{skip}_h{horizon}")
