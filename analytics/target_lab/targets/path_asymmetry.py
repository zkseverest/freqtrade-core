"""
Таргет T23: Path Asymmetry — направление как асимметрия ПУТИ (MFE − MAE), короткий горизонт.

Гипотеза (ETH_Solo, 2026-07): endpoint-направление на ETH OOS мёртво, но БЕЗНАКОВЫЕ
path-величины частично переносятся (excursion_atr/MAE: `time` 0.118→0.118 IS≈OOS).
Направление переформулируем через путь: «хороший лонг — тот, у которого запас хода вверх
(MFE) больше просадки (MAE) в первые часы». Это ровно то, что убивает сделки по статистике
стопов (выбивание в первые часы).

  target = (MFE_long − MAE_long) / ATR за horizon (короткий, 3–5 баров)
         = ((fwd_high_max − close) − (close − fwd_low_min)) / ATR
         = (fwd_high_max + fwd_low_min − 2·close) / ATR

Знак >0 → у лонга преимущество пути; <0 → у шорта. Оба компонента из семейства
excursion (переносимого). Короткий горизонт 3–5h — зона, где жив C1-momentum (DA 0.66 H=8).

⚠️ regression. Lookahead только через shift(-horizon) (паттерн excursion_atr).
"""
import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(
    df: pd.DataFrame,
    horizon: int = 5,
    atr_period: int = 14,
    clip: float = 6.0,
) -> pd.Series:
    """target = (fwd_high_max + fwd_low_min − 2·close) / ATR, clip ±clip."""
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean().replace(0, np.nan)

    fwd_high = h.rolling(horizon).max().shift(-horizon)
    fwd_low = l.rolling(horizon).min().shift(-horizon)

    target = ((fwd_high + fwd_low - 2.0 * c) / atr).clip(-clip, clip)
    return target.rename(f"path_asym_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int = 5,
    atr_period: int = 14,
    **kwargs,
) -> pd.Series:
    """
    Past-only зеркало: та же асимметрия за ПРОШЛЫЕ horizon баров
    (past_high_max + past_low_min − 2·close[t−horizon]) / ATR.
    Если reference ≈ модель → таргет = короткая момент-автокорреляция (геометрия),
    как у extrema (roc 0.54 ≈ ML) — а не предсказание пути.
    """
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean().replace(0, np.nan)
    past_high = h.rolling(horizon).max()
    past_low = l.rolling(horizon).min()
    feat = (past_high + past_low - 2.0 * c.shift(horizon)) / atr
    return feat.replace([np.inf, -np.inf], np.nan).rename(f"past_path_asym_h{horizon}")
