"""
Таргет: Volume Regime Shift — относительное изменение среднего объёма
на горизонте H (объёмный аналог `atr_ratio`, но по `volume`, а не по range).

Гипотеза: подобно волатильности (atr_ratio: vol-clustering — высокая/низкая
волатильность кластеризуется во времени), средний объём может вести себя
аналогично — фаза накопления (низкий объём) сменяется фазой расширения
(высокий объём) предсказуемым образом. Это проверяет, несёт ли РЯД ОБЪЁМА
(до сих пор не использованный ни в одном таргете библиотеки) самостоятельную
информацию, отличную от диапазона цены (ATR/BB).

target[t] = mean(volume[t+1..t+horizon]) / mean(volume[t-vol_period+1..t]) − 1
  > 0 → ожидается расширение объёма относительно текущей нормы
  < 0 → ожидается сжатие объёма
  Клиппинг ratio ∈ [0.1, 10] → target ∈ [-0.9, 9] (защита от выбросов на
  низколиквидных барах с volume≈0).

Direction-agnostic, континуальный, БЕЗ цензуры (всегда определён на
фиксированном окне).

⚠️ reference_feature — past-only: тот же ratio, но "текущее окно vs более
длинное" (momentum объёма за уже закрытые бары). Lookahead отсутствует.
"""
import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(
    df: pd.DataFrame,
    vol_period: int = 48,
    horizon: int = 24,
) -> pd.Series:
    """
    vol_now[t]    = mean(volume[t-vol_period+1 .. t])           (past-only, включая t)
    vol_future[t] = mean(volume[t+1 .. t+horizon])               (future)
    target[t] = clip(vol_future / vol_now, 0.1, 10) − 1
    """
    vol = df["volume"]
    vol_now = vol.rolling(vol_period).mean()
    vol_future = vol.rolling(horizon).mean().shift(-horizon)

    ratio = (vol_future / vol_now.replace(0, np.nan)).clip(0.1, 10.0)
    target = ratio - 1.0

    target.iloc[:vol_period] = np.nan
    target.iloc[-horizon:] = np.nan
    return target.rename(f"vol_regime_shift_p{vol_period}_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    vol_period: int = 48,
    horizon: int = 24,
    **kwargs,
) -> pd.Series:
    """
    Past-only: момент объёма — отношение среднего объёма за последние
    `horizon` баров к среднему за `vol_period` баров (та же конструкция,
    что и target, но оба окна в прошлом).
    Гипотеза: если объём недавно расширялся относительно нормы — он с
    некоторой вероятностью продолжит расширяться (или, наоборот, развернётся
    к норме — знак IC покажет какой эффект доминирует).
    """
    vol = df["volume"]
    vol_short = vol.rolling(horizon).mean()
    vol_long = vol.rolling(vol_period).mean()
    ratio = (vol_short / vol_long.replace(0, np.nan)).clip(0.1, 10.0)
    feat = ratio - 1.0
    return feat.rename(f"past_vol_regime_shift_p{vol_period}_h{horizon}")
