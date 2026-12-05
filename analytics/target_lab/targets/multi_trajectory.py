"""
Таргет: Многоточечная траектория будущей цены (Multi-Target Trajectory).

Гипотеза: Модель предсказывает не одно число, а форму движения по 5 горизонтам
(1h, 3h, 6h, 12h, 24h). Если короткий и длинный конец траектории сонаправлены
и монотонно растут — это устойчивый тренд (Сценарий A), а не шум.

Варианты:
  h1, h3, h6, h12, h24  — индивидуальные горизонты (простой pct_return, clipped).
  slope_1_24             — нормированный наклон траектории: (t24 - t1) / 4.
                           Положительный = траектория направлена вверх к 24h.
                           Используется как единый oracle-сигнал направления.

Семантика:
  target[t] > 0  → цена через N часов выше текущей (long opportunity)
  target[t] < 0  → цена ниже (short opportunity)
  |target| = ожидаемый % движения

Lookahead: только в compute() через shift(-N). reference_feature — строго past-only.
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(
    df: pd.DataFrame,
    horizon: int,
    mode: str = "return",
    clip: float = 0.10,
) -> pd.Series:
    """
    mode='return': будущий % return через `horizon` свечей.
    mode='slope': наклон траектории (t24 - t1) / 4; horizon игнорируется (всегда 1→24).
    """
    if mode == "slope":
        t1  = df["close"].shift(-1)  / df["close"] - 1
        t24 = df["close"].shift(-24) / df["close"] - 1
        target = ((t24 - t1) / 4).clip(-clip / 2, clip / 2)
        return target.rename("trajectory_slope_1_24")

    target = (df["close"].shift(-horizon) / df["close"] - 1).clip(-clip, clip)
    return target.rename(f"trajectory_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int,
    mode: str = "return",
    **kwargs,
) -> pd.Series:
    """
    Past-only: прошлый % return за тот же горизонт.
    Тест на автокорреляцию: предсказывает ли прошлое движение будущее?
    Для slope — прошлое движение за 24h.
    """
    if mode == "slope":
        past_h = 24
    else:
        past_h = horizon

    past_ret = df["close"].pct_change(past_h)
    return past_ret.rename(f"past_ret_{past_h}h")
