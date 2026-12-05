"""
Таргет: Parkinson NATR — нормализованное изменение волатильности через N часов
Гипотеза: оценка Паркинсона (использует High/Low каждой свечи) в 4-5× точнее
close-to-close по информации. Нормировка на NATR делает таргет сравнимым между
разными монетами — ключевое преимущество для мульти-ассет FreqAI модели.
"""
import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(df: pd.DataFrame, lookback: int, horizon: int) -> pd.Series:
    """
    park_single = sqrt(1/(4*ln(2))) * |log(high/low)| — оценка Паркинсона для одной свечи
    park_current = rolling mean за lookback баров
    park_future  = rolling mean за следующие horizon баров [t+1..t+horizon]
    natr_current = atr14 / close * 100  (нормировщик по цене актива)
    target = (park_future / park_current - 1) / natr_current
    """
    park_coef = 1.0 / (4.0 * np.log(2))
    park_single = np.sqrt(park_coef) * np.abs(np.log(df["high"] / df["low"]))

    park_current = park_single.rolling(lookback).mean()
    park_current = park_current.where(park_current > 1e-10, np.nan)

    # Будущая vol: среднее по [t+1..t+horizon]
    park_future = park_single.shift(-horizon).rolling(horizon).mean()

    # NATR для нормировки по ценовому масштабу актива
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift(1)).abs()
    lc = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    natr_current = (atr14 / df["close"] * 100).where(lambda x: x > 1e-6, np.nan)

    raw_ratio = park_future / park_current - 1
    target = raw_ratio / natr_current
    return target.rename(f"target_park_natr_{lookback}p_{horizon}h")


def reference_feature(df: pd.DataFrame, lookback: int = 12, **kwargs) -> pd.Series:
    """
    Процентильный ранг текущей vol Паркинсона в окне 200 свечей.
    Нормализован — пригоден для мульти-ассет сравнения.
    """
    park_coef = 1.0 / (4.0 * np.log(2))
    park_single = np.sqrt(park_coef) * np.abs(np.log(df["high"] / df["low"]))
    park_current = park_single.rolling(lookback).mean()
    return park_current.rolling(200).rank(pct=True).rename(f"park_percentile_{lookback}p")
