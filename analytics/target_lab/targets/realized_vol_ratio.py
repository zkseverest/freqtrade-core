"""
Таргет: Realized Volatility Ratio — изменение реализованной волатильности через N часов
Гипотеза: реализованная волатильность (std лог-доходностей) предсказуема через текущие
характеристики рынка. После высокой RV она mean-reverts, после затишья — расширяется.
Оценка строже ATR Ratio — std использует полную информацию о распределении returns.
"""
import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(df: pd.DataFrame, rv_period: int, horizon: int) -> pd.Series:
    """
    rv_current = std(log_returns) за последние rv_period баров
    rv_future  = std(log_returns) за следующие horizon баров [t+1..t+horizon]
    target = rv_future / rv_current - 1
    Trick: shift(-horizon).rolling(horizon).std() = std по барам [t+1..t+horizon].
    """
    log_returns = np.log(df["close"] / df["close"].shift(1))
    rv_current = log_returns.rolling(rv_period).std()
    rv_current = rv_current.where(rv_current > 1e-10, np.nan)
    # std по будущим horizon барам: shift(-horizon) даёт [t+horizon], rolling(horizon) идёт назад → [t+1..t+horizon]
    rv_future = log_returns.shift(-horizon).rolling(horizon).std()
    target = rv_future / rv_current - 1
    return target.rename(f"target_rv_ratio_{rv_period}p_{horizon}h")


def reference_feature(df: pd.DataFrame, rv_period: int = 24, **kwargs) -> pd.Series:
    """
    Процентильный ранг текущей RV в скользящем окне 200 свечей.
    Низкий ранг = затишье (RV ожидает расширения), высокий = уже высокая RV.
    """
    log_returns = np.log(df["close"] / df["close"].shift(1))
    rv_current = log_returns.rolling(rv_period).std()
    return rv_current.rolling(200).rank(pct=True).rename(f"rv_percentile_{rv_period}p")
