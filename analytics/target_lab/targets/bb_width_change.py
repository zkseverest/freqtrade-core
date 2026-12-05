"""
Таргет: BB Width Change — изменение ширины полос Боллинджера через N часов
Гипотеза: Bollinger Band Width — стандартный прокси сжатия/расширения волатильности.
После Squeeze (сжатия) часто следует импульс. XGBoost предсказывает изменение ширины
и позволяет классифицировать режим перед входом в сделку.
Отличие от ATR Ratio: BB Width — результат rolling std, реагирует быстрее и нелинейно.
"""
import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(df: pd.DataFrame, bb_period: int, bb_std: float, horizon: int) -> pd.Series:
    """
    bb_width = (upper - lower) / middle (относительная ширина полосы)
    target = mean(bb_width за следующие horizon баров) / bb_width_current - 1
    Положительный => ширина вырастет (расширение), отрицательный => сожмётся (Squeeze).
    """
    rolling_mean = df["close"].rolling(bb_period).mean()
    rolling_std = df["close"].rolling(bb_period).std()
    bb_width = (2 * bb_std * rolling_std) / rolling_mean
    bb_width = bb_width.where(bb_width > 1e-8, np.nan)
    # mean(bb_width) за следующие horizon баров [t+1..t+horizon]
    future_bb_width = bb_width.shift(-horizon).rolling(horizon).mean()
    target = future_bb_width / bb_width - 1
    return target.rename(f"target_bbw_{bb_period}p_{horizon}h")


def reference_feature(df: pd.DataFrame, bb_period: int = 20, bb_std: float = 2.0, **kwargs) -> pd.Series:
    """
    Процентильный ранг текущей BB Width в окне 200 свечей.
    Низкий ранг = Squeeze (ожидаем расширение), высокий = уже высокая ширина.
    """
    rolling_mean = df["close"].rolling(bb_period).mean()
    rolling_std = df["close"].rolling(bb_period).std()
    bb_width = (2 * bb_std * rolling_std) / rolling_mean
    return bb_width.rolling(200).rank(pct=True).rename(f"bbw_percentile_{bb_period}p")
