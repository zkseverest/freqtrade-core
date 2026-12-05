"""
Таргет: Логарифмический return (Log Return).

Гипотеза: log(P_t+N / P_t) даёт более симметричное и нормальное распределение,
чем простой % return. Симметричность улучшает fit LightGBM/XGBoost (меньше влияние
экстремальных свечей). Лог-returns аддитивны по времени → корректнее суммируются
для multi-horizon анализа.

Сравнение с multi_trajectory (который использует % return):
  - Для малых N (< 10%): log_return ≈ pct_return (разница < 0.5%)
  - Для больших движений: log(-50%) < pct(-50%), log(+100%) < pct(+100%)
    → лог "штрафует" экстремальные события → более стабильный target для регрессии

Варианты: 6h, 8h, 12h, 24h (охватывают от краткосрочного до суточного горизонта).

reference_feature: прошлый log-return за тот же горизонт (тест автокорреляции).
"""
import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(
    df: pd.DataFrame,
    horizon: int,
    clip: float = 0.10,
) -> pd.Series:
    """
    log(close.shift(-horizon) / close), clipped ±clip.
    Для предотвращения деления на 0 — close > 0 гарантировано для BTC.
    """
    log_ret = np.log(df["close"].shift(-horizon) / df["close"])
    return log_ret.clip(-clip, clip).rename(f"log_return_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int,
    **kwargs,
) -> pd.Series:
    """
    Past-only: прошлый log-return за тот же горизонт.
    Тест: есть ли персистентность (momentum) в лог-returns?
    """
    past_log_ret = np.log(df["close"] / df["close"].shift(horizon))
    return past_log_ret.rename(f"past_log_ret_{horizon}h")
