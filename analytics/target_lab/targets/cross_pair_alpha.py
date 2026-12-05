"""
Таргет: Cross-Pair Alpha — форвардная относительная доходность пары
относительно бенчмарка (BTC) на горизонте H.

target[t] = ret_pair[t, t+H] − ret_BTC[t, t+H]
  ret_X[t, t+H] = close_X[t+H] / close_X[t] − 1
  > 0 → пара ОБГОНИТ BTC за горизонт (положительная альфа)
  < 0 → пара ОТСТАНЕТ от BTC

⚠️ Для самого BTC (pair=BTC, benchmark=BTC) — ВЫРОЖДЕННЫЙ СЛУЧАЙ:
ret_pair ≡ ret_BTC → target ≡ 0 на всех барах. Это sanity-check
корректности формулы (разница тождественно равна нулю), а НЕ полноценный
прогон — IC/Oracle здесь не определены (нулевая дисперсия таргета).

reference_feature — past-only: ПРОШЛАЯ относительная доходность той же
пары vs BTC на окне [t−H, t]. Две конкурирующие гипотезы:
  - Cross-sectional momentum: пара, обгонявшая BTC в прошлом, продолжит
    обгонять (продолжение relative-trend)
  - Mean-reversion: избыточная альфа в прошлом разворачивается

Источник BTC: тот же `<PAIR>-<tf>-futures.feather`, читается через
core/data.load_feather (без shift — выравнивание по df.index, общий
индекс пары и бенчмарка совпадает на одной бирже/ТФ).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from target_lab.core.data import load_feather

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"

BENCHMARK_PAIR = "BTC/USDT:USDT"


def _load_benchmark_close(
    df_index: pd.DatetimeIndex,
    userdata_dir: str,
    benchmark: str,
    exchange: str,
    timeframe: str,
    candle_type: str,
    timerange: str,
) -> pd.Series:
    """Грузит close бенчмарка и выравнивает по индексу анализируемой пары."""
    bdf = load_feather(userdata_dir, exchange, benchmark, timeframe, candle_type, timerange)
    return bdf["close"].reindex(df_index).rename("benchmark_close")


def compute(
    df: pd.DataFrame,
    horizon: int = 24,
    userdata_dir: str = "/home/dev/trade/user-data-ai",
    benchmark: str = BENCHMARK_PAIR,
    exchange: str = "binance",
    timeframe: str = "1h",
    candle_type: str = "futures",
    timerange: str = "20250101-20260101",
    **kwargs,
) -> pd.Series:
    close = df["close"]
    bench = _load_benchmark_close(df.index, userdata_dir, benchmark, exchange, timeframe, candle_type, timerange)

    ret_pair = close.shift(-horizon) / close - 1.0
    ret_bench = bench.shift(-horizon) / bench - 1.0

    target = ret_pair - ret_bench
    target.iloc[-horizon:] = np.nan
    return target.rename(f"cross_pair_alpha_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int = 24,
    userdata_dir: str = "/home/dev/trade/user-data-ai",
    benchmark: str = BENCHMARK_PAIR,
    exchange: str = "binance",
    timeframe: str = "1h",
    candle_type: str = "futures",
    timerange: str = "20250101-20260101",
    **kwargs,
) -> pd.Series:
    close = df["close"]
    bench = _load_benchmark_close(df.index, userdata_dir, benchmark, exchange, timeframe, candle_type, timerange)

    ret_pair_past = close / close.shift(horizon) - 1.0
    ret_bench_past = bench / bench.shift(horizon) - 1.0

    feat = ret_pair_past - ret_bench_past
    return feat.rename(f"past_cross_pair_alpha_h{horizon}")
