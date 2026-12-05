"""
PPRFreqAI_1h_EMA_V3 — Вариант 3: Regime-Weighted Target
=========================================================
Наследует PPRFreqAI_1h_EMA_v2. Переопределяет только set_freqai_targets.

Логика: подавляем таргет на 80% при нейтральном 4h режиме (trend=0.5).
Модель учится предсказывать ~0 в боковике → не проходит порог → не входит.
Веса: бычий/медвежий = 1.0 (полная сила), нейтраль = 0.2 (20%).
"""
from __future__ import annotations
import talib.abstract as ta
import pandas as pd
from pandas import DataFrame
from PPRFreqAI_1h_EMA_v2 import PPRFreqAI_1h_EMA_v2


class PPRFreqAI_1h_EMA_V3(PPRFreqAI_1h_EMA_v2):
    """Режимно-взвешенный EMA-таргет: ~0 в neutral 4h."""

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        close = dataframe["close"]
        eps   = 1e-9
        ema20 = ta.EMA(dataframe, timeperiod=20)
        ema50 = ta.EMA(dataframe, timeperiod=50)

        raw_8h  = ((ema20.shift(-8)  - close) / (close + eps)).clip(-0.05, 0.05)
        raw_16h = ((ema50.shift(-16) - close) / (close + eps)).clip(-0.05, 0.05)

        # Режим из фичей (уже вычислен в feature_engineering_standard)
        trend_4h = dataframe.get("%-4h_trend", pd.Series(0.5, index=dataframe.index))

        # Вес: нейтральный режим подавляется до 20% → модель учится молчать в боковике
        regime_weight = trend_4h.map({1.0: 1.0, 0.5: 0.2, 0.0: 1.0}).fillna(0.5)

        dataframe["&-target_ema20_8h"]  = raw_8h  * regime_weight
        dataframe["&-target_ema50_16h"] = raw_16h * regime_weight

        return dataframe
