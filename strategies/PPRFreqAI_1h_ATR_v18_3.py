"""
PPRFreqAI_1h_ATR_v18_3 — v18_deriv + группы Feature Lab `divergence` и `smart_money`
=====================================================================================

Наследование: v18_3 → v18 → v17 → v16 → v15 → v9.
Добавляет две новые группы признаков из Feature Lab (точный код модулей,
скопирован в strategies/fl_divergence.py и strategies/fl_smart_money.py):

  • divergence  — дивергенции цены vs RSI(14/21)/MACD (направленные/пиковые/
                  корреляционные/персистентность). Только close. ~48 фич.
  • smart_money — SMC: FVG / Order Blocks / BOS-CHoCH / EQH-EQL. OHLC. ~35 фич.

Обе группы lookahead-safe (модули причинные: FVG через h[i-2], BOS через
rolling.max().shift(1), всё rolling backward). Данные — только OHLC (доп. не нужны).

Включение — через freqai.feature_groups: ["...","divergence","smart_money"].
Модель меняется (новые фичи) → требуется обучение (reuse невозможен).
"""

from __future__ import annotations

import numpy as np
from pandas import DataFrame

from PPRFreqAI_1h_ATR_v18 import PPRFreqAI_1h_ATR_v18
# top-level импорт модулей Feature Lab: strategies/ в sys.path только при загрузке
from fl_divergence import build as _build_div
from fl_smart_money import build as _build_smc


class PPRFreqAI_1h_ATR_v18_3(PPRFreqAI_1h_ATR_v18):
    """v18_3: v18_deriv + divergence + smart_money (точные модули Feature Lab)."""

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        # v18: baseline + levels + strategy_metrics + deriv
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)
        if dataframe.empty:
            return dataframe

        # ── divergence (только close) ──
        if "divergence" in self.feature_groups:
            d = _build_div(dataframe[["close"]].copy())
            for col in d.columns:
                dataframe[f"%-{col}"] = (
                    d[col].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float32")
                )

        # ── smart_money (OHLC) ──
        if "smart_money" in self.feature_groups:
            s = _build_smc(dataframe[["open", "high", "low", "close"]].copy())
            for col in s.columns:
                dataframe[f"%-{col}"] = (
                    s[col].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float32")
                )

        return dataframe
