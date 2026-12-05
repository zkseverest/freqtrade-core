"""
PPRFreqAI_v5_M_T4_L2_C7C — Path-aware ATR target (max_up / max_down)
======================================================================
Наследует PPRFreqAI_v5_M_T4_L2_C5 (pruning, 122 фичи).
Hparams: P4 (extreme regularization).

Изменения (Этап 6.5, 2026-04-30):

  Таргет: вместо точки на горизонте — максимум/минимум пути в окне.
    max_up_Nh_atr  = (fwd_high[t+1..t+N].max() - close[t]) / close[t] / ATR_pct(14)
    max_down_Nh_atr = (close[t] - fwd_low[t+1..t+N].min()) / close[t] / ATR_pct(14)
    Clip [0, 5] ATR-единиц.

  Горизонты: 4h / 12h / 20h
    4h  — зона SL-риска (60% SL ≤ 4h из диагностики)
    12h — типичное окно TP (TP winners ~8–11h)
    20h — расширенное (max_trade_hours=28, ловит >90%)

  Условие входа LONG (асимметричное, под путь):
    max_down_4h < 0.8   — нет быстрого адверс-отката
    max_up_12h  > 1.5   — направление подтверждено
    max_up_20h  > 2.0   — устойчивое движение
    + ppr_long + do_predict == 1

  SHORT — зеркально.

Конфиг: config_ppr_t4_l2_c7c_bt.json
  identifier = ppr_t4_l2_c7c_bt1
"""

from __future__ import annotations

import logging

import numpy as np
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_v5_M_T4_L2_C5 import PPRFreqAI_v5_M_T4_L2_C5

logger = logging.getLogger(__name__)

# Горизонты path-aware таргета
_HORIZONS = [4, 12, 20]

# Пороги входа по путевым ATR-таргетам
_THR_DOWN_4H  = 0.8   # ≤: малый ранний адверс-откат
_THR_UP_12H   = 1.5   # ≥: подтверждённое направление
_THR_UP_20H   = 2.0   # ≥: устойчивое на длинном горизонте


class PPRFreqAI_v5_M_T4_L2_C7C(PPRFreqAI_v5_M_T4_L2_C5):
    """
    PPR x10 — pruning + path-aware ATR таргет.

    Изменения vs C5:
      - set_freqai_targets: 6 таргетов (max_up + max_down × 4/12/20h)
      - populate_entry_trend: асимметричное условие пути
    """

    # ──────────────────────────────────────────────────────────────────────────
    # ТАРГЕТЫ: max_up / max_down ATR-нормированные
    # ──────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Path-aware: максимум вверх / минимум вниз внутри окна.

        forward_high: на баре t = max(high[t+1..t+N])  → shift(-1).rolling(N).max()
        forward_low:  на баре t = min(low [t+1..t+N])  → shift(-1).rolling(N).min()

        Делим на ATR_pct → стационарность по режимам волатильности.
        """
        close = dataframe["close"]
        high  = dataframe["high"]
        low   = dataframe["low"]

        atr_pct = ta.ATR(dataframe, timeperiod=14) / (close + 1e-9)
        atr_pct_safe = atr_pct.replace(0, np.nan).bfill().fillna(0.01)

        for h in _HORIZONS:
            # Forward rolling: для бара t считаем max(high[t+1..t+h])
            # Доказательство:
            #   high.shift(-h) at t = high[t+h]
            #   rolling(h).max() at t = max(shifted[t-h+1..t])
            #                          = max(high[t+1..t+h])  ✓
            fwd_max_high = high.shift(-h).rolling(h).max()
            fwd_min_low  = low.shift(-h).rolling(h).min()

            max_up_pct   = (fwd_max_high - close) / (close + 1e-9)
            max_down_pct = (close - fwd_min_low) / (close + 1e-9)

            # ATR-нормировка + clip [0, 5]
            dataframe[f"&-max_up_{h}h_atr"]   = (max_up_pct   / atr_pct_safe).clip(0, 5).fillna(0.0)
            dataframe[f"&-max_down_{h}h_atr"] = (max_down_pct / atr_pct_safe).clip(0, 5).fillna(0.0)

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА: асимметричное условие пути
    # ──────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        LONG entry:
          ppr_long + do_predict + ML-фильтр пути:
            max_down_4h_atr  < 0.8   (нет агрессивной ранней просадки)
            max_up_12h_atr   > 1.5   (TP-направление подтверждено)
            max_up_20h_atr   > 2.0   (устойчивое движение, не флюк)

        SHORT — зеркально:
            max_up_4h_atr    < 0.8
            max_down_12h_atr > 1.5
            max_down_20h_atr > 2.0
        """
        targets = [
            "&-max_up_4h_atr",  "&-max_down_4h_atr",
            "&-max_up_12h_atr", "&-max_down_12h_atr",
            "&-max_up_20h_atr", "&-max_down_20h_atr",
        ]
        has_ml = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            cond_long = (
                (dataframe["&-max_down_4h_atr"]  < _THR_DOWN_4H)
                & (dataframe["&-max_up_12h_atr"] > _THR_UP_12H)
                & (dataframe["&-max_up_20h_atr"] > _THR_UP_20H)
            )
            cond_short = (
                (dataframe["&-max_up_4h_atr"]      < _THR_DOWN_4H)
                & (dataframe["&-max_down_12h_atr"] > _THR_UP_12H)
                & (dataframe["&-max_down_20h_atr"] > _THR_UP_20H)
            )
            dataframe.loc[
                dataframe["ppr_long"]  & cond_long  & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"] & cond_short & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe
