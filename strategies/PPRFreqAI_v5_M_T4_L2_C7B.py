"""
PPRFreqAI_v5_M_T4_L2_C7B — Triple-Barrier Classification
==========================================================
Наследует PPRFreqAI_v5_M_T4_L2_C5 (pruning, 122 фичи).
Hparams: P4 (extreme regularization).

Изменения (Этап 6.4, 2026-04-30):

  Таргет: Triple-Barrier Label (классификация, &s- префикс)
    Для каждого бара смотрим вперёд HORIZON=16 свечей:
      TP = close[t] + TP_MULT × ATR(14)[t]   (2.0 × ATR)
      SL = close[t] - SL_MULT × ATR(14)[t]   (1.0 × ATR)
    Метка:
      "win"     — high[t+1..t+HORIZON] достиг TP раньше SL
      "loss"    — low[t+1..t+HORIZON] достиг SL раньше TP
      "neutral" — ни TP ни SL не достигнуты за HORIZON баров

  Мотивация:
    Метка напрямую отражает исход сделки (TP или SL первым).
    Модель учится классифицировать "выиграет ли эта точка входа",
    а не предсказывать среднюю цену через N часов.
    Это устраняет path-dependency проблему rolling mean таргета.

  Модель: LightGBMClassifier (freqai: LightGBMClassifier)
  Условие входа: P(win) > 0.55

Конфиг: config_ppr_t4_l2_c7b_bt.json
  identifier = ppr_t4_l2_c7b_bt1
  freqaimodel = LightGBMClassifier
"""

from __future__ import annotations

import logging

import numpy as np
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_v5_M_T4_L2_C5 import PPRFreqAI_v5_M_T4_L2_C5

logger = logging.getLogger(__name__)

# Triple-Barrier параметры
_HORIZON  = 16    # свечей вперёд
_TP_MULT  = 2.0   # TP = close + 2 × ATR(14)
_SL_MULT  = 1.0   # SL = close - 1 × ATR(14)

# Порог вероятности для входа
_WIN_PROBA_THR = 0.55


class PPRFreqAI_v5_M_T4_L2_C7B(PPRFreqAI_v5_M_T4_L2_C5):
    """
    PPR x10 — pruning + Triple-Barrier classifier.

    Изменения vs C5:
      - set_freqai_targets: rolling mean → Triple-Barrier label ("win"/"loss"/"neutral")
      - populate_entry_trend: P(win) > 0.55 вместо ret > 0.003
      - Модель: LightGBMClassifier (не Regressor)
    """

    # ──────────────────────────────────────────────────────────────────────────
    # ТАРГЕТЫ: Triple-Barrier Label
    # ──────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Для каждого бара i:
          tp_level = close[i] + TP_MULT × ATR[i]
          sl_level = close[i] - SL_MULT × ATR[i]
          Просматриваем [i+1 .. i+HORIZON]:
            - если high[j] >= tp_level первым → "win"
            - если low[j] <= sl_level первым → "loss"
            - оба сразу → берём более ранний
            - ни один → "neutral"
        """
        atr = ta.ATR(dataframe, timeperiod=14).values
        closes = dataframe["close"].values
        highs  = dataframe["high"].values
        lows   = dataframe["low"].values
        n = len(dataframe)
        labels = ["neutral"] * n

        for i in range(n - _HORIZON):
            if np.isnan(atr[i]) or atr[i] <= 0:
                continue
            tp_lvl = closes[i] + _TP_MULT * atr[i]
            sl_lvl = closes[i] - _SL_MULT * atr[i]
            t_tp = t_sl = None

            for j in range(i + 1, i + 1 + _HORIZON):
                if t_tp is None and highs[j] >= tp_lvl:
                    t_tp = j
                if t_sl is None and lows[j] <= sl_lvl:
                    t_sl = j
                if t_tp is not None and t_sl is not None:
                    break

            if t_tp is not None and t_sl is not None:
                labels[i] = "win" if t_tp < t_sl else "loss"
            elif t_tp is not None:
                labels[i] = "win"
            elif t_sl is not None:
                labels[i] = "loss"

        dataframe["&s-tb_label"] = labels
        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА: P(win) > порог
    # ──────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Long:  PPR long + P(win) > 0.55 + do_predict == 1
        Short: PPR short + P(win) > 0.55 + do_predict == 1

        FreqAI classifier выдаёт колонку "&s-tb_label_win" с вероятностью класса "win".
        """
        win_col = "&s-tb_label_win"
        has_ml = (
            win_col in dataframe.columns
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            win_ok = dataframe[win_col] > _WIN_PROBA_THR
            dataframe.loc[
                dataframe["ppr_long"] & win_ok & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"] & win_ok & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe
