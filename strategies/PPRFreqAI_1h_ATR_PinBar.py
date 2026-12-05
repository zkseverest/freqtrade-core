"""
PPRFreqAI_1h_ATR_PinBar — PPR + Pin Bar с обучением модели под оба паттерна.

v1 (без переобучения): feature engineering идентичен базовой стратегии.
v2 (текущий):          feature engineering расширен для пин-бара:
  - %-pinbar_long_mark, %-pinbar_short_mark  — бинарные флаги паттерна (аналог ppr_mark)
  - %-pinbar_shadow_dir ∈ [-1..+1]           — направленность теней (сила пин-бара)
  sample_weight ×N также на пин-бар барах (через ppr_sample_weight_multiplier в патче)

Определение Pin Bar:
  Бычий (long):   нижняя тень >= 2 × тело  И  нижняя тень >= 2 × верхней тени
  Медвежий (short): верхняя тень >= 2 × тело  И  верхняя тень >= 2 × нижней тени

SL по типу паттерна:
  PPR:    prev_low / prev_high — структурный уровень C1
  PinBar: low / high текущей свечи — экстремум хвоста
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

import numpy as np
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import stoploss_from_absolute

from PPRFreqAI_1h_ATR import PPRFreqAI_1h_ATR

logger = logging.getLogger(__name__)


class PPRFreqAI_1h_ATR_PinBar(PPRFreqAI_1h_ATR):
    """
    PPR + Pin Bar — двойной паттерн с общим ML-фильтром.
    Наследует все фичи, таргеты и SL/TP логику от PPRFreqAI_1h_ATR.
    """

    plot_config = {
        "main_plot": {},
        "subplots": {
            "Signals": {
                "ppr_long_mark":    {"color": "green",  "type": "bar"},
                "ppr_short_mark":   {"color": "red",    "type": "bar"},
                "pinbar_long_mark": {"color": "#00e5ff", "type": "bar"},
                "pinbar_short_mark":{"color": "#ff6d00", "type": "bar"},
            },
            "ML_L2": {
                "&-tp_long_2":  {"color": "#1e88e5"},
                "&-tp_short_2": {"color": "#0d47a1"},
            },
        },
    }

    # ─────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING: наследует родителя + pinbar-специфичные фичи
    # Вызывается внутри freqai.start() ДО populate_indicators → OHLCV всегда доступен
    # ─────────────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """Все родительские фичи + 3 pinbar-фичи для специализации модели."""
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)

        body_bottom = np.minimum(dataframe["close"], dataframe["open"])
        body_top    = np.maximum(dataframe["close"], dataframe["open"])
        body        = body_top - body_bottom
        lower_wick  = (body_bottom - dataframe["low"]).clip(lower=0.0)
        upper_wick  = (dataframe["high"] - body_top).clip(lower=0.0)
        candle_range = (dataframe["high"] - dataframe["low"]).clip(lower=1e-9)

        pb_long_mask  = (lower_wick >= 2.0 * body) & (lower_wick >= 2.0 * upper_wick)
        pb_short_mask = (upper_wick >= 2.0 * body) & (upper_wick >= 2.0 * lower_wick)

        dataframe["%-pinbar_long_mark"]  = pb_long_mask.astype(float)
        dataframe["%-pinbar_short_mark"] = pb_short_mask.astype(float)

        # Направленность теней: +1 = сильный бычий пин-бар, -1 = сильный медвежий
        dataframe["%-pinbar_shadow_dir"] = (
            (lower_wick - upper_wick) / candle_range
        ).clip(-1.0, 1.0)

        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # ИНДИКАТОРЫ: PPR (родитель) + Pin Bar (добавлено)
    # ─────────────────────────────────────────────────────────────────────────

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Родительский метод: prev_high/low, ppr_long/short, freqai.start()
        dataframe = super().populate_indicators(dataframe, metadata)

        # ── PIN BAR ────────────────────────────────────────────────────────────
        body_bottom = np.minimum(dataframe["close"], dataframe["open"])
        body_top    = np.maximum(dataframe["close"], dataframe["open"])
        body        = body_top - body_bottom                            # >= 0
        lower_wick  = body_bottom - dataframe["low"]                   # >= 0
        upper_wick  = dataframe["high"] - body_top                     # >= 0

        # Бычий: длинная нижняя тень — определяющая
        dataframe["pinbar_long"] = (
            (lower_wick >= 2.0 * body) &
            (lower_wick >= 2.0 * upper_wick)
        )

        # Медвежий: длинная верхняя тень — определяющая
        dataframe["pinbar_short"] = (
            (upper_wick >= 2.0 * body) &
            (upper_wick >= 2.0 * lower_wick)
        )

        dataframe["pinbar_long_mark"]  = np.where(dataframe["pinbar_long"],  1, 0)
        dataframe["pinbar_short_mark"] = np.where(dataframe["pinbar_short"], 1, 0)

        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА: PPR + Pin Bar с enter_tag для разделения в результатах
    # ─────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        _fp     = self.freqai_info.get("target_params", {})
        lvl     = max(1, min(3, int(_fp.get("target_level", 2))))
        t_long  = f"&-tp_long_{lvl}"
        t_short = f"&-tp_short_{lvl}"

        has_ml = (
            all(t in dataframe.columns for t in [t_long, t_short])
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            thr_long  = float(self.min_win_prob_long.value)
            thr_short = float(self.min_win_prob_short.value)

            ml_ok_long  = (dataframe[t_long]  > thr_long)  & (dataframe["do_predict"] == 1)
            ml_ok_short = (dataframe[t_short] > thr_short) & (dataframe["do_predict"] == 1)

            # PPR — приоритет: если свеча одновременно PPR и PinBar → PPR
            ppr_long_cond  = dataframe["ppr_long"]  & ml_ok_long
            ppr_short_cond = dataframe["ppr_short"] & ml_ok_short

            # Pin Bar — только там где нет PPR
            pb_long_cond  = dataframe["pinbar_long"]  & ~dataframe["ppr_long"]  & ml_ok_long
            pb_short_cond = dataframe["pinbar_short"] & ~dataframe["ppr_short"] & ml_ok_short

        else:
            # Без ML — чистые паттерны
            ppr_long_cond  = dataframe["ppr_long"]
            ppr_short_cond = dataframe["ppr_short"]
            pb_long_cond   = dataframe["pinbar_long"]  & ~dataframe["ppr_long"]
            pb_short_cond  = dataframe["pinbar_short"] & ~dataframe["ppr_short"]

        dataframe.loc[ppr_long_cond,  "enter_long"]  = 1
        dataframe.loc[ppr_long_cond,  "enter_tag"]   = "ppr"
        dataframe.loc[ppr_short_cond, "enter_short"] = 1
        dataframe.loc[ppr_short_cond, "enter_tag"]   = "ppr"

        dataframe.loc[pb_long_cond,  "enter_long"]  = 1
        dataframe.loc[pb_long_cond,  "enter_tag"]   = "pinbar"
        dataframe.loc[pb_short_cond, "enter_short"] = 1
        dataframe.loc[pb_short_cond, "enter_tag"]   = "pinbar"

        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # ПОДТВЕРЖДЕНИЕ ВХОДА: SL зависит от типа паттерна
    # ─────────────────────────────────────────────────────────────────────────

    def confirm_trade_entry(
        self,
        pair: str,
        order_type: str,
        amount: float,
        rate: float,
        time_in_force: str,
        current_time: datetime,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> bool:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return False

        last        = df.iloc[-1]
        entry_price = float(last["close"])
        is_pinbar   = entry_tag is not None and "pinbar" in str(entry_tag)

        if side == "long":
            if is_pinbar:
                # SL = нижний экстремум хвоста пин-бара
                sl_price = float(last["low"]) * (1.0 - self.SL_OFFSET)
            else:
                sl_price = float(last["prev_low"]) * (1.0 - self.SL_OFFSET)
            risk     = entry_price - sl_price
            tp_price = entry_price + risk * self.rr_ratio.value
        else:
            if is_pinbar:
                # SL = верхний экстремум хвоста пин-бара
                sl_price = float(last["high"]) * (1.0 + self.SL_OFFSET)
            else:
                sl_price = float(last["prev_high"]) * (1.0 + self.SL_OFFSET)
            risk     = sl_price - entry_price
            tp_price = entry_price - risk * self.rr_ratio.value

        if risk <= 0:
            return False

        temp_key = f"{pair}_{side}_{current_time.timestamp()}"
        self.trade_data[temp_key] = {
            "entry_price": entry_price,
            "sl_price":    sl_price,
            "tp_price":    tp_price,
            "risk":        risk,
            "side":        side,
            "entry_time":  None,
        }
        logger.info(
            "[PPRFreqAI_1h_ATR_PinBar] %s %s [%s]: entry=%.5f sl=%.5f tp=%.5f risk=%.5f",
            pair, side, entry_tag or "?", entry_price, sl_price, tp_price, risk,
        )
        return True
