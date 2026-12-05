"""
PPRFreqAI_1h_ATR_F05_MLOnly — ML-only вход + ATR-based SL/TP (v3)
===================================================================

Эксперимент: убираем PPR-фильтр, оставляем только ML > threshold.
SL = 1×ATR14, TP = 2×ATR14 — точное соответствие ML-таргету.

v3: фикс temp_key mismatch бага.
  Проблема (v2): накопление "висячих" temp_keys от отменённых лимитных
  ордеров → order_filled подбирал чужой ключ → часть сделок без
  trade_data[trade.id] → хард-стоп -0.10 (~-100% стейка при L10).
  Решение: order_filled пересчитывает SL/TP от trade.open_rate напрямую,
  не зависит от temp_keys. confirm_trade_entry больше не пишет в trade_data.

Модель: ppr_1h_f05_31p (без переобучения, predictions из кэша).
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_1h_ATR_F05 import PPRFreqAI_1h_ATR_F05


class PPRFreqAI_1h_ATR_F05_MLOnly(PPRFreqAI_1h_ATR_F05):
    """F05 без PPR-фильтра, SL/TP = 1×ATR / 2×ATR, фикс temp_key бага."""

    ATR_SL_K: float = 1.0
    ATR_TP_K: float = 2.0

    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        dataframe = super().populate_indicators(dataframe, metadata)
        dataframe["atr14"] = ta.ATR(dataframe, timeperiod=14)
        return dataframe

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        thr_long  = float(self.min_win_prob_long.value)
        thr_short = float(self.min_win_prob_short.value)

        has_ml = (
            "&-tp_long" in dataframe.columns
            and "&-tp_short" in dataframe.columns
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            dataframe.loc[
                (dataframe["&-tp_long"] > thr_long)
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                (dataframe["&-tp_short"] > thr_short)
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1

        return dataframe

    def confirm_trade_entry(
        self,
        pair: str,
        order_type: str,
        amount: float,
        rate: float,
        time_in_force: str,
        current_time,
        entry_tag: Optional[str] = None,
        side: str = "long",
        **kwargs,
    ) -> bool:
        # Только базовая проверка — SL/TP считаем в order_filled от реального rate
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return False
        atr = float(df.iloc[-1].get("atr14", 0.0))
        return not (pd.isna(atr) or atr <= 0)

    def order_filled(
        self,
        pair: str,
        trade: Any,
        order: Any,
        current_time: Any,
        **kwargs,
    ) -> None:
        # Удаляем все висячие temp_keys для этой пары/стороны
        side = "long" if not trade.is_short else "short"
        for key in list(self.trade_data.keys()):
            if isinstance(key, str) and key.startswith(f"{pair}_{side}_"):
                del self.trade_data[key]

        # Пересчёт SL/TP от реальной цены входа — не зависит от temp_keys
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return

        atr = float(df.iloc[-1].get("atr14", 0.0))
        if pd.isna(atr) or atr <= 0:
            return

        entry_price = float(trade.open_rate)

        if side == "long":
            sl_price = entry_price - self.ATR_SL_K * atr
            tp_price = entry_price + self.ATR_TP_K * atr
        else:
            sl_price = entry_price + self.ATR_SL_K * atr
            tp_price = entry_price - self.ATR_TP_K * atr

        self.trade_data[trade.id] = {
            "entry_price": entry_price,
            "sl_price":    sl_price,
            "tp_price":    tp_price,
            "risk":        abs(entry_price - sl_price),
            "side":        side,
            "entry_time":  trade.open_date_utc,
        }