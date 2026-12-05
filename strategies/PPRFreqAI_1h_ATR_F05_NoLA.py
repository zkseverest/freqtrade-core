"""
PPRFreqAI_1h_ATR_F05_NoLA — F05 без Lookahead + ML-only вход (v1)
==================================================================

Изменения vs PPRFreqAI_1h_ATR_F05:

1. ФИКС LOOKAHEAD (Ошибка #21):
   - %-4h_trend:   dp.get_pair_dataframe("4h") → resample из 1h df + shift(1)
   - %-1d_atr_pct: resample("D") + добавлен shift(1)

2. БЕЗ PPR-ПАТТЕРНА:
   - Убраны из фичей: ppr_long_mark, ppr_short_mark,
                      ppr_reversal_close_long, ppr_reversal_close_short
   - Убран PPR sample_weight (ppr_sample_weight_multiplier: 1.0 в конфиге)
   - Вход: ML-only (любая свеча где &-tp_long/short > threshold)

3. ATR-BASED SL/TP (фикс temp_key mismatch, Ошибка #26):
   - order_filled пересчитывает SL/TP от trade.open_rate напрямую

Цель: чистый ML baseline — модель учится на всех барах без PPR-bias.
Identifier: f05_nola_noppr
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_1h_ATR_F05 import PPRFreqAI_1h_ATR_F05


class PPRFreqAI_1h_ATR_F05_NoLA(PPRFreqAI_1h_ATR_F05):
    """F05 + lookahead fix + ML-only вход + без PPR sample_weight."""

    ATR_SL_K: float = 1.0
    ATR_TP_K: float = 2.0

    # ── feature_engineering_standard: фикс lookahead + убираем PPR фичи ──────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """Вызываем родителя, затем перезаписываем проблемные колонки."""
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)

        if dataframe.empty:
            return dataframe

        eps = 1e-9
        c = dataframe["close"]

        # ── ФИКС #1: %-4h_trend без lookahead ───────────────────────────────
        # Вместо dp.get_pair_dataframe("4h") → resample из 1h + shift(1)
        h4 = (
            dataframe[["date", "open", "high", "low", "close", "volume"]]
            .set_index("date")
            .resample("4h")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna()
            .shift(1)      # берём ПРЕДЫДУЩИЙ закрытый 4h бар
            .reset_index()
        )
        dataframe["%-4h_trend"] = 0.0  # default перед merge
        if not h4.empty:
            h4_e20 = ta.EMA(h4, timeperiod=20)
            h4_e50 = ta.EMA(h4, timeperiod=50)
            h4["%-4h_trend_tmp"] = np.where(
                h4["close"] > h4_e20,
                np.where(h4["close"] > h4_e50, 1.0, 0.5),
                0.0,
            )
            merged = pd.merge_asof(
                dataframe.sort_values("date"),
                h4[["date", "%-4h_trend_tmp"]].sort_values("date"),
                on="date",
                direction="backward",
            ).sort_values("date").reset_index(drop=True)
            dataframe["%-4h_trend"] = merged["%-4h_trend_tmp"].fillna(0.0).values

        # ── ФИКС #2: %-1d_atr_pct без lookahead ─────────────────────────────
        # Добавляем shift(1) чтобы использовать ВЧЕРАШНИЙ завершённый день
        d = (
            dataframe[["date", "open", "high", "low", "close", "volume"]]
            .set_index("date")
            .resample("D")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna()
            .shift(1)      # берём ПРЕДЫДУЩИЙ завершённый день
            .reset_index()
        )
        dataframe["%-1d_atr_pct"] = 0.0  # default перед merge
        if not d.empty:
            d["%-1d_atr_pct_tmp"] = (
                ta.ATR(d, timeperiod=14) / (d["close"] + eps)
            ).clip(0.0, 0.15)
            merged_d = pd.merge_asof(
                dataframe.sort_values("date"),
                d[["date", "%-1d_atr_pct_tmp"]].sort_values("date"),
                on="date",
                direction="backward",
            ).sort_values("date").reset_index(drop=True)
            dataframe["%-1d_atr_pct"] = merged_d["%-1d_atr_pct_tmp"].fillna(0.0).values

        # ── УБИРАЕМ PPR-специфичные фичи ────────────────────────────────────
        for col in [
            "%-ppr_long_mark",
            "%-ppr_short_mark",
            "%-ppr_reversal_close_long",
            "%-ppr_reversal_close_short",
        ]:
            if col in dataframe.columns:
                dataframe.drop(columns=[col], inplace=True)

        # Добавляем atr14 для order_filled
        dataframe["atr14"] = ta.ATR(dataframe, timeperiod=14)

        return dataframe

    # ── ML-only вход: без PPR-фильтра ────────────────────────────────────────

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

    # ── confirm_trade_entry: только проверка ATR ──────────────────────────────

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
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return False
        atr = float(df.iloc[-1].get("atr14", 0.0))
        return not (pd.isna(atr) or atr <= 0)

    # ── order_filled: ATR SL/TP от реальной цены (фикс Ошибки #26) ───────────

    def order_filled(
        self,
        pair: str,
        trade: Any,
        order: Any,
        current_time: Any,
        **kwargs,
    ) -> None:
        side = "long" if not trade.is_short else "short"

        # Удаляем все висячие temp_keys
        for key in list(self.trade_data.keys()):
            if isinstance(key, str) and key.startswith(f"{pair}_{side}_"):
                del self.trade_data[key]

        # Пересчёт от реальной цены входа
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
