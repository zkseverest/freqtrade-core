"""
PPRFreqAI_1h_ATR_v25_mlrr — БЕЗ PPR: вход по согласию двух DT-таргетов, фикс 1ATR/2ATR.
=========================================================================================

Наследование: v25_mlrr → v23_dtfl (DT-C: fwd_sharpe × abs_return, фичи impulse-25 + time).

Зачем (запрос пользователя): у DT-C abs_return-гейт был ИНЕРТЕН (при PPR-входе все
прошедшие Шарп-гейт бары и так имели abs_return>0.4 → второе условие не резало).
Здесь убираем PPR и даём второму таргету реальную роль: вход на ЛЮБОМ баре, где
СОГЛАСУЮТСЯ направление (знак fwd_sharpe) И магнитуда (abs_return выше порога).

Отличия от базы:
1. populate_entry_trend — БЕЗ ppr_long/ppr_short. Вход:
     long:  do_predict=1 И &-fwd_sharpe >  min_sharpe_long  И &-dt_abs_return > dt_min_abs_return
     short: do_predict=1 И &-fwd_sharpe < −min_sharpe_short И &-dt_abs_return > dt_min_abs_return
   Нет ML-колонок → НЕ входим (PPR-fallback намеренно убран — это чистый ML-вход).
2. confirm_trade_entry — override структурного стопа базы на ФИКСИРОВАННЫЙ ATR-барьер:
     SL = entry ∓ 1.0×ATR14,  TP = entry ± 2.0×ATR14  (RR 2:1).
   custom_stoploss/custom_exit базы используют trade_data[sl_price/tp_price] → наследуются.

Прогон через reuse предсказаний обученной P_time (identifier=dtfl2_P_time) — без переобучения:
меняется только entry + exit-барьеры, модель та же.

Пороги — freqai.entry_params.{min_sharpe_long/short, dt_min_abs_return} (свипаем; теперь
dt_min_abs_return ДОЛЖЕН биндить — иначе снова инертен).
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_1h_ATR_v23_dtfl import PPRFreqAI_1h_ATR_v23_dtfl

# Фиксированные ATR-барьеры (RR 2:1)
_SL_ATR = 1.0
_TP_ATR = 2.0


class PPRFreqAI_1h_ATR_v25_mlrr(PPRFreqAI_1h_ATR_v23_dtfl):
    """No-PPR ML-вход по согласию двух таргетов + фикс 1ATR/2ATR."""

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_indicators(dataframe, metadata)
        if not dataframe.empty:
            # сырой ATR14 для фикс-барьеров (не фича, без %-)
            dataframe["atr14_raw"] = ta.ATR(dataframe, timeperiod=14)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        ts, tm = "&-fwd_sharpe", "&-dt_abs_return"
        if any(c not in dataframe.columns for c in (ts, tm, "do_predict")):
            return dataframe  # нет ML → не входим (PPR-fallback намеренно убран)
        agree = (dataframe["do_predict"] == 1) & (dataframe[tm] > self.dt_min_abs_return)
        dataframe.loc[agree & (dataframe[ts] > self.min_sharpe_long), "enter_long"] = 1
        dataframe.loc[agree & (dataframe[ts] < -self.min_sharpe_short), "enter_short"] = 1
        return dataframe

    def confirm_trade_entry(
        self, pair: str, order_type: str, amount: float, rate: float,
        time_in_force: str, current_time: datetime, entry_tag: Optional[str],
        side: str, **kwargs,
    ) -> bool:
        """Фиксированный ATR-барьер вместо структурного стопа базы: SL=1×ATR, TP=2×ATR."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return False
        last = df.iloc[-1]
        entry_price = float(last["close"])
        atr = float(last["atr14_raw"]) if "atr14_raw" in df.columns else 0.0
        if atr <= 0:
            return False

        if side == "long":
            sl_price = entry_price - _SL_ATR * atr
            tp_price = entry_price + _TP_ATR * atr
        else:
            sl_price = entry_price + _SL_ATR * atr
            tp_price = entry_price - _TP_ATR * atr
        risk = abs(entry_price - sl_price)
        if risk <= 0:
            return False

        self.trade_data[f"{pair}_{side}_{current_time.timestamp()}"] = {
            "entry_price": entry_price, "sl_price": sl_price, "tp_price": tp_price,
            "risk": risk, "side": side, "entry_time": None,
        }
        return True
