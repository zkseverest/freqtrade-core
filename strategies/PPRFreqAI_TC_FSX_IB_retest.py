"""
PPRFreqAI_TC_FSX_IB_retest — «классический» IB-вход через РЕТЕСТ пробитого уровня.
====================================================================================
После подтверждённого пробоя (close за хай/лоу материнской — сигнал ib_long/ib_short от родителя)
ставим ЛИМИТНУЮ заявку на пробитом уровне материнской (mother_high/low) с небольшим отступом
(`ib_retest_offset_atr`×ATR в сторону цены пробоя). Расчёт: цена откатится к пробитому уровню,
заберёт лимит и пойдёт в прогнозном направлении. Не залилось за `unfilledtimeout` (из конфига) —
отмена (нет погони за движением).

Преимущество против рыночного IB (§13): вход У УРОВНЯ → risk = mother_range (мал) → не «растянут»
(лечит диагноз «90% пробоев >1ATR»). Стоп структурный за материнской, TP=rr×R. Выход 20h.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional

from freqtrade.strategy import IntParameter

from PPRFreqAI_TC_FSX_IB import PPRFreqAI_TC_FSX_IB


class PPRFreqAI_TC_FSX_IB_retest(PPRFreqAI_TC_FSX_IB):
    """IB-ретест: лимит на пробитом уровне материнской + структурный стоп; выход 20h."""

    max_trade_hours = IntParameter(low=4, high=36, default=20, step=4, space="sell",
                                   optimize=True, load=True)

    # лимитный вход (ретест уровня); выход/стоп — как у родителя
    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        _ep = (((config or {}).get("freqai", {}) or {}).get("entry_params", {}) or {})
        # отступ лимита от пробитого уровня (доли ATR) В СТОРОНУ ЦЕНЫ ПРОБОЯ:
        # >0 → лимит ближе к пробою (мельче нужен откат, выше fill-rate, чуть хуже цена). 0 → точно на уровне.
        self.ib_retest_offset_atr: float = float(_ep.get("ib_retest_offset_atr", 0.05))

    # ── лимитная цена входа = пробитый уровень материнской ± отступ ──
    def custom_entry_price(self, pair: str, trade: Optional[Any], current_time: datetime,
                           proposed_rate: float, entry_tag: Optional[str], side: str,
                           **kwargs) -> float:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return proposed_rate
        last = df.iloc[-1]
        atr = float(last.get("atr14_raw", 0.0) or 0.0)
        off = self.ib_retest_offset_atr * atr
        if side == "long":
            mh = float(last.get("ib_mother_high", float("nan")))
            return mh + off if mh == mh else proposed_rate   # чуть выше пробитого хая (ниже цены пробоя)
        ml = float(last.get("ib_mother_low", float("nan")))
        return ml - off if ml == ml else proposed_rate       # чуть ниже пробитого лоу (выше цены пробоя)

    # ── SL/TP от ФАКТИЧЕСКОЙ цены лимита (rate), стоп структурный за материнской ──
    def confirm_trade_entry(
        self, pair: str, order_type: str, amount: float, rate: float,
        time_in_force: str, current_time: datetime, entry_tag: Optional[str],
        side: str, **kwargs,
    ) -> bool:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return False
        last = df.iloc[-1]
        entry_price = float(rate)                            # цена лимита (ретест уровня)
        atr = float(last.get("atr14_raw", 0.0)) if "atr14_raw" in df.columns else 0.0
        if atr <= 0:
            return False
        buf = self.sl_buffer_atr * atr
        mh = float(last.get("ib_mother_high", float("nan")))
        ml = float(last.get("ib_mother_low", float("nan")))
        if side == "long":
            if ml != ml:
                return False
            sl_price = ml - buf
            risk = entry_price - sl_price
            tp_price = entry_price + self.rr * risk
        else:
            if mh != mh:
                return False
            sl_price = mh + buf
            risk = sl_price - entry_price
            tp_price = entry_price - self.rr * risk
        if risk <= 0:
            return False
        # veto: пропустить только аномально широкие материнские (risk > ib_max_risk_atr×ATR)
        if self.ib_max_risk_atr > 0 and risk > self.ib_max_risk_atr * atr:
            return False
        self.trade_data[f"{pair}_{side}_{current_time.timestamp()}"] = {
            "entry_price": entry_price, "sl_price": sl_price, "tp_price": tp_price,
            "risk": risk, "side": side, "entry_time": None,
        }
        return True
