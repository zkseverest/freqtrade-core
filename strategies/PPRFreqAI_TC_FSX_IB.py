"""
PPRFreqAI_TC_FSX_IB — версия TC fwd_sharpe с входом INSIDE BAR (вместо PPR).
======================================================================
Наследует `PPRFreqAI_TC_FSX` (конфиг-управляемый набор фич) → DT-движок (T1=fwd_sharpe,
T2-гейт, sharpe+do_predict гейт). Вход переключается через `entry_params.entry_mode="inside_bar"`:
движок DT берёт колонки `ib_long`/`ib_short` (считаются здесь) + тот же sharpe-гейт.

Паттерн — `inside_bar.py` (зеркало `analytics/signals/inside_bar.py`, единый источник). Флаги
(из `entry_params`): `ib_side` long|short|both, `ib_mode` continuation|reversal|both,
`ib_use_trend`, `ib_ema`, `ib_min_inside`.

Стоп/ТП (флаг `sl_mode`):
  • "structural" (дефолт): стоп за противоположным краем МАТЕРИНСКОГО бара ∓ `sl_buffer_atr`×ATR,
    TP = `rr`×R (R = |entry−stop|). PA-логика, самомасштабируется.
  • "atr": SL=`sl_atr`×ATR / TP=`tp_atr`×ATR (как PPR/DT-A, для сопоставимости).
trade_data-структура идентична v25_mlrr → custom_stoploss/custom_exit/order_filled базы подхватывают.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional

import talib.abstract as ta
from pandas import DataFrame

import inside_bar as _ib
from PPRFreqAI_TC_FSX import PPRFreqAI_TC_FSX


class PPRFreqAI_TC_FSX_IB(PPRFreqAI_TC_FSX):
    """Inside Bar вход + структурный/ATR стоп; набор фич — из конфига (TC_FSX)."""

    # Визуализация FreqUI: материнские уровни + тренд-EMA на основном графике;
    # IB-сигналы, ML-предсказание и do_predict — на сабплотах. Все колонки реальны (см. populate_indicators).
    plot_config = {
        "main_plot": {
            "ema_ib": {"color": "#2962ff"},
            "ib_mother_high": {"color": "#26a69a"},
            "ib_mother_low": {"color": "#ef5350"},
        },
        "subplots": {
            "Inside Bar сигналы": {
                "ib_long": {"color": "#26a69a", "type": "bar"},
                "ib_short": {"color": "#ef5350", "type": "bar"},
            },
            "ML &-fwd_sharpe": {
                "&-fwd_sharpe": {"color": "#7e57c2"},
            },
            "do_predict / ATR": {
                "do_predict": {"color": "#9e9e9e"},
                "atr14_raw": {"color": "#ff9800"},
            },
        },
    }

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        _ep = (((config or {}).get("freqai", {}) or {}).get("entry_params", {}) or {})
        # параметры паттерна
        self.ib_side: str = str(_ep.get("ib_side", "both")).lower()
        self.ib_mode: str = str(_ep.get("ib_mode", "both")).lower()
        self.ib_use_trend: bool = bool(_ep.get("ib_use_trend", True))
        self.ib_ema: int = int(_ep.get("ib_ema", 50))
        # независимый режимный фильтр по EMA: входить только когда close above/below EMA (any=без фильтра).
        # Ось «выше/ниже EMA50 × long/short» — отдельно от mode (continuation/reversal).
        self.ib_regime: str = str(_ep.get("ib_regime", "any")).lower()
        self.ib_min_inside: int = int(_ep.get("ib_min_inside", 1))
        # стоп/ТП
        self.sl_mode: str = str(_ep.get("sl_mode", "structural")).lower()
        self.rr: float = float(_ep.get("rr", 2.0))
        self.sl_buffer_atr: float = float(_ep.get("sl_buffer_atr", 0.1))
        self.sl_atr: float = float(_ep.get("sl_atr", 1.0))
        self.tp_atr: float = float(_ep.get("tp_atr", 2.0))
        # veto: запрет входа, если расстояние entry→стоп (= risk) > ib_max_risk_atr×ATR.
        # Логика: структурный стоп далеко = пробой уже сильно ушёл от материнской → движение
        # состоялось, высок риск отката. 0 = выключено. Только в sl_mode="structural".
        self.ib_max_risk_atr: float = float(_ep.get("ib_max_risk_atr", 1.0))

    # ── индикаторы: фичи/ML (super) + IB-сигналы + материнские уровни + ATR ──
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_indicators(dataframe, metadata)
        if dataframe.empty:
            return dataframe
        dataframe["atr14_raw"] = ta.ATR(dataframe, timeperiod=14)
        dataframe["ema_ib"] = ta.EMA(dataframe, timeperiod=self.ib_ema)  # тренд-EMA для визуализации
        ibL = _ib.long_signal(dataframe, self.ib_mode, self.ib_use_trend, self.ib_ema, self.ib_min_inside)
        ibS = _ib.short_signal(dataframe, self.ib_mode, self.ib_use_trend, self.ib_ema, self.ib_min_inside)
        if self.ib_side == "long":
            ibS = ibS & False
        elif self.ib_side == "short":
            ibL = ibL & False
        # независимый режимный фильтр EMA50: above → только когда close>EMA, below → только close<EMA
        if self.ib_regime in ("above", "below"):
            above = dataframe["close"] > dataframe["ema_ib"]
            reg = above if self.ib_regime == "above" else ~above
            ibL = ibL & reg
            ibS = ibS & reg
        dataframe["ib_long"] = ibL.astype(int)
        dataframe["ib_short"] = ibS.astype(int)
        mh, ml = _ib.mother_levels(dataframe, self.ib_min_inside)
        dataframe["ib_mother_high"] = mh
        dataframe["ib_mother_low"] = ml
        return dataframe

    # ── стоп/ТП: структурный (материнский бар + R:R) или ATR; trade_data как v25 ──
    def confirm_trade_entry(
        self, pair: str, order_type: str, amount: float, rate: float,
        time_in_force: str, current_time: datetime, entry_tag: Optional[str],
        side: str, **kwargs,
    ) -> bool:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return False
        last = df.iloc[-1]
        entry_price = float(last["close"])
        atr = float(last["atr14_raw"]) if "atr14_raw" in df.columns else 0.0
        if atr <= 0:
            return False

        if self.sl_mode == "atr":
            if side == "long":
                sl_price = entry_price - self.sl_atr * atr
                tp_price = entry_price + self.tp_atr * atr
            else:
                sl_price = entry_price + self.sl_atr * atr
                tp_price = entry_price - self.tp_atr * atr
        else:  # structural: за противоположным краем материнского бара + R:R
            buf = self.sl_buffer_atr * atr
            mh = float(last.get("ib_mother_high", float("nan")))
            ml = float(last.get("ib_mother_low", float("nan")))
            if side == "long":
                if ml != ml:  # NaN-страховка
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

        risk = abs(entry_price - sl_price)
        if risk <= 0:
            return False
        # прямой запрет входа: структурный стоп дальше ib_max_risk_atr×ATR от цены входа →
        # пробой уже сильно ушёл от материнской (движение состоялось) → вероятен откат.
        if self.sl_mode == "structural" and self.ib_max_risk_atr > 0 and risk > self.ib_max_risk_atr * atr:
            return False
        self.trade_data[f"{pair}_{side}_{current_time.timestamp()}"] = {
            "entry_price": entry_price, "sl_price": sl_price, "tp_price": tp_price,
            "risk": risk, "side": side, "entry_time": None,
        }
        return True
