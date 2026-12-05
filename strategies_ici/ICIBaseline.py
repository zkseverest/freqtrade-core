"""
ICIBaseline — движок freqtrade (без FreqAI) для узлов фабрики ICI «Импульс → Коррекция → Импульс»
(бриф `agent/factory/briefs/ICI_2026-10.md` §3 ступень 3; журнал `user-data-ai/strategies/ICI_Research.md`).

Одна точка истины — `analytics/signals/ici_core.py`: детекторы сетапов, режим по закрытым дням, уровни стопа и
пивоты ZigZag; движок только исполняет то же, что стенд `analytics/runs/ici/ici_stand.py`:
  * вход — по сигналу на закрытии бара t, исполнение freqtrade по open бара t+1; одна позиция на пару;
  * стоп «структурный» — абсолютный уровень с бара сигнала (экстремум коррекции ± 0.5 ATR14) через custom_stoploss;
    «atrK» — K × ATR14 бара сигнала от цены входа;
  * выход «piv» — закрытие 2h за последним пивотом ZigZag, подтверждённым после входа (по закрытым барам, исполнение
    по open следующего бара); барьер по времени — H баров удержания (исполнение по open бара входа + H);
  * параметры узла — блок `ici` конфига (перекрывает значения параметров по умолчанию).
Входы до `ici.trade_from` запрещены (прогрев индикаторов — с начала данных, #44).
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import CategoricalParameter, DecimalParameter, IntParameter, IStrategy, stoploss_from_absolute

for _p in ("/home/dev/trade", str(Path(__file__).resolve().parents[2])):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analytics.signals import ici_core as ic  # noqa: E402

logger = logging.getLogger(__name__)

TF_DELTA = timedelta(hours=2)
FAMILY = {"S4b_hook_break": "S4", "S4a_hook_pivot": "S4", "S1_peak_fail": "S1", "S1_peak_fail_b2": "S1",
          "S1_vol": "S1", "S6_inside_sq": "S6"}


class ICIBaseline(IStrategy):
    """Исполнитель узла ICI: сетап × сторона × режим × стоп × выход × барьер (см. docstring модуля)."""

    INTERFACE_VERSION = 3
    timeframe = "2h"
    can_short = True
    startup_candle_count = 0                   # прогрев — с начала данных: --timerange от старта истории
    stoploss = -0.99                           # фактический стоп — custom_stoploss
    use_custom_stoploss = True
    trailing_stop = False
    minimal_roi = {"0": 100.0}                 # ROI выключен
    use_exit_signal = True                     # нужен для вызова custom_exit
    exit_profit_only = False
    ignore_roi_if_entry_signal = False
    process_only_new_candles = True

    # параметры узла (значения по умолчанию = финалист № 1 B2; перекрываются блоком `ici` конфига)
    ici_side = CategoricalParameter(["short", "long"], default="short", space="buy", optimize=False)
    ici_setup = CategoricalParameter(list(FAMILY), default="S4b_hook_break", space="buy", optimize=False)
    ici_regime = CategoricalParameter(["ema20_50", "off", "ema50_200"], default="ema20_50", space="buy", optimize=False)
    ici_stop = CategoricalParameter(["struct", "atr2", "atr3"], default="struct", space="sell", optimize=False)
    ici_exit = CategoricalParameter(["piv", "bar"], default="piv", space="sell", optimize=False)
    ici_hold = IntParameter(6, 120, default=24, space="sell", optimize=False)
    ici_vol_min = DecimalParameter(0.0, 0.9, default=0.0, decimals=2, space="buy", optimize=False)
    ici_sl_pad = DecimalParameter(0.0, 2.0, default=0.5, decimals=2, space="sell", optimize=False)
    ici_leverage = DecimalParameter(1.0, 10.0, default=3.0, decimals=1, space="buy", optimize=False)

    def bot_start(self, **kwargs) -> None:
        """Перекрыть параметры блоком `ici` конфига; кэш рядов пар для callbacks."""
        cfg: Dict = self.config.get("ici", {})
        for key, par in (("side", self.ici_side), ("setup", self.ici_setup), ("regime", self.ici_regime),
                         ("stop", self.ici_stop), ("exit", self.ici_exit), ("H", self.ici_hold),
                         ("vm", self.ici_vol_min), ("sl_pad", self.ici_sl_pad), ("leverage", self.ici_leverage)):
            if key in cfg:
                par.value = cfg[key]
        self._trade_from = pd.Timestamp(cfg.get("trade_from", "2022-01-01"), tz="UTC")
        self._cache: Dict[str, Dict[str, np.ndarray]] = {}
        self._sl_by_trade: Dict[int, float] = {}
        logger.info("ICIBaseline: %s %s режим=%s стоп=%s выход=%s H=%s vm=%s с %s", self.ici_side.value, self.ici_setup.value,
                    self.ici_regime.value, self.ici_stop.value, self.ici_exit.value, self.ici_hold.value,
                    self.ici_vol_min.value, self._trade_from.date())

    # ------------------------------------------------------------------------------------------
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Сигнал сетапа, маска режима, уровень стопа (реальная цена) и пивоты для выхода — из ici_core."""
        if dataframe.empty:
            return dataframe
        sgn = -1 if self.ici_side.value == "short" else 1
        setup = self.ici_setup.value
        fam = FAMILY[setup]
        d = dataframe[["date", "open", "high", "low", "close", "volume"]].copy()
        d["date"] = pd.to_datetime(d["date"], utc=True)
        d = d.set_index("date")[["open", "high", "low", "close", "volume"]].astype(float)
        ctx = ic.build_context(d, sgn, "2h")
        if fam == "S4":
            trig = ic.det_s4(ctx)[setup][0]
            lv = ic.levels_s4(ctx)
            ext = lv["corr_ext"]
        elif fam == "S1":
            dets = ic.det_s1(ctx, B=2.0) if setup == "S1_peak_fail_b2" else ic.det_s1(ctx)
            trig = dets["S1_peak_fail" if setup == "S1_peak_fail_b2" else setup][0]
            ext = ic.levels_s1(ctx)["corr_ext"]
        else:
            trig = ic.det_s6(ctx)[setup][0]
            ext = ic.levels_s6(ctx)["bar_ext"]
        reg = ic.project_daily(ic.daily_regime_states(d), d.index)
        if self.ici_regime.value == "off":
            reg_ok = reg["ema50_200"].notna().to_numpy()
        else:
            reg_ok = (reg[self.ici_regime.value].to_numpy() == sgn)
        ok = trig & reg_ok
        if self.ici_vol_min.value > 0:
            ok &= np.asarray(ctx["vol_rank"] >= self.ici_vol_min.value, dtype=bool)
        atr = ctx["atr"]
        if self.ici_stop.value == "struct":
            sl_sign = ext - self.ici_sl_pad.value * atr              # знаковое пространство: ниже входа
            dataframe["ici_sl"] = sgn * sl_sign                     # реальная цена стопа
            dataframe["ici_sl_atr"] = np.nan
        else:
            dataframe["ici_sl"] = np.nan
            dataframe["ici_sl_atr"] = float(self.ici_stop.value[3:]) * atr           # дистанция от цены входа, в цене
        pl_p, pl_c = ic.pivot_lows_asof(ctx)
        dates_ns = d.index.values.astype("datetime64[ns]").astype(np.int64)
        plc_ns = np.where(pl_c >= 0, dates_ns[np.clip(pl_c, 0, None)], np.iinfo(np.int64).min)
        dataframe["ici_sig"] = ok.astype(int)
        self._cache[metadata["pair"]] = {
            "date": dates_ns, "close": d["close"].to_numpy(float),
            "pl_price": sgn * pl_p,                                  # реальная цена последнего встречного пивота
            "pl_conf": plc_ns, "sl": dataframe["ici_sl"].to_numpy(float),
            "sl_atr": dataframe["ici_sl_atr"].to_numpy(float), "sgn": np.array([sgn]),
        }
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe
        allowed = pd.to_datetime(dataframe["date"], utc=True) >= self._trade_from
        col = "enter_short" if self.ici_side.value == "short" else "enter_long"
        dataframe.loc[allowed & (dataframe["ici_sig"] == 1), [col, "enter_tag"]] = (1, f"ici_{self.ici_setup.value}")
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe

    # ------------------------------------------------------------------------------------------
    def _signal_idx(self, pair: str, trade: Trade) -> Optional[int]:
        """Индекс бара сигнала (open бара входа − 2h) в кэше пары."""
        c = self._cache.get(pair)
        if c is None:
            return None
        t = pd.Timestamp(trade.open_date_utc - TF_DELTA).value
        i = int(np.searchsorted(c["date"], t))
        return i if i < len(c["date"]) and c["date"][i] == t else None

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime, current_rate: float,
                        current_profit: float, after_fill: bool, **kwargs) -> Optional[float]:
        """Абсолютный стоп с бара сигнала (не двигается)."""
        sl = self._sl_by_trade.get(trade.id)
        if sl is None:
            i = self._signal_idx(pair, trade)
            if i is None:
                return None
            c = self._cache[pair]
            if np.isfinite(c["sl"][i]):
                sl = float(c["sl"][i])
            else:
                k = float(c["sl_atr"][i])
                sl = trade.open_rate + k if trade.is_short else trade.open_rate - k
            self._sl_by_trade[trade.id] = sl
        return stoploss_from_absolute(sl, current_rate, is_short=trade.is_short, leverage=trade.leverage)

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime, current_rate: float,
                    current_profit: float, **kwargs) -> Optional[str]:
        """Барьер по времени и «слом встречного пивота» по последнему ЗАКРЫТОМУ бару 2h (исполнение — текущий open)."""
        if current_time >= trade.open_date_utc + TF_DELTA * int(self.ici_hold.value):
            return "ici_barrier"
        if self.ici_exit.value != "piv":
            return None
        c = self._cache.get(pair)
        if c is None:
            return None
        t_last = pd.Timestamp(current_time - TF_DELTA).value          # open последнего закрытого бара
        k = int(np.searchsorted(c["date"], t_last, side="right")) - 1
        if k < 1:
            return None
        e_ns = pd.Timestamp(trade.open_date_utc).value
        if c["pl_conf"][k - 1] >= e_ns and np.isfinite(c["pl_price"][k - 1]):
            sgn = int(c["sgn"][0])
            if sgn * (c["close"][k] - c["pl_price"][k - 1]) < 0:
                return "ici_pivot"
        return None

    def leverage(self, pair: str, current_time: datetime, current_rate: float, proposed_leverage: float,
                 max_leverage: float, entry_tag: Optional[str], side: str, **kwargs) -> float:
        return float(min(self.ici_leverage.value, max_leverage))
