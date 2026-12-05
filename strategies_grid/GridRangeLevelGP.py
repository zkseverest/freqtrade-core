"""
Grid-Range 1h / 4h, часть 2 (фабрика Grid_1h4h_P2, блок F; бриф `agent/factory/briefs/Grid_1h4h_P2_2026-10.md` §2.5): `GridRangeBaseline` без изменений + стоп у уровня
(ось B блока L, `sl_mode level` стенда `grid_stand_tf` — одна формула `analytics.signals.grid_levels_tf`):
  * колонки уровней на барах ТФ стратегии: E20 / E50 — экстремумы дневных баров (ресэмпл своих свечей ТФ, дни строго до дня бара; #20 — без чужого ТФ из dp),
    точка разворота — экстремум 3 баров ТФ до входа включительно; lvl_shift — плацебо-уровень (сдвиг окна, дни);
  * стоп сделки: первый вход ∓ sl·ATR (как `sl_mode atr`); для сделок, у которых на сигнальном баре состояние уровня sl_lvl (e20 / e50 / both) — «прокол» или «у уровня»
    (≤ lvl_near ATR; sl_pierce > 0 — только проколы мельче sl_pierce ATR), стоп = L ∓ sl_x·ATR, если он за ценой первого входа и ближе стопа опоры (только ужесточение).
Ключи выкл. (`sl_mode` ≠ level) — поведение `GridRangeBaseline` без изменений. Копия на ВПС2 — strategies_grid/GridRangeLevelGP.py; локально — analytics/runs/grid_range/strategies_gp/.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from typing import Dict, Optional

import numpy as np
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import stoploss_from_absolute

if os.path.dirname(os.path.abspath(__file__)) not in sys.path:          # движок-база лежит рядом (как у GridRangePauseGH)
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from GridRangeBaseline import GridRangeBaseline  # noqa: E402
from analytics.signals import grid_levels_tf as glt  # noqa: E402


class GridRangeLevelGP(GridRangeBaseline):
    EXEC_DEFAULTS: Dict = {**GridRangeBaseline.EXEC_DEFAULTS, "sl_lvl": "e20", "sl_x": 1.0, "sl_pierce": 0.0, "lvl_near": 0.25, "lvl_shift": 0}

    def _indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super()._indicators(dataframe, metadata)
        if str(self.g["sl_mode"]) == "level":
            c = glt.level_columns(dataframe["date"], dataframe["high"].values, dataframe["low"].values, int(self.g.get("lvl_shift") or 0))
            for k, v in c.items():
                dataframe[f"glv_{k}"] = v
        return dataframe

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime, current_rate: float, current_profit: float,
                        after_fill: bool, **kwargs) -> Optional[float]:
        if str(self.g["sl_mode"]) != "level":
            return super().custom_stoploss(pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs)
        ctx = self._ctx(pair, trade)
        if ctx is None:
            return None
        legs = trade.select_filled_orders(trade.entry_side)
        p0 = float(legs[0].safe_price) if legs else float(trade.open_rate)
        stop = self._target_price(p0, -float(self.g["sl"]) * ctx["a"], trade)
        if "lvl_stop" not in ctx:                                     # уровень стопа сделки — один раз по сигнальному бару (заморожен, как стенд)
            ctx["lvl_stop"] = np.nan
            df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if df is not None and not df.empty and "glv_pb_lo" in df.columns:
                i = int(ctx["i_sig"])
                cols = {k: df[f"glv_{k}"].values for k in ("lv20_lo", "lv50_lo", "lv20_hi", "lv50_hi", "pb_lo", "pb_hi")}
                side = -1 if trade.is_short else 1
                lv = glt.stop_level(cols, i, side, ctx["a"], str(self.g["sl_lvl"]), float(self.g["lvl_near"]), float(self.g["sl_pierce"]))
                if np.isfinite(lv):
                    ctx["lvl_stop"] = lv - side * float(self.g["sl_x"]) * ctx["a"]
        ls = ctx["lvl_stop"]
        side = -1 if trade.is_short else 1
        if np.isfinite(ls) and side * (p0 - ls) > 0 and side * (ls - stop) > 0:
            stop = ls
        cap = float(self.g.get("sl_cap") or 0.0)
        if cap > 0:
            lim = self._target_price(p0, -cap / 100.0 * p0, trade)
            stop = min(stop, lim) if trade.is_short else max(stop, lim)
        ref = current_rate                                            # как GridRangeBaseline: в бэктесте после исполнения — от «жёсткой» из двух цен
        if after_fill and self.dp is not None:
            from freqtrade.enums import RunMode
            if self.dp.runmode in (RunMode.BACKTEST, RunMode.HYPEROPT):
                avg = float(trade.open_rate)
                ref = min(current_rate, avg) if trade.is_short else max(current_rate, avg)
        return stoploss_from_absolute(stop, ref, is_short=trade.is_short, leverage=trade.leverage)
