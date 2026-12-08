"""
Группа `mr_geometry` — геометрия сетапа возврата к среднему (MR-Range, ступень M; бриф `MR_Range_ML_2026-10.md` §3).

Все величины — из `analytics.signals.mr_core` (та же формула, что у входов каркасов, стенда и движка), каузальны
(только бары ≤ t; дневной тренд — по ЗАКРЫТЫМ дням), безразмерны (ATR-единицы, ранги, доли). ТФ кадра определяется по
шагу индекса (окна рангов в днях → бары через `mc.bars_per_day`, ошибка #43).

Состав:
  dist_sma20_atr, dist_ema20_atr, dist_ema50_atr, dist_dc20_mid_atr   (close − средняя) / ATR14 — глубина до «средних» K1 / K2 / K3 / K4;
  pctb_20                    %B ленты Боллинджера 20 / 2.0;
  pierce_bb_lo_atr, pierce_bb_up_atr   прокол ленты бара: (низ ленты − low) / ATR, (high − верх ленты) / ATR;
  pierce_dc_lo_atr, pierce_dc_up_atr   прокол канала Дончиана 20 (предыдущие бары): (dl20 − low) / ATR, (high − dh20) / ATR;
  dc20_width_atr             ширина канала Дончиана 20 в ATR;
  rsi14, rsi14_chg3          RSI(14) и его изменение за 3 бара;
  adx14, di_spread           ADX(14) и (+DI − −DI) / 100;
  er20, er_rank, bbw_rank, dw20_rank   ER Кауфмана 20, ранги ER / ширины ленты / ширины канала за 100 дней;
  vol_rank_365, natr14       ранг ATR % за 365 дней (фильтр vol носителей) и ATR14 / close;
  htf_state, htf_age, htf_slope, htf_dist   дневной тренд EMA20/50 (±1), его возраст (tanh(дни / 30)), наклон и дистанция в дневных ATR;
  body_atr, upper_wick_atr, lower_wick_atr   тело и тени бара в ATR14.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.signals import mr_core as mc
from analytics.signals import mr_labels

GROUP = "mr_geometry"


def build(df: pd.DataFrame) -> pd.DataFrame:
    d = mr_labels.as_time_indexed(df)
    tf = mr_labels.infer_tf(d)
    ind = mc.build_indicators(d, tf)
    out = pd.DataFrame(index=d.index)
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    a = ind["atr14"].where(ind["atr14"] > 0)
    out["dist_sma20_atr"] = (c - ind["sma20"]) / a
    out["dist_ema20_atr"] = (c - ind["ema20"]) / a
    out["dist_ema50_atr"] = (c - ind["ema50"]) / a
    out["dist_dc20_mid_atr"] = (c - (ind["dh20"] + ind["dl20"]) / 2.0) / a
    bw = (ind["bb_up20"] - ind["bb_lo20"]).where(lambda s: s > 0)
    out["pctb_20"] = (c - ind["bb_lo20"]) / bw
    out["pierce_bb_lo_atr"] = (ind["bb_lo20"] - l) / a
    out["pierce_bb_up_atr"] = (h - ind["bb_up20"]) / a
    out["pierce_dc_lo_atr"] = (ind["dl20"] - l) / a
    out["pierce_dc_up_atr"] = (h - ind["dh20"]) / a
    out["dc20_width_atr"] = ind["dw20"]
    out["rsi14"] = ind["rsi14"]
    out["rsi14_chg3"] = ind["rsi14"] - ind["rsi14"].shift(3)
    out["adx14"] = ind["adx14"]
    out["di_spread"] = (ind["dip14"] - ind["dim14"]) / 100.0
    out["er20"] = ind["er20"]
    out["er_rank"] = ind["er_rank"]
    out["bbw_rank"] = ind["bbw_rank"]
    out["dw20_rank"] = ind["dw20_rank"]
    out["vol_rank_365"] = mc.vol_rank_365(d, ind, tf)
    out["natr14"] = a / c
    htf = mc.daily_trend(d, tf)
    out["htf_state"] = htf["htf_state"]
    st = htf["htf_state"]
    chg = (st != st.shift(1)).cumsum()
    age_bars = st.groupby(chg).cumcount().astype(float)
    out["htf_age"] = np.tanh(age_bars / (30.0 * mc.bars_per_day(tf))).where(st.notna())
    out["htf_slope"] = htf["htf_slope"]
    out["htf_dist"] = htf["htf_dist"]
    out["body_atr"] = (c - o) / a
    out["upper_wick_atr"] = (h - np.maximum(o, c)) / a
    out["lower_wick_atr"] = (np.minimum(o, c) - l) / a
    if df.index is not d.index:
        out.index = df.index
    return out
