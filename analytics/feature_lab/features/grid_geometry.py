"""
Группа `grid_geometry` — геометрия сетапа Grid-Range «Боллинджер-в-балансе» (ступень M; бриф `Grid_Range_ML_2026-10.md` §3).

Все величины — из `analytics.signals.grid_range` через `grid_labels._context` (та же таблица индикаторов, что у входов стенда и движка),
каузальны (только бары ≤ t; дневной тренд — по закрытым дням), безразмерны (ATR-единицы, ранги, доли). ТФ — по шагу индекса (#43).

Состав:
  dist_sma20_atr, dist_val_atr, dist_vah_atr, dist_poc_atr   (close − уровень) / ATR14: средняя (цель выхода), VAL, VAH, POC области стоимости 50;
  va_width_atr, va_pos                  ширина области стоимости в ATR; положение close в области (0 — VAL, 1 — VAH);
  in_va, in_va_age                      закрытие внутри области (0/1) и tanh(баров подряд внутри / 24);
  pctb_20, pierce_bb_lo_atr, pierce_bb_up_atr, bbw_rank   %B ленты 20/2σ, проколы ленты низом / верхом бара в ATR, ранг ширины ленты;
  reentry_lo_age, reentry_up_age        tanh(баров с последнего возврата закрытия внутрь нижней / верхней ленты / 12);
  vol_rank_365, vol_rank_90, atr_pct, vexp, vdecay, quiet   ранги ATR % (365 / 90 дней), ATR14 / close (%), ATR14 / ATR100, ATR14 / ATR14[−12], ATR3 / ATR14;
  g_pos, g_w_atr, g_age                 положение в канале Дончиана-100, ширина канала в ATR, tanh(возраст коридора / 48);
  adx14, chop14, vhf28, ribbon_atr, inside24, er_rank   режимы неопределённости;
  cs_up_age, cs_dn_age                  tanh(баров с события CUSUM вверх / вниз / 24);
  body_atr, upper_wick_atr, lower_wick_atr, lower_wick_frac, upper_wick_frac, pin_l, pin_s   геометрия бара и флаги пин-бара (подтверждение G);
  vol_ratio20, dlev_dist_atr            объём бара / SMA20 объёма; расстояние до ближайшего вчерашнего уровня в ATR;
  htf_state, htf_dist                   дневной тренд EMA20/50 (±1) и дистанция до дневной EMA20 в дневных ATR.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.signals import grid_labels as gl
from analytics.signals import mr_core as mc

GROUP = "grid_geometry"


def _age(flag: pd.Series, scale: float) -> pd.Series:
    """tanh(число баров с последнего True / scale); до первого события — 1.0."""
    idx = np.arange(len(flag))
    last = pd.Series(np.where(flag.values, idx, np.nan)).ffill().values
    age = np.where(np.isfinite(last), idx - last, scale * 10)
    return pd.Series(np.tanh(age / scale), index=flag.index)


def build(df: pd.DataFrame) -> pd.DataFrame:
    d, ind, tf = gl._context(df, None)
    out = pd.DataFrame(index=d.index)
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    a = ind["atr14"].where(ind["atr14"] > 0)
    bpd = mc.bars_per_day(tf)
    out["dist_sma20_atr"] = (c - ind["sma20"]) / a
    out["dist_val_atr"] = (c - ind["g_val"]) / a
    out["dist_vah_atr"] = (c - ind["g_vah"]) / a
    out["dist_poc_atr"] = (c - ind["g_poc"]) / a
    vaw = (ind["g_vah"] - ind["g_val"])
    out["va_width_atr"] = vaw / a
    out["va_pos"] = (c - ind["g_val"]) / vaw.where(vaw > 0)
    out["in_va"] = ind["in_va"].astype(float)
    inside = ind["in_va"].astype(bool)
    run = inside.groupby((~inside).cumsum()).cumsum()
    out["in_va_age"] = np.tanh(run.astype(float) / 24.0)
    bw = (ind["bb_up20"] - ind["bb_lo20"]).where(lambda s: s > 0)
    out["pctb_20"] = (c - ind["bb_lo20"]) / bw
    out["pierce_bb_lo_atr"] = (ind["bb_lo20"] - l) / a
    out["pierce_bb_up_atr"] = (h - ind["bb_up20"]) / a
    out["bbw_rank"] = ind["bbw_rank"]
    re_lo = (c.shift(1) < ind["bb_lo20"].shift(1)) & (c > ind["bb_lo20"])
    re_up = (c.shift(1) > ind["bb_up20"].shift(1)) & (c < ind["bb_up20"])
    out["reentry_lo_age"] = _age(re_lo.fillna(False), 12.0)
    out["reentry_up_age"] = _age(re_up.fillna(False), 12.0)
    out["vol_rank_365"] = ind["vol_rank_365"]
    out["vol_rank_90"] = mc.rolling_rank(ind["atr14"] / c, 90 * bpd, 30 * bpd)
    out["atr_pct"] = ind["atr_pct"]
    out["vexp"] = ind["g_vexp"]
    out["vdecay"] = ind["g_vdecay"]
    out["quiet"] = ind["g_quiet"]
    out["g_pos"] = ind["g_pos"]
    out["g_w_atr"] = ind["g_w"]
    out["g_age"] = np.tanh(ind["g_age"].astype(float) / 48.0)
    out["adx14"] = ind["adx14"]
    out["chop14"] = ind["chop14"]
    out["vhf28"] = ind["vhf28"]
    out["ribbon_atr"] = ind["ribbon"]
    out["inside24"] = ind["inside24"]
    out["er_rank"] = ind["er_rank"]
    out["cs_up_age"] = np.tanh(ind["cs_up_age"].astype(float) / 24.0)
    out["cs_dn_age"] = np.tanh(ind["cs_dn_age"].astype(float) / 24.0)
    body = (c - o).abs()
    rng = (h - l).where(lambda s: s > 0)
    out["body_atr"] = body / a
    out["upper_wick_atr"] = (h - pd.concat([o, c], axis=1).max(axis=1)) / a
    out["lower_wick_atr"] = (pd.concat([o, c], axis=1).min(axis=1) - l) / a
    out["lower_wick_frac"] = (pd.concat([o, c], axis=1).min(axis=1) - l) / rng
    out["upper_wick_frac"] = (h - pd.concat([o, c], axis=1).max(axis=1)) / rng
    out["pin_l"] = ind["pin_l"].astype(float)
    out["pin_s"] = ind["pin_s"].astype(float)
    out["vol_ratio20"] = ind["vol_ratio20"]
    out["dlev_dist_atr"] = ind["g_dlev_dist"]
    out["htf_state"] = ind["htf_state"]
    out["htf_dist"] = ind["htf_dist"]
    return out.replace([np.inf, -np.inf], np.nan)
