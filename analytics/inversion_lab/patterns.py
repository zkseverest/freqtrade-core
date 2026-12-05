"""
Паттерны для inversion_lab — БОЕВЫЕ определения пользователя (PACombo v3 `_compute_patterns`).

Каждая функция возвращает dict:
  long, short  — bool np.array масок входа (long/short) на баре сигнала;
  sl_long, sl_short — np.array структурного SL-уровня на баре сигнала.

Сверено с user-data-ai/strategies/PAComboFreqAI_v3.py (дефолты гиперопт-параметров).
  PPR:    SL = prev_low/prev_high (как у боевых PPR-ботов; версия БЕЗ строгого C0-условия PACombo,
          т.к. именно её торгуют PPRFreqAI_1h_ATR-боты — совпадает с signals/ppr_long).
  PinBar: тень ≥60% диапазона, тело ∈[15%,30%], тело ≤0.5×avg_body(14), ЦВЕТ обязателен.
          SL = low/high СИГНАЛЬНОГО бара.
  OBS:    engulfing + close>prev_open (long) + body/range≥0.5 + позиция закрытия ∈[1.5%,8%] + ЦВЕТ.
          SL = low/high СИГНАЛЬНОГО бара.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ppr(df: pd.DataFrame) -> dict:
    """PPR — версия боевых PPR-ботов (PPRFreqAI_1h_ATR), SL = prev_low/prev_high."""
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    po, ph, pl, pc = o.shift(1), h.shift(1), l.shift(1), c.shift(1)
    p2l, p2h = l.shift(2), h.shift(2)
    long = (pc < po) & (pl < p2l) & (c > o) & (c > ph) & (l >= pl)
    short = (pc > po) & (ph > p2h) & (c < o) & (c < pl) & (h <= ph)
    return {"long": long.fillna(False).to_numpy(), "short": short.fillna(False).to_numpy(),
            "sl_long": pl.to_numpy(), "sl_short": ph.to_numpy()}


def pinbar(df: pd.DataFrame, body_min=0.15, body_max=0.30, wick_pct=0.60,
           body_ratio=0.50, lookback=14) -> dict:
    """PinBar — PACombo v3 дефолты. SL = собственный low/high пина."""
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    rng = (h - l).replace(0, np.nan)
    body = (c - o).abs()
    body_pct = (body / rng).fillna(0.0)
    bull = c >= o
    body_hi = df[["open", "close"]].max(axis=1)
    body_lo = df[["open", "close"]].min(axis=1)
    uw_pct = ((h - body_hi) / rng).fillna(0.0)
    lw_pct = ((body_lo - l) / rng).fillna(0.0)
    avg_body = body.rolling(lookback, min_periods=3).mean()
    ratio = (body / (avg_body + 1e-9)).fillna(1.0)
    pin_ok = (body_pct >= body_min) & (body_pct <= body_max) & (ratio <= body_ratio)
    long = bull & pin_ok & (lw_pct >= wick_pct)
    short = (~bull) & pin_ok & (uw_pct >= wick_pct)
    return {"long": long.fillna(False).to_numpy(), "short": short.fillna(False).to_numpy(),
            "sl_long": l.to_numpy(), "sl_short": h.to_numpy()}


def obs(df: pd.DataFrame, min_body_ratio=0.5, close_min_pct=1.5, close_max_pct=8.0) -> dict:
    """OutsideBar (OBS) — PACombo v3 дефолты. SL = собственный low/high OB-бара."""
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    po, ph, pl = o.shift(1), h.shift(1), l.shift(1)
    rng = (h - l).replace(0, np.nan)
    body = (c - o).abs()
    bull = c >= o
    is_ob = (h > ph) & (l < pl)
    body_r = (body / rng).fillna(0.0)
    low_safe = l.replace(0, np.nan)
    high_safe = h.replace(0, np.nan)
    cp_l = (c - l) / low_safe * 100
    cp_s = (h - c) / high_safe * 100
    cpl = (cp_l >= close_min_pct) & (cp_l <= close_max_pct)
    cps = (cp_s >= close_min_pct) & (cp_s <= close_max_pct)
    long = is_ob & bull & (c > po) & (body_r >= min_body_ratio) & cpl
    short = is_ob & (~bull) & (c < po) & (body_r >= min_body_ratio) & cps
    return {"long": long.fillna(False).to_numpy(), "short": short.fillna(False).to_numpy(),
            "sl_long": l.to_numpy(), "sl_short": h.to_numpy()}


PATTERNS = {"ppr": ppr, "pinbar": pinbar, "obs": obs}
