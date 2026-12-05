"""
Бары ВНУТРИ сделки базовой конструкции MACross ZEC 2h (ветка MLExit, 25.09.2026).

Сделка сегмента = сделка последнего креста EMA 5/20: вход open[c+1], стоп 3 ATR / тейк 6 ATR креста,
тайм-барьер 72 бара. True на барах решения c+1 … c+71, пока не задеты ни стоп, ни тейк (базовая
конструкция выходит по тейку). Ядро — единый модуль движка `fl_ma_trade_state.segment_state`.

Семейство масок ветки (одна точка истины — `in_trade_mask` ниже):
  ma_cross_in_trade        — сделка жива (стопа и тейка не было)                    — популяция «внутри сделки»
  ma_cross_in_trade_notp   — сделка без тейка жива (стопа не было)                  — обучение голов выхода H1
  ma_cross_in_trade_h1     — без тейка жива И лучший ход с входа ≥ 0.9 тейка        — бары решения H1 «держать»
  ma_cross_in_trade_h2     — с тейком жива И лучший ход ≥ 0.5 тейка (тейка не было) — бары решения H2 «резать»
Параметры явные (каркас ZEC), от PRIMARY не зависят.

v4 (бриф §12.1, фаза 11, 27.09.2026): каркас другой пары — переменная окружения `MX_FRAME` вида
`<short>/<long>/<kind>:<sl>:<tp>:<max_bars>` (напр. `20/100/wma:3.0:4.0:48`); без неё — каркас ZEC (бит-в-бит как раньше).
Задавать только для запуска лаборатории / проверок под конкретную пару (как `MA_CROSS_PRIMARY`).
"""
from __future__ import annotations

import os

import pandas as pd

from ._ma_trade_link import trade_state_module

KIND, SHORT_P, LONG_P = "ema", 5, 20
SL_MULT, TP_MULT, MAX_BARS = 3.0, 6.0, 72


def mx_frame() -> tuple[tuple[int, int, str], float, float, int]:
    """Каркас сделки: (крест (short, long, kind), стоп ATR, тейк ATR, тайм-барьер) — из `MX_FRAME` или каркас ZEC."""
    env = os.environ.get("MX_FRAME", "").strip()
    if not env:
        return (SHORT_P, LONG_P, KIND), SL_MULT, TP_MULT, MAX_BARS
    cr, sl, tp, mb = env.split(":")
    s, l_, k = cr.split("/")
    return (int(s), int(l_), str(k)), float(sl), float(tp), int(mb)


def in_trade_mask(df: pd.DataFrame, construction: str = "tp", min_mfe_frac: float = 0.0) -> pd.Series:
    """
    Маска баров решения внутри сделки сегмента.

    construction — "tp" (базовая: выход по тейку) или "notp" (тейк снят: стоп / тайм-барьер);
    min_mfe_frac — минимальный лучший ход с входа в долях тейка (0.9 → ≥ 0.9·tp_mult ATR).
    """
    cross, sl, tp, mb = mx_frame()
    st = trade_state_module().segment_state(df, cross, sl, tp, mb)
    alive = st["alive_tp"] if construction == "tp" else st["alive_notp"]
    m = alive.copy()
    if min_mfe_frac > 0:
        m &= st["mfe"] >= min_mfe_frac * tp
    return pd.Series(m, index=df.index).fillna(False).astype(bool)


def compute(df: pd.DataFrame) -> pd.Series:
    """True на барах решения внутри живой сделки базовой конструкции."""
    return in_trade_mask(df, "tp", 0.0)
