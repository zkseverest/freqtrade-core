"""
Grid-Range — единая точка истины стратегии «решётка в боковике» (`user-data-ai/strategies_grid/GridRangeBaseline.py`).

Здесь живут: индикаторы канала Дончиана длинного периода, состояния рынка (возраст коридора, ширина, тренд, волатильность,
расширение) и маски ПЕРВОГО входа. Исполнение решётки (докупки по шагу / у границы, тейки ног, стоп за границей канала) —
в движке; стенд/лаборатория при необходимости импортируют этот же модуль (правило «один паттерн = один файл»).

Базовые индикаторы (ATR14, ADX14, ER20, Боллинджер, ранги 100 дней, EMA20/50) берутся из `mr_core` — те же формулы, что у
ветки MR-Range, чтобы состояния были сопоставимы. Только pandas/numpy, shift ≥ 0 (без заглядывания). Окна в ДНЯХ переводятся
в бары через `mr_core.bars_per_day(tf)` — одно место для всех потребителей (ошибка #43).

Журнал ветки: `user-data-ai/strategies/Grid_Range_Research.md`.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from analytics.signals import mr_core as mc

# Параметры ядра (состояние + первый вход). Исполнение (шаг решётки, тейки, стоп) — в движке.
DEFAULTS: Dict = {
    "n": 100,            # период канала Дончиана — ПРЕДЫДУЩИЕ n баров ТФ (текущий бар может пробивать границу)
    "slope_bars": 12,    # окно наклона средней линии канала (бары ТФ; 12 = сутки на 2h)
    "atr_long": 100,     # длинный ATR для коэффициента расширения волатильности (ATR14 / ATR_long)
    "rank_days": 100,    # окно ранга ширины канала (дни)
    "unit": "atr",       # единица отклонения/шага: atr — ATR14 сигнального бара; width — половина ширины канала
    "d0": 1.0,           # первый вход: отклонение цены от средней линии ≥ d0 единиц
    "d_max": 0.0,        # первый вход: отклонение ≤ d_max единиц (0 = без ограничения)
    "age_min": 24,       # коридор сформирован: ≥ age_min закрытых баров подряд без нового экстремума канала
    "w_min": 4.0,        # ширина канала в ATR14 ≥ w_min (0 = off) — «размах» боковика
    "w_max": 12.0,       # ширина канала в ATR14 ≤ w_max (0 = off) — отсев трендовых размахов
    "w_rank_max": 0.0,   # ранг ширины канала за rank_days ≤ порога (0 = off)
    "adx_max": 0.0,      # тренд: ADX14 < adx_max (0 = off)
    "er_max": 0.0,       # тренд: ранг ER Кауфмана(20) за 100 д ≤ порога (0 = off)
    "bbw_max": 0.0,      # сжатие: ранг ширины Боллинджера за 100 д ≤ порога (0 = off)
    "vol_min": 0.0,      # волатильность: ранг ATR % за 365 д ≥ порога (0 = off)
    "vol_max": 0.0,      # волатильность: ранг ATR % за 365 д ≤ порога (0 = off)
    "slope_max": 0.0,    # |наклон средней линии за slope_bars| в ATR ≤ порога (0 = off)
    "vexp_max": 0.0,     # расширение: ATR14 / ATR(atr_long) ≤ порога (0 = off)
}


def params(p: Optional[Dict] = None) -> Dict:
    """Параметры ядра с заполненными умолчаниями (лишние ключи — например, исполнения — проходят без изменений)."""
    out = dict(DEFAULTS)
    if p:
        out.update(p)
    return out


# ----------------------------------------------------------------------------------------------
# Индикаторы
# ----------------------------------------------------------------------------------------------
def range_age(df: pd.DataFrame, hi: pd.Series, lo: pd.Series) -> pd.Series:
    """Возраст коридора: число закрытых баров подряд, у которых high ≤ граница сверху и low ≥ граница снизу
    (границы — канал ПРЕДЫДУЩИХ n баров). Бар с новым экстремумом (пробой) обнуляет счётчик; бары без канала — NaN."""
    valid = hi.notna() & lo.notna()
    brk = ((df["high"] > hi) | (df["low"] < lo)) | ~valid
    grp = brk.cumsum()
    age = grp.groupby(grp).cumcount().astype(float)
    return age.where(valid)


def build_indicators(df: pd.DataFrame, tf: str, p: Optional[Dict] = None) -> pd.DataFrame:
    """Таблица индикаторов для решётки: базовые из `mr_core` + канал Дончиана(n), его средняя, ширина, возраст, наклон,
    коэффициент расширения волатильности, отклонение цены от средней и положение в канале, ранг ATR % за 365 дней."""
    p = params(p)
    ind = mc.build_indicators(df, tf)
    close = df["close"]
    a = ind["atr14"]
    n = int(p["n"])
    hi, lo = mc.donchian_prev(df, n)
    ind["g_hi"] = hi
    ind["g_lo"] = lo
    ind["g_mid"] = (hi + lo) / 2.0
    ind["g_w"] = (hi - lo) / a                                         # ширина канала в ATR
    ind["g_age"] = range_age(df, hi, lo)
    ind["g_slope"] = (ind["g_mid"] - ind["g_mid"].shift(int(p["slope_bars"]))) / a
    ind["g_vexp"] = a / mc.wilder(mc.true_range(df), int(p["atr_long"]))
    ind["g_dev"] = (ind["g_mid"] - close) / a                          # > 0 — цена НИЖЕ средней (кандидат в лонг)
    half = (hi - lo) / 2.0
    ind["g_devw"] = (ind["g_mid"] - close) / half.replace(0.0, np.nan)  # то же в долях половины ширины канала (−1..1)
    ind["g_pos"] = (close - lo) / (hi - lo).replace(0.0, np.nan)        # положение в канале: 0 — низ, 1 — верх
    w = int(p["rank_days"]) * mc.bars_per_day(tf)
    ind["g_w_rank"] = mc.rolling_rank(ind["g_w"], w)
    ind["vol_rank_365"] = mc.vol_rank_365(df, ind, tf)
    return ind


# ----------------------------------------------------------------------------------------------
# Состояние и первый вход
# ----------------------------------------------------------------------------------------------
def state_mask(ind: pd.DataFrame, p: Optional[Dict] = None) -> pd.Series:
    """Маска «коридор сформирован и рынок без направленного хода». Каждый фильтр включается своим порогом (0 = выключен),
    базовые условия всегда: есть канал, ATR > 0, возраст коридора ≥ age_min."""
    p = params(p)
    m = ind["g_hi"].notna() & ind["g_lo"].notna() & ind["atr14"].notna() & (ind["atr14"] > 0)
    m &= ind["g_age"] >= float(p["age_min"])
    if float(p["w_min"]) > 0:
        m &= ind["g_w"] >= float(p["w_min"])
    if float(p["w_max"]) > 0:
        m &= ind["g_w"] <= float(p["w_max"])
    if float(p["w_rank_max"]) > 0:
        m &= ind["g_w_rank"] <= float(p["w_rank_max"])
    if float(p["adx_max"]) > 0:
        m &= ind["adx14"] < float(p["adx_max"])
    if float(p["er_max"]) > 0:
        m &= ind["er_rank"] <= float(p["er_max"])
    if float(p["bbw_max"]) > 0:
        m &= ind["bbw_rank"] <= float(p["bbw_max"])
    if float(p["vol_min"]) > 0:
        m &= ind["vol_rank_365"] >= float(p["vol_min"])
    if float(p["vol_max"]) > 0:
        m &= ind["vol_rank_365"] <= float(p["vol_max"])
    if float(p["slope_max"]) > 0:
        m &= ind["g_slope"].abs() <= float(p["slope_max"])
    if float(p["vexp_max"]) > 0:
        m &= ind["g_vexp"] <= float(p["vexp_max"])
    return m.fillna(False).astype(bool)


def deviation(ind: pd.DataFrame, p: Optional[Dict] = None) -> pd.Series:
    """Отклонение цены от средней линии в выбранных единицах (> 0 — цена ниже средней)."""
    p = params(p)
    return ind["g_dev"] if p["unit"] == "atr" else ind["g_devw"]


def entry_masks(df: pd.DataFrame, ind: pd.DataFrame, p: Optional[Dict] = None) -> Tuple[pd.Series, pd.Series]:
    """Маски первого входа (лонг, шорт) на закрытом баре t — вход по open бара t+1 (это делает движок).

    Лонг: цена ниже средней на ≥ d0 единиц (и ≤ d_max, если задан), закрытие внутри канала (выше нижней границы).
    Шорт — зеркально. Фильтр состояния применяет потребитель (`state_mask`)."""
    p = params(p)
    dev = deviation(ind, p)
    d0, d_max = float(p["d0"]), float(p["d_max"])
    long_m = (dev >= d0) & (df["close"] > ind["g_lo"])
    short_m = (-dev >= d0) & (df["close"] < ind["g_hi"])
    if d_max > 0:
        long_m &= dev <= d_max
        short_m &= -dev <= d_max
    return long_m.fillna(False).astype(bool), short_m.fillna(False).astype(bool)


def compute(df: pd.DataFrame, tf: str = "2h", p: Optional[Dict] = None) -> pd.Series:
    """Совместимость с лабораториями (`mask: grid_range`): маска состояния «сформированный коридор» на параметрах по умолчанию."""
    if df.empty:
        return pd.Series(False, index=df.index)
    return state_mask(build_indicators(df, tf, p), p)
