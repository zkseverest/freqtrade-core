"""
Grid-Range 1h / 4h — уровни старшего ТФ (фабрика Grid_1h4h_P2, бриф `agent/factory/briefs/Grid_1h4h_P2_2026-10.md` §2.2): копия части m10L модуля линии 2H
`analytics/signals/grid_levels.py` (общий модуль 2H не правится) + уровни, нужные на 1h / 4h. Один код для исследования `gp_levels_study.py` и стенда `grid_stand_tf.py`.

Уровень стороны сделки на сигнальном баре s (как m10L):
  * E20 / E50 — минимум low (лонг) / максимум high (шорт) за 20 / 50 дневных баров UTC строго до дня s (дневные бары из баров ТФ; бары 1h / 4h с биржи делят сутки
    без остатка, поэтому дневные экстремумы из ТФ = из 1h, #20); shift_days > 0 — плацебо-уровень (окно сдвинуто на shift_days дней назад);
  * точка разворота p_b — экстремум 3 баров ТФ до входа включительно (сигнальный бар и два перед ним);
  * d = ±(p_b − L) / ATR(s), ATR — ATR ТФ сигнального бара (колонка atr14 стенда: 1h-а ATR14, 4h «во времени» ATR7); минус — прокол.
Состояние: 0 «прокол» d ≤ 0 · 1 «у уровня» 0 < d ≤ near (0.25 — m10L; вариант брифа 0.5) · 2 «недоход» near < d ≤ 1 · 3 «далеко» d > 1 или уровня нет.
Новое на ТФ (бриф §2.2 L0):
  * W8 — экстремум 8 завершённых недель (понедельник 00:00 UTC) строго до недели s (`week_columns`);
  * старший ТФ в барах (для 1h): экстремум 20 / 50 баров 4h (из 1h, начала 00 / 04 / … UTC) строго до 4h-бара, содержащего s (`htf_columns`); для 4h старший ТФ — дневной = E20 / E50.
Стоп у уровня (как m10L): для сделок «прокол» / «у уровня» — L ∓ x·ATR; both — E50, если он в этих состояниях, иначе E20; e20 / e50 — свой уровень.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

STATES: Tuple[str, ...] = ("прокол", "у уровня", "недоход", "далеко")
NEAR_ATR = 0.25                     # «у уровня»: 0 < d ≤ 0.25 ATR (m10L)
FAR_ATR = 1.0                       # «недоход»: near < d ≤ 1 ATR; дальше — «далеко»
WINDOWS = (20, 50)                  # дни окон экстремумов
KINDS = ("e20", "e50", "both")
DAY_NS = 86400 * 10 ** 9


def level_columns(dates: pd.Series | pd.DatetimeIndex, high: np.ndarray, low: np.ndarray, shift_days: int = 0) -> Dict[str, np.ndarray]:
    """Колонки уровней на барах ТФ: lv20_lo / lv50_lo (минимумы дней, лонг), lv20_hi / lv50_hi (максимумы, шорт), pb_lo / pb_hi (точка разворота) —
    побайтно как `grid_levels.level_columns` линии 2H."""
    idx = pd.DatetimeIndex(pd.to_datetime(dates, utc=True))
    s = pd.DataFrame({"high": np.asarray(high, dtype=float), "low": np.asarray(low, dtype=float)}, index=idx)
    dd = s.resample("1D", label="left", closed="left").agg({"high": "max", "low": "min"}).dropna()
    day = idx.floor("D")
    out: Dict[str, np.ndarray] = {}
    for n in WINDOWS:
        lo = dd["low"].rolling(n).min().shift(1 + int(shift_days))
        hi = dd["high"].rolling(n).max().shift(1 + int(shift_days))
        out[f"lv{n}_lo"] = lo.reindex(day).to_numpy(dtype=float)
        out[f"lv{n}_hi"] = hi.reindex(day).to_numpy(dtype=float)
    out["pb_lo"], out["pb_hi"] = pattern_extreme(high, low, 3)
    return out


def week_columns(dates: pd.Series | pd.DatetimeIndex, high: np.ndarray, low: np.ndarray, weeks: int = 8) -> Dict[str, np.ndarray]:
    """W<weeks>: экстремум завершённых недель (пн 00:00 UTC) строго до недели бара: lvw_lo / lvw_hi."""
    idx = pd.DatetimeIndex(pd.to_datetime(dates, utc=True))
    s = pd.DataFrame({"high": np.asarray(high, dtype=float), "low": np.asarray(low, dtype=float)}, index=idx)
    day = idx.floor("D")
    wk = day - pd.to_timedelta(day.dayofweek, unit="D")
    g = s.groupby(wk).agg({"high": "max", "low": "min"}).dropna().sort_index()
    lo = g["low"].rolling(int(weeks)).min().shift(1)
    hi = g["high"].rolling(int(weeks)).max().shift(1)
    return {"lvw_lo": lo.reindex(wk).to_numpy(dtype=float), "lvw_hi": hi.reindex(wk).to_numpy(dtype=float)}


def htf_columns(dates: pd.Series | pd.DatetimeIndex, high: np.ndarray, low: np.ndarray, rule: str = "4h", bars: Tuple[int, ...] = (20, 50)) -> Dict[str, np.ndarray]:
    """Экстремум N баров старшего ТФ rule (из баров текущего ТФ; начала баров кратны rule от эпохи) строго до бара старшего ТФ, содержащего бар: lvh<N>_lo / _hi."""
    idx = pd.DatetimeIndex(pd.to_datetime(dates, utc=True))
    s = pd.DataFrame({"high": np.asarray(high, dtype=float), "low": np.asarray(low, dtype=float)}, index=idx)
    hb = s.resample(rule, label="left", closed="left").agg({"high": "max", "low": "min"}).dropna()
    key = idx.floor(rule)
    out: Dict[str, np.ndarray] = {}
    for n in bars:
        out[f"lvh{n}_lo"] = hb["low"].rolling(n).min().shift(1).reindex(key).to_numpy(dtype=float)
        out[f"lvh{n}_hi"] = hb["high"].rolling(n).max().shift(1).reindex(key).to_numpy(dtype=float)
    return out


def pattern_extreme(high: np.ndarray, low: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Экстремум паттерна p_b за k баров ТФ до входа включительно: минимум low (лонг), максимум high (шорт); NaN-бары пропускаются."""
    lo = pd.Series(np.asarray(low, dtype=float)).rolling(int(k), min_periods=1).min().to_numpy(dtype=float)
    hi = pd.Series(np.asarray(high, dtype=float)).rolling(int(k), min_periods=1).max().to_numpy(dtype=float)
    return lo, hi


def state_of(d: float, near: float = NEAR_ATR) -> int:
    """Код состояния по расстоянию d (ATR): 0 прокол · 1 у уровня · 2 недоход · 3 далеко / нет уровня."""
    if not np.isfinite(d):
        return 3
    if d <= 0.0:
        return 0
    if d <= near:
        return 1
    if d <= FAR_ATR:
        return 2
    return 3


def states_vec(d: np.ndarray, near: float = NEAR_ATR) -> np.ndarray:
    """Векторный state_of."""
    d = np.asarray(d, dtype=float)
    st = np.full(len(d), 3, dtype=int)
    ok = np.isfinite(d)
    st[ok & (d <= FAR_ATR)] = 2
    st[ok & (d <= near)] = 1
    st[ok & (d <= 0.0)] = 0
    return st


def _one(cols: Dict[str, np.ndarray], key: str, i: int, side: int, atr: float, near: float = NEAR_ATR) -> Tuple[int, float, float]:
    sfx = "lo" if side == 1 else "hi"
    pb, lv = float(cols[f"pb_{sfx}"][i]), float(cols[f"{key}_{sfx}"][i])
    if not (np.isfinite(pb) and np.isfinite(lv) and np.isfinite(atr) and atr > 0):
        return 3, float("nan"), float("nan")
    d = side * (pb - lv) / atr
    return state_of(d, near), float(d), lv


def level_state(cols: Dict[str, np.ndarray], i: int, side: int, atr: float, kind: str, near: float = NEAR_ATR) -> Tuple[int, float, float]:
    """(состояние, d, уровень L) сделки стороны side на сигнальном баре i для вида уровня kind (e20 | e50 | both)."""
    if kind == "e20":
        return _one(cols, "lv20", i, side, atr, near)
    if kind == "e50":
        return _one(cols, "lv50", i, side, atr, near)
    if kind != "both":
        raise ValueError(f"вид уровня {kind}")
    r = [x for x in (_one(cols, "lv20", i, side, atr, near), _one(cols, "lv50", i, side, atr, near)) if np.isfinite(x[1])]
    return min(r, key=lambda x: x[1]) if r else (3, float("nan"), float("nan"))


def stop_level(cols: Dict[str, np.ndarray], i: int, side: int, atr: float, kind: str, near: float = NEAR_ATR,
               max_pierce: Optional[float] = None) -> float:
    """Уровень L для стопа у уровня (состояния «прокол» / «у уровня»): e20 — E20; e50 — E50; both — E50, если он в этих состояниях, иначе E20;
    max_pierce > 0 — только проколы мельче max_pierce ATR (d ≥ −max_pierce; вариант брифа §2.2 L1, на 2H не делался); NaN — стоп опоры."""
    order = {"e20": (20,), "e50": (50,), "both": (50, 20)}.get(kind)
    if order is None:
        raise ValueError(f"вид уровня стопа {kind}")
    for n in order:
        st, d, lv = _one(cols, f"lv{n}", i, side, atr, near)
        if st in (0, 1) and (max_pierce is None or max_pierce <= 0 or d >= -float(max_pierce)):
            return lv
    return float("nan")
