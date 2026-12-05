"""
Grid-Range, ступень M (ML) — единая точка истины для носителей (сетапов Grid), масок сетапа и меток голов.

Бриф: `agent/factory/briefs/Grid_Range_ML_2026-10.md` §2. Журнал: `user-data-ai/strategies/Grid_Range_ML_Research.md`.
API повторяет `analytics.signals.mr_labels` (те же имена функций: CARRIERS, setup_signals / setup_mask / setup_mask_any, head_label,
head_mask, ref_columns), поэтому конвейеры MR (`ml_fl_select.py` — кэш / скрин / отбор, `ml_pooled.py` — одна модель на все пары,
стенд — ось `ml`) переносятся заменой импорта `mr_labels` → `grid_labels`. Паритет лаборатория ↔ стенд ↔ движок = 0 (#43 / #47):
индикаторы, состояние и триггеры — ТОЛЬКО `analytics.signals.grid_range` (та же формула, что у `grid_stand.signals_for` и `GridRangeBaseline`).
Метки используют будущее (это их суть), признаки — нет.

Носители (CARRIERS): сетапы Grid без ML — `core` (ключи ядра `grid_range.DEFAULTS`) + `exec` (решётка, стоп, барьер, стороны стенда):
  g   — финалист G: лента 20/2σ · область стоимости 50 · ранг ATR ≥ 0.5 · пин-бар в окне 2 · решётка 0.75 % × 3 · стоп 3.5 ATR · барьер 96 ч · обе стороны;
  k1  — G с рангом ≥ 0.65;   k3 — ранг ≥ 0.65, решётка 1.25 % × 2;
  gw  — «широкий» сетап: G БЕЗ подтверждения пин-баром (ранг ≥ 0.5) — популяция, из которой ML выбирает (пин-бар фазозависим, f1·10–12);
  gn  — gw с рангом ≥ 0.65 (каркас GN8 / К6);   k6 — gn только лонг.

Головы (лонг; шорт — зеркальная голова с суффиксом s, сторона — по сетапу):
  mae_H / maes_H — −MAE за H баров ТФ от open[t+1] в ATR14[t], клип [−8, 0] (`mr_labels.mae_fwd`); рыночная (все бары); выше = лучше.
  hold_H / holds_H — «дно паттерна держится»: (min low[t+1..t+H] − min low[t−2..t]) / ATR14[t] (шорт: (max high[t−2..t] − max high[t+1..t+H]) / ATR),
                 клип [−8, 8]; рыночная; выше = лучше. Величина порога (h ATR) — в гейте: `veto` по квантили или по абсолютному порогу.
  ext_O        — сглаженный экстремум порядка O (`mr_labels.ext_smoothed`): −1 у минимумов, +1 у максимумов; лонг: ниже = лучше (знак в гейте, #48).
  rg_<носитель> — исход сделки решётки носителя на барах ТФ в единицах стейка (P&L USDT / 100 при стейке 100 × плечо 3 на ногу): вход open[t+1];
                 докупки — уровни от первого входа (step % × k, не дальше края канала Дончиана-100 сигнального бара), не более одной на бар ТФ,
                 исполнение по уровню (или по open, если бар открылся за уровнем); стоп — первый вход ∓ sl·ATR14[t] по low / high бара ТФ (стоп
                 после докупок того же бара, при гэпе — по open); выход всей позиции — закрытие ТФ за средней (SMA20 текущего бара) → open
                 следующего бара; барьер hb; издержки 0.16 % нотионала на ногу. Вне сетапа 0.0; хвост без исхода — NaN. Сторона — по сетапу.
  dg_<носитель> — −глубина хода против первого входа за время сделки решётки в ATR14[t], клип [−8, 0]; вне сетапа 0.0; выше = лучше.
Колонки «правило вместо модели» (только прошлое): ref_mae = ATR14 / close; ref_volrank = ранг ATR % за 365 д; ref_hold = (close − min low[t−2..t]) / ATR;
ref_holds = (max high[t−2..t] − close) / ATR; ref_ext_O = позиция close в окне [t−O, t] в [−1, 1]; ref_rg_<носитель> = (SMA20 − close) / ATR (глубина сетапа).
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from analytics.signals import grid_range as gc
from analytics.signals import mr_core as mc
from analytics.signals import mr_labels as mrl

COST_FRAC: float = 0.0016          # комиссия 0.06 % × 2 + проскальзывание 0.02 % × 2 (как стенд)
LEVERAGE: float = 3.0
CLIP: float = 8.0
PATTERN_BARS: int = 3              # экстремум паттерна: сетап + окно подтверждения 2 бара

_CORE_G: Dict = {"trigger": "bb", "regime": "va", "mean_mode": "sma20", "confirm": "pin", "confirm_win": 2, "vol_min": 0.5, "vp_n": 50, "unit": "pct"}
_EXEC_G: Dict = {"step": 0.75, "max_adds": 3, "sl_mode": "atr", "sl": 3.5, "sl_cap": 0.0, "hb": 96, "sides": "both"}

CARRIERS: Dict[str, Dict] = {
    "g": {"tf": "2h", "core": dict(_CORE_G), "exec": dict(_EXEC_G)},
    "k1": {"tf": "2h", "core": {**_CORE_G, "vol_min": 0.65}, "exec": dict(_EXEC_G)},
    "k3": {"tf": "2h", "core": {**_CORE_G, "vol_min": 0.65}, "exec": {**_EXEC_G, "step": 1.25, "max_adds": 2}},
    "gw": {"tf": "2h", "core": {**_CORE_G, "confirm": "off", "confirm_win": 0}, "exec": dict(_EXEC_G)},
    "gn": {"tf": "2h", "core": {**_CORE_G, "confirm": "off", "confirm_win": 0, "vol_min": 0.65}, "exec": dict(_EXEC_G)},
    "k6": {"tf": "2h", "core": {**_CORE_G, "confirm": "off", "confirm_win": 0, "vol_min": 0.65}, "exec": {**_EXEC_G, "sides": "long"}},
}
CARRIERS_2H: Tuple[str, ...] = ("g", "k1", "k3", "gw", "gn", "k6")

as_time_indexed = mrl.as_time_indexed
infer_tf = mrl.infer_tf

_IND_CACHE: Dict[Tuple, Tuple[pd.DataFrame, pd.DataFrame, str]] = {}


def _context(df: pd.DataFrame, tf: Optional[str]) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Кадр с DatetimeIndex, таблица индикаторов ядра Grid (параметры ядра G — одни для всех носителей: таблицу меняют только BUILD_KEYS) и ТФ.
    Кэш по (длина, первая / последняя дата, ТФ, отпечаток закрытий) — одна сборка на пару в процессе (профиль объёма ≈ 1 с на пару).
    Отпечаток закрытий (сумма и последнее) обязателен: у пар с одинаковой историей (BTC / BCH / ETH, AAVE / FIL, EGLD / SOL) длина и даты
    совпадают — без него пара получала индикаторы другой (дефект V0, найден 13.10 в итерации 0 по равным числам сетапов BTC и BCH)."""
    d = as_time_indexed(df)
    tf = tf or infer_tf(d)
    cl = d["close"].to_numpy(dtype=float)
    key = (len(d), d.index[0], d.index[-1], tf, float(np.nansum(cl)), float(cl[-1]) if len(cl) else 0.0)
    hit = _IND_CACHE.get(key)
    if hit is not None:
        return hit
    ind = gc.build_indicators(d, tf, _CORE_G)
    if len(_IND_CACHE) >= 4:
        _IND_CACHE.clear()
    _IND_CACHE[key] = (d, ind, tf)
    return d, ind, tf


# ----------------------------------------------------------------------------------------------
# Маска сетапа носителя (= сигналы узла стенда без ML и без окна лет)
# ----------------------------------------------------------------------------------------------
def setup_signals(df: pd.DataFrame, carrier: str, tf: Optional[str] = None,
                  _ctx: Optional[Tuple[pd.DataFrame, pd.DataFrame, str]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Маски сигналов лонга и шорта носителя (bool по барам) и ряд средней (SMA20). Совпадает с `grid_stand.signals_for` без `allowed`."""
    c = CARRIERS[carrier]
    d, ind, tf = _ctx if _ctx is not None else _context(df, tf)
    p = gc.params(c["core"])
    st = gc.state_mask(ind, p).values
    lm, sm = gc.entry_masks(d, ind, p)
    a = ind["atr14"].values.astype(float)
    ok = st & np.isfinite(a) & (a > 0) & np.isfinite(d["close"].values.astype(float))
    gl = lm.values & ok
    gs = sm.values & ok
    both = gl & gs
    gl &= ~both
    gs &= ~both
    sides = str(c["exec"]["sides"])
    if sides == "long":
        gs = np.zeros_like(gs)
    elif sides == "short":
        gl = np.zeros_like(gl)
    return gl, gs, ind["g_mean"].values.astype(float)


def setup_mask(df: pd.DataFrame, carrier: str, tf: Optional[str] = None) -> pd.Series:
    gl, gs, _ = setup_signals(df, carrier, tf)
    return pd.Series(gl | gs, index=df.index)


def setup_mask_any(df: pd.DataFrame, carriers: Tuple[str, ...] = CARRIERS_2H) -> pd.Series:
    """Объединение масок носителей (маска рыночных голов mae / hold / ext)."""
    ctx = _context(df, None)
    m = np.zeros(len(df), dtype=bool)
    for k in carriers:
        gl, gs, _ = setup_signals(df, k, _ctx=ctx)
        m |= gl | gs
    return pd.Series(m, index=df.index)


# ----------------------------------------------------------------------------------------------
# Метки
# ----------------------------------------------------------------------------------------------
def _grid_sim(df: pd.DataFrame, carrier: str, tf: Optional[str] = None) -> Tuple[pd.Series, pd.Series]:
    """Исход решётки носителя (rg) и глубина хода против входа (dg) на барах ТФ — см. модуль."""
    c = CARRIERS[carrier]
    ex = c["exec"]
    d, ind, tf = _context(df, tf)
    gl, gs, mean = setup_signals(df, carrier, _ctx=(d, ind, tf))
    o, h, l, cl = (d[k].values.astype(float) for k in ("open", "high", "low", "close"))
    a = ind["atr14"].values.astype(float)
    lo_i, hi_i = ind["g_lo"].values.astype(float), ind["g_hi"].values.astype(float)
    n = len(d)
    hb = int(ex["hb"]) // mc.TF_HOURS[tf]
    step, k_max, sl, cap = float(ex["step"]), int(ex["max_adds"]), float(ex["sl"]), float(ex.get("sl_cap", 0.0) or 0.0)
    rg = np.zeros(n, dtype=float)
    dg = np.zeros(n, dtype=float)
    for side, sig in ((1, gl), (-1, gs)):
        for t in np.flatnonzero(sig):
            if t + 1 >= n or not (np.isfinite(o[t + 1]) and np.isfinite(a[t]) and a[t] > 0):
                rg[t] = dg[t] = np.nan
                continue
            p0, a0 = o[t + 1], a[t]
            stop = p0 - side * sl * a0
            if cap > 0:
                stop = max(stop, p0 * (1 - cap / 100)) if side == 1 else min(stop, p0 * (1 + cap / 100))
            edge = lo_i[t] if side == 1 else hi_i[t]
            levels = [p0 * (1.0 - side * step * k / 100.0) for k in range(1, k_max + 1)]
            if np.isfinite(edge):
                levels = [x for x in levels if (x - edge) * side >= 0]
            legs = [p0]
            mae = 0.0
            px = np.nan
            for k in range(1, hb + 1):
                j = t + k
                if j >= n:
                    break
                oj, hj, lj, cj = o[j], h[j], l[j], cl[j]
                if not np.isfinite(lj):
                    continue
                if k > 1 or True:                                  # докупка: одна на бар ТФ, первый незаполненный уровень, которого коснулся бар
                    if len(legs) - 1 < len(levels):
                        lv = levels[len(legs) - 1]
                        ext_j = lj if side == 1 else hj
                        if side * (lv - ext_j) >= 0:
                            legs.append(min(oj, lv) if side == 1 else max(oj, lv))
                mae = max(mae, side * (p0 - (lj if side == 1 else hj)))
                if (side == 1 and lj <= stop) or (side == -1 and hj >= stop):
                    px = (min(oj, stop) if side == 1 else max(oj, stop))
                    break
                m_j = mean[j]
                if np.isfinite(m_j) and np.isfinite(cj) and side * (cj - m_j) >= 0:
                    px = o[j + 1] if j + 1 < n and np.isfinite(o[j + 1]) else np.nan
                    break
                if k == hb:
                    px = o[j + 1] if j + 1 < n and np.isfinite(o[j + 1]) else np.nan
            if not np.isfinite(px):
                rg[t] = dg[t] = np.nan
                continue
            rg[t] = sum(LEVERAGE * (side * (px / e - 1.0) - COST_FRAC) for e in legs)
            dg[t] = -min(CLIP, max(mae, 0.0) / a0)
    tail = max(0, n - hb - 2)
    rg[tail:] = np.where(np.isfinite(rg[tail:]) & (rg[tail:] == 0.0), np.nan, rg[tail:])
    return (pd.Series(rg, index=df.index, name=f"rg_{carrier}"), pd.Series(dg, index=df.index, name=f"dg_{carrier}"))


def rg_outcome(df: pd.DataFrame, carrier: str, tf: Optional[str] = None) -> pd.Series:
    return _grid_sim(df, carrier, tf)[0]


def dg_depth(df: pd.DataFrame, carrier: str, tf: Optional[str] = None) -> pd.Series:
    return _grid_sim(df, carrier, tf)[1]


def hold_fwd(df: pd.DataFrame, horizon: int, side: int = 1) -> pd.Series:
    """«Дно паттерна держится» за horizon баров: (min low[t+1..t+H] − min low[t−2..t]) / ATR14[t] (шорт зеркально), клип [−8, 8]; хвост NaN."""
    d = as_time_indexed(df)
    a = mc.atr(d, 14).values.astype(float)
    if side == 1:
        pat = d["low"].rolling(PATTERN_BARS, min_periods=1).min().values.astype(float)
        fut = d["low"].rolling(horizon, min_periods=horizon).min().shift(-horizon).values.astype(float)
        val = (fut - pat) / np.where(a > 0, a, np.nan)
    else:
        pat = d["high"].rolling(PATTERN_BARS, min_periods=1).max().values.astype(float)
        fut = d["high"].rolling(horizon, min_periods=horizon).max().shift(-horizon).values.astype(float)
        val = (pat - fut) / np.where(a > 0, a, np.nan)
    return pd.Series(np.clip(val, -CLIP, CLIP), index=df.index, name=f"{'hold' if side == 1 else 'holds'}_{horizon}")


# ----------------------------------------------------------------------------------------------
# Колонки «правило вместо модели» (только прошлое)
# ----------------------------------------------------------------------------------------------
def ref_columns(df: pd.DataFrame, tf: Optional[str] = None, ext_orders: Tuple[int, ...] = (3, 6, 9, 12)) -> pd.DataFrame:
    # порядки 3 / 9 добавлены 14.10 (итерация 7, решение пользователя: ext_3 / ext_9 против 6 / 12); значения 6 / 12 не меняются
    d, ind, tf = _context(df, tf)
    out = pd.DataFrame(index=df.index)
    a = ind["atr14"].values.astype(float)
    a_ = np.where(a > 0, a, np.nan)
    c = d["close"].values.astype(float)
    out["ref_mae"] = a / c
    out["ref_volrank"] = ind["vol_rank_365"].values.astype(float)
    out["ref_hold"] = (c - d["low"].rolling(PATTERN_BARS, min_periods=1).min().values.astype(float)) / a_
    out["ref_holds"] = (d["high"].rolling(PATTERN_BARS, min_periods=1).max().values.astype(float) - c) / a_
    for o_ in ext_orders:
        w = o_ + 1
        ph = d["high"].rolling(w).max()
        pl = d["low"].rolling(w).min()
        rng = (ph - pl).replace(0, np.nan)
        out[f"ref_ext_{o_}"] = (2.0 * (d["close"] - pl) / rng - 1.0).values
    depth = (ind["g_mean"].values.astype(float) - c) / a_
    for k in CARRIERS_2H:
        out[f"ref_rg_{k}"] = depth
        out[f"ref_dg_{k}"] = depth
    return out


def head_label(df: pd.DataFrame, head: str, tf: Optional[str] = None) -> pd.Series:
    """Метка головы по имени: rg_<носитель> | dg_<носитель> | mae_<H> | maes_<H> | hold_<H> | holds_<H> | ext_<O> | pa_<H>."""
    if head.startswith("rg_"):
        return rg_outcome(df, head[3:], tf)
    if head.startswith("dg_"):
        return dg_depth(df, head[3:], tf)
    kind, _, par = head.partition("_")
    if kind == "mae":
        return mrl.mae_fwd(df, int(par))
    if kind == "maes":
        return mrl.maes_fwd(df, int(par))
    if kind == "hold":
        return hold_fwd(df, int(par), 1)
    if kind == "holds":
        return hold_fwd(df, int(par), -1)
    if kind == "ext":
        return mrl.ext_smoothed(df, int(par))
    if kind == "pa":
        return mrl.pa_fwd(df, int(par))
    raise ValueError(f"grid_labels: неизвестная голова {head}")


def head_mask(df: pd.DataFrame, head: str, tf: Optional[str] = None) -> pd.Series:
    """Маска отбора признаков головы (#47): rg / dg — сетап своего носителя; рыночные головы — объединение носителей."""
    if head.startswith(("rg_", "dg_")):
        return setup_mask(df, head.split("_", 1)[1], tf)
    return setup_mask_any(df, CARRIERS_2H)
