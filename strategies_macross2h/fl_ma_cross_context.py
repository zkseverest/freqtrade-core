"""
Группа `ma_cross_context` — контекст, в котором происходит пересечение средних.

Добавлена по прямому указанию пользователя (2026-08-11) как осознанное расширение области
признаков за пределы чистой геометрии средних. Четыре семейства, и только они:

  A. Сила тренда — ADX и производные (12)
  B. Волатильность (13)
  C. CUSUM — накопление сдвига и детекция смены режима (10)
  D. Линии уровней экстремумов (неделя / 2 недели / месяц), расстояния до них и между ними (14)

⛔ По-прежнему НЕ содержит: время и сессии, ордерфлоу, фандинг, открытый интерес, стакан,
внешние источники, кросс-рыночные признаки.

Все признаки отвечают на вопрос «в какой обстановке случился этот крест» — то есть остаются
привязанными к событию, а не описывают рынок вообще. Направление сделки берётся из того же
ядра паттерна, поэтому часть признаков подаётся СО ЗНАКОМ сделки (`*_x_dir`, `*_agree`):
для мета-фильтра важно не «сильный ли тренд», а «сильный ли тренд В СТОРОНУ входа».

Режим нормировки и обёртки — общие с `ma_geometry` (переменная `MA_GEOM_NORM`).
Lookahead: только текущий и прошлые бары. Уровни экстремумов строятся со `.shift(1)` —
уровень сформирован ДО текущего бара (иначе расстояние до максимума схлопывается в ноль
всякий раз, когда бар сам обновляет максимум).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_ta as ta

sys.path.insert(0, str(Path(__file__).resolve().parent))
from signals._ma_cross_core import (  # noqa: E402
    atr as _atr,
    cross_dir as _cross_dir,
    primary_params as _primary,
)

from fl_ma_geometry import _emit, _emit_bounded  # noqa: E402

GROUP = "ma_cross_context"

# ── E2 фабрики v2 (07.09.2026): масштаб окон в барах под ТФ. На 4h окна считались в барах 4h; на 2h
# тот же срок в свечах — ×2. `set_scale(k)` вызывает ML-движок из `macross.feature_bars_scale`
# (дефолт 1 = бит-в-бит прежнее). Лаги ≤ 10 (структура соседних баров) не масштабируются.
SCALE: int = 1


def _w(n: int) -> int:
    """Окно n баров с учётом масштаба ТФ."""
    return int(n * SCALE)


def set_scale(k: int) -> None:
    """Задать масштаб окон (1 = как на 4h)."""
    global SCALE
    SCALE = int(k)

# Окна уровней на 4h: неделя = 42 бара (168 ч), 2 недели = 84, месяц = 180 (30 суток)
W_WEEK, W_2WEEK, W_MONTH = 42, 84, 180
CUSUM_RATE_WIN = 96          # окно для частоты CUSUM-событий (16 суток на 4h)


# ─────────────────────────────────────────────────────────────────────────────
# CUSUM (симметричный фильтр Пейджа со сбросом, AFML 2.5.2.1)
# ─────────────────────────────────────────────────────────────────────────────
def _cusum(r: np.ndarray, h: float, k: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    S⁺ = max(0, S⁺ + r − k), S⁻ = min(0, S⁻ + r + k); при |S| > h — событие и сброс.

    Возвращает (S⁺, S⁻, событие) — состояние НА ЗАКРЫТИИ бара, причинно.
    NaN во входе накопители не двигает.
    """
    n = r.shape[0]
    s_pos = np.zeros(n)
    s_neg = np.zeros(n)
    event = np.zeros(n, dtype=np.int8)
    sp = sn = 0.0
    for i in range(n):
        x = r[i]
        if np.isfinite(x):
            sp = max(0.0, sp + x - k)
            sn = min(0.0, sn + x + k)
            if sp > h:
                event[i] = 1
                sp = 0.0
            elif sn < -h:
                event[i] = -1
                sn = 0.0
        s_pos[i] = sp
        s_neg[i] = sn
    return s_pos, s_neg, event


def _bars_since_event(event: np.ndarray) -> np.ndarray:
    """Число баров с последнего события (до первого события — NaN)."""
    out = np.full(len(event), np.nan)
    last = -1
    for i, e in enumerate(event):
        if e != 0:
            last = i
        if last >= 0:
            out[i] = i - last
    return out


def _streak_below(s: pd.Series, ref: pd.Series, cap: int = 40) -> pd.Series:
    """Длина текущей серии баров, где s < ref (нормировано на cap)."""
    cond = (s < ref).fillna(False)
    grp = (~cond).cumsum()
    streak = cond.groupby(grp).cumsum()
    return (streak.clip(upper=cap) / cap)


# ─────────────────────────────────────────────────────────────────────────────
def build(df: pd.DataFrame, cross: tuple[int, int, str] | None = None) -> pd.DataFrame:
    """Контекстные признаки бара пересечения."""
    out = pd.DataFrame(index=df.index)
    if df.empty or len(df) < _w(W_MONTH) + 5:
        return out

    # крест: явный (пары, из движка 2h) либо PRIMARY — журнал MACross_2h §20.4
    sp_p, lp_p, kind = cross if cross is not None else _primary()
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    a = _atr(df)
    sdir = _cross_dir(df, sp_p, lp_p, kind)

    # ── A. Сила тренда: ADX и производные (12) ──────────────────────────────
    adx14 = ta.adx(h, l, c, length=14)
    adx28 = ta.adx(h, l, c, length=28)
    if adx14 is not None and not adx14.empty:
        ax = adx14.iloc[:, 0]
        dip, dim = adx14.iloc[:, 1], adx14.iloc[:, 2]
        _emit_bounded(out, "adx_14", (ax / 100.0).clip(0, 1), 0.25)
        _emit_bounded(out, "di_plus", (dip / 100.0).clip(0, 1), 0.25)
        _emit_bounded(out, "di_minus", (dim / 100.0).clip(0, 1), 0.25)
        _emit_bounded(out, "di_diff", ((dip - dim) / 100.0).clip(-1, 1), 0.0)
        _emit_bounded(out, "di_ratio", (dip / (dip + dim).replace(0, np.nan)).clip(0, 1), 0.5)
        # производные силы тренда: усиливается или выдыхается
        _emit_bounded(out, "adx_slope_5", ((ax - ax.shift(5)) / 5.0 / 20.0).clip(-1, 1), 0.0)
        _emit_bounded(out, "adx_change_1", (ax.diff() / 10.0).clip(-1, 1), 0.0)
        _emit_bounded(out, "adx_rank_200", ax.rolling(_w(200), min_periods=_w(100)).rank(pct=True), 0.5)
        # ⭐ сила тренда СО ЗНАКОМ сделки — «тренд в сторону входа или против»
        _emit_bounded(out, "adx_x_dir", ((ax / 100.0).clip(0, 1) * sdir), 0.0)
        _emit_bounded(out, "di_agree_dir",
                      pd.Series(np.sign((dip - dim).to_numpy()), index=c.index) * sdir, 0.0)
        if adx28 is not None and not adx28.empty:
            ax28 = adx28.iloc[:, 0]
            _emit_bounded(out, "adx_28", (ax28 / 100.0).clip(0, 1), 0.25)
            _emit_bounded(out, "adx_fast_slow",
                          (ax / ax28.replace(0, np.nan)).clip(0, 3) / 3.0, 0.33)

    # ── B. Волатильность (13) ───────────────────────────────────────────────
    natr = (a / c).clip(0, 0.15)
    _emit_bounded(out, "natr_14", natr / 0.15, 0.0)
    atr7 = _atr(df, 7)
    atr28 = _atr(df, 28)
    _emit_bounded(out, "atr_ratio_7_28", (atr7 / atr28.replace(0, np.nan)).clip(0, 3) / 3.0, 0.33)
    _emit_bounded(out, "atr_change_10", (a / a.shift(10).replace(0, np.nan) - 1).clip(-1, 2) / 2.0, 0.0)
    _emit_bounded(out, "vol_rank_200", natr.rolling(_w(200), min_periods=_w(100)).rank(pct=True), 0.5)

    mid = c.rolling(_w(20)).mean()
    sd = c.rolling(_w(20)).std()
    bb_w = ((4.0 * sd) / mid.replace(0, np.nan)).clip(0, 0.5)
    _emit_bounded(out, "bb_width_20", bb_w / 0.5, 0.0)
    _emit_bounded(out, "bb_width_rank_200", bb_w.rolling(_w(200), min_periods=_w(100)).rank(pct=True), 0.5)
    _emit_bounded(out, "bb_pos_20", ((c - (mid - 2 * sd)) / (4 * sd).replace(0, np.nan)).clip(0, 1), 0.5)

    lr = np.log(c / c.shift(1))
    rv20 = lr.rolling(_w(20)).std() * np.sqrt(20)
    rv10 = lr.rolling(_w(10)).std() * np.sqrt(10)
    rv50 = lr.rolling(_w(50)).std() * np.sqrt(50)
    _emit_bounded(out, "rvol_20", rv20.clip(0, 0.5) / 0.5, 0.0)
    _emit_bounded(out, "rvol_ratio_10_50",
                  ((rv10 / np.sqrt(10)) / (rv50 / np.sqrt(50)).replace(0, np.nan)).clip(0, 3) / 3.0, 0.33)
    park = np.sqrt((np.log(h / l) ** 2).rolling(_w(20)).mean() / (4 * np.log(2)))
    _emit_bounded(out, "parkinson_20", park.clip(0, 0.1) / 0.1, 0.0)
    # сжатие / расширение: сколько баров подряд держится режим
    q20 = bb_w.rolling(_w(200), min_periods=_w(100)).quantile(0.20)
    q80 = bb_w.rolling(_w(200), min_periods=_w(100)).quantile(0.80)
    _emit_bounded(out, "squeeze_age", _streak_below(bb_w, q20), 0.0)
    _emit_bounded(out, "expansion_age", _streak_below(q80, bb_w), 0.0)
    # режим «сильный тренд при высокой воле» — интеракция рангов
    _emit_bounded(out, "vol_x_adx",
                  (natr.rolling(_w(200), min_periods=_w(100)).rank(pct=True)
                   * out.get("adx_rank_200", pd.Series(0.5, index=c.index))), 0.25)

    # ── C. CUSUM — накопление сдвига и смена режима (10) ────────────────────
    # носитель: лог-доходность, нормированная на свою скользящую σ (безразмерная)
    z = (lr / lr.rolling(_w(96)).std().replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    zz = z.to_numpy(dtype=float)
    for tag, hh in (("f", 2.0), ("s", 5.0)):        # быстрый и медленный масштабы
        s_pos, s_neg, ev = _cusum(zz, h=hh)
        idx = c.index
        _emit_bounded(out, f"cusum_fill_pos_{tag}", pd.Series(s_pos / hh, index=idx).clip(0, 1), 0.0)
        _emit_bounded(out, f"cusum_fill_neg_{tag}", pd.Series(-s_neg / hh, index=idx).clip(0, 1), 0.0)
        _emit_bounded(out, f"cusum_net_{tag}",
                      pd.Series((s_pos + s_neg) / hh, index=idx).clip(-1, 1), 0.0)
        evs = pd.Series(ev.astype(float), index=idx)
        bs = pd.Series(_bars_since_event(ev), index=idx)
        _emit_bounded(out, f"cusum_bars_since_{tag}", (np.log1p(bs).clip(0, 6) / 6.0), 0.5)
        _emit_bounded(out, f"cusum_last_sign_{tag}", evs.replace(0.0, np.nan).ffill(), 0.0)
        if tag == "f":
            _emit_bounded(out, "cusum_rate_96",
                          ((evs != 0).rolling(_w(CUSUM_RATE_WIN)).mean() * 5).clip(0, 1), 0.0)
            flips = (evs.replace(0.0, np.nan).ffill().diff().abs() > 0).astype(float)
            _emit_bounded(out, "cusum_flips_96",
                          (flips.rolling(_w(CUSUM_RATE_WIN)).mean() * 5).clip(0, 1), 0.0)
            # ⭐ согласование последнего сдвига с направлением сделки
            _emit_bounded(out, "cusum_dir_agree", evs.replace(0.0, np.nan).ffill() * sdir, 0.0)
    _emit_bounded(out, "cusum_align_f_s",
                  out["cusum_net_f"] * out["cusum_net_s"], 0.0)

    # ── D. Линии уровней экстремумов и расстояния (14) ──────────────────────
    lv: dict[str, tuple[pd.Series, pd.Series]] = {}
    for nm, w in (("w1", _w(W_WEEK)), ("w2", _w(W_2WEEK)), ("m1", _w(W_MONTH))):
        hi = h.rolling(w).max().shift(1)      # уровень сформирован ДО текущего бара
        lo = l.rolling(w).min().shift(1)
        lv[nm] = (hi, lo)
        _emit(out, f"dist_high_{nm}", hi - c, a, 0.0, 20.0)       # сколько ATR до сопротивления
        _emit(out, f"dist_low_{nm}", c - lo, a, 0.0, 20.0)        # сколько ATR до поддержки
        _emit_bounded(out, f"pos_in_{nm}",
                      ((c - lo) / (hi - lo).replace(0, np.nan)).clip(-0.5, 1.5), 0.5)
    hi_w1, lo_w1 = lv["w1"]
    hi_m1, lo_m1 = lv["m1"]
    _emit(out, "range_w1", hi_w1 - lo_w1, a, 0.0, 30.0)           # ширина недельного диапазона
    _emit_bounded(out, "range_m1_over_w1",
                  ((hi_m1 - lo_m1) / (hi_w1 - lo_w1).replace(0, np.nan)).clip(1, 5) / 5.0, 0.2)
    # ⭐ расстояние МЕЖДУ уровнями: насколько недельный экстремум отстоит от месячного
    _emit(out, "gap_high_w1_m1", hi_m1 - hi_w1, a, 0.0, 20.0)
    _emit(out, "gap_low_w1_m1", lo_w1 - lo_m1, a, 0.0, 20.0)
    # возраст экстремума — «свежий» уровень против «застоявшегося»
    age_hi = (h.rolling(_w(W_WEEK)).apply(lambda x: len(x) - 1 - int(np.argmax(x)), raw=True)).shift(1)
    age_lo = (l.rolling(_w(W_WEEK)).apply(lambda x: len(x) - 1 - int(np.argmin(x)), raw=True)).shift(1)
    _emit_bounded(out, "bars_since_high_w1", (age_hi / W_WEEK).clip(0, 1), 0.5)
    _emit_bounded(out, "bars_since_low_w1", (age_lo / W_WEEK).clip(0, 1), 0.5)
    # пробой уровня текущим баром, со знаком сделки
    brk = ((c > hi_w1).astype(float) - (c < lo_w1).astype(float))
    _emit_bounded(out, "break_w1", brk, 0.0)
    _emit_bounded(out, "break_w1_x_dir", brk * sdir, 0.0)

    return out
