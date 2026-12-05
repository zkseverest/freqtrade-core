"""
Группа `ma_geometry` — геометрия пары скользящих средних и события их пересечения.

Назначение: дать модели ПОЛНОЕ описание состояния средних в момент сигнала — взаимное
расположение, расстояние и его динамику, наклоны, качество тренда средних, геометрию самого
пересечения, свечу сигнала и историю недавних пересечений (прокси «пилы»/боковика).

Параметры средних берутся из `analytics/signals/_ma_cross_core.PRIMARY` — единая точка
истины линии. Отдельный расчёт средних здесь запрещён: лаборатория и стратегия обязаны
считать одно и то же.

────────────────────────────────────────────────────────────────────────────────
РЕЖИМ НОРМИРОВКИ (эксперимент «нужна ли доменная нормировка сверх MinMax FreqAI»)
────────────────────────────────────────────────────────────────────────────────
Переключается переменной окружения `MA_GEOM_NORM`:

  raw     — сырые размерные величины (расстояния в единицах цены, наклоны в цене/бар),
            без clip; единственная нормировка — встроенный MinMaxScaler FreqAI.
  domain  — ⭐ проектный стандарт: ÷ATR14 или ÷close + индивидуальный clip + осмысленный
            fillna. Делает признак безразмерным, стационарным и без выбросов ДО MinMax.
  rank    — rolling percentile rank (окно 200) поверх СЫРОЙ величины: робастно к хвостам,
            теряет магнитуду. Альтернативный путь нормировки, не надстройка над domain.
  zscore  — rolling z-score (окно 200) поверх СЫРОЙ величины, clip ±5.

Безразмерные по построению признаки (доли ∈[0,1], знаки ∈{−1,0,+1}, отношения) во всех
режимах проходят без изменений — двойная нормировка запрещена (урок FL_NORMALIZATION_STUDY).

Lookahead: только текущий и прошлые бары. `.shift(-N)` в модуле отсутствует.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parent))
from signals._ma_cross_core import (  # noqa: E402
    atr as _atr,
    cross_dir as _cross_dir,
    moving_average as _ma,
    primary_params as _primary,
)

GROUP = "ma_geometry"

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

NORM_MODE: str = os.environ.get("MA_GEOM_NORM", "domain").lower()
NORM_WINDOW: int = int(os.environ.get("MA_GEOM_NORM_WINDOW", "200"))


# ─────────────────────────────────────────────────────────────────────────────
# Вспомогательные
# ─────────────────────────────────────────────────────────────────────────────
def _emit(out: pd.DataFrame, name: str, num: pd.Series, den: pd.Series | None,
          lo: float, hi: float, fill: float = 0.0) -> None:
    """
    Единая обёртка размерного признака: нормировка → clip → fillna, по режиму NORM_MODE.

    num — сырая размерная величина, den — доменный делитель (ATR или close).
    Для безразмерных признаков использовать `_emit_bounded`.
    """
    if NORM_MODE == "raw":
        v = num
    elif NORM_MODE == "rank":
        v = num.rolling(_w(NORM_WINDOW), min_periods=_w(NORM_WINDOW) // 2).rank(pct=True)
        fill = 0.5
    elif NORM_MODE == "zscore":
        m = num.rolling(_w(NORM_WINDOW), min_periods=_w(NORM_WINDOW) // 2).mean()
        s = num.rolling(_w(NORM_WINDOW), min_periods=_w(NORM_WINDOW) // 2).std().replace(0, np.nan)
        v = ((num - m) / s).clip(-5.0, 5.0)
    else:  # domain
        v = num if den is None else num / den
        v = v.clip(lo, hi)
    out[name] = v.replace([np.inf, -np.inf], np.nan).fillna(fill)


def _emit_bounded(out: pd.DataFrame, name: str, v: pd.Series, fill: float = 0.0) -> None:
    """Признак, безразмерный по построению (доля, знак, отношение) — только fillna."""
    out[name] = v.replace([np.inf, -np.inf], np.nan).fillna(fill)


def _rolling_r2(s: pd.Series, n: int) -> pd.Series:
    """R² линейной регрессии ряда по индексу в скользящем окне — качество «прямизны» средней."""
    v = s.to_numpy(dtype=float)
    out = np.full(len(v), np.nan)
    if len(v) >= n:
        w = sliding_window_view(v, n)
        x = np.arange(n, dtype=float)
        xc = x - x.mean()
        sxx = float((xc ** 2).sum())
        yc = w - w.mean(axis=1, keepdims=True)
        sxy = yc @ xc
        syy = (yc ** 2).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[n - 1:] = (sxy ** 2) / (sxx * syy)
    return pd.Series(out, index=s.index)


def _sign_streak(s: pd.Series, cap: int = 30) -> pd.Series:
    """Сколько баров подряд знак ряда не менялся (нормировано на cap)."""
    sg = np.sign(s.fillna(0.0))
    grp = (sg != sg.shift(1)).cumsum()
    streak = sg.groupby(grp).cumcount() + 1
    return (streak.clip(upper=cap) / cap) * sg


def _efficiency_ratio(c: pd.Series, n: int) -> pd.Series:
    """Kaufman Efficiency Ratio: |нетто-ход| / сумма |шагов|. 1 = чистый тренд, 0 = шум."""
    net = (c - c.shift(n)).abs()
    path = c.diff().abs().rolling(n).sum().replace(0, np.nan)
    return (net / path).clip(0.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Основная сборка
# ─────────────────────────────────────────────────────────────────────────────
def build(df: pd.DataFrame, cross: tuple[int, int, str] | None = None) -> pd.DataFrame:
    """Строит признаки группы ma_geometry для рабочей конфигурации средних."""
    out = pd.DataFrame(index=df.index)
    if df.empty:
        return out

    # крест: явный (пары, из движка 2h) либо PRIMARY — журнал MACross_2h §20.4
    sp, lp, kind = cross if cross is not None else _primary()
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    ma_s = _ma(c, sp, kind)
    ma_l = _ma(c, lp, kind)
    a = _atr(df)
    rng = (h - l).replace(0, np.nan)

    # ── A. Положение цены относительно средних (6) ──────────────────────────
    _emit(out, "px_vs_short", c - ma_s, a, -8.0, 8.0)
    _emit(out, "px_vs_long", c - ma_l, a, -10.0, 10.0)
    _emit(out, "px_vs_short_pct", c - ma_s, c, -0.25, 0.25)
    _emit(out, "px_vs_long_pct", c - ma_l, c, -0.35, 0.35)
    # доля диапазона свечи выше средней — насколько «уверенно» бар стоит над средней
    _emit_bounded(out, "bar_above_short", ((h - ma_s) / rng).clip(0.0, 1.0), 0.5)
    _emit_bounded(out, "bar_above_long", ((h - ma_l) / rng).clip(0.0, 1.0), 0.5)

    # ── B. Взаимное расстояние средних и его динамика (13) ──────────────────
    dist = ma_s - ma_l                      # сырая размерная величина
    _emit(out, "dist", dist, a, -8.0, 8.0)
    _emit(out, "dist_pct", dist, ma_l, -0.30, 0.30)
    _emit(out, "dist_abs", dist.abs(), a, 0.0, 8.0)
    for lag in (1, 2, 3, 5):
        _emit(out, f"dist_lag{lag}", dist.shift(lag), a, -8.0, 8.0)
    # скорость и ускорение сближения/расхождения — «горизонтальный» крест против уверенного
    _emit(out, "dist_vel", dist.diff(), a, -3.0, 3.0)
    _emit(out, "dist_acc", dist.diff().diff(), a, -3.0, 3.0)
    _emit(out, "dist_std_20", dist.rolling(_w(20)).std(), a, 0.0, 5.0)
    _emit(out, "dist_min_20", dist.rolling(_w(20)).min(), a, -8.0, 8.0)
    _emit(out, "dist_max_20", dist.rolling(_w(20)).max(), a, -8.0, 8.0)
    dz = (dist - dist.rolling(_w(50)).mean()) / dist.rolling(_w(50)).std().replace(0, np.nan)
    _emit_bounded(out, "dist_z_50", dz.clip(-4.0, 4.0))
    _emit_bounded(out, "dist_pct_rank_200",
                  dist.abs().rolling(_w(200), min_periods=_w(100)).rank(pct=True), 0.5)

    # ── C. Наклоны средних (13) ─────────────────────────────────────────────
    for n in (1, 3, 5, 10):
        _emit(out, f"slope_short_{n}", (ma_s - ma_s.shift(n)) / n, a, -2.0, 2.0)
    for n in (3, 5, 10, 20):
        _emit(out, f"slope_long_{n}", (ma_l - ma_l.shift(n)) / n, a, -1.5, 1.5)
    # разность и согласованность наклонов — «расходятся или просто шумят»
    sl_s5 = (ma_s - ma_s.shift(5)) / 5.0
    sl_l5 = (ma_l - ma_l.shift(5)) / 5.0
    _emit(out, "slope_diff_5", sl_s5 - sl_l5, a, -2.0, 2.0)
    _emit_bounded(out, "slope_agree", pd.Series(np.sign(sl_s5) * np.sign(sl_l5), index=c.index))
    _emit_bounded(out, "slope_short_r2_10", _rolling_r2(ma_s, 10), 0.5)
    _emit_bounded(out, "slope_long_r2_20", _rolling_r2(ma_l, 20), 0.5)
    _emit_bounded(out, "slope_short_streak", _sign_streak(sl_s5))

    # ── D. Геометрия события пересечения и свеча сигнала (10) ───────────────
    cd = _cross_dir(df, sp, lp, kind)
    _emit_bounded(out, "signal_dir", cd)                       # +1 лонг / −1 шорт / 0 вне события
    _emit_bounded(out, "state_sign", pd.Series(np.sign(dist.to_numpy()), index=c.index))
    # сила пробоя: скачок расстояния на баре креста в единицах ATR
    _emit(out, "cross_strength", (dist - dist.shift(1)) * cd.abs(), a, -3.0, 3.0)
    # насколько близко средние подошли до креста (почти-касание = слабое событие)
    _emit(out, "approach_gap", dist.shift(1).abs(), a, 0.0, 5.0)
    _emit(out, "body", c - o, a, -5.0, 5.0)
    _emit(out, "bar_range", h - l, a, 0.0, 8.0)
    _emit_bounded(out, "body_to_range", ((c - o).abs() / rng).clip(0.0, 1.0), 0.5)
    _emit_bounded(out, "close_pos_in_bar", ((c - l) / rng).clip(0.0, 1.0), 0.5)
    _emit(out, "upper_wick", h - np.maximum(o, c), a, 0.0, 5.0)
    _emit(out, "lower_wick", np.minimum(o, c) - l, a, 0.0, 5.0)

    # ── E. История пересечений и режим «пилы» (8) ───────────────────────────
    is_cross = cd != 0
    grp = is_cross.cumsum()
    bars_since = pd.Series(is_cross.groupby(grp).cumcount().to_numpy(dtype=float), index=c.index)
    bars_since = bars_since.where(grp > 0)                     # до первого креста — неизвестно
    _emit_bounded(out, "bars_since_cross", np.log1p(bars_since).clip(0.0, 6.0) / 6.0, 0.5)
    # длительность ПРЕДЫДУЩЕГО состояния (сколько держалось до последнего креста)
    # ⚠️ длину ТЕКУЩЕГО состояния брать нельзя — она известна только когда оно закончится
    # (утечка будущего; поймана lookahead-тестом «усечение будущего не меняет прошлое»)
    prev_len = pd.Series(grp.map(is_cross.groupby(grp).size().shift(1)).to_numpy(dtype=float),
                         index=c.index)
    _emit_bounded(out, "prev_state_len", np.log1p(prev_len).clip(0.0, 6.0) / 6.0, 0.5)
    # текущее состояние относительно предыдущего: >1 = держится дольше прошлого (тренд)
    _emit_bounded(out, "run_len_share",
                  (bars_since / prev_len.replace(0, np.nan)).clip(0.0, 2.0) / 2.0, 0.5)
    # частота крестов = прокси боковика/пилы
    _emit_bounded(out, "n_cross_50", (is_cross.rolling(_w(50)).sum() / 5.0).clip(0.0, 1.0), 0.0)
    _emit_bounded(out, "n_cross_100", (is_cross.rolling(_w(100)).sum() / 8.0).clip(0.0, 1.0), 0.0)
    # максимальное расхождение, достигнутое с последнего креста
    _emit(out, "max_div_since_cross",
          (dist.abs() / a).groupby(grp).cummax() * a, a, 0.0, 8.0)
    _emit_bounded(out, "prev_cross_dir", cd.replace(0.0, np.nan).ffill().shift(1), 0.0)
    _emit_bounded(out, "efficiency_20", _efficiency_ratio(c, _w(20)), 0.5)

    return out
