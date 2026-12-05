"""
Группа `ma_geometry_ext` — расширение геометрии средних (верхняя ступень лестницы сложности).

Назначение: дать матрице M3a контрольную ступень «перегруженный набор», **не выходя за пределы
логики самого сетапа**. Все признаки здесь производны от того же семейства скользящих средних:
лента средних, кривизна, регрессия расстояния, кресты цены со средними, нормировки расхождения.

⛔ Сознательно НЕ содержит: время/сессии, ордерфлоу, фандинг, открытый интерес, внешние
источники, кросс-рыночные признаки. Цель исследования — проверить, что модель обучается
на простом сетапе и ЕГО собственной логике; посторонние семейства признаков размывают ответ.

Режим нормировки и обёртки — общие с `ma_geometry` (переменная `MA_GEOM_NORM`).
Lookahead: только текущий и прошлые бары.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from signals._ma_cross_core import (  # noqa: E402
    atr as _atr,
    moving_average as _ma,
    primary_params as _primary,
)

from fl_ma_geometry import _emit, _emit_bounded, _rolling_r2  # noqa: E402

GROUP = "ma_geometry_ext"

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


def _bars_since_sign_change(s: pd.Series, cap: float = 6.0) -> pd.Series:
    """log1p числа баров с последней смены знака ряда, нормировано на cap."""
    sg = np.sign(s.fillna(0.0))
    grp = (sg != sg.shift(1)).cumsum()
    bars = sg.groupby(grp).cumcount().astype(float)
    return (np.log1p(bars).clip(0.0, cap) / cap)


def build(df: pd.DataFrame, cross: tuple[int, int, str] | None = None) -> pd.DataFrame:
    """Расширенные признаки семейства скользящих средних."""
    out = pd.DataFrame(index=df.index)
    if df.empty:
        return out

    # крест: явный (пары, из движка 2h) либо PRIMARY — журнал MACross_2h §20.4
    sp, lp, kind = cross if cross is not None else _primary()
    c = df["close"]
    a = _atr(df)
    ma_s, ma_l = _ma(c, sp, kind), _ma(c, lp, kind)
    mid_p = max(2, int(round(np.sqrt(sp * lp))))          # промежуточная средняя ленты
    ma_m = _ma(c, mid_p, kind)
    ma_xl = _ma(c, lp * 2, kind)                          # старшая средняя (двойной период)
    dist = ma_s - ma_l

    # ── A. Лента средних (6) ────────────────────────────────────────────────
    ribbon = pd.concat([_ma(c, p, kind) for p in (sp, mid_p, lp, lp * 2)], axis=1)
    _emit(out, "ribbon_width", ribbon.max(axis=1) - ribbon.min(axis=1), a, 0.0, 12.0)
    # доля пар средних, стоящих в «правильном» порядке (веер выстроен)
    cols = [ribbon.iloc[:, i] for i in range(ribbon.shape[1])]
    pairs = [(np.sign(cols[i] - cols[j])) for i in range(len(cols)) for j in range(i + 1, len(cols))]
    order = pd.concat(pairs, axis=1)
    _emit_bounded(out, "ribbon_order", order.mean(axis=1), 0.0)
    _emit(out, "px_vs_mid", c - ma_m, a, -8.0, 8.0)
    _emit(out, "px_vs_xlong", c - ma_xl, a, -12.0, 12.0)
    _emit(out, "short_vs_mid", ma_s - ma_m, a, -6.0, 6.0)
    _emit(out, "mid_vs_long", ma_m - ma_l, a, -6.0, 6.0)

    # ── B. Кривизна и стабильность наклонов (4) ─────────────────────────────
    _emit(out, "curv_short_5", (ma_s - ma_s.shift(5)).diff(5) / 25.0, a, -1.0, 1.0)
    _emit(out, "curv_long_10", (ma_l - ma_l.shift(10)).diff(10) / 100.0, a, -0.5, 0.5)
    _emit(out, "dist_curv_10", dist.diff().diff(10), a, -3.0, 3.0)
    slope_s = (ma_s - ma_s.shift(3)) / 3.0
    _emit(out, "slope_short_std_20", slope_s.rolling(_w(20)).std(), a, 0.0, 3.0)

    # ── C. Регрессия расстояния и оценка момента следующего креста (3) ──────
    _emit(out, "dist_reg_slope_10", (dist - dist.shift(10)) / 10.0, a, -2.0, 2.0)
    _emit_bounded(out, "dist_reg_r2_10", _rolling_r2(dist, 10), 0.5)
    # сколько баров до пересечения при текущей скорости сближения (отрицательная = расходятся)
    vel = dist.diff().replace(0, np.nan)
    eta = (-dist / vel).clip(-50.0, 50.0)
    _emit_bounded(out, "bars_to_cross_est", eta / 50.0, 0.0)

    # ── D. Взаимодействие цены со средними (4) ──────────────────────────────
    _emit_bounded(out, "bars_since_px_cross_short", _bars_since_sign_change(c - ma_s), 0.5)
    _emit_bounded(out, "bars_since_px_cross_long", _bars_since_sign_change(c - ma_l), 0.5)
    _emit_bounded(out, "px_above_short_frac_20", (c > ma_s).rolling(_w(20)).mean(), 0.5)
    _emit_bounded(out, "px_above_long_frac_50", (c > ma_l).rolling(_w(50)).mean(), 0.5)

    # ── E. Нормировки расхождения (5) ───────────────────────────────────────
    # «ожидаемое» расхождение растёт как корень из разницы периодов — сравниваем факт с ним
    expected = a * np.sqrt(max(lp - sp, 1))
    _emit_bounded(out, "dist_vs_expected", (dist.abs() / expected).clip(0.0, 3.0) / 3.0, 0.0)
    _emit_bounded(out, "atr_vs_dist", (a / (dist.abs() + a * 0.01)).clip(0.0, 10.0) / 10.0, 0.5)
    std50 = c.rolling(_w(50)).std().replace(0, np.nan)
    _emit_bounded(out, "ma_long_env_pos", ((c - ma_l) / (2.0 * std50)).clip(-2.0, 2.0) / 2.0, 0.0)
    _emit(out, "xlong_slope_20", (ma_xl - ma_xl.shift(20)) / 20.0, a, -1.0, 1.0)
    _emit_bounded(out, "slope_rank_short_100",
                  slope_s.rolling(_w(100), min_periods=_w(50)).rank(pct=True), 0.5)

    return out
