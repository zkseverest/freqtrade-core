"""
Таргет T21: Price Trajectory 12-24-36-48 — форма траектории цены на равномерных
длинных горизонтах (12/24/36/48 баров).

Гипотеза: одиночные горизонты на 1h возвращаются к среднему (T09 multi_trajectory —
ARCHIVE на 1/3/6/12/24). Но РАВНОМЕРНАЯ ДЛИННАЯ траектория может нести трендовый сигнал:
если 4 будущие точки монотонно идут в одну сторону — устойчивый ход, а не шум.

normalize=False — сырой % return, фикс. clip (как multi_trajectory T09).
normalize=True  — return нормирован на ATR%/close (как signed_abs_return/ema_distance_atr):
                  безразмерно, сопоставимо МЕЖДУ парами и МЕЖДУ ТФ. Влияет на ранговый IC.

Варианты (mode): h12/h24/h36/h48 — будущий return к точке; slope — наклон регрессии через
4 точки; mono — r48 × доля точек с тем же знаком (согласованность пути).

reference_feature — строго past-only (тот же mode/нормировка на прошлых данных).
⚠️ regression. Lookahead только в compute() через shift(-N). HTF-данных нет.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"

POINTS = [12, 24, 36, 48]


def _atr_pct(df: pd.DataFrame, period: int = 14, method: str = "sma") -> pd.Series:
    """ATR(period)/close — текущая волатильность в долях цены (past-only).

    method="sma" (дефолт) — среднее True Range; "wilder" — ATR Уайлдера pandas_ta/TA-Lib, как
    `ta.ATR` в движках Ишимоку (17.09.2026, правило #47)."""
    h, l, c = df["high"], df["low"], df["close"]
    if method == "wilder":
        import pandas_ta as ta
        a = ta.atr(h, l, c, length=period)
    else:
        tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
        a = tr.rolling(period).mean()
    return (a / c).where(lambda x: x > 1e-8, np.nan)


def _returns(df: pd.DataFrame, points: list[int], clip: float, normalize: bool, past: bool,
             atr_method: str = "sma", clip_atr: float | None = None, atr_period: int = 14) -> dict[int, pd.Series]:
    """% return к каждой точке. past=False → будущее (shift(-h)); past=True → прошлое (shift(h))."""
    close = df["close"]
    denom = _atr_pct(df, atr_period, atr_method) if normalize else None
    out = {}
    for h in points:
        r = (close.shift(-h) / close - 1.0) if not past else (close / close.shift(h) - 1.0)
        if normalize:
            r = r / denom  # return в единицах ATR — безразмерно, сопоставимо между ТФ/парами
            lim = clip_atr if clip_atr is not None else clip * 100
            r = r.clip(-lim, lim)  # outlier-guard в ATR-единицах (движки Ишимоку: traj_clip = 8)
        else:
            r = r.clip(-clip, clip)
        out[h] = r
    return out


def _resolve_points(points, horizon: int) -> list[int]:
    """points: список | None (POINTS) | "quarters" — [N/4, N/2, 3N/4, N] с округлением Python, как
    дефолт `trend_slope` движков Ишимоку (`traj_points` не задан)."""
    if points == "quarters":
        return sorted({max(1, round(horizon * f)) for f in (0.25, 0.5, 0.75, 1.0)})
    return list(points) if points is not None else POINTS


def _slope(rets: dict[int, pd.Series], points: list[int]) -> pd.Series:
    h = np.array(points, dtype=float)
    hc = h - h.mean()
    denom = float((hc**2).sum())
    num = sum(hc[i] * rets[points[i]] for i in range(len(points)))
    return num / denom


def _build(df: pd.DataFrame, mode: str, clip: float, normalize: bool, past: bool,
           points: list[int] | None = None, atr_method: str = "sma", clip_atr: float | None = None,
           atr_period: int = 14) -> pd.Series:
    pts = points if points is not None else POINTS  # короткий горизонт под тайм-экзит: [8,16,24]
    rets = _returns(df, pts, clip, normalize, past, atr_method, clip_atr, atr_period)
    if mode.startswith("h"):
        return rets[int(mode[1:])]
    if mode == "slope":
        return _slope(rets, pts)
    if mode == "mono":
        r_last = rets[pts[-1]]  # return к последней точке горизонта (не хардкод 48)
        same = sum((np.sign(rets[h]) == np.sign(r_last)).astype(float) for h in pts) / len(pts)
        return r_last * same
    raise ValueError(f"unknown mode={mode!r}")


def compute(df: pd.DataFrame, horizon: int = 48, mode: str = "slope",
            clip: float = 0.20, normalize: bool = False, points=None,
            atr_method: str = "sma", clip_atr: float | None = None, atr_period: int = 14) -> pd.Series:
    """Траектория цены. Порт `&-trend_slope` движков Ишимоку (17.09.2026, правило #47):
    mode="slope", normalize=True, atr_method="wilder", clip_atr=traj_clip (8.0), points="quarters"
    (или traj_points), horizon=dt_params.horizon, atr_period=dt_params.atr_period."""
    pts = _resolve_points(points, horizon)
    out = _build(df, mode, clip, normalize, past=False, points=pts, atr_method=atr_method,
                 clip_atr=clip_atr, atr_period=atr_period).copy()
    out.iloc[-max(pts):] = np.nan
    return out.rename(f"trajectory_{mode}{'_norm' if normalize else ''}")


def reference_feature(df: pd.DataFrame, horizon: int = 48, mode: str = "slope",
                      clip: float = 0.20, normalize: bool = False, points=None,
                      atr_method: str = "sma", clip_atr: float | None = None, atr_period: int = 14,
                      **kwargs) -> pd.Series:
    pts = _resolve_points(points, horizon)
    return _build(df, mode, clip, normalize, past=True, points=pts, atr_method=atr_method,
                  clip_atr=clip_atr, atr_period=atr_period).rename(
        f"past_trajectory_{mode}{'_norm' if normalize else ''}")
