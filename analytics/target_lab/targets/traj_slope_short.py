"""
Таргет T24: Trajectory Slope SHORT — наклон траектории на КОРОТКИХ точках [1,2,3,5].

Гипотеза (ETH_Solo, 2026-07): traj_slope тестировался ТОЛЬКО на длинных точках
([12,24,36,48] в T21 ARCHIVE и [8,16,24] в traj_short) — короткий горизонт 1–5h
не проверялся НИ РАЗУ. При этом короткая момент-автокорреляция на ETH жива:
impulse [1–5] — лучший single-factor v19, roc_4 DA 0.55–0.57, C1-momentum DA 0.66 (H=8).
Наклон по 4 коротким точкам (взвешенная «площадь пути») штрафует ранний MAE
(в отличие от endpoint) и живёт в зоне живого momentum.

  rets[p] = (close[t+p]/close[t] − 1) / ATR%   для p ∈ points
  target  = OLS-наклон rets по p (формула через центрированные точки, как в движке DT)

⚠️ regression. Lookahead только через shift(-p). Формула наклона идентична
_named_target('traj_slope') движка PPRFreqAI_1h_ATR_DT (порт при переносе — тривиален).
"""
import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"

DEFAULT_POINTS = [1, 2, 3, 5]


def compute(
    df: pd.DataFrame,
    points: list[int] | None = None,
    atr_period: int = 14,
    clip: float = 24.0,
) -> pd.Series:
    """OLS-наклон ATR-нормированных returns по точкам points (по умолчанию [1,2,3,5])."""
    pts = points or DEFAULT_POINTS
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr_pct = (tr.rolling(atr_period).mean() / c).where(lambda x: x > 1e-8, np.nan)

    rets = {p: ((c.shift(-p) / c - 1.0) / atr_pct).clip(-clip, clip) for p in pts}
    hh = np.array(pts, dtype=float)
    hc = hh - hh.mean()
    slope = sum(hc[i] * rets[pts[i]] for i in range(len(pts))) / float((hc ** 2).sum())
    return slope.rename(f"traj_slope_short_{'-'.join(map(str, pts))}")


def reference_feature(
    df: pd.DataFrame,
    points: list[int] | None = None,
    atr_period: int = 14,
    **kwargs,
) -> pd.Series:
    """
    Past-only зеркало: тот же наклон по ПРОШЛЫМ точкам (shift(+p)).
    reference ≈ модель → короткая геометрия/автокорреляция momentum, не эдж.
    """
    pts = points or DEFAULT_POINTS
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr_pct = (tr.rolling(atr_period).mean() / c).where(lambda x: x > 1e-8, np.nan)
    rets = {p: ((c / c.shift(p) - 1.0) / atr_pct) for p in pts}
    hh = np.array(pts, dtype=float)
    hc = hh - hh.mean()
    slope = sum(hc[i] * rets[pts[i]] for i in range(len(pts))) / float((hc ** 2).sum())
    return slope.replace([np.inf, -np.inf], np.nan).rename("past_traj_slope_short")
