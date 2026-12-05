"""
Таргет T31: Forward CVaR (Expected Shortfall) — глубина ХУДШЕГО хвоста будущего окна,
нормированная на ATR.

Гипотеза (RECOMMENDATIONS_2026-07-06 §3.3): риск-мера будущего пути. atr_ratio предсказывает
СРЕДНЮЮ величину хода (дисперсию); CVaR — именно ХВОСТ: среднюю из худших alpha·H
1-барных доходностей. Хвост ≠ дисперсия (jump-компонента кластеризуется по своим драйверам:
funding-экстремумы, каскады ликвидаций) — вопрос скрина: несёт ли CVaR сверх atr_ratio.

  worst_k = k наименьших r в окне (t+1 .. t+H), k = ceil(alpha·H)
  target = −mean(worst_k) / atr_pct   (безразмерно; >0 всегда; больше = глубже хвост)

БЕЗНАКОВЫЙ (класс vol/риск): применение — сайзинг (штраф за хвост), ширина стопа,
запрет carry-входа. НЕ источник направления. Ожидание скрина: ANCHOR к atr_pct
(редундант atr_ratio) ИЛИ CANDIDATE, если хвост несёт сверх дисперсии — это и проверяем.

⚠️ regression. Lookahead только через сдвиг окна вперёд (sliding-window по будущим r).

reference_feature — CVaR ПРОШЛОГО окна / ATR (тривиальный якорь кластеризации хвостов).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def _atr_pct(df: pd.DataFrame, period: int) -> pd.Series:
    """ATR(period)/close — текущая волатильность в долях цены (past-only)."""
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return (tr.rolling(period).mean() / c).where(lambda x: x > 1e-8, np.nan)


def _cvar_windows(r: np.ndarray, horizon: int, alpha: float) -> np.ndarray:
    """−mean(k худших r) по каждому окну длины horizon; значение в позиции НАЧАЛА окна.

    Для past-варианта результат сдвигается вызывающей стороной.
    """
    N = r.shape[0]
    out = np.full(N, np.nan)
    if N < horizon:
        return out
    k = max(1, math.ceil(alpha * horizon))
    w = np.lib.stride_tricks.sliding_window_view(r, horizon)      # (N−H+1, H)
    part = np.partition(w, k - 1, axis=1)[:, :k]                   # k наименьших
    vals = -part.mean(axis=1)
    # окна с NaN внутри (лидирующий pct_change) — не метим
    vals[np.isnan(w).any(axis=1)] = np.nan
    out[: N - horizon + 1] = vals
    return out


def compute(
    df: pd.DataFrame,
    horizon: int = 24,
    alpha: float = 0.2,
    atr_period: int = 14,
    clip: float = 10.0,
) -> pd.Series:
    """target[t] = CVaR_alpha будущих r (t+1 .. t+H) / atr_pct, clip [0, clip]."""
    r = df["close"].pct_change().to_numpy(dtype=float)
    cvar = np.roll(_cvar_windows(r, horizon, alpha), -1)           # окно начинается в t+1
    cvar[-(horizon + 1):] = np.nan
    out = pd.Series(cvar, index=df.index) / _atr_pct(df, atr_period)
    return out.clip(0.0, clip).rename(f"fwd_cvar_h{horizon}_a{int(alpha * 100)}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int = 24,
    alpha: float = 0.2,
    atr_period: int = 14,
    clip: float = 10.0,
    **kwargs,
) -> pd.Series:
    """Past-only зеркало: CVaR ПРОШЛОГО окна (t−H+1 .. t) / atr_pct."""
    r = df["close"].pct_change().to_numpy(dtype=float)
    fwd_start = _cvar_windows(r, horizon, alpha)                   # позиция начала окна
    past = np.full_like(fwd_start, np.nan)
    past[horizon - 1:] = fwd_start[: len(fwd_start) - horizon + 1]  # конец окна = t
    out = pd.Series(past, index=df.index) / _atr_pct(df, atr_period)
    return out.clip(0.0, clip).rename(f"past_cvar_h{horizon}_a{int(alpha * 100)}")
