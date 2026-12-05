"""
Таргет T28: Trend-Scanning (Лопес де Прадо, AFML/ML for Asset Managers) — направление
с АДАПТИВНЫМ горизонтом.

Гипотеза (RECOMMENDATIONS_2026-07-06 §3.2): traj_slope с фиксированными точками [8,16,24]
или [24,36,48] — частный случай с ручным горизонтом. Trend-scanning убирает произвол:
для каждого бара сканируются БУДУЩИЕ окна разной длины, в каждом — линрегрессия
log-цены на время; метка = t-СТАТИСТИКА наклона окна с максимальным |t|.
Горизонт выбирают ДАННЫЕ; шумные окна получают слабую метку (|t| мал) — модель
не учится на мусоре; статзначимые тренды получают сильную.

  для h в horizons: y = log(close[t .. t+h]) ; t_h = beta_h / se(beta_h)
  target[t] = t_{h*},  h* = argmax_h |t_h| ;  clip ±clip

Знаковый continuous (regression). ⚠️ Direction на ETH мёртв в 5 подачах — это 6-я
(«lottery ticket» с адаптивным горизонтом); вердикт строго по screen_v2.

reference_feature — тот же скан по ПРОШЛЫМ окнам (сила уже сложившегося тренда):
если модель ≈ reference → метка = экстраполяция текущего тренда (геометрия), не прогноз.
Lookahead только в compute() (окна строго вперёд от t). HTF-данных нет.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "adaptive"


def _tvals_forward(y: np.ndarray, n: int) -> np.ndarray:
    """t-статистика наклона OLS y~x (x=0..n−1) для каждого БУДУЩЕГО окна длины n.

    Значение кладётся в позицию t = НАЧАЛО окна (окно y[t .. t+n−1]).
    Возвращает массив длины len(y) с NaN в хвосте (где окно не помещается).
    """
    N = y.shape[0]
    out = np.full(N, np.nan)
    if N < n or n < 3:
        return out
    x = np.arange(n, dtype=float)
    xc = x - x.mean()
    sxx = float((xc**2).sum())
    w = np.lib.stride_tricks.sliding_window_view(y, n)          # (N−n+1, n)
    sum_y = w.sum(axis=1)
    sum_y2 = (w**2).sum(axis=1)
    sum_xy_c = w @ xc                                            # Σ(x−x̄)·y
    beta = sum_xy_c / sxx
    syy = sum_y2 - (sum_y**2) / n
    sse = np.maximum(syy - beta**2 * sxx, 0.0)                   # числ. защита
    se = np.sqrt(sse / (n - 2) / sxx)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = beta / se                                            # se→0 ⇒ ±inf → клип снаружи
    out[: N - n + 1] = t
    return out


def _scan(y: np.ndarray, horizons: list[int], past: bool) -> np.ndarray:
    """Скан по горизонтам: t-value окна с максимальным |t| (forward или past-окна)."""
    ys = y[::-1] if past else y  # past-скан = forward-скан на реверсе ряда
    stack = np.vstack([_tvals_forward(ys, h + 1) for h in horizons])  # окно h+1 точек (0..h)
    idx = np.nanargmax(np.where(np.isnan(stack), -np.inf, np.abs(stack)), axis=0)
    best = stack[idx, np.arange(stack.shape[1])]
    best[np.all(np.isnan(stack), axis=0)] = np.nan
    if past:
        best = best[::-1]
        # знак наклона на реверсе времени инвертирован: рост в прошлом = падение на реверсе
        best = -best
    return best


def _horizons(horizon: int, hmin: int, step: int) -> list[int]:
    """Сетка горизонтов сканирования: hmin..horizon с шагом step (horizon = hmax)."""
    hs = list(range(hmin, horizon + 1, step))
    return hs if hs else [horizon]


def compute(
    df: pd.DataFrame,
    horizon: int = 48,
    hmin: int = 8,
    step: int = 8,
    clip: float = 15.0,
) -> pd.Series:
    """target[t] = t-value наклона log-цены лучшего (по |t|) БУДУЩЕГО окна из сетки."""
    y = np.log(df["close"].to_numpy(dtype=float))
    best = _scan(y, _horizons(horizon, hmin, step), past=False)
    out = pd.Series(best, index=df.index).clip(-clip, clip)
    out.iloc[-horizon:] = np.nan  # хвост без полного максимального окна не метим
    return out.rename(f"trend_scan_h{hmin}_{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int = 48,
    hmin: int = 8,
    step: int = 8,
    clip: float = 15.0,
    **kwargs,
) -> pd.Series:
    """Past-only зеркало: t-value лучшего (по |t|) ПРОШЛОГО окна — сила текущего тренда."""
    y = np.log(df["close"].to_numpy(dtype=float))
    best = _scan(y, _horizons(horizon, hmin, step), past=True)
    return (
        pd.Series(best, index=df.index)
        .clip(-clip, clip)
        .rename(f"past_trend_scan_h{hmin}_{horizon}")
    )
