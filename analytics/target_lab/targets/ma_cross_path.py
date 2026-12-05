"""
T45 — Путь цены после пересечения средних: устойчивость режима и эффективность хода (17.09.2026, правило #47).

Порт 1:1 `MACrossFreqAI_2h/_4h._build_label` для `macross.target` = `regime_persist` и `fwd_eff` (группа T1
журнала MACross 4h §3.16; итоги Ч2 §1.1). Существующие `regime_persistence` (только EMA, все бары, другое
окно) и `forward_efficiency` (относительный путь) с этими метками НЕ совпадают.

  regime_persist — доля баров i+1 … i+H, где знак spread(MA_short − MA_long) креста равен направлению креста d;
  fwd_eff        — |close[i+H] − close[i]| / Σ|Δclose| по close[i … i+H] (абсолютный путь; путь 0 → 0.0).
Метка только на барах креста (вне креста 0.0, #24); вход/ATR проверяются как в движке (ATR ≤ 0 или нет
open[i+1] → NaN); хвост H+1 баров → NaN. Крест — short/long/kind (по умолчанию PRIMARY).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/dev/trade")
from analytics.signals._ma_cross_core import atr as _atr, cross_dir, primary_params, spread  # noqa: E402

TARGET_TYPE = "regression"
HORIZON_TYPE = "path"


def compute(
    df: pd.DataFrame,
    horizon: int = 24,
    mode: str = "regime_persist",
    short: int | None = None,
    long: int | None = None,
    kind: str | None = None,
) -> pd.Series:
    """Устойчивость режима креста / эффективность хода после креста (см. шапку)."""
    if mode not in ("regime_persist", "fwd_eff"):
        raise ValueError(f"ma_cross_path: неизвестный mode {mode!r}")
    n = len(df)
    _sp, _lp, _kd = primary_params()
    sp, lp, kd = int(short or _sp), int(long or _lp), str(kind or _kd)
    op = df["open"].to_numpy(float)
    cl = df["close"].to_numpy(float)
    a = _atr(df).to_numpy(float)
    cd = cross_dir(df, sp, lp, kd).to_numpy(float)
    sprd = np.sign(spread(df, sp, lp, kd).to_numpy(float))

    lab = np.zeros(n, dtype=float)
    for i in range(n - horizon - 1):
        d = cd[i]
        if d == 0.0:
            continue
        if not np.isfinite(a[i]) or a[i] <= 0 or not np.isfinite(op[i + 1]):
            lab[i] = np.nan
            continue
        if mode == "regime_persist":
            lab[i] = float(np.mean(sprd[i + 1: i + 1 + horizon] == d))
        else:
            seg = cl[i: i + 1 + horizon]
            path = np.abs(np.diff(seg)).sum()
            lab[i] = float(abs(seg[-1] - seg[0]) / path) if path > 0 else 0.0
    lab[max(0, n - horizon - 1):] = np.nan
    return pd.Series(lab, index=df.index, name=f"ma_cross_{mode}_h{horizon}")


def reference_feature(df: pd.DataFrame, horizon: int = 24, **kwargs) -> pd.Series:
    """Past-only якорь: эффективность прошлого хода за horizon (Kaufman ER назад)."""
    c = df["close"]
    net = (c - c.shift(horizon)).abs()
    path = c.diff().abs().rolling(horizon).sum()
    return (net / path.replace(0, np.nan)).rename(f"ref_er_past_{horizon}")
