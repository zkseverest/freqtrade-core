"""
T42 — Качество хода после пересечения: MFE − λ·MAE (в единицах ATR).

Отвечает на вопрос, который не задают ни T40 (исход при фиксированных барьерах), ни T41
(исход при выходе по обратному кресту): насколько «удобным» был ход сам по себе —
дал ли он запас в свою сторону раньше, чем сходил против.

  MFE = максимальная благоприятная экскурсия за horizon баров ÷ ATR14 входа  (≥ 0)
  MAE = максимальная неблагоприятная экскурсия за horizon баров ÷ ATR14 входа (≥ 0)
  метка = MFE − λ·MAE − издержки

λ задаёт цену риска: λ=0.5 — «лишь бы дошло», λ=1.0 — симметрично, λ=2.0 — штраф за
болтанку против позиции. Разные λ сравниваются в матрице M2 как отдельные варианты.

Практическая ценность: метка напрямую информирует выбор стопа и тейка — если модель
предсказывает MAE, стоп можно ставить по предсказанию, а не по константе.

Вне баров пересечения метка = 0.0 (запрет #24). Хвост без окна → NaN.
Lookahead: только shift(-N) внутри горизонта.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/dev/trade")
from analytics.signals._ma_cross_core import atr as _atr, cross_dir, primary_params  # noqa: E402

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(
    df: pd.DataFrame,
    horizon: int = 24,
    lam: float = 1.0,
    mode: str = "quality",
    cost_frac: float = 0.0012,
    clip: float = 8.0,
    short: int | None = None,
    long: int | None = None,
    kind: str | None = None,
) -> pd.Series:
    """
    mode: 'quality' = MFE − λ·MAE − costs | 'mfe' | 'mae' (отдельные головы для дабл-таргета).

    short/long/kind — крест метки; по умолчанию PRIMARY. Задавать, если маска отбора считается
    по другому кресту (иначе метка и маска разъезжаются).
    """
    n = len(df)
    if n == 0:
        return pd.Series(dtype=float, index=df.index, name="ma_cross_quality")

    _sp, _lp, _kd = primary_params()
    sp, lp, kind = int(short or _sp), int(long or _lp), str(kind or _kd)
    op = df["open"].to_numpy(float)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    a = _atr(df).to_numpy(float)
    cdir = cross_dir(df, sp, lp, kind).to_numpy(float)

    lab = np.zeros(n, dtype=float)
    for t in range(n - horizon - 1):
        d = cdir[t]
        if d == 0.0:
            continue
        atr_t = a[t]
        entry = op[t + 1]
        if not np.isfinite(atr_t) or atr_t <= 0 or not np.isfinite(entry):
            lab[t] = np.nan
            continue
        hi = high[t + 1: t + 1 + horizon].max()
        lo = low[t + 1: t + 1 + horizon].min()
        if d > 0:
            mfe, mae = (hi - entry) / atr_t, (entry - lo) / atr_t
        else:
            mfe, mae = (entry - lo) / atr_t, (hi - entry) / atr_t
        mfe, mae = max(mfe, 0.0), max(mae, 0.0)
        cost_atr = cost_frac * entry / atr_t
        if mode == "mfe":
            lab[t] = mfe
        elif mode == "mae":
            lab[t] = mae
        else:
            lab[t] = mfe - lam * mae - cost_atr
    lab[max(0, n - horizon - 1):] = np.nan
    return pd.Series(lab, index=df.index, name=f"ma_cross_{mode}_h{horizon}").clip(-clip, clip)


def reference_feature(df: pd.DataFrame, horizon: int = 24, **kwargs) -> pd.Series:
    """
    Past-only якорь: реализованная волатильность ÷ ATR (амплитудный якорь).

    MFE/MAE — величинные метки, они по природе коррелируют с волатильностью. Если модель
    не бьёт этот якорь, она предсказывает не «качество креста», а просто уровень волы —
    класс ANCHOR в терминах screen_v2, торгового смысла для фильтра нет.
    """
    ret = df["close"].pct_change()
    rv = ret.rolling(horizon).std() * np.sqrt(horizon) * df["close"]
    return (rv / _atr(df)).clip(0, 10).rename("ref_realized_vol_atr")
