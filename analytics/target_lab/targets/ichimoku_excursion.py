"""
T44 — Экскурсии сетапа Ишимоку в R: MAE-голова (вето) и MFE-голова (17.09.2026, правило #47).

Порт 1:1 `IchimokuFreqAI_4h_ETH._mae_label` / `_mfe_label` и `IchimokuZEC._mae_label` (ZEC — с барьером метки
`label_sl_atr_mult`, передавать как sl_mult). Это метка MAE-вето линии Ишимоку: гейт входа «предсказанный MAE <
mae_veto_max» (ETH Этапы 10–16, ZEC Z-5…Z-14 — рабочая точка 1.06, SOL Э8).

  вход    = close[t]; R = sl_mult × ATR14[t]; окно = high/low[t+1 … t+horizon]
  сторона = Ишимоку-гейт на паттерн-барах, иначе знак EMA20.diff(3) — метка определена на ВСЕХ барах (#24)
  mae     = max(0, вход − min(low)) / R  (лонг; шорт зеркально). 0 — сразу в нашу сторону, 1 — ровно до стопа,
            > 1 — стоп был бы пробит.
  mfe     = max(0, max(high) − вход) / R (лонг; шорт зеркально); потолок `mfe_margin_rr`: min(mfe, tp/sl + margin).
Клипа нет (в отличие от `excursion_atr`, у которого клип 6 ATR и фиксированная сторона).
ATR14 ≤ 0 → NaN; хвост horizon баров → NaN. Гейт/сторона — общие с `ichimoku_meta_outcome` (side_mode, relax).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/dev/trade")
from analytics.target_lab.targets.ichimoku_meta_outcome import (  # noqa: E402
    ATR_PERIOD, atr14, ema_dir, gates,
)

TARGET_TYPE = "regression"
HORIZON_TYPE = "path"


def compute(
    df: pd.DataFrame,
    horizon: int = 12,
    sl_mult: float = 1.5,
    mode: str = "mae",
    tp_mult: float = 3.0,
    mfe_margin_rr: float | None = None,
    side_mode: str = "both",
    relax: str = "none",
) -> pd.Series:
    """MAE / MFE сетапа Ишимоку в R (см. шапку)."""
    if mode not in ("mae", "mfe"):
        raise ValueError(f"ichimoku_excursion: неизвестный mode {mode!r}")
    n = len(df)
    close = df["close"].to_numpy(float)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    atr = atr14(df)
    gl, gs = gates(df, relax=relax, side_mode=side_mode)
    edir = ema_dir(df)
    cap = (tp_mult / sl_mult + mfe_margin_rr) if (mode == "mfe" and mfe_margin_rr is not None) else None

    lab = np.zeros(n, dtype=float)
    for t in range(n - horizon):
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            lab[t] = np.nan
            continue
        is_long = gl[t] if (gl[t] or gs[t]) else (edir[t] > 0)
        entry, risk = close[t], sl_mult * a
        if mode == "mae":
            adverse = (entry - low[t + 1: t + horizon + 1].min()) if is_long \
                else (high[t + 1: t + horizon + 1].max() - entry)
            lab[t] = max(0.0, adverse) / risk
        else:
            fav = (high[t + 1: t + horizon + 1].max() - entry) if is_long \
                else (entry - low[t + 1: t + horizon + 1].min())
            fr = max(0.0, fav) / risk
            lab[t] = fr if cap is None else min(fr, cap)
    lab[max(0, n - horizon):] = np.nan
    return pd.Series(lab, index=df.index, name=f"ichi_{mode}_r_h{horizon}")


def reference_feature(df: pd.DataFrame, horizon: int = 12, **kwargs) -> pd.Series:
    """Past-only якорь: реализованная волатильность за horizon ÷ ATR14 (MAE тянется за волой — ANCHOR-тест)."""
    atr = pd.Series(atr14(df), index=df.index)
    ret = df["close"].pct_change()
    rv = ret.rolling(horizon).std() * np.sqrt(horizon) * df["close"]
    return (rv / atr.replace(0, np.nan)).clip(0, 10).rename(f"ref_rv_atr{ATR_PERIOD}")
