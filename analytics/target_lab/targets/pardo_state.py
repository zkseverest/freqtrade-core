"""
Таргет `pardo_state`: состояние рынка на БУДУЩЕМ окне по двум осям Пардо — направленность и амплитуда.

Мотив (MACross-2H §27.19, 14.09.2026): убыток линии крестов сосредоточен в окнах «боковик» (ER будущего
окна ниже медианы) — тейк 6 ATR в узком окне недостижим по построению. Вместо ручных порогов состояния
(§27.17) — состояние как цель для дерева/леса; оси разделены, потому что персистентность у них разная
(амплитуда наследуется, ρ +0.1…+0.37; направленность — нет, ρ ≤ 0).

Режимы (`mode`):
  "er"      — efficiency ratio будущего окна |close[t+H] − close[t]| / Σ|Δclose| на t+1..t+H  ∈ [0, 1]
              (низкое = боковик/пила, высокое = направленный ход);
  "range"   — амплитуда: (max High − min Low на t+1..t+H) / ATR14[t]  (низкое = штиль);
  "chop"    — choppiness будущего окна 100·log10(Σ TR / диапазон) / log10(H) (как T33 future_chop);
  "class_s" — класс «боковик»: 1, если ER будущего окна < `er_thr` (дефолт 0.15 ≈ медиана ZEC 2h H=36
              за 2021–2026; порог задаётся явно, чтобы метка не зависела от выборки).

reference_feature — тот же показатель по ПРОШЛОМУ окну (t−H+1..t): персистентность оси = IC прошлое→будущее.
Lookahead только в compute() (окна строго вперёд от t). Последние H баров невалидны (NaN).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def _atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """ATR по Уайлдеру (RMA) — как `analytics/signals/_ma_cross_core.atr` и движок MACross."""
    prev = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def _window(df: pd.DataFrame, horizon: int, forward: bool, atr_len: int) -> dict[str, pd.Series]:
    """ER, диапазон/ATR и choppiness окна длиной horizon: вперёд (t+1..t+H) или назад (t−H+1..t)."""
    c, h, l = df["close"], df["high"], df["low"]
    dc = c.diff().abs()
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = _atr(df, atr_len)
    if forward:
        net = (c.shift(-horizon) - c).abs()
        path = dc.rolling(horizon).sum().shift(-horizon)
        hh = h.rolling(horizon).max().shift(-horizon)
        ll = l.rolling(horizon).min().shift(-horizon)
        trs = tr.rolling(horizon).sum().shift(-horizon)
        ref_atr = atr
    else:
        net = (c - c.shift(horizon)).abs()
        path = dc.rolling(horizon).sum()
        hh = h.rolling(horizon).max()
        ll = l.rolling(horizon).min()
        trs = tr.rolling(horizon).sum()
        ref_atr = atr.shift(horizon)          # ATR на начале прошлого окна
    rng = (hh - ll)
    er = (net / path.where(path > 0)).clip(0.0, 1.0)
    rng_atr = rng / ref_atr.where(ref_atr > 0)
    chop = 100.0 * np.log10(trs / rng.where(rng > 0)) / np.log10(horizon)
    return {"er": er, "range": rng_atr, "chop": chop}


def compute(df: pd.DataFrame, horizon: int = 36, mode: str = "er", atr_len: int = 14,
            er_thr: float = 0.15, **kwargs) -> pd.Series:
    """Состояние будущего окна t+1..t+horizon в выбранном режиме; последние horizon баров — NaN."""
    w = _window(df, horizon, forward=True, atr_len=atr_len)
    if mode == "class_s":
        s = (w["er"] < er_thr).astype(float).where(w["er"].notna())
    elif mode in w:
        s = w[mode]
    else:
        raise ValueError(f"pardo_state: mode {mode!r} не из er | range | chop | class_s")
    s = s.copy()
    s.iloc[-horizon:] = np.nan
    return s.rename(f"pardo_{mode}_h{horizon}")


def reference_feature(df: pd.DataFrame, horizon: int = 36, mode: str = "er", atr_len: int = 14,
                      er_thr: float = 0.15, **kwargs) -> pd.Series:
    """Тот же показатель по ПРОШЛОМУ окну (только закрытые бары ≤ t) — персистентность оси."""
    w = _window(df, horizon, forward=False, atr_len=atr_len)
    key = "er" if mode == "class_s" else mode
    return w[key].rename(f"past_{key}_h{horizon}")
