"""
ZigZag с порогом разворота в единицах ATR. Только ПОДТВЕРЖДЁННЫЕ пивоты:
пивот фиксируется на баре conf_idx, когда цена ушла от экстремума на ≥ thr×ATR(t−1).
До conf_idx пивот неизвестен — использовать его раньше = lookahead.
"""
import numpy as np
import pandas as pd


def zigzag_atr(df: pd.DataFrame, thr: float, source: str = "hl", atr_col: str = "atr") -> pd.DataFrame:
    """
    Возвращает DataFrame пивотов: idx (бар экстремума), price, kind (+1 high / −1 low), conf_idx (бар подтверждения).
    source: 'hl' — экстремумы по high/low; 'close' — по закрытиям (вариант NeoWave, устойчив к теням).
    """
    if source == "close":
        hi = df["close"].to_numpy(float)
        lo = hi
    else:
        hi = df["high"].to_numpy(float)
        lo = df["low"].to_numpy(float)
    a = df[atr_col].shift(1).to_numpy(float)  # ATR только по прошлым барам
    n = len(hi)
    piv: list[tuple[int, float, int, int]] = []
    d = 0
    ext_p = np.nan
    ext_i = -1
    hi_i = lo_i = 0
    hi_p, lo_p = hi[0], lo[0]
    for t in range(1, n):
        at = a[t]
        if not np.isfinite(at):
            if hi[t] > hi_p:
                hi_p, hi_i = hi[t], t
            if lo[t] < lo_p:
                lo_p, lo_i = lo[t], t
            continue
        if d == 0:
            if hi[t] > hi_p:
                hi_p, hi_i = hi[t], t
            if lo[t] < lo_p:
                lo_p, lo_i = lo[t], t
            if hi[t] - lo_p >= thr * at and lo_i < t:
                piv.append((lo_i, lo_p, -1, t))
                d, ext_p, ext_i = 1, hi[t], t
            elif hi_p - lo[t] >= thr * at and hi_i < t:
                piv.append((hi_i, hi_p, 1, t))
                d, ext_p, ext_i = -1, lo[t], t
        elif d == 1:
            if hi[t] > ext_p:
                ext_p, ext_i = hi[t], t
            elif ext_p - lo[t] >= thr * at:
                piv.append((ext_i, ext_p, 1, t))
                d, ext_p, ext_i = -1, lo[t], t
        else:
            if lo[t] < ext_p:
                ext_p, ext_i = lo[t], t
            elif hi[t] - ext_p >= thr * at:
                piv.append((ext_i, ext_p, -1, t))
                d, ext_p, ext_i = 1, hi[t], t
    return pd.DataFrame(piv, columns=["idx", "price", "kind", "conf_idx"])
