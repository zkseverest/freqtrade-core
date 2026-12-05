"""
Метрики области стоимости Grid (сдвиг POC, ширина области, форма профиля объёма, наклон объёма) — единая точка истины формул для группы Feature Lab `grid_area`
(фабрика Grid_1h4h_P6, решение пользователя 27.10 ≈ 13:10 UTC: «сдвиг POC — как признак в Feature Lab, с паритетом стенд ↔ лаборатория, без обучения»).
Формулы = `p4_table` / `vp_ext` стендов частей 4–6 (`analytics/runs/grid_range/gs_stand.py` … `gd_stand.py`; стенд не правился) — паритет проверяется `gd_c5.py` (|Δ| ≤ 1e-9).
Ядро — `analytics.signals.grid_range` (на ВПС2 = версия `_tf` с ключами atr_n / mean_n, как у стенда); параметры ядра — пресеты опор линии:
  f1a  — 1h-а F1а-фин / F1а-обе: область 100 баров (100 ч), ATR14 1h, средняя SMA20;
  gw8  — 1h-б GW8-фин: область 100 баров, канал 200, лента 40, ATR28, средняя — середина ленты;
  k1   — 2h К1-обе / № 1: область 50 баров (100 ч), ATR14 2h, SMA20;
  b4h  — 4h-б F4б-обе / GW8-обе (+ правило H): область 25 баров (100 ч), канал 50, лента 10, ATR7, середина ленты.
Метрики на баре t (только прошлые / закрытые бары; ATR — ядра, бар t включительно; профиль — по ПРЕДЫДУЩИМ vp_n барам):
  poc_drift      = (POC_t − POC_{t − vp_n}) / ATR_t (со знаком: > 0 — POC выше, чем vp_n баров назад);   poc_drift_abs = |poc_drift|;
  va_w           = (VAH_t − VAL_t) / ATR_t — ширина области стоимости (70 % объёма) в ATR;
  vol_conc       = доля объёма в корзинах POC ± 1 к равномерной доле min(3, nb) / nb;
  vol_edge       = доля объёма области в корзинах её крайних четвертей ширины (< 4 корзин — NaN);
  vol_slope      = объём последней трети окна / объём первой трети (окно vp_n баров, трети — vp_n // 3, бар t не входит).
Корзины профиля — 0.5 ATR от нижнего края канала окна (vp_bin, vp_area — умолчания ядра). Сетка ТФ — регулярная (пропуски → NaN), как у стенда.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

try:
    from analytics.signals import grid_range as gc
    from analytics.signals import mr_core as mc
except ImportError:                                      # Feature Lab из analytics/ (python -m feature_lab.cli) без корня проекта в sys.path
    from signals import grid_range as gc
    from signals import mr_core as mc

PRESETS: Dict[str, Tuple[str, Dict]] = {
    "f1a": ("1h", {"mean_mode": "sma20", "vp_n": 100}),
    "gw8": ("1h", {"mean_mode": "bbmid", "vp_n": 100, "bb_n": 40, "atr_n": 28, "n": 200}),
    "k1": ("2h", {"mean_mode": "sma20", "vp_n": 50}),
    "b4h": ("4h", {"mean_mode": "bbmid", "vp_n": 25, "bb_n": 10, "atr_n": 7, "n": 50}),
}
TF_PRESETS: Dict[str, Tuple[str, ...]] = {"1h": ("f1a", "gw8"), "2h": ("k1",), "4h": ("b4h",)}
METRICS = ("poc_drift", "poc_drift_abs", "va_w", "vol_conc", "vol_slope", "vol_edge")


def kernel_params(preset: str) -> Dict:
    """Полные параметры ядра пресета (умолчания ядра + ключи опоры)."""
    p = dict(gc.DEFAULTS)
    p.update(PRESETS[preset][1])
    return p


def vp_shape(df: pd.DataFrame, hi: pd.Series, lo: pd.Series, atr: pd.Series, n: int, bin_atr: float, area: float) -> Dict[str, np.ndarray]:
    """Профиль объёма по ПРЕДЫДУЩИМ n барам (= `vp_ext` стенда): POC, VAL / VAH, концентрация у POC, доля объёма крайних четвертей области."""
    tp = ((df["high"] + df["low"] + df["close"]) / 3.0).values.astype(float)
    vv = df["volume"].values.astype(float)
    hiv, lov, av = hi.values.astype(float), lo.values.astype(float), atr.values.astype(float)
    N = len(tp)
    out = {k: np.full(N, np.nan) for k in ("poc", "val", "vah", "conc", "edge")}
    for t in range(n, N):
        H, L, a = hiv[t], lov[t], av[t]
        if not (np.isfinite(H) and np.isfinite(L) and np.isfinite(a)) or a <= 0 or H <= L:
            continue
        binw = a * bin_atr
        nb = int((H - L) / binw) + 1
        if nb < 2 or nb > 2000:
            continue
        win_tp = tp[t - n:t]
        win_v = vv[t - n:t]
        okm = np.isfinite(win_tp) & np.isfinite(win_v)
        if not okm.any():
            continue
        idx = np.clip(((win_tp[okm] - L) / binw).astype(int), 0, nb - 1)
        w = np.bincount(idx, weights=win_v[okm], minlength=nb)
        total = w.sum()
        if total <= 0:
            continue
        k = int(np.argmax(w))
        out["poc"][t] = L + (k + 0.5) * binw
        lo_i = hi_i = k
        acc = w[k]
        target = area * total
        while acc < target and (lo_i > 0 or hi_i < nb - 1):
            left = w[lo_i - 1] if lo_i > 0 else -1.0
            right = w[hi_i + 1] if hi_i < nb - 1 else -1.0
            if right > left:
                hi_i += 1
                acc += w[hi_i]
            else:
                lo_i -= 1
                acc += w[lo_i]
        out["val"][t] = L + lo_i * binw
        out["vah"][t] = L + (hi_i + 1) * binw
        out["conc"][t] = (w[max(0, k - 1):k + 2].sum() / total) / (min(3, nb) / nb)
        m = hi_i - lo_i + 1
        if m >= 4:
            pos = (np.arange(lo_i, hi_i + 1) - lo_i + 0.5) / m
            wv = w[lo_i:hi_i + 1]
            sv = wv.sum()
            out["edge"][t] = float(wv[(pos < 0.25) | (pos > 0.75)].sum() / sv) if sv > 0 else np.nan
    return out


def regular(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Свечи на регулярной сетке ТФ от первого до последнего бара (пропуски — NaN), индекс date (как `load_pair` стенда)."""
    d = df[["open", "high", "low", "close", "volume"]].astype(float)
    if not isinstance(d.index, pd.DatetimeIndex):
        d = d.set_index(pd.to_datetime(df["date"], utc=True))
    grid = pd.date_range(d.index[0], d.index[-1], freq=tf, tz="UTC")
    out = d[~d.index.duplicated()].reindex(grid)
    out.index.name = "date"
    return out


def area_metrics(df: pd.DataFrame, tf: str, preset: str) -> pd.DataFrame:
    """Метрики области пресета на барах df (индекс результата = индекс df); df — свечи ТФ (DatetimeIndex или колонка date)."""
    p = kernel_params(preset)
    tfdf = regular(df, tf)
    ind = gc.build_indicators(tfdf, tf, p)
    a = ind["atr14"].astype(float)
    n = int(p["n"])
    vp_n = int(p["vp_n"]) if int(p["vp_n"]) > 0 else n
    if vp_n == n:
        hi_v, lo_v = ind["g_hi"], ind["g_lo"]
    else:
        hi_v, lo_v = mc.donchian_prev(tfdf, vp_n)
    vx = vp_shape(tfdf, hi_v, lo_v, a, vp_n, float(p["vp_bin"]), float(p["vp_area"]))
    v = tfdf["volume"].astype(float)
    k3 = max(1, vp_n // 3)
    s_last = v.rolling(k3, min_periods=k3).sum().shift(1)
    s_first = v.rolling(k3, min_periods=k3).sum().shift(vp_n - k3 + 1)
    poc = ind["g_poc"].astype(float)
    drift = (poc - poc.shift(vp_n)) / a
    out = pd.DataFrame({"poc_drift": drift.values, "poc_drift_abs": np.abs(drift.values),
                        "va_w": ((ind["g_vah"] - ind["g_val"]) / a).values,
                        "vol_conc": vx["conc"], "vol_slope": (s_last / s_first.replace(0.0, np.nan)).values,
                        "vol_edge": vx["edge"]}, index=tfdf.index)
    idx = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.DatetimeIndex(pd.to_datetime(df["date"], utc=True))
    res = out.reindex(idx)
    res.index = df.index
    return res
