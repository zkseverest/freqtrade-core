"""
Группа `regime_ext` — признаки состояния рынка из литературы (López de Prado AFML/MLAM, Pardo),
добавлены по запросу пользователя 14.09.2026 (MACross-2H §27.19): состояние «боковик / тренд» как цель,
отбор признаков деревом вместо ручных порогов.

Все признаки каузальны: только rolling / shift по ЗАКРЫТЫМ барам ≤ t, нормализации по всему периоду нет,
прогрев = NaN. Безразмерны (доли, ранги, отношения к ATR, t-статистики), абсолютных цен нет.

Состав:
  er_{10,20,50}, er20_chg10        efficiency ratio прошлого окна |Δclose_N| / Σ|Δclose| и его изменение;
  vr_{2,4,8}_120                   variance ratio Ло–Маккинли: Var(r_k) / (k·Var(r_1)) на окне 120
                                   (≈1 случайное блуждание, >1 тренд/персистентность, <1 возврат к среднему);
  ent_sign_{36,72}                 энтропия Шеннона распределения пар знаков доходностей (4 символа) в окне,
                                   нормирована на log(4) (AFML гл. 18: энтропия как мера «информативности» ряда);
  tscan_t_{12,24,48}, tscan_absmax, tscan_h   trend-scanning по ПРОШЛЫМ окнам (MLAM гл. 5): t-статистика
                                   наклона линрегрессии log(close) на время; максимум |t| и его горизонт;
  hurst_{30,100}                   показатель Хёрста (R/S) на двух окнах (в `regime` есть только 50);
  ribbon_atr, ribbon_pct_{90d,365d}   |EMA20 − EMA50| / ATR14 и его перцентиль за 90 / 365 дней (2h: 1080 / 4380 баров);
  regime_age                       баров с последней смены знака EMA20 − EMA50 (нормировано tanh(age/100));
  ncross_{36,60,120}               число пересечений EMA5/EMA20 за окно (счётчик пилы);
  past_range_atr_{36,72}           (max High − min Low) / ATR14 прошлого окна — амплитуда прошлого состояния;
  donch_pos_{20,50}                положение close в канале Дончиана окна ∈ [0, 1];
  autocorr_{1,2,3}_72              автокорреляция доходностей лагов 1–3 на окне 72;
  run_mean_36, run_max_36          средняя и максимальная длина серий одного знака доходности в окне 36;
  vol_of_vol_50                    std изменений log(ATR14) за 50 баров;
  atr_ratio_{14_50,14_100}         ATR14 / ATR50, ATR14 / ATR100 (сжатие/расширение волы, без окна перцентиля);
  vol_rank_{90d,365d}              перцентиль ATR%-14 за 90 / 365 дней (365d = признак детектора EmV).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GROUP = "regime_ext"

_BPD = 12                     # баров в сутках (2h); группа используется на 2h — для других ТФ окна в днях пересчитать


def set_bpd(bars_per_day: int) -> None:
    """Баров в сутках для окон в днях (MR-Range M, 4h-трек 01.10.2026: 4h → 6). По умолчанию 12 (2h) — поведение прежнее, бит-в-бит."""
    global _BPD
    _BPD = int(bars_per_day)


def _atr(df: pd.DataFrame, length: int) -> pd.Series:
    prev = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def _hurst_rs(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    s = np.std(x)
    if len(x) < 20 or s == 0:
        return np.nan
    z = np.cumsum(x - x.mean())
    return float(np.log((z.max() - z.min()) / s) / np.log(len(x)))


def _entropy_pairs(x: np.ndarray) -> float:
    """Энтропия распределения пар последовательных знаков (4 символа), нормированная на log(4)."""
    s = np.sign(x)
    s = s[s != 0]
    if len(s) < 8:
        return np.nan
    sym = (s[:-1] > 0).astype(int) * 2 + (s[1:] > 0).astype(int)
    p = np.bincount(sym, minlength=4) / len(sym)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(4))


def _tstat_slope(y: np.ndarray) -> float:
    """t-статистика наклона линрегрессии y на 0..n−1."""
    n = len(y)
    if n < 6 or not np.all(np.isfinite(y)):
        return np.nan
    x = np.arange(n, dtype=float)
    x = x - x.mean()
    b = (x * (y - y.mean())).sum() / (x * x).sum()
    resid = y - y.mean() - b * x
    s2 = (resid * resid).sum() / (n - 2)
    se = np.sqrt(s2 / (x * x).sum()) if s2 > 0 else np.nan
    return float(b / se) if se and np.isfinite(se) else np.nan


def _runs(x: np.ndarray) -> tuple[float, float]:
    s = np.sign(x)
    s = s[s != 0]
    if len(s) < 4:
        return np.nan, np.nan
    chg = np.flatnonzero(np.diff(s) != 0)
    lengths = np.diff(np.concatenate([[-1], chg, [len(s) - 1]]))
    return float(lengths.mean()), float(lengths.max())


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    c, h, l = df["close"], df["high"], df["low"]
    logc = np.log(c)
    lr = logc.diff()
    dc = c.diff().abs()
    atr14 = _atr(df, 14)

    # efficiency ratio прошлых окон
    for n in (10, 20, 50):
        path = dc.rolling(n).sum()
        out[f"er_{n}"] = ((c - c.shift(n)).abs() / path.where(path > 0)).clip(0, 1)
    out["er20_chg10"] = out["er_20"] - out["er_20"].shift(10)

    # variance ratio Ло–Маккинли на окне 120
    v1 = lr.rolling(120).var()
    for k in (2, 4, 8):
        vk = lr.rolling(k).sum().rolling(120).var()
        out[f"vr_{k}_120"] = vk / (k * v1.where(v1 > 0))

    # энтропия пар знаков
    for w in (36, 72):
        out[f"ent_sign_{w}"] = lr.rolling(w).apply(_entropy_pairs, raw=True)

    # trend-scanning по прошлым окнам
    ts = {}
    for w in (12, 24, 48):
        ts[w] = logc.rolling(w).apply(_tstat_slope, raw=True)
        out[f"tscan_t_{w}"] = ts[w]
    T = pd.concat([ts[w].abs() for w in (12, 24, 48)], axis=1)
    T.columns = [12, 24, 48]
    valid = T.notna().all(axis=1)
    out["tscan_absmax"] = T.max(axis=1).where(valid)
    th = pd.Series(np.nan, index=df.index, dtype=float)    # не `h`: ниже h = high
    if valid.any():
        th[valid] = T[valid].idxmax(axis=1).astype(float)
    out["tscan_h"] = th

    # Хёрст
    for w in (30, 100):
        out[f"hurst_{w}"] = lr.rolling(w).apply(_hurst_rs, raw=True)

    # ленты
    e5, e20, e50 = (c.ewm(span=n, adjust=False).mean() for n in (5, 20, 50))
    ribbon = (e20 - e50).abs() / atr14.where(atr14 > 0)
    out["ribbon_atr"] = ribbon
    for name, w in (("90d", 90 * _BPD), ("365d", 365 * _BPD)):
        out[f"ribbon_pct_{name}"] = ribbon.rolling(w, min_periods=w // 4).rank(pct=True)
    sgn = np.sign(e20 - e50)
    flip = (sgn != sgn.shift(1)).astype(int)
    grp = flip.cumsum()
    age = grp.groupby(grp).cumcount()
    out["regime_age"] = np.tanh(age / 100.0)

    # пересечения EMA5/EMA20
    cross = (np.sign(e5 - e20) != np.sign((e5 - e20).shift(1))).astype(float)
    cross.iloc[:21] = np.nan
    for w in (36, 60, 120):
        out[f"ncross_{w}"] = cross.rolling(w).sum()

    # амплитуда прошлого окна
    for w in (36, 72):
        rng = h.rolling(w).max() - l.rolling(w).min()
        a0 = atr14.shift(w)
        out[f"past_range_atr_{w}"] = rng / a0.where(a0 > 0)

    # канал Дончиана
    for w in (20, 50):
        hh, ll = h.rolling(w).max(), l.rolling(w).min()
        out[f"donch_pos_{w}"] = (c - ll) / (hh - ll).where(hh > ll)

    # автокорреляции лагов 1–3 на 72
    for k in (1, 2, 3):
        out[f"autocorr_{k}_72"] = lr.rolling(72).corr(lr.shift(k))

    # серии одного знака
    rm = lr.rolling(36).apply(lambda x: _runs(x)[0], raw=True)
    rx = lr.rolling(36).apply(lambda x: _runs(x)[1], raw=True)
    out["run_mean_36"] = rm
    out["run_max_36"] = rx

    # вола волы, отношения ATR, ранги волы
    out["vol_of_vol_50"] = np.log(atr14.where(atr14 > 0)).diff().rolling(50).std()
    for n in (50, 100):
        a_n = _atr(df, n)
        out[f"atr_ratio_14_{n}"] = atr14 / a_n.where(a_n > 0)
    atrp = atr14 / c
    for name, w in (("90d", 90 * _BPD), ("365d", 365 * _BPD)):
        out[f"vol_rank_{name}"] = atrp.rolling(w, min_periods=w // 4).rank(pct=True)
    return out
