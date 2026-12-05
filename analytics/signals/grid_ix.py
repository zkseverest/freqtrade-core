"""
Признаки индексов рынка, их динамики, структуры рынка и «пара против индекса» — единая точка истины формул (фабрика Grid_1h4h_P6, блок C, бриф
`agent/factory/briefs/Grid_1h4h_P6_2026-10.md` §2.3). Используют: построитель `analytics/feature_lab/build_indices.py` (feather индексов на часовой сетке),
группа Feature Lab `inter_pair_indices` (через подмешивание в `feature_lab/cli.py`), в будущем — стенд / движок (паритет #43 — через этот модуль).

Всё считается на ЧАСОВОЙ сетке по ЗАКРЫТЫМ барам: значение часа t (начало бара) известно на его закрытии t + 1 ч; окна — в часах, поэтому одно имя признака = одна
формула и одно окно на любом ТФ (#43). На ТФ k ч бару [T, T + k) соответствует значение часа T + k − 1 ч (`tf_align`). Никаких shift(−N).

Источники (src): maj — индекс MAJ_cap Crypto Index (BTC + ETH, веса по капитализации), btc, eth — часовые закрытия пар, top10 — TOP10_cap, alt — ALT_ew (пул без BTC / ETH,
равные веса; состав Crypto Index — включает TON). У индексов есть только часовые закрытия, поэтому GK (high / low внутри часа) — только у btc / eth.

Формулы (r — часовая лог-доходность, L — уровень / закрытие):
  ret_h        = ln(L_t / L_{t−h})                                   h ∈ {24, 50, 100, 168}
  dd_h         = L_t / max(L_{t−h+1..t}) − 1                          h ∈ {168, 720}
  sig_rank_w   = ранг σ(r, w ч) среди последних 365 × 24 значений (мин. 2000) — как флаги X0 части 5 (`gc_x0.hourly_rank`)   w ∈ {24, 50, 100}
  flat50_03    = 1, если sig_rank_50 ≤ 0.3 (NaN ранга — NaN)
  sig_rank_dk  = sig_rank_50(t) − sig_rank_50(t − k)                  k ∈ {24, 50}
  gk_30        = sqrt(mean_30[0.5·ln(H/L)² − (2·ln2 − 1)·ln(C/O)²]) по часовым свечам (только btc / eth; формула `grid_gk`)
  atrp_rank_365 = ранг mean_14(|r|) среди последних 365 × 24 значений (мин. 2000) — прокси ATR % по закрытиям
  ema_slope_n  = (EMA_n(L)_t / EMA_n(L)_{t−24} − 1) × 100             n ∈ {50, 200} ч (% за сутки)
  trend_age    = tanh(часов с последней смены дневного тренда EMA20 / EMA50 по закрытым дням / (30 × 24)) — как `grid_hrule.htf_age` (`mr_core.daily_trend`)
  accel_24     = ret_24(t) − ret_24(t − 24)
  vhf_28       = VHF(28) по закрытиям 4h-баров (последний ЗАКРЫТЫЙ 4h-бар на момент закрытия часа t)
Структура рынка (по пулу пар, кросс-секция на часе t; пары без данных не участвуют):
  breadth_ema_n  — доля пар с close > EMA_n(close) (n ∈ {50, 200} ч); breadth_up24 — доля пар с ret_24 > 0; breadth_flat — доля пар с рангом ATR % (ATR14 1h / close,
  365 дней) ≤ 0.3; disp_24 — кросс-секционное σ ret_24; corr_50 — средняя попарная корреляция часовых r за 50 ч; fund_mean / fund_disp — среднее / σ последней известной
  ставки фандинга пула.
Пара против индекса MAJ (r_p — часовые лог-доходности пары):
  rel_h = ret_h(пара) − ret_h(MAJ), h ∈ {24, 100}; beta_100 / corr_100 — МНК-бета / корреляция r_p на r_MAJ за 100 ч;
  resid_z_100 = Σ_{24 ч} e / (σ_e(100 ч) · √24), e = r_p − beta_100 · r_MAJ (бета — окно, заканчивающееся на t); rs_rank_24 — ранг rel_24 пары в пуле (доля);
  rel_d24 = rel_24(t) − rel_24(t − 24); beta_d100 = beta_100(t) − beta_100(t − 100).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

RANK_H = 365 * 24
RANK_MIN = 2000
SRCS = ("maj", "btc", "eth", "top10", "alt")


def hourly_rank(x: pd.Series, n: int = RANK_H, min_n: int = RANK_MIN) -> pd.Series:
    """Ранг (доля) значения часа t среди последних n значений (по t включительно)."""
    return x.rolling(n, min_periods=min_n).rank(pct=True)


def sig_rank(level: pd.Series, w: int) -> pd.Series:
    """Ранг σ часовых лог-доходностей за w ч среди 365 дней (= `gc_x0.hourly_rank`)."""
    r = np.log(level / level.shift(1))
    return hourly_rank(r.rolling(w, min_periods=w).std())


def gk_vol(o: pd.Series, h: pd.Series, l: pd.Series, c: pd.Series, n: int) -> pd.Series:
    """Волатильность Гармана — Класса за n баров (формула `analytics.signals.grid_gk`)."""
    v = 0.5 * np.log(h / l) ** 2 - (2.0 * np.log(2.0) - 1.0) * np.log(c / o) ** 2
    return np.sqrt(v.rolling(n, min_periods=n).mean())


def vhf_4h(level: pd.Series, n: int = 28) -> pd.Series:
    """VHF(n) по закрытиям 4h-баров (начало кратно 4 ч от полуночи UTC, полный бар — 4 часовых значения); значение 4h-бара [S, S + 4) ставится на час S + 3
    (его закрытие = закрытие 4h-бара) и держится до следующего закрытого 4h-бара."""
    g = level.resample("4h", label="left", closed="left")
    c4 = g.last()
    c4[g.count() != 4] = np.nan
    v = (c4.rolling(n, min_periods=n).max() - c4.rolling(n, min_periods=n).min()) / c4.diff().abs().rolling(n, min_periods=n).sum().replace(0.0, np.nan)
    v.index = v.index + pd.Timedelta(hours=3)
    return v.reindex(level.index, method="ffill")


def trend_age(level: pd.Series) -> pd.Series:
    """tanh(часов с последней смены дневного тренда EMA20 / EMA50 по закрытым дням / (30 × 24)) — как `grid_hrule.htf_age` на 1h."""
    from analytics.signals import mr_core as mc
    df = pd.DataFrame({"open": level, "high": level, "low": level, "close": level})
    st = mc.daily_trend(df, "1h")["htf_state"]
    chg = (st != st.shift(1)).cumsum()
    age = st.groupby(chg).cumcount().astype(float)
    return np.tanh(age / (30.0 * 24.0)).where(st.notna())


def source_features(name: str, level: pd.Series, ohlc: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Признаки одного источника (уровень индекса / закрытие пары на часовой сетке); ohlc — часовые свечи (для gk_30), иначе без GK."""
    L = level.astype(float)
    r = np.log(L / L.shift(1))
    out: Dict[str, pd.Series] = {}
    for h in (24, 50, 100, 168):
        out[f"ret_{h}"] = np.log(L / L.shift(h))
    for h in (168, 720):
        out[f"dd_{h}"] = L / L.rolling(h, min_periods=h).max() - 1.0
    for w in (24, 50, 100):
        out[f"sig_rank_{w}"] = sig_rank(L, w)
    out["flat50_03"] = (out["sig_rank_50"] <= 0.3).astype(float).where(out["sig_rank_50"].notna())
    for k in (24, 50):
        out[f"sig_rank_d{k}"] = out["sig_rank_50"] - out["sig_rank_50"].shift(k)
    if ohlc is not None:
        out["gk_30"] = gk_vol(ohlc["open"], ohlc["high"], ohlc["low"], ohlc["close"], 30)
    out["atrp_rank_365"] = hourly_rank(r.abs().rolling(14, min_periods=14).mean())
    for n in (50, 200):
        e = L.ewm(span=n, adjust=False, min_periods=n).mean()
        out[f"ema_slope_{n}"] = (e / e.shift(24) - 1.0) * 100.0
    out["trend_age"] = trend_age(L)
    out["accel_24"] = out["ret_24"] - out["ret_24"].shift(24)
    out["vhf_28"] = vhf_4h(L, 28)
    return pd.DataFrame({f"ix_{name}_{k}": v for k, v in out.items()}, index=L.index)


def avg_pair_corr(R: pd.DataFrame, w: int = 50, min_pairs: int = 10) -> pd.Series:
    """Средняя попарная корреляция часовых доходностей пула за w ч (окно по t включительно; пары с полным окном)."""
    X = R.values.astype(float)
    out = np.full(len(X), np.nan)
    for t in range(w - 1, len(X)):
        win = X[t - w + 1:t + 1]
        ok = np.isfinite(win).all(axis=0)
        if ok.sum() < min_pairs:
            continue
        z = win[:, ok]
        sd = z.std(axis=0)
        z = z[:, sd > 0]
        n = z.shape[1]
        if n < min_pairs:
            continue
        c = np.corrcoef(z, rowvar=False)
        out[t] = (c.sum() - n) / (n * (n - 1))
    return pd.Series(out, index=R.index)


def structure_features(close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, fund: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Структура рынка по пулу (колонки — пары, часовая сетка)."""
    out: Dict[str, pd.Series] = {}
    have = close.notna()
    nh = have.sum(axis=1).replace(0, np.nan)
    for n in (50, 200):
        e = close.ewm(span=n, adjust=False, min_periods=n).mean()
        ok = e.notna() & have
        out[f"ix_breadth_ema{n}"] = ((close > e) & ok).sum(axis=1) / ok.sum(axis=1).replace(0, np.nan)
    r24 = np.log(close / close.shift(24))
    ok24 = r24.notna()
    out["ix_breadth_up24"] = ((r24 > 0) & ok24).sum(axis=1) / ok24.sum(axis=1).replace(0, np.nan)
    pc = close.shift(1)
    tr = np.maximum(high - low, np.maximum((high - pc).abs(), (low - pc).abs()))
    atrp = tr.ewm(alpha=1.0 / 14, adjust=False, min_periods=14).mean() / close
    rk = atrp.rolling(RANK_H, min_periods=RANK_MIN).rank(pct=True)
    okr = rk.notna()
    out["ix_breadth_flat"] = ((rk <= 0.3) & okr).sum(axis=1) / okr.sum(axis=1).replace(0, np.nan)
    out["ix_disp_24"] = r24.std(axis=1)
    r1 = np.log(close / close.shift(1))
    out["ix_corr_50"] = avg_pair_corr(r1, 50)
    if fund is not None:
        f = fund.reindex(close.index).ffill()
        out["ix_fund_mean"] = f.mean(axis=1)
        out["ix_fund_disp"] = f.std(axis=1)
    res = pd.DataFrame(out, index=close.index)
    res.loc[nh.isna()] = np.nan
    return res


def pair_vs_index(close: pd.DataFrame, maj: pd.Series) -> Dict[str, pd.DataFrame]:
    """Признаки «пара против MAJ» широкими таблицами (колонки — пары): rel_24 / rel_100, beta_100, corr_100, resid_z_100, rs_rank_24, rel_d24, beta_d100."""
    rp = np.log(close / close.shift(1))
    rm = np.log(maj / maj.shift(1))
    out: Dict[str, pd.DataFrame] = {}
    for h in (24, 100):
        out[f"rel_{h}"] = np.log(close / close.shift(h)).sub(np.log(maj / maj.shift(h)), axis=0)
    w = 100
    mm = rm.rolling(w, min_periods=w).mean()
    vm = rm.rolling(w, min_periods=w).var()
    mp = rp.rolling(w, min_periods=w).mean()
    cov = rp.mul(rm, axis=0).rolling(w, min_periods=w).mean().sub(mp.mul(mm, axis=0)) * (w / (w - 1.0))
    beta = cov.div(vm, axis=0)
    sp = rp.rolling(w, min_periods=w).std()
    out["beta_100"] = beta
    out["corr_100"] = cov.div(sp.mul(np.sqrt(vm), axis=0))
    e = rp.sub(beta.mul(rm, axis=0))
    se = e.rolling(w, min_periods=w).std()
    out["resid_z_100"] = e.rolling(24, min_periods=24).sum() / (se * np.sqrt(24.0))
    out["rs_rank_24"] = out["rel_24"].rank(axis=1, pct=True)
    out["rel_d24"] = out["rel_24"] - out["rel_24"].shift(24)
    out["beta_d100"] = beta - beta.shift(100)
    return out


def tf_align(hourly: pd.DataFrame, bar_index: pd.DatetimeIndex, tf_hours: int) -> pd.DataFrame:
    """Значения часовой таблицы на барах ТФ: бару [T, T + k) — значение часа T + k − 1 (его закрытие = закрытие бара ТФ); k = 1 — тот же час."""
    hrs = pd.DatetimeIndex(bar_index) + pd.Timedelta(hours=tf_hours - 1)
    out = hourly.reindex(hrs)
    out.index = bar_index
    return out


def feature_names(pairwise: bool = True) -> List[str]:
    """Полный перечень имён признаков группы (порядок колонок)."""
    names: List[str] = []
    for s in SRCS:
        base = ["ret_24", "ret_50", "ret_100", "ret_168", "dd_168", "dd_720", "sig_rank_24", "sig_rank_50", "sig_rank_100", "flat50_03",
                "sig_rank_d24", "sig_rank_d50"] + (["gk_30"] if s in ("btc", "eth") else []) + \
               ["atrp_rank_365", "ema_slope_50", "ema_slope_200", "trend_age", "accel_24", "vhf_28"]
        names += [f"ix_{s}_{k}" for k in base]
    names += ["ix_breadth_ema50", "ix_breadth_ema200", "ix_breadth_up24", "ix_breadth_flat", "ix_disp_24", "ix_corr_50", "ix_fund_mean", "ix_fund_disp"]
    if pairwise:
        names += [f"ix_{k}" for k in ("rel_24", "rel_100", "beta_100", "corr_100", "resid_z_100", "rs_rank_24", "rel_d24", "beta_d100")]
    return names
