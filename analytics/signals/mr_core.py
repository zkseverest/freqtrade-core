"""
MR-Range — единая точка истины: индикаторы, состояния рынка и входы четырёх каркасов возврата к среднему.

Используется ДВУМЯ потребителями с одним и тем же кодом (правило проекта «один паттерн = один файл»):
  * офлайн-стенд ступени R — `analytics/runs/mr_range/mr_stand.py`;
  * движок freqtrade — `user-data-ai/strategies_mr/MRRangeBaseline.py` / `MRRangeFreqAI.py`.

Только pandas/numpy (без talib), чтобы стенд и движок считали бит-в-бит одно и то же. Wilder-сглаживание —
`ewm(alpha=1/n, adjust=False)`; EMA — `ewm(span=n, adjust=False)`; std Боллинджера — популяционное (ddof=0).
Правила: только прошлые и текущий закрытый бар (shift ≥ 0), никаких shift(-N); окна задаются в ДНЯХ и переводятся
в бары через `bars_per_day(tf)` — одно место для обеих сторон (ошибка #43).

Каркасы (бриф `agent/factory/briefs/MR_Range_2026-10.md` §3):
  K1 — лента Боллинджера: выход за ленту и возврат внутрь; средняя — SMA20.
  K2 — RSI(14) выходит из зоны перепроданности/перекупленности; средняя — EMA20.
  K3 — отклонение от EMA50 в ATR + свеча разворота (ppr / pin / outside / any / none); средняя — EMA50.
  K4 — отбой от границы канала Дончиана (предыдущие N баров); средняя — середина канала.
  KC — сочетание «И» (часть 3 v2, 09.10.2026): сигнал каркаса A и сигнал каркаса B (и C) в окне w баров; средняя — каркаса A или B.
Состояния (фильтр «нет направленного хода»): bbw (ранг ширины ленты), adx (ADX < порога), er (ранг ER Кауфмана),
dw (ранг ширины канала Дончиана в ATR); `off` — без фильтра (контроль).
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from analytics.signals import outside_bar_long, outside_bar_short, pinbar_long, pinbar_short, ppr_long, ppr_short

BARS_PER_DAY: Dict[str, int] = {"15m": 96, "30m": 48, "1h": 24, "2h": 12, "3h": 8, "4h": 6}
TF_HOURS: Dict[str, float] = {"15m": 0.25, "30m": 0.5, "1h": 1, "2h": 2, "3h": 3, "4h": 4}     # 3h — 14.10.2026 (Grid-Range, «невидимый график»: свечи 3h собираются из 1h, файлов 3h нет)
# 15m / 30m — 23.10.2026 (Extrema_Swing цикл 3, решение пользователя: ось ТФ входа 15m / 30m / 1h / 2h); часы → бары: часы × BARS_PER_DAY / 24

# Окно рангов состояния — в днях (одно место для стенда и движка)
RANK_DAYS: int = 100
STATE_KINDS = ("off", "bbw", "adx", "er", "dw")
FRAMES = ("K1", "K2", "K3", "K4", "KC")                  # KC — сочетание «И» двух / трёх каркасов (часть 3 v2, 09.10.2026)
CANDLES = ("none", "ppr", "pin", "ob", "any")


def bars_per_day(tf: str) -> int:
    """Число баров в сутках для таймфрейма."""
    return BARS_PER_DAY[tf]


# ----------------------------------------------------------------------------------------------
# Индикаторы
# ----------------------------------------------------------------------------------------------
def wilder(s: pd.Series, n: int) -> pd.Series:
    """Сглаживание Уайлдера (RMA): EMA с alpha = 1/n."""
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def sma(s: pd.Series, n: int) -> pd.Series:
    """Простая скользящая средняя."""
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    """Экспоненциальная средняя (span = n)."""
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    """Истинный диапазон."""
    pc = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """ATR по Уайлдеру."""
    return wilder(true_range(df), n)


def supertrend(df: pd.DataFrame, p: int = 10, m: float = 3.0) -> Tuple[pd.Series, pd.Series]:
    """Супертренд (Extrema цикл 5, бриф v5 §2 E4; одна формула для стенда и движка, #43): ATR Уайлдера периода p, множитель m,
    полосы от (high + low) / 2. Правила полос и направления — как `ta.supertrend` TradingView: верхняя полоса опускается
    (или сбрасывается, если прошлое закрытие выше прошлой верхней), нижняя поднимается (или сбрасывается при прошлом закрытии
    ниже прошлой нижней); направление вниз → вверх при закрытии выше верхней полосы, вверх → вниз при закрытии ниже нижней;
    первый бар с конечным ATR — направление вниз. Возврат: линия (нижняя полоса при направлении вверх, верхняя — вниз) и
    направление (+1 вверх / −1 вниз; NaN до первого конечного ATR). Значение бара t известно на его закрытии."""
    hl2 = ((df["high"] + df["low"]) / 2.0).to_numpy(float)
    a = atr(df, p).to_numpy(float)
    c = df["close"].to_numpy(float)
    bu, bl = hl2 + m * a, hl2 - m * a
    n = len(df)
    line, dirn = np.full(n, np.nan), np.full(n, np.nan)
    fu = fl = np.nan
    d = 0
    for i in range(n):
        if not np.isfinite(a[i]):
            continue
        if d == 0:                                       # первый бар с конечным ATR
            fu, fl, d = bu[i], bl[i], -1
        else:
            fu = bu[i] if (bu[i] < fu or c[i - 1] > fu) else fu
            fl = bl[i] if (bl[i] > fl or c[i - 1] < fl) else fl
            if d < 0:
                d = 1 if c[i] > fu else -1
            else:
                d = -1 if c[i] < fl else 1
        line[i] = fl if d > 0 else fu
        dirn[i] = float(d)
    return pd.Series(line, index=df.index), pd.Series(dirn, index=df.index)


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """RSI по Уайлдеру (0..100)."""
    d = close.diff()
    up = d.clip(lower=0.0)
    dn = (-d).clip(lower=0.0)
    ru = wilder(up, n)
    rd = wilder(dn, n)
    out = 100.0 - 100.0 / (1.0 + ru / rd.replace(0.0, np.nan))
    return out.where(rd != 0.0, 100.0).where(ru.notna() & rd.notna())


def adx(df: pd.DataFrame, n: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """ADX, +DI, −DI по Уайлдеру."""
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    atr_n = wilder(true_range(df), n)
    dip = 100.0 * wilder(plus_dm, n) / atr_n
    dim = 100.0 * wilder(minus_dm, n) / atr_n
    dx = 100.0 * (dip - dim).abs() / (dip + dim).replace(0.0, np.nan)
    return wilder(dx, n), dip, dim


def bbands(close: pd.Series, n: int = 20, k: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Ленты Боллинджера: середина, верх, низ, относительная ширина (верх − низ) / середина."""
    mid = sma(close, n)
    std = close.rolling(n, min_periods=n).std(ddof=0)
    up = mid + k * std
    lo = mid - k * std
    return mid, up, lo, (up - lo) / mid


def efficiency_ratio(close: pd.Series, n: int = 20) -> pd.Series:
    """ER Кауфмана: |ход за n баров| / сумма |приращений| (0 — пила, 1 — прямая)."""
    num = (close - close.shift(n)).abs()
    den = close.diff().abs().rolling(n, min_periods=n).sum()
    return num / den.replace(0.0, np.nan)


def donchian_prev(df: pd.DataFrame, n: int) -> Tuple[pd.Series, pd.Series]:
    """Канал Дончиана по ПРЕДЫДУЩИМ n барам (текущий бар исключён — им можно пробивать границу)."""
    return df["high"].rolling(n, min_periods=n).max().shift(1), df["low"].rolling(n, min_periods=n).min().shift(1)


def rolling_rank(s: pd.Series, window: int, min_periods: Optional[int] = None) -> pd.Series:
    """Процентильный ранг последнего значения внутри окна (0..1]."""
    return s.rolling(window, min_periods=min_periods or max(2, window // 2)).rank(pct=True)


# ----------------------------------------------------------------------------------------------
# Сборка таблицы индикаторов (один вызов на пару × ТФ)
# ----------------------------------------------------------------------------------------------
def build_indicators(df: pd.DataFrame, tf: str, rank_days: int = RANK_DAYS) -> pd.DataFrame:
    """Все индикаторы, ранги состояний и свечи разворота, нужные четырём каркасам."""
    close = df["close"]
    ind = pd.DataFrame(index=df.index)
    ind["atr14"] = atr(df, 14)
    ind["sma20"], ind["bb_up20"], ind["bb_lo20"], ind["bbw20"] = bbands(close, 20, 2.0)
    _, ind["bb_up25"], ind["bb_lo25"], _ = bbands(close, 20, 2.5)
    ind["rsi14"] = rsi(close, 14)
    ind["adx14"], ind["dip14"], ind["dim14"] = adx(df, 14)
    ind["er20"] = efficiency_ratio(close, 20)
    ind["ema20"] = ema(close, 20)
    ind["ema50"] = ema(close, 50)
    for n in (10, 20, 40):                               # 10 — ослабленный K4 (v2 ступени M, 02.10); 20 / 40 — как раньше
        dh, dl = donchian_prev(df, n)
        ind[f"dh{n}"] = dh
        ind[f"dl{n}"] = dl
        ind[f"dw{n}"] = (dh - dl) / ind["atr14"]
    w = rank_days * bars_per_day(tf)
    ind["bbw_rank"] = rolling_rank(ind["bbw20"], w)
    ind["er_rank"] = rolling_rank(ind["er20"], w)
    ind["dw20_rank"] = rolling_rank(ind["dw20"], w)
    ind["dw40_rank"] = rolling_rank(ind["dw40"], w)
    # Отклонение от EMA50 в ATR: > 0 — цена НИЖЕ средней (кандидат в лонг), < 0 — выше (кандидат в шорт)
    ind["dev50"] = (ind["ema50"] - close) / ind["atr14"]
    # Свечи разворота — из общей библиотеки signals/ (та же формула, что у паттерн-стратегий)
    ind["ppr_l"] = ppr_long.compute(df).fillna(False).astype(bool)
    ind["ppr_s"] = ppr_short.compute(df).fillna(False).astype(bool)
    ind["pin_l"] = pinbar_long.compute(df).fillna(False).astype(bool)
    ind["pin_s"] = pinbar_short.compute(df).fillna(False).astype(bool)
    ind["ob_l"] = outside_bar_long.compute(df).fillna(False).astype(bool)
    ind["ob_s"] = outside_bar_short.compute(df).fillna(False).astype(bool)
    return ind


# ----------------------------------------------------------------------------------------------
# Состояния и входы
# ----------------------------------------------------------------------------------------------
def state_mask(ind: pd.DataFrame, kind: str, thr: Optional[float], n_donch: int = 40) -> pd.Series:
    """Маска «состояние без направленного хода». kind ∈ STATE_KINDS; thr — порог (для off игнорируется)."""
    if kind == "off":
        return pd.Series(True, index=ind.index)
    if kind == "bbw":
        m = ind["bbw_rank"] <= thr
    elif kind == "adx":
        m = ind["adx14"] < thr
    elif kind == "er":
        m = ind["er_rank"] <= thr
    elif kind == "dw":
        m = ind[f"dw{n_donch}_rank"] <= thr
    else:
        raise ValueError(f"неизвестное состояние {kind}")
    return m.fillna(False).astype(bool)


def _candle(ind: pd.DataFrame, candle: str, side: str) -> pd.Series:
    """Условие свечи разворота для K3: side ∈ {'l', 's'}."""
    if candle == "none":
        return pd.Series(True, index=ind.index)
    if candle == "any":
        return ind[f"ppr_{side}"] | ind[f"pin_{side}"] | ind[f"ob_{side}"]
    return ind[f"{candle}_{side}"]


def entry_masks(df: pd.DataFrame, ind: pd.DataFrame, frame: str, p: Dict) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Маски входа (лонг, шорт) и ряд «средней» (цель выхода) для каркаса frame с параметрами p.

    Сигнал на закрытом баре t → вход по open бара t+1 (это делает потребитель).
    """
    close, high, low = df["close"], df["high"], df["low"]
    if frame == "K1":
        k = float(p["k"])
        if k in (2.0, 2.5):                              # колонки таблицы индикаторов (R1–R2, бит-в-бит)
            key = "20" if k == 2.0 else "25"
            lo, up = ind[f"bb_lo{key}"], ind[f"bb_up{key}"]
        else:                                            # ослабленный K1 (v2 ступени M, 02.10): лента с произвольным k
            _, up, lo, _ = bbands(close, 20, k)
        long_m = (close.shift(1) < lo.shift(1)) & (close > lo)
        short_m = (close.shift(1) > up.shift(1)) & (close < up)
        mean = ind["sma20"]
    elif frame == "K2":
        r = ind["rsi14"]
        lo_lvl, hi_lvl = float(p["lo"]), float(p["hi"])
        long_m = (r.shift(1) < lo_lvl) & (r >= lo_lvl)
        short_m = (r.shift(1) > hi_lvl) & (r <= hi_lvl)
        mean = ind["ema20"]
    elif frame == "K3":
        d = float(p["dev"])
        long_m = (ind["dev50"] >= d) & _candle(ind, p["candle"], "l")
        short_m = (-ind["dev50"] >= d) & _candle(ind, p["candle"], "s")
        mean = ind["ema50"]
    elif frame == "K4":
        n = int(p["n"])
        # касание границы канала ≤ tol·ATR и отбой закрытием > reb·ATR (по умолчанию 0.25 / 0.5 — R1–R2 бит-в-бит; v2 ступени M ослабляет)
        tol, reb = float(p.get("tol", 0.25)), float(p.get("reb", 0.5))
        dh, dl, a = ind[f"dh{n}"], ind[f"dl{n}"], ind["atr14"]
        long_m = (low <= dl + tol * a) & (close > dl + reb * a)
        short_m = (high >= dh - tol * a) & (close < dh - reb * a)
        mean = (dh + dl) / 2.0
    elif frame == "KC":
        # Сочетание каркасов «И» (часть 3 v2, 09.10.2026, бриф MR_Range_Short §12.3): сигнал каркаса A (p["a"], параметры p["pa"]) на баре t
        # И сигнал каркаса B (p["b"], p["pb"]) на одном из баров [t − w, t]; опционально третий каркас C (p["c"], p["pc"]) в том же окне.
        # «Средняя» (цель выхода) — каркаса A или B (p["mean"]: "a" / "b"). Только прошлые и текущий бар (rolling по w + 1 барам) — без заглядывания.
        # w < 0 — контроль «A без подтверждения» (сигнал = сигнал A; B задаёт только «среднюю» при mean "b").
        w = int(p.get("w", 0))

        def _recent(m: pd.Series) -> pd.Series:
            return m.astype(float).rolling(w + 1, min_periods=1).max().fillna(0.0) > 0.5

        la, sa, mean_a = entry_masks(df, ind, p["a"], p["pa"])
        lb, sb, mean_b = entry_masks(df, ind, p["b"], p["pb"])
        if w < 0:
            long_m, short_m = la, sa
        else:
            long_m = la & _recent(lb)
            short_m = sa & _recent(sb)
        if p.get("c") and w >= 0:
            lc, sc, _ = entry_masks(df, ind, p["c"], p["pc"])
            long_m &= _recent(lc)
            short_m &= _recent(sc)
        mean = mean_a if p.get("mean", "a") == "a" else mean_b
    else:
        raise ValueError(f"неизвестный каркас {frame}")
    return long_m.fillna(False).astype(bool), short_m.fillna(False).astype(bool), mean


def daily_trend(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Старший (дневной) тренд по ЗАКРЫТЫМ дням, спроецированный на бары ТФ (lookahead-дисциплина: shift(1) по дням).

    Колонки: htf_state (+1 EMA20 > EMA50, −1 иначе), htf_slope (наклон EMA20 за 5 дней в дневных ATR),
    htf_dist (close_d − EMA20_d в дневных ATR), htf_er (ER Кауфмана 20 дней). Значение дня D доступно с 00:00 дня D+1.
    """
    d = df[["open", "high", "low", "close"]].dropna().resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    out = pd.DataFrame(index=d.index)
    e20, e50 = ema(d["close"], 20), ema(d["close"], 50)
    atr_d = atr(d, 14)
    out["htf_state"] = np.where(e20 > e50, 1.0, -1.0)
    out.loc[e20.isna() | e50.isna(), "htf_state"] = np.nan
    out["htf_slope"] = (e20 - e20.shift(5)) / atr_d
    out["htf_dist"] = (d["close"] - e20) / atr_d
    out["htf_er"] = efficiency_ratio(d["close"], 20)
    out = out.shift(1)                                   # день D становится известен на следующий день
    return out.reindex(df.index, method="ffill")


def vol_rank_365(df: pd.DataFrame, ind: pd.DataFrame, tf: str) -> pd.Series:
    """Ранг ATR % (ATR14 / close) за 365 дней (min_periods 90 дней) — фильтр «высокая волатильность»."""
    bpd = bars_per_day(tf)
    return rolling_rank(ind["atr14"] / df["close"], 365 * bpd, 90 * bpd)


def funding_masks(rate_tf: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Фандинг-фильтр (опциональная ось): лонг только при ставке < 0, шорт только при ставке > 0.

    rate_tf — последняя известная ставка фандинга на момент бара (ffill по времени расчёта)."""
    return (rate_tf < 0).fillna(False).astype(bool), (rate_tf > 0).fillna(False).astype(bool)
