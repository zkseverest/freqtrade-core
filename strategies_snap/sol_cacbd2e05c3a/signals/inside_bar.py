"""
Inside Bar (IB) — паттерн прайс-экшн «внутренний бар» (сжатие волатильности → пробой).

ОПРЕДЕЛЕНИЕ
  Внутренний бар: текущая свеча в диапазоне предыдущей («материнской»):
      inside[t] = (high[t] <= high[t-1]) & (low[t] >= low[t-1])     # касание границ допускается
  Кластер: min_inside подряд внутренних баров (вложены → все в первой «материнской»).
  Вход — ПРОБОЙ по close за границу материнского бара на след. свече:
      long  = close[t] > mother_high     (пробой вверх)
      short = close[t] < mother_low      (пробой вниз)

КОНТЕКСТ ТРЕНДА (use_trend=True): up = close > EMA(ema_period). Классифицирует пробой:
  continuation — пробой ПО тренду (вверх в аптренде / вниз в даунтренде)
  reversal     — пробой ПРОТИВ тренда (вниз в аптренде / вверх в даунтренде)
  both         — любой пробой
  use_trend=False → mode игнорируется (нет контекста), берём любой пробой нужной стороны.

ФЛАГИ
  side ∈ {long, short, both}   — какие направления входа разрешены
  mode ∈ {continuation, reversal, both}
  min_inside ≥ 1               — минимум подряд внутренних баров до пробоя
  ema_period                   — период EMA тренд-контекста

Сигнал фиксируется на БАРЕ ПРОБОЯ (как PPR на C2), вход — следующая свеча; ML (fwd_sharpe)
+ T2-гейт фильтруют качество/направление. Уровни материнского бара (`mother_high/low`)
экспонируются для структурного стопа в стратегии (см. mother_levels()).

⚠️ Все формулы past-only (shift в прошлое) — lookahead-safe.
"""
from __future__ import annotations

import pandas as pd


def _inside(df: pd.DataFrame) -> pd.Series:
    """bar t внутри предыдущего (касание границ допускается)."""
    return (df["high"] <= df["high"].shift(1)) & (df["low"] >= df["low"].shift(1))


def _components(df: pd.DataFrame, min_inside: int):
    """Возвращает (long_break, short_break, up, mother_high, mother_low) на баре пробоя t."""
    h, l, c = df["high"], df["low"], df["close"]
    inside = _inside(df)
    # streak подряд внутренних баров, заканчивающийся на каждом баре
    streak = inside.groupby((~inside).cumsum()).cumsum()
    # high/low последнего НЕ-внутреннего бара (= материнский бар кластера)
    mother_high = h.where(~inside).ffill()
    mother_low = l.where(~inside).ffill()
    # на баре пробоя t: предыдущий бар (t-1) должен завершать кластер >= min_inside
    cluster_ok = streak.shift(1) >= int(min_inside)
    mh = mother_high.shift(1)
    ml = mother_low.shift(1)
    long_break = cluster_ok & (c > mh)
    short_break = cluster_ok & (c < ml)
    return long_break.fillna(False), short_break.fillna(False), mh, ml


def _trend_up(df: pd.DataFrame, ema_period: int) -> pd.Series:
    # talib импортируется лениво (на VPS-2/freqai он есть; локально для скрининга маски
    # с use_trend=False эта функция не вызывается). Фолбэк на pandas-EMA — эквивалентен.
    try:
        import talib.abstract as ta
        ema = ta.EMA(df, timeperiod=int(ema_period))
    except ImportError:
        ema = df["close"].ewm(span=int(ema_period), adjust=False).mean()
    return df["close"] > ema


def long_signal(df: pd.DataFrame, mode: str = "both", use_trend: bool = True,
                ema_period: int = 50, min_inside: int = 1) -> pd.Series:
    """Бары лонг-входа (пробой вверх) с учётом mode/тренда."""
    long_break, _, _, _ = _components(df, min_inside)
    if not use_trend:
        return long_break
    up = _trend_up(df, ema_period)
    if mode == "continuation":
        return long_break & up          # пробой вверх в аптренде
    if mode == "reversal":
        return long_break & ~up         # пробой вверх в даунтренде (отскок)
    return long_break                   # both


def short_signal(df: pd.DataFrame, mode: str = "both", use_trend: bool = True,
                 ema_period: int = 50, min_inside: int = 1) -> pd.Series:
    """Бары шорт-входа (пробой вниз) с учётом mode/тренда."""
    _, short_break, _, _ = _components(df, min_inside)
    if not use_trend:
        return short_break
    up = _trend_up(df, ema_period)
    if mode == "continuation":
        return short_break & ~up        # пробой вниз в даунтренде
    if mode == "reversal":
        return short_break & up         # пробой вниз в аптренде (слом)
    return short_break                  # both


def mother_levels(df: pd.DataFrame, min_inside: int = 1):
    """(mother_high, mother_low) на каждом баре пробоя — для структурного стопа стратегии."""
    _, _, mh, ml = _components(df, min_inside)
    return mh, ml


def compute(df: pd.DataFrame, side: str = "both", mode: str = "both",
            use_trend: bool = True, ema_period: int = 50, min_inside: int = 1) -> pd.Series:
    """Объединённая маска (для Target/Feature Lab через resolve_mask). Дефолты → любой IB-пробой."""
    if side == "long":
        return long_signal(df, mode, use_trend, ema_period, min_inside)
    if side == "short":
        return short_signal(df, mode, use_trend, ema_period, min_inside)
    return (long_signal(df, mode, use_trend, ema_period, min_inside)
            | short_signal(df, mode, use_trend, ema_period, min_inside))
