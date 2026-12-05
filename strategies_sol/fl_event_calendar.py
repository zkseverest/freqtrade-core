"""
Группа event_calendar (ветка FeatureSources, Ф4b; расширение доказанного класса `time`).

Механизм (§4): запланированные события = запланированные потоки (экспирации опционов, макро-релизы,
недельная сезонность). Класс `time` уже работает («анлок» DT +8.8% IC). Источник — СТАТИКА/дата:
детерминированные события (opex=последняя пятница мес. 08:00 UTC, NFP=первая пятница 12:30 UTC, weekend,
monday-gap) вычисляются ИЗ ДАТЫ; FOMC — встроенный публичный график ФРС. Файл-календарь НЕ нужен →
lab и prod-копия идентичны без шиппинга (Ошибка #30). Лага нет — расписание известно заранее.

Состав (~8 фич): hours_to_opex, hours_since_opex, is_opex_day, hours_to_macro, post_macro_4h,
is_weekend (суббота/воскр — мёртвая зона), monday_gap (уик-энд-движение ÷ATR на первых барах недели).
"""
import calendar as _cal
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

GROUP = "event_calendar"
EPS = 1e-9

# FOMC — день решения (~19:00 UTC), публичный график ФРС 2024–2026.
_FOMC = [
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31",
    "2024-09-18", "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30",
    "2025-09-17", "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29",
    "2026-09-16", "2026-10-28", "2026-12-09",
]


def _nth_friday(y: int, m: int, last: bool) -> date:
    fr = [w[_cal.FRIDAY] for w in _cal.monthcalendar(y, m) if w[_cal.FRIDAY] != 0]
    return date(y, m, fr[-1] if last else fr[0])


def _month_iter(d0: date, d1: date):
    y, m = d0.year, d0.month
    while (y, m) <= (d1.year, d1.month):
        yield y, m
        m += 1
        if m > 12:
            m, y = 1, y + 1


def _ns(t) -> int:
    """pd.Timestamp → int64 наносекунды (единая резолюция, независимо от dtype данных)."""
    return pd.Timestamp(t).as_unit("ns").value


def _opex_times(d0: date, d1: date) -> np.ndarray:
    """Экспирации Deribit: последняя пятница мес. 08:00 UTC."""
    ts = [datetime.combine(_nth_friday(y, m, True), datetime.min.time(), tzinfo=timezone.utc)
          + timedelta(hours=8) for y, m in _month_iter(d0, d1)]
    return np.array([_ns(t) for t in ts], dtype="int64")


def _macro_times(d0: date, d1: date) -> np.ndarray:
    """FOMC (19:00 UTC) + NFP (первая пятница 12:30 UTC)."""
    out = [_ns(f + "T19:00:00Z") for f in _FOMC]
    for y, m in _month_iter(d0, d1):
        t = datetime.combine(_nth_friday(y, m, False), datetime.min.time(), tzinfo=timezone.utc) \
            + timedelta(hours=12, minutes=30)
        out.append(_ns(t))
    return np.array(sorted(out), dtype="int64")


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    if "date" in df.columns:
        idx = pd.DatetimeIndex(pd.to_datetime(df["date"], utc=True))
    else:
        idx = pd.DatetimeIndex(df.index)
    idx = idx.as_unit("ns")               # форсируем нс (feather хранит ms → asi8 иначе в ms)
    vals = idx.asi8  # int64 ns
    d0, d1 = idx.min().date() - timedelta(days=40), idx.max().date() + timedelta(days=40)

    opex = _opex_times(d0, d1)
    macro = _macro_times(d0, d1)
    HOUR = 3_600_000_000_000  # 1h в нс

    def _to_next(events):
        j = np.searchsorted(events, vals, side="left")
        j = np.clip(j, 0, len(events) - 1)
        return (events[j] - vals) / HOUR

    def _since_last(events):
        j = np.searchsorted(events, vals, side="right") - 1
        j = np.clip(j, 0, len(events) - 1)
        return (vals - events[j]) / HOUR

    out["hours_to_opex"] = np.clip(_to_next(opex), 0, 744)
    out["hours_since_opex"] = np.clip(_since_last(opex), 0, 744)
    # день opex: |часы до| < 24 и это пятница
    out["is_opex_day"] = ((np.abs(_to_next(opex)) < 24) & (idx.dayofweek == 4)).astype("int8")
    out["hours_to_macro"] = np.clip(_to_next(macro), 0, 336)
    out["post_macro_4h"] = ((_since_last(macro) >= 0) & (_since_last(macro) <= 4)).astype("int8")

    dow = idx.dayofweek
    out["is_weekend"] = np.isin(dow, [5, 6]).astype("int8")
    # monday_gap: уик-энд движение (48h ÷ATR) на первых 6 барах недели (пн 00-06 UTC), иначе 0
    atr_pc = (df["high"] - df["low"]).rolling(14, min_periods=7).mean() / (df["close"] + EPS)
    wknd_ret = (df["close"] / df["close"].shift(48) - 1.0).values
    early_mon = ((dow == 0) & (idx.hour < 6)).astype(float)
    out["monday_gap"] = np.clip(wknd_ret / (atr_pc.values * np.sqrt(48) + EPS), -6, 6) * early_mon

    return out
