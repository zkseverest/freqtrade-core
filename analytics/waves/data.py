"""Загрузка 1h futures feather, ресэмпл в 4h/1d (из 1h — правило #20), ATR14 (Wilder)."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("/home/dev/trade/user-data-ai/data/binance/futures")
TF_RULE: dict[str, str | None] = {"1h": None, "4h": "4h", "1d": "1D"}


def load_1h(pair: str) -> pd.DataFrame:
    """Читает 1h futures feather пары (например 'BTC'), возвращает отсортированный OHLCV с колонкой date (UTC)."""
    path = DATA_DIR / f"{pair}_USDT_USDT-1h-futures.feather"
    df = pd.read_feather(path)[["date", "open", "high", "low", "close", "volume"]].copy()
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    return df


def resample(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Ресэмпл 1h → tf (4h/1d) по границам UTC; для '1h' возвращает копию."""
    rule = TF_RULE[tf]
    if rule is None:
        return df.copy()
    out = (
        df.set_index("date")
        .resample(rule, label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["open"])
        .reset_index()
    )
    return out


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """ATR Уайлдера по n барам (только прошлое: сглаживание EWM alpha=1/n)."""
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def prepare(pair: str, tf: str) -> pd.DataFrame:
    """Полная подготовка: загрузка 1h → ресэмпл → ATR. Индекс 0..n-1, колонки date/ohlcv/atr."""
    df = resample(load_1h(pair), tf)
    df["atr"] = atr(df)
    return df.reset_index(drop=True)


def period_of(ts: pd.Timestamp) -> str | None:
    """Период валидации: '2024', '2025', 'H1-2026' или None вне окон."""
    y = ts.year
    if y == 2024:
        return "2024"
    if y == 2025:
        return "2025"
    if y == 2026 and ts.month <= 6:
        return "H1-2026"
    return None
