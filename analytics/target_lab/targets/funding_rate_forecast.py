"""
Таргет: Funding Rate Forecast — прогноз ИЗМЕНЕНИЯ funding rate на горизонте H.

Гипотеза: funding rate (perpetual futures) — НОВЫЙ источник данных, не
производный от OHLCV close/high/low/volume. Это плата лонгов шортам
(или наоборот), прокси перегруженности позиционирования толпы.
Funding rate крайне персистентен (обновляется раз в 8h, медленно дрейфует),
но известен эффект mean-reversion: экстремальные значения (толпа maximally
long/short) имеют тенденцию возвращаться к норме.

target[t] = mean(funding_rate[t+1..t+horizon]) − funding_rate[t]
  (изменение среднего funding rate на горизонте относительно текущего значения)
  > 0 → funding будет расти (толпа наращивает long-перекос)
  < 0 → funding будет падать (толпа наращивает short-перекос / разворот к норме)

Direction в Oracle здесь ИССЛЕДОВАТЕЛЬСКИЙ: априори неочевидно, как изменение
funding соотносится с НАПРАВЛЕНИЕМ цены (две конкурирующие гипотезы — "funding
растёт вместе с ценой при бычьем сквизе" vs "рост funding → риск шорт-сквиза
вниз"). IC и Oracle Sharpe здесь дают эмпирический ответ.

⚠️ Источник данных: `<PAIR>-<tf>-funding_rate.feather` — отдельный файл,
funding rate хранится в колонке `open`, обновляется каждые 8h (00:00/08:00/16:00 UTC),
между обновлениями — 0.0 (не NaN!). Загружается НАПРЯМУЮ (минуя core/data.py,
т.к. там фиксированная схема `[open,high,low,close,volume]` под OHLCV) и
ресэмплируется на 1h через ffill (значение известно с момента settlement —
ffill вперёд = past-only, без lookahead).

⚠️ reference_feature — past-only: ТЕКУЩИЙ funding_rate[t] (последнее известное
settlement-значение). Lookahead отсутствует — funding_rate[t] либо settled
именно в момент t, либо ffill из предыдущего settlement (t' < t).
"""
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def _load_funding_rate(
    userdata_dir: str,
    pair: str,
    df_index: pd.DatetimeIndex,
    exchange: str = "binance",
    timeframe: str = "1h",
) -> pd.Series:
    """
    Грузит <PAIR>-<tf>-funding_rate.feather, извлекает значение funding rate
    (колонка `open`, обновляется каждые 8h) и приводит к сетке df_index через
    ffill (значение действует с момента settlement до следующего обновления).
    """
    pair_file = pair.replace("/", "_").replace(":", "_")
    path = Path(userdata_dir) / "data" / exchange / "futures" / f"{pair_file}-{timeframe}-funding_rate.feather"

    fr = pd.read_feather(path)
    fr["date"] = pd.to_datetime(fr["date"], utc=True)
    fr = fr.set_index("date").sort_index()
    funding = fr["open"].rename("funding_rate")

    # Объединяем индексы funding (8h) и df (1h), ffill на объединённой сетке,
    # затем обрезаем до df_index — корректно переносит "последнее известное"
    # значение funding на каждый 1h-бар без заглядывания вперёд.
    union_idx = funding.index.union(df_index)
    funding = funding.reindex(union_idx).sort_index().ffill()
    return funding.reindex(df_index)


def compute(
    df: pd.DataFrame,
    horizon: int = 24,
    userdata_dir: str = "/home/dev/trade/user-data-ai",
    pair: str = "BTC/USDT:USDT",
    exchange: str = "binance",
    timeframe: str = "1h",
    **kwargs,
) -> pd.Series:
    """
    funding_now[t]        = последнее известное settlement-значение на момент t
    funding_future_avg[t] = mean(funding_rate[t+1..t+horizon])  (future)
    target[t] = funding_future_avg[t] − funding_now[t]
    """
    funding = _load_funding_rate(userdata_dir, pair, df.index, exchange, timeframe)

    funding_future_avg = funding.rolling(horizon).mean().shift(-horizon)
    target = funding_future_avg - funding

    target.iloc[-horizon:] = np.nan
    return target.rename(f"funding_delta_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int = 24,
    userdata_dir: str = "/home/dev/trade/user-data-ai",
    pair: str = "BTC/USDT:USDT",
    exchange: str = "binance",
    timeframe: str = "1h",
    **kwargs,
) -> pd.Series:
    """
    Past-only: текущее (последнее известное) значение funding_rate.
    Гипотеза mean-reversion: высокий текущий funding → ожидаем ОТРИЦАТЕЛЬНЫЙ
    target (будущий funding снизится к норме) → IC отрицательный.
    """
    funding = _load_funding_rate(userdata_dir, pair, df.index, exchange, timeframe)
    return funding.rename("funding_rate_now")
