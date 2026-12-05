"""
Группа volume: OBV / MFI / CMF / volume ratios + спот-объём перп-пары.

СПОТ-ОБЪЁМ (опционально):
Если в df есть колонка 'vol_spot' (объём спотовой пары соответствующей перпу,
например BTC/USDT для BTC/USDT:USDT) — добавляются признаки спот-объёма и
ratio перп/спот. Колонка подмешивается upstream (cli.py через spot_userdata_dir,
аналогично funding_rate/open_interest в группе derivatives).
Если колонки нет — спот-признаки тихо пропускаются.

Обоснование (исследование 2025-05, корреляция спот↔перп объёмов):
- vol_spot z-score предсказывает ВОЛАТИЛЬНОСТЬ (IC 0.11–0.29, p<0.001 на всех парах)
- vol_spot z-score слабо предсказывает НАПРАВЛЕНИЕ (IC 0.05 BTC 4h, 0.06 DOGE 24h)
- ratio перп/спот z-score — детектор манипуляции: высокий ratio (перп>>спот)
  коррелирует с ПАДЕНИЕМ цены через 24h на DOGE (IC -0.058) и BAND (IC -0.028).
  Интерпретация: крупные шорты на перп без покупки спота → давление вниз.
"""
import pandas as pd
import pandas_ta as ta

GROUP = "volume"


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # OBV и его динамика — OBV кумулятивен и нестационарен (растёт со временем →
    # абсолютное значение невалидно на OOS). Заменяем голый OBV на rolling z-score;
    # изменения обрезаем от выбросов pct_change кумулятива (Ошибка #30).
    obv = ta.obv(df["close"], df["volume"])
    obv_mean = obv.rolling(100, min_periods=30).mean()
    obv_std = obv.rolling(100, min_periods=30).std()
    out["obv_zscore_100"] = ((obv - obv_mean) / (obv_std + 1e-9)).clip(-4.0, 4.0)
    out["obv_change_10"] = obv.pct_change(10).clip(-5.0, 5.0)
    out["obv_change_50"] = obv.pct_change(50).clip(-5.0, 5.0)

    # MFI (волатильный + объёмный momentum)
    for p in [14, 28]:
        out[f"mfi_{p}"] = ta.mfi(df["high"], df["low"], df["close"], df["volume"], length=p)

    # CMF (Chaikin Money Flow)
    for p in [20, 50]:
        out[f"cmf_{p}"] = ta.cmf(df["high"], df["low"], df["close"], df["volume"], length=p)

    # Volume ratio (текущий объём vs средний)
    for p in [20, 50, 100]:
        out[f"vol_ratio_{p}"] = df["volume"] / df["volume"].rolling(p).mean()

    # Volume z-score
    for p in [50, 100]:
        mean = df["volume"].rolling(p).mean()
        std = df["volume"].rolling(p).std()
        out[f"vol_zscore_{p}"] = (df["volume"] - mean) / std

    # EOM (Ease of Movement)
    eom = ta.eom(df["high"], df["low"], df["close"], df["volume"], length=14)
    if eom is not None:
        out["eom_14"] = eom

    # --- Спот-объём перп-пары (опционально, если подмешан vol_spot) ---
    if "vol_spot" in df.columns:
        out = pd.concat([out, _build_spot_features(df)], axis=1)

    return out


def _build_spot_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Признаки спот-объёма и ratio перп/спот.
    Ожидает колонки df['vol_spot'] (спот) и df['volume'] (перп).
    Все признаки нормализованы (z-score / ratio) — переносимы между парами,
    что критично для мультипарного обучения с раздельными моделями.
    """
    out = pd.DataFrame(index=df.index)
    spot = df["vol_spot"]
    perp = df["volume"]

    # Спот z-score (предиктор волатильности — главный валидированный сигнал)
    for p in [48, 100]:
        mean = spot.rolling(p).mean()
        std = spot.rolling(p).std()
        out[f"vol_spot_zscore_{p}"] = (spot - mean) / (std + 1e-9)

    # Спот ratio (текущий спот-объём vs средний)
    for p in [20, 50]:
        out[f"vol_spot_ratio_{p}"] = spot / (spot.rolling(p).mean() + 1e-9)

    # Сырое отношение перп/спот (уровень доминирования деривативов)
    ratio = perp / (spot + 1e-9)
    out["perp_spot_vol_ratio"] = ratio

    # Z-score ratio перп/спот — детектор манипуляции.
    # Высокое значение = перп>>спот → bearish сигнал на 24h (DOGE/BAND)
    for p in [48, 100]:
        mean = ratio.rolling(p).mean()
        std = ratio.rolling(p).std()
        out[f"perp_spot_ratio_zscore_{p}"] = (ratio - mean) / (std + 1e-9)

    # Спот OBV divergence: расхождение накопления спот vs движение цены
    obv_spot = ta.obv(df["close"], spot)
    out["obv_spot_change_10"] = obv_spot.pct_change(10)

    # --- VWAP со спота (если подмешаны спот-цены close_spot/high_spot/low_spot) ---
    if {"high_spot", "low_spot", "close_spot"}.issubset(df.columns):
        # Typical price спота = hlc3
        tp_spot = (df["high_spot"] + df["low_spot"] + df["close_spot"]) / 3
        perp_close = df["close"]
        eps = 1e-9
        # Rolling VWAP спота (накопление цена×объём / объём в окне)
        for p in [24, 48]:
            pv = (tp_spot * spot).rolling(p).sum()
            vv = spot.rolling(p).sum()
            vwap_spot = pv / (vv + eps)
            # Отклонение перп-цены от спот-VWAP (нормировано) — premium/discount
            out[f"perp_vs_spot_vwap_{p}"] = (perp_close - vwap_spot) / (vwap_spot + eps)
        # Спот basis: отклонение спот-close от спот-VWAP (внутренняя структура спота)
        pv24 = (tp_spot * spot).rolling(24).sum()
        vv24 = spot.rolling(24).sum()
        vwap_spot_24 = pv24 / (vv24 + eps)
        out["spot_close_vs_vwap_24"] = (df["close_spot"] - vwap_spot_24) / (vwap_spot_24 + eps)

    return out