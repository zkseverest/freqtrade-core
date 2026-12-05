"""
Группа speed: реализованная скорость направленного движения (ATR-нормированная).

Контекст: Target Lab T15 (time_to_tp) показал, что простая волатильность (ATR/close)
лишь слабо объясняет скорость достижения профита (IC ≈ 0.06–0.07) — потому что ATR
измеряет амплитуду внутри бара, а не то, как быстро цена проходит НАПРАВЛЕННУЮ дистанцию
(чоппи-рынок может иметь высокий ATR при нулевом чистом смещении).

Эта группа — past-only прокси именно для "скорости прохождения дистанции":
чистое смещение close за N баров относительно ATR×N, и доля этого пути,
не съеденная разворотами (move efficiency, аналог Kaufman ER).
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

GROUP = "speed"


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    atr = ta.atr(df["high"], df["low"], df["close"], length=14).replace(0, np.nan)

    # Реализованная скорость направленного движения:
    # |чистое смещение close за N баров| / (ATR × N)
    # Высокое значение → цена быстро проходит дистанцию (короткое ожидаемое time-to-TP)
    # Низкое значение → боковик/чоппи (долгое или цензурированное time-to-TP)
    for n in [6, 12, 24]:
        net_move = (df["close"] - df["close"].shift(n)).abs()
        out[f"move_speed_atr_{n}"] = (net_move / (atr * n)).clip(0, 5.0)

    # Эффективность движения (аналог Kaufman Efficiency Ratio):
    # чистое смещение / суммарный пройденный путь (high-low) за N баров.
    # → 1.0 — чистый тренд без откатов (быстрое достижение цели в одну сторону)
    # → 0.0 — топчется на месте (путь пройден, но цель не приближается → цензура вероятнее)
    for n in [12, 24]:
        net_move = (df["close"] - df["close"].shift(n)).abs()
        path_len = (df["high"] - df["low"]).rolling(n).sum().replace(0, np.nan)
        out[f"move_efficiency_{n}"] = (net_move / path_len).clip(0, 1.0)

    return out
