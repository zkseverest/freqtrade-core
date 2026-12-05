"""
Группа time: календарные фичи (циклические sin/cos + бинарные сессии).

✅ ВАЛИДИРОВАНО — АНЛОК (исследование Double Target, 2026-06, журнал
   user-data-ai/strategies/PPRFreqAI_1h_ATR_DT.md). Для PPR + fwd_sharpe (1h, 5 пар) добавление
   этой группы к impulse-25 дало +8.8% к IC направления (0.167→0.181) и +72% к IC магнитуды
   (0.081→0.139), кросс-парно (выросли 4/5 пар). Сильнейшая фича — hours_to_friday_8utc (5/5 пар).
   Брать всю группу (~8 фич); 2 фичи недостаточно. Лучший признаковый рычаг во всём DT-цикле.
   ➕ DT-A (atr_ratio): `time` — ещё и кросс-парно сильнейший предсказатель atr_ratio (5/5 пар,
   hours_to_friday_8utc + is_sunday), поэтому база impulse-25+time уже даёт IC(atr_ratio)≈0.51
   «из коробки» — отдельная vol-группа сверху не нужна. Журнал PPRFreqAI_1h_ATR_DT_A.md.
"""
import numpy as np
import pandas as pd

GROUP = "time"


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    idx = df.index

    hour = idx.hour
    dow = idx.dayofweek
    dom = idx.day
    month = idx.month

    # Циклические признаки (sin/cos) — для непрерывности 23h→0h
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    out["dom_sin"] = np.sin(2 * np.pi * dom / 31)
    out["dom_cos"] = np.cos(2 * np.pi * dom / 31)
    out["month_sin"] = np.sin(2 * np.pi * month / 12)
    out["month_cos"] = np.cos(2 * np.pi * month / 12)

    # Бинарные торговые сессии (UTC)
    out["is_asia"] = ((hour >= 0) & (hour < 8)).astype(int)
    out["is_europe"] = ((hour >= 7) & (hour < 16)).astype(int)
    out["is_us"] = ((hour >= 13) & (hour < 22)).astype(int)
    out["is_overlap_eu_us"] = ((hour >= 13) & (hour < 16)).astype(int)

    # Дни недели
    out["is_weekend"] = (dow >= 5).astype(int)
    out["is_monday"] = (dow == 0).astype(int)
    out["is_friday"] = (dow == 4).astype(int)
    out["is_sunday"] = (dow == 6).astype(int)   # гипотеза: воскресенье — манипуляции (низкая ликвидность)

    # Часы до экспирации (Deribit — пятница 8 UTC)
    hours_to_fri = ((4 - dow) % 7) * 24 + (8 - hour)
    out["hours_to_friday_8utc"] = hours_to_fri % (7 * 24)

    # ── time×vol взаимодействие (ETH_Solo 2026-07: time — лучший НЕтривиальный
    # предиктор atr_ratio, 0.55 OOS; дать дереву явную сезонность, не только sin/cos) ──
    # Часы до ближайшего funding Binance (00/08/16 UTC), нормировано в [0,1]
    out["funding_dist"] = ((8 - hour % 8) % 8) / 8.0
    out["is_funding_hour"] = (hour % 8 == 0).astype(int)
    # Первый час торговой сессии (открытие Азии/Европы/США — всплеск волатильности)
    out["session_first_hour"] = np.isin(hour, [0, 7, 13]).astype(int)
    # Сезонность волатильности часа: средний (H-L)/C ЭТОГО часа за ~30 дней к общему
    # уровню за 30 дней (past-only, ratio → безразмерно, clip [0,3])
    absrng = ((df["high"] - df["low"]) / df["close"]).astype(float)
    hour_mean = absrng.groupby(list(hour)).transform(
        lambda s: s.rolling(30, min_periods=10).mean())
    base_mean = absrng.rolling(720, min_periods=240).mean()
    out["hour_vol_ratio"] = (hour_mean / base_mean.replace(0, np.nan)).clip(0.0, 3.0)

    return out
