"""
Группа time: календарные фичи (циклические sin/cos + бинарные сессии).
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

    return out