"""
Группа swing_position: позиция цены в N-баровом rolling окне по high/low.
Это reference_feature таргета extrema_smoothed — прямой предиктор позиции в свинге.
[-1, 1]: -1 = у нижней границы окна (потенциальный минимум), +1 = у верхней.
"""
import numpy as np
import pandas as pd

GROUP = "swing_position"


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    atr14 = (df["high"] - df["low"]).rolling(14).mean().replace(0, np.nan)

    # Внутридневные/краткосрочные горизонты
    for n in [8, 12, 16, 24]:
        past_high = df["high"].rolling(n + 1).max()
        past_low = df["low"].rolling(n + 1).min()
        rng = (past_high - past_low).replace(0, np.nan)

        pos = 2.0 * (df["close"] - past_low) / rng - 1.0
        out[f"swing_pos_{n}"] = pos

        out[f"dist_to_high_{n}"] = (past_high - df["close"]) / atr14
        out[f"dist_to_low_{n}"] = (df["close"] - past_low) / atr14

    # Недельные / двухнедельные горизонты (weekly pivot = 120h, 2w = 240h на 1h TF)
    # pivot_high_dist_w / swing_position_w — фичи из топ-FI модели которые FL не видел
    for n in [48, 120, 240]:
        past_high = df["high"].rolling(n + 1).max()
        past_low = df["low"].rolling(n + 1).min()
        rng = (past_high - past_low).replace(0, np.nan)

        out[f"swing_pos_{n}"] = 2.0 * (df["close"] - past_low) / rng - 1.0
        out[f"dist_to_high_{n}"] = (past_high - df["close"]) / atr14
        out[f"dist_to_low_{n}"] = (df["close"] - past_low) / atr14

    return out
