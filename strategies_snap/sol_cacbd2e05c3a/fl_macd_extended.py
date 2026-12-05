"""
Группа macd_extended: расширения MACD (дивергенции, ускорение, расстояния).
Базовый MACD в trend.py — здесь только производные.
Все фичи lookahead-safe (только rolling/shift положительный).
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

GROUP = "macd_extended"


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    c = df["close"]
    macd_df = ta.macd(c)
    if macd_df is None or macd_df.empty:
        return out

    macd_line = macd_df.iloc[:, 0]
    macd_hist = macd_df.iloc[:, 1]
    macd_signal = macd_df.iloc[:, 2]

    # --- Ускорение (вторая производная гистограммы) ---
    # Положительное → дивергенция усиливается, отрицательное → ослабевает
    out["hist_velocity"] = macd_hist.diff()
    out["hist_acceleration"] = macd_hist.diff().diff()

    # --- Расстояние от zero-line (нормированное на rolling std) ---
    macd_std = macd_line.rolling(50).std().replace(0, np.nan)
    out["macd_zscore_50"] = macd_line / macd_std
    out["signal_zscore_50"] = macd_signal / macd_std

    # --- Длительность текущей фазы (баров с последнего знакоперехода) ---
    sign_change_line = (np.sign(macd_line) != np.sign(macd_line.shift(1))).astype(int)
    sign_change_hist = (np.sign(macd_hist) != np.sign(macd_hist.shift(1))).astype(int)
    out["bars_since_macd_zero_cross"] = _bars_since(sign_change_line)
    out["bars_since_hist_flip"] = _bars_since(sign_change_hist)

    # --- Дивергенция: корреляция MACD с ценой за окно ---
    # Низкая/отрицательная → дивергенция (цена и MACD движутся в разные стороны)
    for w in [10, 20]:
        out[f"price_macd_corr_{w}"] = c.rolling(w).corr(macd_line)

    # --- Простой дивергенс-индикатор (разница нормированных направлений) ---
    # 1, если цена и MACD расходятся; 0, если согласованы
    price_dir = np.sign(c.diff(5))
    macd_dir = np.sign(macd_line.diff(5))
    out["divergence_5"] = (price_dir != macd_dir).astype(float)
    out["divergence_10"] = (np.sign(c.diff(10)) != np.sign(macd_line.diff(10))).astype(float)

    # --- Сила тренда через гистограмму ---
    # Накопленная сумма abs гистограммы — мера "энергии" тренда
    out["hist_energy_20"] = macd_hist.abs().rolling(20).mean()
    out["hist_persistence"] = (macd_hist.rolling(10).apply(
        lambda x: (np.sign(x) == np.sign(x.iloc[-1])).sum() / len(x), raw=False
    ))

    return out


def _bars_since(flag: pd.Series) -> pd.Series:
    """Возвращает кол-во баров с последнего True во flag (включительно)."""
    flag = flag.fillna(0).astype(int)
    idx = np.arange(len(flag))
    last_true = pd.Series(np.where(flag == 1, idx, np.nan), index=flag.index).ffill()
    return (idx - last_true.fillna(0)).astype(float)
