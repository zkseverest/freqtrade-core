"""
Таргет: PPR-Native Structural + ADX-фильтр (REWORK 2).

Гипотеза: квартальная нестабильность σ в ppr_native_structural вызвана
сигналами в боковиках — там C1-барьеры выбиваются хаотично.
Фильтр ADX > threshold оставляет сигналы только в трендовых режимах,
где структурные уровни (prev_high/prev_low) предсказуемее.

Логика:
  Метка вычисляется так же как ppr_native_structural:
    +1 если TP_long  = close + tp_mult × C1_range пробит первым
    -1 если TP_short = close - tp_mult × C1_range пробит первым
     0 тайм-аут

  Затем: label[ADX < adx_threshold] = 0  (нет сигнала в боковике)

  Oracle: signal = 0 на отфильтрованных барах → нет трейда → нет PnL.
  Это эквивалентно "не торговать в режиме боковика".

Reference feature:
  Структурная позиция close в C1 (та же что в ppr_native_structural),
  но обнуляется при ADX < threshold → IC считается только на трендовых барах.
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

TARGET_TYPE = "regression"   # {-1, 0, +1} float
HORIZON_TYPE = "barrier"


def compute(
    df: pd.DataFrame,
    horizon: int,
    tp_mult: float = 3.0,
    adx_period: int = 14,
    adx_threshold: float = 25.0,
) -> pd.Series:
    """
    PPR-Native first-hit с ADX-гейтом.
    Сигналы только при ADX(adx_period) > adx_threshold.
    """
    close = df["close"].values
    high  = df["high"].values
    low   = df["low"].values

    # ADX — через pandas_ta, возвращает DataFrame
    adx_df  = ta.adx(df["high"], df["low"], df["close"], length=adx_period)
    adx_col = f"ADX_{adx_period}"
    adx_vals = adx_df[adx_col].values if adx_col in adx_df.columns else np.full(len(close), np.nan)

    n = len(close)
    labels = np.zeros(n, dtype=np.float32)

    for i in range(1, n - horizon):
        # ADX-гейт: пропустить бар если тренд слабый
        if np.isnan(adx_vals[i]) or adx_vals[i] <= adx_threshold:
            continue

        prev_h   = high[i - 1]
        prev_l   = low[i - 1]
        c1_range = prev_h - prev_l
        if c1_range <= 0:
            continue

        entry    = close[i]
        tp_long  = entry + tp_mult * c1_range
        sl_long  = prev_l
        tp_short = entry - tp_mult * c1_range
        sl_short = prev_h

        fh = high[i + 1: i + 1 + horizon]
        fl = low [i + 1: i + 1 + horizon]

        long_tp_hits  = np.where(fh >= tp_long)[0]
        long_sl_hits  = np.where(fl <= sl_long)[0]
        short_tp_hits = np.where(fl <= tp_short)[0]
        short_sl_hits = np.where(fh >= sl_short)[0]

        long_tp_idx  = long_tp_hits[0]  if len(long_tp_hits)  else horizon
        long_sl_idx  = long_sl_hits[0]  if len(long_sl_hits)  else horizon
        short_tp_idx = short_tp_hits[0] if len(short_tp_hits) else horizon
        short_sl_idx = short_sl_hits[0] if len(short_sl_hits) else horizon

        long_hit  = long_tp_idx  < long_sl_idx
        short_hit = short_tp_idx < short_sl_idx

        if long_hit and (not short_hit or long_tp_idx <= short_tp_idx):
            labels[i] = 1.0
        elif short_hit:
            labels[i] = -1.0

    target = pd.Series(labels, index=df.index)
    target.iloc[0] = np.nan
    target.iloc[-horizon:] = np.nan
    return target.rename(f"ppr_adx{adx_threshold}_h{horizon}_k{tp_mult}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int,
    tp_mult: float = 3.0,
    adx_period: int = 14,
    adx_threshold: float = 25.0,
    **kwargs,
) -> pd.Series:
    """
    Структурная позиция close в C1, обнулённая при слабом тренде.
    IC считается только на барах где ADX > threshold.
    """
    prev_high = df["high"].shift(1)
    prev_low  = df["low"].shift(1)
    c1_range  = (prev_high - prev_low).replace(0, np.nan)
    feat = (df["close"] - prev_low) / c1_range - 0.5

    adx_df  = ta.adx(df["high"], df["low"], df["close"], length=adx_period)
    adx_col = f"ADX_{adx_period}"
    if adx_col in adx_df.columns:
        feat = feat.where(adx_df[adx_col] > adx_threshold, other=0.0)

    return feat.clip(-2.0, 2.0).rename(f"ppr_c1_pos_adx{adx_threshold}")
