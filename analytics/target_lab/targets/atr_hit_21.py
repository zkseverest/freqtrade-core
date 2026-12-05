"""
Таргет: Asymmetric ATR Barrier Hit — действующий таргет стратегии PPRFreqAI_1h_ATR (v9_filt / v11b).

Логика:
  Для каждого бара оцениваем ДВА исхода независимо:
    LONG:  TP = entry + TP_K × ATR(14),  SL = entry − SL_K × ATR(14)
    SHORT: TP = entry − TP_K × ATR(14),  SL = entry + SL_K × ATR(14)

  +1.0 → LONG  TP бьёт первым: high[t+1..t+N] ≥ entry+TP_K×ATR раньше low ≤ entry−SL_K×ATR
  −1.0 → SHORT TP бьёт первым: low[t+1..t+N] ≤ entry−TP_K×ATR раньше high ≥ entry+SL_K×ATR
   0.0 → тайм-аут: ни один TP не сработал (SL пробит раньше TP или горизонт истёк)

Параметры по умолчанию (gate_level=2 в v11b): TP_K=2.0, SL_K=1.0, N=12h
Дополнительные уровни v11b: TP_K=1.0/SL_K=0.5 (level 1), TP_K=3.0/SL_K=1.5 (level 3)

Доказательство взаимной исключительности {+1, −1}:
  Если +1: high достиг +TP_K×ATR, значит уже прошёл +SL_K×ATR (short SL, т.к. TP_K > SL_K).
  → short SL сработал ДО short TP → short_wins невозможен. QED.

⚠️ Tradability не интерпретируема для {−1,0,+1} — смотреть только Oracle Sharpe, IC, WR, Stability.
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

TARGET_TYPE = "regression"   # {−1, 0, +1} float — энкодинг как у triple_barrier (T07)
HORIZON_TYPE = "barrier"


def compute(
    df: pd.DataFrame,
    horizon: int = 12,
    TP_K: float = 2.0,
    SL_K: float = 1.0,
    atr_period: int = 14,
) -> pd.Series:
    """
    Асимметричный First-Hit таргет: TP=TP_K×ATR, SL=SL_K×ATR.
    +1 = long TP первым, −1 = short TP первым, 0 = тайм-аут.
    O(n) реализация через векторизованные np.where.
    """
    close = df["close"].values
    high  = df["high"].values
    low   = df["low"].values
    atr   = ta.atr(df["high"], df["low"], df["close"], length=atr_period).values

    n = len(close)
    labels = np.zeros(n, dtype=np.float32)

    for i in range(n - horizon):
        a = atr[i]
        if np.isnan(a) or a <= 0:
            continue
        entry = close[i]

        long_tp  = entry + TP_K * a   # +2 ATR (long profit target)
        long_sl  = entry - SL_K * a   # −1 ATR (long stop loss)
        short_tp = entry - TP_K * a   # −2 ATR (short profit target)
        short_sl = entry + SL_K * a   # +1 ATR (short stop loss)

        fh = high[i + 1: i + 1 + horizon]
        fl = low [i + 1: i + 1 + horizon]

        long_tp_hits  = np.where(fh >= long_tp)[0]
        long_sl_hits  = np.where(fl <= long_sl)[0]
        short_tp_hits = np.where(fl <= short_tp)[0]
        short_sl_hits = np.where(fh >= short_sl)[0]

        long_wins = (
            len(long_tp_hits) > 0
            and (len(long_sl_hits) == 0 or long_tp_hits[0] < long_sl_hits[0])
        )
        short_wins = (
            len(short_tp_hits) > 0
            and (len(short_sl_hits) == 0 or short_tp_hits[0] < short_sl_hits[0])
        )

        if long_wins:
            labels[i] = 1.0
        elif short_wins:
            labels[i] = -1.0
        # else: 0.0 (timeout или SL пробит раньше TP)

    target = pd.Series(labels, index=df.index)
    # первые atr_period баров невалидны (нет ATR)
    target.iloc[:atr_period] = np.nan
    # последние horizon баров невалидны (нет будущего окна)
    target.iloc[-horizon:] = np.nan
    return target.rename(f"atr_hit_tp{TP_K}_sl{SL_K}_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int = 12,
    atr_period: int = 14,
    **kwargs,
) -> pd.Series:
    """
    EMA-кросс нормированный на ATR: (EMA20 − EMA50) / ATR(14).
    Положительное → бычий импульс → ожидаем +1 (long TP).
    Отрицательное → медвежий импульс → ожидаем −1 (short TP).
    IC ожидается положительным: тренд-следование, не reversal.
    Для PPR (reversal): IC может быть отрицательным — нормально, abs(IC) используется в пороге.
    """
    ema_fast = ta.ema(df["close"], length=20)
    ema_slow = ta.ema(df["close"], length=50)
    atr      = ta.atr(df["high"], df["low"], df["close"], length=atr_period)
    feat     = (ema_fast - ema_slow) / atr.replace(0, np.nan)
    return feat.rename(f"ema_cross_momentum_atr{atr_period}")
