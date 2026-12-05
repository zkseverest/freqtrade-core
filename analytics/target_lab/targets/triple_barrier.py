"""
Таргет: Triple Barrier — 3-классовая метка по Lopez de Prado.

Логика:
  Для каждого бара строим два барьера вокруг цены входа:
    TP_long  = entry + TP_K × ATR   (барьер вверх)
    TP_short = entry - TP_K × ATR   (барьер вниз)
  В окне следующих N баров смотрим что произошло первым:
    +1.0  →  high[t+1..t+N] >= TP_long   (лонг отработал)
    -1.0  →  low[t+1..t+N]  <= TP_short  (шорт отработал)
     0.0  →  ничего не сработало (тайм-аут, боковик)

Семантика для oracle_regression (threshold_std=0.5):
  std({-1,0,+1}) ≈ 0.8 → threshold ≈ 0.4
  Торгует только на ±1 случаях, пропускает 0 (нет движения).
  Это точная семантика Triple Barrier: не торговать в боковике.

Для FreqAI реализуется как 3 бинарных таргета (обход бага классификатора):
  &-cls_up / &-cls_flat / &-cls_down

⚠️ Tradability-метрика для этого таргета не несёт прямого смысла
   (abs({-1,0,1}) / max_future_move → не return-magnitude).
   Смотреть только Oracle Sharpe, WR, IC, Stability.
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

TARGET_TYPE = "regression"   # 3-class encoded as {-1, 0, +1} float
HORIZON_TYPE = "barrier"


def compute(
    df: pd.DataFrame,
    horizon: int,
    TP_K: float = 2.0,
    atr_period: int = 14,
) -> pd.Series:
    """
    Triple Barrier label: +1 (long hit), -1 (short hit), 0 (timeout).
    horizon — окно поиска (в барах); ATR нормирует барьеры под волатильность.
    O(n) реализация через векторизованные argmax.
    """
    close  = df["close"].values
    high   = df["high"].values
    low    = df["low"].values
    atr    = ta.atr(df["high"], df["low"], df["close"], length=atr_period).values

    n = len(close)
    labels = np.zeros(n, dtype=np.float32)

    for i in range(n - horizon):
        a = atr[i]
        if np.isnan(a) or a <= 0:
            continue
        entry   = close[i]
        tp_up   = entry + TP_K * a
        tp_down = entry - TP_K * a

        fh = high[i + 1: i + 1 + horizon]
        fl = low [i + 1: i + 1 + horizon]

        up_hits = np.where(fh >= tp_up)[0]
        dn_hits = np.where(fl <= tp_down)[0]

        has_up = len(up_hits) > 0
        has_dn = len(dn_hits) > 0

        if has_up and (not has_dn or up_hits[0] < dn_hits[0]):
            labels[i] = 1.0
        elif has_dn:
            labels[i] = -1.0
        # else: 0.0 (timeout)

    target = pd.Series(labels, index=df.index)
    # первые atr_period баров невалидны (нет ATR)
    target.iloc[:atr_period] = np.nan
    # последние horizon баров невалидны (нет будущего окна)
    target.iloc[-(horizon):] = np.nan
    return target.rename(f"tb_N{horizon}_K{TP_K}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int,
    atr_period: int = 14,
    **kwargs,
) -> pd.Series:
    """
    Past-only: отклонение цены от EMA(horizon) нормированное на ATR.
    Положительное = выше EMA (потенциальный short), отрицательное = ниже (потенциальный long).
    Должно коррелировать с Triple Barrier: сильное отклонение → выше вероятность отработки.
    """
    ema = ta.ema(df["close"], length=horizon)
    atr = ta.atr(df["high"], df["low"], df["close"], length=atr_period)
    feat = (df["close"] - ema) / atr.replace(0, np.nan)
    return feat.rename(f"dist_ema{horizon}_atr{atr_period}")
