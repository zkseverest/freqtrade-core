"""
Таргет: Trailing Stop + TP=2RR — реализованный R-multiple трейлинг-стоп сделки.

Гипотеза (саб-вариант экстремальных таргетов): вместо фиксированного TP/SL (как atr_hit_21)
симулируем трейлинг-стоп на основе ATR (chandelier-exit) с фиксированным потолком TP=tp_rr×R,
где R = trail_k×ATR — начальный риск. Лейбл = реализованный R-multiple на выходе:
  - TP достигнут первым            → +tp_rr (фиксированный потолок, например +2.0)
  - трейлинг-стоп выбит первым     → реализованный R на момент выхода, в [-1.0, +tp_rr]
  - горизонт истёк без выхода      → R по цене закрытия последнего бара горизонта (mark-to-market)

Логика трейлинга (direction='long'):
  entry = close[i],  R = trail_k×ATR(i),  stop0 = entry − R,  TP = entry + tp_rr×R
  На каждом следующем баре j:
    1) проверяем выход по уже установленному stop/TP (стоп проверяется первым — консервативно,
       при пересечении обоих уровней в одном баре считаем, что сработал стоп)
    2) затем подтягиваем стоп: stop = max(stop, max_high_so_far − R)  (chandelier-exit)
  Для direction='short' — зеркально (min_low_so_far, инвертированные знаки).

⚠️ Важное отличие от first-hit барьеров (atr_hit_21, ppr_native_structural):
  стоп ДВИЖЕТСЯ вслед за ценой → неблагоприятный путь до движения стопа не обязательно
  означает убыток (сделка может выйти в плюс по трейлингу даже не достигнув TP).
  Лейбл одновременно описывает и траекторию, и исход — это усложняет интерпретацию
  по сравнению с чистыми first-hit таргетами (см. предупреждение в отчёте Target Lab).
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

TARGET_TYPE = "regression"
HORIZON_TYPE = "barrier"


def compute(
    df: pd.DataFrame,
    horizon: int,
    direction: str = "long",
    trail_k: float = 1.0,
    tp_rr: float = 2.0,
    atr_period: int = 14,
) -> pd.Series:
    """
    Симуляция трейлинг-стопа бар-за-баром, O(n × horizon) — как в atr_hit_21.
    direction: 'long' | 'short'.
    Возвращает реализованный R-multiple, клипованный в [-1.0, tp_rr].
    """
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    atr = ta.atr(df["high"], df["low"], df["close"], length=atr_period).values

    n = len(close)
    labels = np.full(n, np.nan, dtype=np.float32)
    is_long = direction == "long"

    for i in range(n - horizon):
        a = atr[i]
        if np.isnan(a) or a <= 0:
            continue

        entry = close[i]
        risk = trail_k * a

        if is_long:
            stop = entry - risk
            tp = entry + tp_rr * risk
            extreme = high[i]
        else:
            stop = entry + risk
            tp = entry - tp_rr * risk
            extreme = low[i]

        exit_r = None
        for j in range(i + 1, i + 1 + horizon):
            h, l = high[j], low[j]

            if is_long:
                if l <= stop:
                    exit_r = (stop - entry) / risk
                    break
                if h >= tp:
                    exit_r = tp_rr
                    break
                extreme = max(extreme, h)
                stop = max(stop, extreme - risk)
            else:
                if h >= stop:
                    exit_r = (entry - stop) / risk
                    break
                if l <= tp:
                    exit_r = tp_rr
                    break
                extreme = min(extreme, l)
                stop = min(stop, extreme + risk)

        if exit_r is None:
            last_close = close[i + horizon]
            exit_r = (last_close - entry) / risk if is_long else (entry - last_close) / risk

        labels[i] = np.clip(exit_r, -1.0, tp_rr)

    target = pd.Series(labels, index=df.index)
    target.iloc[:atr_period] = np.nan
    target.iloc[-horizon:] = np.nan
    return target.rename(f"trail_r_{direction}_k{trail_k}_tp{tp_rr}_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int,
    direction: str = "long",
    atr_period: int = 14,
    **kwargs,
) -> pd.Series:
    """
    Past-only: моментум EMA20−EMA50, нормированный на ATR — proxy силы тренда на входе.
    Для direction='long' ожидаем положительную связь (продолжение тренда → больший
    реализованный R по трейлингу); для 'short' — обратную (учитывается знаком при анализе IC).
    """
    ema_fast = ta.ema(df["close"], length=20)
    ema_slow = ta.ema(df["close"], length=50)
    atr = ta.atr(df["high"], df["low"], df["close"], length=atr_period)
    feat = (ema_fast - ema_slow) / atr.replace(0, np.nan)
    return feat.rename(f"ema_cross_momentum_atr{atr_period}")
