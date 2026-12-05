"""
Таргет: Stop-Survival — «выживаемость» лонг-сетапа PPR относительно структурного 2-барного стопа.

Гипотеза (пользователь, 2026-07-13): для лонга цена на ПЕРЕМЕННОМ горизонте (до достижения TP=2R
или таймаута) НЕ закрывается ниже стопа. Стоп имитирует PPR: минимум из двух баров (текущего и
предыдущего) минус отступ. Цель — проверить, обучается ли модель предсказывать выживаемость
робастно IS+OOS с IC СУЩЕСТВЕННО выше шума И выше волатильностного/структурного якоря (не тривиально).

Конструкция (direction='long'):
  entry = close[t]
  stop  = min(low[t], low[t-1]) − offset_k · ATR[t]     # 2-барный структурный стоп + отступ (в ATR)
  R     = entry − stop                                   # начальный риск
  TP    = entry + rr · R                                 # цель 2R (rr=2)
  окно  = бары [t+1 .. первое касание high≥TP  ЛИБО  таймаут horizon]
  margin = min по окну (close[j] − stop) / ATR[t]        # регрессия: >0 выжил, <0 стоп-аут

⚠️ АСИММЕТРИЯ НАМЕРЕННАЯ: стоп проверяется по ЗАКРЫТИЮ (close[j] < stop → стоп-аут), TP — по ВИКУ
   (high[j] ≥ TP → цель достигнута, окно закрыто). Это (а) реалистичное исполнение PPR — мягкий стоп
   по close, жёсткий лимит-TP; (б) единственный источник эджа сверх волатильности: close-vs-wick
   кодирует когорту «касание-и-разворот» (~30% исходов PPR 2RR по данным пользователя), которой НЕТ
   в чистой реализованной волатильности. Если эджа нет — таргет вырождается в ANCHOR (вола/размер стопа).

mode:
  'margin'  → непрерывный margin (регрессия; screen_v2-совместимо, богаче для Spearman-IC и
              квантильной регрессии López de Prado / Pardo: predicted α=0.1 квантиль margin > 0 = вход)
  'survive' → бинарь {0.0, 1.0} = (margin > 0) с сохранением NaN (для XGBoostClassifierSW)

Горизонт ПЕРЕМЕННЫЙ: параметр `horizon` = верхний cap (таймаут) в барах; фактическое окно короче,
если TP=2R достигнут раньше. Имя `horizon` (а не max_horizon) — чтобы screen_v2 корректно обрезал
хвост train на horizon баров (anti overlap-leak) и строил якорь past_ret_H.

Lookahead-дисциплина: compute() читает high/low/close[j] ТОЛЬКО при j>i (будущее окно, это и есть
лейбл). reference_feature использует лишь бары t и t-1 → past-only.
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

TARGET_TYPE = "regression"   # margin (float); binary survive = (margin > 0)
HORIZON_TYPE = "barrier"


def compute(
    df: pd.DataFrame,
    horizon: int = 48,
    offset_k: float = 0.1,
    rr: float = 2.0,
    atr_period: int = 14,
    direction: str = "long",
    mode: str = "margin",
    mask: str | None = None,
) -> pd.Series:
    """
    Адаптивная выживаемость до 2R/таймаута. O(n × horizon) явный цикл (паттерн atr_hit_21/trailing_stop_2rr).

    horizon  — верхний cap окна (таймаут) в барах.
    offset_k — отступ стопа ниже 2-барного минимума, в единицах ATR.
    rr       — кратность риска для TP (2.0 = цель 2R).
    direction— 'long' | 'short' (зеркально).
    mode     — 'margin' (регрессия) | 'survive' (бинарь {0,1}).
    mask     — None (все бары) | имя сигнала из analytics.signals (напр. 'ppr_long') → NaN вне маски.
    """
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    atr = ta.atr(df["high"], df["low"], df["close"], length=atr_period).values

    n = len(close)
    labels = np.full(n, np.nan, dtype=np.float32)
    is_long = direction == "long"

    # i >= 1 (нужен low[i-1]/high[i-1]); i < n - horizon (есть полное будущее окно)
    for i in range(1, n - horizon):
        a = atr[i]
        if np.isnan(a) or a <= 0:
            continue

        entry = close[i]
        if is_long:
            stop = min(low[i], low[i - 1]) - offset_k * a
            risk = entry - stop
            if risk <= 0:
                continue
            tp = entry + rr * risk
        else:
            stop = max(high[i], high[i - 1]) + offset_k * a
            risk = stop - entry
            if risk <= 0:
                continue
            tp = entry - rr * risk

        worst = np.inf  # минимум по окну (close − stop)/ATR (для long); зеркально для short
        for j in range(i + 1, i + 1 + horizon):
            cj = close[j]
            if is_long:
                d = (cj - stop) / a
                if d < worst:
                    worst = d
                if cj < stop:          # ЗАКРЫТИЕ ниже стопа → стоп-аут, окно закрыто
                    break
                if high[j] >= tp:      # достигли 2R по вику → позиция закрылась в плюс, окно закрыто
                    break
            else:
                d = (stop - cj) / a
                if d < worst:
                    worst = d
                if cj > stop:
                    break
                if low[j] <= tp:
                    break

        labels[i] = worst if np.isfinite(worst) else np.nan

    target = pd.Series(labels, index=df.index)
    target.iloc[:atr_period] = np.nan
    target.iloc[-horizon:] = np.nan

    if mode == "survive":
        valid = target.notna()
        target = (target > 0).astype(np.float32).where(valid)

    if mask:
        from signals import resolve_mask
        m = resolve_mask(mask, df)
        target = target.where(m)

    tag = f"stopsurv_{direction}_{mode}_off{offset_k}_rr{rr}_h{horizon}"
    return target.rename(tag)


def reference_feature(
    df: pd.DataFrame,
    offset_k: float = 0.1,
    atr_period: int = 14,
    direction: str = "long",
    **kwargs,
) -> pd.Series:
    """
    Past-only тавтология-якорь: размер начального риска R/ATR = (entry − stop)/ATR.
    Самый честный тривиальный предиктор выживаемости — «широкий стоп → выжил тривиально».
    Модель на всех фичах ДОЛЖНА бить этот якорь (+screen_v2 добавит vol_pct_200/past_ret_H/c1_pos/atr_pct),
    иначе таргет = геометрия размера стопа (вердикт ANCHOR).
    """
    close = df["close"]
    atr = ta.atr(df["high"], df["low"], df["close"], length=atr_period).replace(0, np.nan)
    if direction == "long":
        two_bar = pd.concat([df["low"], df["low"].shift(1)], axis=1).min(axis=1)
        stop = two_bar - offset_k * atr
        r_atr = (close - stop) / atr
    else:
        two_bar = pd.concat([df["high"], df["high"].shift(1)], axis=1).max(axis=1)
        stop = two_bar + offset_k * atr
        r_atr = (stop - close) / atr
    return r_atr.rename("stop_risk_atr")
