"""
Группа impulse: короткогоризонтная (1-5 баров) импульсная динамика.

Мотивация: PPR — паттерн «импульс + разворот» на 1-3 свечах. Сам вход = импульсное
событие. ВСЕ существующие группы используют периоды ≥6-7 (momentum [7..50],
volatility [7,14,28], volume [14..]) → импульсный диапазон 1-5 отсутствует, кроме
голых return-лагов в `returns`. Индикатор периода 14 усредняет 14 часов и физически
не видит импульс на свече входа. RSI-3/5, ROC-3, ускорение momentum измеряют ровно
ту величину и истощение импульса, на которых PPR срабатывает.

Эмпирика: в v19 свипе `indicator_periods=[1,5]` дал лучший single-factor результат
(Calmar +158), но был похоронен по шумному Calmar на раздутом фичсете. Здесь —
честная переоценка по IC на чистом lean-наборе.

Lookahead: всё past-only (rolling/ewm/shift/pct_change на закрытом баре t). Shift не нужен,
HTF-ресэмпла нет → ошибка #21 не применима.

Широкий список (для конкурентного отбора в Feature Lab). Покрывает измерения:
  PRICE   — скорость/ускорение цены (roc_3/5, mom, acceleration)
  OSC     — быстрые осцилляторы (rsi_3/5, stoch_fast, cci_5, willr_5) — истощение
  VOL     — импульс волатильности (atr_5, atr_spike, range_expansion, rv_ratio)
  VOLUME  — всплеск объёма (vol_spike_3, vol_accel, vol_roc_3, mfi_5)
  CANDLE  — бар-уровень (body_expansion, dir_streak, range_velocity, wick_exhaustion)
  TREND   — быстрый тренд (ema3_dist, ema5_slope, ema3_8_cross)
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

GROUP = "impulse"


def _rsi(close: pd.Series, period: int) -> pd.Series:
    """EWM RSI без зависимостей (ta.rsi на period=3 нестабилен)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(com=period - 1, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(com=period - 1, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    c, h, l, o, v = df["close"], df["high"], df["low"], df["open"], df["volume"]
    eps = 1e-9
    atr14 = ta.atr(h, l, c, length=14).replace(0, np.nan)
    tr = (pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1)).max(axis=1)

    # ── PRICE: скорость и ускорение цены ────────────────────────────────────
    for n in [2, 3, 5]:
        out[f"roc_{n}"] = c.pct_change(n).clip(-0.3, 0.3)
        # ATR-нормированный импульс (направленный, в единицах ATR)
        out[f"mom_atr_{n}"] = ((c - c.shift(n)) / (atr14 + eps)).clip(-10, 10)
    # ускорение = 2-я производная (импульс ещё разгоняется или истощается)
    out["accel_3"] = (c.pct_change(3) - c.pct_change(3).shift(3)).clip(-0.3, 0.3)
    out["accel_5"] = (c.pct_change(5) - c.pct_change(5).shift(5)).clip(-0.3, 0.3)

    # ── OSC: быстрые осцилляторы (истощение импульса) ───────────────────────
    out["rsi_3"] = _rsi(c, 3) / 100.0
    out["rsi_5"] = _rsi(c, 5) / 100.0
    out["rsi_5_slope"] = (_rsi(c, 5) - _rsi(c, 5).shift(2)) / 100.0  # скорость RSI
    stoch = ta.stoch(h, l, c, k=5, d=3)
    if stoch is not None and not stoch.empty:
        out["stoch_fast_k5"] = stoch.iloc[:, 0] / 100.0
    # CCI на коротком периоде делит на крошечный MAD → выбросы до 1e4, клиппируем
    out["cci_5"] = ta.cci(h, l, c, length=5).clip(-400, 400)
    out["willr_5"] = ta.willr(h, l, c, length=5)

    # ── VOL: импульс волатильности (расширение/спайк) ───────────────────────
    atr5 = ta.atr(h, l, c, length=5)
    out["atr_pct_5"] = (atr5 / (c + eps)).clip(0, 0.1)
    out["atr_spike_5_20"] = (atr5 / (ta.atr(h, l, c, length=20) + eps)).clip(0, 5)   # коротк. vs базовая
    out["range_expansion"] = (tr / (tr.rolling(10).mean() + eps)).clip(0, 8)          # бар vs недавние
    rv5 = c.pct_change().rolling(5).std()
    out["rv_ratio_5_20"] = (rv5 / (c.pct_change().rolling(20).std() + eps)).clip(0, 5)

    # ── VOLUME: всплеск/ускорение объёма ────────────────────────────────────
    out["vol_spike_3"] = (v / (v.rolling(3).mean() + eps)).clip(0, 10)
    out["vol_roc_3"] = v.pct_change(3).clip(-1, 10)
    vr5 = v / (v.rolling(5).mean() + eps)
    out["vol_accel"] = (vr5 - vr5.shift(3)).clip(-5, 5)                                # ускорение объёма
    out["mfi_5"] = ta.mfi(h, l, c, v, length=5)
    # CVD-импульс: знаковый объём за 3 бара (направленное давление)
    signed_vol = np.sign(c - o) * v
    out["cvd_impulse_3"] = (signed_vol.rolling(3).sum() / (v.rolling(3).sum() + eps)).clip(-1, 1)

    # ── CANDLE: бар-уровень импульса ────────────────────────────────────────
    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    out["body_expansion_3"] = (body / (body.rolling(3).mean() + eps)).clip(0, 8)       # импульс-бар vs недавние
    out["range_velocity"] = (rng / (rng.shift(1) + eps)).clip(0, 8)
    # длина серии однонаправленных закрытий (импульсный разгон)
    dir_ = np.sign(c - o)
    streak = dir_ * (dir_.groupby((dir_ != dir_.shift()).cumsum()).cumcount() + 1)
    out["dir_streak"] = streak.clip(-8, 8)
    # истощение: верхний/нижний фитиль относительно тела (разворотный сигнал после разгона)
    out["wick_exhaustion_up"] = ((h - np.maximum(c, o)) / (body + eps)).clip(0, 10)
    out["wick_exhaustion_dn"] = ((np.minimum(c, o) - l) / (body + eps)).clip(0, 10)

    # ── TREND: быстрый тренд ────────────────────────────────────────────────
    ema3 = ta.ema(c, length=3)
    ema5 = ta.ema(c, length=5)
    ema8 = ta.ema(c, length=8)
    out["ema3_dist"] = ((c - ema3) / (c + eps)).clip(-0.15, 0.15)
    out["ema5_slope"] = ((ema5 - ema5.shift(3)) / (ema5 + eps)).clip(-0.1, 0.1)
    out["ema3_8_cross"] = ((ema3 - ema8) / (c + eps)).clip(-0.1, 0.1)

    out = out.replace([np.inf, -np.inf], np.nan)
    return out
