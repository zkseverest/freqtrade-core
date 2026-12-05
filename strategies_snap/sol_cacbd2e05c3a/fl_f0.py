"""
Группа f0 — ТОЧНАЯ копия 15 инкумбент-признаков набора F0 (feature_keep tcp1), портированных
1:1 из цепочки v9/v15/v16/PPRFreqAI_1h_ATR, С СОХРАНЕНИЕМ обработки (норм ÷ATR/÷close + clip +
fillna + min_periods) — см. `analytics/feature_lab/INCUMBENT_REGISTRY.md` и Ошибка #30.

Цель: проверить, восстанавливает ли FL-версия с ПРАВИЛЬНОЙ обработкой деньги/IC набора F0
(гипотеза: money-FL стратегии S4clean/D5rk провалились из-за ПОТЕРИ этой обработки, а не идеи).

16-й признак F0 — `d_funding_mean_24` — требует ВНЕШНИХ данных (funding feather), на чистом
OHLCV невоспроизводим → эмитится отдельно в стратегии (`PPRFreqAI_TC_F0norm._add_funding`).

Все формулы past-only (lookahead-safe). build(df) ожидает df с колонками OHLCV + `date`
(для 1d-ресэмпла) и DatetimeIndex.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import talib.abstract as ta

GROUP = "f0"
EPS = 1e-9


def _daily_atr_pct(df: pd.DataFrame) -> np.ndarray:
    """1d_atr_pct (v15): ATR14 на дневном ресэмпле / close, clip(0,0.15). Lookahead-защита —
    resample('D').shift(1) + merge_asof(backward): берём ПРЕДЫДУЩУЮ закрытую дневную свечу."""
    if "date" not in df.columns:
        return np.zeros(len(df), dtype=float)
    d = (
        df[["date", "open", "high", "low", "close", "volume"]]
        .set_index("date").resample("D")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna().shift(1).reset_index()
    )
    out = pd.Series(0.0, index=range(len(df)))
    if not d.empty:
        d["_tmp"] = (ta.ATR(d, timeperiod=14) / (d["close"] + EPS)).clip(0.0, 0.15)
        merged = pd.merge_asof(
            df[["date"]].reset_index(drop=True).sort_values("date"),
            d[["date", "_tmp"]].sort_values("date"),
            on="date", direction="backward",
        )
        out = merged["_tmp"].fillna(0.0)
    return out.to_numpy(dtype=float)


def build(df: pd.DataFrame) -> pd.DataFrame:
    """15 признаков F0 с инкумбент-обработкой 1:1. Имена БЕЗ префикса `%-` (его добавит стратегия)."""
    out = pd.DataFrame(index=df.index)
    c, h, l = df["close"], df["high"], df["low"]
    atr14 = ta.ATR(df, timeperiod=14)

    # ── base.expand_basic (PPRFreqAI_1h_ATR:200/206) ──
    out["atr_pct_14"] = (atr14 / (c + EPS)).clip(0.0, 0.1)
    ema50 = ta.EMA(df, timeperiod=50)
    out["ema50_slope"] = ((ema50 - ema50.shift(20)) / (ema50 + EPS)).clip(-0.05, 0.05)

    # ── base.standard: тренд/структура/глобальный тренд (PPRFreqAI_1h_ATR:252/396/403/411) ──
    ema20 = ta.EMA(df, timeperiod=20)
    out["ema_cross_20_50"] = ((ema20 - ema50) / (c + EPS)).clip(-0.15, 0.15)
    rh168 = h.rolling(168, min_periods=60).max()
    rl168 = l.rolling(168, min_periods=60).min()
    out["pivot_high_dist_w"] = ((rh168 - c) / (atr14 + EPS)).clip(0.0, 60.0)
    out["pivot_low_dist_w"] = ((c - rl168) / (atr14 + EPS)).clip(0.0, 60.0)
    out["swing_position_w"] = ((c - rl168) / (rh168 - rl168 + EPS)).clip(0.0, 1.0)
    ema200 = ta.EMA(df, timeperiod=200)
    out["price_vs_ema200"] = ((c - ema200) / (atr14 + EPS)).clip(-15.0, 15.0)

    # ── v15.levels (PPRFreqAI_1h_ATR_v15:158/161/181) ──
    out["dist_week_high"] = ((rh168 - c) / (c + EPS)).clip(0.0, 0.5).fillna(0.0)
    out["dist_week_low"] = ((c - rl168) / (c + EPS)).clip(0.0, 0.5).fillna(0.0)
    scale = 10 ** np.floor(np.log10(c.abs().replace(0.0, EPS)))
    nearest = (c / scale).round() * scale
    out["round_number_dist"] = ((c - nearest) / (atr14 + EPS)).clip(-3.0, 3.0).fillna(0.0)

    # ── v16.strategy_metrics (PPRFreqAI_1h_ATR_v16:97/113/116/121) ──
    r = c.pct_change()
    std72 = r.rolling(72).std()
    out["sm_vov_72"] = (
        std72.rolling(72).std() / (std72.rolling(72).mean() + EPS)
    ).clip(0.0, 3.0).fillna(0.5)
    out["sm_ret_kurt_168"] = r.rolling(168, min_periods=60).kurt().clip(-3.0, 10.0).fillna(0.0)
    out["sm_ret_skew_168"] = r.rolling(168, min_periods=60).skew().clip(-3.0, 3.0).fillna(0.0)
    out["sm_win_rate_168"] = (r > 0).rolling(168, min_periods=60).mean().clip(0.0, 1.0).fillna(0.5)

    # ── v15.1d_atr_pct (ресэмпл D + shift1 + merge_asof) ──
    out["1d_atr_pct"] = _daily_atr_pct(df)

    # ── impulse-ядро F0 (PPRFreqAI_1h_ATR_v22_imp:45-59) — порт 1:1, обработка как в инкумбенте ──
    o = df["open"]
    atr5 = ta.ATR(df, timeperiod=5)
    atr20 = ta.ATR(df, timeperiod=20)
    out["mom_atr_3"] = ((c - c.shift(3)) / (atr14 + EPS)).clip(-10, 10)
    out["accel_3"] = (c.pct_change(3) - c.pct_change(3).shift(3)).clip(-0.3, 0.3)
    out["rsi_5"] = ta.RSI(df, timeperiod=5) / 100.0
    out["atr_spike_5_20"] = (atr5 / (atr20 + EPS)).clip(0, 5)
    out["vol_spike_3"] = (df["volume"] / (df["volume"].rolling(3).mean() + EPS)).clip(0, 10)
    dir_ = np.sign(c - o)
    streak = dir_ * (dir_.groupby((dir_ != dir_.shift()).cumsum()).cumcount() + 1)
    out["dir_streak"] = streak.clip(-8, 8)
    # инкумбент: только inf→nan, БЕЗ fillna (FreqAI обработает NaN на хвосте)
    for col in ("mom_atr_3", "accel_3", "rsi_5", "atr_spike_5_20", "vol_spike_3", "dir_streak"):
        out[col] = out[col].replace([np.inf, -np.inf], np.nan)

    return out
