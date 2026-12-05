"""
PPRFreqAI_1h_ATR — Price Pivot Reversal + FreqAI, PPR-Native Multi-Scale Target
================================================================================

Паттерн PPR (Price Pivot Reversal), 3-свечной разворот:

  LONG (бычий):
    C0 (n-2): любая свеча  ← C0-агностичный
    C1 (n-1): медвежья + low(C1) < low(C0)  — новый локальный минимум
    C2 (n):   бычья + close(C2) > high(C1) + low(C2) >= low(C1)

  SHORT (медвежий):
    C0 (n-2): любая свеча
    C1 (n-1): бычья + high(C1) > high(C0)  — новый локальный максимум
    C2 (n):   медвежья + close(C2) < low(C1) + high(C2) <= high(C1)

Вход: лимитный ордер @ close(C2), таймаут 4h.
SL:   структурный — prev_low (лонг) / prev_high (шорт) × (1 ± SL_OFFSET).
TP:   entry ± risk × rr_ratio.
Хард-экзит: max_trade_hours (4–36h, шаг 4h).

v11 — PPR-Native Multi-Scale Target (Ошибка #22 + структурная согласованность):

  SL = СТРУКТУРНЫЙ (за prev_low/prev_high) — соответствует реальной торговле.
  TP = K × C1_range = K × (prev_high − prev_low), три уровня:
    TP_1 = entry + 1.0 × C1_range  (минимальный импульс)
    TP_2 = entry + 2.0 × C1_range  (средний, rr≈2:1)
    TP_3 = entry + 3.0 × C1_range  (расширенный)

  Таргеты (6 total, TP/SL First-Hit в окне N свечей):
    &-tp_long_1, &-tp_long_2, &-tp_long_3  — лонг уровни 1/2/3
    &-tp_short_1, &-tp_short_2, &-tp_short_3 — шорт уровни 1/2/3

  Почему C1_range лучше ATR:
    - ATR = средняя волатильность (внешняя мера)
    - C1_range = размер именно ЭТОГО паттерна (внутренняя мера)
    - Для PPR логично: откат должен быть пропорционален развороту C1
    - При entry ≈ prev_high: risk = entry − prev_low ≈ C1_range → прямое соответствие
    - Модель обучается предсказывать TP по структуре паттерна, а не по ATR

  Настройка в конфиге через freqai.target_params:
    "N": 12               — горизонт (свечей)
    "target_level": 2     — уровень для gate (1, 2 или 3)

Условия входа:
  Лонг:  ppr_long  AND  &-tp_long_{level}  > min_win_prob_long  AND  do_predict=1
  Шорт:  ppr_short AND  &-tp_short_{level} > min_win_prob_short AND  do_predict=1
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import DecimalParameter, IntParameter, IStrategy, stoploss_from_absolute

logger = logging.getLogger(__name__)


class PPRFreqAI_1h_ATR_bot16(IStrategy):
    """PPR 3-свечной разворот + FreqAI ATR-нормализованный return, 1h таймфрейм."""

    # ─────────────────────────────────────────────────────────────────────────
    # БАЗОВЫЕ ПАРАМЕТРЫ
    # ─────────────────────────────────────────────────────────────────────────

    timeframe = "1h"
    process_only_new_candles = True
    startup_candle_count: int = 200

    can_short = True
    position_adjustment_enable = False

    stoploss = -0.10
    minimal_roi = {"0": 100}

    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False
    use_custom_stoploss = True
    trailing_stop = False

    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }
    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    # ─────────────────────────────────────────────────────────────────────────
    # ПАРАМЕТРЫ СТРАТЕГИИ
    # ─────────────────────────────────────────────────────────────────────────

    SL_OFFSET: float = 0.001

    rr_ratio = DecimalParameter(1.5, 3.0, default=2.0, decimals=1, space="sell")

    # TP/SL First-Hit: пороги — это P(TP первым) от 0.5 (рандом) до 0.9 (очень уверенно).
    min_win_prob_long  = DecimalParameter(0.50, 0.85, default=0.60, decimals=2, space="buy")
    min_win_prob_short = DecimalParameter(0.50, 0.85, default=0.60, decimals=2, space="buy")

    max_trade_hours = IntParameter(
        low=4, high=36, default=28, step=4, space="sell", optimize=True, load=True
    )

    plot_config = {
        "main_plot": {},
        "subplots": {
            "PPR": {
                "ppr_long_mark":  {"color": "green", "type": "bar"},
                "ppr_short_mark": {"color": "red",   "type": "bar"},
            },
            "ML_L1": {
                "&-tp_long_1":  {"color": "#4caf50"},
                "&-tp_short_1": {"color": "#f44336"},
            },
            "ML_L2": {
                "&-tp_long_2":  {"color": "#1e88e5"},
                "&-tp_short_2": {"color": "#0d47a1"},
            },
            "ML_L3": {
                "&-tp_long_3":  {"color": "#9c27b0"},
                "&-tp_short_3": {"color": "#4a148c"},
            },
        },
    }

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        self.trade_data: Dict[Any, Dict[str, Any]] = {}

    # ─────────────────────────────────────────────────────────────────────────
    # ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _supertrend(
        df: DataFrame, period: int = 10, mult: float = 3.0
    ) -> tuple[pd.Series, pd.Series]:
        """Векторизованный SuperTrend. Возвращает (line, direction): +1 бычий, -1 медвежий."""
        atr = ta.ATR(df, timeperiod=period)
        hl2 = (df["high"] + df["low"]) / 2.0

        upper_arr = (hl2 + mult * atr).values
        lower_arr = (hl2 - mult * atr).values
        closes    = df["close"].values
        n         = len(closes)

        st_vals  = np.full(n, np.nan, dtype=np.float64)
        dir_vals = np.zeros(n, dtype=np.float64)
        st_vals[0]  = lower_arr[0] if not np.isnan(lower_arr[0]) else 0.0
        dir_vals[0] = 1.0

        for i in range(1, n):
            if np.isnan(upper_arr[i]) or np.isnan(lower_arr[i]):
                st_vals[i]  = st_vals[i - 1]
                dir_vals[i] = dir_vals[i - 1]
                continue

            prev_st = st_vals[i - 1]
            if dir_vals[i - 1] == 1.0:
                curr = max(lower_arr[i], prev_st) if not np.isnan(prev_st) else lower_arr[i]
                if closes[i] >= curr:
                    st_vals[i], dir_vals[i] = curr, 1.0
                else:
                    st_vals[i], dir_vals[i] = upper_arr[i], -1.0
            else:
                curr = min(upper_arr[i], prev_st) if not np.isnan(prev_st) else upper_arr[i]
                if closes[i] <= curr:
                    st_vals[i], dir_vals[i] = curr, -1.0
                else:
                    st_vals[i], dir_vals[i] = lower_arr[i], 1.0

        return pd.Series(st_vals, index=df.index), pd.Series(dir_vals, index=df.index)

    # ─────────────────────────────────────────────────────────────────────────
    # ИНФОРМАЦИОННЫЕ ПАРЫ
    # ─────────────────────────────────────────────────────────────────────────

    def informative_pairs(self) -> list:
        return [(pair, "4h") for pair in self.dp.current_whitelist()]

    # ─────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING (expand_all / expand_basic отключены)
    # ─────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        """Отключено: все фичи в feature_engineering_standard."""
        return dataframe

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Cross-asset фичи: вызываются для main pair + каждой из include_corr_pairlist.
        Эти 5 фич получают пара-специфичный суффикс в имени колонки → каждая модель
        видит momentum/volatility/trend BTC, ETH, SOL дополнительно к своим.

        ВАЖНО: сигнатура metadata: dict обязательна — без неё FreqAI молча игнорирует метод.
        """
        if dataframe.empty:
            return dataframe

        c   = dataframe["close"]
        eps = 1e-9

        # Universal momentum/trend/volatility features — работают на любой паре
        dataframe["%-rsi_14"]       = ta.RSI(dataframe, timeperiod=14) / 100.0
        dataframe["%-atr_pct_14"]   = (ta.ATR(dataframe, timeperiod=14) / (c + eps)).clip(0.0, 0.1)
        dataframe["%-roc_12"]       = dataframe["close"].pct_change(12).clip(-0.3, 0.3).fillna(0.0)

        ema20 = ta.EMA(dataframe, timeperiod=20)
        ema50 = ta.EMA(dataframe, timeperiod=50)
        dataframe["%-ema20_dist"]   = ((c - ema20) / (c + eps)).clip(-0.15, 0.15)
        dataframe["%-ema50_slope"]  = ((ema50 - ema50.shift(20)) / (ema50 + eps)).clip(-0.05, 0.05)

        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING — standard (17 нормализованных признаков)
    # ─────────────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        v8 — STRUCTURAL S1 FEATURES + ppr_marks + slope enhancements.

        Группы (main pair):
          Тренд (5):         ema_cross_20_50, supertrend_dir, 4h_trend,
                             ema50_slope_main, ema50_slope_accel
          Осцилляторы (2):   bb_pos_20, dist_vwap
          Волатильность (4): bb_width_20, 1d_atr_pct, atr_ratio, atr_percentile
          Объём (2):         vol_spike, body_ratio
          Контекст (2):      hour_sin, hour_cos
          PPR-структура (6): ppr_long_mark, ppr_short_mark,
                             ppr_push_body, ppr_pull_ratio,
                             ppr_reversal_close_long, ppr_reversal_close_short
          Свечная структура (2): upper_wick_ratio, lower_wick_ratio
          Структура рынка (3): pivot_high_dist, pivot_low_dist, swing_position
          Глобальный тренд (2): price_vs_ema200, market_phase
          PPR-зона (1):      dist_range_200

        В expand_basic (cross-asset для main + BTC/ETH/SOL):
          rsi_14, atr_pct_14, ema20_dist, ema50_slope, roc_12
        """
        if dataframe.empty:
            return dataframe

        c   = dataframe["close"]
        h   = dataframe["high"]
        l   = dataframe["low"]
        o   = dataframe["open"]
        eps = 1e-9

        # ── 1. ТРЕНД ─────────────────────────────────────────────────────────
        # ema20_dist, ema50_slope перенесены в feature_engineering_expand_basic
        ema20 = ta.EMA(dataframe, timeperiod=20)
        ema50 = ta.EMA(dataframe, timeperiod=50)

        dataframe["%-ema_cross_20_50"] = ((ema20 - ema50) / (c + eps)).clip(-0.15, 0.15)
        _, st_dir = self._supertrend(dataframe, period=10, mult=3.0)
        dataframe["%-supertrend_dir"]  = st_dir

        pair  = metadata.get("pair", "")
        h4_df = self.dp.get_pair_dataframe(pair, "4h")
        if not h4_df.empty:
            h4     = h4_df.copy()
            h4_e20 = ta.EMA(h4, timeperiod=20)
            h4_e50 = ta.EMA(h4, timeperiod=50)
            h4["%-4h_trend"] = np.where(
                h4["close"] > h4_e20,
                np.where(h4["close"] > h4_e50, 1.0, 0.5),
                0.0,
            )
            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                h4[["date", "%-4h_trend"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            dataframe["%-4h_trend"] = dataframe["%-4h_trend"].fillna(0.0)
        else:
            dataframe["%-4h_trend"] = 0.0

        # ── 2. ОСЦИЛЛЯТОРЫ / MEAN-REVERSION ──────────────────────────────────
        # rsi_14 перенесён в feature_engineering_expand_basic

        bb = ta.BBANDS(dataframe, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
        dataframe["%-bb_pos_20"] = (
            (c - bb["lowerband"]) / (bb["upperband"] - bb["lowerband"] + eps)
        ).clip(0.0, 1.0)

        typical = (dataframe["high"] + dataframe["low"] + c) / 3.0
        vwap20  = (
            (typical * dataframe["volume"]).rolling(20, min_periods=5).sum()
            / (dataframe["volume"].rolling(20, min_periods=5).sum() + eps)
        )
        dataframe["%-dist_vwap"]    = ((c - vwap20) / (c + eps)).clip(-0.15, 0.15)

        # ichi_tk_diff убран: нестабильно важна по FI

        # ── 3. ВОЛАТИЛЬНОСТЬ ──────────────────────────────────────────────────
        # atr_pct_14 перенесён в feature_engineering_expand_basic

        dataframe["%-bb_width_20"] = (
            (bb["upperband"] - bb["lowerband"]) / (bb["middleband"] + eps)
        ).clip(0.0, 0.2)

        d = (
            dataframe[["date", "open", "high", "low", "close", "volume"]]
            .set_index("date").resample("D")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna().reset_index()
        )
        if not d.empty:
            d["%-1d_atr_pct"] = (
                ta.ATR(d, timeperiod=14) / (d["close"] + eps)
            ).clip(0.0, 0.15)
            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                d[["date", "%-1d_atr_pct"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            dataframe["%-1d_atr_pct"] = dataframe["%-1d_atr_pct"].fillna(0.0)
        else:
            dataframe["%-1d_atr_pct"] = 0.0

        # ── 4. ОБЪЁМ / МИКРОСТРУКТУРА ─────────────────────────────────────────
        vol_ma20 = dataframe["volume"].rolling(20, min_periods=5).mean() + eps

        dataframe["%-vol_spike"]  = (dataframe["volume"] / vol_ma20).clip(0.0, 10.0)
        # close_pct убран: низкий FI, заменён roc_12 (более информативный горизонт)

        candle_range = dataframe["high"] - dataframe["low"] + eps
        body         = abs(dataframe["close"] - dataframe["open"])
        dataframe["%-body_ratio"] = (body / candle_range).clip(0.0, 1.0)

        # ── 5. КОНТЕКСТ ───────────────────────────────────────────────────────
        hour = dataframe["date"].dt.hour.astype(float)
        dataframe["%-hour_sin"] = np.sin(hour * 2.0 * np.pi / 24.0)
        dataframe["%-hour_cos"] = np.cos(hour * 2.0 * np.pi / 24.0)
        # ppr_c1_body убран: низкий FI, заменяется ppr_strength и c2_c1_ratio

        # ── 6. STRUCTURAL: PPR-маркеры + ключевая структура (v9) ────────────
        # Маркеры PPR — критично для sample_weight механизма (×5 в патче модели)
        prev_close = c.shift(1)
        prev_open  = o.shift(1)
        prev_high  = h.shift(1)
        prev_low   = l.shift(1)
        prev2_high = h.shift(2)
        prev2_low  = l.shift(2)

        ppr_long_mask = (
            (prev_close < prev_open) & (prev_low < prev2_low) &
            (c > o) & (c > prev_high) & (l >= prev_low)
        )
        ppr_short_mask = (
            (prev_close > prev_open) & (prev_high > prev2_high) &
            (c < o) & (c < prev_low) & (h <= prev_high)
        )
        dataframe["%-ppr_long_mark"]  = ppr_long_mask.astype(float)
        dataframe["%-ppr_short_mark"] = ppr_short_mask.astype(float)

        # Reversal close — единственная сильная структурная фича из v8 (FI #9)
        c1_range = (prev_high - prev_low + eps)
        dataframe["%-ppr_reversal_close_long"]  = (
            (c - prev_high) / c1_range
        ).clip(-2.0, 2.0)
        dataframe["%-ppr_reversal_close_short"] = (
            (prev_low - c) / c1_range
        ).clip(-2.0, 2.0)

        # v8 убраны как слабые по FI: ppr_push_body (#38), ppr_pull_ratio (#34)

        # ── 7. СВЕЧНАЯ АСИММЕТРИЯ (C2) — single combined feature (v9) ────────
        # Объединение upper/lower wick в одну направленную фичу [-1..+1]:
        #   +1 = bullish rejection (длинная нижняя тень, нет верхней)
        #   -1 = bearish rejection (длинная верхняя тень, нет нижней)
        #    0 = симметрично или нет теней
        candle_range_full = (h - l + eps)
        body_top    = np.maximum(c, o)
        body_bottom = np.minimum(c, o)
        upper_wick  = (h - body_top).clip(lower=0.0)
        lower_wick  = (body_bottom - l).clip(lower=0.0)
        total_wicks = upper_wick + lower_wick + eps
        dataframe["%-wick_asymmetry"] = ((lower_wick - upper_wick) / total_wicks).clip(-1.0, 1.0)

        # v8 убраны upper_wick_ratio (#22), lower_wick_ratio (#36) → заменены

        # ── 8. ВОЛАТИЛЬНОСТЬ — продвинутая ───────────────────────────────────
        atr14 = ta.ATR(dataframe, timeperiod=14)
        dataframe["%-atr_ratio"]      = (atr14 / (c + eps)).clip(0.0, 0.1)
        dataframe["%-atr_percentile"] = atr14.rolling(50, min_periods=20).rank(pct=True).fillna(0.5)

        # ── 9. СТРУКТУРА РЫНКА: пивоты дневные (24h) + недельные (168h) ─────
        # 24h = полный торговый день для крипты (24/7), 168h = неделя
        rolling_high_24  = h.rolling(24,  min_periods=12).max()
        rolling_low_24   = l.rolling(24,  min_periods=12).min()
        rolling_high_168 = h.rolling(168, min_periods=60).max()
        rolling_low_168  = l.rolling(168, min_periods=60).min()

        dataframe["%-pivot_high_dist_d"] = ((rolling_high_24  - c) / (atr14 + eps)).clip(0.0, 30.0)
        dataframe["%-pivot_low_dist_d"]  = ((c - rolling_low_24)  / (atr14 + eps)).clip(0.0, 30.0)
        dataframe["%-pivot_high_dist_w"] = ((rolling_high_168 - c) / (atr14 + eps)).clip(0.0, 60.0)
        dataframe["%-pivot_low_dist_w"]  = ((c - rolling_low_168) / (atr14 + eps)).clip(0.0, 60.0)

        # Swing position: где close в диапазоне (0=дно, 1=верх)
        dataframe["%-swing_position_d"]  = (
            (c - rolling_low_24)  / (rolling_high_24  - rolling_low_24  + eps)
        ).clip(0.0, 1.0)
        dataframe["%-swing_position_w"]  = (
            (c - rolling_low_168) / (rolling_high_168 - rolling_low_168 + eps)
        ).clip(0.0, 1.0)

        # v8 убраны: dist_range_200 (#37, слабая), swing_position 20h → 24h+168h

        # ── 10. ГЛОБАЛЬНЫЙ ТРЕНД (EMA200 + Market Phase) ────────────────────
        ema200 = ta.EMA(dataframe, timeperiod=200)
        dataframe["%-price_vs_ema200"] = ((c - ema200) / (atr14 + eps)).clip(-15.0, 15.0)

        # Market phase: знак цена-vs-EMA200(1d) — ресэмпл из 1H
        d_phase = (
            dataframe[["date", "close"]]
            .set_index("date").resample("D")
            .agg({"close": "last"}).dropna().reset_index()
        )
        if len(d_phase) > 5:
            d_phase["ema200_1d"] = d_phase["close"].ewm(span=200, min_periods=10).mean()
            d_phase["%-market_phase"] = np.where(
                d_phase["close"] > d_phase["ema200_1d"], 1.0,
                np.where(d_phase["close"] < d_phase["ema200_1d"], -1.0, 0.0)
            )
            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                d_phase[["date", "%-market_phase"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            dataframe["%-market_phase"] = dataframe["%-market_phase"].fillna(0.0)
        else:
            dataframe["%-market_phase"] = 0.0

        # ── 11. SLOPE EMA50 (v9: убран accel как слабый FI #39) ─────────────
        ema50 = ta.EMA(dataframe, timeperiod=50)
        slope_short = ((ema50 - ema50.shift(10)) / (ema50 + eps)).clip(-0.05, 0.05)
        dataframe["%-ema50_slope_main"] = slope_short

        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # ТАРГЕТ: PPR-NATIVE MULTI-SCALE TP/SL FIRST-HIT (v11)
    # ─────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        v11b — ATR Multi-Scale TP/SL First-Hit (3 уровня, объединяет v9_filt + v9a_filt).

        SL = ATR-нормализованный (стабильный для ЛЮБОГО бара):
          sl_long_1  = close − 0.5 × ATR14   (tight, v9a-style)
          sl_long_2  = close − 1.0 × ATR14   (medium, v9-style)
          sl_long_3  = close − 1.5 × ATR14   (wide)

        TP = K × ATR14, три уровня:
          TP_1 = close + 1.0 × ATR14   (1:2 RR при SL=0.5)
          TP_2 = close + 2.0 × ATR14   (2:1 RR при SL=1.0)
          TP_3 = close + 3.0 × ATR14   (2:1 RR при SL=1.5)

        Почему ATR, а не C1_range:
          - Структурный SL (prev_low) валиден только для PPR-баров
          - На non-PPR барах (93% данных) prev_low случаен → шум в обучении
          - ATR нормирует на текущую волатильность → стабильный сигнал для ВСЕХ баров
          - v9_filt (TP=2,SL=1) показал WR=51%, Max DD=6.7% — доказанный подход

        Тип_level в конфиге (target_params.target_level):
          1 → &-tp_long_1 / &-tp_short_1 (v9a-style, TP=1,SL=0.5)
          2 → &-tp_long_2 / &-tp_short_2 (v9-style,  TP=2,SL=1.0) ← default
          3 → &-tp_long_3 / &-tp_short_3 (aggressive, TP=3,SL=1.5)
        """
        _fp = self.freqai_info.get("target_params", {})
        N = int(_fp.get("N", 12))

        close = dataframe["close"].values
        high  = dataframe["high"].values
        low   = dataframe["low"].values
        atr   = ta.ATR(dataframe, timeperiod=14).values

        n_rows = len(close)

        lb_long_1  = np.full(n_rows, np.nan, dtype=np.float32)
        lb_long_2  = np.full(n_rows, np.nan, dtype=np.float32)
        lb_long_3  = np.full(n_rows, np.nan, dtype=np.float32)
        lb_short_1 = np.full(n_rows, np.nan, dtype=np.float32)
        lb_short_2 = np.full(n_rows, np.nan, dtype=np.float32)
        lb_short_3 = np.full(n_rows, np.nan, dtype=np.float32)

        # (tp_multiplier, sl_multiplier, lb_long, lb_short)
        _levels = (
            (1.0, 0.5, lb_long_1, lb_short_1),
            (2.0, 1.0, lb_long_2, lb_short_2),
            (3.0, 1.5, lb_long_3, lb_short_3),
        )

        for i in range(n_rows - N):
            a = atr[i]
            if np.isnan(a) or a <= 0:
                continue

            entry = close[i]
            fh = high[i + 1:i + 1 + N]
            fl = low[i + 1:i + 1 + N]

            for tp_k, sl_k, lb_l, lb_s in _levels:
                tp_l = entry + tp_k * a
                sl_l = entry - sl_k * a
                tp_s = entry - tp_k * a
                sl_s = entry + sl_k * a

                # LONG
                tp_idx = np.where(fh >= tp_l)[0]
                sl_idx = np.where(fl <= sl_l)[0]
                if len(tp_idx) and len(sl_idx):
                    lb_l[i] = 1.0 if tp_idx[0] < sl_idx[0] else 0.0
                elif len(tp_idx):
                    lb_l[i] = 1.0
                else:
                    lb_l[i] = 0.0

                # SHORT
                tp_idx = np.where(fl <= tp_s)[0]
                sl_idx = np.where(fh >= sl_s)[0]
                if len(tp_idx) and len(sl_idx):
                    lb_s[i] = 1.0 if tp_idx[0] < sl_idx[0] else 0.0
                elif len(tp_idx):
                    lb_s[i] = 1.0
                else:
                    lb_s[i] = 0.0

        dataframe["&-tp_long_1"]  = lb_long_1
        dataframe["&-tp_long_2"]  = lb_long_2
        dataframe["&-tp_long_3"]  = lb_long_3
        dataframe["&-tp_short_1"] = lb_short_1
        dataframe["&-tp_short_2"] = lb_short_2
        dataframe["&-tp_short_3"] = lb_short_3
        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # ИНДИКАТОРЫ + PPR ПАТТЕРН
    # ─────────────────────────────────────────────────────────────────────────
    # LEVERAGE — конфигурируется через freqai.trade_leverage в конфиге (default 1)
    # ─────────────────────────────────────────────────────────────────────────
    def leverage(self, pair: str, current_time, current_rate: float,
                 proposed_leverage: float, max_leverage: float,
                 entry_tag, side: str, **kwargs) -> float:
        """
        Возвращает плечо для сделки. Читается из config:
            "freqai": {"trade_leverage": 10.0}
        Если не задано — плечо 1.0 (spot-like).
        """
        try:
            lev = float(self.config.get("freqai", {}).get("trade_leverage", 1.0))
        except Exception:
            lev = 1.0
        return min(lev, max_leverage)

    # ─────────────────────────────────────────────────────────────────────────

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe

        dataframe["prev_high"]  = dataframe["high"].shift(1)
        dataframe["prev_low"]   = dataframe["low"].shift(1)
        dataframe["prev_open"]  = dataframe["open"].shift(1)
        dataframe["prev_close"] = dataframe["close"].shift(1)
        dataframe["prev2_high"] = dataframe["high"].shift(2)
        dataframe["prev2_low"]  = dataframe["low"].shift(2)

        dataframe["ppr_long"] = (
            (dataframe["prev_close"]  < dataframe["prev_open"])
            & (dataframe["prev_low"]  < dataframe["prev2_low"])
            & (dataframe["close"]     > dataframe["open"])
            & (dataframe["close"]     > dataframe["prev_high"])
            & (dataframe["low"]       >= dataframe["prev_low"])
        )

        dataframe["ppr_short"] = (
            (dataframe["prev_close"]  > dataframe["prev_open"])
            & (dataframe["prev_high"] > dataframe["prev2_high"])
            & (dataframe["close"]     < dataframe["open"])
            & (dataframe["close"]     < dataframe["prev_low"])
            & (dataframe["high"]      <= dataframe["prev_high"])
        )

        dataframe["ppr_long_mark"]  = np.where(dataframe["ppr_long"],  1, 0)
        dataframe["ppr_short_mark"] = np.where(dataframe["ppr_short"], 1, 0)

        if self.config.get("freqai", {}).get("enabled", False):
            dataframe = self.freqai.start(dataframe, metadata, self)
        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА / ВЫХОДА
    # ─────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        v11 Multi-Scale фильтр: уровень определяется через freqai.target_params.target_level.

          target_level=1 → фильтр по &-tp_long_1 (1×C1_range, больше сигналов)
          target_level=2 → фильтр по &-tp_long_2 (2×C1_range, default, rr≈2:1)
          target_level=3 → фильтр по &-tp_long_3 (3×C1_range, меньше/качественнее)

        Уровень gate НЕ ограничивает реальный TP — тот задаётся rr_ratio × risk в
        confirm_trade_entry. gate_level влияет только на отбор сигналов.
        """
        _fp = self.freqai_info.get("target_params", {})
        lvl = int(_fp.get("target_level", 2))
        lvl = max(1, min(3, lvl))  # clamped [1, 3]

        t_long  = f"&-tp_long_{lvl}"
        t_short = f"&-tp_short_{lvl}"

        has_ml = (
            all(t in dataframe.columns for t in [t_long, t_short])
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            thr_long  = float(self.min_win_prob_long.value)
            thr_short = float(self.min_win_prob_short.value)

            dataframe.loc[
                dataframe["ppr_long"]
                & (dataframe[t_long] > thr_long)
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1

            dataframe.loc[
                dataframe["ppr_short"]
                & (dataframe[t_short] > thr_short)
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"]  = 0
        dataframe["exit_short"] = 0
        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # ЦЕНА ВХОДА: close(C2)
    # ─────────────────────────────────────────────────────────────────────────

    def custom_entry_price(
        self,
        pair: str,
        trade: Optional["Trade"],
        current_time: datetime,
        proposed_rate: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> float:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return proposed_rate
        return float(df.iloc[-1]["close"])

    def confirm_trade_entry(
        self,
        pair: str,
        order_type: str,
        amount: float,
        rate: float,
        time_in_force: str,
        current_time: datetime,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> bool:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return False

        last        = df.iloc[-1]
        entry_price = float(last["close"])

        if side == "long":
            sl_price = float(last["prev_low"])  * (1.0 - self.SL_OFFSET)
            risk     = entry_price - sl_price
            tp_price = entry_price + risk * self.rr_ratio.value
        else:
            sl_price = float(last["prev_high"]) * (1.0 + self.SL_OFFSET)
            risk     = sl_price - entry_price
            tp_price = entry_price - risk * self.rr_ratio.value

        if risk <= 0:
            return False

        temp_key = f"{pair}_{side}_{current_time.timestamp()}"
        self.trade_data[temp_key] = {
            "entry_price": entry_price,
            "sl_price":    sl_price,
            "tp_price":    tp_price,
            "risk":        risk,
            "side":        side,
            "entry_time":  None,
        }
        logger.info(
            "[PPRFreqAI_1h_ATR] %s %s: entry=%.5f sl=%.5f tp=%.5f risk=%.5f",
            pair, side, entry_price, sl_price, tp_price, risk,
        )
        return True

    # ─────────────────────────────────────────────────────────────────────────
    # ТАЙМАУТ ОРДЕРА (4h)
    # ─────────────────────────────────────────────────────────────────────────

    def check_entry_timeout(
        self,
        pair: str,
        trade: "Trade",
        order: Any,
        current_time: datetime,
        entry_tag: Optional[str] = None,
        **kwargs,
    ) -> bool:
        return (current_time - trade.open_date_utc).total_seconds() > 4 * 3600

    # ─────────────────────────────────────────────────────────────────────────
    # ПЕРЕНОС ДАННЫХ ПОСЛЕ ИСПОЛНЕНИЯ ОРДЕРА
    # ─────────────────────────────────────────────────────────────────────────

    def order_filled(
        self,
        pair: str,
        trade: "Trade",
        order: Any,
        current_time: datetime,
        **kwargs,
    ) -> None:
        side = "long" if not trade.is_short else "short"
        for key, data in list(self.trade_data.items()):
            if isinstance(key, str) and key.startswith(f"{pair}_{side}_"):
                data["entry_time"] = trade.open_date_utc
                self.trade_data[trade.id] = data
                del self.trade_data[key]
                break

    # ─────────────────────────────────────────────────────────────────────────
    # СТРУКТУРНЫЙ СТОПЛОСС
    # ─────────────────────────────────────────────────────────────────────────

    def custom_stoploss(
        self,
        pair: str,
        trade: "Trade",
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        after_fill: bool,
        **kwargs,
    ) -> Optional[float]:
        """return None = применяем stoploss = -0.10 из конфига."""
        info = self.trade_data.get(trade.id)
        if info is None:
            return None

        return stoploss_from_absolute(
            info["sl_price"],
            current_rate=current_rate,
            is_short=trade.is_short,
            leverage=trade.leverage,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # ВЫХОД: TP + ХАРД-ЭКЗИТ ПО ВРЕМЕНИ
    # ─────────────────────────────────────────────────────────────────────────

    def custom_exit(
        self,
        pair: str,
        trade: "Trade",
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> Optional[str]:
        duration_h = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        if duration_h >= float(self.max_trade_hours.value):
            logger.info(
                "[PPRFreqAI_1h_ATR] %s: time_exit после %.1fh (max=%dh)",
                pair, duration_h, self.max_trade_hours.value,
            )
            return "time_exit"

        info = self.trade_data.get(trade.id)
        if info is None:
            return None

        if info.get("entry_time"):
            if 0 < (current_time - info["entry_time"]).total_seconds() < 3600:
                return None

        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None

        last = df.iloc[-1]
        if not trade.is_short:
            if float(last["high"]) >= info["tp_price"]:
                return "tp_long"
        else:
            if float(last["low"]) <= info["tp_price"]:
                return "tp_short"

        return None

    # ─────────────────────────────────────────────────────────────────────────
    # ОЧИСТКА УСТАРЕВШИХ КЛЮЧЕЙ
    # ─────────────────────────────────────────────────────────────────────────

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        """Удаляем temp_key старше 86400 сек (24h)."""
        stale = [
            key for key in list(self.trade_data.keys())
            if isinstance(key, str)
            and current_time.timestamp() - float(key.rsplit("_", 1)[-1]) > 86400
        ]
        for key in stale:
            self.trade_data.pop(key, None)
