"""
PinBarFreqAI_v3 — Combo D: R-velocity target
=============================================

Кардинально переработанная версия. Отказ от rolling-mean таргетов в пользу
симуляции реальной сделки с ST(10,3) трейлингом.

Корень проблемы bot12_v4:
  1. dp.get_pair_dataframe("4h") → lookahead (BT видит закрытую 4h, live — формирующуюся).
     corr(%-4h_close_pct, &-ret_4h) = 0.501 → модель "читала" будущий close.
  2. Rolling-mean таргеты ≠ реальный P&L: SL выбивался ДО реализации
     предсказанного движения.

Решения:
  1. include_timeframes: ["1h"] ТОЛЬКО. Все 4h — через resample + shift(1).
  2. Единственный таргет &-r_velocity = симуляция (entry → ST-трейлинг, H=36 баров):
       target = realized_R_net / sqrt(t_exit + 4) - 0.3 * dd_from_peak_R
       clip(-1.5, 1.5)
  3. Сэмплирование: NaN на не-пинбарных барах → FreqAI выбрасывает при обучении.
     Фичи — на КАЖДОМ баре (иначе inference сломается).
  4. Квантильный порог 0.7 по rolling(300) предсказаний вместо consensus.
  5. Fixed-risk sizing: stake = balance × risk_pct / R_pct.
  6. Паттерн v2 ratio-based: wick ≥ 2×body, wick ≥ 2×opposite.

Критически важные константы симуляции (_ST_PERIOD=10, _ST_MULT=3.0)
ДОЛЖНЫ совпадать с параметрами custom_stoploss Фазы 2!
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional
from datetime import datetime

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import (
    DecimalParameter, IntParameter, IStrategy, stoploss_from_absolute,
    merge_informative_pair,
)

logger = logging.getLogger(__name__)


class PinBarFreqAI_v3(IStrategy):
    """
    PinBar + FreqAI Combo D — R-velocity target.

    Одиночный таргет: симуляция реальной сделки с ST(10,3) трейлингом
    на горизонте H=36 баров. Вход только на барах-пинбарах (v2 ratio-based).
    Fixed-risk sizing: 1% от баланса / R_pct.
    """

    # ── Фильтр размера пин-бара (H-L / close) ──────────────────────────────
    BAR_SIZE_MIN: float = 0.004   # 0.4%
    BAR_SIZE_MAX: float = 0.060   # 6.0%

    # ── КОНСТАНТЫ СИМУЛЯЦИИ — ОБЯЗАТЕЛЬНО совпадают с custom_stoploss! ─────
    # Если менять — менять в ДВУХ местах с комментарием.
    _ST_PERIOD: int   = 10
    _ST_MULT:   float = 3.0
    _H:         int   = 36       # горизонт симуляции = label_period_candles
    _FEE_PCT:   float = 0.0004   # taker fee × 2 ноги
    _MIN_R_PCT: float = 0.004    # минимум R_pct (0.4%)
    _MAX_R_PCT: float = 0.060    # максимум R_pct (6%)

    INTERFACE_VERSION = 3

    timeframe = "1h"
    process_only_new_candles = True
    startup_candle_count: int = 250  # >= EMA200=200 + ATR50=50

    can_short = True
    position_adjustment_enable = False

    stoploss = -0.10
    minimal_roi = {"0": 100}

    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False
    use_custom_stoploss = True
    trailing_stop = False

    # ── Параметры стратегии ─────────────────────────────────────────────────
    # Порог входа (min R-velocity prediction для входа)
    entry_threshold = DecimalParameter(0.05, 0.30, default=0.10, decimals=2, space="buy", optimize=True)

    # Risk-reward для TP в Фазе 1
    rr_ratio = DecimalParameter(1.5, 3.0, default=2.0, decimals=1, space="sell", optimize=True)

    # Риск на сделку (% от доступного капитала)
    risk_pct = DecimalParameter(0.005, 0.02, default=0.01, decimals=3, space="buy", optimize=False)

    # Flash crash guard: если SL > max_sl_pct от цены → пропускаем
    max_sl_pct = DecimalParameter(0.05, 0.20, default=0.06, decimals=2, space="buy", optimize=False)

    # Supertrend — параметры двухфазного выхода (НЕ менять без изменения _ST_MULT/_ST_PERIOD!)
    supertrend_period     = IntParameter(5, 21, default=10, space="sell", optimize=False)
    supertrend_multiplier = DecimalParameter(1.5, 4.0, default=3.0, decimals=1, space="sell", optimize=False)

    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }
    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    plot_config = {
        "main_plot": {
            "supertrend": {"color": "purple"},
        },
        "subplots": {
            "Signals": {
                "pin_long_mark":  {"color": "green", "type": "bar"},
                "pin_short_mark": {"color": "red",   "type": "bar"},
            },
            "R-velocity": {
                "&-r_velocity": {"color": "blue"},
            },
        },
    }

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        # Кэш SL/TP уровней по сделкам
        self.trade_data: Dict[Any, Dict[str, Any]] = {}

    # ═══════════════════════════════════════════════════════════════════════════
    # ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ
    # ═══════════════════════════════════════════════════════════════════════════

    def _compute_supertrend(
        self, dataframe: DataFrame, period: int, multiplier: float
    ) -> tuple:
        """
        Supertrend индикатор (pandas-реализация).

        Upper band = hl2 + mult×ATR — затягивается вниз.
        Lower band = hl2 - mult×ATR — затягивается вверх.
        Direction: 1 = бычий, -1 = медвежий.

        Возвращает: (supertrend Series, direction Series).
        """
        atr_vals  = ta.ATR(dataframe, timeperiod=period).values
        hl2       = ((dataframe["high"] + dataframe["low"]) / 2.0).values
        close     = dataframe["close"].values
        n         = len(dataframe)

        upper_raw = hl2 + multiplier * atr_vals
        lower_raw = hl2 - multiplier * atr_vals
        upper     = upper_raw.copy()
        lower     = lower_raw.copy()
        st        = np.full(n, np.nan)
        direction = np.zeros(n, dtype=int)

        # Ищем первую ненулевую ATR свечу
        start = 0
        for i in range(n):
            if not np.isnan(atr_vals[i]):
                start = i
                break

        if start >= n - 1:
            return (
                pd.Series(st, index=dataframe.index),
                pd.Series(direction, index=dataframe.index),
            )

        st[start]        = upper[start]
        direction[start] = -1

        for i in range(start + 1, n):
            if np.isnan(atr_vals[i]):
                st[i]        = st[i - 1]
                direction[i] = direction[i - 1]
                continue

            # Upper band — только уменьшается, если предыдущий close не пробил вверх
            upper[i] = (
                upper_raw[i] if close[i - 1] > upper[i - 1]
                else min(upper_raw[i], upper[i - 1])
            )
            # Lower band — только увеличивается, если предыдущий close не пробил вниз
            lower[i] = (
                lower_raw[i] if close[i - 1] < lower[i - 1]
                else max(lower_raw[i], lower[i - 1])
            )

            if direction[i - 1] == -1:  # медвежий → ST на upper
                if close[i] > upper[i]:
                    st[i]        = lower[i]
                    direction[i] = 1
                else:
                    st[i]        = upper[i]
                    direction[i] = -1
            else:                        # бычий → ST на lower
                if close[i] < lower[i]:
                    st[i]        = upper[i]
                    direction[i] = -1
                else:
                    st[i]        = lower[i]
                    direction[i] = 1

        idx = dataframe.index
        return (
            pd.Series(st, index=idx),
            pd.Series(direction, index=idx),
        )

    # ═══════════════════════════════════════════════════════════════════════════
    # FEATURE ENGINEERING — expand_all
    # ═══════════════════════════════════════════════════════════════════════════

    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Периодичные индикаторы — FreqAI расширит на timeframes × indicator_periods.
        metadata: dict — ОБЯЗАТЕЛЕН, иначе FreqAI игнорирует метод!
        """
        if dataframe.empty:
            return dataframe

        dataframe[f"%-rsi-{period}"] = ta.RSI(dataframe, timeperiod=period)
        dataframe[f"%-adx-{period}"] = ta.ADX(dataframe, timeperiod=period)
        dataframe[f"%-mfi-{period}"] = ta.MFI(dataframe, timeperiod=period)
        dataframe[f"%-mom-{period}"] = ta.MOM(dataframe, timeperiod=period)

        ema = ta.EMA(dataframe, timeperiod=period)
        dataframe[f"%-dist_ema-{period}"] = (
            (dataframe["close"] - ema) / (dataframe["close"] + 1e-9)
        )

        _bb      = ta.BBANDS(dataframe, timeperiod=period, nbdevup=2.0, nbdevdn=2.0)
        bb_upper = _bb["upperband"]
        bb_mid   = _bb["middleband"]
        bb_lower = _bb["lowerband"]
        dataframe[f"%-bb_width-{period}"] = (bb_upper - bb_lower) / (bb_mid + 1e-9)
        dataframe[f"%-bb_pos-{period}"] = (
            (dataframe["close"] - bb_lower) / (bb_upper - bb_lower + 1e-9)
        ).clip(0.0, 1.0)

        dataframe[f"%-atr_pct-{period}"] = (
            ta.ATR(dataframe, timeperiod=period) / (dataframe["close"] + 1e-9)
        )

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════════
    # FEATURE ENGINEERING — expand_basic
    # ═══════════════════════════════════════════════════════════════════════════

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Базовые price action фичи.
        metadata: dict — ОБЯЗАТЕЛЕН, иначе FreqAI игнорирует метод!
        """
        if dataframe.empty:
            return dataframe

        dataframe["%-close_pct"]  = dataframe["close"].pct_change().clip(-0.5, 0.5)
        dataframe["%-high_pct"]   = (
            (dataframe["high"] - dataframe["close"]) / (dataframe["close"] + 1e-9)
        )
        dataframe["%-low_pct"]    = (
            (dataframe["close"] - dataframe["low"]) / (dataframe["close"] + 1e-9)
        )
        dataframe["%-volume_pct"] = dataframe["volume"].pct_change().clip(-5.0, 5.0)

        candle_range = dataframe["high"] - dataframe["low"] + 1e-9
        body         = abs(dataframe["close"] - dataframe["open"])
        upper_wick   = dataframe["high"] - dataframe[["close", "open"]].max(axis=1)
        lower_wick   = dataframe[["close", "open"]].min(axis=1) - dataframe["low"]

        dataframe["%-body_ratio"]       = (body       / candle_range).clip(0.0, 1.0)
        dataframe["%-upper_wick_ratio"] = (upper_wick / candle_range).clip(0.0, 1.0)
        dataframe["%-lower_wick_ratio"] = (lower_wick / candle_range).clip(0.0, 1.0)

        hlc3 = (dataframe["high"] + dataframe["low"] + dataframe["close"]) / 3.0
        dataframe["%-hlc3_vs_close"] = (
            (hlc3 - dataframe["close"]) / (dataframe["close"] + 1e-9)
        )

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════════
    # FEATURE ENGINEERING — standard (19 фич Combo D)
    # ═══════════════════════════════════════════════════════════════════════════

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        19 специфических фич Combo D.

        КРИТИЧНО: НИ ОДНОГО dp.get_pair_dataframe("4h")!
        Все 4h данные — через resample из 1h + shift(1) (закрытая 4h свеча).

        Все фичи вычисляются на КАЖДОМ баре (не только пинбарах) —
        иначе inference сломается. NaN только в таргете.
        metadata: dict — ОБЯЗАТЕЛЕН!
        """
        if dataframe.empty:
            return dataframe

        close  = dataframe["close"]
        high   = dataframe["high"]
        low    = dataframe["low"]
        volume = dataframe["volume"]

        candle_range = high - low + 1e-9
        body         = abs(dataframe["close"] - dataframe["open"])
        upper_wick   = high - dataframe[["close", "open"]].max(axis=1)
        lower_wick   = dataframe[["close", "open"]].min(axis=1) - low

        # ── ATR базовые ──────────────────────────────────────────────────────
        atr14 = ta.ATR(dataframe, timeperiod=14)
        atr50 = ta.ATR(dataframe, timeperiod=50)

        # ── Детекция пин-бара v2 ratio-based ─────────────────────────────────
        # wick ≥ 2×body, wick ≥ 2×opposite — вычисляем здесь для R_pct
        # (в populate_indicators уже есть bullish_pin/bearish_pin, но FE-standard
        # вызывается на разных DF через FreqAI — лучше пересчитать)
        body_safe = body + 1e-9
        bull_pin  = (lower_wick >= 2 * body_safe) & (lower_wick >= 2 * (upper_wick + 1e-9))
        bear_pin  = (upper_wick >= 2 * body_safe) & (upper_wick >= 2 * (lower_wick + 1e-9))

        # Берём из populate_indicators если есть (более точно)
        if "bullish_pin" in dataframe.columns:
            bull_pin = dataframe["bullish_pin"].astype(bool)
            bear_pin = dataframe["bearish_pin"].astype(bool)

        # 1. %-R_pct — ширина стопа в % (0.0 если не пинбар)
        R_long  = (close - low)  / (close + 1e-9)
        R_short = (high - close) / (close + 1e-9)
        dataframe["%-R_pct"] = np.where(
            bull_pin, R_long.clip(0.0, 0.15),
            np.where(bear_pin, R_short.clip(0.0, 0.15), 0.0),
        )

        # 2. %-pin_side — направление пинбара
        dataframe["%-pin_side"] = np.where(
            bull_pin, 1.0, np.where(bear_pin, -1.0, 0.0)
        )

        # 3. %-pin_body_ratio — тело / диапазон
        dataframe["%-pin_body_ratio"] = (body / candle_range).clip(0.0, 1.0)

        # 4. %-pin_tail_ratio — доминирующий хвост / диапазон
        dominant_tail = np.where(bull_pin, lower_wick, np.where(bear_pin, upper_wick, 0.0))
        dataframe["%-pin_tail_ratio"] = (
            pd.Series(dominant_tail, index=dataframe.index) / candle_range
        ).clip(0.0, 1.0)

        # 5. %-pin_close_pos — позиция close в диапазоне [0..1]
        dataframe["%-pin_close_pos"] = ((close - low) / candle_range).clip(0.0, 1.0)

        # 6. %-pin_range_atr — диапазон бара / ATR14
        dataframe["%-pin_range_atr"] = (candle_range / (atr14 + 1e-9)).clip(0.0, 5.0)

        # 7. %-range_expansion — диапазон / mean(20 предыдущих)
        avg_range_20 = candle_range.shift(1).rolling(20, min_periods=5).mean()
        dataframe["%-range_expansion"] = (candle_range / (avg_range_20 + 1e-9)).clip(0.0, 5.0)

        # 8. %-atr_ratio_fast_slow — ATR14/ATR50 (режим волатильности)
        dataframe["%-atr_ratio_fast_slow"] = (atr14 / (atr50 + 1e-9)).clip(0.5, 3.0)

        # 9. %-bb_squeeze_age — подряд баров BB внутри Keltner
        _bb      = ta.BBANDS(dataframe, timeperiod=20)
        kc_ema   = ta.EMA(dataframe, timeperiod=20)
        kc_atr   = ta.ATR(dataframe, timeperiod=20)
        kc_upper = kc_ema + 1.5 * kc_atr
        kc_lower = kc_ema - 1.5 * kc_atr
        squeeze = (
            (_bb["upperband"] < kc_upper) & (_bb["lowerband"] > kc_lower)
        ).astype(float)
        # Нарастающий счётчик подряд
        squeeze_groups = (squeeze != squeeze.shift()).cumsum()
        squeeze_count  = squeeze.groupby(squeeze_groups).cumcount() + 1
        dataframe["%-bb_squeeze_age"] = (squeeze_count * squeeze).clip(0, 50)

        # 10. %-realized_vol_24 — std pct_change за 24h
        returns_1h = close.pct_change()
        dataframe["%-realized_vol_24"] = (
            returns_1h.rolling(24, min_periods=12).std()
        ).clip(0.0, 0.05)

        # 11. %-adx14 — нормированный ADX
        dataframe["%-adx14"] = ta.ADX(dataframe, timeperiod=14) / 100.0

        # 12. %-di_diff — DI+ − DI−
        di_plus  = ta.PLUS_DI(dataframe, timeperiod=14)
        di_minus = ta.MINUS_DI(dataframe, timeperiod=14)
        dataframe["%-di_diff"] = ((di_plus - di_minus) / 100.0).clip(-1.0, 1.0)

        # 13. %-ema_stack — мульти-EMA структура [-1..+1]
        ema20  = ta.EMA(dataframe, timeperiod=20)
        ema50  = ta.EMA(dataframe, timeperiod=50)
        ema200 = ta.EMA(dataframe, timeperiod=200)
        e20s  = np.where(close > ema20,  1.0, -1.0)
        e50s  = np.where(close > ema50,  1.0, -1.0)
        e200s = np.where(close > ema200, 1.0, -1.0)
        dataframe["%-ema_stack"] = pd.Series(
            (e20s + e50s + e200s) / 3.0, index=dataframe.index
        )

        # 14. %-st_dist_atr — расстояние от Supertrend до close / ATR14
        if "supertrend" in dataframe.columns:
            st_line = dataframe["supertrend"]
            st_dir_col = dataframe["supertrend_dir"] if "supertrend_dir" in dataframe.columns \
                         else pd.Series(0, index=dataframe.index)
        else:
            st_line, st_dir_col = self._compute_supertrend(
                dataframe, self._ST_PERIOD, self._ST_MULT
            )
        dataframe["%-st_dist_atr"] = ((close - st_line) / (atr14 + 1e-9)).clip(-5.0, 5.0)

        # 15. %-st_age — нормированное количество баров текущего направления ST
        st_dir_s = st_dir_col.copy()
        st_groups = (st_dir_s != st_dir_s.shift()).cumsum()
        st_age    = st_dir_s.groupby(st_groups).cumcount() + 1
        dataframe["%-st_age"] = (st_age / 100.0).clip(0.0, 1.0)

        # 16. %-htf_st_align_4h — совпадение ST 4H (resample + shift(1)) с pin_side
        # КРИТИЧНО: shift(1) после расчёта ST на 4h = используем ЗАКРЫТУЮ 4h свечу!
        h4 = (
            dataframe[["date", "open", "high", "low", "close", "volume"]]
            .set_index("date")
            .resample("4h")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna()
            .reset_index()
        )
        if not h4.empty and len(h4) >= self._ST_PERIOD + 2:
            h4_st_line, h4_st_dir = self._compute_supertrend(h4, self._ST_PERIOD, self._ST_MULT)
            h4["%-4h_st_dir_raw"] = h4_st_dir.shift(1).fillna(0.0)  # закрытая 4h свеча
            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                h4[["date", "%-4h_st_dir_raw"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            # Совпадение направлений с пинбаром
            pin_side_s = dataframe["%-pin_side"]
            h4_dir_s   = dataframe["%-4h_st_dir_raw"].fillna(0.0)
            dataframe["%-htf_st_align_4h"] = np.where(
                ((pin_side_s == 1) & (h4_dir_s == 1)) |
                ((pin_side_s == -1) & (h4_dir_s == -1)),
                1.0, 0.0,
            )
            dataframe.drop(columns=["%-4h_st_dir_raw"], inplace=True, errors="ignore")
        else:
            dataframe["%-htf_st_align_4h"] = 0.0

        # 17. %-dist_to_swingHL_atr — расстояние до ближайшего swing / ATR14
        roll_high = high.shift(1).rolling(5, min_periods=3).max()
        roll_low  = low.shift(1).rolling(5,  min_periods=3).min()
        dist_to_high = (roll_high - close).abs() / (atr14 + 1e-9)
        dist_to_low  = (close - roll_low).abs()  / (atr14 + 1e-9)
        dataframe["%-dist_to_swingHL_atr"] = pd.concat(
            [dist_to_high, dist_to_low], axis=1
        ).min(axis=1).clip(0.0, 10.0)

        # 18. %-volume_z20 — z-score объёма
        vol_mean = volume.rolling(20, min_periods=5).mean()
        vol_std  = volume.rolling(20, min_periods=5).std() + 1e-9
        dataframe["%-volume_z20"] = ((volume - vol_mean) / vol_std).clip(-3.0, 3.0)

        # 19. %-time_of_day_sin/cos — циклический час UTC
        hour = dataframe["date"].dt.hour
        dataframe["%-time_of_day_sin"] = np.sin(2 * np.pi * hour / 24.0)
        dataframe["%-time_of_day_cos"] = np.cos(2 * np.pi * hour / 24.0)

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════════
    # ТАРГЕТ FreqAI: R-velocity (симуляция реальной сделки)
    # ═══════════════════════════════════════════════════════════════════════════

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Единственный таргет &-r_velocity: симуляция сделки с ST(10,3) трейлингом
        на горизонте H=36 баров.

        Формула: target = realized_R_net / sqrt(t_exit + 4) - 0.3 * dd_from_peak_R
                 clip(-1.5, 1.5)

        Сэмплирование:
          - Пинбарные бары с R_pct ∈ [0.4%, 6%] → вычисляем таргет.
          - Остальные → NaN (FreqAI выбросит через dropna при обучении).
          - На инференсе модель предсказывает на всех барах; вход только при is_pinbar.

        КРИТИЧНО: константы ST должны совпадать с custom_stoploss!
          _ST_PERIOD=10, _ST_MULT=3.0
        """
        H       = self._H
        FEE     = self._FEE_PCT
        MIN_R   = self._MIN_R_PCT
        MAX_R   = self._MAX_R_PCT

        high   = dataframe["high"].values
        low    = dataframe["low"].values
        close  = dataframe["close"].values
        n      = len(dataframe)

        # Пинбар — МЯГКИЙ критерий для обучающей маски (1.5× вместо строгого 2×)
        # Даёт +50–100% примеров при обучении. Строгий v2 (2×) остаётся в populate_indicators.
        body_arr       = np.abs(dataframe["close"].values - dataframe["open"].values)
        upper_wick_arr = dataframe["high"].values - np.maximum(dataframe["close"].values, dataframe["open"].values)
        lower_wick_arr = np.minimum(dataframe["close"].values, dataframe["open"].values) - dataframe["low"].values
        body_safe      = body_arr + 1e-9
        bull_pin = (lower_wick_arr >= 1.5 * body_safe) & (lower_wick_arr >= 1.5 * (upper_wick_arr + 1e-9))
        bear_pin = (upper_wick_arr >= 1.5 * body_safe) & (upper_wick_arr >= 1.5 * (lower_wick_arr + 1e-9))

        # Берём supertrend из dataframe если уже вычислен (populate_indicators)
        if "supertrend" in dataframe.columns and "supertrend_dir" in dataframe.columns:
            st_vals  = dataframe["supertrend"].values
            st_dir   = dataframe["supertrend_dir"].values.astype(float)
        else:
            # Вычисляем на лету
            st_series, st_dir_series = self._compute_supertrend(
                dataframe, self._ST_PERIOD, self._ST_MULT
            )
            st_vals = st_series.values
            st_dir  = st_dir_series.values.astype(float)

        targets = np.full(n, np.nan)

        for i in range(n - H - 1):
            # Определяем сторону
            if bull_pin[i]:
                pin_side = 1
                sl       = low[i]
            elif bear_pin[i]:
                pin_side = -1
                sl       = high[i]
            else:
                continue  # не пинбар → таргет NaN

            entry = close[i]
            R = abs(entry - sl)
            if R <= 0.0:
                continue

            R_pct = R / entry
            # Фильтр экстремальных R — модель не увидит их в обучении
            if R_pct < MIN_R or R_pct > MAX_R:
                continue  # оставляем NaN

            fees_in_R = 2.0 * FEE / R_pct  # комиссии в R-кратных
            max_path  = entry
            exit_price: Optional[float] = None
            t_exit = H

            # Направление ST на входном баре
            st_entry_dir = st_dir[i] if not np.isnan(st_dir[i]) else 0.0

            # Симуляция: от бара i+1 до i+H
            for j in range(1, H + 1):
                k = i + j
                if k >= n:
                    t_exit = j - 1
                    exit_price = close[min(k - 1, n - 1)]
                    break

                bar_high = high[k]
                bar_low  = low[k]
                st_k     = st_dir[k] if not np.isnan(st_dir[k]) else st_entry_dir

                if pin_side == 1:
                    max_path = max(max_path, bar_high)
                    # Выбивание начального SL
                    if bar_low <= sl:
                        exit_price = sl
                        t_exit = j
                        break
                    # ST развернулся медвежьим → выход Фазы 2
                    if st_k == -1.0 and st_entry_dir == 1.0:
                        exit_price = close[k]
                        t_exit = j
                        break
                else:  # шорт
                    max_path = min(max_path, bar_low)
                    if bar_high >= sl:
                        exit_price = sl
                        t_exit = j
                        break
                    if st_k == 1.0 and st_entry_dir == -1.0:
                        exit_price = close[k]
                        t_exit = j
                        break

            if exit_price is None:
                exit_price = close[min(i + H, n - 1)]
                t_exit = H

            # Расчёт метрики
            realized_R     = pin_side * (exit_price - entry) / R
            realized_R_net = realized_R - fees_in_R

            if pin_side == 1:
                mfe_R = (max_path - entry) / R
            else:
                mfe_R = (entry - max_path) / R
            dd_from_peak = max(0.0, mfe_R - realized_R)

            raw_target = realized_R_net / np.sqrt(float(t_exit) + 4.0) - 0.3 * dd_from_peak
            targets[i] = float(np.clip(raw_target, -1.5, 1.5))

        dataframe["&-r_velocity"] = targets

        # Диагностический лог
        n_valid = int(np.sum(~np.isnan(targets)))
        pct     = 100.0 * n_valid / max(n, 1)
        logger.info(
            "[%s] R-velocity: %d/%d таргетов (%.1f%%)",
            metadata.get("pair", "?"), n_valid, n, pct,
        )

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════════
    # ИНДИКАТОРЫ
    # ═══════════════════════════════════════════════════════════════════════════

    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        1. Определение пинбара v2 ratio-based: wick ≥ 2×body, wick ≥ 2×opposite.
        2. FreqAI запускается ПЕРВЫМ (до дополнительных TA-индикаторов).
        3. Supertrend для двухфазного custom_stoploss.
        """
        if dataframe.empty:
            return dataframe

        # ── Пинбар v2 ratio-based ────────────────────────────────────────────
        candle_range = (dataframe["high"] - dataframe["low"]).replace(0, np.nan)
        body         = abs(dataframe["close"] - dataframe["open"])
        upper_wick   = dataframe["high"] - dataframe[["close", "open"]].max(axis=1)
        lower_wick   = dataframe[["close", "open"]].min(axis=1) - dataframe["low"]

        body_safe  = body + 1e-9

        # LONG: нижняя тень ≥ 2×тело И ≥ 2×верхняя тень
        dataframe["bullish_pin"] = (
            candle_range.notna()
            & (lower_wick >= 2.0 * body_safe)
            & (lower_wick >= 2.0 * (upper_wick + 1e-9))
        )
        # SHORT: верхняя тень ≥ 2×тело И ≥ 2×нижняя тень
        dataframe["bearish_pin"] = (
            candle_range.notna()
            & (upper_wick >= 2.0 * body_safe)
            & (upper_wick >= 2.0 * (lower_wick + 1e-9))
        )

        # Экстремумы пинбара (для SL расчёта в confirm_trade_entry)
        dataframe["pb_low"]  = dataframe["low"]
        dataframe["pb_high"] = dataframe["high"]

        dataframe["pin_long_mark"]  = dataframe["bullish_pin"].astype(int)
        dataframe["pin_short_mark"] = dataframe["bearish_pin"].astype(int)

        # ── FreqAI ПЕРВЫМ ────────────────────────────────────────────────────
        dataframe = self.freqai.start(dataframe, metadata, self)

        # ── 4H Supertrend: торговый фильтр тренда (merge_informative_pair) ────
        # Архитектурно: %-фичи живут только в обучении и НЕ возвращаются в df.
        # 4H ST для торгового фильтра должен быть обычным informative-индикатором.
        # merge_informative_pair гарантирует ffill без lookahead (закрытая 4H свеча).
        pair = metadata.get("pair", "?")
        try:
            inf_4h = self.dp.get_pair_dataframe(pair, "4h")
            if not inf_4h.empty:
                st_4h_line, st_4h_dir = self._compute_supertrend(inf_4h, period=self._ST_PERIOD, multiplier=self._ST_MULT)
                inf_4h = inf_4h[["date"]].copy()
                inf_4h["st_4h_dir"] = st_4h_dir.values
                dataframe = merge_informative_pair(
                    dataframe, inf_4h, self.timeframe, "4h", ffill=True
                )
                # После merge колонка называется "st_4h_dir_4h"
                # Диагностика
                col = "st_4h_dir_4h"
                if col in dataframe.columns:
                    n_plus  = int((dataframe[col] == 1).sum())
                    n_minus = int((dataframe[col] == -1).sum())
                    n_nan   = int(dataframe[col].isna().sum())
                    logger.info(
                        "[%s] st_4h_dir_4h: +1=%d (%.0f%%), -1=%d (%.0f%%), NaN=%d",
                        pair, n_plus, 100.0 * n_plus / max(len(dataframe), 1),
                        n_minus, 100.0 * n_minus / max(len(dataframe), 1), n_nan,
                    )
            else:
                logger.warning("[%s] dp.get_pair_dataframe('4h') returned empty — h4 filter disabled", pair)
        except Exception as e:
            logger.warning("[%s] 4H ST merge failed: %s — h4 filter disabled", pair, e)

        # ── Supertrend для custom_stoploss / custom_exit ──────────────────────
        dataframe["supertrend"], dataframe["supertrend_dir"] = self._compute_supertrend(
            dataframe,
            period=int(self.supertrend_period.value),
            multiplier=float(self.supertrend_multiplier.value),
        )

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════════
    # СИГНАЛЫ ВХОДА: квантильный порог 0.7
    # ═══════════════════════════════════════════════════════════════════════════

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Вход только на барах-пинбарах при высоком R-velocity предсказании.

        Порог: rolling quantile(0.7) по последним 300 предсказаниям
        (соответствует fit_live_predictions_candles=300 в конфиге).
        Fallback: статичный entry_threshold если нет истории предсказаний.

        Фильтр размера бара: [0.4%, 6.0%].
        """
        TARGET  = "&-r_velocity"
        has_ml  = (
            TARGET in dataframe.columns
            and "do_predict" in dataframe.columns
        )

        # Фильтр размера пинбара (H-L / close)
        bar_size_pct = (dataframe["high"] - dataframe["low"]) / (dataframe["close"] + 1e-9)
        bar_size_ok  = (bar_size_pct >= self.BAR_SIZE_MIN) & (bar_size_pct <= self.BAR_SIZE_MAX)

        # ── Бизнес-фильтр: 4H Supertrend тренд ────────────────────────────────
        # st_4h_dir_4h вычислен в populate_indicators через merge_informative_pair.
        # Значения: +1 бычий 4H тренд → разрешаем только лонги
        #           -1 медвежий 4H тренд → разрешаем только шорты
        h4_col = "st_4h_dir_4h"
        if h4_col in dataframe.columns:
            h4_bull = dataframe[h4_col] == 1
            h4_bear = dataframe[h4_col] == -1
        else:
            # Fallback: колонка не создана (dp пустой) — не блокируем
            h4_bull = pd.Series(True, index=dataframe.index)
            h4_bear = pd.Series(True, index=dataframe.index)

        if has_ml:
            # ── Адаптивный порог: Q70 только по пинбарным предсказаниям ────────
            # ОШИБКА была: Q70 по всем барам — 95%+ non-pinbar с предсказаниями ~0
            # → порог выше реального уровня пинбаров → 0 лонгов / 0 шортов.
            #
            # КЛЮЧЕВОЕ: R-velocity > 0 = ПРИБЫЛЬНАЯ сделка для обоих направлений.
            # Оба условия входа используют >= thr (шорт тоже >= , не <= -thr!).
            thr_floor = 0.05
            fallback  = float(self.entry_threshold.value)

            # Предсказания только на бычьих / медвежьих пинбарах, остальное NaN
            pred_bull = dataframe[TARGET].where(dataframe["bullish_pin"])
            pred_bear = dataframe[TARGET].where(dataframe["bearish_pin"])

            # Гибридный адаптивный порог: expanding на старте → rolling(2000) после накопления
            # rolling(2000) = ~83 дня на 1h ТФ; ~10% пинбаров → ~200 точек в окне → стабильный Q70
            # expanding на старте гарантирует ненулевые пороги до накопления 2000 баров
            exp_thr_bull = pred_bull.expanding(min_periods=5).quantile(0.70)
            rol_thr_bull = pred_bull.rolling(window=2000, min_periods=10).quantile(0.70)
            long_thr = (
                rol_thr_bull.fillna(exp_thr_bull)   # rolling пока не NaN, иначе expanding
                .ffill()
                .fillna(fallback)
                .clip(lower=thr_floor)
            )

            exp_thr_bear = pred_bear.expanding(min_periods=5).quantile(0.70)
            rol_thr_bear = pred_bear.rolling(window=2000, min_periods=10).quantile(0.70)
            short_thr = (
                rol_thr_bear.fillna(exp_thr_bear)
                .ffill()
                .fillna(fallback)
                .clip(lower=thr_floor)
            )

            # ═══════════════════════════════════════════════════════════════════
            # ВОРОНКА ВХОДА — диагностика (удалить после отладки)
            # ═══════════════════════════════════════════════════════════════════
            pair = metadata.get("pair", "?")
            total_bars = len(dataframe)

            # L1: пинбары
            n_bull_pin = int(dataframe["bullish_pin"].sum())
            n_bear_pin = int(dataframe["bearish_pin"].sum())

            # L2: пинбары с do_predict==1
            mask_pin = dataframe["bullish_pin"] | dataframe["bearish_pin"]
            n_pin_with_pred = int((mask_pin & (dataframe["do_predict"] == 1)).sum())
            n_pin_no_pred   = int((mask_pin & (dataframe["do_predict"] != 1)).sum())

            # L3: пинбары прошли h4-фильтр
            n_bull_h4_ok = int((dataframe["bullish_pin"] & h4_bull).sum())
            n_bear_h4_ok = int((dataframe["bearish_pin"] & h4_bear).sum())

            # L4: итоговые сигналы (все условия вместе)
            bull_signal = (
                dataframe["bullish_pin"] & bar_size_ok & h4_bull
                & (dataframe[TARGET] >= long_thr)
                & (dataframe["do_predict"] == 1)
            )
            bear_signal = (
                dataframe["bearish_pin"] & bar_size_ok & h4_bear
                & (dataframe[TARGET] >= short_thr)
                & (dataframe["do_predict"] == 1)
            )

            # Распределение предсказаний на пинбарах
            pred_on_bull = dataframe.loc[dataframe["bullish_pin"], TARGET]
            pred_on_bear = dataframe.loc[dataframe["bearish_pin"], TARGET]

            # H4 ST распределение (st_4h_dir_4h из merge_informative_pair)
            h4_col_vals = dataframe[h4_col] if h4_col in dataframe.columns else pd.Series(dtype=float)
            n_h4_bull_total = int((h4_col_vals == 1).sum())
            n_h4_bear_total = int((h4_col_vals == -1).sum())
            n_h4_nan = int(h4_col_vals.isna().sum())
            n_h4_other = total_bars - n_h4_bull_total - n_h4_bear_total - n_h4_nan

            logger.info(
                "\n=== ENTRY FUNNEL [%s] ===\n"
                "Total bars : %d\n"
                "L1 Pinbars : bull=%d (%.1f%%), bear=%d (%.1f%%)\n"
                "L2 do_predict==1 on pinbars: %d | do_predict!=1: %d\n"
                "   (do_predict==0 means FreqAI DI/SVM outlier filter blocked)\n"
                "L3 h4 align ok : bull_long=%d, bear_short=%d\n"
                "   h4 dist: +1=%d, -1=%d, NaN=%d, other=%d\n"
                "L4 final signals: long=%d, short=%d\n"
                "---\n"
                "Pred on bull pinbars: n=%d, mean=%.4f, q70=%.4f, max=%.4f\n"
                "Pred on bear pinbars: n=%d, mean=%.4f, q70=%.4f, max=%.4f\n"
                "Threshold: long_thr mean=%.4f, short_thr mean=%.4f\n"
                "=== END FUNNEL ===",
                pair, total_bars,
                n_bull_pin, 100.0 * n_bull_pin / max(total_bars, 1),
                n_bear_pin, 100.0 * n_bear_pin / max(total_bars, 1),
                n_pin_with_pred, n_pin_no_pred,
                n_bull_h4_ok, n_bear_h4_ok,
                n_h4_bull_total, n_h4_bear_total, n_h4_nan, n_h4_other,
                int(bull_signal.sum()), int(bear_signal.sum()),
                int(pred_on_bull.notna().sum()),
                float(pred_on_bull.mean()) if pred_on_bull.notna().any() else 0.0,
                float(pred_on_bull.quantile(0.7)) if pred_on_bull.notna().any() else 0.0,
                float(pred_on_bull.max()) if pred_on_bull.notna().any() else 0.0,
                int(pred_on_bear.notna().sum()),
                float(pred_on_bear.mean()) if pred_on_bear.notna().any() else 0.0,
                float(pred_on_bear.quantile(0.7)) if pred_on_bear.notna().any() else 0.0,
                float(pred_on_bear.max()) if pred_on_bear.notna().any() else 0.0,
                float(long_thr.mean()), float(short_thr.mean()),
            )
            # ═══════════════════════════════════════════════════════════════════

            dataframe.loc[
                dataframe["bullish_pin"]
                & bar_size_ok
                & h4_bull                           # 4H бычий тренд → только лонги
                & (dataframe[TARGET] >= long_thr)
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1

            dataframe.loc[
                dataframe["bearish_pin"]
                & bar_size_ok
                & h4_bear                           # 4H медвежий тренд → только шорты
                & (dataframe[TARGET] >= short_thr)  # >= (не <=): R+ = прибыльная сделка
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            # Fallback без ML (период warm-up модели) — трендовый фильтр сохраняем
            dataframe.loc[
                dataframe["bullish_pin"] & bar_size_ok & h4_bull, "enter_long"
            ] = 1
            dataframe.loc[
                dataframe["bearish_pin"] & bar_size_ok & h4_bear, "enter_short"
            ] = 1

        return dataframe

    def populate_exit_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """Выход управляется через custom_stoploss и custom_exit."""
        dataframe["exit_long"]  = 0
        dataframe["exit_short"] = 0
        return dataframe

    # ═══════════════════════════════════════════════════════════════════════════
    # ЦЕНА ВХОДА: лимитный ордер по close сигнальной свечи
    # ═══════════════════════════════════════════════════════════════════════════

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
        """Лимитный ордер по close текущей (сигнальной) свечи."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return proposed_rate
        return float(df.iloc[-1]["close"])

    # ═══════════════════════════════════════════════════════════════════════════
    # РАЗМЕР ПОЗИЦИИ: фиксированный риск (% от баланса) / R_pct
    # ═══════════════════════════════════════════════════════════════════════════

    def custom_stake_amount(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_stake: float,
        min_stake: Optional[float],
        max_stake: float,
        leverage: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> float:
        """
        Fixed-risk sizing: stake = (balance × risk_pct) / R_pct.

        При R=1%: stake = balance × 1% / 0.01 = balance (весь капитал).
        При R=3%: stake = balance × 1% / 0.03 = 33% капитала.
        Risk-на-сделку = risk_pct % от баланса — всегда одинаковый.
        """
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty or len(df) < 2:
            return proposed_stake
        if "pb_low" not in df.columns or "pb_high" not in df.columns:
            return proposed_stake

        last        = df.iloc[-1]
        entry_price = float(last["close"])
        if entry_price <= 0:
            return proposed_stake

        is_long = (side == "long")
        if is_long:
            sl_price = float(last["pb_low"])
            sl_pct   = (entry_price - sl_price) / entry_price
        else:
            sl_price = float(last["pb_high"])
            sl_pct   = (sl_price - entry_price) / entry_price

        if sl_pct <= 0:
            return proposed_stake

        # Минимальный R_pct — защита от гигантской позиции при узком SL
        sl_pct = max(sl_pct, self._MIN_R_PCT)
        # Максимальный R_pct — защита от слишком маленькой позиции
        sl_pct = min(sl_pct, self._MAX_R_PCT)

        # Формула с учётом плеча (10×):
        # Убыток на счёте = stake × leverage × sl_pct
        # Для risk_pct риска: stake = (proposed_stake × risk_pct) / (leverage × sl_pct)
        # proposed_stake при "unlimited" = fair share счёта per slot → риск пропорционален балансу
        _leverage = 10.0  # совпадает с leverage()
        risk_usdt = proposed_stake * float(self.risk_pct.value)
        stake     = risk_usdt / (_leverage * sl_pct)

        logger.debug(
            "%s %s: R_pct=%.2f%%, stake=%.2f USDT (риск=%.2f USDT, proposed=%.2f)",
            pair, side, sl_pct * 100, stake, risk_usdt, proposed_stake,
        )

        stake = min(stake, max_stake)
        if min_stake is not None:
            stake = max(stake, min_stake)
        return stake

    # ═══════════════════════════════════════════════════════════════════════════
    # ПОДТВЕРЖДЕНИЕ ВХОДА: SL/TP + flash crash guard
    # ═══════════════════════════════════════════════════════════════════════════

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
        """
        Расчёт SL/TP от экстремума пинбара.
        Flash crash guard: SL > max_sl_pct → пропускаем.
        Сохраняем в trade_data[temp_key] с флагом tp_reached=False.
        """
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return True

        last        = df.iloc[-1]
        entry_price = float(last["close"])

        if side == "long":
            sl_price = float(last["pb_low"])
            risk     = entry_price - sl_price
            tp_price = entry_price + risk * float(self.rr_ratio.value)
        else:
            sl_price = float(last["pb_high"])
            risk     = sl_price - entry_price
            tp_price = entry_price - risk * float(self.rr_ratio.value)

        if risk <= 0:
            return False

        # Flash crash guard
        if entry_price > 0:
            sl_dist = abs(entry_price - sl_price) / entry_price
            if sl_dist > float(self.max_sl_pct.value):
                logger.info(
                    "%s — пропуск flash crash: SL-дистанция %.1f%% > max_sl_pct %.1f%%",
                    pair, sl_dist * 100, float(self.max_sl_pct.value) * 100,
                )
                return False

        temp_key = f"{pair}_{side}_{current_time.timestamp()}"
        self.trade_data[temp_key] = {
            "entry_price": entry_price,
            "sl_price":    sl_price,
            "tp_price":    tp_price,
            "risk":        risk,
            "side":        side,
            "entry_time":  None,
            "tp_reached":  False,
        }
        return True

    # ═══════════════════════════════════════════════════════════════════════════
    # ТАЙМАУТ ОРДЕРА: 4 свечи (4h)
    # ═══════════════════════════════════════════════════════════════════════════

    def check_entry_timeout(
        self,
        pair: str,
        trade: "Trade",
        order: Any,
        current_time: datetime,
        entry_tag: Optional[str] = None,
        **kwargs,
    ) -> bool:
        """Снимаем лимитный ордер если не исполнился за 4h."""
        return (current_time - trade.open_date_utc).total_seconds() > 4 * 3600

    # ═══════════════════════════════════════════════════════════════════════════
    # ORDER FILLED: перенос temp_key → trade.id
    # ═══════════════════════════════════════════════════════════════════════════

    def order_filled(
        self,
        pair: str,
        trade: Trade,
        order: Any,
        current_time: datetime,
        **kwargs,
    ) -> None:
        """Переносим данные из временного ключа в постоянный (trade.id)."""
        side = "long" if not trade.is_short else "short"
        for key, data in list(self.trade_data.items()):
            if isinstance(key, str) and key.startswith(f"{pair}_{side}_"):
                data["entry_time"] = trade.open_date_utc
                self.trade_data[trade.id] = data
                del self.trade_data[key]
                break

    # ═══════════════════════════════════════════════════════════════════════════
    # CUSTOM STOPLOSS: двухфазный ST-трейлинг
    # ═══════════════════════════════════════════════════════════════════════════

    def custom_stoploss(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        after_fill: bool,
        **kwargs,
    ) -> Optional[float]:
        """
        Фаза 1 (tp_reached=False): SL = экстремум пинбара (фиксированный).
        Фаза 2 (tp_reached=True):  SL = max(ST, entry) лонг / min(ST, entry) шорт.
                                   Breakeven floor: Фаза 2 не даёт убыток.

        КРИТИЧНО: return None (не return 1) при отсутствии данных!
        return 1 = "оставить без изменений" → для новой сделки без кэша = нет SL = зомби.
        return None = применить начальный stoploss из конфига (-0.10).
        """
        info = self.trade_data.get(trade.id)
        if info is None:
            return None  # ← ОБЯЗАТЕЛЬНО None, не 1!

        if info.get("tp_reached"):
            # ── Фаза 2: Supertrend trailing + breakeven floor ─────────────
            dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if dataframe.empty:
                return 1

            entry_price = info["entry_price"]
            st_level    = float(dataframe.iloc[-1]["supertrend"])

            if np.isnan(st_level) or st_level <= 0:
                sl_price = entry_price  # только breakeven
            elif not trade.is_short:
                sl_price = max(st_level, entry_price)
            else:
                sl_price = min(st_level, entry_price)

            # Защита от инвалидного уровня
            if not trade.is_short and sl_price >= current_rate:
                return 1
            if trade.is_short and sl_price <= current_rate:
                return 1

            return stoploss_from_absolute(
                sl_price,
                current_rate=current_rate,
                is_short=trade.is_short,
                leverage=trade.leverage,
            )

        # ── Фаза 1: SL от экстремума пинбара ─────────────────────────────
        sl_price = info["sl_price"]
        if not trade.is_short and sl_price >= current_rate:
            return 1
        if trade.is_short and sl_price <= current_rate:
            return 1

        return stoploss_from_absolute(
            sl_price,
            current_rate=current_rate,
            is_short=trade.is_short,
            leverage=trade.leverage,
        )

    # ═══════════════════════════════════════════════════════════════════════════
    # CUSTOM EXIT: двухфазный
    # ═══════════════════════════════════════════════════════════════════════════

    def custom_exit(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> Optional[str]:
        """
        Фаза 1: TP достигнут + ST подтверждает → tp_reached=True (Фаза 2).
                TP достигнут, ST против нас     → 'take_profit'.
        Фаза 2: ST развернулся против позиции   → 'supertrend_exit'.
        """
        info = self.trade_data.get(trade.id)
        if info is None:
            return None

        # Пропускаем первую 1h свечу после входа
        if info.get("entry_time"):
            if 0 < (current_time - info["entry_time"]).total_seconds() < 3600:
                return None

        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None

        c        = df.iloc[-1]
        tp_price = info["tp_price"]
        st_dir   = int(c["supertrend_dir"]) if not np.isnan(c["supertrend_dir"]) else 0
        is_long  = not trade.is_short

        # ── Фаза 2: держим пока ST попутный ──────────────────────────────
        if info.get("tp_reached"):
            if is_long  and st_dir != 1:
                return "supertrend_exit"
            if not is_long and st_dir != -1:
                return "supertrend_exit"
            return None

        # ── Фаза 1: ожидаем TP ───────────────────────────────────────────
        tp_hit = (
            (is_long     and float(c["high"]) >= tp_price)
            or (not is_long and float(c["low"])  <= tp_price)
        )

        if tp_hit:
            st_confirms = (is_long and st_dir == 1) or (not is_long and st_dir == -1)
            if st_confirms:
                info["tp_reached"] = True
                return None  # переходим в Фазу 2
            return "take_profit"

        return None

    # ═══════════════════════════════════════════════════════════════════════════
    # ОЧИСТКА КЭША: 24h (не 1h!)
    # ═══════════════════════════════════════════════════════════════════════════

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        """
        Очистка временных ключей старше 24h.

        ВАЖНО: 24h (86400), НЕ 1h!
        При лимитных ордерах ключ может жить 2+ свечи до order_filled.
        При 1h таймауте ключ удаляется до вызова order_filled →
        trade_data[trade.id] = None → custom_stoploss возвращает None →
        применяется глобальный -0.10 вместо SL от пинбара.
        """
        keys_to_remove = []
        for key in list(self.trade_data.keys()):
            if isinstance(key, str) and "_" in key:
                try:
                    timestamp = float(key.split("_")[-1])
                    if current_time.timestamp() - timestamp > 86400:  # 24h
                        keys_to_remove.append(key)
                except (ValueError, IndexError):
                    pass
        for key in keys_to_remove:
            self.trade_data.pop(key, None)

    # ═══════════════════════════════════════════════════════════════════════════
    # ПЛЕЧО
    # ═══════════════════════════════════════════════════════════════════════════

    def leverage(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_leverage: float,
        max_leverage: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> float:
        """Плечо 10× (ограничено максимальным доступным на бирже)."""
        return min(10.0, max_leverage)

    def version(self) -> str:
        return "3.0.0-combo-d"
