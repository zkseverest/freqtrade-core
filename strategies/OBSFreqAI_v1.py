"""
OBSFreqAI_v1 — Outside Bar + FreqAI ML фильтр (1H)
====================================================
База: OBS_v3C_v7 (4H). Адаптация на 1H с FreqAI ML фильтром.

Убраны (vs OBS_v3C_v7):
  - fractal уровни (fractal_order, fractal_zone_width)
  - close position filter (enable_close_position_filter, close_min/max_percent)
  - body ratio filter (min_body_ratio)
  - leverage 10x → 3x (безопаснее для первого теста)

Паттерн входа (минимальный):
  - Outside Bar: high > prev_high AND low < prev_low
  - Тело поглощает тело: close > prev_open (long) / close < prev_open (short)
  - Направление: бычья (long) / медвежья (short) свеча

ML фильтр — T4 (5 горизонтов rolling mean):
  &-ret_4h, &-ret_8h, &-ret_12h, &-ret_16h, &-ret_20h
  Все 5 > min_return (long) / < -min_return (short) + do_predict==1

SL / TP:
  - SL: low (long) / high (short) OBS свечи × (1 ± SL_OFFSET)
  - TP: entry ± risk × rr_ratio (default 2.0)
  - Хард-экзит по времени: max_trade_hours (default 28h)

Feature engineering: идентично PAComboFreqAI_v1
  - expand_all: RSI, ADX, MFI, MOM, dist_ema, BB width/pos, ATR% × periods × TFs
  - expand_basic: close_pct, high/low_pct, volume_pct, структура свечи × TFs
  - standard: время, OBS структура (2 свечи), VWAP, Ишимоку, Кельтнер, фракталы, 1d контекст

Модель: LightGBMRegressorMultiTarget
Таймфрейм: 1H | include_timeframes: ["1h", "4h"]
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional
from datetime import datetime

import numpy as np
import pandas as pd
from pandas import DataFrame
import talib.abstract as ta

from freqtrade.persistence import Trade
from freqtrade.strategy import (
    DecimalParameter, IntParameter,
    IStrategy, stoploss_from_absolute,
)

logger = logging.getLogger(__name__)


class OBSFreqAI_v1(IStrategy):
    """Outside Bar паттерн + FreqAI T4 ML фильтр на 1H."""

    INTERFACE_VERSION = 3

    timeframe = "1h"
    startup_candle_count: int = 200

    can_short = True
    process_only_new_candles = True
    position_adjustment_enable = False

    # Backstop стоп (custom_stoploss срабатывает раньше)
    stoploss    = -0.10
    minimal_roi = {"0": 100.0}

    use_custom_stoploss        = True
    trailing_stop              = False
    use_exit_signal            = True
    exit_profit_only           = False
    ignore_roi_if_entry_signal = False

    # Смещение SL от low/high OBS свечи (0.1%)
    SL_OFFSET: float = 0.001

    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }
    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    # ── ML параметры ──────────────────────────────────────────────────────────────
    min_return = DecimalParameter(
        0.001, 0.01, default=0.003, decimals=4,
        space="buy", optimize=True, load=True,
    )

    # ── RR для TP ─────────────────────────────────────────────────────────────────
    rr_ratio = DecimalParameter(
        1.5, 3.0, default=2.0, decimals=1,
        space="sell", optimize=True, load=True,
    )

    # ── Хард-экзит по времени ─────────────────────────────────────────────────────
    max_trade_hours = IntParameter(
        4, 48, default=28, step=4,
        space="sell", optimize=True, load=True,
    )

    plot_config = {
        "main_plot": {},
        "subplots": {
            "Паттерны": {
                "obs_long":  {"color": "lightgreen", "type": "bar"},
                "obs_short": {"color": "salmon",     "type": "bar"},
            },
            "ML_T1": {
                "&-ret_4h": {"color": "lightblue"},
                "&-ret_8h": {"color": "blue"},
            },
            "ML_T2": {
                "&-ret_12h": {"color": "orange"},
                "&-ret_16h": {"color": "darkorange"},
                "&-ret_20h": {"color": "red"},
            },
        },
    }

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        self.trade_data: Dict[Any, Dict[str, Any]] = {}

    def informative_pairs(self) -> list:
        """
        Регистрируем 1d свечи для всех пар из вайтлиста.
        Без этого dp.get_pair_dataframe(pair, "1d") возвращает пустой df в live/dry-run.
        """
        pairs = self.dp.current_whitelist()
        return [(pair, "1d") for pair in pairs]

    # ──────────────────────────────────────────────────────────────────────────────
    # ВСПОМОГАТЕЛЬНЫЙ МЕТОД — SuperTrend
    # ──────────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _supertrend(
        df: DataFrame, period: int = 10, mult: float = 3.0
    ) -> tuple:
        """SuperTrend: возвращает (линия, направление 1.0=бычий/-1.0=медвежий)."""
        atr   = ta.ATR(df, timeperiod=period)
        hl2   = (df["high"] + df["low"]) / 2.0
        upper = hl2 + mult * atr
        lower = hl2 - mult * atr

        st_line = pd.Series(index=df.index, dtype=float)
        st_dir  = pd.Series(index=df.index, dtype=float)

        for i in range(len(df)):
            if pd.isna(atr.iloc[i]):
                st_line.iloc[i] = np.nan
                st_dir.iloc[i]  = 1.0
                continue
            if i == 0:
                st_line.iloc[i] = lower.iloc[i]
                st_dir.iloc[i]  = 1.0
                continue
            prev_l = st_line.iloc[i - 1]
            prev_d = st_dir.iloc[i - 1]
            close  = df["close"].iloc[i]
            if prev_d == 1.0:
                cur = max(lower.iloc[i], prev_l)
                if close < cur:
                    cur   = upper.iloc[i]
                    d_cur = -1.0
                else:
                    d_cur = 1.0
            else:
                cur = min(upper.iloc[i], prev_l)
                if close > cur:
                    cur   = lower.iloc[i]
                    d_cur = 1.0
                else:
                    d_cur = -1.0
            st_line.iloc[i] = cur
            st_dir.iloc[i]  = d_cur

        return st_line, st_dir

    # ──────────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING — expand_all
    # ──────────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Периодичные индикаторы.
        FreqAI умножит на indicator_periods_candles × include_timeframes.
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
        dataframe[f"%-bb_pos-{period}"]   = (
            (dataframe["close"] - bb_lower) / (bb_upper - bb_lower + 1e-9)
        ).clip(0.0, 1.0)

        atr = ta.ATR(dataframe, timeperiod=period)
        dataframe[f"%-atr_pct-{period}"] = atr / (dataframe["close"] + 1e-9)

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING — expand_basic
    # ──────────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Базовые price action фичи. Умножаются на TFs и shifts.
        ВАЖНО: metadata: dict обязателен — иначе FreqAI молча игнорирует метод.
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

    # ──────────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING — standard
    # ──────────────────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Уникальные фичи (не умножаются FreqAI):
          1. Время (час, день, выходные)
          2. OBS структура — качество паттерна (2 свечи)
          3. VWAP и объём (+ vol_trend)
          4. Ишимоку
          5. Каналы Кельтнера
          6. SuperTrend дистанция
          7. Фракталы Вильямса
          8. Контекст 4H (rsi, adx, atr, close_pct, trend, ema_cross)
          9. Дневной контекст (через dp + informative_pairs)
        """
        if dataframe.empty:
            return dataframe

        c   = dataframe["close"]
        eps = 1e-9

        # ── 1. Временны́е фичи ────────────────────────────────────────────────────
        dataframe["%-day_of_week"] = dataframe["date"].dt.dayofweek / 6.0
        dataframe["%-hour_of_day"] = dataframe["date"].dt.hour / 23.0
        dataframe["%-is_weekend"]  = (
            dataframe["date"].dt.dayofweek.isin([5, 6]).astype(float)
        )

        # ── 2. OBS структура (2 свечи) ────────────────────────────────────────────
        # Контекст паттерна: насколько текущая свеча поглощает предыдущую
        prev_high  = dataframe["high"].shift(1)
        prev_low   = dataframe["low"].shift(1)
        prev_range = prev_high - prev_low + eps
        cur_range  = dataframe["high"] - dataframe["low"] + eps
        prev_body  = abs(dataframe["close"].shift(1) - dataframe["open"].shift(1))
        cur_body   = abs(dataframe["close"] - dataframe["open"])

        # Расширение за предыдущие high/low (нормировано на диапазон пред. свечи)
        dataframe["%-obs_ext_up"]    = (
            (dataframe["high"] - prev_high) / prev_range
        ).clip(0.0, 3.0)
        dataframe["%-obs_ext_down"]  = (
            (prev_low - dataframe["low"]) / prev_range
        ).clip(0.0, 3.0)
        # Отношение диапазонов текущей и предыдущей свечи
        dataframe["%-obs_range_ratio"] = (cur_range / prev_range).clip(0.0, 5.0)
        # Поглощение тела (текущее тело / предыдущее тело)
        dataframe["%-obs_body_engulf"] = (cur_body / (prev_body + eps)).clip(0.0, 5.0)
        # Позиция закрытия внутри текущей свечи [0=у low, 1=у high]
        dataframe["%-obs_close_pos"]   = (
            (c - dataframe["low"]) / cur_range
        ).clip(0.0, 1.0)

        # ── 2б. Размер OBS относительно типичной волатильности ────────────────────
        # ATR(14) как прокси типичного диапазона свечи
        atr14 = ta.ATR(dataframe, timeperiod=14)
        dataframe["%-obs_range_vs_atr"] = (cur_range / (atr14 + eps)).clip(0.0, 5.0)

        # ── 2в. Направление предыдущей свечи ─────────────────────────────────────
        # +1 = бычья (close > open), -1 = медвежья
        dataframe["%-prev_candle_dir"] = np.where(
            dataframe["close"].shift(1) > dataframe["open"].shift(1), 1.0, -1.0
        )
        # Направление свечи n-2 (позволяет видеть смену направления)
        dataframe["%-prev2_candle_dir"] = np.where(
            dataframe["close"].shift(2) > dataframe["open"].shift(2), 1.0, -1.0
        )

        # ── 2г. Последовательные свечи в одном направлении ───────────────────────
        # Считаем количество подряд бычьих/медвежьих свечей ДО текущей (1..N)
        # Положительное значение = N бычьих подряд, отрицательное = N медвежьих
        candle_dir = np.where(
            dataframe["close"] > dataframe["open"], 1, -1
        )
        consecutive = np.zeros(len(dataframe), dtype=float)
        for i in range(1, len(dataframe)):
            if candle_dir[i - 1] == 1:
                consecutive[i] = consecutive[i - 1] + 1 if consecutive[i - 1] >= 0 else 1
            else:
                consecutive[i] = consecutive[i - 1] - 1 if consecutive[i - 1] <= 0 else -1
        # Нормируем: делим на 10 (типично 1–5 свечей подряд → [-0.5, 0.5])
        dataframe["%-consec_candles"] = (consecutive / 10.0).clip(-1.0, 1.0)

        # ── 3. VWAP и объём ───────────────────────────────────────────────────────
        tp   = (dataframe["high"] + dataframe["low"] + c) / 3.0
        tp_v = tp * dataframe["volume"]
        vwap = (
            tp_v.rolling(20, min_periods=5).sum() /
            (dataframe["volume"].rolling(20, min_periods=5).sum() + eps)
        )
        dataframe["%-dist_vwap"]    = ((c - vwap) / (c + eps)).clip(-0.2, 0.2)
        vm20 = dataframe["volume"].rolling(20, min_periods=5).mean() + eps
        vm50 = dataframe["volume"].rolling(50, min_periods=10).mean() + eps
        dataframe["%-vol_spike"]    = (dataframe["volume"] / vm20).clip(0.0, 10.0)
        dataframe["%-vol_ma_ratio"] = (vm20 / vm50).clip(0.0, 5.0)
        dataframe["%-vol_trend"]    = (
            dataframe["volume"].rolling(5, min_periods=2).mean() / vm20
        ).clip(0.0, 5.0)

        # ── 4. Ишимоку ────────────────────────────────────────────────────────────
        tenkan   = (
            dataframe["high"].rolling(9).max() + dataframe["low"].rolling(9).min()
        ) / 2.0
        kijun    = (
            dataframe["high"].rolling(26).max() + dataframe["low"].rolling(26).min()
        ) / 2.0
        senkou_a = ((tenkan + kijun) / 2.0).shift(26)
        senkou_b = (
            (dataframe["high"].rolling(52).max() + dataframe["low"].rolling(52).min()) / 2.0
        ).shift(26)

        dataframe["%-ichi_tk_diff"]   = ((tenkan - kijun) / (c + eps)).clip(-0.1, 0.1)
        cloud_top = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
        cloud_bot = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)
        dataframe["%-dist_cloud_top"] = ((c - cloud_top) / (c + eps)).clip(-0.1, 0.1)
        dataframe["%-dist_cloud_bot"] = ((c - cloud_bot) / (c + eps)).clip(-0.1, 0.1)

        # ── 5. Каналы Кельтнера ───────────────────────────────────────────────────
        kc_ema = ta.EMA(dataframe, timeperiod=20)
        kc_atr = ta.ATR(dataframe, timeperiod=20)
        dataframe["%-dist_kc_upper"] = (
            (c - kc_ema - 2.0 * kc_atr) / (c + eps)
        ).clip(-0.1, 0.1)
        dataframe["%-dist_kc_lower"] = (
            (c - kc_ema + 2.0 * kc_atr) / (c + eps)
        ).clip(-0.1, 0.1)

        # ── 6. SuperTrend дистанция ───────────────────────────────────────────────
        st_line, _ = self._supertrend(dataframe, period=10, mult=3.0)
        dataframe["%-dist_supertrend"] = ((c - st_line) / (c + eps)).clip(-0.15, 0.15)

        # ── 7. Фракталы Вильямса ──────────────────────────────────────────────────
        r5max  = dataframe["high"].rolling(5, min_periods=5).max()
        r5min  = dataframe["low"].rolling(5,  min_periods=5).min()
        frac_h = (dataframe["high"].shift(2) == r5max.shift(2)).astype(float)
        frac_l = (dataframe["low"].shift(2)  == r5min.shift(2)).astype(float)
        dataframe["%-fractal_high"] = frac_h
        dataframe["%-fractal_low"]  = frac_l
        last_fh = dataframe["high"].where(frac_h == 1).ffill()
        last_fl = dataframe["low"].where(frac_l == 1).ffill()
        dataframe["%-dist_frac_high"] = ((c - last_fh) / (c + eps)).clip(-0.2, 0.2)
        dataframe["%-dist_frac_low"]  = ((c - last_fl) / (c + eps)).clip(-0.2, 0.2)

        # ── 8. Контекст 4H (через dp — "4h" в include_timeframes) ───────────────────
        pair   = metadata.get("pair", "")
        h4_df  = self.dp.get_pair_dataframe(pair, "4h")
        if not h4_df.empty:
            h4       = h4_df.copy()
            h4_ema20 = ta.EMA(h4, timeperiod=20)
            h4_ema50 = ta.EMA(h4, timeperiod=50)
            h4["%-4h_rsi"]       = ta.RSI(h4, timeperiod=14) / 100.0
            h4["%-4h_adx"]       = ta.ADX(h4, timeperiod=14) / 100.0
            h4["%-4h_atr_pct"]   = (ta.ATR(h4, timeperiod=14) / (h4["close"] + eps)).clip(0.0, 0.2)
            h4["%-4h_close_pct"] = h4["close"].pct_change().clip(-0.2, 0.2)
            h4["%-4h_trend"]     = np.where(
                h4["close"] > h4_ema20,
                np.where(h4["close"] > h4_ema50, 1.0, 0.5),
                0.0,
            )
            h4["%-4h_ema_cross"] = (
                (h4_ema20 - h4_ema50) / (h4["close"] + eps)
            ).clip(-0.1, 0.1)
            h4_cols = ["date", "%-4h_rsi", "%-4h_adx", "%-4h_atr_pct",
                       "%-4h_close_pct", "%-4h_trend", "%-4h_ema_cross"]
            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                h4[h4_cols].sort_values("date"),
                on="date", direction="backward",
            )
            dataframe = dataframe.sort_values("date").reset_index(drop=True)
            for col in h4_cols[1:]:
                dataframe[col] = dataframe[col].fillna(0.0)
        else:
            for col in ["%-4h_rsi", "%-4h_adx", "%-4h_atr_pct",
                        "%-4h_close_pct", "%-4h_trend", "%-4h_ema_cross"]:
                dataframe[col] = 0.0

        # ── 9. Дневной контекст (через dp — informative_pairs зарегистрирован) ────
        pair = metadata.get("pair", "")
        d    = self.dp.get_pair_dataframe(pair, "1d")
        if not d.empty:
            d_ema20 = ta.EMA(d, timeperiod=20)
            d_ema50 = ta.EMA(d, timeperiod=50)
            d["%-1d_rsi"]      = ta.RSI(d, timeperiod=14) / 100.0
            d["%-1d_adx"]      = ta.ADX(d, timeperiod=14) / 100.0
            d["%-1d_atr_pct"]  = (ta.ATR(d, timeperiod=14) / (d["close"] + eps)).clip(0.0, 0.2)
            d["%-1d_trend"]    = np.where(
                d["close"] > d_ema20,
                np.where(d["close"] > d_ema50, 1.0, 0.5),
                0.0,
            )
            d["%-1d_ema_cross"] = (
                (d_ema20 - d_ema50) / (d["close"] + eps)
            ).clip(-0.1, 0.1)
            d_cols = [
                "date", "%-1d_rsi", "%-1d_adx", "%-1d_atr_pct",
                "%-1d_trend", "%-1d_ema_cross",
            ]
            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                d[d_cols].sort_values("date"),
                on="date",
                direction="backward",
            )
            dataframe = dataframe.sort_values("date").reset_index(drop=True)
            for col in d_cols[1:]:
                dataframe[col] = dataframe[col].fillna(0.0)
        else:
            for col in ["%-1d_rsi", "%-1d_adx", "%-1d_atr_pct", "%-1d_trend", "%-1d_ema_cross"]:
                dataframe[col] = 0.0

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────────
    # ТАРГЕТЫ — T4 (5 горизонтов rolling mean)
    # ──────────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        T4 таргеты: 5 горизонтов rolling mean.
        Формула официального шаблона: close.shift(-N).rolling(N).mean() / close - 1
        label_period_candles = 24 (в конфиге) — самый дальний горизонт.
        """
        cv  = dataframe["close"]
        eps = 1e-9

        dataframe["&-ret_4h"]  = (
            cv.shift(-4).rolling(4).mean() / (cv + eps) - 1
        ).clip(-0.08, 0.08).fillna(0.0)

        dataframe["&-ret_8h"]  = (
            cv.shift(-8).rolling(8).mean() / (cv + eps) - 1
        ).clip(-0.08, 0.08).fillna(0.0)

        dataframe["&-ret_12h"] = (
            cv.shift(-12).rolling(12).mean() / (cv + eps) - 1
        ).clip(-0.10, 0.10).fillna(0.0)

        dataframe["&-ret_16h"] = (
            cv.shift(-16).rolling(16).mean() / (cv + eps) - 1
        ).clip(-0.12, 0.12).fillna(0.0)

        dataframe["&-ret_20h"] = (
            cv.shift(-20).rolling(20).mean() / (cv + eps) - 1
        ).clip(-0.15, 0.15).fillna(0.0)

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────────
    # POPULATE INDICATORS
    # ──────────────────────────────────────────────────────────────────────────────

    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        1. Вычисляем OBS паттерн и SL уровни.
        2. freqai.start() — ОБЯЗАТЕЛЬНО ПОСЛЕДНИМ.
        """
        if dataframe.empty:
            return dataframe

        # ── OBS паттерн ───────────────────────────────────────────────────────────
        dataframe["prev_high"] = dataframe["high"].shift(1)
        dataframe["prev_low"]  = dataframe["low"].shift(1)
        dataframe["prev_open"] = dataframe["open"].shift(1)

        # Базовое условие: тени поглощают предыдущую свечу
        is_ob = (
            (dataframe["high"] > dataframe["prev_high"]) &
            (dataframe["low"]  < dataframe["prev_low"])
        )

        # Условие поглощения тела (v6): тело перекрывает тело предыдущей свечи
        dataframe["obs_long"]  = (
            is_ob &
            (dataframe["close"] > dataframe["open"]) &
            (dataframe["close"] > dataframe["prev_open"])
        )
        dataframe["obs_short"] = (
            is_ob &
            (dataframe["close"] < dataframe["open"]) &
            (dataframe["close"] < dataframe["prev_open"])
        )

        # SL уровни: low текущей свечи (long) / high текущей свечи (short)
        dataframe["obs_sl_long"]  = dataframe["low"]
        dataframe["obs_sl_short"] = dataframe["high"]

        # ── FreqAI — ПОСЛЕДНИМ ────────────────────────────────────────────────────
        dataframe = self.freqai.start(dataframe, metadata, self)

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА / ВЫХОДА
    # ──────────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Вход: OBS паттерн AND все 5 T4 таргетов согласованы AND do_predict==1.
        Если ML колонки отсутствуют (первый запуск до обучения) — входим по паттерну.
        """
        targets = ["&-ret_4h", "&-ret_8h", "&-ret_12h", "&-ret_16h", "&-ret_20h"]
        has_ml  = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
        )
        thr = float(self.min_return.value)

        dataframe["enter_long"]  = 0
        dataframe["enter_short"] = 0
        dataframe["enter_tag"]   = ""

        if has_ml:
            ml_long  = (
                (dataframe["&-ret_4h"]  > thr) &
                (dataframe["&-ret_8h"]  > thr) &
                (dataframe["&-ret_12h"] > thr) &
                (dataframe["&-ret_16h"] > thr) &
                (dataframe["&-ret_20h"] > thr) &
                (dataframe["do_predict"] == 1)
            )
            ml_short = (
                (dataframe["&-ret_4h"]  < -thr) &
                (dataframe["&-ret_8h"]  < -thr) &
                (dataframe["&-ret_12h"] < -thr) &
                (dataframe["&-ret_16h"] < -thr) &
                (dataframe["&-ret_20h"] < -thr) &
                (dataframe["do_predict"] == 1)
            )
        else:
            # Режим отладки без ML модели — паттерн как есть
            ml_long  = pd.Series(True, index=dataframe.index)
            ml_short = pd.Series(True, index=dataframe.index)

        long_mask  = dataframe["obs_long"]  & ml_long
        short_mask = dataframe["obs_short"] & ml_short

        dataframe.loc[long_mask,  "enter_long"]  = 1
        dataframe.loc[long_mask,  "enter_tag"]   = "obs_long"
        dataframe.loc[short_mask, "enter_short"] = 1
        dataframe.loc[short_mask, "enter_tag"]   = "obs_short"

        return dataframe

    def populate_exit_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """Выход через custom_exit (TP / время) и custom_stoploss (SL)."""
        dataframe["exit_long"]  = 0
        dataframe["exit_short"] = 0
        return dataframe

    # ──────────────────────────────────────────────────────────────────────────────
    # ПЛЕЧО
    # ──────────────────────────────────────────────────────────────────────────────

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
        """Плечо 2x для первого тестирования."""
        return min(2.0, max_leverage)

    # ──────────────────────────────────────────────────────────────────────────────
    # ЦЕНА ВХОДА — close сигнальной свечи
    # ──────────────────────────────────────────────────────────────────────────────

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
        """Лимитный ордер по close сигнальной свечи (исполняется мгновенно на следующей)."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return proposed_rate
        return float(df.iloc[-1]["close"])

    # ──────────────────────────────────────────────────────────────────────────────
    # ПОДТВЕРЖДЕНИЕ ВХОДА — сохраняем SL/TP данные сделки
    # ──────────────────────────────────────────────────────────────────────────────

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
        Вычисляем SL по low/high OBS свечи, рассчитываем TP.
        Сохраняем в trade_data для использования в custom_exit и custom_stoploss.
        """
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return True

        last = df.iloc[-1]
        ep   = float(last["close"])  # цена входа = close сигнальной свечи

        if side == "long":
            sl_lvl   = float(last["obs_sl_long"])
            sl_price = sl_lvl * (1.0 - self.SL_OFFSET)
            risk     = ep - sl_price
            tp_price = ep + risk * float(self.rr_ratio.value)
        else:
            sl_lvl   = float(last["obs_sl_short"])
            sl_price = sl_lvl * (1.0 + self.SL_OFFSET)
            risk     = sl_price - ep
            tp_price = ep - risk * float(self.rr_ratio.value)

        if risk <= 0:
            logger.warning("[OBSFreqAI_v1] %s %s: risk<=0, пропускаем вход", pair, side)
            return False

        temp_key = f"{pair}_{side}_{current_time.timestamp()}"
        self.trade_data[temp_key] = {
            "entry_price": ep,
            "sl_price":    sl_price,
            "tp_price":    tp_price,
            "risk":        risk,
            "side":        side,
            "entry_time":  None,
        }
        logger.info(
            "[OBSFreqAI_v1] %s %s: ep=%.5f sl=%.5f tp=%.5f risk=%.5f rr=%.1f",
            pair, side, ep, sl_price, tp_price, risk, self.rr_ratio.value,
        )
        return True

    def order_filled(
        self,
        pair: str,
        trade: Trade,
        order: Any,
        current_time: datetime,
        **kwargs,
    ) -> None:
        """Переносим временный ключ → trade.id после исполнения ордера."""
        side    = "long" if not trade.is_short else "short"
        prefix  = f"{pair}_{side}_"
        matching = [
            (k, v) for k, v in list(self.trade_data.items())
            if isinstance(k, str) and k.startswith(prefix)
        ]
        if not matching:
            return
        latest_k, latest_v = max(matching, key=lambda x: float(x[0].split("_")[-1]))
        latest_v["entry_time"] = trade.open_date_utc
        self.trade_data[trade.id] = latest_v
        for k, _ in matching:
            self.trade_data.pop(k, None)

    # ──────────────────────────────────────────────────────────────────────────────
    # ТАЙМАУТ ОРДЕРА
    # ──────────────────────────────────────────────────────────────────────────────

    def check_entry_timeout(
        self,
        pair: str,
        trade: "Trade",
        order: Any,
        current_time: datetime,
        entry_tag: Optional[str] = None,
        **kwargs,
    ) -> bool:
        """Снимаем ордер если не исполнился за 4h (4 свечи 1H)."""
        return (current_time - trade.open_date_utc).total_seconds() > 4 * 3600

    # ──────────────────────────────────────────────────────────────────────────────
    # ВЫХОД — TP + хард-экзит по времени
    # ──────────────────────────────────────────────────────────────────────────────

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
        1. Хард-экзит: если сделка >= max_trade_hours → закрываем.
        2. TP: если цена достигла take-profit уровня по high/low свечи.
        """
        # Хард-экзит по времени
        dur_h = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        if dur_h >= float(self.max_trade_hours.value):
            logger.info("[OBSFreqAI_v1] %s: time_exit после %.1fh", pair, dur_h)
            return "time_exit"

        # TP через сохранённые данные сделки
        info = self.trade_data.get(trade.id)
        if info is None:
            return None

        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None

        last = df.iloc[-1]

        if not trade.is_short:
            if float(last["high"]) >= info["tp_price"]:
                logger.info("[OBSFreqAI_v1] %s: tp_long @ %.5f", pair, info["tp_price"])
                return "tp_long"
        else:
            if float(last["low"]) <= info["tp_price"]:
                logger.info("[OBSFreqAI_v1] %s: tp_short @ %.5f", pair, info["tp_price"])
                return "tp_short"

        return None

    # ──────────────────────────────────────────────────────────────────────────────
    # СТОП-ЛОСС
    # ──────────────────────────────────────────────────────────────────────────────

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
        Структурный SL: low (long) / high (short) OBS сигнальной свечи.
        stoploss_from_absolute корректно пересчитывает с учётом плеча.
        """
        info = self.trade_data.get(trade.id)
        if info is None:
            return 1.0

        sl_price = info["sl_price"]

        # Защита: цена уже прошла SL — не двигаем стоп в убыток
        if not trade.is_short and sl_price >= current_rate:
            return 1.0
        if trade.is_short and sl_price <= current_rate:
            return 1.0

        return stoploss_from_absolute(
            sl_price,
            current_rate=current_rate,
            is_short=trade.is_short,
            leverage=trade.leverage,
        )
