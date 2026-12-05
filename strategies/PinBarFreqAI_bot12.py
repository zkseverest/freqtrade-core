"""
PinBarFreqAI_bot12 — самодостаточная стратегия для dry-run (без наследования)
=============================================================================

Объединяет цепочку:
  PPRFreqAI_v1 → PPRFreqAI_v5 → PPRFreqAI_v5_M
  → PinBarFreqAI_v0 → PinBarFreqAI_v0_1 → PinBarFreqAI_v0_5 → v0_5_L10

Ключевые параметры:
- Паттерн: пин-бар v0 (body ≤ 40%, signal_wick ≥ 45%, wick/opp ≥ 1.5×)
- Фичи: анатомия свечи + контекст 3 свечи + 4h/1d контекст + Ichimoku + Keltner
- Таргеты: 5 rolling mean горизонтов (4h, 8h, 12h, 16h, 20h)
- Фильтр входа: ближние горизонты (4h, 8h) > thr × consensus_factor (2×)
- Выход: двухфазный — Фаза 1 пин-бар SL/TP, Фаза 2 Supertrend trailing
- Плечо: 10× (ограничено биржей)
- Flash crash guard: max_sl_pct = 7%
"""

from __future__ import annotations

import csv
import logging
import os
import threading
from typing import Any, Dict, Optional
from datetime import datetime

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import (
    DecimalParameter, IntParameter, IStrategy, stoploss_from_absolute,
)

logger = logging.getLogger(__name__)

# ── Диагностическое логирование BT-DR анализ ────────────────────────────────
_DIAG_LOCK = threading.Lock()
_DIAG_DIR  = "/freqtrade/user_data/logs"


def _diag_write(filename: str, row: dict) -> None:
    """Записывает строку в CSV-файл для диагностики (thread-safe, append)."""
    try:
        path = os.path.join(_DIAG_DIR, filename)
        os.makedirs(_DIAG_DIR, exist_ok=True)
        with _DIAG_LOCK:
            write_header = not os.path.exists(path) or os.path.getsize(path) == 0
            with open(path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                if write_header:
                    w.writeheader()
                w.writerow(row)
    except Exception as exc:
        logger.warning("[diag_write] ошибка: %s", exc)
# ─────────────────────────────────────────────────────────────────────────────


class PinBarFreqAI_bot12(IStrategy):
    """
    PinBar + FreqAI: pin bar паттерн, 5 multi-horizon таргетов,
    двухфазный Supertrend выход, плечо 10×, flash crash guard 7%.
    """

    INTERFACE_VERSION = 3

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

    # Смещение SL от экстремума пин-бара (0.1%)
    SL_OFFSET: float = 0.001

    # ── Параметры ──────────────────────────────────────────────────────────────
    # RR для TP (1:2 по умолчанию)
    rr_ratio = DecimalParameter(1.5, 3.0, default=2.0, decimals=1, space="sell")

    # Порог согласованности таргетов
    min_return = DecimalParameter(0.001, 0.01, default=0.003, decimals=4, space="buy")

    # Хард-экзит по времени (не используется в текущей логике custom_exit,
    # сохранён для совместимости с hyperopt параметрами конфига)
    max_trade_hours = IntParameter(
        low=4, high=36, default=28, step=4, space="sell", optimize=True, load=True,
    )

    # SMA для вспомогательного индикатора тренда
    sma_period = IntParameter(12, 48, default=24, space="buy")

    # Flash crash guard: SL дальше max_sl_pct → пропускаем вход
    # При плече 10×: SL 7% = 70% маржи (риск ликвидации при 10%)
    max_sl_pct = DecimalParameter(0.05, 0.20, default=0.07, space="buy", optimize=False)

    # Параметры Supertrend для двухфазного выхода
    supertrend_period     = IntParameter(5, 21, default=10, space="sell")
    supertrend_multiplier = DecimalParameter(0.5, 3.0, default=1.0, space="sell")

    # Мультипликатор для ближних горизонтов (consensus_factor × min_return)
    consensus_factor = DecimalParameter(1.5, 3.0, default=2.0, space="buy", optimize=True)

    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }
    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    plot_config = {
        "main_plot": {
            "sma_trend":  {"color": "orange"},
            "supertrend": {"color": "purple"},
        },
        "subplots": {
            "Signals": {
                "pin_long_mark":  {"color": "green", "type": "bar"},
                "pin_short_mark": {"color": "red",   "type": "bar"},
            },
            "Targets": {
                "&-ret_4h":  {"color": "lightblue"},
                "&-ret_12h": {"color": "blue"},
                "&-ret_20h": {"color": "darkblue"},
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

    @staticmethod
    def _supertrend_vec(
        df: DataFrame, period: int = 10, mult: float = 3.0
    ) -> tuple:
        """
        Векторизованный SuperTrend для feature engineering (%-dist_supertrend).
        Возвращает (st_line, direction): direction=+1 бычий, -1 медвежий.
        """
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
            if dir_vals[i - 1] == 1.0:
                curr_lower = (
                    max(lower_arr[i], st_vals[i - 1])
                    if not np.isnan(st_vals[i - 1]) else lower_arr[i]
                )
                if closes[i] >= curr_lower:
                    st_vals[i]  = curr_lower
                    dir_vals[i] = 1.0
                else:
                    st_vals[i]  = upper_arr[i]
                    dir_vals[i] = -1.0
            else:
                curr_upper = (
                    min(upper_arr[i], st_vals[i - 1])
                    if not np.isnan(st_vals[i - 1]) else upper_arr[i]
                )
                if closes[i] <= curr_upper:
                    st_vals[i]  = curr_upper
                    dir_vals[i] = -1.0
                else:
                    st_vals[i]  = lower_arr[i]
                    dir_vals[i] = 1.0

        return (
            pd.Series(st_vals, index=df.index),
            pd.Series(dir_vals, index=df.index),
        )

    def _compute_supertrend(
        self, dataframe: DataFrame, period: int, multiplier: float
    ) -> tuple:
        """
        SuperTrend через явный цикл — для custom_stoploss (Фаза 2).
        Альтернативная реализация, даёт колонку 'supertrend' и 'supertrend_dir'.
        Возвращает (supertrend Series, direction Series).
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

            upper[i] = upper_raw[i] if close[i - 1] > upper[i - 1] else min(upper_raw[i], upper[i - 1])
            lower[i] = lower_raw[i] if close[i - 1] < lower[i - 1] else max(lower_raw[i], lower[i - 1])

            if direction[i - 1] == -1:
                if close[i] > upper[i]:
                    st[i]        = lower[i]
                    direction[i] = 1
                else:
                    st[i]        = upper[i]
                    direction[i] = -1
            else:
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
    # ИНФОРМАЦИОННЫЕ ПАРЫ
    # ═══════════════════════════════════════════════════════════════════════════

    def informative_pairs(self) -> list:
        """Регистрируем 1d свечи для всех пар вайтлиста."""
        pairs = self.dp.current_whitelist()
        return [(pair, "1d") for pair in pairs]

    # ═══════════════════════════════════════════════════════════════════════════
    # FEATURE ENGINEERING — expand_all
    # ═══════════════════════════════════════════════════════════════════════════

    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Периодичные индикаторы — FreqAI расширит на timeframes × indicator_periods.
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
        ВАЖНО: metadata: dict обязателен — иначе FreqAI игнорирует метод!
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

        dataframe["%-body_ratio"]       = (body        / candle_range).clip(0.0, 1.0)
        dataframe["%-upper_wick_ratio"] = (upper_wick  / candle_range).clip(0.0, 1.0)
        dataframe["%-lower_wick_ratio"] = (lower_wick  / candle_range).clip(0.0, 1.0)

        hlc3 = (dataframe["high"] + dataframe["low"] + dataframe["close"]) / 3.0
        dataframe["%-hlc3_vs_close"] = (
            (hlc3 - dataframe["close"]) / (dataframe["close"] + 1e-9)
        )

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════════
    # FEATURE ENGINEERING — standard (merged: v5 + v0 + v0_5)
    # ═══════════════════════════════════════════════════════════════════════════

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Объединённые фичи из трёх уровней:
          Ч.1 (PPRFreqAI_v5): время, PPR-структура, VWAP, Ichimoku, Keltner,
              SuperTrend, фракталы, контекст 4h и 1d (ресэмплинг).
          Ч.2 (PinBarFreqAI_v0): анатомия пин-бара (A), контекст 3 свечи (B),
              флаги паттерна (C).
          Ч.3 (PinBarFreqAI_v0_5): momentum align, market structure bull.
        """
        if dataframe.empty:
            return dataframe

        # ─── ЧАСТЬ 1: базовые фичи (PPRFreqAI_v5) ─────────────────────────────

        # 1. Временные фичи
        dataframe["%-day_of_week"] = dataframe["date"].dt.dayofweek / 6.0
        dataframe["%-hour_of_day"] = dataframe["date"].dt.hour / 23.0
        dataframe["%-is_weekend"]  = (
            dataframe["date"].dt.dayofweek.isin([5, 6]).astype(float)
        )

        # 2. Структура 2 предыдущих свечей (PPR-паттерн как baseline)
        for shift, prefix in [(1, "c2"), (2, "c1")]:
            h = dataframe["high"].shift(shift)
            l = dataframe["low"].shift(shift)
            o = dataframe["open"].shift(shift)
            c = dataframe["close"].shift(shift)
            r = h - l + 1e-9
            body_s   = abs(c - o)
            upper_w  = h - pd.concat([c, o], axis=1).max(axis=1)
            lower_w  = pd.concat([c, o], axis=1).min(axis=1) - l
            curr_rng = dataframe["high"] - dataframe["low"] + 1e-9

            dataframe[f"%-ppr_{prefix}_body"]       = (body_s  / r).clip(0.0, 1.0)
            dataframe[f"%-ppr_{prefix}_upper_wick"] = (upper_w / r).clip(0.0, 1.0)
            dataframe[f"%-ppr_{prefix}_lower_wick"] = (lower_w / r).clip(0.0, 1.0)
            dataframe[f"%-ppr_{prefix}_size_ratio"] = (r / curr_rng).clip(0.0, 5.0)

        c2_range = dataframe["high"].shift(2) - dataframe["low"].shift(2) + 1e-9
        c1_range = dataframe["high"].shift(1) - dataframe["low"].shift(1) + 1e-9
        dataframe["%-ppr_c2_vs_c1"] = (c2_range / c1_range).clip(0.0, 5.0)

        # 3. Объём и VWAP
        typical_price = (dataframe["high"] + dataframe["low"] + dataframe["close"]) / 3.0
        tp_vol   = typical_price * dataframe["volume"]
        vwap_20  = (
            tp_vol.rolling(20, min_periods=5).sum()
            / (dataframe["volume"].rolling(20, min_periods=5).sum() + 1e-9)
        )
        dataframe["%-dist_vwap"] = (
            (dataframe["close"] - vwap_20) / (dataframe["close"] + 1e-9)
        ).clip(-0.2, 0.2)

        vol_ma20 = dataframe["volume"].rolling(20, min_periods=5).mean()  + 1e-9
        vol_ma50 = dataframe["volume"].rolling(50, min_periods=10).mean() + 1e-9
        dataframe["%-vol_spike"]    = (dataframe["volume"] / vol_ma20).clip(0.0, 10.0)
        dataframe["%-vol_ma_ratio"] = (vol_ma20 / vol_ma50).clip(0.0, 5.0)
        dataframe["%-vol_trend"]    = (
            dataframe["volume"].rolling(5, min_periods=2).mean() / vol_ma20
        ).clip(0.0, 5.0)

        # 4. Ишимоку
        tenkan   = (
            dataframe["high"].rolling(9).max() + dataframe["low"].rolling(9).min()
        ) / 2.0
        kijun    = (
            dataframe["high"].rolling(26).max() + dataframe["low"].rolling(26).min()
        ) / 2.0
        senkou_a = ((tenkan + kijun) / 2.0).shift(26)
        senkou_b = (
            (dataframe["high"].rolling(52).max() + dataframe["low"].rolling(52).min())
            / 2.0
        ).shift(26)

        c = dataframe["close"]
        dataframe["%-ichi_tk_diff"]   = ((tenkan - kijun) / (c + 1e-9)).clip(-0.1, 0.1)
        cloud_top = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
        cloud_bot = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)
        dataframe["%-dist_cloud_top"] = ((c - cloud_top) / (c + 1e-9)).clip(-0.1, 0.1)
        dataframe["%-dist_cloud_bot"] = ((c - cloud_bot) / (c + 1e-9)).clip(-0.1, 0.1)

        # 5. Каналы Кельтнера
        kc_ema   = ta.EMA(dataframe, timeperiod=20)
        kc_atr   = ta.ATR(dataframe, timeperiod=20)
        kc_upper = kc_ema + 2.0 * kc_atr
        kc_lower = kc_ema - 2.0 * kc_atr
        dataframe["%-dist_kc_upper"] = ((c - kc_upper) / (c + 1e-9)).clip(-0.1, 0.1)
        dataframe["%-dist_kc_lower"] = ((c - kc_lower) / (c + 1e-9)).clip(-0.1, 0.1)

        # 6. SuperTrend (расстояние как фича)
        st_line, _ = self._supertrend_vec(dataframe, period=10, mult=3.0)
        dataframe["%-dist_supertrend"] = ((c - st_line) / (c + 1e-9)).clip(-0.15, 0.15)

        # 7. Фракталы Вильямса
        roll5_max = dataframe["high"].rolling(5, min_periods=5).max()
        roll5_min = dataframe["low"].rolling(5,  min_periods=5).min()
        frac_h    = (dataframe["high"].shift(2) == roll5_max.shift(2)).astype(float)
        frac_l    = (dataframe["low"].shift(2)  == roll5_min.shift(2)).astype(float)
        dataframe["%-fractal_high"] = frac_h
        dataframe["%-fractal_low"]  = frac_l
        last_frac_h = dataframe["high"].where(frac_h == 1).ffill()
        last_frac_l = dataframe["low"].where(frac_l == 1).ffill()
        dataframe["%-dist_frac_high"] = ((c - last_frac_h) / (c + 1e-9)).clip(-0.2, 0.2)
        dataframe["%-dist_frac_low"]  = ((c - last_frac_l) / (c + 1e-9)).clip(-0.2, 0.2)

        # 8. Контекст 4h (старший ТФ)
        pair  = metadata.get("pair", "")
        h4_df = self.dp.get_pair_dataframe(pair, "4h")

        if not h4_df.empty:
            h4      = h4_df.copy()
            h4_ema20 = ta.EMA(h4, timeperiod=20)
            h4_ema50 = ta.EMA(h4, timeperiod=50)

            h4["%-4h_rsi"]       = ta.RSI(h4, timeperiod=14) / 100.0
            h4["%-4h_adx"]       = ta.ADX(h4, timeperiod=14) / 100.0
            h4["%-4h_atr_pct"]   = (ta.ATR(h4, timeperiod=14) / (h4["close"] + 1e-9)).clip(0.0, 0.2)
            h4["%-4h_close_pct"] = h4["close"].pct_change().clip(-0.2, 0.2)
            h4["%-4h_trend"]     = np.where(
                h4["close"] > h4_ema20,
                np.where(h4["close"] > h4_ema50, 1.0, 0.5),
                0.0,
            )
            h4["%-4h_ema_cross"] = (
                (h4_ema20 - h4_ema50) / (h4["close"] + 1e-9)
            ).clip(-0.1, 0.1)

            h4_cols  = ["date", "%-4h_rsi", "%-4h_adx", "%-4h_atr_pct",
                        "%-4h_close_pct", "%-4h_trend", "%-4h_ema_cross"]
            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                h4[h4_cols].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            for col in h4_cols[1:]:
                if col in dataframe.columns:
                    dataframe[col] = dataframe[col].fillna(0.0)
        else:
            for col in ["%-4h_rsi", "%-4h_adx", "%-4h_atr_pct",
                        "%-4h_close_pct", "%-4h_trend", "%-4h_ema_cross"]:
                dataframe[col] = 0.0

        # 9. Дневной контекст (ресэмплинг из 1h — стабильно в бэктесте и live)
        d = (
            dataframe[["date", "open", "high", "low", "close", "volume"]]
            .set_index("date")
            .resample("D")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna()
            .reset_index()
        )

        if not d.empty:
            d_ema20 = ta.EMA(d, timeperiod=20)
            d_ema50 = ta.EMA(d, timeperiod=50)

            d["%-1d_rsi"]      = ta.RSI(d, timeperiod=14) / 100.0
            d["%-1d_adx"]      = ta.ADX(d, timeperiod=14) / 100.0
            d["%-1d_atr_pct"]  = (ta.ATR(d, timeperiod=14) / (d["close"] + 1e-9)).clip(0.0, 0.2)
            d["%-1d_trend"]    = np.where(
                d["close"] > d_ema20,
                np.where(d["close"] > d_ema50, 1.0, 0.5),
                0.0,
            )
            d["%-1d_ema_cross"] = (
                (d_ema20 - d_ema50) / (d["close"] + 1e-9)
            ).clip(-0.1, 0.1)

            d_cols = ["date", "%-1d_rsi", "%-1d_adx", "%-1d_atr_pct",
                      "%-1d_trend", "%-1d_ema_cross"]
            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                d[d_cols].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            for col in d_cols[1:]:
                if col in dataframe.columns:
                    dataframe[col] = dataframe[col].fillna(0.0)
        else:
            for col in ["%-1d_rsi", "%-1d_adx", "%-1d_atr_pct",
                        "%-1d_trend", "%-1d_ema_cross"]:
                dataframe[col] = 0.0

        # ─── ЧАСТЬ 2: фичи пин-бара (PinBarFreqAI_v0) ─────────────────────────

        candle_range = dataframe["high"] - dataframe["low"] + 1e-9
        body         = abs(dataframe["close"] - dataframe["open"])
        upper_wick   = dataframe["high"] - dataframe[["close", "open"]].max(axis=1)
        lower_wick   = dataframe[["close", "open"]].min(axis=1) - dataframe["low"]
        avg_range_14 = candle_range.rolling(14, min_periods=5).mean()

        # Группа A: анатомия свечи
        dataframe["%-pb_body_pct"]              = (body       / candle_range).clip(0.0, 1.0)
        dataframe["%-pb_lower_wick_pct"]        = (lower_wick / candle_range).clip(0.0, 1.0)
        dataframe["%-pb_upper_wick_pct"]        = (upper_wick / candle_range).clip(0.0, 1.0)
        dataframe["%-pb_lower_wick_body_ratio"] = (lower_wick / (body + 1e-9)).clip(0.0, 20.0)
        dataframe["%-pb_upper_wick_body_ratio"] = (upper_wick / (body + 1e-9)).clip(0.0, 20.0)
        dataframe["%-pb_wick_dominance"]        = (
            (lower_wick - upper_wick) / candle_range
        ).clip(-1.0, 1.0)
        dataframe["%-pb_color"]          = np.where(
            dataframe["close"] > dataframe["open"],  1.0,
            np.where(dataframe["close"] < dataframe["open"], -1.0, 0.0),
        )
        dataframe["%-pb_range_vs_avg"]   = (candle_range / avg_range_14).clip(0.0, 5.0)
        atr_20 = (dataframe["high"] - dataframe["low"]).rolling(20, min_periods=10).mean()
        dataframe["%-pb_body_vs_atr"]    = (body / (atr_20 + 1e-9)).clip(0.0, 3.0)

        # Группа B: контекст 3 предыдущих свечей
        for i, shift in enumerate([1, 2, 3], 1):
            h = dataframe["high"].shift(shift)
            l = dataframe["low"].shift(shift)
            o = dataframe["open"].shift(shift)
            c = dataframe["close"].shift(shift)
            r = h - l + 1e-9
            b = abs(c - o)
            uw = h - pd.concat([c, o], axis=1).max(axis=1)
            lw = pd.concat([c, o], axis=1).min(axis=1) - l
            dataframe[f"%-ctx_c{i}_color"]       = np.where(c > o, 1.0, np.where(c < o, -1.0, 0.0))
            dataframe[f"%-ctx_c{i}_body_pct"]    = (b / r).clip(0.0, 1.0)
            dataframe[f"%-ctx_c{i}_wick_dom"]    = ((lw - uw) / r).clip(-1.0, 1.0)
            dataframe[f"%-ctx_c{i}_range_ratio"] = (r / avg_range_14).clip(0.0, 5.0)

        c1_bull = (dataframe["close"].shift(1) > dataframe["open"].shift(1)).astype(float)
        c2_bull = (dataframe["close"].shift(2) > dataframe["open"].shift(2)).astype(float)
        c3_bull = (dataframe["close"].shift(3) > dataframe["open"].shift(3)).astype(float)
        dataframe["%-ctx_all_bullish"] = c1_bull * c2_bull * c3_bull
        dataframe["%-ctx_all_bearish"] = (1 - c1_bull) * (1 - c2_bull) * (1 - c3_bull)
        dataframe["%-ctx_3bar_return"] = (
            dataframe["close"].shift(1) / (dataframe["close"].shift(4) + 1e-9) - 1
        ).clip(-0.15, 0.15)
        bull_5 = sum(
            (dataframe["close"].shift(i) > dataframe["open"].shift(i)).astype(float)
            for i in range(1, 6)
        )
        dataframe["%-ctx_bull_pct_5"] = bull_5 / 5.0
        ctx_high_3 = pd.concat(
            [dataframe["high"].shift(i) for i in range(1, 4)], axis=1
        ).max(axis=1)
        ctx_low_3 = pd.concat(
            [dataframe["low"].shift(i) for i in range(1, 4)], axis=1
        ).min(axis=1)
        dataframe["%-ctx_3bar_range_ratio"] = (
            (ctx_high_3 - ctx_low_3 + 1e-9) / avg_range_14
        ).clip(0.0, 10.0)

        # Группа C: флаги паттерна v0
        safe_rng_fe  = dataframe["high"] - dataframe["low"] + 1e-9
        body_fe      = abs(dataframe["close"] - dataframe["open"])
        upper_wick_fe = dataframe["high"] - dataframe[["close", "open"]].max(axis=1)
        lower_wick_fe = dataframe[["close", "open"]].min(axis=1) - dataframe["low"]

        if "bullish_pin" in dataframe.columns:
            dataframe["%-is_bullish_pin"] = dataframe["bullish_pin"].astype(float)
            dataframe["%-is_bearish_pin"] = dataframe["bearish_pin"].astype(float)
        else:
            dataframe["%-is_bullish_pin"] = 0.0
            dataframe["%-is_bearish_pin"] = 0.0

        dataframe["%-pb_v0_body_pct"]          = (body_fe        / safe_rng_fe).clip(0.0, 1.0)
        dataframe["%-pb_v0_lower_wick_pct"]    = (lower_wick_fe  / safe_rng_fe).clip(0.0, 1.0)
        dataframe["%-pb_v0_upper_wick_pct"]    = (upper_wick_fe  / safe_rng_fe).clip(0.0, 1.0)
        dataframe["%-pb_v0_lower_upper_ratio"] = (
            lower_wick_fe / (upper_wick_fe + 1e-9)
        ).clip(0.0, 10.0)
        dataframe["%-pb_v0_upper_lower_ratio"] = (
            upper_wick_fe / (lower_wick_fe + 1e-9)
        ).clip(0.0, 10.0)

        # ─── ЧАСТЬ 3: дополнительные фичи v0_5 ────────────────────────────────

        close = dataframe["close"]
        high  = dataframe["high"]
        low   = dataframe["low"]

        # п.4: направленный моментум относительно пин-бара
        roc_3h  = (close / (close.shift(3) + 1e-9) - 1).clip(-0.10, 0.10)
        is_bull = dataframe.get("bullish_pin", pd.Series(False, index=dataframe.index))
        is_bear = dataframe.get("bearish_pin", pd.Series(False, index=dataframe.index))
        aligned = np.where(
            is_bull.values.astype(bool),
            np.sign(roc_3h.values),
            np.where(is_bear.values.astype(bool), -np.sign(roc_3h.values), 0.0),
        )
        dataframe["%-pb_momentum_align"] = aligned.astype(float)

        # п.5: структура рынка (HH/HL vs LL/LH)
        roll_high = high.shift(1).rolling(4, min_periods=2).max()
        roll_low  = low.shift(1).rolling(4, min_periods=2).min()
        hh = (high > roll_high).astype(float)
        hl = (low  > roll_low ).astype(float)
        ll = (low  < roll_low ).astype(float)
        lh = (high < roll_high).astype(float)
        dataframe["%-market_structure_bull"] = (
            (hh + hl - ll - lh) / 2.0
        ).clip(-1.0, 1.0)

        # ─── ДИАГНОСТИКА: исходные признаки до нормализации FreqAI ──────────
        try:
            last = dataframe.iloc[-1]
            _diag_write("diag_features_bot12.csv", {
                "ts":            str(last["date"]),
                "pair":          metadata.get("pair", ""),
                "n_rows":        len(dataframe),
                "4h_close_pct":  round(float(last.get("%-4h_close_pct",  float("nan"))), 6),
                "4h_rsi":        round(float(last.get("%-4h_rsi",        float("nan"))), 4),
                "4h_adx":        round(float(last.get("%-4h_adx",        float("nan"))), 4),
                "4h_trend":      round(float(last.get("%-4h_trend",      float("nan"))), 2),
                "4h_ema_cross":  round(float(last.get("%-4h_ema_cross",  float("nan"))), 6),
                "1d_rsi":        round(float(last.get("%-1d_rsi",        float("nan"))), 4),
                "1d_adx":        round(float(last.get("%-1d_adx",        float("nan"))), 4),
                "1d_trend":      round(float(last.get("%-1d_trend",      float("nan"))), 2),
                "dist_vwap":     round(float(last.get("%-dist_vwap",     float("nan"))), 6),
                "vol_spike":     round(float(last.get("%-vol_spike",     float("nan"))), 3),
                "dist_supertrend": round(float(last.get("%-dist_supertrend", float("nan"))), 6),
            })
        except Exception as _e:
            logger.warning("[diag_features] %s", _e)
        # ─────────────────────────────────────────────────────────────────────

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════════
    # ТАРГЕТЫ FreqAI: 5 rolling mean горизонтов
    # ═══════════════════════════════════════════════════════════════════════════

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """5 горизонтов rolling mean return: 4h, 8h, 12h, 16h, 20h."""
        close = dataframe["close"]
        eps   = 1e-9
        dataframe["&-ret_4h"]  = (
            close.shift(-4).rolling(4).mean()   / (close + eps) - 1
        ).clip(-0.08, 0.08).fillna(0.0)
        dataframe["&-ret_8h"]  = (
            close.shift(-8).rolling(8).mean()   / (close + eps) - 1
        ).clip(-0.08, 0.08).fillna(0.0)
        dataframe["&-ret_12h"] = (
            close.shift(-12).rolling(12).mean() / (close + eps) - 1
        ).clip(-0.10, 0.10).fillna(0.0)
        dataframe["&-ret_16h"] = (
            close.shift(-16).rolling(16).mean() / (close + eps) - 1
        ).clip(-0.12, 0.12).fillna(0.0)
        dataframe["&-ret_20h"] = (
            close.shift(-20).rolling(20).mean() / (close + eps) - 1
        ).clip(-0.15, 0.15).fillna(0.0)
        return dataframe

    # ═══════════════════════════════════════════════════════════════════════════
    # ИНДИКАТОРЫ
    # ═══════════════════════════════════════════════════════════════════════════

    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        1. SMA тренда.
        2. Определение пин-бара v0 (body ≤ 40%, signal_wick ≥ 45%, ratio ≥ 1.5×).
        3. freqai.start() — ПЕРВЫМ, до TA-индикаторов.
        4. Supertrend для двухфазного выхода.
        """
        if dataframe.empty:
            return dataframe

        dataframe["sma_trend"] = (
            dataframe["close"].rolling(window=self.sma_period.value).mean()
        )

        candle_range = (dataframe["high"] - dataframe["low"]).replace(0, np.nan)
        body          = abs(dataframe["close"] - dataframe["open"])
        upper_wick    = dataframe["high"] - dataframe[["close", "open"]].max(axis=1)
        lower_wick    = dataframe[["close", "open"]].min(axis=1) - dataframe["low"]

        valid_bar      = candle_range.notna()
        safe_range     = candle_range.fillna(1e-9)
        body_pct       = body        / safe_range
        lower_wick_pct = lower_wick  / safe_range
        upper_wick_pct = upper_wick  / safe_range

        # v0 definition: body ≤ 40%, signal_wick ≥ 45%, signal ≥ 1.5× opposite
        dataframe["bullish_pin"] = (
            valid_bar
            & (body_pct       <= 0.40)
            & (lower_wick_pct >= 0.45)
            & (lower_wick     >= 1.5 * upper_wick)
        )
        dataframe["bearish_pin"] = (
            valid_bar
            & (body_pct       <= 0.40)
            & (upper_wick_pct >= 0.45)
            & (upper_wick     >= 1.5 * lower_wick)
        )

        # Экстремумы пин-бара для SL
        dataframe["pb_high"] = dataframe["high"]
        dataframe["pb_low"]  = dataframe["low"]

        dataframe["pin_long_mark"]  = np.where(dataframe["bullish_pin"], 1, 0)
        dataframe["pin_short_mark"] = np.where(dataframe["bearish_pin"], 1, 0)

        # FreqAI запускается ПЕРВЫМ (до дополнительных TA-индикаторов)
        dataframe = self.freqai.start(dataframe, metadata, self)

        # Supertrend для двухфазного выхода в custom_stoploss
        dataframe["supertrend"], dataframe["supertrend_dir"] = self._compute_supertrend(
            dataframe,
            period=self.supertrend_period.value,
            multiplier=float(self.supertrend_multiplier.value),
        )

        return dataframe

    # ═══════════════════════════════════════════════════════════════════════════
    # СИГНАЛЫ ВХОДА: ужесточённый consensus (v0_5)
    # ═══════════════════════════════════════════════════════════════════════════

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Ближние горизонты (4h, 8h) > thr × consensus_factor (повышенный порог).
        Дальние (12h, 16h, 20h): достаточно 2 из 3 > thr.
        """
        targets = ["&-ret_4h", "&-ret_8h", "&-ret_12h", "&-ret_16h", "&-ret_20h"]
        has_ml  = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
        )

        thr      = float(self.min_return.value)
        thr_near = thr * float(self.consensus_factor.value)

        if has_ml:
            near_long  = (
                (dataframe["&-ret_4h"] > thr_near) & (dataframe["&-ret_8h"] > thr_near)
            )
            near_short = (
                (dataframe["&-ret_4h"] < -thr_near) & (dataframe["&-ret_8h"] < -thr_near)
            )
            far_long_cnt = (
                (dataframe["&-ret_12h"] > thr).astype(int)
                + (dataframe["&-ret_16h"] > thr).astype(int)
                + (dataframe["&-ret_20h"] > thr).astype(int)
            )
            far_short_cnt = (
                (dataframe["&-ret_12h"] < -thr).astype(int)
                + (dataframe["&-ret_16h"] < -thr).astype(int)
                + (dataframe["&-ret_20h"] < -thr).astype(int)
            )

            dataframe.loc[
                dataframe["bullish_pin"]
                & near_long
                & (far_long_cnt >= 2)
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["bearish_pin"]
                & near_short
                & (far_short_cnt >= 2)
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["bullish_pin"], "enter_long"]  = 1
            dataframe.loc[dataframe["bearish_pin"], "enter_short"] = 1

        # ─── ДИАГНОСТИКА: предсказания и причина блокировки входа ───────────
        try:
            last = dataframe.iloc[-1]
            pair_name = metadata.get("pair", "")

            bull = bool(last.get("bullish_pin", False))
            bear = bool(last.get("bearish_pin", False))
            entered = int(last.get("enter_long", 0)) + int(last.get("enter_short", 0))

            if has_ml:
                r4h  = float(last.get("&-ret_4h",  float("nan")))
                r8h  = float(last.get("&-ret_8h",  float("nan")))
                r12h = float(last.get("&-ret_12h", float("nan")))
                r16h = float(last.get("&-ret_16h", float("nan")))
                r20h = float(last.get("&-ret_20h", float("nan")))
                dp   = int(last.get("do_predict", -1))

                _nl = bool(r4h > thr_near and r8h > thr_near)
                _ns = bool(r4h < -thr_near and r8h < -thr_near)
                _flc = sum([r12h > thr, r16h > thr, r20h > thr])
                _fsc = sum([r12h < -thr, r16h < -thr, r20h < -thr])

                # Причина блокировки если паттерн есть но входа нет
                if entered == 0 and (bull or bear):
                    if dp != 1:
                        block = "do_predict_0"
                    elif bull and not _nl:
                        block = f"near_L_block(4h={r4h:.4f},8h={r8h:.4f},thr={thr_near:.4f})"
                    elif bull and _flc < 2:
                        block = f"far_L_block({_flc}/3)"
                    elif bear and not _ns:
                        block = f"near_S_block(4h={r4h:.4f},8h={r8h:.4f},thr={thr_near:.4f})"
                    elif bear and _fsc < 2:
                        block = f"far_S_block({_fsc}/3)"
                    else:
                        block = "other"
                elif entered > 0:
                    block = "entered"
                else:
                    block = "no_pin"
            else:
                r4h = r8h = r12h = r16h = r20h = float("nan")
                dp = -1; _nl = _ns = False; _flc = _fsc = 0
                block = "no_ml"

            _diag_write("diag_signals_bot12.csv", {
                "ts":          str(last["date"]),
                "pair":        pair_name,
                "do_predict":  dp,
                "ret_4h":      round(r4h,  5),
                "ret_8h":      round(r8h,  5),
                "ret_12h":     round(r12h, 5),
                "ret_16h":     round(r16h, 5),
                "ret_20h":     round(r20h, 5),
                "bullish_pin": int(bull),
                "bearish_pin": int(bear),
                "near_long":   int(_nl),
                "near_short":  int(_ns),
                "far_long_cnt":  _flc,
                "far_short_cnt": _fsc,
                "entered":     entered,
                "thr":         round(thr, 4),
                "thr_near":    round(thr_near, 4),
                "block_reason": block,
            })
        except Exception as _e:
            logger.warning("[diag_signals] %s", _e)
        # ─────────────────────────────────────────────────────────────────────

        return dataframe

    def populate_exit_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """Выход управляется через custom_stoploss и custom_exit."""
        dataframe["exit_long"]  = 0
        dataframe["exit_short"] = 0
        return dataframe

    # ═══════════════════════════════════════════════════════════════════════════
    # ЦЕНА ВХОДА: close(C2) — лимитный ордер по цене закрытия сигнальной свечи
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
    # ПОДТВЕРЖДЕНИЕ ВХОДА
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
        Расчёт SL/TP от экстремума пин-бара + flash crash guard (max_sl_pct 7%).
        Сохраняем в trade_data[temp_key] с флагом tp_reached=False.
        """
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return True

        last        = df.iloc[-1]
        entry_price = float(last["close"])  # вход по close(C2)

        if side == "long":
            sl_price = float(last["pb_low"])  * (1.0 - self.SL_OFFSET)
            risk     = entry_price - sl_price
            tp_price = entry_price + risk * self.rr_ratio.value
        else:
            sl_price = float(last["pb_high"]) * (1.0 + self.SL_OFFSET)
            risk     = sl_price - entry_price
            tp_price = entry_price - risk * self.rr_ratio.value

        if risk <= 0:
            return False

        # Flash crash guard: аномально широкий SL → пропускаем
        if entry_price > 0:
            sl_dist = abs(entry_price - sl_price) / entry_price
            if sl_dist > self.max_sl_pct.value:
                logger.info(
                    "%s — пропуск flash crash: SL-дистанция %.1f%% > %.1f%%",
                    pair, sl_dist * 100, self.max_sl_pct.value * 100,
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
        """Снимаем ордер если не исполнился за 4h."""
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
    # CUSTOM STOPLOSS: двухфазный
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
        Фаза 1 (tp_reached=False): SL от экстремума пин-бара.
        Фаза 2 (tp_reached=True):  SL = max(ST, entry) лонг / min(ST, entry) шорт.
        Breakeven floor: Фаза 2 никогда не даёт убыток.
        ВАЖНО: return None (не return 1) при отсутствии данных — чтобы применился
               глобальный stoploss из конфига (-0.10), а не "без SL" (зомби).
        """
        info = self.trade_data.get(trade.id)
        if info is None:
            return None  # глобальный stoploss из конфига

        if info.get("tp_reached"):
            # Фаза 2: Supertrend trailing + breakeven floor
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

        # Фаза 1: SL от экстремума пин-бара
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
    # CUSTOM EXIT: двухфазный ST-trailing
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
        Фаза 1: TP достигнут + ST подтверждает → переходим в Фазу 2.
                TP достигнут + ST не подтверждает → 'take_profit'.
        Фаза 2: ST развернулся против позиции → 'supertrend_exit'.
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

        # Фаза 2: держим пока ST попутный
        if info.get("tp_reached"):
            if is_long  and st_dir != 1:
                return "supertrend_exit"
            if not is_long and st_dir != -1:
                return "supertrend_exit"
            return None

        # Фаза 1: ожидаем достижения TP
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
    # ОЧИСТКА КЭША
    # ═══════════════════════════════════════════════════════════════════════════

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        """
        Очистка временных ключей старше 24h.
        ВАЖНО: 24h (86400), не 1h — при лимитных ордерах ключ может жить 2+ свечи
        до order_filled. При 1h таймауте ключ удаляется раньше → custom_stoploss
        возвращает 1 (зомби-трейд).
        """
        keys_to_remove = []
        for key in list(self.trade_data.keys()):
            if isinstance(key, str) and "_" in key:
                try:
                    timestamp = float(key.split("_")[-1])
                    if current_time.timestamp() - timestamp > 86400:
                        keys_to_remove.append(key)
                except (ValueError, IndexError):
                    pass
        for key in keys_to_remove:
            self.trade_data.pop(key, None)

    # ═══════════════════════════════════════════════════════════════════════════
    # ПЛЕЧО 10×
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
        return "0.5.1-L10-bot12"
