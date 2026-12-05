"""
PAComboFreqAI v3 — 4 PA паттерна + FreqAI ML фильтр (T4)
=========================================================
Базируется на PAComboFreqAI_v1.

КЛЮЧЕВЫЕ ИЗМЕНЕНИЯ v3 (минимальный хирургический фикс):
  1. Секция 8 (4H контекст): dp.get_pair_dataframe("4h") → resample(1h→4h) + shift(+4h)
     - Убирает 3h lookahead: в BT 4h[00:00] был виден с 01:00, теперь — только с 04:00
  2. Секция 9 (1D контекст): dp.get_pair_dataframe("1d") → resample(1h→1d) + shift(+24h)
     - Убирает до 23h lookahead: дневная свеча видна только после закрытия
  3. informative_pairs() → [] (1d данные теперь из ресэмплинга, регистрация не нужна)
  4. train_period_days: 45 → 90 (конфиг) — минимум для 1h TF с 133 фичами
  5. include_timeframes: ["1h", "4h"] — ОСТАВЛЕН (авто-4h фичи = 1h lookahead, допустимо)

Паттерны, SL/TP, фичи, таргеты — без изменений от v1.
Модель: LightGBMRegressorMultiTarget
Таймфрейм: 1H, include_timeframes: ["1h", "4h"]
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
from pandas import DataFrame
import talib.abstract as ta

from freqtrade.persistence import Trade
from freqtrade.strategy import (
    DecimalParameter, IntParameter, BooleanParameter,
    IStrategy, stoploss_from_absolute,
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


class PAComboFreqAI_v3(IStrategy):
    """4 PA паттерна + FreqAI T4 ML фильтр на 1H."""

    INTERFACE_VERSION = 3

    timeframe = "1h"
    startup_candle_count: int = 200

    can_short = True
    process_only_new_candles = True
    position_adjustment_enable = False

    stoploss    = -0.10
    minimal_roi = {"0": 100.0}

    use_custom_stoploss        = True
    trailing_stop              = False
    use_exit_signal            = True
    exit_profit_only           = False
    ignore_roi_if_entry_signal = False

    # Смещение SL от уровня паттерна (0.1%)
    SL_OFFSET: float = 0.001

    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }
    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    # ── ML параметры ─────────────────────────────────────────────────────────────
    min_return = DecimalParameter(0.001, 0.01, default=0.003, decimals=4, space="buy",
                                  optimize=True, load=True)

    # ── RR для TP ────────────────────────────────────────────────────────────────
    rr_ratio = DecimalParameter(1.5, 3.0, default=2.0, decimals=1, space="sell",
                                optimize=True, load=True)

    # ── Хард-экзит по времени ────────────────────────────────────────────────────
    max_trade_hours = IntParameter(4, 36, default=28, step=4, space="sell",
                                   optimize=True, load=True)

    # ── PinBar ───────────────────────────────────────────────────────────────────
    pin_body_pct_min  = DecimalParameter(0.05, 0.30, default=0.15, decimals=2, space="buy")
    pin_body_pct_max  = DecimalParameter(0.20, 0.50, default=0.30, decimals=2, space="buy")
    pin_wick_pct      = DecimalParameter(0.50, 0.80, default=0.60, decimals=2, space="buy")
    pin_body_ratio    = DecimalParameter(0.20, 0.80, default=0.50, decimals=2, space="buy")
    pin_body_lookback = IntParameter(5, 30, default=14, space="buy")

    # ── OBS ──────────────────────────────────────────────────────────────────────
    obs_min_body_ratio = DecimalParameter(0.1, 0.9, default=0.5, decimals=1, space="buy")
    obs_close_min_pct  = DecimalParameter(0.0, 5.0,  default=1.5, decimals=1, space="buy")
    obs_close_max_pct  = DecimalParameter(1.0, 12.0, default=8.0, decimals=1, space="buy")

    # ── IBS ──────────────────────────────────────────────────────────────────────
    ib_mother_atr_ratio = DecimalParameter(0.3, 3.0, default=0.7, decimals=1, space="buy")

    plot_config = {
        "main_plot": {},
        "subplots": {
            "Patterns": {
                "ppr_long":          {"color": "green",     "type": "bar"},
                "ppr_short":         {"color": "red",       "type": "bar"},
                "obs_long":          {"color": "lightgreen","type": "bar"},
                "obs_short":         {"color": "salmon",    "type": "bar"},
                "pinbar_long":       {"color": "cyan",      "type": "bar"},
                "pinbar_short":      {"color": "magenta",   "type": "bar"},
                "ib_breakout_long":  {"color": "lime",      "type": "bar"},
                "ib_breakout_short": {"color": "darkred",   "type": "bar"},
            },
            "ML_T1": {
                "&-ret_4h":  {"color": "lightblue"},
                "&-ret_8h":  {"color": "blue"},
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
        v3: 1d контекст строится через resample(1h→1d) + shift(+24h).
        Регистрация "1d" пар не нужна — данные берутся из 1h.
        """
        return []

    # ──────────────────────────────────────────────────────────────────────────────
    # ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ
    # ──────────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _supertrend(
        df: DataFrame, period: int = 10, mult: float = 3.0
    ) -> tuple:
        """SuperTrend: возвращает (линия, направление 1.0=бычий/-1.0=медвежий)."""
        atr    = ta.ATR(df, timeperiod=period)
        hl2    = (df["high"] + df["low"]) / 2.0
        upper  = hl2 + mult * atr
        lower  = hl2 - mult * atr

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

    def _get_trade_info(self, trade: Trade) -> Optional[Dict[str, Any]]:
        """Возвращает сохранённые SL/TP данные сделки."""
        info = self.trade_data.get(trade.id)
        if info is not None:
            return info
        side = "long" if not trade.is_short else "short"
        ts   = round(trade.open_date_utc.timestamp())
        info = self.trade_data.get(f"{trade.pair}_{side}_{float(ts)}")
        if info is not None:
            self.trade_data[trade.id] = info
            return info
        prefix   = f"{trade.pair}_{side}_"
        open_ts  = trade.open_date_utc.timestamp()
        cands    = [(k, v) for k, v in self.trade_data.items()
                    if isinstance(k, str) and k.startswith(prefix)]
        if cands:
            best_k, best_v = min(cands, key=lambda x: abs(float(x[0].split("_")[-1]) - open_ts))
            self.trade_data[trade.id] = best_v
            return best_v
        return None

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
        ВАЖНО: metadata: dict обязателен!
        """
        if dataframe.empty:
            return dataframe

        dataframe["%-close_pct"] = dataframe["close"].pct_change().clip(-0.5, 0.5)
        dataframe["%-high_pct"]  = (
            (dataframe["high"] - dataframe["close"]) / (dataframe["close"] + 1e-9)
        )
        dataframe["%-low_pct"]   = (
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
        Уникальные фичи (не умножаются):
          1. Время (час, день, выходные)
          2. PPR структура C1/C2 (3 свечи)
          3. VWAP и объём (vol_spike, vol_trend)
          4. Ишимоку (tk_diff, dist_cloud)
          5. Каналы Кельтнера
          6. SuperTrend дистанция
          7. Фракталы Вильямса
          8. Контекст 4h (DataProvider)
          9. Дневной контекст (ресэмплинг 1h→1d)
        """
        if dataframe.empty:
            return dataframe

        c = dataframe["close"]

        # ── 1. Временны́е фичи ────────────────────────────────────────────────────
        dataframe["%-day_of_week"] = dataframe["date"].dt.dayofweek / 6.0
        dataframe["%-hour_of_day"] = dataframe["date"].dt.hour / 23.0
        dataframe["%-is_weekend"]  = (
            dataframe["date"].dt.dayofweek.isin([5, 6]).astype(float)
        )

        # ── 2. Структура C1/C2 (из PPR контекста) ────────────────────────────────
        for shift, prefix in [(1, "c2"), (2, "c1")]:
            h = dataframe["high"].shift(shift)
            l = dataframe["low"].shift(shift)
            o = dataframe["open"].shift(shift)
            cv = dataframe["close"].shift(shift)
            r  = h - l + 1e-9
            body_s   = abs(cv - o)
            upper_w  = h - pd.concat([cv, o], axis=1).max(axis=1)
            lower_w  = pd.concat([cv, o], axis=1).min(axis=1) - l
            cur_rng  = dataframe["high"] - dataframe["low"] + 1e-9
            dataframe[f"%-ppr_{prefix}_body"]       = (body_s  / r).clip(0.0, 1.0)
            dataframe[f"%-ppr_{prefix}_upper_wick"] = (upper_w / r).clip(0.0, 1.0)
            dataframe[f"%-ppr_{prefix}_lower_wick"] = (lower_w / r).clip(0.0, 1.0)
            dataframe[f"%-ppr_{prefix}_size_ratio"] = (r / cur_rng).clip(0.0, 5.0)

        c2_r = dataframe["high"].shift(2) - dataframe["low"].shift(2) + 1e-9
        c1_r = dataframe["high"].shift(1) - dataframe["low"].shift(1) + 1e-9
        dataframe["%-ppr_c2_vs_c1"] = (c2_r / c1_r).clip(0.0, 5.0)

        # ── 3. VWAP и объём ────────────────────────────────────────────────────────
        tp    = (dataframe["high"] + dataframe["low"] + c) / 3.0
        tp_v  = tp * dataframe["volume"]
        vwap  = (tp_v.rolling(20, min_periods=5).sum() /
                 (dataframe["volume"].rolling(20, min_periods=5).sum() + 1e-9))
        dataframe["%-dist_vwap"]    = ((c - vwap) / (c + 1e-9)).clip(-0.2, 0.2)
        vm20 = dataframe["volume"].rolling(20, min_periods=5).mean() + 1e-9
        vm50 = dataframe["volume"].rolling(50, min_periods=10).mean() + 1e-9
        dataframe["%-vol_spike"]    = (dataframe["volume"] / vm20).clip(0.0, 10.0)
        dataframe["%-vol_ma_ratio"] = (vm20 / vm50).clip(0.0, 5.0)
        dataframe["%-vol_trend"]    = (
            dataframe["volume"].rolling(5, min_periods=2).mean() / vm20
        ).clip(0.0, 5.0)

        # ── 4. Ишимоку ─────────────────────────────────────────────────────────────
        tenkan   = (dataframe["high"].rolling(9).max() + dataframe["low"].rolling(9).min()) / 2.0
        kijun    = (dataframe["high"].rolling(26).max() + dataframe["low"].rolling(26).min()) / 2.0
        senkou_a = ((tenkan + kijun) / 2.0).shift(26)
        senkou_b = (
            (dataframe["high"].rolling(52).max() + dataframe["low"].rolling(52).min()) / 2.0
        ).shift(26)
        dataframe["%-ichi_tk_diff"]  = ((tenkan - kijun) / (c + 1e-9)).clip(-0.1, 0.1)
        cloud_top = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
        cloud_bot = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)
        dataframe["%-dist_cloud_top"] = ((c - cloud_top) / (c + 1e-9)).clip(-0.1, 0.1)
        dataframe["%-dist_cloud_bot"] = ((c - cloud_bot) / (c + 1e-9)).clip(-0.1, 0.1)

        # ── 5. Каналы Кельтнера ────────────────────────────────────────────────────
        kc_ema = ta.EMA(dataframe, timeperiod=20)
        kc_atr = ta.ATR(dataframe, timeperiod=20)
        # dist_kc_upper: c - (kc_ema + 2*atr), отрицательно если цена внутри
        dataframe["%-dist_kc_upper"] = (
            (c - kc_ema - 2.0 * kc_atr) / (c + 1e-9)
        ).clip(-0.1, 0.1)
        # dist_kc_lower: c - (kc_ema - 2*atr), положительно если цена внутри
        dataframe["%-dist_kc_lower"] = (
            (c - kc_ema + 2.0 * kc_atr) / (c + 1e-9)
        ).clip(-0.1, 0.1)

        # ── 6. SuperTrend дистанция ───────────────────────────────────────────────
        st_line, _ = self._supertrend(dataframe, period=10, mult=3.0)
        dataframe["%-dist_supertrend"] = ((c - st_line) / (c + 1e-9)).clip(-0.15, 0.15)

        # ── 7. Фракталы Вильямса ──────────────────────────────────────────────────
        r5max = dataframe["high"].rolling(5, min_periods=5).max()
        r5min = dataframe["low"].rolling(5,  min_periods=5).min()
        frac_h = (dataframe["high"].shift(2) == r5max.shift(2)).astype(float)
        frac_l = (dataframe["low"].shift(2)  == r5min.shift(2)).astype(float)
        dataframe["%-fractal_high"] = frac_h
        dataframe["%-fractal_low"]  = frac_l
        last_fh = dataframe["high"].where(frac_h == 1).ffill()
        last_fl = dataframe["low"].where(frac_l == 1).ffill()
        dataframe["%-dist_frac_high"] = ((c - last_fh) / (c + 1e-9)).clip(-0.2, 0.2)
        dataframe["%-dist_frac_low"]  = ((c - last_fl) / (c + 1e-9)).clip(-0.2, 0.2)

        # ── 8. Контекст 4H (resample+shift — без lookahead) ──────────────────────
        # v3: вместо dp.get_pair_dataframe("4h") (3h lookahead в BT) используем
        # ресэмплинг из 1h данных + сдвиг +4h: 4h[T] доступна только с T+4h.
        pair = metadata.get("pair", "")
        c1h  = dataframe[["date", "open", "high", "low", "close", "volume"]].copy()
        c1h  = c1h.set_index("date")

        h4 = c1h.resample("4h").agg({
            "open": "first", "high": "max",
            "low": "min",   "close": "last", "volume": "sum",
        }).dropna(subset=["close"]).reset_index()

        if len(h4) >= 30:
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
            # Сдвиг +4h: 4h[T] доступна для 1h баров начиная с T+4h (после закрытия)
            h4["date"] = h4["date"] + pd.Timedelta(hours=4)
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

        # ── 9. Дневной контекст (resample+shift — без lookahead) ──────────────────
        # v3: resample 1h→1d + сдвиг +24h: дневная свеча D видна только с D+1 00:00
        d = c1h.resample("D").agg({
            "open": "first", "high": "max",
            "low": "min",   "close": "last", "volume": "sum",
        }).dropna(subset=["close"]).reset_index()

        if len(d) >= 30:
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
            # Сдвиг +24h: дневная свеча D доступна только начиная с D+1 00:00
            d["date"] = d["date"] + pd.Timedelta(hours=24)
            d_cols = ["date", "%-1d_rsi", "%-1d_adx", "%-1d_atr_pct",
                      "%-1d_trend", "%-1d_ema_cross"]
            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                d[d_cols].sort_values("date"),
                on="date", direction="backward",
            )
            dataframe = dataframe.sort_values("date").reset_index(drop=True)
            for col in d_cols[1:]:
                dataframe[col] = dataframe[col].fillna(0.0)
        else:
            for col in ["%-1d_rsi", "%-1d_adx", "%-1d_atr_pct",
                        "%-1d_trend", "%-1d_ema_cross"]:
                dataframe[col] = 0.0

        # ─── ДИАГНОСТИКА: исходные признаки до нормализации FreqAI ──────────
        try:
            last = dataframe.iloc[-1]
            _diag_write("diag_features_v3.csv", {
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
            })
        except Exception as _e:
            logger.warning("[diag_features] %s", _e)
        # ─────────────────────────────────────────────────────────────────────

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────────
    # ТАРГЕТЫ — T4 (5 горизонтов rolling mean)
    # ──────────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        T4 таргеты: 5 rolling mean horizons (как PPRFreqAI_v5_M_T4).
        Формула: close.shift(-N).rolling(N).mean() / close - 1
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
    # 4 PA ПАТТЕРНА
    # ──────────────────────────────────────────────────────────────────────────────

    def _compute_patterns(self, dataframe: DataFrame) -> DataFrame:
        """
        Вычисляет 4 паттерна: PinBar, OBS, PPR, IBS.
        Без SMA и уровневых фильтров (ML сам учитывает контекст).
        Для каждого паттерна сохраняет SL уровень.
        """
        if dataframe.empty:
            return dataframe

        candle_range = (dataframe["high"] - dataframe["low"]).replace(0, float("nan"))
        body         = abs(dataframe["close"] - dataframe["open"])
        body_pct     = (body / candle_range).fillna(0.0)
        is_bullish   = dataframe["close"] >= dataframe["open"]

        for col in ["high", "low", "open", "close"]:
            dataframe[f"prev_{col}"]  = dataframe[col].shift(1)
            dataframe[f"prev2_{col}"] = dataframe[col].shift(2)

        atr = ta.ATR(dataframe, timeperiod=14)

        # ── PinBar ───────────────────────────────────────────────────────────────
        uw = dataframe["high"] - dataframe[["open", "close"]].max(axis=1)
        lw = dataframe[["open", "close"]].min(axis=1) - dataframe["low"]
        uw_pct = (uw / candle_range).fillna(0.0)
        lw_pct = (lw / candle_range).fillna(0.0)
        avg_body = body.rolling(self.pin_body_lookback.value, min_periods=3).mean()
        pin_body_ratio_v = (body / (avg_body + 1e-9)).fillna(1.0)

        pin_ok = (
            (body_pct >= self.pin_body_pct_min.value) &
            (body_pct <= self.pin_body_pct_max.value) &
            (pin_body_ratio_v <= self.pin_body_ratio.value)
        )
        dataframe["pinbar_long"]      = is_bullish  & pin_ok & (lw_pct >= self.pin_wick_pct.value)
        dataframe["pinbar_short"]     = ~is_bullish & pin_ok & (uw_pct >= self.pin_wick_pct.value)
        dataframe["pinbar_sl_long"]   = dataframe["low"]
        dataframe["pinbar_sl_short"]  = dataframe["high"]

        # ── OBS ──────────────────────────────────────────────────────────────────
        is_ob       = (
            (dataframe["high"] > dataframe["prev_high"]) &
            (dataframe["low"]  < dataframe["prev_low"])
        )
        obs_body_r  = (body / candle_range).fillna(0.0)
        low_safe    = dataframe["low"].replace(0, float("nan"))
        high_safe   = dataframe["high"].replace(0, float("nan"))
        cp_long_pct  = (dataframe["close"] - dataframe["low"])  / low_safe  * 100
        cp_short_pct = (dataframe["high"]  - dataframe["close"]) / high_safe * 100

        cp_l = (cp_long_pct  >= self.obs_close_min_pct.value) & (cp_long_pct  <= self.obs_close_max_pct.value)
        cp_s = (cp_short_pct >= self.obs_close_min_pct.value) & (cp_short_pct <= self.obs_close_max_pct.value)

        dataframe["obs_long"]       = (
            is_ob & is_bullish &
            (dataframe["close"] > dataframe["prev_open"]) &
            (obs_body_r >= self.obs_min_body_ratio.value) & cp_l
        )
        dataframe["obs_short"]      = (
            is_ob & ~is_bullish &
            (dataframe["close"] < dataframe["prev_open"]) &
            (obs_body_r >= self.obs_min_body_ratio.value) & cp_s
        )
        dataframe["obs_sl_long"]    = dataframe["low"]
        dataframe["obs_sl_short"]   = dataframe["high"]

        # ── PPR ──────────────────────────────────────────────────────────────────
        dataframe["ppr_long"]       = (
            (dataframe["prev2_close"] < dataframe["prev2_open"]) &
            (dataframe["prev_close"]  < dataframe["prev_open"])  &
            (dataframe["prev_low"]    < dataframe["prev2_low"])  &
            is_bullish &
            (dataframe["close"] > dataframe["prev_high"]) &
            (dataframe["low"]   >= dataframe["prev_low"])
        )
        dataframe["ppr_short"]      = (
            (dataframe["prev2_close"] > dataframe["prev2_open"]) &
            (dataframe["prev_close"]  > dataframe["prev_open"])  &
            (dataframe["prev_high"]   > dataframe["prev2_high"]) &
            ~is_bullish &
            (dataframe["close"] < dataframe["prev_low"]) &
            (dataframe["high"]  <= dataframe["prev_high"])
        )
        dataframe["ppr_sl_long"]    = dataframe["prev_low"]
        dataframe["ppr_sl_short"]   = dataframe["prev_high"]

        # ── IBS ──────────────────────────────────────────────────────────────────
        ib_high    = dataframe["high"].shift(1)
        ib_low     = dataframe["low"].shift(1)
        ib_rng     = ib_high - ib_low
        mother_rng = dataframe["high"].shift(2) - dataframe["low"].shift(2)

        prev_inside = (
            (dataframe["high"].shift(1) < dataframe["high"].shift(2)) &
            (dataframe["low"].shift(1)  > dataframe["low"].shift(2))
        )
        mother_ok   = mother_rng >= atr.shift(2) * self.ib_mother_atr_ratio.value
        base_ib     = prev_inside & mother_ok

        dataframe["ib_breakout_long"]  = (
            base_ib &
            (dataframe["close"] > ib_high) &
            (dataframe["low"]   >= ib_low)
        )
        dataframe["ib_breakout_short"] = (
            base_ib &
            (dataframe["close"] < ib_low) &
            (dataframe["high"]  <= ib_high)
        )
        dataframe["ib_sl_long"]   = ib_low
        dataframe["ib_sl_short"]  = ib_high

        # ── Лучший SL (приоритет: PPR > IBS > OBS > PinBar) ─────────────────────
        dataframe["best_sl_long"] = np.where(
            dataframe["ppr_long"],        dataframe["ppr_sl_long"],
            np.where(dataframe["ib_breakout_long"],  dataframe["ib_sl_long"],
            np.where(dataframe["obs_long"],          dataframe["obs_sl_long"],
            np.where(dataframe["pinbar_long"],       dataframe["pinbar_sl_long"],
                                                     dataframe["low"]
        ))))
        dataframe["best_sl_short"] = np.where(
            dataframe["ppr_short"],       dataframe["ppr_sl_short"],
            np.where(dataframe["ib_breakout_short"], dataframe["ib_sl_short"],
            np.where(dataframe["obs_short"],         dataframe["obs_sl_short"],
            np.where(dataframe["pinbar_short"],      dataframe["pinbar_sl_short"],
                                                     dataframe["high"]
        ))))

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────────
    # POPULATE INDICATORS
    # ──────────────────────────────────────────────────────────────────────────────

    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        1. PA паттерны (_compute_patterns)
        2. freqai.start() — ОБЯЗАТЕЛЬНО ПОСЛЕДНИМ
        """
        if dataframe.empty:
            return dataframe

        dataframe = self._compute_patterns(dataframe)
        dataframe = self.freqai.start(dataframe, metadata, self)

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА / ВЫХОДА
    # ──────────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Вход: любой PA паттерн + все 5 T4 таргетов согласованы + do_predict==1.
        Приоритет: PPR > IBS > OBS > PinBar.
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
            all_long  = (
                (dataframe["&-ret_4h"]  > thr)
                & (dataframe["&-ret_8h"]  > thr)
                & (dataframe["&-ret_12h"] > thr)
                & (dataframe["&-ret_16h"] > thr)
                & (dataframe["&-ret_20h"] > thr)
                & (dataframe["do_predict"] == 1)
            )
            all_short = (
                (dataframe["&-ret_4h"]  < -thr)
                & (dataframe["&-ret_8h"]  < -thr)
                & (dataframe["&-ret_12h"] < -thr)
                & (dataframe["&-ret_16h"] < -thr)
                & (dataframe["&-ret_20h"] < -thr)
                & (dataframe["do_predict"] == 1)
            )
        else:
            # Без ML — паттерн как есть (для отладки без модели)
            all_long  = pd.Series(True, index=dataframe.index)
            all_short = pd.Series(True, index=dataframe.index)

        for pat, long_col, short_col in [
            ("ppr",         "ppr_long",         "ppr_short"),
            ("ib_breakout", "ib_breakout_long",  "ib_breakout_short"),
            ("obs",         "obs_long",          "obs_short"),
            ("pinbar",      "pinbar_long",       "pinbar_short"),
        ]:
            lm = dataframe[long_col]  & all_long  & (dataframe["enter_long"]  == 0)
            sm = dataframe[short_col] & all_short & (dataframe["enter_short"] == 0)
            dataframe.loc[lm, "enter_long"]  = 1
            dataframe.loc[lm, "enter_tag"]   = f"{pat}_long"
            dataframe.loc[sm, "enter_short"] = 1
            dataframe.loc[sm & (dataframe["enter_long"] == 0), "enter_tag"] = f"{pat}_short"

        # ─── ДИАГНОСТИКА: предсказания и причина блокировки входа ───────────
        try:
            last = dataframe.iloc[-1]
            pair_name = metadata.get("pair", "")

            entered = int(last.get("enter_long", 0)) + int(last.get("enter_short", 0))

            # Паттерны на последней свече
            pats_long  = [p for p, lc, _ in [
                ("ppr", "ppr_long", "ppr_short"),
                ("ib",  "ib_breakout_long", "ib_breakout_short"),
                ("obs", "obs_long", "obs_short"),
                ("pin", "pinbar_long", "pinbar_short"),
            ] if bool(last.get(lc, False))]
            pats_short = [p for p, _, sc in [
                ("ppr", "ppr_long", "ppr_short"),
                ("ib",  "ib_breakout_long", "ib_breakout_short"),
                ("obs", "obs_long", "obs_short"),
                ("pin", "pinbar_long", "pinbar_short"),
            ] if bool(last.get(sc, False))]
            has_pat = bool(pats_long or pats_short)

            if has_ml:
                r4h  = float(last.get("&-ret_4h",  float("nan")))
                r8h  = float(last.get("&-ret_8h",  float("nan")))
                r12h = float(last.get("&-ret_12h", float("nan")))
                r16h = float(last.get("&-ret_16h", float("nan")))
                r20h = float(last.get("&-ret_20h", float("nan")))
                dp   = int(last.get("do_predict", -1))

                # Причина блокировки (первая не пройденная проверка)
                if entered == 0 and has_pat and dp == 1:
                    failed = []
                    for name, val in [("4h", r4h), ("8h", r8h),
                                      ("12h", r12h), ("16h", r16h), ("20h", r20h)]:
                        if pats_long and val <= thr:
                            failed.append(f"{name}={val:.4f}")
                        elif pats_short and val >= -thr:
                            failed.append(f"{name}={val:.4f}")
                    block = "ml_block:" + ",".join(failed) if failed else "other"
                elif entered == 0 and has_pat and dp != 1:
                    block = "do_predict_0"
                elif entered > 0:
                    block = "entered"
                else:
                    block = "no_pat"
            else:
                r4h = r8h = r12h = r16h = r20h = float("nan")
                dp = -1
                block = "no_ml"

            _diag_write("diag_signals_v3.csv", {
                "ts":          str(last["date"]),
                "pair":        pair_name,
                "do_predict":  dp,
                "ret_4h":      round(r4h,  5),
                "ret_8h":      round(r8h,  5),
                "ret_12h":     round(r12h, 5),
                "ret_16h":     round(r16h, 5),
                "ret_20h":     round(r20h, 5),
                "pats_long":   "|".join(pats_long)  or "none",
                "pats_short":  "|".join(pats_short) or "none",
                "entered":     entered,
                "enter_tag":   str(last.get("enter_tag", "")),
                "thr":         round(thr, 4),
                "block_reason": block,
            })
        except Exception as _e:
            logger.warning("[diag_signals] %s", _e)
        # ─────────────────────────────────────────────────────────────────────

        return dataframe

    def populate_exit_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """Выход через custom_exit (TP) и custom_stoploss (SL)."""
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
        """Фиксированное плечо 10x для всех пар."""
        return min(10.0, max_leverage)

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
        """Лимитный ордер по close сигнальной свечи (исполняется почти сразу)."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return proposed_rate
        return float(df.iloc[-1]["close"])

    # ──────────────────────────────────────────────────────────────────────────────
    # ПОДТВЕРЖДЕНИЕ ВХОДА — сохраняем SL/TP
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
        Определяем SL по тегу паттерна, рассчитываем TP.
        Сохраняем в trade_data для использования в custom_exit/custom_stoploss.
        """
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return True

        last = df.iloc[-1]
        tag  = entry_tag or ""
        ep   = float(last["close"])  # close сигнальной свечи

        # Структурный SL по типу паттерна
        if "ppr" in tag:
            sl_lvl = float(last["ppr_sl_long"])  if side == "long" else float(last["ppr_sl_short"])
        elif "ib_breakout" in tag:
            sl_lvl = float(last["ib_sl_long"])   if side == "long" else float(last["ib_sl_short"])
        elif "obs" in tag:
            sl_lvl = float(last["obs_sl_long"])  if side == "long" else float(last["obs_sl_short"])
        elif "pinbar" in tag:
            sl_lvl = float(last["pinbar_sl_long"]) if side == "long" else float(last["pinbar_sl_short"])
        else:
            sl_lvl = float(last["best_sl_long"]) if side == "long" else float(last["best_sl_short"])

        if side == "long":
            sl_price = sl_lvl * (1.0 - self.SL_OFFSET)
            risk     = ep - sl_price
            tp_price = ep + risk * float(self.rr_ratio.value)
        else:
            sl_price = sl_lvl * (1.0 + self.SL_OFFSET)
            risk     = sl_price - ep
            tp_price = ep - risk * float(self.rr_ratio.value)

        if risk <= 0:
            logger.warning("[PAComboFreqAI_v1] %s %s %s: risk<=0, пропускаем", pair, side, tag)
            return False

        temp_key = f"{pair}_{side}_{current_time.timestamp()}"
        self.trade_data[temp_key] = {
            "entry_price": ep,
            "sl_price":    sl_price,
            "tp_price":    tp_price,
            "risk":        risk,
            "side":        side,
            "pattern":     tag,
            "entry_time":  None,
        }
        logger.info(
            "[PAComboFreqAI_v1] %s %s [%s]: ep=%.5f sl=%.5f tp=%.5f risk=%.5f",
            pair, side, tag, ep, sl_price, tp_price, risk,
        )
        return True

    def order_filled(
        self, pair: str, trade: Trade, order: Any,
        current_time: datetime, **kwargs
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
    # ТАЙМАУТ ОРДЕРА — 4 свечи (4h)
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
        """Снимаем ордер если не исполнился за 4h."""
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
        2. TP: если цена достигла take-profit уровня.
        """
        # Хард-экзит по времени
        dur_h = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        if dur_h >= float(self.max_trade_hours.value):
            logger.info("[PAComboFreqAI_v1] %s: time_exit после %.1fh", pair, dur_h)
            return "time_exit"

        # TP через trade_data
        info = self._get_trade_info(trade)
        if info is None:
            return None

        et = info.get("entry_time")
        if et is not None and (current_time - et).total_seconds() < 3600:
            return None  # не проверяем TP в первый час

        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None

        row     = df.iloc[-1]
        tp      = info["tp_price"]
        pattern = info.get("pattern", "unknown")
        is_long = not trade.is_short

        if (is_long and row["high"] >= tp) or (not is_long and row["low"] <= tp):
            return f"tp_{pattern}"

        return None

    # ──────────────────────────────────────────────────────────────────────────────
    # СТОП-ЛОСС — по уровню паттерна + SL_OFFSET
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
        """SL фиксируется на структурном уровне паттерна + SL_OFFSET."""
        info = self._get_trade_info(trade)
        if info is None:
            # Backstop при потере данных
            sl_price = (
                trade.open_rate * (1.0 + self.stoploss / trade.leverage)
                if not trade.is_short else
                trade.open_rate * (1.0 - self.stoploss / trade.leverage)
            )
            return stoploss_from_absolute(
                sl_price,
                current_rate=current_rate,
                is_short=trade.is_short,
                leverage=trade.leverage,
            )
        return stoploss_from_absolute(
            info["sl_price"],
            current_rate=current_rate,
            is_short=trade.is_short,
            leverage=trade.leverage,
        )
