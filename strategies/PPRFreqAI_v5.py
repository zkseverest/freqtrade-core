"""
PPRFreqAI v5 — 1h таймфрейм + C0-агностичный паттерн
======================================================
Таймфрейм: 1h (vs 4h у v1-v4)

Отличия от v1:
  1. PPR паттерн: C0 (n-2) может быть любой направленности.
     Достаточно чтобы C1 сделала новый экстремум, C2 — разворот и пробой.
  2. Таргеты: Multi-Horizon rolling mean (как v3 — победитель 4h-теста).
     Горизонты масштабированы под 1h: 4h / 12h / 24h / 48h.
  3. Фичи: include_timeframes ["1h", "4h"] — FreqAI автоматически
     разворачивает expand_all/expand_basic на обоих ТФ.
     Старший ТФ (4h) даёт контекст, как 1d давал контекст для 4h-стратегий.

Таргеты (Multi-Horizon, формула rolling mean из официального шаблона):
  &-ret_4h  = rolling_mean(4)  / close - 1   (4 свечи = 4h)
  &-ret_12h = rolling_mean(12) / close - 1   (12 свечей = 12h)
  &-ret_24h = rolling_mean(24) / close - 1   (24 свечи = 24h = 1 день)
  &-ret_48h = rolling_mean(48) / close - 1   (48 свечей = 48h = 2 дня)

Вход: PPR паттерн + все 4 таргета согласованы по направлению > min_return.
Модель: LightGBMRegressorMultiTarget (наследует v3-подход).

Наследует feature engineering от PPRFreqAI_v1.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional
from datetime import datetime

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.strategy import DecimalParameter

from PPRFreqAI_v1 import PPRFreqAI_v1

logger = logging.getLogger(__name__)


class PPRFreqAI_v5(PPRFreqAI_v1):
    """PPR + FreqAI v5: 1h, C0-агностичный паттерн, Multi-Horizon таргет."""

    # ──────────────────────────────────────────────────────────────────────────
    # ПАРАМЕТРЫ СТРАТЕГИИ
    # ──────────────────────────────────────────────────────────────────────────

    timeframe = "1h"

    # Для Ichimoku на 1h: 52+26=78 свечей, плюс запас для ATR/rolling/shift
    startup_candle_count: int = 200

    # Порог согласованности таргетов (как min_return в v3)
    min_return = DecimalParameter(0.001, 0.01, default=0.003, decimals=4, space="buy")

    plot_config = {
        "main_plot": {},
        "subplots": {
            "PPR": {
                "ppr_long_mark":  {"color": "green", "type": "bar"},
                "ppr_short_mark": {"color": "red",   "type": "bar"},
            },
            "ML_short": {
                "&-ret_4h":  {"color": "lightblue"},
                "&-ret_12h": {"color": "blue"},
            },
            "ML_long": {
                "&-ret_24h": {"color": "orange"},
                "&-ret_48h": {"color": "red"},
            },
        },
    }

    # ──────────────────────────────────────────────────────────────────────────
    # ИНФОРМАЦИОННЫЕ ПАРЫ — регистрируем 1d для dp.get_pair_dataframe
    # ──────────────────────────────────────────────────────────────────────────

    def informative_pairs(self) -> list:
        """
        Регистрируем 1d свечи для всех пар из вайтлиста.
        Без этого dp.get_pair_dataframe(pair, "1d") в live/dry-run
        возвращает пустой df → 1d_rsi, 1d_adx и др. = 0.0 → −16% профита.
        """
        pairs = self.dp.current_whitelist()
        return [(pair, "1d") for pair in pairs]

    # ──────────────────────────────────────────────────────────────────────────
    # ИНДИКАТОРЫ + ПАТТЕРН (C0-агностичный)
    # ──────────────────────────────────────────────────────────────────────────

    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        PPR паттерн с C0-агностичным условием.

        LONG (бычий разворот):
          C1 (n-1): медвежья И low(n-1) < low(n-2)  — локальный минимум
          C2 (n):   бычья И close(n) > high(n-1) И low(n) >= low(n-1)
          C0 (n-2): любое направление (убрано в v5)

        SHORT (медвежий разворот):
          C1 (n-1): бычья И high(n-1) > high(n-2)   — локальный максимум
          C2 (n):   медвежья И close(n) < low(n-1) И high(n) <= high(n-1)
          C0 (n-2): любое направление (убрано в v5)
        """
        if dataframe.empty:
            return dataframe

        # ── PPR базовые уровни ────────────────────────────────────────────────
        dataframe["prev_high"]  = dataframe["high"].shift(1)
        dataframe["prev_low"]   = dataframe["low"].shift(1)
        dataframe["prev_open"]  = dataframe["open"].shift(1)
        dataframe["prev_close"] = dataframe["close"].shift(1)

        dataframe["prev2_high"]  = dataframe["high"].shift(2)
        dataframe["prev2_low"]   = dataframe["low"].shift(2)
        dataframe["prev2_open"]  = dataframe["open"].shift(2)
        dataframe["prev2_close"] = dataframe["close"].shift(2)

        # ── Бычий PPR v5 (C0-агностичный) ───────────────────────────────────
        # C0 (n-2): любая свеча  ← ключевое изменение vs v1
        # C1 (n-1): медвежья + новый локальный минимум
        # C2 (n):   бычья + пробой выше high(C1) + low не ниже low(C1)
        dataframe["ppr_long"] = (
            (dataframe["prev_close"]  < dataframe["prev_open"])   # C1 медвежья
            & (dataframe["prev_low"]   < dataframe["prev2_low"])  # C1: новый min
            & (dataframe["close"]      > dataframe["open"])       # C2 бычья
            & (dataframe["close"]      > dataframe["prev_high"])  # C2 > high(C1)
            & (dataframe["low"]        >= dataframe["prev_low"])  # C2 low ≥ low(C1)
        )

        # ── Медвежий PPR v5 (C0-агностичный) ────────────────────────────────
        # C0 (n-2): любая свеча  ← ключевое изменение vs v1
        # C1 (n-1): бычья + новый локальный максимум
        # C2 (n):   медвежья + пробой ниже low(C1) + high не выше high(C1)
        dataframe["ppr_short"] = (
            (dataframe["prev_close"]  > dataframe["prev_open"])   # C1 бычья
            & (dataframe["prev_high"] > dataframe["prev2_high"])  # C1: новый max
            & (dataframe["close"]     < dataframe["open"])        # C2 медвежья
            & (dataframe["close"]     < dataframe["prev_low"])    # C2 < low(C1)
            & (dataframe["high"]      <= dataframe["prev_high"])  # C2 high ≤ high(C1)
        )

        # Метки для графика
        dataframe["ppr_long_mark"]  = np.where(dataframe["ppr_long"],  1, 0)
        dataframe["ppr_short_mark"] = np.where(dataframe["ppr_short"], 1, 0)

        # FreqAI: должен вызываться ПОСЛЕ паттерна, ПЕРВЫМ перед TA-индикаторами
        dataframe = self.freqai.start(dataframe, metadata, self)

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # СТАРШИЙ ТФ КОНТЕКСТ (4h вместо 1d для 1h стратегии)
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Переопределяем feature_engineering_standard из v1:
        - Заменяем 1d-контекст на 4h (старший ТФ для 1h стратегии)
        - Добавляем 1d-контекст для глобального тренда (два уровня)
        - Остальные фичи (время, PPR структура, VWAP, индикаторы) — без изменений
        """
        if dataframe.empty:
            return dataframe

        # ── 1. ВРЕМЕННЫ́Е ФИЧИ ───────────────────────────────────────────────
        # Для 1h час дня важнее (8 смен сессий в день vs 2 для 4h)
        dataframe["%-day_of_week"] = dataframe["date"].dt.dayofweek / 6.0
        dataframe["%-hour_of_day"] = dataframe["date"].dt.hour / 23.0
        dataframe["%-is_weekend"]  = (
            dataframe["date"].dt.dayofweek.isin([5, 6]).astype(float)
        )

        # ── 2. СТРУКТУРА PPR-ПАТТЕРНА (3 свечи) ────────────────────────────
        for shift, prefix in [(1, "c2"), (2, "c1")]:
            h = dataframe["high"].shift(shift)
            l = dataframe["low"].shift(shift)
            o = dataframe["open"].shift(shift)
            c = dataframe["close"].shift(shift)
            r = h - l + 1e-9
            body   = abs(c - o)
            upper_w = h - pd.concat([c, o], axis=1).max(axis=1)
            lower_w = pd.concat([c, o], axis=1).min(axis=1) - l

            dataframe[f"%-ppr_{prefix}_body"]        = (body   / r).clip(0.0, 1.0)
            dataframe[f"%-ppr_{prefix}_upper_wick"]  = (upper_w / r).clip(0.0, 1.0)
            dataframe[f"%-ppr_{prefix}_lower_wick"]  = (lower_w / r).clip(0.0, 1.0)
            curr_range = dataframe["high"] - dataframe["low"] + 1e-9
            dataframe[f"%-ppr_{prefix}_size_ratio"]  = (r / curr_range).clip(0.0, 5.0)

        c2_range = dataframe["high"].shift(2) - dataframe["low"].shift(2) + 1e-9
        c1_range = dataframe["high"].shift(1) - dataframe["low"].shift(1) + 1e-9
        dataframe["%-ppr_c2_vs_c1"] = (c2_range / c1_range).clip(0.0, 5.0)

        # ── 3. ОБЪЁМ И VWAP ─────────────────────────────────────────────────
        typical_price = (dataframe["high"] + dataframe["low"] + dataframe["close"]) / 3.0
        tp_vol = typical_price * dataframe["volume"]

        # На 1h: rolling(20) = 20 часов, rolling(50) = ~2 дня
        vwap_20 = tp_vol.rolling(20, min_periods=5).sum() / (
            dataframe["volume"].rolling(20, min_periods=5).sum() + 1e-9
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

        # ── 4. ИШИМОКУ (параметры те же — 9/26/52 хорошо работают на 1h) ──
        import talib.abstract as ta
        tenkan  = (dataframe["high"].rolling(9).max() + dataframe["low"].rolling(9).min()) / 2.0
        kijun   = (dataframe["high"].rolling(26).max() + dataframe["low"].rolling(26).min()) / 2.0
        senkou_a = ((tenkan + kijun) / 2.0).shift(26)
        senkou_b = (
            (dataframe["high"].rolling(52).max() + dataframe["low"].rolling(52).min()) / 2.0
        ).shift(26)

        c = dataframe["close"]
        dataframe["%-ichi_tk_diff"]  = ((tenkan - kijun) / (c + 1e-9)).clip(-0.1, 0.1)
        cloud_top = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
        cloud_bot = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)
        dataframe["%-dist_cloud_top"] = ((c - cloud_top) / (c + 1e-9)).clip(-0.1, 0.1)
        dataframe["%-dist_cloud_bot"] = ((c - cloud_bot) / (c + 1e-9)).clip(-0.1, 0.1)

        # ── 5. КАНАЛЫ КЕЛЬТНЕРА ─────────────────────────────────────────────
        kc_ema   = ta.EMA(dataframe, timeperiod=20)
        kc_atr   = ta.ATR(dataframe, timeperiod=20)
        kc_upper = kc_ema + 2.0 * kc_atr
        kc_lower = kc_ema - 2.0 * kc_atr
        dataframe["%-dist_kc_upper"] = ((c - kc_upper) / (c + 1e-9)).clip(-0.1, 0.1)
        dataframe["%-dist_kc_lower"] = ((c - kc_lower) / (c + 1e-9)).clip(-0.1, 0.1)

        # ── 6. SUPERTREND ────────────────────────────────────────────────────
        st_line, _ = self._supertrend(dataframe, period=10, mult=3.0)
        dataframe["%-dist_supertrend"] = ((c - st_line) / (c + 1e-9)).clip(-0.15, 0.15)

        # ── 7. ФРАКТАЛЫ ВИЛЬЯМСА ─────────────────────────────────────────────
        roll5_max = dataframe["high"].rolling(5, min_periods=5).max()
        roll5_min = dataframe["low"].rolling(5,  min_periods=5).min()
        frac_h = (dataframe["high"].shift(2) == roll5_max.shift(2)).astype(float)
        frac_l = (dataframe["low"].shift(2)  == roll5_min.shift(2)).astype(float)
        dataframe["%-fractal_high"] = frac_h
        dataframe["%-fractal_low"]  = frac_l

        last_frac_h = dataframe["high"].where(frac_h == 1).ffill()
        last_frac_l = dataframe["low"].where(frac_l == 1).ffill()
        dataframe["%-dist_frac_high"] = ((c - last_frac_h) / (c + 1e-9)).clip(-0.2, 0.2)
        dataframe["%-dist_frac_low"]  = ((c - last_frac_l) / (c + 1e-9)).clip(-0.2, 0.2)

        # ── 8. КОНТЕКСТ 4h (СТАРШИЙ ТФ для 1h стратегии) ───────────────────
        # Аналогично тому, как 4h-стратегия использовала 1d-контекст.
        # include_timeframes ["1h","4h"] уже расширяет expand_all/basic на 4h,
        # но здесь добавляем специфические 4h-фичи через DataProvider.
        pair = metadata.get("pair", "")
        h4_df = self.dp.get_pair_dataframe(pair, "4h")

        if not h4_df.empty:
            h4 = h4_df.copy()

            h4_ema20 = ta.EMA(h4, timeperiod=20)
            h4_ema50 = ta.EMA(h4, timeperiod=50)
            h4_rsi14 = ta.RSI(h4, timeperiod=14)
            h4_adx14 = ta.ADX(h4, timeperiod=14)
            h4_atr14 = ta.ATR(h4, timeperiod=14)

            h4["%-4h_rsi"]      = h4_rsi14 / 100.0
            h4["%-4h_adx"]      = h4_adx14 / 100.0
            h4["%-4h_atr_pct"]  = (h4_atr14 / (h4["close"] + 1e-9)).clip(0.0, 0.2)
            h4["%-4h_close_pct"] = h4["close"].pct_change().clip(-0.2, 0.2)

            # Тренд: выше обеих EMA?
            h4["%-4h_trend"] = np.where(
                h4["close"] > h4_ema20,
                np.where(h4["close"] > h4_ema50, 1.0, 0.5),
                0.0,
            )

            h4["%-4h_ema_cross"] = ((h4_ema20 - h4_ema50) / (h4["close"] + 1e-9)).clip(-0.1, 0.1)

            feat_cols = [
                "date",
                "%-4h_rsi",
                "%-4h_adx",
                "%-4h_atr_pct",
                "%-4h_close_pct",
                "%-4h_trend",
                "%-4h_ema_cross",
            ]
            h4_feats = h4[feat_cols].copy()

            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                h4_feats.sort_values("date"),
                on="date",
                direction="backward",
            )
            dataframe = dataframe.sort_values("date").reset_index(drop=True)

            for col in feat_cols[1:]:
                if col in dataframe.columns:
                    dataframe[col] = dataframe[col].fillna(0.0)
        else:
            for col in ["%-4h_rsi", "%-4h_adx", "%-4h_atr_pct",
                        "%-4h_close_pct", "%-4h_trend", "%-4h_ema_cross"]:
                dataframe[col] = 0.0

        # ── 9. ДНЕВНОЙ КОНТЕКСТ (1d — ресэмплинг из 1h для стабильности)
        # Используем ресэмплинг вместо self.dp.get_pair_dataframe('1d'),
        # т.к. DataProvider возвращает пустой df при '1d' не в include_timeframes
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
            d_ema20  = ta.EMA(d, timeperiod=20)
            d_ema50  = ta.EMA(d, timeperiod=50)
            d_rsi14  = ta.RSI(d, timeperiod=14)
            d_adx14  = ta.ADX(d, timeperiod=14)
            d_atr14  = ta.ATR(d, timeperiod=14)

            d["%-1d_rsi"]     = d_rsi14 / 100.0
            d["%-1d_adx"]     = d_adx14 / 100.0
            d["%-1d_atr_pct"] = (d_atr14 / (d["close"] + 1e-9)).clip(0.0, 0.2)
            d["%-1d_trend"]   = np.where(
                d["close"] > d_ema20,
                np.where(d["close"] > d_ema50, 1.0, 0.5),
                0.0,
            )
            d["%-1d_ema_cross"] = ((d_ema20 - d_ema50) / (d["close"] + 1e-9)).clip(-0.1, 0.1)

            d_feat_cols = ["date", "%-1d_rsi", "%-1d_adx", "%-1d_atr_pct",
                           "%-1d_trend", "%-1d_ema_cross"]
            d_feats = d[d_feat_cols].copy()

            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                d_feats.sort_values("date"),
                on="date",
                direction="backward",
            )
            dataframe = dataframe.sort_values("date").reset_index(drop=True)
            for col in d_feat_cols[1:]:
                if col in dataframe.columns:
                    dataframe[col] = dataframe[col].fillna(0.0)
        else:
            for col in ["%-1d_rsi", "%-1d_adx", "%-1d_atr_pct",
                        "%-1d_trend", "%-1d_ema_cross"]:
                dataframe[col] = 0.0

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # ТАРГЕТЫ: Multi-Horizon rolling mean (масштабированы под 1h)
    # ──────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        4 таргета rolling mean return, масштабированных под 1h.

        Формула (официальный шаблон):
          close.shift(-n).rolling(n).mean() / close - 1

        Смысл: не просто точка +N свечей, а среднее движение за период.
        Стабильный тренд → высокое значение.
        Разворот после движения → близко к нулю.

        Горизонты:
          &-ret_4h  → 4  свечи = 4h   (краткосрочный разворот)
          &-ret_12h → 12 свечей = 12h  (полсессии)
          &-ret_24h → 24 свечи = 24h  (торговый день — ключевой, как v3)
          &-ret_48h → 48 свечей = 48h  (2 дня — долгосрочный)
        """
        close = dataframe["close"]
        eps   = 1e-9

        dataframe["&-ret_4h"] = (
            close.shift(-4).rolling(4).mean() / (close + eps) - 1
        ).clip(-0.08, 0.08).fillna(0.0)

        dataframe["&-ret_12h"] = (
            close.shift(-12).rolling(12).mean() / (close + eps) - 1
        ).clip(-0.1, 0.1).fillna(0.0)

        dataframe["&-ret_24h"] = (
            close.shift(-24).rolling(24).mean() / (close + eps) - 1
        ).clip(-0.15, 0.15).fillna(0.0)

        dataframe["&-ret_48h"] = (
            close.shift(-48).rolling(48).mean() / (close + eps) - 1
        ).clip(-0.2, 0.2).fillna(0.0)

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА
    # ──────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Вход: PPR паттерн + все 4 таргета согласованы по направлению.

        Long:  PPR long + ret_4h > thr AND ret_12h > thr AND ret_24h > thr AND ret_48h > thr
        Short: PPR short + ret_4h < -thr AND ... AND ret_48h < -thr
        do_predict == 1 — обязательная проверка уверенности модели.
        """
        targets = ["&-ret_4h", "&-ret_12h", "&-ret_24h", "&-ret_48h"]
        has_ml = (
            all(t in dataframe.columns for t in targets)
            and "do_predict" in dataframe.columns
        )

        thr = float(self.min_return.value)

        if has_ml:
            all_long = (
                (dataframe["&-ret_4h"]  > thr)
                & (dataframe["&-ret_12h"] > thr)
                & (dataframe["&-ret_24h"] > thr)
                & (dataframe["&-ret_48h"] > thr)
            )
            all_short = (
                (dataframe["&-ret_4h"]  < -thr)
                & (dataframe["&-ret_12h"] < -thr)
                & (dataframe["&-ret_24h"] < -thr)
                & (dataframe["&-ret_48h"] < -thr)
            )

            dataframe.loc[
                dataframe["ppr_long"]
                & all_long
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1

            dataframe.loc[
                dataframe["ppr_short"]
                & all_short
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            # Без ML — базовый паттерн для отладки
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # ТАЙМАУТ ОРДЕРА (24 свечи = 24h на 1h ТФ)
    # ──────────────────────────────────────────────────────────────────────────

    def check_entry_timeout(
        self,
        pair: str,
        trade: "Trade",
        order: Any,
        current_time: datetime,
        entry_tag: Optional[str] = None,
        **kwargs,
    ) -> bool:
        """
        Снимаем ордер через 24h (24 1h-свечи) или если TP уже достигнут.
        Для 1h совпадает с 4h-логикой по реальному времени.
        """
        if (current_time - trade.open_date_utc).total_seconds() > 86400:
            return True

        info = next(
            (d for k, d in self.trade_data.items()
             if isinstance(k, str) and k.startswith(f"{pair}_")),
            None,
        )
        if info is None:
            return False

        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return False

        c  = df.iloc[-1]
        tp = info.get("tp_price")
        if tp is None:
            return False

        side = "long" if not trade.is_short else "short"
        if side == "long"  and float(c["high"]) >= tp:
            return True
        if side == "short" and float(c["low"])  <= tp:
            return True

        return False

    def custom_exit(
        self,
        pair: str,
        trade: "Trade",
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> Optional[str]:
        """TP выход. Пропускаем проверку внутри первой 1h-свечи после входа."""
        info = self.trade_data.get(trade.id)
        if info is None:
            return None

        if info.get("entry_time"):
            candle_sec = 3600  # 1h в секундах
            if 0 < (current_time - info["entry_time"]).total_seconds() < candle_sec:
                return None

        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None

        c = df.iloc[-1]

        if not trade.is_short:
            if float(c["high"]) >= info["tp_price"]:
                return "tp_long"
        else:
            if float(c["low"]) <= info["tp_price"]:
                return "tp_short"

        return None
