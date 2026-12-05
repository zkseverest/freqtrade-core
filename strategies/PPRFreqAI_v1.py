"""
PPRFreqAI v1 — Price Pivot Reversal + FreqAI
==============================================
Таргет: &-tp_long, &-tp_short (TP/SL First-Hit, float 0.0/1.0)
Модель: LightGBMRegressorMultiTarget

Базируется на PPRStrategy_v00 — 3-свечной разворотный паттерн.
ML-фильтр отбирает высококачественные входы через два независимых регрессора.

Признаки (8 групп, оптимизированы по корреляционному анализу 2026-03-20):
  1. Временны́е: день недели, час, месяц, сезонность
  2. Объём: VWAP (ручной), спайк, динамика объёма
  3. Тренд/сила: dist_ema, ADX, RSI, MFI, MOM (expand_all; WillR убран — ρ=0.93 с bb_pos)
  4. Волатильность: ATR, Bollinger Bands bb_width/bb_pos (expand_all)
  5. Старший ТФ: 1d RSI/ADX/ATR/trend/ema_cross (1d_ema_slope убран — ρ=0.90 с d_rsi)
  6. Уровни: фракталы Вильямса + dist_frac_high/low + dist_kc_upper/lower
  7. PPR структура: 3 свечи — body_ratio, wick_ratio, size_ratio, c2_vs_c1 (dir-фичи убраны — константы)
  8. Спец-индикаторы: Ишимоку ichi_tk_diff + dist_cloud, dist_supertrend, dist_kc (kc_position/kc_width/st_dir/dist_tenkan/dist_kijun/cloud_position убраны как дубли)

Механика выхода — как в базовой PPR:
  - custom_stoploss: SL за pivot low/high
  - custom_exit: TP = entry ± risk × rr_ratio
  - Лимитный ордер: вход по ретесту pivot уровня
  - Таймаут: 24h если ордер не исполнился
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
from freqtrade.strategy import DecimalParameter, IStrategy, stoploss_from_absolute

logger = logging.getLogger(__name__)


class PPRFreqAI_v1(IStrategy):
    """PPR + FreqAI: TP/SL First-Hit таргет (два независимых регрессора)."""

    # ──────────────────────────────────────────────────────────────────────────
    # ПАРАМЕТРЫ СТРАТЕГИИ
    # ──────────────────────────────────────────────────────────────────────────

    timeframe = "4h"
    process_only_new_candles = True
    # Достаточно для Ichimoku (52+26=78), ATR(14), rolling(50)
    startup_candle_count: int = 100

    can_short = True
    position_adjustment_enable = False

    # Страховочный стоп — шире custom SL
    stoploss = -0.10
    # ROI отключён — выход через custom_exit (TP) и custom_stoploss (SL)
    minimal_roi = {"0": 100}

    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False
    use_custom_stoploss = True
    trailing_stop = False

    # ── Параметры PPR ──────────────────────────────────────────────────────────
    # Смещение SL от pivot low/high (0.1%)
    SL_OFFSET: float = 0.001

    # RR для TP (1:2 по умолчанию)
    rr_ratio = DecimalParameter(1.5, 3.0, default=2.0, decimals=1, space="sell")

    # ── Порог ML-фильтра ────────────────────────────────────────────────────────
    # Входить в сделку только если P(TP hit) > entry_threshold
    entry_threshold = DecimalParameter(0.45, 0.75, default=0.55, decimals=2, space="buy")

    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }
    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    plot_config = {
        "main_plot": {},
        "subplots": {
            "PPR": {
                "ppr_long_mark": {"color": "green", "type": "bar"},
                "ppr_short_mark": {"color": "red", "type": "bar"},
            },
            "ML": {
                "&-tp_long": {"color": "blue"},
                "&-tp_short": {"color": "orange"},
                "do_predict": {"color": "brown"},
            },
        },
    }

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        # Словарь SL/TP уровней по сделкам
        self.trade_data: Dict[Any, Dict[str, Any]] = {}

    # ──────────────────────────────────────────────────────────────────────────
    # ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _supertrend(
        df: DataFrame, period: int = 10, mult: float = 3.0
    ) -> tuple[pd.Series, pd.Series]:
        """
        Векторизованный SuperTrend.
        Возвращает (supertrend_line, direction): direction=+1 бычий, -1 медвежий.
        Реализация через numpy для скорости.
        """
        atr = ta.ATR(df, timeperiod=period)
        hl2 = (df["high"] + df["low"]) / 2.0

        upper_basic = hl2 + mult * atr
        lower_basic = hl2 - mult * atr

        closes = df["close"].values
        upper_arr = upper_basic.values
        lower_arr = lower_basic.values
        n = len(closes)

        st_vals = np.full(n, np.nan, dtype=np.float64)
        dir_vals = np.zeros(n, dtype=np.float64)

        # Инициализация
        st_vals[0] = lower_arr[0] if not np.isnan(lower_arr[0]) else 0.0
        dir_vals[0] = 1.0

        for i in range(1, n):
            if np.isnan(upper_arr[i]) or np.isnan(lower_arr[i]):
                st_vals[i] = st_vals[i - 1]
                dir_vals[i] = dir_vals[i - 1]
                continue

            if dir_vals[i - 1] == 1.0:  # был бычий
                curr_lower = (
                    max(lower_arr[i], st_vals[i - 1])
                    if not np.isnan(st_vals[i - 1])
                    else lower_arr[i]
                )
                if closes[i] >= curr_lower:
                    st_vals[i] = curr_lower
                    dir_vals[i] = 1.0
                else:
                    st_vals[i] = upper_arr[i]
                    dir_vals[i] = -1.0
            else:  # был медвежий
                curr_upper = (
                    min(upper_arr[i], st_vals[i - 1])
                    if not np.isnan(st_vals[i - 1])
                    else upper_arr[i]
                )
                if closes[i] <= curr_upper:
                    st_vals[i] = curr_upper
                    dir_vals[i] = -1.0
                else:
                    st_vals[i] = lower_arr[i]
                    dir_vals[i] = 1.0

        return (
            pd.Series(st_vals, index=df.index),
            pd.Series(dir_vals, index=df.index),
        )

    # ──────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING — expand_all (множится на periods × TFs)
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Периодичные индикаторы. FreqAI умножит на indicator_periods_candles × TFs.
        Все фичи нормированы или безразмерны.
        """
        if dataframe.empty:
            return dataframe

        # Тренд и сила тренда
        dataframe[f"%-rsi-{period}"] = ta.RSI(dataframe, timeperiod=period)
        dataframe[f"%-adx-{period}"] = ta.ADX(dataframe, timeperiod=period)
        dataframe[f"%-mfi-{period}"] = ta.MFI(dataframe, timeperiod=period)
        dataframe[f"%-mom-{period}"] = ta.MOM(dataframe, timeperiod=period)
        # WillR убран: ρ=0.93 с bb_pos (дублирует)

        # EMA: расстояние от цены (нормированное)
        # Сырое значение EMA убрано — ненормированная цена не нужна ML-модели
        ema = ta.EMA(dataframe, timeperiod=period)
        dataframe[f"%-dist_ema-{period}"] = (
            (dataframe["close"] - ema) / (dataframe["close"] + 1e-9)
        )

        # Bollinger Bands: ширина и позиция
        # talib.abstract.BBANDS возвращает DataFrame — распаковка по именам колонок
        _bb = ta.BBANDS(dataframe, timeperiod=period, nbdevup=2.0, nbdevdn=2.0)
        bb_upper = _bb["upperband"]
        bb_mid   = _bb["middleband"]
        bb_lower = _bb["lowerband"]
        bb_width = (bb_upper - bb_lower) / (bb_mid + 1e-9)
        bb_pos = (dataframe["close"] - bb_lower) / (bb_upper - bb_lower + 1e-9)
        dataframe[f"%-bb_width-{period}"] = bb_width
        dataframe[f"%-bb_pos-{period}"] = bb_pos.clip(0.0, 1.0)

        # ATR нормированный (волатильность)
        atr = ta.ATR(dataframe, timeperiod=period)
        dataframe[f"%-atr_pct-{period}"] = atr / (dataframe["close"] + 1e-9)

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING — expand_basic (без indicator_periods)
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Базовые фичи: price action и структура свечи.
        Умножаются на TFs и shifts, но не на indicator_periods.
        ВАЖНО: metadata: dict обязателен!
        """
        if dataframe.empty:
            return dataframe

        # Изменения цены
        dataframe["%-close_pct"] = dataframe["close"].pct_change().clip(-0.5, 0.5)
        dataframe["%-high_pct"] = (
            (dataframe["high"] - dataframe["close"]) / (dataframe["close"] + 1e-9)
        )
        dataframe["%-low_pct"] = (
            (dataframe["close"] - dataframe["low"]) / (dataframe["close"] + 1e-9)
        )

        # Изменение объёма
        dataframe["%-volume_pct"] = dataframe["volume"].pct_change().clip(-5.0, 5.0)

        # Структура свечи (ключевые фичи для PPR)
        candle_range = dataframe["high"] - dataframe["low"] + 1e-9
        body = abs(dataframe["close"] - dataframe["open"])
        upper_wick = dataframe["high"] - dataframe[["close", "open"]].max(axis=1)
        lower_wick = dataframe[["close", "open"]].min(axis=1) - dataframe["low"]

        dataframe["%-body_ratio"] = (body / candle_range).clip(0.0, 1.0)
        dataframe["%-upper_wick_ratio"] = (upper_wick / candle_range).clip(0.0, 1.0)
        dataframe["%-lower_wick_ratio"] = (lower_wick / candle_range).clip(0.0, 1.0)
        # candle_dir удалён: константа для каждого направления (LONG всегда +1, SHORT всегда -1)

        # HLC3 отклонение от close
        hlc3 = (dataframe["high"] + dataframe["low"] + dataframe["close"]) / 3.0
        dataframe["%-hlc3_vs_close"] = (hlc3 - dataframe["close"]) / (
            dataframe["close"] + 1e-9
        )

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING — standard (один раз, без умножения)
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Уникальные фичи: время, PPR структура, VWAP, Ichimoku,
        Keltner, SuperTrend, фракталы, дневной контекст.
        Вызывается ПОСЛЕДНИМ, не умножается на TFs/periods.
        """
        if dataframe.empty:
            return dataframe

        # ── 1. ВРЕМЕННЫ́Е ФИЧИ ──────────────────────────────────────────────────
        dataframe["%-day_of_week"] = dataframe["date"].dt.dayofweek / 6.0
        dataframe["%-hour_of_day"] = dataframe["date"].dt.hour / 23.0
        # day_of_month и month удалены: высокий риск оверфита (сезонность)
        dataframe["%-is_weekend"] = (
            dataframe["date"].dt.dayofweek.isin([5, 6]).astype(float)
        )

        # ── 2. СТРУКТУРА PPR-ПАТТЕРНА (3 свечи) ────────────────────────────────
        # Эти колонки уже есть из populate_indicators (prev_, prev2_)
        for shift, prefix in [(1, "c2"), (2, "c1")]:
            h = dataframe["high"].shift(shift)
            l = dataframe["low"].shift(shift)
            o = dataframe["open"].shift(shift)
            c = dataframe["close"].shift(shift)
            r = h - l + 1e-9
            body = abs(c - o)
            upper_w = h - pd.concat([c, o], axis=1).max(axis=1)
            lower_w = pd.concat([c, o], axis=1).min(axis=1) - l

            dataframe[f"%-ppr_{prefix}_body"] = (body / r).clip(0.0, 1.0)
            dataframe[f"%-ppr_{prefix}_upper_wick"] = (upper_w / r).clip(0.0, 1.0)
            dataframe[f"%-ppr_{prefix}_lower_wick"] = (lower_w / r).clip(0.0, 1.0)
            # ppr_*_dir удалён: константа (для LONG C1/C2 всегда -1, для SHORT всегда +1)
            # Размер свечи относительно текущей
            curr_range = dataframe["high"] - dataframe["low"] + 1e-9
            dataframe[f"%-ppr_{prefix}_size_ratio"] = (r / curr_range).clip(0.0, 5.0)

        # Соотношение размеров свечей
        # ppr_c1_vs_c0 убран: идентичен ppr_c2_size_ratio (ρ=1.0)
        c2_range = (dataframe["high"].shift(2) - dataframe["low"].shift(2) + 1e-9)
        c1_range = (dataframe["high"].shift(1) - dataframe["low"].shift(1) + 1e-9)
        dataframe["%-ppr_c2_vs_c1"] = (c2_range / c1_range).clip(0.0, 5.0)

        # ── 3. ОБЪЁМ И VWAP ─────────────────────────────────────────────────────
        typical_price = (dataframe["high"] + dataframe["low"] + dataframe["close"]) / 3.0
        tp_vol = typical_price * dataframe["volume"]

        vwap_20 = tp_vol.rolling(20, min_periods=5).sum() / (
            dataframe["volume"].rolling(20, min_periods=5).sum() + 1e-9
        )
        dataframe["%-dist_vwap"] = (
            (dataframe["close"] - vwap_20) / (dataframe["close"] + 1e-9)
        ).clip(-0.2, 0.2)

        vol_ma20 = dataframe["volume"].rolling(20, min_periods=5).mean() + 1e-9
        vol_ma50 = dataframe["volume"].rolling(50, min_periods=10).mean() + 1e-9
        dataframe["%-vol_spike"] = (dataframe["volume"] / vol_ma20).clip(0.0, 10.0)
        dataframe["%-vol_ma_ratio"] = (vol_ma20 / vol_ma50).clip(0.0, 5.0)
        dataframe["%-vol_trend"] = (
            dataframe["volume"].rolling(5, min_periods=2).mean() / vol_ma20
        ).clip(0.0, 5.0)

        # ── 4. ИШИМОКУ ──────────────────────────────────────────────────────────
        tenkan = (
            dataframe["high"].rolling(9).max() + dataframe["low"].rolling(9).min()
        ) / 2.0
        kijun = (
            dataframe["high"].rolling(26).max() + dataframe["low"].rolling(26).min()
        ) / 2.0
        # Senkou A/B на текущий момент (shift(26) = данные 26 свечей назад, без lookahead)
        senkou_a = ((tenkan + kijun) / 2.0).shift(26)
        senkou_b = (
            (
                dataframe["high"].rolling(52).max()
                + dataframe["low"].rolling(52).min()
            )
            / 2.0
        ).shift(26)

        c = dataframe["close"]
        dataframe["%-ichi_tk_diff"] = (
            (tenkan - kijun) / (c + 1e-9)
        ).clip(-0.1, 0.1)
        # dist_tenkan убран: ρ=0.91 с dist_ema_10 (дублирует)
        # dist_kijun убран: ρ=0.91 с dist_ema_20 (дублирует)

        cloud_top = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
        cloud_bot = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)
        dataframe["%-dist_cloud_top"] = ((c - cloud_top) / (c + 1e-9)).clip(-0.1, 0.1)
        dataframe["%-dist_cloud_bot"] = ((c - cloud_bot) / (c + 1e-9)).clip(-0.1, 0.1)
        # cloud_position убран: ρ=0.89 с dist_cloud_top (дублирует)

        # ── 5. КАНАЛЫ КЕЛЬТНЕРА ─────────────────────────────────────────────────
        kc_ema = ta.EMA(dataframe, timeperiod=20)
        kc_atr = ta.ATR(dataframe, timeperiod=20)
        kc_upper = kc_ema + 2.0 * kc_atr
        kc_lower = kc_ema - 2.0 * kc_atr
        kc_width = kc_upper - kc_lower + 1e-9

        # kc_position убран: ρ=0.995 с rsi_10 (идентичен)
        dataframe["%-dist_kc_upper"] = ((c - kc_upper) / (c + 1e-9)).clip(-0.1, 0.1)
        dataframe["%-dist_kc_lower"] = ((c - kc_lower) / (c + 1e-9)).clip(-0.1, 0.1)
        # kc_width_pct убран: ρ=1.0 с atr_pct_20 (идентичен)

        # ── 6. SUPERTREND ────────────────────────────────────────────────────────
        st_line, st_dir = self._supertrend(dataframe, period=10, mult=3.0)
        # st_dir убран: ρ=0.865 с dist_supertrend (дублирует знак)
        dataframe["%-dist_supertrend"] = (
            (c - st_line) / (c + 1e-9)
        ).clip(-0.15, 0.15)

        # ── 7. ФРАКТАЛЫ ВИЛЬЯМСА ─────────────────────────────────────────────────
        # Левосторонние фракталы (без lookahead): пик/впадина из 5 свечей
        # Fractal High: high[-2] = max последних 5 высот
        roll5_max = dataframe["high"].rolling(5, min_periods=5).max()
        roll5_min = dataframe["low"].rolling(5, min_periods=5).min()
        frac_h = (dataframe["high"].shift(2) == roll5_max.shift(2)).astype(float)
        frac_l = (dataframe["low"].shift(2) == roll5_min.shift(2)).astype(float)

        dataframe["%-fractal_high"] = frac_h
        dataframe["%-fractal_low"] = frac_l

        # Расстояние до последнего известного фрактала
        last_frac_h_price = dataframe["high"].where(frac_h == 1).ffill()
        last_frac_l_price = dataframe["low"].where(frac_l == 1).ffill()
        dataframe["%-dist_frac_high"] = (
            (c - last_frac_h_price) / (c + 1e-9)
        ).clip(-0.2, 0.2)
        dataframe["%-dist_frac_low"] = (
            (c - last_frac_l_price) / (c + 1e-9)
        ).clip(-0.2, 0.2)

        # dist_20h_max убран: ρ=0.90 с dist_kc_upper (дублирует)
        # dist_20h_min убран: ρ=0.82 с dist_kc_lower (дублирует)

        # ── 8. ДНЕВНОЙ КОНТЕКСТ (1d через DataProvider) ──────────────────────────
        pair = metadata.get("pair", "")
        daily_df = self.dp.get_pair_dataframe(pair, "1d")

        if not daily_df.empty:
            d = daily_df.copy()

            # Тренд на дневном: RSI, ADX, ATR, trend, EMA cross
            # 1d_ema20_slope убран: ρ=0.897 с d_rsi (дублирует)
            d_ema20 = ta.EMA(d, timeperiod=20)
            d_ema50 = ta.EMA(d, timeperiod=50)
            d_rsi14 = ta.RSI(d, timeperiod=14)
            d_adx14 = ta.ADX(d, timeperiod=14)
            d_atr14 = ta.ATR(d, timeperiod=14)

            d["%-1d_rsi"] = d_rsi14 / 100.0
            d["%-1d_adx"] = d_adx14 / 100.0
            d["%-1d_atr_pct"] = (d_atr14 / (d["close"] + 1e-9)).clip(0.0, 0.2)

            # Trend: выше обеих EMA?
            d["%-1d_trend"] = np.where(
                d["close"] > d_ema20, np.where(d["close"] > d_ema50, 1.0, 0.5), 0.0
            )

            # EMA Cross
            d["%-1d_ema_cross"] = ((d_ema20 - d_ema50) / (d["close"] + 1e-9)).clip(
                -0.1, 0.1
            )

            feat_cols = [
                "date",
                "%-1d_rsi",
                "%-1d_adx",
                "%-1d_atr_pct",
                "%-1d_trend",
                "%-1d_ema_cross",
            ]
            d_feats = d[feat_cols].copy()

            # Merge asof: берём последнее дневное значение для каждой 4h свечи
            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                d_feats.sort_values("date"),
                on="date",
                direction="backward",
            )

            # Восстанавливаем сортировку по дате
            dataframe = dataframe.sort_values("date").reset_index(drop=True)

            # Заполняем NaN нулями для ранних свечей
            for col in feat_cols[1:]:
                if col in dataframe.columns:
                    dataframe[col] = dataframe[col].fillna(0.0)
        else:
            # Если 1d данные недоступны — заполняем нулями
            for col in [
                "%-1d_rsi",
                "%-1d_adx",
                "%-1d_atr_pct",
                "%-1d_trend",
                "%-1d_ema_cross",
            ]:
                dataframe[col] = 0.0

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # ТАРГЕТЫ FreqAI
    # ──────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        TP/SL First-Hit таргет.

        &-tp_long  = 1.0 если TP лонга достигнут раньше SL в окне N свечей
        &-tp_short = 1.0 если TP шорта достигнут раньше SL в окне N свечей

        Барьеры рассчитываются от уровней pivot-свечи (как в базовой PPR):
          LONG:  entry = prev_high,  SL = prev_low * (1 - SL_OFFSET),  TP = entry + risk * rr
          SHORT: entry = prev_low,   SL = prev_high * (1 + SL_OFFSET), TP = entry - risk * rr
        """
        n = self.freqai_info["feature_parameters"]["label_period_candles"]
        rr = float(self.rr_ratio.value)
        sl_off = self.SL_OFFSET

        highs = dataframe["high"].values
        lows = dataframe["low"].values
        prev_highs = dataframe["high"].shift(1).values
        prev_lows = dataframe["low"].shift(1).values

        N = len(highs)
        tp_long = np.zeros(N, dtype=np.float32)
        tp_short = np.zeros(N, dtype=np.float32)

        for i in range(N - n):
            ph = prev_highs[i]
            pl = prev_lows[i]
            if np.isnan(ph) or np.isnan(pl):
                continue

            # LONG
            entry_l = ph
            sl_l = pl * (1.0 - sl_off)
            risk_l = entry_l - sl_l
            if risk_l > 1e-9:
                tp_l = entry_l + risk_l * rr
                fh = highs[i + 1 : i + n + 1]
                fl = lows[i + 1 : i + n + 1]
                tp_hits = np.where(fh >= tp_l)[0]
                sl_hits = np.where(fl <= sl_l)[0]
                if len(tp_hits) > 0:
                    first_sl = sl_hits[0] if len(sl_hits) > 0 else n + 1
                    tp_long[i] = 1.0 if tp_hits[0] < first_sl else 0.0

            # SHORT
            entry_s = pl
            sl_s = ph * (1.0 + sl_off)
            risk_s = sl_s - entry_s
            if risk_s > 1e-9:
                tp_s = entry_s - risk_s * rr
                fh = highs[i + 1 : i + n + 1]
                fl = lows[i + 1 : i + n + 1]
                tp_hits = np.where(fl <= tp_s)[0]
                sl_hits = np.where(fh >= sl_s)[0]
                if len(tp_hits) > 0:
                    first_sl = sl_hits[0] if len(sl_hits) > 0 else n + 1
                    tp_short[i] = 1.0 if tp_hits[0] < first_sl else 0.0

        dataframe["&-tp_long"] = tp_long
        dataframe["&-tp_short"] = tp_short
        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # ИНДИКАТОРЫ
    # ──────────────────────────────────────────────────────────────────────────

    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        1. Базовые вычисления PPR (prev_, prev2_ — нужны для set_freqai_targets)
        2. PPR паттерн
        3. freqai.start() — ПОСЛЕДНИМ
        """
        if dataframe.empty:
            return dataframe

        # ── PPR базовые уровни (нужны для set_freqai_targets) ────────────────────
        dataframe["prev_high"] = dataframe["high"].shift(1)
        dataframe["prev_low"] = dataframe["low"].shift(1)
        dataframe["prev_open"] = dataframe["open"].shift(1)
        dataframe["prev_close"] = dataframe["close"].shift(1)
        dataframe["prev2_high"] = dataframe["high"].shift(2)
        dataframe["prev2_low"] = dataframe["low"].shift(2)
        dataframe["prev2_open"] = dataframe["open"].shift(2)
        dataframe["prev2_close"] = dataframe["close"].shift(2)

        # ── Бычий PPR ────────────────────────────────────────────────────────────
        dataframe["ppr_long"] = (
            (dataframe["prev2_close"] < dataframe["prev2_open"])
            & (dataframe["prev_close"] < dataframe["prev_open"])
            & (dataframe["prev_low"] < dataframe["prev2_low"])
            & (dataframe["close"] > dataframe["open"])
            & (dataframe["close"] > dataframe["prev_high"])
            & (dataframe["low"] >= dataframe["prev_low"])
        )

        # ── Медвежий PPR ─────────────────────────────────────────────────────────
        dataframe["ppr_short"] = (
            (dataframe["prev2_close"] > dataframe["prev2_open"])
            & (dataframe["prev_close"] > dataframe["prev_open"])
            & (dataframe["prev_high"] > dataframe["prev2_high"])
            & (dataframe["close"] < dataframe["open"])
            & (dataframe["close"] < dataframe["prev_low"])
            & (dataframe["high"] <= dataframe["prev_high"])
        )

        # Метки для графика
        dataframe["ppr_long_mark"] = np.where(dataframe["ppr_long"], 1, 0)
        dataframe["ppr_short_mark"] = np.where(dataframe["ppr_short"], 1, 0)

        # ── FreqAI — ПОСЛЕДНИМ ───────────────────────────────────────────────────
        dataframe = self.freqai.start(dataframe, metadata, self)

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА / ВЫХОДА
    # ──────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Вход: PPR паттерн + ML фильтр (P(TP hit) > threshold) + do_predict == 1.
        """
        # Проверяем наличие ML предсказаний
        has_ml = (
            "&-tp_long" in dataframe.columns
            and "&-tp_short" in dataframe.columns
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            thr = float(self.entry_threshold.value)
            dataframe.loc[
                dataframe["ppr_long"]
                & (dataframe["&-tp_long"] > thr)
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1

            dataframe.loc[
                dataframe["ppr_short"]
                & (dataframe["&-tp_short"] > thr)
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            # Без ML — как базовая PPR (для отладки)
            dataframe.loc[dataframe["ppr_long"], "enter_long"] = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe

    def populate_exit_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """Выход управляется через custom_stoploss (SL) и custom_exit (TP)."""
        dataframe["exit_long"] = 0
        dataframe["exit_short"] = 0
        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # ЛИМИТНЫЙ ОРДЕР ВХОДА (ретест pivot уровня)
    # ──────────────────────────────────────────────────────────────────────────

    def custom_entry_price(
        self,
        pair: str,
        trade: "Trade",
        current_time: datetime,
        proposed_rate: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> float:
        """
        Лимитный ордер на ретест:
          LONG:  high(n-1) — ретест хая pivot сверху
          SHORT: low(n-1)  — ретест лоу pivot снизу
        """
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return proposed_rate
        last = df.iloc[-1]
        return float(last["prev_high"]) if side == "long" else float(last["prev_low"])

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
        """Расчёт SL/TP и сохранение в trade_data."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return False

        last = df.iloc[-1]

        if side == "long":
            entry_limit = float(last["prev_high"])
            sl_price = float(last["prev_low"]) * (1.0 - self.SL_OFFSET)
            risk = entry_limit - sl_price
            tp_price = entry_limit + risk * self.rr_ratio.value
        else:
            entry_limit = float(last["prev_low"])
            sl_price = float(last["prev_high"]) * (1.0 + self.SL_OFFSET)
            risk = sl_price - entry_limit
            tp_price = entry_limit - risk * self.rr_ratio.value

        if risk <= 0:
            return False

        temp_key = f"{pair}_{side}_{current_time.timestamp()}"
        self.trade_data[temp_key] = {
            "entry_price": entry_limit,
            "sl_price": sl_price,
            "tp_price": tp_price,
            "risk": risk,
            "side": side,
            "entry_time": current_time,
        }
        logger.info(
            "[confirm_trade_entry] %s %s: entry=%.5f sl=%.5f tp=%.5f",
            pair,
            side,
            entry_limit,
            sl_price,
            tp_price,
        )
        return True

    # ──────────────────────────────────────────────────────────────────────────
    # ТАЙМАУТ ОРДЕРА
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
        """Снимаем ордер через 24h или если TP уже был достигнут без нас."""
        side = "long" if not trade.is_short else "short"

        if (current_time - trade.open_date_utc).total_seconds() > 86400:
            return True

        info = next(
            (
                d
                for k, d in self.trade_data.items()
                if isinstance(k, str) and k.startswith(f"{pair}_{side}_")
            ),
            None,
        )
        if info is None:
            return False

        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return False

        c = df.iloc[-1]
        tp = info.get("tp_price")
        if tp is None:
            return False

        if side == "long" and float(c["high"]) >= tp:
            return True
        if side == "short" and float(c["low"]) <= tp:
            return True

        return False

    # ──────────────────────────────────────────────────────────────────────────
    # ПЕРЕНОС ДАННЫХ ПОСЛЕ ИСПОЛНЕНИЯ ОРДЕРА
    # ──────────────────────────────────────────────────────────────────────────

    def order_filled(
        self,
        pair: str,
        trade: "Trade",
        order: Any,
        current_time: datetime,
        **kwargs,
    ) -> None:
        """Переносим данные из временного ключа в self.trade_data[trade.id]."""
        side = "long" if not trade.is_short else "short"
        for key, data in list(self.trade_data.items()):
            if isinstance(key, str) and key.startswith(f"{pair}_{side}_"):
                data["entry_time"] = trade.open_date_utc
                self.trade_data[trade.id] = data
                del self.trade_data[key]
                break

    # ──────────────────────────────────────────────────────────────────────────
    # НАТИВНЫЙ STOPLOSS
    # ──────────────────────────────────────────────────────────────────────────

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
        """Нативный стоп за pivot-свечу. Возвращает -0.10 если данные ещё не готовы."""
        info = self.trade_data.get(trade.id)
        if info is None:
            return self.stoploss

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

    # ──────────────────────────────────────────────────────────────────────────
    # TAKE PROFIT
    # ──────────────────────────────────────────────────────────────────────────

    def custom_exit(
        self,
        pair: str,
        trade: "Trade",
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> Optional[str]:
        """TP выход: tp_long / tp_short."""
        info = self.trade_data.get(trade.id)
        if info is None:
            return None

        # Пропускаем TP-проверку до закрытия сигнальной свечи
        if info.get("entry_time"):
            candle_sec = 4 * 3600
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

    # ──────────────────────────────────────────────────────────────────────────
    # ОЧИСТКА УСТАРЕВШИХ КЛЮЧЕЙ
    # ──────────────────────────────────────────────────────────────────────────

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        """Очистка временных ключей старше 30 часов."""
        keys_to_remove = [
            key
            for key in list(self.trade_data.keys())
            if isinstance(key, str) and "_" in key
            and (
                lambda ts: current_time.timestamp() - ts > 30 * 3600
            )(
                (
                    lambda parts: float(parts[-1]) if parts else 0.0
                )(key.split("_"))
            )
        ]
        for key in keys_to_remove:
            self.trade_data.pop(key, None)
