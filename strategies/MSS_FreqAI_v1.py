# pragma pylint: disable=missing-docstring, invalid-name, pointless-string-statement
# flake8: noqa: F401

"""
MSS_FreqAI_v1 — гибридная стратегия FreqAI + стохастик

Базовая стратегия: MomentumSqueezeScalp_v1_4 (StochasticScalpStrategy_v1_4)
Таймфрейм: 5m, BTC/USDT:USDT futures, лонг+шорт

Концепция:
  Оригинальная стратегия убыточна. Добавляем ML-фильтр:
  FreqAI предсказывает будущее движение цены (регрессор &-s_close).
  Вход только когда ML-сигнал достаточно сильный (z-score) + сигнал стохастика.

Метод:
  - Таргет: rolling mean через 12 свечей (= 60 мин = time stop оригинала)
  - Вход лонг: prediction > mean + std*roi_z_score + bull compression + k_cross_up
  - Вход шорт: prediction < mean - std*roi_z_score + bear compression + k_cross_down
  - z-score порог: 1.25 (рекомендуемый старт, DecimalParameter для hyperopt)

Итерация v1:
  - Модель: LightGBMRegressor (быстрый, хорош для первого запуска)
  - Фичи: RSI/MFI/ADX/EMA/SMA/BB + стохастик + объём + структура свечи + время
  - Обучение на: BTC + ETH + SOL + BNB + LINK (5 инструментов = 5x данных)
  - train_period_days: 21 (6048 свечей 5m ≥ 1000 ✅)
"""

import logging
import numpy as np
from datetime import datetime
from functools import reduce
from typing import Optional

import pandas as pd
import talib.abstract as ta
from freqtrade.strategy import IStrategy, DecimalParameter
from freqtrade.persistence import Trade
from pandas import DataFrame


logger = logging.getLogger(__name__)


class MSSFreqAI_v1(IStrategy):
    """
    Гибридная стратегия: FreqAI регрессор + стохастик сжатие.

    Версия v1:
      - LightGBMRegressor, таргет rolling mean 12 свечей
      - z-score фильтр входа (порог 1.25, оптимизируемый)
      - Оригинальный сигнал стохастика как дополнительное условие
      - EMA50 фильтр тренда + объём фильтр
      - SL за экстремумом + time stop 60 мин (оригинальный custom_exit)
    """

    # ─── Основные параметры ───────────────────────────────────────────────────
    timeframe = "5m"
    can_short = True  # v5: только шорт — тест на медвежьем рынке Feb25-Jan26

    # ROI: ловим движения 0.5%+ (скальп на 5м, среднее движение 0.1-0.3%)
    minimal_roi = {"0": 0.03, "20": 0.015, "40": 0.005}

    stoploss = -0.05
    trailing_stop = False

    order_types = {
        "entry": "market",
        "exit": "market",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }
    order_time_in_force = {
        "entry": "GTC",
        "exit": "GTC",
    }

    # startup_candle_count: период 288 (1д) + запас = 300; FreqAI увеличит автоматически
    startup_candle_count: int = 300

    process_only_new_candles = True

    # ─── Hyperopt параметры ───────────────────────────────────────────────────
    # Порог z-score: насколько сильным должен быть ML-сигнал
    # 0.5 = много входов, слабая фильтрация; 2.0 = редкие, только сильные
    roi_z_score = DecimalParameter(0.5, 2.5, default=0.5, decimals=2, space="buy", optimize=True)

    # ─── FreqAI Feature Engineering ───────────────────────────────────────────

    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Фичи расширяются по indicator_periods_candles × include_timeframes × shifts × corr_pairs.
        Оставлены только значимые индикаторы (по feature importance из 76 моделей).
        Удалены: SMA, ROC, CCI, relative_volume, close_to_bb_lower (важность < 1%)
        """
        # ADX — ключевой (35% суммарной важности)
        dataframe["%-adx-period"] = ta.ADX(dataframe, timeperiod=period)

        # RSI и MFI — умеренно важны (1.9% и 1.5%)
        dataframe["%-rsi-period"] = ta.RSI(dataframe, timeperiod=period)
        dataframe["%-mfi-period"] = ta.MFI(dataframe, timeperiod=period)

        # EMA — используется для тренда
        dataframe["%-ema-period"] = ta.EMA(dataframe, timeperiod=period)

        # BB ширина — мера волатильности (8.6% суммарно)
        bbands = ta.BBANDS(dataframe, timeperiod=period, nbdevup=2.0, nbdevdn=2.0)
        bb_upper = bbands["upperband"]
        bb_lower = bbands["lowerband"]
        bb_mid   = bbands["middleband"]
        dataframe["%-bb_width-period"] = (bb_upper - bb_lower) / (bb_mid + 1e-9)

        return dataframe

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Фичи расширяются по timeframes × shifts × corr_pairs (без indicator_periods).
        raw_price УДАЛЁН — абсолютная цена вызывает overfit (модель запоминает ценовые уровни).
        """
        dataframe["%-pct-change"] = dataframe["close"].pct_change()
        dataframe["%-raw_volume"] = dataframe["volume"]
        return dataframe

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Разовые фичи — не расширяются автоматически.
        ВАЖНО: только pandas/numpy — talib здесь ненадёжен (проблемы с индексами).
        """
        # ─── Временные паттерны ──────────────────────────────────────────────
        dataframe["%-day_of_week"] = dataframe["date"].dt.dayofweek / 6.0
        dataframe["%-hour_of_day"] = dataframe["date"].dt.hour / 23.0

        # ─── Стохастик через pandas rolling (без talib) ──────────────────────
        n_k = 7
        high_n = dataframe["high"].rolling(n_k).max()
        low_n  = dataframe["low"].rolling(n_k).min()
        fastk  = 100.0 * (dataframe["close"] - low_n) / (high_n - low_n + 1e-9)
        slowk  = fastk.rolling(3).mean()
        slowd  = slowk.rolling(10).mean()
        dataframe["%-stoch_k"]      = slowk / 100.0
        dataframe["%-stoch_d"]      = slowd / 100.0
        dataframe["%-stoch_kd_diff"] = (slowk - slowd) / 100.0

        # ─── EMA50 через pandas ewm ───────────────────────────────────────────
        ema50 = dataframe["close"].ewm(span=50, adjust=False).mean()
        dataframe["%-close_to_ema50"] = dataframe["close"] / (ema50 + 1e-9) - 1.0

        # ─── Объём ────────────────────────────────────────────────────────────
        vol_ma  = dataframe["volume"].rolling(20).mean()
        vol_std = dataframe["volume"].rolling(20).std()
        dataframe["%-vol_to_ma20"] = dataframe["volume"] / (vol_ma + 1e-9)
        # Спайк объёма: z-score (>2 = аномальный спайк, пробой/ликвидация)
        dataframe["%-vol_zscore"]  = (dataframe["volume"] - vol_ma) / (vol_std + 1e-9)

        # ─── ATR через pandas (True Range → rolling mean) ─────────────────────
        hl  = dataframe["high"] - dataframe["low"]
        hcp = abs(dataframe["high"] - dataframe["close"].shift(1))
        lcp = abs(dataframe["low"]  - dataframe["close"].shift(1))
        tr  = pd.concat([hl, hcp, lcp], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        atr = atr.where(atr > 0, 1e-9).fillna(1e-9)

        # Структура свечи: candle_body/range/wick_norm — удалены (0.0% важности)

        return dataframe

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Множественные таргеты на разных горизонтах — probability landscape.
        Каждый таргет = отдельная модель, предсказывает средний return за N свечей.

        Горизонты (5m свечи):
          &-s_close_6  =  6 свечей = 30 мин
          &-s_close_12 = 12 свечей = 60 мин  (основной, соответствует time_stop)
          &-s_close_24 = 24 свечи  = 2 ч
          &-s_close_48 = 48 свечей = 4 ч

        Вход: требуем что оба ближних горизонта (30m + 1h) предсказывают падение.
        """
        for n in [6, 12, 24, 48]:
            dataframe[f"&-s_close_{n}"] = (
                dataframe["close"].shift(-n).rolling(n).mean()
                / dataframe["close"]
                - 1
            )
        return dataframe

    # ─── Индикаторы ───────────────────────────────────────────────────────────
    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Порядок ВАЖЕН:
        1. freqai.start() — ПЕРВЫМ (запускает feature_engineering_* и обучение)
        2. ТА-индикаторы для сигналов входа — ПОСЛЕ
        """
        if dataframe.empty:
            return dataframe

        # ─── 1. FreqAI (ПЕРВЫМ) ──────────────────────────────────────────────
        dataframe = self.freqai.start(dataframe, metadata, self)

        # ─── 2. Фильтр тренда: EMA-50 ────────────────────────────────────────
        dataframe["ema50"] = ta.EMA(dataframe, timeperiod=50)

        # ─── 3. Фильтр объёма ────────────────────────────────────────────────
        dataframe["volume_ma"] = dataframe["volume"].rolling(20).mean()

        # ─── 4. Стохастик для торговых сигналов ─────────────────────────────
        stoch = ta.STOCH(
            dataframe,
            fastk_period=7,
            slowk_period=3,
            slowk_matype=0,
            slowd_period=10,
            slowd_matype=0,
        )
        dataframe["k"] = stoch["slowk"]
        dataframe["d"] = stoch["slowd"]

        # Направление линий
        dataframe["k_rising"]  = dataframe["k"] > dataframe["k"].shift(1)
        dataframe["d_rising"]  = dataframe["d"] > dataframe["d"].shift(1)
        dataframe["k_falling"] = dataframe["k"] < dataframe["k"].shift(1)
        dataframe["d_falling"] = dataframe["d"] < dataframe["d"].shift(1)

        # Пересечения
        dataframe["k_cross_up"] = (
            (dataframe["k"] > dataframe["d"]) &
            (dataframe["k"].shift(1) <= dataframe["d"].shift(1))
        )
        dataframe["k_cross_down"] = (
            (dataframe["k"] < dataframe["d"]) &
            (dataframe["k"].shift(1) >= dataframe["d"].shift(1))
        )

        # Бычье сжатие (2 или 3 свечи)
        dataframe["bull_compression"] = (
            (
                dataframe["k_cross_down"].shift(2) &
                dataframe["d_rising"].shift(2) &
                dataframe["d_rising"].shift(1)
            ) |
            (
                dataframe["k_cross_down"].shift(3) &
                dataframe["d_rising"].shift(3) &
                dataframe["d_rising"].shift(2) &
                dataframe["d_rising"].shift(1)
            )
        )

        # Медвежье сжатие (2 или 3 свечи)
        dataframe["bear_compression"] = (
            (
                dataframe["k_cross_up"].shift(2) &
                dataframe["d_falling"].shift(2) &
                dataframe["d_falling"].shift(1)
            ) |
            (
                dataframe["k_cross_up"].shift(3) &
                dataframe["d_falling"].shift(3) &
                dataframe["d_falling"].shift(2) &
                dataframe["d_falling"].shift(1)
            )
        )

        return dataframe

    # ─── Сигналы входа ────────────────────────────────────────────────────────
    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Вход только при одновременном выполнении:
          1. ML предсказание достаточно сильное (z-score выше порога)
          2. do_predict == 1 (модель уверена в предсказании)
          3. Оригинальный сигнал стохастика (сжатие + пересечение + направление)
          4. EMA50 фильтр тренда
          5. Объём выше среднего

        Z-score: |prediction - mean| / std > roi_z_score
        """
        z = self.roi_z_score.value

        # ─── ЛОНГ отключён (v5: только шорт) ────────────────────────────────

        # ─── ШОРТ ─────────────────────────────────────────────────────────────
        # Зеркально лонгу: медвежье сжатие + k_cross_down + ML предсказывает падение
        # EMA50 фильтр обратный: цена ниже EMA или не выше на 3%
        # Фильтр дня недели: исключаем Пн(0) и Вс(6) — худшие дни
        # Фильтр часа (UTC): блокируем 00, 06, 13, 17, 19, 23
        #   00 UTC: WR 14%, -2.6%  |  06 UTC: WR 25%, -1.3% (8 сделок)
        #   13 UTC: WR 17%, -4.2%  |  17 UTC: WR  0%, -1.9%
        #   19 UTC: WR 14%, -2.8%  |  23 UTC: WR  0%, -1.2%
        ALLOWED_HOURS = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 14, 15, 16, 18, 20, 21, 22]
        short_conditions = [
            dataframe["do_predict"] == 1,
            # 30min горизонт: предсказывает падение
            dataframe["&-s_close_6"] < (
                dataframe["&-s_close_6_mean"] - dataframe["&-s_close_6_std"] * z
            ),
            # 1h горизонт: подтверждает падение
            dataframe["&-s_close_12"] < (
                dataframe["&-s_close_12_mean"] - dataframe["&-s_close_12_std"] * z
            ),
            dataframe["close"] < dataframe["ema50"] * 1.03,
            dataframe["volume"] >= dataframe["volume_ma"],
            dataframe["bear_compression"],
            dataframe["k_cross_down"],
            dataframe["date"].dt.dayofweek.isin([1, 2, 3, 4, 5]),
            dataframe["date"].dt.hour.isin(ALLOWED_HOURS),
        ]

        dataframe.loc[
            reduce(lambda a, b: a & b, short_conditions),
            ["enter_short", "enter_tag"],
        ] = [1, "ml_stoch_short"]

        return dataframe

    # ─── Сигналы выхода ───────────────────────────────────────────────────────
    def populate_exit_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Выход управляется через minimal_roi и custom_exit.
        populate_exit_trend не используется для сохранения чистоты ML-меток.
        """
        return dataframe

    # ─── Кастомный выход (SL за экстремумом + временной стоп) ───────────────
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
        Идентичен оригиналу MomentumSqueezeScalp_v1_4:
          1. Стоп-лосс за экстремумом сигнальной свечи (±0.1%)
          2. Временной стоп: 60 минут
        """
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)

        if dataframe.empty:
            return None

        signal_candles = dataframe[dataframe["date"] < trade.open_date_utc]
        if signal_candles.empty:
            return None

        entry_candle = signal_candles.iloc[-1]

        # ─── 1. Стоп-лосс за экстремумом ─────────────────────────────────────
        if trade.is_short:
            stop_price = entry_candle["high"] * 1.001
            if current_rate >= stop_price:
                return "stoch_stop_loss"
        else:
            stop_price = entry_candle["low"] * 0.999
            if current_rate <= stop_price:
                return "stoch_stop_loss"

        # ─── 2. Временной стоп: 120 минут ────────────────────────────────────
        trade_duration_min = (current_time - trade.open_date_utc).total_seconds() / 60
        if trade_duration_min >= 120:
            return "time_stop120"

        return None
