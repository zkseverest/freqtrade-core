"""
MSSFreqAI_v2 — High-Frequency ML Strategy (Path 1)

Методология:
    - Убраны все технические pre-filters (bear_compression, k_cross_down, DOW, hour)
    - ML обучается на ВСЕХ барах → 18,000+ образцов на окно (было ~50)
    - Вход: только ML z-score + volume (модель сама учится на паттернах)
    - Мультитаймфреймовые фичи: 5m + 1h (тренд на старшем TF)
    - Добавлены: ATR/close (нормир. волатильность), RSI slope (скорость)
    - Оба направления: long + short
    - Ожидаемое кол-во сделок: 200-600 в год (1-2 в день)

Эволюция:
    v1 → 90 сделок, -4.96%  (много правил, мало данных для ML)
    v2 → цель: 300+ сделок, ML как первичный сигнал
"""

from functools import reduce
from typing import Optional
import numpy as np
import pandas as pd
import talib.abstract as ta

from freqtrade.persistence import Trade
from freqtrade.strategy import DecimalParameter, IntParameter, IStrategy
from pandas import DataFrame
from datetime import datetime


class MSSFreqAI_v2(IStrategy):
    """
    High-Frequency FreqAI стратегия.
    ML — единственный источник сигналов. Технические фильтры минимальны.
    """

    # ─── Параметры ────────────────────────────────────────────────────────────
    timeframe = "5m"
    can_short = True

    # ROI: 2:1 reward:risk — берём 1% быстро, fallback 0.5% через 30 мин
    # При WR 54% и RR 2:1: E[trade] = 0.54×1% - 0.46×0.5% - 0.04% = +0.27%
    minimal_roi = {"0": 0.01, "30": 0.005}

    stoploss = -0.005   # 0.5% — жёсткий стоп, не даём лузерам висеть
    trailing_stop = False

    startup_candle_count = 300  # для периода 288 (1d на 5m)

    order_types = {
        "entry": "market",
        "exit": "market",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }
    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    use_exit_signal = True
    exit_profit_only = False
    process_only_new_candles = True

    # ─── Параметры для hyperopt ───────────────────────────────────────────────
    # z-score порог: насколько сильным должно быть ML предсказание
    entry_z_score = DecimalParameter(0.5, 3.0, default=1.0, decimals=1, space="buy", optimize=True)


    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Расширяется по indicator_periods_candles × timeframes × shifts.
        Включаем разнообразные технические индикаторы.
        """
        # Тренд
        dataframe["%-adx-period"]     = ta.ADX(dataframe, timeperiod=period)
        dataframe["%-plus_di-period"] = ta.PLUS_DI(dataframe, timeperiod=period)
        dataframe["%-minus_di-period"]= ta.MINUS_DI(dataframe, timeperiod=period)

        # Моментум
        dataframe["%-rsi-period"]     = ta.RSI(dataframe, timeperiod=period)
        dataframe["%-mfi-period"]     = ta.MFI(dataframe, timeperiod=period)
        dataframe["%-cci-period"]     = ta.CCI(dataframe, timeperiod=period)
        dataframe["%-roc-period"]     = ta.ROC(dataframe, timeperiod=period)

        # Скользящие средние
        dataframe["%-ema-period"]     = ta.EMA(dataframe, timeperiod=period)
        dataframe["%-sma-period"]     = ta.SMA(dataframe, timeperiod=period)

        # Волатильность
        bbands = ta.BBANDS(dataframe, timeperiod=period, nbdevup=2.0, nbdevdn=2.0)
        bb_upper = bbands["upperband"]
        bb_lower = bbands["lowerband"]
        bb_mid   = bbands["middleband"]
        dataframe["%-bb_width-period"]   = (bb_upper - bb_lower) / (bb_mid + 1e-9)
        dataframe["%-bb_position-period"]= (dataframe["close"] - bb_lower) / (bb_upper - bb_lower + 1e-9)

        # Нормированный ATR — ключевой индикатор волатильности
        atr = ta.ATR(dataframe, timeperiod=period)
        dataframe["%-atr_norm-period"] = atr / (dataframe["close"] + 1e-9)

        return dataframe

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Расширяется по timeframes × shifts (без indicator_periods_candles).
        Базовые ценовые фичи.
        """
        # % изменение цены (основной сигнал скорости)
        dataframe["%-pct-change"]    = dataframe["close"].pct_change()
        dataframe["%-pct-change-3"]  = dataframe["close"].pct_change(3)
        dataframe["%-pct-change-6"]  = dataframe["close"].pct_change(6)

        # Объём
        dataframe["%-raw_volume"]    = dataframe["volume"]
        dataframe["%-vol_to_ma20"]   = dataframe["volume"] / (
            dataframe["volume"].rolling(20).mean() + 1e-9
        )

        return dataframe

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Вызывается ПОСЛЕДНИМ, НЕ расширяется по timeframes/periods.
        Разовые фичи: время суток, структура свечи, объём-спайк.
        """
        # Время (нормировано 0-1)
        dataframe["%-hour_of_day"]  = dataframe["date"].dt.hour / 23
        dataframe["%-day_of_week"]  = dataframe["date"].dt.dayofweek / 6

        # Структура свечи
        dataframe["%-candle_body"]  = (dataframe["close"] - dataframe["open"]) / (dataframe["close"] + 1e-9)
        dataframe["%-hl_range"]     = (dataframe["high"] - dataframe["low"])   / (dataframe["close"] + 1e-9)

        # Скорость RSI (производная — насколько быстро RSI меняется)
        rsi14 = ta.RSI(dataframe, timeperiod=14)
        dataframe["%-rsi14_slope"]  = rsi14.diff(3) / 3  # avg изменение за 3 бара

        # Объём-спайк
        vol_ma  = dataframe["volume"].rolling(20).mean()
        vol_std = dataframe["volume"].rolling(20).std()
        dataframe["%-vol_zscore"]   = (dataframe["volume"] - vol_ma) / (vol_std + 1e-9)

        # Расстояние от EMA50 (нормировано)
        ema50 = ta.EMA(dataframe, timeperiod=50)
        dataframe["%-dist_ema50"]   = (dataframe["close"] - ema50) / (ema50 + 1e-9)

        # Расстояние от EMA200 (дневной тренд на 5m)
        ema200 = ta.EMA(dataframe, timeperiod=200)
        dataframe["%-dist_ema200"]  = (dataframe["close"] - ema200) / (ema200 + 1e-9)

        return dataframe

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Таргет: нормализованное среднее изменение цены через N свечей.
        Единый таргет &-s_close для LightGBMRegressor.
        Позитивное значение = рост, негативное = падение.
        """
        n = self.freqai_info["feature_parameters"]["label_period_candles"]
        dataframe["&-s_close"] = (
            dataframe["close"].shift(-n).rolling(n).mean()
            / dataframe["close"]
            - 1
        )
        return dataframe

    # ─── Индикаторы ───────────────────────────────────────────────────────────
    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """FreqAI запускается первым, затем вспомогательные индикаторы для выхода."""
        if dataframe.empty:
            return dataframe

        dataframe = self.freqai.start(dataframe, metadata, self)

        # Вспомогательные индикаторы (для custom_exit)
        dataframe["ema50"]      = ta.EMA(dataframe, timeperiod=50)
        dataframe["volume_ma"]  = dataframe["volume"].rolling(20).mean()

        return dataframe

    # ─── Вход ─────────────────────────────────────────────────────────────────
    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Вход ТОЛЬКО на основе ML предсказания.
        Технические фильтры убраны — модель обучена на всех барах
        и сама выучила время, тренд, волатильность через фичи.

        Единственные условия:
          1. do_predict == 1 (модель уверена)
          2. ML предсказание сильнее порога z-score
          3. Ненулевой объём (защита от аномальных баров)
        """
        z = self.entry_z_score.value

        # ── ЛОНГ: ML предсказывает рост ───────────────────────────────────────
        long_conditions = [
            dataframe["do_predict"] == 1,
            dataframe["&-s_close"] > (
                dataframe["&-s_close_mean"] + dataframe["&-s_close_std"] * z
            ),
            dataframe["volume"] > 0,
        ]
        dataframe.loc[
            reduce(lambda a, b: a & b, long_conditions),
            ["enter_long", "enter_tag"],
        ] = [1, "ml_long"]

        # ── ШОРТ: ML предсказывает падение ───────────────────────────────────
        short_conditions = [
            dataframe["do_predict"] == 1,
            dataframe["&-s_close"] < (
                dataframe["&-s_close_mean"] - dataframe["&-s_close_std"] * z
            ),
            dataframe["volume"] > 0,
        ]
        dataframe.loc[
            reduce(lambda a, b: a & b, short_conditions),
            ["enter_short", "enter_tag"],
        ] = [1, "ml_short"]

        return dataframe

    # ─── Выход ────────────────────────────────────────────────────────────────
    def populate_exit_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Выход через minimal_roi и trailing_stop.
        Дополнительный ML-выход: если модель развернулась против позиции.
        """
        z = self.entry_z_score.value

        # Выход из лонга если ML теперь предсказывает падение
        dataframe.loc[
            (dataframe["do_predict"] == 1)
            & (dataframe["&-s_close"] < (
                dataframe["&-s_close_mean"] - dataframe["&-s_close_std"] * z
            )),
            ["exit_long", "exit_tag"],
        ] = [1, "ml_reversal"]

        # Выход из шорта если ML теперь предсказывает рост
        dataframe.loc[
            (dataframe["do_predict"] == 1)
            & (dataframe["&-s_close"] > (
                dataframe["&-s_close_mean"] + dataframe["&-s_close_std"] * z
            )),
            ["exit_short", "exit_tag"],
        ] = [1, "ml_reversal"]

        return dataframe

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
        Временной стоп 2 часа.
        Trailing stop управляется через конфиг стратегии.
        """
        trade_duration_min = (current_time - trade.open_date_utc).total_seconds() / 60
        if trade_duration_min >= 45:
            return "time_stop_45"
        return None
