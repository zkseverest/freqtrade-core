# pragma pylint: disable=missing-docstring, invalid-name

"""
FreqAITrendStrategy — обучающий пример правильной FreqAI-стратегии

КЛЮЧЕВЫЕ ПРИНЦИПЫ (для изучения):
1. Таймфрейм 1h: 24 sample/день → 2160 за 90 дней → ratio ~16:1 (норма!)
2. XGBoostRegressor: предсказывает % изменение цены за 8 часов вперёд
3. Вход: ML-прогноз + EMA200 (тренд-фильтр) + объёмный фильтр
4. Без PPR-паттерна: стратегия зависит только от ML
5. Фичи: expand_all (умножаются) + expand_basic (разово) + standard (время)

СТРУКТУРА ФИЧЕЙ (подсчёт):
  expand_all: 7 фичей × 2 периода × 2 ТФ × (1+1) shift = 56
  expand_basic: 8 фичей × 2 ТФ × (1+1) shift = 32
  standard: 2 (час, день недели)
  Итого: ~90 фичей → ratio 2160/90 = 24:1 ✓

ТАРГЕТ: &s-price_change = (close[+8] - close) / close
  Горизонт: 8 свечей × 1h = 8 часов вперёд

v1: базовая реализация, XGBoost, EMA200 + объём
"""

from typing import Optional, Dict, Any
from freqtrade.strategy import IStrategy, DecimalParameter
from freqtrade.persistence import Trade
from pandas import DataFrame
from datetime import datetime
import numpy as np
import pandas as pd
import talib.abstract as ta
import logging

logger = logging.getLogger(__name__)


class FreqAITrendStrategy(IStrategy):
    """
    FreqAI v1: XGBoostRegressor на 1h, горизонт предсказания 8h.
    Наследуется от IStrategy (НЕ IFreqaiStrategy!).
    """

    # ===== БАЗОВЫЕ НАСТРОЙКИ =====
    timeframe = "1h"
    process_only_new_candles = True
    startup_candle_count = 210  # EMA200 + запас

    can_short = True
    position_adjustment_enable = False

    # Фиксированный стоп — без custom_stoploss (нестабилен)
    stoploss = -0.04  # 4% стоп
    trailing_stop = False
    use_custom_stoploss = False

    # ROI: 6% сразу, 3% через 4h, 0% через 12h (фиксируем хотя бы что-то)
    minimal_roi = {
        "0": 0.06,
        "240": 0.03,
        "720": 0.01,
        "1440": 0
    }

    # ===== ПАРАМЕТРЫ ДЛЯ ОПТИМИЗАЦИИ =====
    ml_threshold = DecimalParameter(0.005, 0.025, default=0.01, space="buy", optimize=True)
    volume_threshold = DecimalParameter(1.0, 2.0, default=1.2, space="buy", optimize=True)

    # ================================================================
    #  FEATURE ENGINEERING — EXPAND ALL
    #  Умножается на: period × include_timeframes × shifted_candles
    # ================================================================

    def feature_engineering_expand_all(
        self,
        dataframe: pd.DataFrame,
        period: int,
        metadata: dict,
        **kwargs
    ) -> pd.DataFrame:
        """
        Фичи, которые FreqAI автоматически умножает на все комбинации.
        period передаётся из indicator_periods_candles.

        Каждая строка здесь → N колонок в модели.
        Пример при periods=[14,28], timeframes=["1h","4h"], shifted=1:
        1 фича → 2×2×2 = 8 колонок в модели.
        """
        # --- Моментум ---
        dataframe["%-rsi-period"] = ta.RSI(dataframe, timeperiod=period)
        dataframe["%-adx-period"] = ta.ADX(dataframe, timeperiod=period)
        dataframe["%-roc-period"] = ta.ROC(dataframe, timeperiod=period)

        # --- Тренд: позиция цены относительно EMA ---
        ema = pd.Series(
            ta.EMA(dataframe["close"], timeperiod=period), index=dataframe.index
        )
        # Нормализуем: 0 = на EMA, +0.1 = на 10% выше EMA
        dataframe["%-close_ema_ratio-period"] = (
            (dataframe["close"] / (ema + 1e-9)) - 1.0
        ).fillna(0).clip(-0.5, 0.5)

        # --- Волатильность: BB ---
        sma = pd.Series(
            ta.SMA(dataframe["close"], timeperiod=period), index=dataframe.index
        )
        std = pd.Series(
            ta.STDDEV(dataframe["close"], timeperiod=period), index=dataframe.index
        )
        bb_upper = sma + std * 2.0
        bb_lower = sma - std * 2.0

        # Ширина BB нормализована к цене (мера волатильности)
        dataframe["%-bb_width-period"] = (
            (bb_upper - bb_lower) / (sma + 1e-9)
        ).fillna(0).clip(0, 0.5)

        # Позиция цены в BB: -1 = нижняя граница, +1 = верхняя граница
        dataframe["%-bb_pctb-period"] = (
            (dataframe["close"] - bb_lower) / (bb_upper - bb_lower + 1e-9) * 2.0 - 1.0
        ).fillna(0).clip(-1.5, 1.5)

        # --- Объём: относительный (нормализован к среднему) ---
        vol_mean = dataframe["volume"].rolling(period).mean().replace(0, np.nan)
        dataframe["%-rel_volume-period"] = (
            dataframe["volume"] / vol_mean
        ).fillna(1.0).clip(0, 10)

        return dataframe

    # ================================================================
    #  FEATURE ENGINEERING — EXPAND BASIC
    #  Умножается на: include_timeframes × shifted_candles (НЕ на period)
    # ================================================================

    def feature_engineering_expand_basic(
        self,
        dataframe: pd.DataFrame,
        metadata: dict,  # ОБЯЗАТЕЛЕН — без него FreqAI молча игнорирует метод!
        **kwargs
    ) -> pd.DataFrame:
        """
        Фичи, которые не зависят от period, но копируются по таймфреймам.
        Вычисляются один раз за период, не по каждому period.
        """
        candle_range = dataframe["high"] - dataframe["low"] + 1e-9
        body = abs(dataframe["close"] - dataframe["open"])

        # --- Структура свечи (нормализована к диапазону) ---
        dataframe["%-body_ratio"] = (body / candle_range).clip(0, 1)
        dataframe["%-upper_wick"] = (
            (dataframe["high"] - dataframe[["open", "close"]].max(axis=1)) / candle_range
        ).clip(0, 1)
        dataframe["%-lower_wick"] = (
            (dataframe[["open", "close"]].min(axis=1) - dataframe["low"]) / candle_range
        ).clip(0, 1)
        # Направление свечи: +1 бычья, -1 медвежья, 0 нейтральная
        dataframe["%-direction"] = np.where(
            dataframe["close"] > dataframe["open"], 1.0,
            np.where(dataframe["close"] < dataframe["open"], -1.0, 0.0)
        )

        # --- MACD histogram (нормализован на ATR) ---
        atr = pd.Series(
            ta.ATR(dataframe, timeperiod=14), index=dataframe.index
        ).fillna(0)
        _, _, hist_raw = ta.MACD(
            dataframe["close"], fastperiod=12, slowperiod=26, signalperiod=9
        )
        hist = pd.Series(hist_raw, index=dataframe.index).fillna(0)
        dataframe["%-macd_hist_norm"] = (hist / (atr + 1e-9)).fillna(0).clip(-5, 5)

        # --- ATR к цене (мера волатильности рынка) ---
        dataframe["%-atr_ratio"] = (atr / (dataframe["close"] + 1e-9)).fillna(0)

        # --- Stochastic (ручной расчёт во избежание проблем с talib tuple) ---
        # ta.STOCH(dataframe) возвращает DataFrame → unpacking даёт имена колонок!
        high14 = dataframe["high"].rolling(14).max()
        low14 = dataframe["low"].rolling(14).min()
        stoch_k = (dataframe["close"] - low14) / (high14 - low14 + 1e-9)
        # Сглаживаем 3-периодным MA и нормализуем к [-1..1]
        dataframe["%-stoch"] = (
            stoch_k.rolling(3).mean().fillna(0.5) * 2.0 - 1.0
        ).clip(-1, 1)

        # --- Чистое изменение close за 1 свечу ---
        dataframe["%-close_change"] = (
            dataframe["close"].pct_change(1).fillna(0).clip(-0.1, 0.1)
        )

        return dataframe

    # ================================================================
    #  FEATURE ENGINEERING — STANDARD
    #  НЕ умножается — только для "глобальных" фичей
    # ================================================================

    def feature_engineering_standard(
        self,
        dataframe: pd.DataFrame,
        metadata: dict,
        **kwargs
    ) -> pd.DataFrame:
        """
        Фичи без умножения — только временные паттерны.
        Нормализованы к [0..1] для совместимости с ML.
        """
        # Час дня: 0..23 → 0..1 (рыночная сессия)
        dataframe["%-hour"] = dataframe["date"].dt.hour / 23.0
        # День недели: 0(пн)..6(вс) → 0..1
        dataframe["%-day_of_week"] = dataframe["date"].dt.dayofweek / 6.0

        return dataframe

    # ================================================================
    #  TARGETS — цели для обучения
    # ================================================================

    def set_freqai_targets(
        self,
        dataframe: pd.DataFrame,
        **kwargs
    ) -> pd.DataFrame:
        """
        Регрессионный таргет: % изменение цены через label_period_candles.
        На 1h × 8 candles = 8 часов вперёд.

        Диапазон значений: обычно [-0.05, +0.05] для BTC на 8h.
        Модель обучается предсказывать это значение.
        """
        label_period: int = self.freqai_info["feature_parameters"]["label_period_candles"]
        future_close = dataframe["close"].shift(-label_period)
        dataframe["&s-price_change"] = (
            (future_close - dataframe["close"]) / dataframe["close"]
        )
        return dataframe

    # ================================================================
    #  ИНДИКАТОРЫ
    # ================================================================

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """EMA200 для долгосрочного тренда + FreqAI ПОСЛЕДНИМ."""
        if dataframe.empty:
            return dataframe

        # EMA200 — определяем режим рынка (бычий / медвежий)
        dataframe["ema200"] = pd.Series(
            ta.EMA(dataframe, timeperiod=200), index=dataframe.index
        )

        # FreqAI — ОБЯЗАТЕЛЬНО ПОСЛЕДНИМ в populate_indicators!
        dataframe = self.freqai.start(dataframe, metadata, self)

        # DEBUG: что предсказывает модель
        if "&s-price_change" in dataframe.columns and "do_predict" in dataframe.columns:
            valid = dataframe.loc[dataframe["do_predict"] == 1, "&s-price_change"]
            if len(valid) > 0:
                logger.info(
                    f"[FreqAI] {metadata['pair']} prediction stats: "
                    f"n={len(valid)}, mean={valid.mean():.4f}, "
                    f"bullish={int((valid > 0.01).sum())}, "
                    f"bearish={int((valid < -0.01).sum())}, "
                    f"neutral={int((valid.abs() < 0.01).sum())}"
                )

        return dataframe

    # ================================================================
    #  ВХОД
    # ================================================================

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Лонг: бычий тренд (EMA200) + объём + ML прогнозирует рост.
        Шорт: медвежий тренд (EMA200) + объём + ML прогнозирует падение.
        """
        has_ml = (
            "do_predict" in dataframe.columns and
            "&s-price_change" in dataframe.columns
        )

        # Трендовые режимы рынка
        bull_trend = dataframe["close"] > dataframe["ema200"]
        bear_trend = dataframe["close"] < dataframe["ema200"]

        # Объёмный фильтр: торгуем только при повышенном объёме
        vol_mean = dataframe["volume"].rolling(20).mean()
        high_volume = dataframe["volume"] > (vol_mean * self.volume_threshold.value)

        # Базовые условия входа
        long_cond = bull_trend & high_volume
        short_cond = bear_trend & high_volume

        # ML-подтверждение
        if has_ml:
            ml_valid = dataframe["do_predict"] == 1
            threshold = self.ml_threshold.value
            long_cond = long_cond & ml_valid & (dataframe["&s-price_change"] > threshold)
            short_cond = short_cond & ml_valid & (dataframe["&s-price_change"] < -threshold)

        dataframe.loc[long_cond, "enter_long"] = 1
        dataframe.loc[short_cond, "enter_short"] = 1

        # Защита от одновременных сигналов (не должно быть, но перестраховка)
        conflict = (dataframe["enter_long"] == 1) & (dataframe["enter_short"] == 1)
        if conflict.any():
            dataframe.loc[conflict, ["enter_long", "enter_short"]] = 0
            logger.warning(f"[FreqAI] Conflicting signals detected: {conflict.sum()}")

        return dataframe

    # ================================================================
    #  ВЫХОД
    # ================================================================

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Выход управляется minimal_roi и stoploss."""
        return dataframe
