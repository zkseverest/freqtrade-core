# pragma pylint: disable=missing-docstring, invalid-name

"""
FreqAIHybridV1 — Гибридная стратегия: RSI/TEMA сигналы + XGBoostClassifier

Архитектура (по образцу FreqaiExampleHybridStrategy из официальных шаблонов):
- Технический сигнал: RSI crossover (перекупленность/перепроданность) + TEMA тренд
- ML-слой: XGBoostClassifier предсказывает "up" / "down" за label_period_candles
- Вход: технический сигнал + ML подтверждение (оба должны совпадать)
- Выход: технический сигнал (RSI + TEMA, без ML)

Ключевые отличия от FreqAITrendStrategy (регрессор):
1. Классификатор вместо регрессора — бинарное "up/down" надёжнее точного %
2. freqai.start() — ПЕРВЫМ в populate_indicators, затем TA
3. RSI/TEMA как генераторы сигналов, ML — как фильтр
4. TA-выходы: RSI перекупленность → выход лонга (не ждём стоплос)
5. class_names = ["down", "up"] — обязательно для классификатора

Логика входа:
  Long:  RSI выходит из зоны перепроданности (crossover) + TEMA ниже BB mid + TEMA растёт + ML "up"
  Short: RSI выходит из зоны перекупленности (crossover) + TEMA выше BB mid + TEMA падает + ML "down"

Логика выхода:
  Выход лонга:  RSI crossover в зону перекупленности + TEMA падает
  Выход шорта: RSI crossover в зону перепроданности + TEMA растёт

v1: базовая реализация, 1h, XGBoostClassifier, EMA200 убрана (чистый ML)
"""

from functools import reduce

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame
from technical import qtpylib

from freqtrade.strategy import IStrategy, IntParameter


import logging

logger = logging.getLogger(__name__)


class FreqAIHybridV1(IStrategy):
    """
    Гибрид RSI/TEMA + XGBoostClassifier.
    Наследуется от IStrategy (НЕ IFreqaiStrategy!).
    """

    # ===== БАЗОВЫЕ НАСТРОЙКИ =====
    timeframe = "1h"
    process_only_new_candles = True
    startup_candle_count = 40  # TEMA9 + BB20 + RSI14, с запасом

    can_short = True

    stoploss = -0.04
    trailing_stop = False
    use_custom_stoploss = False

    # ROI: 4% сразу, 2% через 30m, 1% через 1h — активные выходы через сигналы
    minimal_roi = {
        "0": 0.04,
        "30": 0.02,
        "60": 0.01,
        "120": 0
    }

    use_exit_signal = True

    # ===== ПАРАМЕТРЫ (hyperopt) =====
    # Порог RSI для входа в лонг (выход из перепроданности)
    buy_rsi = IntParameter(low=20, high=45, default=30, space="buy", optimize=True, load=True)
    # Порог RSI для выхода из лонга (перекупленность)
    sell_rsi = IntParameter(low=55, high=80, default=70, space="sell", optimize=True, load=True)
    # Порог RSI для входа в шорт (выход из перекупленности)
    short_rsi = IntParameter(low=55, high=80, default=70, space="sell", optimize=True, load=True)
    # Порог RSI для выхода из шорта (перепроданность)
    exit_short_rsi = IntParameter(low=20, high=45, default=30, space="buy", optimize=True, load=True)

    # ================================================================
    #  FEATURE ENGINEERING — EXPAND ALL
    #  Умножается на: periods × timeframes × (shifted_candles+1)
    #  При periods=[14,28], tf=["1h","4h"], shift=1:
    #  1 фича → 2×2×2 = 8 колонок в модели
    # ================================================================

    def feature_engineering_expand_all(
        self,
        dataframe: pd.DataFrame,
        period: int,
        metadata: dict,
        **kwargs
    ) -> pd.DataFrame:
        """
        Технические индикаторы, автоматически расширяемые по всем комбинациям.
        Все с префиксом %-.
        """
        # --- Моментум ---
        dataframe["%-rsi-period"] = ta.RSI(dataframe, timeperiod=period)
        dataframe["%-mfi-period"] = ta.MFI(dataframe, timeperiod=period)
        dataframe["%-adx-period"] = ta.ADX(dataframe, timeperiod=period)
        dataframe["%-roc-period"] = ta.ROC(dataframe, timeperiod=period)

        # --- Позиция цены относительно EMA ---
        ema = pd.Series(
            ta.EMA(dataframe["close"], timeperiod=period), index=dataframe.index
        )
        dataframe["%-close_ema_ratio-period"] = (
            (dataframe["close"] / (ema + 1e-9)) - 1.0
        ).fillna(0).clip(-0.5, 0.5)

        # --- Bollinger Bands ---
        sma = pd.Series(
            ta.SMA(dataframe["close"], timeperiod=period), index=dataframe.index
        )
        std = pd.Series(
            ta.STDDEV(dataframe["close"], timeperiod=period), index=dataframe.index
        )
        bb_upper = sma + std * 2.0
        bb_lower = sma - std * 2.0

        dataframe["%-bb_width-period"] = (
            (bb_upper - bb_lower) / (sma + 1e-9)
        ).fillna(0).clip(0, 0.5)

        dataframe["%-bb_pctb-period"] = (
            (dataframe["close"] - bb_lower) / (bb_upper - bb_lower + 1e-9) * 2.0 - 1.0
        ).fillna(0).clip(-1.5, 1.5)

        # --- Относительный объём ---
        vol_mean = dataframe["volume"].rolling(period).mean().replace(0, np.nan)
        dataframe["%-rel_volume-period"] = (
            dataframe["volume"] / vol_mean
        ).fillna(1.0).clip(0, 10)

        return dataframe

    # ================================================================
    #  FEATURE ENGINEERING — EXPAND BASIC
    #  Умножается на: timeframes × (shifted_candles+1), НЕ на periods
    # ================================================================

    def feature_engineering_expand_basic(
        self,
        dataframe: pd.DataFrame,
        metadata: dict,  # ОБЯЗАТЕЛЕН — без него FreqAI молча игнорирует метод!
        **kwargs
    ) -> pd.DataFrame:
        """
        Структура свечи и производные индикаторы.
        """
        candle_range = dataframe["high"] - dataframe["low"] + 1e-9
        body = abs(dataframe["close"] - dataframe["open"])

        # --- Структура свечи ---
        dataframe["%-body_ratio"] = (body / candle_range).clip(0, 1)
        dataframe["%-upper_wick"] = (
            (dataframe["high"] - dataframe[["open", "close"]].max(axis=1)) / candle_range
        ).clip(0, 1)
        dataframe["%-lower_wick"] = (
            (dataframe[["open", "close"]].min(axis=1) - dataframe["low"]) / candle_range
        ).clip(0, 1)
        dataframe["%-direction"] = np.where(
            dataframe["close"] > dataframe["open"], 1.0,
            np.where(dataframe["close"] < dataframe["open"], -1.0, 0.0)
        )

        # --- MACD нормализованный ---
        atr = pd.Series(
            ta.ATR(dataframe, timeperiod=14), index=dataframe.index
        ).fillna(0)
        _, _, hist_raw = ta.MACD(
            dataframe["close"], fastperiod=12, slowperiod=26, signalperiod=9
        )
        hist = pd.Series(hist_raw, index=dataframe.index).fillna(0)
        dataframe["%-macd_hist_norm"] = (hist / (atr + 1e-9)).fillna(0).clip(-5, 5)

        # --- ATR к цене ---
        dataframe["%-atr_ratio"] = (atr / (dataframe["close"] + 1e-9)).fillna(0)

        # --- Stochastic вручную (ta.STOCH(dataframe) → DataFrame, НЕ tuple!) ---
        high14 = dataframe["high"].rolling(14).max()
        low14 = dataframe["low"].rolling(14).min()
        stoch_k = (dataframe["close"] - low14) / (high14 - low14 + 1e-9)
        dataframe["%-stoch"] = (
            stoch_k.rolling(3).mean().fillna(0.5) * 2.0 - 1.0
        ).clip(-1, 1)

        # --- Процентное изменение ---
        dataframe["%-pct_change"] = (
            dataframe["close"].pct_change(1).fillna(0).clip(-0.1, 0.1)
        )

        return dataframe

    # ================================================================
    #  FEATURE ENGINEERING — STANDARD
    #  НЕ умножается
    # ================================================================

    def feature_engineering_standard(
        self,
        dataframe: pd.DataFrame,
        metadata: dict,
        **kwargs
    ) -> pd.DataFrame:
        """Временные паттерны."""
        dataframe["%-hour"] = dataframe["date"].dt.hour / 23.0
        dataframe["%-day_of_week"] = dataframe["date"].dt.dayofweek / 6.0
        return dataframe

    # ================================================================
    #  TARGETS — классификация: "up" или "down"
    # ================================================================

    def set_freqai_targets(
        self,
        dataframe: pd.DataFrame,
        metadata: dict,
        **kwargs
    ) -> pd.DataFrame:
        """
        Классификационный таргет: "up" если цена через N свечей выше, иначе "down".
        При label_period_candles=8 и 1h TF: горизонт = 8 часов.

        Важно: class_names ОБЯЗАТЕЛЕН для классификатора.
        Порядок ["down", "up"] — FreqAI использует для меток 0/1.
        """
        self.freqai.class_names = ["down", "up"]

        label_period: int = self.freqai_info["feature_parameters"]["label_period_candles"]

        dataframe["&s-up_or_down"] = np.where(
            dataframe["close"].shift(-label_period) > dataframe["close"],
            "up",
            "down"
        )
        return dataframe

    # ================================================================
    #  ИНДИКАТОРЫ
    # ================================================================

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        FreqAI — ПЕРВЫМ (в отличие от регрессора-стратегии!).
        После freqai.start() добавляем TA для entry/exit сигналов.
        """
        if dataframe.empty:
            return dataframe

        # FreqAI ПЕРВЫМ — заполняет &s-up_or_down и do_predict
        dataframe = self.freqai.start(dataframe, metadata, self)

        # RSI для crossover сигналов
        dataframe["rsi"] = ta.RSI(dataframe, timeperiod=14)

        # Bollinger Bands для определения режима рынка
        bollinger = qtpylib.bollinger_bands(
            qtpylib.typical_price(dataframe), window=20, stds=2
        )
        dataframe["bb_middleband"] = bollinger["mid"]

        # TEMA — Triple EMA, быстро реагирует на разворот тренда
        dataframe["tema"] = ta.TEMA(dataframe, timeperiod=9)

        # DEBUG лог
        if "do_predict" in dataframe.columns and "&s-up_or_down" in dataframe.columns:
            valid = dataframe.loc[dataframe["do_predict"] == 1, "&s-up_or_down"]
            if len(valid) > 0:
                up_pct = (valid == "up").mean() * 100
                logger.info(
                    f"[FreqAIHybrid] {metadata['pair']} n={len(valid)}, "
                    f"up={up_pct:.1f}%, down={100-up_pct:.1f}%"
                )

        return dataframe

    # ================================================================
    #  ВХОД
    # ================================================================

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        """
        Лонг: RSI выходит из перепроданности + TEMA ниже BB mid + TEMA растёт + ML "up".
        Шорт: RSI выходит из перекупленности + TEMA выше BB mid + TEMA падает + ML "down".

        Логика: технический сигнал (RSI crossover) + ML-подтверждение направления.
        Если ML и TA не совпадают — сделка не открывается.
        """
        df.loc[
            (
                qtpylib.crossed_above(df["rsi"], self.buy_rsi.value)   # RSI выходит из перепроданности
                & (df["tema"] <= df["bb_middleband"])                   # TEMA не перегрета
                & (df["tema"] > df["tema"].shift(1))                   # TEMA растёт (моментум вверх)
                & (df["volume"] > 0)
                & (df["do_predict"] == 1)                              # ML уверен в прогнозе
                & (df["&s-up_or_down"] == "up")                        # ML: ожидается рост
            ),
            ["enter_long", "enter_tag"],
        ] = (1, "rsi_tema_up")

        df.loc[
            (
                qtpylib.crossed_above(df["rsi"], self.short_rsi.value)  # RSI выходит из перекупленности
                & (df["tema"] > df["bb_middleband"])                    # TEMA перегрета
                & (df["tema"] < df["tema"].shift(1))                    # TEMA падает (моментум вниз)
                & (df["volume"] > 0)
                & (df["do_predict"] == 1)
                & (df["&s-up_or_down"] == "down")                       # ML: ожидается падение
            ),
            ["enter_short", "enter_tag"],
        ] = (1, "rsi_tema_down")

        return df

    # ================================================================
    #  ВЫХОД
    # ================================================================

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        """
        Выход лонга: RSI достиг перекупленности + TEMA разворачивается вниз.
        Выход шорта: RSI достиг перепроданности + TEMA разворачивается вверх.

        Нет ML-проверки на выходе — технический сигнал достаточен.
        """
        df.loc[
            (
                qtpylib.crossed_above(df["rsi"], self.sell_rsi.value)  # RSI вошёл в перекупленность
                & (df["tema"] > df["bb_middleband"])                   # TEMA выше BB mid
                & (df["tema"] < df["tema"].shift(1))                   # TEMA начала падать
                & (df["volume"] > 0)
            ),
            "exit_long",
        ] = 1

        df.loc[
            (
                qtpylib.crossed_above(df["rsi"], self.exit_short_rsi.value)  # RSI в перепроданности
                & (df["tema"] <= df["bb_middleband"])                         # TEMA ниже BB mid
                & (df["tema"] > df["tema"].shift(1))                          # TEMA начала расти
                & (df["volume"] > 0)
            ),
            "exit_short",
        ] = 1

        return df
