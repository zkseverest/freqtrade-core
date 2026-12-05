"""
FreqAIReturn1m — 1m стратегия с LightGBM Regressor
===================================================

Логика:
  - Таргет: простая доходность через 60 свечей
    `(close.shift(-60) / close) - 1`, clip(-0.05, 0.05)
  - Вход LONG : предсказание > +0.01 (ожидается рост ≥ 1% за 60 свечей)
  - Вход SHORT: предсказание < -0.01 (ожидается падение ≥ 1% за 60 свечей)
  - SL  : 1.0% от цены входа (фиксированный, через custom_exit)
  - TP  : 1.1% от цены входа (фиксированный, через custom_exit)
  - Timeout: 90 свечей без SL/TP → принудительный выход

⚠️ Ограничение таргета: модель обучается на точке T+60, не знает был ли
   выбит SL по дороге. Для более точной модели — TP/SL first-hit таргет
   с LightGBMRegressorMultiTarget (см. агент 03-freqai-agent.md).

Параметры FreqAI (config_freqai_return1m.json):
  label_period_candles = 60    ← должен совпадать с горизонтом таргета
  train_period_days    = 14
  backtest_period_days = 3
  freqaimodel          = LightGBMRegressor
"""

import numpy as np
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.strategy import IStrategy


class FreqAIReturn1m(IStrategy):
    """
    1-минутная FreqAI стратегия на основе LightGBM Regressor.
    Модель предсказывает доходность через 60 свечей.
    Вход при предсказании ≥ 1%, выход по SL 1% / TP 1.1% / таймаут 90 свечей.
    """

    timeframe = "1m"
    can_short  = True

    order_types = {
        "entry":                         "limit",
        "exit":                          "limit",
        "emergency_exit":                "market",
        "stoploss":                      "market",
        "stoploss_on_exchange":          True,
        "stoploss_on_exchange_interval": 60,
    }

    # SL: 1.0% от цены входа (проверяется по LOW свечи — надёжно в бэктесте)
    stoploss            = -0.010
    use_custom_stoploss = False

    # ROI: TP 1.1% немедленно; таймаут 90 мин — выход в любую сторону
    # {"0": 0.011} → exit если profit >= 1.1%
    # {"90": -1.0} → exit после 90 мин если profit >= -100% (всегда True)
    minimal_roi = {"0": 0.011, "90": -1.0}

    use_exit_signal              = False
    startup_candle_count: int    = 200
    process_only_new_candles     = True

    # Порог входа: модель должна предсказывать ≥ 1% движение
    ENTRY_THRESHOLD: float = 0.01

    # -----------------------------------------------------------------------
    # FreqAI — Feature Engineering
    # -----------------------------------------------------------------------

    def feature_engineering_expand_all(
        self,
        dataframe: DataFrame,
        period: int,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """
        Фичи умножаемые на indicator_periods × timeframes × corr_pairs.
        RSI, ADX    — импульс и сила тренда.
        ATR_pct     — волатильность нормализованная к цене.
        ROC         — скорость изменения цены.
        BB_width    — ширина диапазона Боллинджера.
        BB_pos      — позиция цены внутри полос [0, 1].
        rel_volume  — аномальный объём.
        """
        if len(dataframe) <= period:
            return dataframe
        dataframe["%-rsi-period"]     = ta.RSI(dataframe, timeperiod=period)
        dataframe["%-adx-period"]     = ta.ADX(dataframe, timeperiod=period)
        dataframe["%-atr_pct-period"] = (
            ta.ATR(dataframe, timeperiod=period) / (dataframe["close"] + 1e-9)
        )
        dataframe["%-roc-period"] = ta.ROC(dataframe, timeperiod=period)

        # Полосы Боллинджера — ручной расчёт через SMA + rolling std
        # (ta.BBANDS в abstract API возвращает DataFrame, не tuple)
        bb_mid   = ta.SMA(dataframe, timeperiod=period)
        bb_std   = dataframe["close"].rolling(period).std(ddof=0)
        bb_upper = bb_mid + 2.0 * bb_std
        bb_lower = bb_mid - 2.0 * bb_std
        bb_range = (bb_upper - bb_lower) + 1e-9
        dataframe["%-bb_width-period"] = bb_range / (bb_mid + 1e-9)
        dataframe["%-bb_pos-period"]   = (
            (dataframe["close"] - bb_lower) / bb_range
        ).clip(0.0, 1.0)

        # Относительный объём к скользящему среднему
        vol_ma = dataframe["volume"].rolling(period).mean()
        dataframe["%-rel_volume-period"] = (
            dataframe["volume"] / (vol_ma + 1e-9)
        )

        return dataframe

    def feature_engineering_expand_basic(
        self,
        dataframe: DataFrame,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """
        Фичи расширяемые по timeframes + shifted_candles (без indicator_periods).
        ВАЖНО: параметр metadata: dict обязателен — иначе FreqAI молча игнорирует метод!
        """
        dataframe["%-pct_change"] = dataframe["close"].pct_change().fillna(0.0)
        dataframe["%-log_volume"] = np.log1p(dataframe["volume"])
        return dataframe

    def feature_engineering_standard(
        self,
        dataframe: DataFrame,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """
        Фичи вызываемые ОДИН раз (не расширяются по периодам/таймфреймам).
        Время суток, день недели, структура свечи, краткосрочный моментум.
        """
        # Время (нормализовано 0–1)
        dataframe["%-hour_of_day"] = dataframe["date"].dt.hour / 23.0
        dataframe["%-day_of_week"] = dataframe["date"].dt.dayofweek / 6.0

        # Структура свечи (нормализовано к диапазону high-low)
        candle_range = (dataframe["high"] - dataframe["low"]).replace(0.0, np.nan)
        candle_range_safe = candle_range.fillna(1.0)

        dataframe["%-candle_body"] = (
            (dataframe["close"] - dataframe["open"]) / candle_range_safe
        ).clip(-1.0, 1.0)

        dataframe["%-upper_wick"] = (
            (dataframe["high"] - dataframe[["close", "open"]].max(axis=1))
            / candle_range_safe
        ).clip(0.0, 1.0)

        dataframe["%-lower_wick"] = (
            (dataframe[["close", "open"]].min(axis=1) - dataframe["low"])
            / candle_range_safe
        ).clip(0.0, 1.0)

        # Краткосрочный ценовой моментум
        dataframe["%-close_pct_5"]  = dataframe["close"].pct_change(5).fillna(0.0)
        dataframe["%-close_pct_15"] = dataframe["close"].pct_change(15).fillna(0.0)

        return dataframe

    def set_freqai_targets(
        self,
        dataframe: DataFrame,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """
        Таргет: доходность через N свечей (простой shift).
        N = label_period_candles из конфига (должен = 60).
        Положительный → ожидается рост (лонг-благоприятно).
        Отрицательный → ожидается падение (шорт-благоприятно).
        Клиппинг [-0.05, 0.05] — отсекает аномальные выбросы (>5%).

        ⚠️ Ограничение: модель обучается на точке T+N, не учитывает путь.
           Если SL был выбит до T+N, а цена потом восстановилась — модель
           считает это "правильным" предсказанием. Решение: TP/SL first-hit.
        """
        n = self.freqai_info["feature_parameters"]["label_period_candles"]

        dataframe["&-future_return"] = (
            (dataframe["close"].shift(-n) / dataframe["close"] - 1.0)
            .clip(-0.05, 0.05)
            .fillna(0.0)
        )

        return dataframe

    # -----------------------------------------------------------------------
    # Индикаторы (FreqAI запускается последним — правило #3)
    # -----------------------------------------------------------------------

    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        if dataframe.empty:
            return dataframe

        # FreqAI запускается ПОСЛЕДНИМ в populate_indicators (правило #3)
        dataframe = self.freqai.start(dataframe, metadata, self)

        return dataframe

    # -----------------------------------------------------------------------
    # Входы
    # -----------------------------------------------------------------------

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        if dataframe.empty:
            return dataframe

        # Проверяем наличие ML-предсказания (холодный старт / первый запуск)
        has_ml = (
            "&-future_return" in dataframe.columns
            and "do_predict" in dataframe.columns
        )
        if not has_ml:
            return dataframe

        pred      = dataframe["&-future_return"]
        confirmed = dataframe["do_predict"] == 1

        # LONG: модель предсказывает рост ≥ 1% за 60 свечей
        dataframe.loc[
            confirmed & (pred > self.ENTRY_THRESHOLD),
            ["enter_long", "enter_tag"],
        ] = [1, "ml_long"]

        # SHORT: модель предсказывает падение ≥ 1% за 60 свечей
        dataframe.loc[
            confirmed & (pred < -self.ENTRY_THRESHOLD),
            ["enter_short", "enter_tag"],
        ] = [1, "ml_short"]

        return dataframe

    def populate_exit_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        # Выходы через stoploss + minimal_roi (нативные механизмы freqtrade)
        return dataframe
