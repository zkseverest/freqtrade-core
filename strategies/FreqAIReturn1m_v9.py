"""
FreqAIReturn1m_v9 — MultiTarget: long_pot + short_pot + VWAP + Supertrend
=========================================================================

Изменения от v8:

1. MULTITARGET — два независимых регрессионных таргета:
   &-long_pot  = max(high[t+1..t+N]) / close - 1  ∈ [0, 0.05]
   &-short_pot = close / min(low[t+1..t+N]) - 1   ∈ [0, 0.05]
   Оба всегда положительные → модели проще учить.
   Вход: long_pot > 0.015 И long_pot > short_pot × 1.3 → LONG
         short_pot > 0.015 И short_pot > long_pot × 1.3 → SHORT
   Режим рынка определяется АВТОМАТИЧЕСКИ через доминирование таргетов.

2. НОВЫЕ ФИЧИ:
   - Supertrend: direction × (close - ST_line) / ATR → в expand_all
     Знаковое расстояние до линии (+ бычий, − медвежий)
   - VWAP distance: (close - vwap_1d) / ATR_14 → в standard

3. ОЧИСТКА нулевых фичей (v8 анализ):
   - Удалены: CMF(0.1%), OBV(0%), atr_change(0.6%), vol_regime(0%),
              price_vs_ema50(0%), day_of_week(0%), swing_pos(0.3%), pct_change(0.7%)
   - Периоды: [15, 60] — период 5 имел лишь 0.9% важности
   - Итого: 39 фичей вместо 59 (в v8)

4. МОДЕЛЬ: LightGBMRegressorMultiTarget (300 деревьев, 63 листа)
5. TP: 1.5%, SL: 1.0% → Break-even WR = 44%
"""

import numpy as np
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.strategy import IStrategy


class FreqAIReturn1m_v9(IStrategy):
    """
    1m FreqAI v9. MultiTarget регрессор: long_pot + short_pot.
    VWAP + Supertrend. Чистый набор 39 фичей.
    Авторежим через доминирование таргетов.
    """

    timeframe  = "1m"
    can_short  = True

    order_types = {
        "entry":                         "limit",
        "exit":                          "limit",
        "emergency_exit":                "market",
        "stoploss":                      "market",
        "stoploss_on_exchange":          True,
        "stoploss_on_exchange_interval": 60,
    }

    # SL: 1.0% | TP: 1.5% | Таймаут: 90 минут
    # Break-even WR = 1.1 / (1.1 + 1.4) = 44%
    stoploss            = -0.010
    use_custom_stoploss = False
    minimal_roi         = {"0": 0.015, "90": -1.0}

    use_exit_signal           = False
    startup_candle_count: int = 300
    process_only_new_candles  = True

    # Порог входа: предсказанный потенциал движения ≥ 1.5%
    LONG_THRESHOLD:  float = 0.015
    SHORT_THRESHOLD: float = 0.015
    # Доминирование: выигрывающее направление должно быть в 1.3× сильнее
    DOMINANCE: float = 1.3

    # -----------------------------------------------------------------------
    # Вспомогательный: Supertrend
    # -----------------------------------------------------------------------

    def _supertrend_dist(
        self,
        dataframe: DataFrame,
        period: int,
        multiplier: float = 3.0,
    ) -> "pd.Series":
        """
        Supertrend знаковое расстояние: direction × (close - ST_line) / ATR.
        Положительное = бычий тренд (цена выше линии суперттренда).
        Отрицательное = медвежий тренд (цена ниже линии).
        Клипируется в [-10, 10] ATR-единицах.

        Логика липких полос (sticky bands):
          Бычий тренд  (direction=+1): нижняя полоса только растёт
          Медвежий тренд (direction=−1): верхняя полоса только падает
          Переключение: close < lower → медвежий, close > upper → бычий
        """
        import pandas as pd

        high_arr  = dataframe["high"].values.astype(float)
        low_arr   = dataframe["low"].values.astype(float)
        close_arr = dataframe["close"].values.astype(float)
        atr_arr   = ta.ATR(dataframe, timeperiod=period).values.astype(float)

        hl2   = (high_arr + low_arr) / 2.0
        upper = hl2 + multiplier * atr_arr
        lower = hl2 - multiplier * atr_arr

        n         = len(close_arr)
        direction = np.ones(n, dtype=float)

        for i in range(1, n):
            if np.isnan(atr_arr[i]):
                direction[i] = direction[i - 1]
                continue

            # Липкая нижняя полоса: может только расти (бычий тренд)
            if not np.isnan(lower[i - 1]) and lower[i] < lower[i - 1]:
                lower[i] = lower[i - 1]

            # Липкая верхняя полоса: может только падать (медвежий тренд)
            if not np.isnan(upper[i - 1]) and upper[i] > upper[i - 1]:
                upper[i] = upper[i - 1]

            # Переключение направления
            if direction[i - 1] == 1:
                direction[i] = 1 if close_arr[i] >= lower[i] else -1
            else:
                direction[i] = -1 if close_arr[i] <= upper[i] else 1

        st_line  = np.where(direction == 1, lower, upper)
        atr_safe = np.where(atr_arr > 0, atr_arr, 1e-9)
        signed   = direction * (close_arr - st_line) / atr_safe

        return pd.Series(signed, index=dataframe.index).clip(-10.0, 10.0).fillna(0.0)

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
        Фичи × indicator_periods([15,60]) × include_timeframes([5m,15m]) + base(1m)
        = 6 фичей × 6 комбинаций = 36 колонок.

        ADX          — сила тренда (0-100, не коррелирует с направлением)
        di_diff      — направление: DI+ - DI- (>0 бычий, <0 медвежий)
        atr_pct      — нормализованная волатильность
        pivot_h_dist — расстояние до ближайшего максимума (в ATR)
        pivot_l_dist — расстояние до ближайшего минимума (в ATR)
        supertrend   — знаковое расстояние до линии Supertrend (в ATR) ← NEW
        """
        if len(dataframe) <= period * 3:
            return dataframe

        dataframe["%-adx-period"] = ta.ADX(dataframe, timeperiod=period)

        dataframe["%-di_diff-period"] = (
            ta.PLUS_DI(dataframe, timeperiod=period) -
            ta.MINUS_DI(dataframe, timeperiod=period)
        ).fillna(0.0)

        atr = ta.ATR(dataframe, timeperiod=period)
        dataframe["%-atr_pct-period"] = (atr / (dataframe["close"] + 1e-9)).fillna(0.0)

        pivot_h  = dataframe["high"].rolling(20, min_periods=5).max()
        pivot_l  = dataframe["low"].rolling(20, min_periods=5).min()
        atr_safe = atr.ffill().fillna(1e-9)
        dataframe["%-pivot_h_dist-period"] = (
            (pivot_h - dataframe["close"]) / atr_safe
        ).clip(0.0, 10.0).fillna(0.0)
        dataframe["%-pivot_l_dist-period"] = (
            (dataframe["close"] - pivot_l) / atr_safe
        ).clip(0.0, 10.0).fillna(0.0)

        # Supertrend знаковое расстояние ← NEW
        dataframe["%-supertrend-period"] = self._supertrend_dist(dataframe, period)

        return dataframe

    def feature_engineering_standard(
        self,
        dataframe: DataFrame,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """
        Стандартные фичи (один раз на 1m).
        Оставлены только значимые по v8 + новый VWAP.

        Убраны (0% в v8): day_of_week, CMF, OBV, atr_change_5,
                           price_vs_ema50, vol_regime.
        Добавлен: VWAP distance ← NEW
        """
        # Циклическое время суток (8.6% в v8)
        hour = dataframe["date"].dt.hour.astype(float)
        dataframe["%-hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        dataframe["%-hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

        # VWAP расстояние: (close - vwap_1d) / ATR_14 ← NEW
        # Rolling 1-day VWAP (1440 свечей = ~1 торговый день на 1m)
        tp   = (dataframe["high"] + dataframe["low"] + dataframe["close"]) / 3.0
        vol  = dataframe["volume"]
        vwap = (
            (tp * vol).rolling(1440, min_periods=60).sum() /
            vol.rolling(1440, min_periods=60).sum().replace(0, np.nan)
        )
        atr_14 = ta.ATR(dataframe, timeperiod=14)
        dataframe["%-vwap_dist"] = (
            (dataframe["close"] - vwap) / atr_14.ffill().fillna(1e-9)
        ).clip(-5.0, 5.0).fillna(0.0)

        return dataframe

    # -----------------------------------------------------------------------
    # Таргеты
    # -----------------------------------------------------------------------

    def set_freqai_targets(
        self,
        dataframe: DataFrame,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """
        MultiTarget v9: два независимых регрессионных таргета.

        &-long_pot  = max(high[t+1..t+N]) / close[t] - 1 ∈ [0, 0.05]
          Максимальный потенциал лонга за следующие N свечей.

        &-short_pot = close[t] / min(low[t+1..t+N]) - 1  ∈ [0, 0.05]
          Максимальный потенциал шорта за следующие N свечей.

        Оба таргета всегда ≥ 0 → стабильнее для обучения, чем direction_signal.

        Авторежим (без явного переключателя):
          Бычий рынок  → long_pot систематически выше → больше лонгов
          Медвежий рынок → short_pot выше → больше шортов
        """
        n = self.freqai_info["feature_parameters"]["label_period_candles"]

        max_high_n = dataframe["high"].rolling(n).max().shift(-n)
        min_low_n  = dataframe["low"].rolling(n).min().shift(-n)

        dataframe["&-long_pot"] = (
            (max_high_n / dataframe["close"] - 1.0)
            .clip(0.0, 0.05)
            .fillna(0.0)
        )
        dataframe["&-short_pot"] = (
            (dataframe["close"] / min_low_n - 1.0)
            .clip(0.0, 0.05)
            .fillna(0.0)
        )

        return dataframe

    # -----------------------------------------------------------------------
    # Индикаторы
    # -----------------------------------------------------------------------

    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        if dataframe.empty:
            return dataframe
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

        has_ml = (
            "&-long_pot"  in dataframe.columns and
            "&-short_pot" in dataframe.columns and
            "do_predict"  in dataframe.columns
        )
        if not has_ml:
            return dataframe

        lp        = dataframe["&-long_pot"]
        sp        = dataframe["&-short_pot"]
        confirmed = dataframe["do_predict"] == 1

        # LONG: значительный потенциал роста И доминирует над шортом
        dataframe.loc[
            confirmed &
            (lp > self.LONG_THRESHOLD) &
            (lp > sp * self.DOMINANCE),
            ["enter_long", "enter_tag"],
        ] = [1, "ml_long"]

        # SHORT: значительный потенциал падения И доминирует над лонгом
        dataframe.loc[
            confirmed &
            (sp > self.SHORT_THRESHOLD) &
            (sp > lp * self.DOMINANCE),
            ["enter_short", "enter_tag"],
        ] = [1, "ml_short"]

        return dataframe

    def populate_exit_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        return dataframe
