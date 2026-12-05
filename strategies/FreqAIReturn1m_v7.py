"""
FreqAIReturn1m_v7 — регрессия на экстремумы + устранение корреляций
===================================================================

Главные изменения от v6:

1. НОВЫЙ ТАРГЕТ — регрессия на экстремумы:
   direction_signal = long_potential - short_potential
   long_potential  = max_high_60/close - 1  (насколько вырастет)
   short_potential = close/min_low_60 - 1   (насколько упадёт)
   Предсказание > +0.01 → лонг, < -0.01 → шорт.
   Устраняет проблему path-dependency: модель учится на ДОСТИЖИМЫХ
   экстремумах, а не на случайной точке T+60.

2. УСТРАНЕНИЕ КОРРЕЛЯЦИЙ:
   - indicator_periods_candles: [14] (убрали 7 — r=0.93-0.98 с 14)
   - Убрали RSI     (r=0.93 с di_diff)
   - Убрали BB_width (r=0.85 с atr_pct)
   - Убрали ema20_slope (r=0.74 с di_diff/rsi)
   Итого: ~29 фичей против 57 в v6, нулевых дублей.

3. Мультитаймфреймовый контекст сохранён: 5m + 15m
"""

import numpy as np
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.strategy import IStrategy


class FreqAIReturn1m_v7(IStrategy):
    """
    1m FreqAI стратегия v7.
    Таргет: direction_signal = max_high_60/close - 1 - (close/min_low_60 - 1).
    Устранены высоко-коррелированные фичи. Только период 14.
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

    # SL: 1.0% | TP: 1.1% | Таймаут: 90 минут
    stoploss            = -0.010
    use_custom_stoploss = False
    minimal_roi         = {"0": 0.011, "90": -1.0}

    use_exit_signal           = False
    startup_candle_count: int = 300
    process_only_new_candles  = True

    # Порог входа: модель предсказывает, что потенциал хода в сторону сделки
    # превысит потенциал хода против на ≥ 1%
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
        Фичи умножаемые на indicator_periods × timeframes.
        С [14] × [1m,5m,15m] → 5 фичей × 3 TF = 15 уникальных колонок.

        Убраны RSI (r=0.93 с di_diff) и BB_width (r=0.85 с atr_pct).
        Оставлены только ортогональные фичи.

        ADX      — сила тренда (не направление!)
        di_diff  — направление: DI+ - DI- (>0 бычий, <0 медвежий)
        ATR_pct  — нормализованная волатильность
        pivot_h  — расстояние до ближайшего максимума (в ATR)
        pivot_l  — расстояние до ближайшего минимума (в ATR)
        """
        if len(dataframe) <= period * 3:
            return dataframe

        # Сила тренда (0-100, не коррелирует с направлением)
        dataframe["%-adx-period"]    = ta.ADX(dataframe, timeperiod=period)

        # Направление тренда: DI+ - DI- (ортогонально ADX)
        dataframe["%-di_diff-period"] = (
            ta.PLUS_DI(dataframe, timeperiod=period) -
            ta.MINUS_DI(dataframe, timeperiod=period)
        ).fillna(0.0)

        # Волатильность нормализованная (убрали BB_width — r=0.85 с atr_pct)
        atr = ta.ATR(dataframe, timeperiod=period)
        dataframe["%-atr_pct-period"] = (atr / (dataframe["close"] + 1e-9)).fillna(0.0)

        # Расстояния до структурных экстремумов (в ATR-единицах)
        pivot_h  = dataframe["high"].rolling(20, min_periods=5).max()
        pivot_l  = dataframe["low"].rolling(20, min_periods=5).min()
        atr_safe = atr.ffill().fillna(1e-9)
        dataframe["%-pivot_h_dist-period"] = (
            (pivot_h - dataframe["close"]) / atr_safe
        ).clip(0.0, 10.0).fillna(0.0)
        dataframe["%-pivot_l_dist-period"] = (
            (dataframe["close"] - pivot_l) / atr_safe
        ).clip(0.0, 10.0).fillna(0.0)

        return dataframe

    def feature_engineering_expand_basic(
        self,
        dataframe: DataFrame,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """
        Фичи расширяемые по timeframes (без indicator_periods).
        ВАЖНО: metadata: dict обязателен!
        """
        swing_h = dataframe["high"].rolling(20, min_periods=5).max()
        swing_l = dataframe["low"].rolling(20, min_periods=5).min()
        dataframe["%-swing_pos"] = (
            (dataframe["close"] - swing_l) / (swing_h - swing_l + 1e-9)
        ).clip(0.0, 1.0).fillna(0.5)

        dataframe["%-pct_change"] = dataframe["close"].pct_change(1).fillna(0.0)

        return dataframe

    def feature_engineering_standard(
        self,
        dataframe: DataFrame,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """
        Фичи вызываемые ОДИН раз на 1m. Убрали ema20_slope (r=0.74 с di_diff).
        """
        # Циклическое кодирование времени
        hour = dataframe["date"].dt.hour.astype(float)
        dow  = dataframe["date"].dt.dayofweek.astype(float)
        dataframe["%-hour_sin"]    = np.sin(2 * np.pi * hour / 24.0)
        dataframe["%-hour_cos"]    = np.cos(2 * np.pi * hour / 24.0)
        dataframe["%-day_of_week"] = dow / 6.0

        # CMF-14: давление покупателей/продавцов
        hl_range  = (dataframe["high"] - dataframe["low"]).replace(0, np.nan).fillna(1e-9)
        mfm       = ((dataframe["close"] - dataframe["low"]) -
                     (dataframe["high"]  - dataframe["close"])) / hl_range
        vol14_sum = dataframe["volume"].rolling(14, min_periods=1).sum().replace(0, np.nan)
        dataframe["%-cmf_14"] = (
            (mfm * dataframe["volume"]).rolling(14, min_periods=1).sum() / vol14_sum
        ).clip(-1.0, 1.0).fillna(0.0)

        # OBV slope-10: накопление / распределение
        obv = (
            dataframe["volume"] * np.sign(dataframe["close"].diff()).fillna(0)
        ).cumsum()
        dataframe["%-obv_slope_10"] = (
            obv.diff(10) / (dataframe["close"] * 10.0 + 1e-9)
        ).fillna(0.0)

        # Изменение волатильности
        atr_14   = ta.ATR(dataframe, timeperiod=14)
        atr_norm = atr_14 / (dataframe["close"] + 1e-9)
        atr_prev = atr_norm.shift(5).replace(0, np.nan).fillna(1e-9)
        dataframe["%-atr_change_5"] = (
            atr_norm.diff(5) / atr_prev
        ).clip(-1.0, 1.0).fillna(0.0)

        # Расстояние от EMA50 в ATR (среднесрочный тренд)
        ema50    = ta.EMA(dataframe, timeperiod=50)
        atr_safe = atr_14.ffill().fillna(1e-9)
        dataframe["%-price_vs_ema50"] = (
            (dataframe["close"] - ema50) / atr_safe
        ).clip(-5.0, 5.0).fillna(0.0)

        # Режим волатильности: мин-макс за 100 свечей
        atr_min = atr_norm.rolling(100, min_periods=20).min()
        atr_max = atr_norm.rolling(100, min_periods=20).max()
        dataframe["%-vol_regime"] = (
            (atr_norm - atr_min) / (atr_max - atr_min + 1e-9)
        ).clip(0.0, 1.0).fillna(0.0)

        return dataframe

    def set_freqai_targets(
        self,
        dataframe: DataFrame,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """
        Таргет v7: direction_signal = long_potential - short_potential

        long_potential  = max(high[t+1..t+N]) / close - 1  ∈ [0, 0.05]
        short_potential = close / min(low[t+1..t+N]) - 1   ∈ [0, 0.05]
        direction_signal ∈ [-0.05, 0.05]

        Формула rolling(N).max().shift(-N) корректна:
          rolling(N).max() на позиции k = max(high[k-N+1:k+1])
          shift(-N) на позиции t = значение t+N = max(high[t+1:t+N+1])
          → это и есть максимальный хай следующих N свечей ✓

        Интерпретация:
          > +0.01 → рост на ≥ 1% вероятнее падения на ≥ 1% → LONG
          < -0.01 → падение на ≥ 1% вероятнее роста на ≥ 1% → SHORT
          ≈  0    → неопределённость → нет входа
        """
        n = self.freqai_info["feature_parameters"]["label_period_candles"]

        max_high_n = dataframe["high"].rolling(n).max().shift(-n)
        min_low_n  = dataframe["low"].rolling(n).min().shift(-n)

        long_pot  = (max_high_n / dataframe["close"] - 1.0).clip(0.0, 0.05)
        short_pot = (dataframe["close"] / min_low_n  - 1.0).clip(0.0, 0.05)

        dataframe["&-direction_signal"] = (
            (long_pot - short_pot).clip(-0.05, 0.05).fillna(0.0)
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
            "&-direction_signal" in dataframe.columns
            and "do_predict" in dataframe.columns
        )
        if not has_ml:
            return dataframe

        pred      = dataframe["&-direction_signal"]
        confirmed = dataframe["do_predict"] == 1

        # LONG: потенциал роста превышает потенциал падения на ≥ 1%
        dataframe.loc[
            confirmed & (pred > self.ENTRY_THRESHOLD),
            ["enter_long", "enter_tag"],
        ] = [1, "ml_long"]

        # SHORT: потенциал падения превышает потенциал роста на ≥ 1%
        dataframe.loc[
            confirmed & (pred < -self.ENTRY_THRESHOLD),
            ["enter_short", "enter_tag"],
        ] = [1, "ml_short"]

        return dataframe

    def populate_exit_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        return dataframe
