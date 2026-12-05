"""
FreqAIReturn1m_v6 — улучшенный набор фичей + мультитаймфреймовый контекст
=========================================================================

Изменения от v2/v5:
  УДАЛЕНЫ: BB_pos, rel_volume, ROC, pct_change/log_volume, wicks,
           candle_body, close_pct_5/15 (низкая важность по feature importance)
  ДОБАВЛЕНЫ: di_diff, pivot_h/l_dist, swing_pos, CMF, OBV_slope,
             ATR_change, ema20_slope, price_vs_ema50, vol_regime,
             hour_sin/cos (вместо линейных)
  MULTI-TF: include_timeframes ["5m", "15m"] — 3× больше контекста

Структура фичей (~57 итого):
  expand_all (×2 периода [7,14] × 3 TF [1m,5m,15m]):
    RSI, ADX, ATR_pct, di_diff, BB_width, pivot_h_dist, pivot_l_dist
  expand_basic (×3 TF):
    swing_pos, pct_change
  standard (×1, только 1m):
    hour_sin, hour_cos, day_of_week, CMF-14, OBV_slope-10,
    ATR_change-5, ema20_slope, price_vs_ema50, vol_regime
"""

import numpy as np
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.strategy import IStrategy


class FreqAIReturn1m_v6(IStrategy):
    """
    1m FreqAI стратегия v6 с улучшенным набором фичей и мульти-TF контекстом.
    Модель предсказывает доходность через 60 свечей (1 час).
    Вход при |предсказание| >= 1%, SL 1% / TP 1.1% / таймаут 90 свечей.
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
    # 300 свечей (1m) + 15m нужно 200 своих свечей = ~3000 1m-свечей с запасом
    startup_candle_count: int = 300
    process_only_new_candles  = True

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
        Фичи умножаемые на indicator_periods × timeframes.
        Вызывается для каждой комбинации period × TF (6 раз при config [7,14] + [5m,15m]).

        RSI          — импульс (осциллятор)
        ADX          — сила тренда (направленность)
        di_diff      — направление тренда: DI+ - DI- (положительный = бычий)
        ATR_pct      — волатильность нормализованная к цене
        BB_width     — ширина диапазона (режим рынка: сжатие/расширение)
        pivot_h_dist — расстояние до ближайшего максимума в ATR-единицах
        pivot_l_dist — расстояние до ближайшего минимума в ATR-единицах
        """
        if len(dataframe) <= period * 3:
            return dataframe

        # Импульс
        dataframe["%-rsi-period"] = ta.RSI(dataframe, timeperiod=period)

        # Сила и направление тренда
        dataframe["%-adx-period"]     = ta.ADX(dataframe,      timeperiod=period)
        plus_di  = ta.PLUS_DI(dataframe,  timeperiod=period)
        minus_di = ta.MINUS_DI(dataframe, timeperiod=period)
        dataframe["%-di_diff-period"] = (plus_di - minus_di).fillna(0.0)

        # Волатильность нормализованная к цене
        atr = ta.ATR(dataframe, timeperiod=period)
        dataframe["%-atr_pct-period"] = (atr / (dataframe["close"] + 1e-9)).fillna(0.0)

        # Ширина Боллинджера — ручной расчёт (abstract API возвращает DataFrame)
        bb_mid   = ta.SMA(dataframe, timeperiod=period)
        bb_std   = dataframe["close"].rolling(period, min_periods=1).std(ddof=0)
        bb_range = (bb_mid + 2.0 * bb_std) - (bb_mid - 2.0 * bb_std) + 1e-9
        dataframe["%-bb_width-period"] = (bb_range / (bb_mid + 1e-9)).fillna(0.0)

        # Расстояния до структурных уровней в единицах ATR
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
        ВАЖНО: параметр metadata: dict обязателен — иначе FreqAI молча игнорирует метод!

        swing_pos  — позиция цены в свинговом диапазоне [0=дно, 1=вершина]
        pct_change — однократное изменение цены (1 свеча)
        """
        # Позиция цены в свинговом диапазоне последних 20 свечей
        swing_h = dataframe["high"].rolling(20, min_periods=5).max()
        swing_l = dataframe["low"].rolling(20, min_periods=5).min()
        dataframe["%-swing_pos"] = (
            (dataframe["close"] - swing_l) / (swing_h - swing_l + 1e-9)
        ).clip(0.0, 1.0).fillna(0.5)

        # Однократное изменение цены
        dataframe["%-pct_change"] = dataframe["close"].pct_change(1).fillna(0.0)

        return dataframe

    def feature_engineering_standard(
        self,
        dataframe: DataFrame,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """
        Фичи вызываемые ОДИН раз на базовом таймфрейме (1m).
        Время, объёмный поток, тренд, режим волатильности.
        """
        # ── Время — синусоидальное кодирование (час 23→00 непрерывен) ──
        hour = dataframe["date"].dt.hour.astype(float)
        dow  = dataframe["date"].dt.dayofweek.astype(float)
        dataframe["%-hour_sin"]    = np.sin(2 * np.pi * hour / 24.0)
        dataframe["%-hour_cos"]    = np.cos(2 * np.pi * hour / 24.0)
        dataframe["%-day_of_week"] = dow / 6.0  # нормализовано [0, 1]

        # ── CMF-14: Chaikin Money Flow (давление покупателей/продавцов) ──
        hl_range   = (dataframe["high"] - dataframe["low"]).replace(0.0, np.nan).fillna(1e-9)
        mfm        = (
            (dataframe["close"] - dataframe["low"]) -
            (dataframe["high"]  - dataframe["close"])
        ) / hl_range
        vol14_sum  = dataframe["volume"].rolling(14, min_periods=1).sum().replace(0.0, np.nan)
        dataframe["%-cmf_14"] = (
            (mfm * dataframe["volume"]).rolling(14, min_periods=1).sum() / vol14_sum
        ).clip(-1.0, 1.0).fillna(0.0)

        # ── OBV slope-10: наклон OBV (накопление/распределение) ──
        obv = (
            dataframe["volume"] * np.sign(dataframe["close"].diff()).fillna(0)
        ).cumsum()
        dataframe["%-obv_slope_10"] = (
            obv.diff(10) / (dataframe["close"] * 10.0 + 1e-9)
        ).fillna(0.0)

        # ── ATR_change-5: ускоряется или замедляется волатильность? ──
        atr_14   = ta.ATR(dataframe, timeperiod=14)
        atr_norm = atr_14 / (dataframe["close"] + 1e-9)
        atr_prev = atr_norm.shift(5).replace(0.0, np.nan).fillna(1e-9)
        dataframe["%-atr_change_5"] = (
            atr_norm.diff(5) / atr_prev
        ).clip(-1.0, 1.0).fillna(0.0)

        # ── EMA20 slope: направление краткосрочного тренда ──
        ema20 = ta.EMA(dataframe, timeperiod=20)
        dataframe["%-ema20_slope"] = (
            ema20.diff(5) / (dataframe["close"] + 1e-9)
        ).clip(-0.05, 0.05).fillna(0.0)

        # ── price vs EMA50: дистанция от среднесрочного тренда (в ATR) ──
        ema50    = ta.EMA(dataframe, timeperiod=50)
        atr_safe = atr_14.ffill().fillna(1e-9)
        dataframe["%-price_vs_ema50"] = (
            (dataframe["close"] - ema50) / atr_safe
        ).clip(-5.0, 5.0).fillna(0.0)

        # ── vol_regime: режим волатильности через мин-макс (быстро, без apply) ──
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
        Таргет: простая доходность через N свечей (N = label_period_candles = 60).
        Клиппинг [-5%, +5%] отсекает аномальные выбросы.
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

        # Проверяем наличие ML-предсказания (первый запуск / холодный старт)
        has_ml = (
            "&-future_return" in dataframe.columns
            and "do_predict" in dataframe.columns
        )
        if not has_ml:
            return dataframe

        pred      = dataframe["&-future_return"]
        confirmed = dataframe["do_predict"] == 1

        # LONG: модель предсказывает рост ≥ 1% за 60 минут
        dataframe.loc[
            confirmed & (pred > self.ENTRY_THRESHOLD),
            ["enter_long", "enter_tag"],
        ] = [1, "ml_long"]

        # SHORT: модель предсказывает падение ≥ 1% за 60 минут
        dataframe.loc[
            confirmed & (pred < -self.ENTRY_THRESHOLD),
            ["enter_short", "enter_tag"],
        ] = [1, "ml_short"]

        return dataframe

    def populate_exit_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        # Выходы через stoploss + minimal_roi
        return dataframe
