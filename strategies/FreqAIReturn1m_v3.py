"""
FreqAIReturn1m_v3 — First-Hit Target (TP/SL binary labels)
===========================================================

Отличие от v2 (simple shift):
  Таргет: бинарный first-hit — достигнет ли цена TP=1.1% РАНЬШЕ, чем SL=1.0%
  в окне 90 свечей от точки входа.
  - &-tp_long  = 1.0 если high[+1..+90] >= close * 1.011 до low  <= close * 0.990
  - &-tp_short = 1.0 если low[+1..+90]  <= close * 0.989 до high >= close * 1.010

Вход:
  - LONG  : &-tp_long  > 0.5 AND do_predict == 1
  - SHORT : &-tp_short > 0.5 AND do_predict == 1

Модель: LightGBMRegressorMultiTarget (float 0.0/1.0 таргеты)
Примечание: все классификаторы FreqAI сломаны (KeyError: 0) →
            используем MultiTarget Regressor с float метками.
"""

import numpy as np
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.strategy import IStrategy


class FreqAIReturn1m_v3(IStrategy):
    """
    v3: TP/SL First-Hit target — модель учится предсказывать
    вероятность того, что TP будет достигнут РАНЬШЕ SL.
    Устраняет главный недостаток v2: модель теперь знает о пути цены.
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
    minimal_roi = {"0": 0.011, "90": -1.0}

    use_exit_signal          = False
    startup_candle_count: int = 200
    process_only_new_candles = True

    # Порог входа: вероятность first-hit > 0.5 (более 50% шанс, что TP раньше SL)
    ENTRY_THRESHOLD: float = 0.5

    # Параметры барьеров (должны совпадать с TP/SL стратегии)
    TP_R: float = 0.011  # TP: 1.1% от входа
    SL_R: float = 0.010  # SL: 1.0% от входа

    # -----------------------------------------------------------------------
    # FreqAI — Feature Engineering (идентично v2)
    # -----------------------------------------------------------------------

    def feature_engineering_expand_all(
        self,
        dataframe: DataFrame,
        period: int,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """Фичи умножаемые на indicator_periods × timeframes × corr_pairs."""
        dataframe["%-rsi-period"]     = ta.RSI(dataframe, timeperiod=period)
        dataframe["%-adx-period"]     = ta.ADX(dataframe, timeperiod=period)
        dataframe["%-atr_pct-period"] = (
            ta.ATR(dataframe, timeperiod=period) / (dataframe["close"] + 1e-9)
        )
        dataframe["%-roc-period"] = ta.ROC(dataframe, timeperiod=period)

        # Полосы Боллинджера — ручной расчёт через SMA + rolling std
        bb_mid   = ta.SMA(dataframe, timeperiod=period)
        bb_std   = dataframe["close"].rolling(period).std(ddof=0)
        bb_upper = bb_mid + 2.0 * bb_std
        bb_lower = bb_mid - 2.0 * bb_std
        bb_range = (bb_upper - bb_lower) + 1e-9
        dataframe["%-bb_width-period"] = bb_range / (bb_mid + 1e-9)
        dataframe["%-bb_pos-period"]   = (
            (dataframe["close"] - bb_lower) / bb_range
        ).clip(0.0, 1.0)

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
        """ВАЖНО: metadata: dict обязателен — иначе FreqAI молча игнорирует метод!"""
        dataframe["%-pct_change"] = dataframe["close"].pct_change().fillna(0.0)
        dataframe["%-log_volume"] = np.log1p(dataframe["volume"])
        return dataframe

    def feature_engineering_standard(
        self,
        dataframe: DataFrame,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """Фичи вызываемые ОДИН раз (не расширяются)."""
        dataframe["%-hour_of_day"] = dataframe["date"].dt.hour / 23.0
        dataframe["%-day_of_week"] = dataframe["date"].dt.dayofweek / 6.0

        candle_range      = (dataframe["high"] - dataframe["low"]).replace(0.0, np.nan)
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
        First-Hit бинарный таргет:
          &-tp_long  = 1.0 если high[+1..+n] >= close*(1+TP_R) РАНЬШЕ чем
                            low[+1..+n]  <= close*(1-SL_R)
          &-tp_short = 1.0 если low[+1..+n]  <= close*(1-TP_R) РАНЬШЕ чем
                            high[+1..+n] >= close*(1+SL_R)

        n = label_period_candles из конфига (должен = 90 для v3).
        Использует numpy arrays для скорости (~2-3 сек на 43K строк).
        """
        n = self.freqai_info["feature_parameters"]["label_period_candles"]

        closes = dataframe["close"].values
        highs  = dataframe["high"].values
        lows   = dataframe["low"].values
        N      = len(closes)

        tp_long  = np.zeros(N, dtype=np.float32)
        tp_short = np.zeros(N, dtype=np.float32)

        for i in range(N - n):
            c = closes[i]
            tp_l = c * (1.0 + self.TP_R)
            sl_l = c * (1.0 - self.SL_R)
            tp_s = c * (1.0 - self.TP_R)
            sl_s = c * (1.0 + self.SL_R)

            fh = highs[i + 1 : i + n + 1]
            fl = lows[i + 1 : i + n + 1]

            # LONG: TP если high >= tp_l, SL если low <= sl_l
            tp_l_arr = fh >= tp_l
            sl_l_arr = fl <= sl_l
            tp_l_idx = int(np.argmax(tp_l_arr)) if tp_l_arr.any() else n
            sl_l_idx = int(np.argmax(sl_l_arr)) if sl_l_arr.any() else n
            tp_long[i] = 1.0 if (tp_l_arr.any() and tp_l_idx < sl_l_idx) else 0.0

            # SHORT: TP если low <= tp_s, SL если high >= sl_s
            tp_s_arr = fl <= tp_s
            sl_s_arr = fh >= sl_s
            tp_s_idx = int(np.argmax(tp_s_arr)) if tp_s_arr.any() else n
            sl_s_idx = int(np.argmax(sl_s_arr)) if sl_s_arr.any() else n
            tp_short[i] = 1.0 if (tp_s_arr.any() and tp_s_idx < sl_s_idx) else 0.0

        # float32 — обязательно для LightGBMRegressorMultiTarget (не int!)
        dataframe["&-tp_long"]  = tp_long
        dataframe["&-tp_short"] = tp_short

        return dataframe

    # -----------------------------------------------------------------------
    # Индикаторы
    # -----------------------------------------------------------------------

    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        if dataframe.empty:
            return dataframe
        # FreqAI запускается ПОСЛЕДНИМ (правило #3)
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
            "&-tp_long"  in dataframe.columns
            and "&-tp_short" in dataframe.columns
            and "do_predict"  in dataframe.columns
        )
        if not has_ml:
            return dataframe

        confirmed = dataframe["do_predict"] == 1

        # LONG: вероятность first-hit TP > 50%
        dataframe.loc[
            confirmed & (dataframe["&-tp_long"] > self.ENTRY_THRESHOLD),
            ["enter_long", "enter_tag"],
        ] = [1, "ml_long_fh"]

        # SHORT: вероятность first-hit TP > 50%
        dataframe.loc[
            confirmed & (dataframe["&-tp_short"] > self.ENTRY_THRESHOLD),
            ["enter_short", "enter_tag"],
        ] = [1, "ml_short_fh"]

        return dataframe

    def populate_exit_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        return dataframe
