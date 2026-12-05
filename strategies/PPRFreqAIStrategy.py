# pragma pylint: disable=missing-docstring, invalid-name

"""
PPRFreqAIStrategy v6 — Price Pivot Reversal с ML-фильтром (FreqAI)

Базовая логика входа: PPR-паттерн (из PPRStrategy_1).
ML-модель (XGBoostRegressor) предсказывает % изменения цены.
PPR long + prediction > 0.5% + EMA50 → enter long.
PPR short + prediction < -0.5% + EMA50 → enter short.

v6 изменения (vs v5):
- Модель: LightGBMRegressor → XGBoostRegressor (лучше по live-тесту: +7% vs +2%)
- train_period_days: 90 → 180 (1080 samples вместо 540)
- include_shifted_candles: 2 → 1 (114 features vs 170)
- sample/feature ratio: 3.2:1 → 9.5:1 (нормальный диапазон ≥ 10:1)
- tree_method: hist (быстрее, GPU-совместим)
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


class PPRFreqAIStrategy(IStrategy):
    """
    PPR + FreqAI v6: ML-фильтр (регрессия) для Price Pivot Reversal.
    XGBoostRegressor с авторасширением фичей через expand_all.
    Наследуется от IStrategy (НЕ IFreqaiStrategy!).
    """

    # ===== БАЗОВЫЕ НАСТРОЙКИ =====
    timeframe = "4h"
    process_only_new_candles = True
    startup_candle_count = 100  # EMA50 + ATR14 + rolling(50) с запасом

    can_short = True
    position_adjustment_enable = False

    # Фиксированный стоп 10% — без custom_stoploss
    stoploss = -0.10
    trailing_stop = False
    use_custom_stoploss = False

    minimal_roi = {"0": 0.20}

    # ===== ПАРАМЕТРЫ =====
    rr_ratio = DecimalParameter(1.5, 3.0, default=2.0, space="sell")

    # ===== КЭШ УРОВНЕЙ =====
    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        self.trade_data: Dict[Any, Dict[str, Any]] = {}

    # ================================================================
    #  FEATURE ENGINEERING — признаки для модели
    # ================================================================

    def feature_engineering_expand_all(
        self,
        dataframe: pd.DataFrame,
        period: int,
        metadata: dict,
        **kwargs
    ) -> pd.DataFrame:
        """
        Авторасширяемые фичи — FreqAI умножает на:
        indicator_periods_candles × include_timeframes × include_shifted_candles × include_corr_pairlist.
        Каждая фича здесь → десятки фичей в модели.

        :param period: период из indicator_periods_candles (например 10, 20)
        """
        # Моментум
        dataframe["%-rsi-period"] = ta.RSI(dataframe, timeperiod=period)
        dataframe["%-mfi-period"] = ta.MFI(dataframe, timeperiod=period)
        dataframe["%-adx-period"] = ta.ADX(dataframe, timeperiod=period)
        dataframe["%-roc-period"] = ta.ROC(dataframe, timeperiod=period)

        # Тренд
        dataframe["%-sma-period"] = ta.SMA(dataframe, timeperiod=period)
        dataframe["%-ema-period"] = ta.EMA(dataframe, timeperiod=period)

        # Волатильность — BB width и позиция цены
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
        ).fillna(0)
        dataframe["%-close-bb_lower-period"] = (
            dataframe["close"] / (bb_lower + 1e-9)
        ).fillna(1)

        # Объём — относительный
        dataframe["%-relative_volume-period"] = (
            dataframe["volume"] / dataframe["volume"].rolling(period).mean().replace(0, np.nan)
        ).fillna(1)

        return dataframe

    def feature_engineering_expand_basic(
        self,
        dataframe: pd.DataFrame,
        metadata: dict,  # ОБЯЗАТЕЛЕН! Без него FreqAI молча игнорирует метод
        **kwargs
    ) -> pd.DataFrame:
        """
        Фичи без авторасширения — PPR-специфичные и составные.
        Вызываются один раз, не зависят от period.
        """
        candle_range = dataframe["high"] - dataframe["low"] + 1e-9
        body = abs(dataframe["close"] - dataframe["open"])

        # Структура свечи
        dataframe["%-body_ratio"] = body / candle_range
        dataframe["%-upper_wick_ratio"] = (
            (dataframe["high"] - dataframe[["open", "close"]].max(axis=1)) / candle_range
        )
        dataframe["%-lower_wick_ratio"] = (
            (dataframe[["open", "close"]].min(axis=1) - dataframe["low"]) / candle_range
        )
        dataframe["%-candle_direction"] = np.where(
            dataframe["close"] > dataframe["open"], 1,
            np.where(dataframe["close"] < dataframe["open"], -1, 0)
        )

        # PPR-специфичные фичи (3-свечной контекст)
        prev2_body = abs(dataframe["close"].shift(2) - dataframe["open"].shift(2))
        prev2_range = dataframe["high"].shift(2) - dataframe["low"].shift(2) + 1e-9
        dataframe["%-ppr_push_body"] = prev2_body / prev2_range

        prev1_range = dataframe["high"].shift(1) - dataframe["low"].shift(1) + 1e-9
        dataframe["%-ppr_pull_ratio"] = prev1_range / prev2_range

        dataframe["%-ppr_reversal_close"] = (
            (dataframe["close"] - dataframe["low"].shift(2)) / prev2_range
        )

        # DI+ - DI- (направление тренда)
        di_plus = pd.Series(ta.PLUS_DI(dataframe, timeperiod=14), index=dataframe.index)
        di_minus = pd.Series(ta.MINUS_DI(dataframe, timeperiod=14), index=dataframe.index)
        dataframe["%-di_diff"] = (di_plus - di_minus).fillna(0)

        # MACD histogram (нормализованный на ATR)
        atr = pd.Series(ta.ATR(dataframe, timeperiod=14), index=dataframe.index)
        _, _, hist_raw = ta.MACD(dataframe["close"], fastperiod=12, slowperiod=26, signalperiod=9)
        hist = pd.Series(hist_raw, index=dataframe.index)
        dataframe["%-macd_hist_norm"] = (hist / (atr + 1e-9)).fillna(0).clip(-5, 5)

        # ATR ratio (волатильность к цене)
        dataframe["%-atr_ratio"] = (atr / dataframe["close"]).fillna(0)

        # OBV slope
        obv = pd.Series(ta.OBV(dataframe), index=dataframe.index)
        obv_slope = obv.diff(10) / (obv.rolling(10).std() + 1e-9)
        dataframe["%-obv_slope_10"] = obv_slope.fillna(0).clip(-3, 3)

        # CMF (Chaikin Money Flow)
        mfm = ((dataframe["close"] - dataframe["low"]) - (dataframe["high"] - dataframe["close"])) / candle_range
        mfv = mfm * dataframe["volume"]
        vol_sum = dataframe["volume"].rolling(14).sum()
        dataframe["%-cmf_14"] = (mfv.rolling(14).sum() / vol_sum.replace(0, np.nan)).fillna(0)

        return dataframe

    def feature_engineering_standard(
        self,
        dataframe: pd.DataFrame,
        metadata: dict,
        **kwargs
    ) -> pd.DataFrame:
        """Стандартные фичи без expand — время."""
        dataframe["%-hour"] = dataframe["date"].dt.hour
        dataframe["%-day_of_week"] = dataframe["date"].dt.dayofweek

        return dataframe

    # ================================================================
    #  TARGETS — цели для обучения модели
    # ================================================================

    def set_freqai_targets(
        self,
        dataframe: pd.DataFrame,
        **kwargs
    ) -> pd.DataFrame:
        """
        Таргет: % изменения цены за label_period_candles свечей вперёд.
        Непрерывная величина для регрессии.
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
        """Индикаторы + freqai.start() ПОСЛЕДНИМ."""
        if dataframe.empty:
            return dataframe

        # PPR-паттерн (для логики входа)
        dataframe["prev_open"] = dataframe["open"].shift(1)
        dataframe["prev_close"] = dataframe["close"].shift(1)
        dataframe["prev_high"] = dataframe["high"].shift(1)
        dataframe["prev_low"] = dataframe["low"].shift(1)

        # Bearish PPR
        dataframe["bearish_ppr"] = (
            (dataframe["open"] <= dataframe["prev_close"]) &
            (dataframe["close"] <= dataframe["prev_low"]) &
            (dataframe["close"] < dataframe["open"]) &
            (dataframe["prev_open"] < dataframe["prev_close"])
        )

        # Bullish PPR
        dataframe["bullish_ppr"] = (
            (dataframe["open"] >= dataframe["prev_close"]) &
            (dataframe["close"] >= dataframe["prev_high"]) &
            (dataframe["close"] > dataframe["open"]) &
            (dataframe["prev_open"] > dataframe["prev_close"])
        )

        # Трендовый фильтр — EMA50 для определения режима рынка
        dataframe["ema50"] = pd.Series(
            ta.EMA(dataframe, timeperiod=50), index=dataframe.index
        )

        # FreqAI — ПОСЛЕДНИМ!
        dataframe = self.freqai.start(dataframe, metadata, self)

        # DEBUG: ML-колонки и статистика предсказаний
        ml_cols = [c for c in dataframe.columns if c.startswith("&") or c == "do_predict"]
        logger.info(f"[DEBUG] ML columns: {ml_cols}")
        if "&s-price_change" in dataframe.columns:
            valid = dataframe.loc[dataframe["do_predict"] == 1, "&s-price_change"]
            logger.info(
                f"[DEBUG] &s-price_change (do_predict==1): "
                f"count={len(valid)}, mean={valid.mean():.6f}, "
                f"positive={int((valid > 0).sum())}, negative={int((valid < 0).sum())}"
            )

        return dataframe

    # ================================================================
    #  ВХОД — PPR + ML-фильтр
    # ================================================================

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        PPR + трендовый фильтр (EMA50) + ML порог.

        Лонг: PPR bullish + цена > EMA50 + модель предсказывает > 0.5% роста.
        Шорт: PPR bearish + цена < EMA50 + модель предсказывает > 0.5% падения.
        """
        has_ml = (
            "do_predict" in dataframe.columns and
            "&s-price_change" in dataframe.columns
        )

        # Трендовый контекст: бычий/медвежий режим рынка
        bull_trend = dataframe["close"] > dataframe["ema50"]
        bear_trend = dataframe["close"] < dataframe["ema50"]

        # Порог предсказания: отсекаем слабые сигналы модели
        ml_threshold = 0.005  # 0.5% — минимальная уверенность модели

        # --- SHORT: PPR медвежий + медвежий тренд + ML подтверждает ---
        short_cond = dataframe["bearish_ppr"] & bear_trend
        if has_ml:
            short_cond = short_cond & (
                (dataframe["do_predict"] == 1) &
                (dataframe["&s-price_change"] < -ml_threshold)
            )
        dataframe.loc[short_cond, "enter_short"] = 1

        # --- LONG: PPR бычий + бычий тренд + ML подтверждает ---
        long_cond = dataframe["bullish_ppr"] & bull_trend
        if has_ml:
            long_cond = long_cond & (
                (dataframe["do_predict"] == 1) &
                (dataframe["&s-price_change"] > ml_threshold)
            )
        dataframe.loc[long_cond, "enter_long"] = 1

        # Защита от одновременных сигналов
        conflicting = (dataframe["enter_long"] == 1) & (dataframe["enter_short"] == 1)
        dataframe.loc[conflicting, ["enter_long", "enter_short"]] = 0

        return dataframe

    # ================================================================
    #  ВЫХОД
    # ================================================================

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Выход через custom_exit."""
        return dataframe

    # ================================================================
    #  CONFIRM TRADE ENTRY — расчёт SL/TP
    # ================================================================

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
        **kwargs
    ) -> bool:
        """Расчёт SL/TP по размеру сигнальной свечи."""
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return False

        signal_candle = dataframe.iloc[-1]
        entry_price = rate

        if side == "long":
            stop_raw = float(signal_candle["low"])
            stop_level = stop_raw * (1 - 0.001)
            risk = entry_price - stop_level
            take_level = entry_price + (risk * self.rr_ratio.value)
        else:
            stop_raw = float(signal_candle["high"])
            stop_level = stop_raw * (1 + 0.001)
            risk = stop_level - entry_price
            take_level = entry_price - (risk * self.rr_ratio.value)

        if risk <= 0:
            return False

        temp_key = f"{pair}_{side}_{current_time.timestamp()}"
        self.trade_data[temp_key] = {
            "entry_price": entry_price,
            "stop_level": stop_level,
            "take_level": take_level,
            "side": side,
        }
        logger.info(
            f"[confirm_trade_entry] {pair} {side}: "
            f"entry={entry_price:.2f}, stop={stop_level:.2f}, tp={take_level:.2f}"
        )
        return True

    # ================================================================
    #  ORDER FILLED — перенос данных
    # ================================================================

    def order_filled(
        self,
        pair: str,
        trade: Trade,
        order: Any,
        current_time: datetime,
        **kwargs
    ) -> None:
        """Переносим SL/TP из временного ключа в trade.id."""
        side = "short" if trade.is_short else "long"
        for key in list(self.trade_data.keys()):
            if isinstance(key, str) and key.startswith(f"{pair}_{side}_"):
                self.trade_data[trade.id] = self.trade_data.pop(key)
                break

    # ================================================================
    #  CUSTOM EXIT — проверка TP/SL
    # ================================================================

    def custom_exit(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs
    ) -> Optional[str]:
        """Проверка касания TP и SL на текущем баре."""
        trade_info = self.trade_data.get(trade.id)
        if trade_info is None:
            return None

        tp_price = trade_info.get("take_level")
        sl_price = trade_info.get("stop_level")
        if tp_price is None or sl_price is None:
            return None

        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return None

        candle = dataframe.iloc[-1]
        curr_high = float(candle["high"])
        curr_low = float(candle["low"])

        if trade.is_short:
            if curr_low <= tp_price:
                return "TP_SHORT"
            if curr_high >= sl_price:
                return "SL_SHORT"
        else:
            if curr_high >= tp_price:
                return "TP_LONG"
            if curr_low <= sl_price:
                return "SL_LONG"

        return None

    # ================================================================
    #  CUSTOM EXIT PRICE
    # ================================================================

    def custom_exit_price(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        proposed_rate: float,
        current_profit: float,
        exit_tag: Optional[str],
        **kwargs
    ) -> float:
        """Исполнение по точному уровню TP/SL."""
        trade_info = self.trade_data.get(trade.id)
        if trade_info is None:
            return proposed_rate

        if exit_tag in ("TP_LONG", "TP_SHORT"):
            tp = trade_info.get("take_level")
            if tp is not None:
                return float(tp)
        elif exit_tag in ("SL_LONG", "SL_SHORT"):
            sl = trade_info.get("stop_level")
            if sl is not None:
                return float(sl)

        return proposed_rate

    # ================================================================
    #  ОЧИСТКА
    # ================================================================

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        """Очистка устаревших временных ключей."""
        keys_to_remove = [
            key for key in self.trade_data
            if isinstance(key, str) and "_" in key
            and self._is_expired_key(key, current_time)
        ]
        for key in keys_to_remove:
            self.trade_data.pop(key, None)

    def _is_expired_key(self, key: str, current_time: datetime) -> bool:
        """Проверка устаревшего временного ключа (> 1 час)."""
        try:
            timestamp = float(key.split("_")[-1])
            return current_time.timestamp() - timestamp > 3600
        except (ValueError, IndexError):
            return False
