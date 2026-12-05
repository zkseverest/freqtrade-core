"""
ORBFreqAIStrategy — Opening Range Breakout + FreqAI фильтр v1 / 1m
===================================================================
Логика (базовая, идентична ORBStrategy v9):
 - Opening Range = первая 5-минутка (9:30–9:34 ET, 5 баров 1m)
 - Сигнал: ПЕРВАЯ свеча после 9:34, пробившая range_high/range_low фитилём
 - Лимитный вход точно на уровне границы диапазона
 - SL: sl_range на противоположной границе (custom_exit)
 - TP: tp_2r (2R от entry, custom_exit)
 - Выход по времени: session_end_1h на открытии 15:00 ET

FreqAI-слой:
 - Таргет: &-r_return = (close[+120] - close) / range_size, clip(-4, 4)
   Положительный → ожидается рост (лонг-благоприятно)
   Отрицательный → ожидается падение (шорт-благоприятно)
 - Вход только если предсказание проходит z-score фильтр:
   long : pred >  mean + std * ML_K
   short: pred <  mean - std * ML_K
 - Модель: LightGBMRegressor, train 14d / backtest 3d
"""

from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import DecimalParameter, IStrategy


class ORBFreqAIStrategy(IStrategy):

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

    stoploss             = -0.05   # фолбэк (emergency)
    use_custom_stoploss  = False
    minimal_roi          = {"0": 100.0}

    startup_candle_count: int = 1440  # 1 день 1m данных для формирования ORB
    process_only_new_candles = True

    # Параметры открывающего диапазона
    NY_OPEN_H: int      = 9
    NY_OPEN_M: int      = 30
    RANGE_MINUTES: int  = 5       # 9:30–9:34 ET = 5 баров 1m
    SESSION_END_H: int  = 16
    REWARD: float       = 2.0
    ENTRY_OFFSET: float = 0.0

    RANGE_MIN: float = 0.30   # нижняя граница ширины диапазона (%)
    RANGE_MAX: float = 100.0  # верхняя граница отключена

    ignore_buying_expired_candle_after = 7200

    position_adjustment_enable = False

    # Коэффициент z-score для ML-фильтра (порог входа)
    ML_K: float = 0.5

    # -----------------------------------------------------------------------
    # Вспомогательный метод: вычисляет ET-время и ORB-колонки если отсутствуют.
    # В бэктесте populate_indicators вызывается раньше FreqAI → колонки есть.
    # В live режиме FreqAI вызывает feature engineering на сырых данных напрямую.
    # -----------------------------------------------------------------------

    def _ensure_base_columns(self, dataframe: DataFrame) -> DataFrame:
        """Гарантирует наличие _hour_et, _date_et, ny_range_* для feature engineering."""
        if "_hour_et" not in dataframe.columns:
            from zoneinfo import ZoneInfo as _ZI
            tz_et = _ZI("America/New_York")
            date_et = (
                dataframe["date"].dt.tz_localize("UTC")
                if dataframe["date"].dt.tz is None
                else dataframe["date"]
            ).dt.tz_convert(tz_et)
            dataframe["_hour_et"]    = date_et.dt.hour
            dataframe["_minute_et"]  = date_et.dt.minute
            dataframe["_date_et"]    = date_et.dt.date.astype(str)
            dataframe["_weekday_et"] = date_et.dt.dayofweek

        if "ny_range_high" not in dataframe.columns:
            range_mask = (
                (dataframe["_hour_et"]   == self.NY_OPEN_H)
                & (dataframe["_minute_et"] >= self.NY_OPEN_M)
                & (dataframe["_minute_et"] <  self.NY_OPEN_M + self.RANGE_MINUTES)
            )
            daily = (
                dataframe[range_mask]
                .groupby("_date_et")
                .agg(
                    ny_range_high   = ("high",   "max"),
                    ny_range_low    = ("low",    "min"),
                    ny_range_count  = ("high",   "count"),
                    ny_range_volume = ("volume", "sum"),
                )
                .reset_index()
            )
            dataframe = (
                dataframe.merge(daily, on="_date_et", how="left")
                .sort_values("date")
                .reset_index(drop=True)
            )
            dataframe["ny_range_pct"] = (
                (dataframe["ny_range_high"] - dataframe["ny_range_low"])
                / dataframe["ny_range_low"] * 100
            )

        return dataframe

    # -----------------------------------------------------------------------
    # FreqAI — feature engineering
    # -----------------------------------------------------------------------

    def feature_engineering_expand_all(
        self,
        dataframe: DataFrame,
        period: int,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """
        Фичи, умножаемые на timeframes × indicator_periods_candles × corr_pairs.
        RSI, ADX — тренд и импульс (≈7% суммарно).
        ATR нормализован к цене → масштабонезависимость (≈11%).
        MFI и EMA_ratio удалены — суммарный вклад < 2% по FI.
        """
        dataframe["%-rsi-period"]     = ta.RSI(dataframe, timeperiod=period)
        dataframe["%-adx-period"]     = ta.ADX(dataframe, timeperiod=period)
        dataframe["%-atr_pct-period"] = (
            ta.ATR(dataframe, timeperiod=period) / dataframe["close"]
        )
        return dataframe

    def feature_engineering_expand_basic(
        self,
        dataframe: DataFrame,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """
        Метод намеренно пустой — candle body/wick и pct_change на 1m барах
        давали < 0.2% важности каждая. Дневной контекст добавлен в feature_engineering_standard.
        ВАЖНО: параметр metadata: dict обязателен, иначе FreqAI молча игнорирует метод.
        """
        return dataframe

    def feature_engineering_standard(
        self,
        dataframe: DataFrame,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """
        Фичи, которые НЕ расширяются автоматически — вызываются ОДИН раз.
        ORB-специфичные: размер диапазона, объём открытия, время суток/недели.
        """
        # В live режиме FreqAI вызывает этот метод без populate_indicators →
        # вычисляем необходимые колонки если их нет
        dataframe = self._ensure_base_columns(dataframe)

        # Время (нормализовано 0–1)
        dataframe["%-hour_et"]    = dataframe["_hour_et"]   / 23.0
        dataframe["%-weekday_et"] = dataframe["_weekday_et"] / 4.0  # 0=Пн, 4=Пт

        # Время с открытия сессии (в минутах, нормализовано к 6.5ч = 390 мин)
        minutes_since_open = (
            (dataframe["_hour_et"] - self.NY_OPEN_H) * 60
            + (dataframe["_minute_et"] - self.NY_OPEN_M)
        ).clip(lower=0)
        dataframe["%-time_since_open"] = minutes_since_open / 390.0

        # Размер opening range в процентах (уже есть в ny_range_pct, передаём в ML)
        dataframe["%-range_pct"] = dataframe["ny_range_pct"].fillna(0.0)

        # Отношение объёма открытия к среднему суточному объёму за 14 дней
        # Расчёт по уникальным датам (14 строк), а не по 1m-барам — предотвращает OOM (Ошибка #16)
        if "ny_range_volume" in dataframe.columns:
            daily_sums = dataframe.groupby("_date_et")["volume"].sum()
            daily_avg_14 = daily_sums.rolling(window=14, min_periods=1).mean()
            mapped = dataframe["_date_et"].map(daily_avg_14)
            mapped = mapped.where(mapped > 0, np.nan)
            dataframe["%-open_vol_ratio"] = (
                dataframe["ny_range_volume"] / mapped
            ).fillna(1.0)
        else:
            dataframe["%-open_vol_ratio"] = 1.0

        # -----------------------------------------------------------------
        # Дневной контекст рынка (агрегаты по дням, маппинг на 1m)
        # Все rolling-расчёты — по уникальным датам (14 строк), не по 1m-барам
        # -----------------------------------------------------------------
        daily = (
            dataframe.groupby("_date_et")
            .agg(
                d_close=("close", "last"),
                d_high=("high",   "max"),
                d_low=("low",     "min"),
            )
            .sort_index()
        )

        # 20-дневная EMA — тренд: положительный = бычий рынок
        ema_20 = daily["d_close"].ewm(span=20, adjust=False).mean()
        daily["%-daily_trend_20"] = (daily["d_close"] / ema_20 - 1.0)

        # 5-дневный momentum (дневной, не 1m)
        daily["%-daily_mom_5"] = daily["d_close"].pct_change(5)

        # Позиция цены закрытия дня относительно предыдущего дня (ATR-нормализация)
        atr_14_daily = daily["d_close"].rolling(window=14, min_periods=1).std()
        atr_14_safe  = atr_14_daily.where(atr_14_daily > 0, np.nan)

        prev_high = daily["d_high"].shift(1)
        prev_low  = daily["d_low"].shift(1)

        daily["%-dist_prev_high"] = (
            (daily["d_close"] - prev_high) / atr_14_safe
        ).clip(-5.0, 5.0)
        daily["%-dist_prev_low"] = (
            (daily["d_close"] - prev_low) / atr_14_safe
        ).clip(-5.0, 5.0)

        # Маппинг дневных значений обратно в 1m бары
        for col in ["%-daily_trend_20", "%-daily_mom_5",
                    "%-dist_prev_high", "%-dist_prev_low"]:
            dataframe[col] = dataframe["_date_et"].map(daily[col]).fillna(0.0)

        return dataframe

    def set_freqai_targets(
        self,
        dataframe: DataFrame,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """
        Таргет: нормализованный будущий доход за 120 баров (2ч на 1m).
        R-нормализация: делим на размер opening range.
        Положительный → ожидается рост.
        Отрицательный → ожидается падение.
        Клиппинг [-4, 4] = 4R максимум.
        """
        # Гарантируем наличие ny_range_high/low для нормализации таргета
        dataframe = self._ensure_base_columns(dataframe)

        n = self.freqai_info["feature_parameters"]["label_period_candles"]

        future_return = dataframe["close"].shift(-n) - dataframe["close"]

        range_size = (
            dataframe["ny_range_high"] - dataframe["ny_range_low"]
        ).replace(0, np.nan)

        dataframe["&-r_return"] = (
            (future_return / range_size)
            .clip(-4.0, 4.0)
            .fillna(0.0)
        )

        return dataframe

    # -----------------------------------------------------------------------
    # Базовая ORB-логика (идентична ORBStrategy v9)
    # -----------------------------------------------------------------------

    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        if dataframe.empty:
            return dataframe

        tz_et = ZoneInfo("America/New_York")
        date_et = (
            dataframe["date"].dt.tz_localize("UTC")
            if dataframe["date"].dt.tz is None
            else dataframe["date"]
        ).dt.tz_convert(tz_et)

        dataframe["_hour_et"]    = date_et.dt.hour
        dataframe["_minute_et"]  = date_et.dt.minute
        dataframe["_date_et"]    = date_et.dt.date.astype(str)
        dataframe["_weekday_et"] = date_et.dt.dayofweek  # 0=Пн, 5=Сб, 6=Вс

        # Opening Range = 9:30–9:34 ET (5 баров 1m)
        range_mask = (
            (dataframe["_hour_et"]   == self.NY_OPEN_H)
            & (dataframe["_minute_et"] >= self.NY_OPEN_M)
            & (dataframe["_minute_et"] <  self.NY_OPEN_M + self.RANGE_MINUTES)
        )

        daily = (
            dataframe[range_mask]
            .groupby("_date_et")
            .agg(
                ny_range_high   = ("high",   "max"),
                ny_range_low    = ("low",    "min"),
                ny_range_count  = ("high",   "count"),
                ny_range_volume = ("volume", "sum"),   # объём первых 5 минут
            )
            .reset_index()
        )

        dataframe = (
            dataframe.merge(daily, on="_date_et", how="left")
            .sort_values("date")
            .reset_index(drop=True)
        )

        dataframe["ny_range_pct"]   = (
            (dataframe["ny_range_high"] - dataframe["ny_range_low"])
            / dataframe["ny_range_low"] * 100
        )
        dataframe["ny_range_valid"] = dataframe["ny_range_count"] >= self.RANGE_MINUTES
        dataframe["ny_range_mid"]   = (
            dataframe["ny_range_high"] + dataframe["ny_range_low"]
        ) / 2

        # Окно сигналов: Пн–Пт, с 9:35 ET до 14:59 ET
        signal_window = (
            dataframe["ny_range_valid"]
            & (dataframe["_weekday_et"] < 5)  # только Пн–Пт
            & (
                (dataframe["_hour_et"] > self.NY_OPEN_H)
                | (
                    (dataframe["_hour_et"]   == self.NY_OPEN_H)
                    & (dataframe["_minute_et"] >= self.NY_OPEN_M + self.RANGE_MINUTES)
                )
            )
            & (dataframe["_hour_et"] < self.SESSION_END_H)
            & (dataframe["ny_range_pct"] >= self.RANGE_MIN)
        )

        # Пробой high/low (включая прокол фитилём)
        dataframe["_raw_long"] = (
            signal_window
            & (dataframe["high"] > dataframe["ny_range_high"])
            & (dataframe["high"].shift(1) <= dataframe["ny_range_high"])
        ).astype(int)

        dataframe["_raw_short"] = (
            signal_window
            & (dataframe["low"] < dataframe["ny_range_low"])
            & (dataframe["low"].shift(1) >= dataframe["ny_range_low"])
        ).astype(int)

        # Только ПЕРВЫЙ пробой за день (в одну сторону)
        dataframe["_long_cs"]  = dataframe.groupby("_date_et")["_raw_long"].cumsum()
        dataframe["_short_cs"] = dataframe.groupby("_date_et")["_raw_short"].cumsum()

        dataframe["_first_long"]  = (
            (dataframe["_raw_long"]  == 1)
            & (dataframe["_long_cs"]  == 1)
            & (dataframe["_short_cs"] == 0)
        )
        dataframe["_first_short"] = (
            (dataframe["_raw_short"] == 1)
            & (dataframe["_short_cs"] == 1)
            & (dataframe["_long_cs"]  == 0)
        )

        # FreqAI запускается ПОСЛЕДНИМ — после всех ORB-индикаторов
        dataframe = self.freqai.start(dataframe, metadata, self)

        return dataframe

    # -----------------------------------------------------------------------
    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        if dataframe.empty:
            return dataframe

        # Z-score ML-фильтр (если колонки присутствуют после freqai.start)
        has_ml = (
            "&-r_return" in dataframe.columns
            and "&-r_return_mean" in dataframe.columns
            and "&-r_return_std" in dataframe.columns
        )

        if has_ml:
            pred = dataframe["&-r_return"]
            mean = dataframe["&-r_return_mean"]
            std  = dataframe["&-r_return_std"]
            ml_long  = (
                (pred > mean + std * self.ML_K)
                & (dataframe["do_predict"] == 1)
            )
            ml_short = (
                (pred < mean - std * self.ML_K)
                & (dataframe["do_predict"] == 1)
            )
        else:
            # В отсутствие модели (первый запуск / холодный старт) — пропускаем все сделки
            ml_long  = pd.Series(False, index=dataframe.index)
            ml_short = pd.Series(False, index=dataframe.index)

        dataframe.loc[
            dataframe["_first_long"]  & ml_long,
            ["enter_long",  "enter_tag"],
        ] = [1, "orb_long_ml"]

        dataframe.loc[
            dataframe["_first_short"] & ml_short,
            ["enter_short", "enter_tag"],
        ] = [1, "orb_short_ml"]

        return dataframe

    def populate_exit_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        return dataframe

    # -----------------------------------------------------------------------
    def custom_entry_price(
        self,
        pair: str,
        trade: Optional[Trade],
        current_time: datetime,
        proposed_rate: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> float:
        """Лимит точно на уровне границы диапазона."""
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return proposed_rate

        last = dataframe.iloc[-1]

        if side == "long":
            rh = last.get("ny_range_high")
            if rh is not None and not pd.isna(rh):
                return float(rh) * (1.0 - self.ENTRY_OFFSET)
        else:
            rl = last.get("ny_range_low")
            if rl is not None and not pd.isna(rl):
                return float(rl) * (1.0 + self.ENTRY_OFFSET)

        return proposed_rate

    # -----------------------------------------------------------------------
    def check_entry_timeout(
        self,
        pair: str,
        trade: Trade,
        order: dict,
        current_time: datetime,
        **kwargs,
    ) -> bool:
        """Отменяем через 2 часа после сигнала или в конце сессии (16:00 ET)."""
        ct_et = current_time.astimezone(ZoneInfo("America/New_York"))
        return (
            ct_et.hour >= self.SESSION_END_H
            or (current_time - trade.open_date_utc).total_seconds() > 7200
        )

    # -----------------------------------------------------------------------
    def _get_day_range(
        self, pair: str, trade: Trade
    ) -> tuple[Optional[float], Optional[float]]:
        """Возвращает (range_high, range_low) дня открытия сделки или (None, None)."""
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return None, None

        open_ts = pd.Timestamp(trade.open_date_utc)
        if open_ts.tzinfo is None:
            open_ts = open_ts.tz_localize("UTC")
        open_et = open_ts.tz_convert(ZoneInfo("America/New_York")).date().isoformat()

        day = dataframe[dataframe["_date_et"] == open_et]
        if day.empty:
            return None, None

        rh = day["ny_range_high"].iloc[0]
        rl = day["ny_range_low"].iloc[0]
        if pd.isna(rh) or pd.isna(rl):
            return None, None

        return float(rh), float(rl)

    def _compute_tp(
        self, pair: str, trade: Trade
    ) -> Optional[float]:
        """TP = entry ± REWARD × range_size."""
        rh, rl = self._get_day_range(pair, trade)
        if rh is None:
            return None
        r = rh - rl
        return (
            trade.open_rate - self.REWARD * r
            if trade.is_short
            else trade.open_rate + self.REWARD * r
        )

    def _compute_sl(
        self, pair: str, trade: Trade
    ) -> Optional[float]:
        """SL = граница диапазона на противоположной стороне."""
        rh, rl = self._get_day_range(pair, trade)
        if rh is None:
            return None
        return rl if not trade.is_short else rh

    # -----------------------------------------------------------------------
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
        Выходы:
          - session_end_1h : открытие свечи 15:00 ET (последний час)
          - tp_2r          : прокол TP через high/low свечи
          - sl_range       : прокол SL через low/high свечи
        """
        ct = (
            current_time
            if current_time.tzinfo
            else current_time.replace(tzinfo=ZoneInfo("UTC"))
        )
        if ct.astimezone(ZoneInfo("America/New_York")).hour >= 15:
            return "session_end_1h"

        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return None

        last = dataframe.iloc[-1]
        hi, lo = float(last["high"]), float(last["low"])

        # TP — прокол уровня тейкпрофита
        tp = self._compute_tp(pair, trade)
        if tp is not None:
            if not trade.is_short and hi >= tp:
                return "tp_2r"
            if trade.is_short and lo <= tp:
                return "tp_2r"

        # SL — прокол границы диапазона
        sl = self._compute_sl(pair, trade)
        if sl is not None:
            if not trade.is_short and lo <= sl:
                return "sl_range"
            if trade.is_short and hi >= sl:
                return "sl_range"

        return None

    # -----------------------------------------------------------------------
    def custom_exit_price(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        proposed_rate: float,
        current_profit: float,
        exit_tag: Optional[str],
        **kwargs,
    ) -> float:
        """Лимитный выход точно на уровне TP или SL."""
        if exit_tag == "tp_2r":
            tp = self._compute_tp(pair, trade)
            return tp if tp is not None else proposed_rate
        if exit_tag == "sl_range":
            sl = self._compute_sl(pair, trade)
            return sl if sl is not None else proposed_rate
        return proposed_rate
