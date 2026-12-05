"""
ORBFreqAIStrategy_v7 — Opening Range Breakout + FreqAI, модификация A: Close Filter
==========================================================================
База: v6 (ORBFreqAIStrategy_v6) — всё идентично.
Изменение ТОЛЬКО в условии входа:

Модификация A — фильтр закрытия (Close Filter):
  v6: вход когда high > ny_range_high (пробой по wick)
  v7: вход когда high > ny_range_high И close > ny_range_high (закрытие за диапазоном)

Цель: убрать ложные пробои когда свеча прокалывает уровень wick, но закрывается обратно в диапазоне.
Ожидаем: меньше сделок, выше WR, меньше DD.

FreqAI-слой (идентично v6):
  Таргет: &-min_loss = (min(low[+1:+N+1]) - close) / range_size, clip[-4, 0]
  Вход в ЛОНГ:  pred > -1.0  И  pred > mean + std * ML_K
  Вход в ШОРТ:  pred < -1.0  И  pred < mean - std * ML_K
"""

from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy


class ORBFreqAIStrategy_v7(IStrategy):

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

    startup_candle_count: int = 1440
    process_only_new_candles = True

    NY_OPEN_H: int      = 9
    NY_OPEN_M: int      = 30
    RANGE_MINUTES: int  = 5
    SESSION_END_H: int  = 15   # сигналы только до 14:59 ET
    REWARD: float       = 2.0
    ENTRY_OFFSET: float = 0.0

    RANGE_MIN: float = 0.30
    RANGE_MAX: float = 100.0

    ignore_buying_expired_candle_after = 7200
    position_adjustment_enable = False

    ML_K: float = 0.5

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
    # FreqAI — feature engineering (идентично v6)
    # -----------------------------------------------------------------------

    def feature_engineering_expand_all(
        self,
        dataframe: DataFrame,
        period: int,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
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
        ВАЖНО: параметр metadata: dict обязателен, иначе FreqAI молча игнорирует метод.
        """
        return dataframe

    def feature_engineering_standard(
        self,
        dataframe: DataFrame,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        dataframe = self._ensure_base_columns(dataframe)

        dataframe["%-hour_et"]    = dataframe["_hour_et"]   / 23.0
        dataframe["%-weekday_et"] = dataframe["_weekday_et"] / 4.0

        minutes_since_open = (
            (dataframe["_hour_et"] - self.NY_OPEN_H) * 60
            + (dataframe["_minute_et"] - self.NY_OPEN_M)
        ).clip(lower=0)
        dataframe["%-time_since_open"] = minutes_since_open / 390.0

        dataframe["%-range_pct"] = dataframe["ny_range_pct"].fillna(0.0)

        if "ny_range_volume" in dataframe.columns:
            daily_sums    = dataframe.groupby("_date_et")["volume"].sum()
            daily_avg_14  = daily_sums.rolling(window=14, min_periods=1).mean()
            mapped        = dataframe["_date_et"].map(daily_avg_14)
            mapped        = mapped.where(mapped > 0, np.nan)
            dataframe["%-open_vol_ratio"] = (
                dataframe["ny_range_volume"] / mapped
            ).fillna(1.0)
        else:
            dataframe["%-open_vol_ratio"] = 1.0

        daily = (
            dataframe.groupby("_date_et")
            .agg(
                d_close = ("close", "last"),
                d_high  = ("high",  "max"),
                d_low   = ("low",   "min"),
            )
            .sort_index()
        )
        ema_20 = daily["d_close"].ewm(span=20, adjust=False).mean()
        daily["%-daily_trend_20"] = (daily["d_close"] / ema_20 - 1.0)
        daily["%-daily_mom_5"]    = daily["d_close"].pct_change(5)
        atr_14_daily = daily["d_close"].rolling(window=14, min_periods=1).std()
        atr_14_safe  = atr_14_daily.where(atr_14_daily > 0, np.nan)
        daily["%-dist_prev_high"] = (
            (daily["d_close"] - daily["d_high"].shift(1)) / atr_14_safe
        ).clip(-5.0, 5.0)
        daily["%-dist_prev_low"] = (
            (daily["d_close"] - daily["d_low"].shift(1)) / atr_14_safe
        ).clip(-5.0, 5.0)

        for col in ["%-daily_trend_20", "%-daily_mom_5",
                    "%-dist_prev_high", "%-dist_prev_low"]:
            dataframe[col] = dataframe["_date_et"].map(daily[col]).fillna(0.0)

        return dataframe

    # -----------------------------------------------------------------------
    # Таргет: максимальный убыток за N баров (идентично v6)
    # -----------------------------------------------------------------------

    def set_freqai_targets(
        self,
        dataframe: DataFrame,
        metadata: dict,
        **kwargs,
    ) -> DataFrame:
        """
        Таргет: максимальный убыток (min low) за следующие N баров от текущего close.
          &-min_loss = (min(low[+1:+N+1]) - close) / range_size, clip[-4, 0]

           0.0  → цена не падала (нет убытка)
          -0.5  → убыток 0.5R, SL не пробит
          -1.0  → цена коснулась OR low (1R = уровень SL для лонга)
          -2.0  → пробой SL на 1R вниз

        Вход в лонг: pred > -1.0  →  ожидаемый убыток < 1R  →  SL маловероятен.
        """
        dataframe = self._ensure_base_columns(dataframe)

        n = self.freqai_info["feature_parameters"]["label_period_candles"]

        range_size = (
            dataframe["ny_range_high"] - dataframe["ny_range_low"]
        ).replace(0, np.nan)

        # min(low[+1], low[+2], ..., low[+n]) — через reverse rolling trick
        low_arr  = dataframe["low"].values
        rev_min  = pd.Series(low_arr[::-1]).rolling(n, min_periods=1).min().values[::-1].copy()

        # Сдвигаем на 1 вперёд: исключаем текущий бар, включаем N будущих
        future_min_low = np.empty(len(low_arr))
        future_min_low[:-1] = rev_min[1:]
        future_min_low[-1]  = np.nan

        dataframe["&-min_loss"] = (
            (
                (pd.Series(future_min_low, index=dataframe.index) - dataframe["close"])
                / range_size
            )
            .clip(-4.0, 0.0)
            .fillna(0.0)
        )

        return dataframe

    # -----------------------------------------------------------------------
    # Базовая ORB-логика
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
        dataframe["_weekday_et"] = date_et.dt.dayofweek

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

        dataframe["ny_range_pct"]   = (
            (dataframe["ny_range_high"] - dataframe["ny_range_low"])
            / dataframe["ny_range_low"] * 100
        )
        dataframe["ny_range_valid"] = dataframe["ny_range_count"] >= self.RANGE_MINUTES
        dataframe["ny_range_mid"]   = (
            dataframe["ny_range_high"] + dataframe["ny_range_low"]
        ) / 2

        signal_window = (
            dataframe["ny_range_valid"]
            & (dataframe["_weekday_et"] < 5)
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

        # --- Модификация A: требуем ЗАКРЫТИЕ за диапазоном (не только wick) ---
        dataframe["_raw_long"] = (
            signal_window
            & (dataframe["high"]  > dataframe["ny_range_high"])   # wick пробил
            & (dataframe["close"] > dataframe["ny_range_high"])   # ← A: close выше range
            & (dataframe["high"].shift(1) <= dataframe["ny_range_high"])
        ).astype(int)

        dataframe["_raw_short"] = (
            signal_window
            & (dataframe["low"]   < dataframe["ny_range_low"])    # wick пробил
            & (dataframe["close"] < dataframe["ny_range_low"])    # ← A: close ниже range
            & (dataframe["low"].shift(1) >= dataframe["ny_range_low"])
        ).astype(int)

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

        dataframe = self.freqai.start(dataframe, metadata, self)

        return dataframe

    # -----------------------------------------------------------------------
    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        if dataframe.empty:
            return dataframe

        has_ml = (
            "&-min_loss"      in dataframe.columns
            and "&-min_loss_mean" in dataframe.columns
            and "&-min_loss_std"  in dataframe.columns
        )

        if has_ml:
            pred = dataframe["&-min_loss"]
            mean = dataframe["&-min_loss_mean"]
            std  = dataframe["&-min_loss_std"].replace(0, np.nan)

            # Лонг: ожидаемый убыток < 1R И выше среднего (малый drawdown)
            ml_long = (
                (pred > -1.0)
                & (pred > mean + std * self.ML_K)
                & (dataframe["do_predict"] == 1)
            )
            # Шорт: ожидается падение > 1R И ниже среднего (большой downmove)
            ml_short = (
                (pred < -1.0)
                & (pred < mean - std * self.ML_K)
                & (dataframe["do_predict"] == 1)
            )
        else:
            ml_long  = pd.Series(False, index=dataframe.index)
            ml_short = pd.Series(False, index=dataframe.index)

        dataframe.loc[
            dataframe["_first_long"]  & ml_long,
            ["enter_long",  "enter_tag"],
        ] = [1, "orb_long_cf"]   # cf = close filter

        dataframe.loc[
            dataframe["_first_short"] & ml_short,
            ["enter_short", "enter_tag"],
        ] = [1, "orb_short_cf"]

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

    def check_entry_timeout(
        self,
        pair: str,
        trade: Trade,
        order: dict,
        current_time: datetime,
        **kwargs,
    ) -> bool:
        ct_et = current_time.astimezone(ZoneInfo("America/New_York"))
        return (
            ct_et.hour >= 16
            or (current_time - trade.open_date_utc).total_seconds() > 7200
        )

    def _get_day_range(
        self, pair: str, trade: Trade
    ) -> tuple[Optional[float], Optional[float]]:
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

    def _compute_tp(self, pair: str, trade: Trade) -> Optional[float]:
        rh, rl = self._get_day_range(pair, trade)
        if rh is None:
            return None
        r = rh - rl
        return (
            trade.open_rate - self.REWARD * r
            if trade.is_short
            else trade.open_rate + self.REWARD * r
        )

    def _compute_sl(self, pair: str, trade: Trade) -> Optional[float]:
        rh, rl = self._get_day_range(pair, trade)
        if rh is None:
            return None
        return rl if not trade.is_short else rh

    def custom_exit(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> Optional[str]:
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

        tp = self._compute_tp(pair, trade)
        if tp is not None:
            if not trade.is_short and hi >= tp:
                return "tp_2r"
            if trade.is_short and lo <= tp:
                return "tp_2r"

        sl = self._compute_sl(pair, trade)
        if sl is not None:
            if not trade.is_short and lo <= sl:
                return "sl_range"
            if trade.is_short and hi >= sl:
                return "sl_range"

        return None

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
        if exit_tag == "tp_2r":
            tp = self._compute_tp(pair, trade)
            return tp if tp is not None else proposed_rate
        if exit_tag == "sl_range":
            sl = self._compute_sl(pair, trade)
            return sl if sl is not None else proposed_rate
        return proposed_rate
