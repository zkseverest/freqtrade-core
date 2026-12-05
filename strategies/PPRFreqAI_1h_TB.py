"""
PPRFreqAI_1h_TB — Price Pivot Reversal + FreqAI, Triple Barrier Target
=======================================================================

Паттерн PPR (Price Pivot Reversal), 3-свечной разворот:

  LONG (бычий):
    C0 (n-2): любая свеча  ← C0-агностичный
    C1 (n-1): медвежья + low(C1) < low(C0)  — новый локальный минимум
    C2 (n):   бычья + close(C2) > high(C1) + low(C2) >= low(C1)

  SHORT (медвежий):
    C0 (n-2): любая свеча
    C1 (n-1): бычья + high(C1) > high(C0)  — новый локальный максимум
    C2 (n):   медвежья + close(C2) < low(C1) + high(C2) <= high(C1)

Вход: лимитный ордер @ close(C2), таймаут 4h.
SL:   структурный — за prev_low (лонг) / prev_high (шорт) ± 0.1%.
TP:   entry ± risk × rr_ratio.
Хард-экзит: max_trade_hours (4–36h, шаг 4h).

Таргет ML — Triple Barrier (Лопес де Прадо):
  horizon  = 12 часов
  tp_pct   = +1.5%  (верхний барьер)
  sl_pct   = -1.0%  (нижний барьер)

  &-target_tb_12h:
    +1.0  — верхний барьер достигнут первым (buy/hold signal)
    -1.0  — нижний барьер достигнут первым (sell/short signal)
     0.0  — время вышло, цена в диапазоне (нейтральный исход)

Условия входа (populate_entry_trend):
  Лонг:  prediction > +min_confidence  (модель уверена в TP)
  Шорт:  prediction < -min_confidence  (модель уверена в SL → шортим)

Отличия от PPRFreqAI_1h (rolling-mean 5 таргетов):
  - Один таргет вместо 5
  - Учитывает path-dependency (какой барьер пробит первым)
  - min_confidence вместо min_return (диапазон [0.3, 0.8], дефолт 0.5)
  - SL проверяется ДО TP на каждой свече (пессимистичный подход)
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import DecimalParameter, IntParameter, IStrategy, stoploss_from_absolute

logger = logging.getLogger(__name__)


class PPRFreqAI_1h_TB(IStrategy):
    """PPR 3-свечной разворот + FreqAI Triple Barrier, 1h таймфрейм."""

    # ─────────────────────────────────────────────────────────────────────────
    # БАЗОВЫЕ ПАРАМЕТРЫ
    # ─────────────────────────────────────────────────────────────────────────

    timeframe = "1h"
    process_only_new_candles = True
    startup_candle_count: int = 200

    can_short = True
    position_adjustment_enable = False

    stoploss = -0.10
    minimal_roi = {"0": 100}

    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False
    use_custom_stoploss = True
    trailing_stop = False

    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }
    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    # ─────────────────────────────────────────────────────────────────────────
    # ПАРАМЕТРЫ СТРАТЕГИИ
    # ─────────────────────────────────────────────────────────────────────────

    SL_OFFSET: float = 0.001

    rr_ratio = DecimalParameter(1.5, 3.0, default=2.0, decimals=1, space="sell")

    # Порог уверенности модели: prediction > 0.5 → входим
    # При TB target в [-1, +1] значение 0.5 означает "модель на 75% уверена"
    min_confidence = DecimalParameter(0.3, 0.8, default=0.5, decimals=2, space="buy")

    max_trade_hours = IntParameter(
        low=4, high=36, default=28, step=4, space="sell", optimize=True, load=True
    )

    plot_config = {
        "main_plot": {},
        "subplots": {
            "PPR": {
                "ppr_long_mark":  {"color": "green", "type": "bar"},
                "ppr_short_mark": {"color": "red",   "type": "bar"},
            },
            "ML": {
                "&-target_tb_12h": {"color": "#ffa726"},
            },
        },
    }

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        self.trade_data: Dict[Any, Dict[str, Any]] = {}

    # ─────────────────────────────────────────────────────────────────────────
    # ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _supertrend(
        df: DataFrame, period: int = 10, mult: float = 3.0
    ) -> tuple[pd.Series, pd.Series]:
        """Векторизованный SuperTrend. Возвращает (line, direction): +1 бычий, -1 медвежий."""
        atr = ta.ATR(df, timeperiod=period)
        hl2 = (df["high"] + df["low"]) / 2.0

        upper_arr = (hl2 + mult * atr).values
        lower_arr = (hl2 - mult * atr).values
        closes    = df["close"].values
        n         = len(closes)

        st_vals  = np.full(n, np.nan, dtype=np.float64)
        dir_vals = np.zeros(n, dtype=np.float64)
        st_vals[0]  = lower_arr[0] if not np.isnan(lower_arr[0]) else 0.0
        dir_vals[0] = 1.0

        for i in range(1, n):
            if np.isnan(upper_arr[i]) or np.isnan(lower_arr[i]):
                st_vals[i]  = st_vals[i - 1]
                dir_vals[i] = dir_vals[i - 1]
                continue

            prev_st = st_vals[i - 1]
            if dir_vals[i - 1] == 1.0:
                curr = max(lower_arr[i], prev_st) if not np.isnan(prev_st) else lower_arr[i]
                if closes[i] >= curr:
                    st_vals[i], dir_vals[i] = curr, 1.0
                else:
                    st_vals[i], dir_vals[i] = upper_arr[i], -1.0
            else:
                curr = min(upper_arr[i], prev_st) if not np.isnan(prev_st) else upper_arr[i]
                if closes[i] <= curr:
                    st_vals[i], dir_vals[i] = curr, -1.0
                else:
                    st_vals[i], dir_vals[i] = lower_arr[i], 1.0

        return pd.Series(st_vals, index=df.index), pd.Series(dir_vals, index=df.index)

    # ─────────────────────────────────────────────────────────────────────────
    # ИНФОРМАЦИОННЫЕ ПАРЫ
    # ─────────────────────────────────────────────────────────────────────────

    def informative_pairs(self) -> list:
        """4h для всех пар — нужен в feature_engineering_standard."""
        return [(pair, "4h") for pair in self.dp.current_whitelist()]

    # ─────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING — expand_all / expand_basic (отключены)
    # ─────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        """Отключено: все фичи в feature_engineering_standard."""
        return dataframe

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Отключено: все фичи в feature_engineering_standard.
        ВАЖНО: сигнатура metadata: dict обязательна — без неё FreqAI молча игнорирует метод.
        """
        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING — standard (17 нормализованных признаков)
    # ─────────────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        17 нормализованных признаков — все relative/ratio, диапазон ≈ [-0.15, 0.15] или [0, 1].

        Тренд (4):        ema20_dist, ema_cross_20_50, supertrend_dir, 4h_trend
        Осцилляторы (4):  rsi_14, bb_pos_20, dist_vwap, ichi_tk_diff
        Волатильность (3): atr_pct_14, bb_width_20, 1d_atr_pct
        Объём (3):        vol_spike, close_pct, body_ratio
        Контекст (3):     hour_sin, hour_cos, ppr_c1_body
        """
        if dataframe.empty:
            return dataframe

        c   = dataframe["close"]
        eps = 1e-9

        # ── 1. ТРЕНД ─────────────────────────────────────────────────────────
        ema20 = ta.EMA(dataframe, timeperiod=20)
        ema50 = ta.EMA(dataframe, timeperiod=50)

        dataframe["%-ema20_dist"]      = ((c - ema20) / (c + eps)).clip(-0.15, 0.15)
        dataframe["%-ema_cross_20_50"] = ((ema20 - ema50) / (c + eps)).clip(-0.15, 0.15)
        _, st_dir = self._supertrend(dataframe, period=10, mult=3.0)
        dataframe["%-supertrend_dir"]  = st_dir

        pair  = metadata.get("pair", "")
        h4_df = self.dp.get_pair_dataframe(pair, "4h")
        if not h4_df.empty:
            h4     = h4_df.copy()
            h4_e20 = ta.EMA(h4, timeperiod=20)
            h4_e50 = ta.EMA(h4, timeperiod=50)
            h4["%-4h_trend"] = np.where(
                h4["close"] > h4_e20,
                np.where(h4["close"] > h4_e50, 1.0, 0.5),
                0.0,
            )
            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                h4[["date", "%-4h_trend"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            dataframe["%-4h_trend"] = dataframe["%-4h_trend"].fillna(0.0)
        else:
            dataframe["%-4h_trend"] = 0.0

        # ── 2. ОСЦИЛЛЯТОРЫ / MEAN-REVERSION ──────────────────────────────────
        dataframe["%-rsi_14"]    = ta.RSI(dataframe, timeperiod=14) / 100.0

        bb = ta.BBANDS(dataframe, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
        dataframe["%-bb_pos_20"] = (
            (c - bb["lowerband"]) / (bb["upperband"] - bb["lowerband"] + eps)
        ).clip(0.0, 1.0)

        typical = (dataframe["high"] + dataframe["low"] + c) / 3.0
        vwap20  = (
            (typical * dataframe["volume"]).rolling(20, min_periods=5).sum()
            / (dataframe["volume"].rolling(20, min_periods=5).sum() + eps)
        )
        dataframe["%-dist_vwap"]    = ((c - vwap20) / (c + eps)).clip(-0.15, 0.15)

        tenkan = (
            dataframe["high"].rolling(9).max() + dataframe["low"].rolling(9).min()
        ) / 2.0
        kijun  = (
            dataframe["high"].rolling(26).max() + dataframe["low"].rolling(26).min()
        ) / 2.0
        dataframe["%-ichi_tk_diff"] = ((tenkan - kijun) / (c + eps)).clip(-0.1, 0.1)

        # ── 3. ВОЛАТИЛЬНОСТЬ ──────────────────────────────────────────────────
        dataframe["%-atr_pct_14"]  = (ta.ATR(dataframe, timeperiod=14) / (c + eps)).clip(0.0, 0.1)

        dataframe["%-bb_width_20"] = (
            (bb["upperband"] - bb["lowerband"]) / (bb["middleband"] + eps)
        ).clip(0.0, 0.2)

        d = (
            dataframe[["date", "open", "high", "low", "close", "volume"]]
            .set_index("date").resample("D")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna().reset_index()
        )
        if not d.empty:
            d["%-1d_atr_pct"] = (
                ta.ATR(d, timeperiod=14) / (d["close"] + eps)
            ).clip(0.0, 0.15)
            dataframe = pd.merge_asof(
                dataframe.sort_values("date"),
                d[["date", "%-1d_atr_pct"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            dataframe["%-1d_atr_pct"] = dataframe["%-1d_atr_pct"].fillna(0.0)
        else:
            dataframe["%-1d_atr_pct"] = 0.0

        # ── 4. ОБЪЁМ / МИКРОСТРУКТУРА ─────────────────────────────────────────
        vol_ma20 = dataframe["volume"].rolling(20, min_periods=5).mean() + eps

        dataframe["%-vol_spike"]  = (dataframe["volume"] / vol_ma20).clip(0.0, 10.0)
        dataframe["%-close_pct"]  = dataframe["close"].pct_change().clip(-0.2, 0.2).fillna(0.0)

        candle_range = dataframe["high"] - dataframe["low"] + eps
        body         = abs(dataframe["close"] - dataframe["open"])
        dataframe["%-body_ratio"] = (body / candle_range).clip(0.0, 1.0)

        # ── 5. КОНТЕКСТ ───────────────────────────────────────────────────────
        hour = dataframe["date"].dt.hour.astype(float)
        dataframe["%-hour_sin"]    = np.sin(hour * 2.0 * np.pi / 24.0)
        dataframe["%-hour_cos"]    = np.cos(hour * 2.0 * np.pi / 24.0)

        c1_rng                     = dataframe["high"].shift(1) - dataframe["low"].shift(1) + eps
        c1_body                    = abs(dataframe["close"].shift(1) - dataframe["open"].shift(1))
        dataframe["%-ppr_c1_body"] = (c1_body / c1_rng).clip(0.0, 1.0)

        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # ТАРГЕТ: TRIPLE BARRIER (Лопес де Прадо)
    # ─────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Triple Barrier — учит модель различать path-dependency:

          horizon = 12 часов  (барьер времени)
          tp_pct  = +1.5%     (верхний барьер — берём прибыль)
          sl_pct  = -1.0%     (нижний барьер — режем убыток)

        Алгоритм на каждой свече i:
          1. Вычисляем TP/SL-цены от close[i]
          2. Идём вперёд j = 1..horizon:
             a. Если low[i+j] <= sl_price  → метка -1.0 (SL первым)
             b. Если high[i+j] >= tp_price → метка +1.0 (TP первым)
          3. Если за horizon свечей ни один не пробит → метка 0.0 (timeout)

        SL проверяется до TP: пессимистичный подход — «если в одну свечу
        и SL и TP, считаем что сначала пробило вниз».

        Последние `horizon` баров = NaN (FreqAI их сбросит автоматически).
        """
        horizon = 12
        tp_pct  = 0.015
        sl_pct  = 0.010

        closes = dataframe["close"].values
        highs  = dataframe["high"].values
        lows   = dataframe["low"].values
        n      = len(closes)

        tb = np.zeros(n, dtype=np.float64)

        for i in range(n - horizon):
            entry  = closes[i]
            tp_lvl = entry * (1.0 + tp_pct)
            sl_lvl = entry * (1.0 - sl_pct)

            for j in range(1, horizon + 1):
                if lows[i + j] <= sl_lvl:
                    tb[i] = -1.0
                    break
                if highs[i + j] >= tp_lvl:
                    tb[i] = 1.0
                    break
            # если break не случился → tb[i] остаётся 0.0 (timeout)

        tb[n - horizon:] = np.nan

        dataframe["&-target_tb_12h"] = tb
        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # ИНДИКАТОРЫ + PPR ПАТТЕРН
    # ─────────────────────────────────────────────────────────────────────────

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe

        dataframe["prev_high"]  = dataframe["high"].shift(1)
        dataframe["prev_low"]   = dataframe["low"].shift(1)
        dataframe["prev_open"]  = dataframe["open"].shift(1)
        dataframe["prev_close"] = dataframe["close"].shift(1)
        dataframe["prev2_high"] = dataframe["high"].shift(2)
        dataframe["prev2_low"]  = dataframe["low"].shift(2)

        dataframe["ppr_long"] = (
            (dataframe["prev_close"]  < dataframe["prev_open"])
            & (dataframe["prev_low"]  < dataframe["prev2_low"])
            & (dataframe["close"]     > dataframe["open"])
            & (dataframe["close"]     > dataframe["prev_high"])
            & (dataframe["low"]       >= dataframe["prev_low"])
        )

        dataframe["ppr_short"] = (
            (dataframe["prev_close"]  > dataframe["prev_open"])
            & (dataframe["prev_high"] > dataframe["prev2_high"])
            & (dataframe["close"]     < dataframe["open"])
            & (dataframe["close"]     < dataframe["prev_low"])
            & (dataframe["high"]      <= dataframe["prev_high"])
        )

        dataframe["ppr_long_mark"]  = np.where(dataframe["ppr_long"],  1, 0)
        dataframe["ppr_short_mark"] = np.where(dataframe["ppr_short"], 1, 0)

        dataframe = self.freqai.start(dataframe, metadata, self)
        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА / ВЫХОДА
    # ─────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Условия входа с Triple Barrier:
          Лонг:  ppr_long  + prediction > +min_confidence  → модель ждёт TP
          Шорт:  ppr_short + prediction < -min_confidence  → модель ждёт SL (шортим)

        Без ML (первые свечи): входим по чистому паттерну.
        """
        target = "&-target_tb_12h"
        has_ml = (
            target in dataframe.columns
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            thr = float(self.min_confidence.value)

            dataframe.loc[
                dataframe["ppr_long"]
                & (dataframe[target] > thr)
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1

            dataframe.loc[
                dataframe["ppr_short"]
                & (dataframe[target] < -thr)
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Выход управляется custom_stoploss (SL) и custom_exit (TP + time)."""
        dataframe["exit_long"]  = 0
        dataframe["exit_short"] = 0
        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # ЦЕНА ВХОДА: close(C2)
    # ─────────────────────────────────────────────────────────────────────────

    def custom_entry_price(
        self,
        pair: str,
        trade: Optional["Trade"],
        current_time: datetime,
        proposed_rate: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> float:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return proposed_rate
        return float(df.iloc[-1]["close"])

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
        **kwargs,
    ) -> bool:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return False

        last        = df.iloc[-1]
        entry_price = float(last["close"])

        if side == "long":
            sl_price = float(last["prev_low"])  * (1.0 - self.SL_OFFSET)
            risk     = entry_price - sl_price
            tp_price = entry_price + risk * self.rr_ratio.value
        else:
            sl_price = float(last["prev_high"]) * (1.0 + self.SL_OFFSET)
            risk     = sl_price - entry_price
            tp_price = entry_price - risk * self.rr_ratio.value

        if risk <= 0:
            return False

        temp_key = f"{pair}_{side}_{current_time.timestamp()}"
        self.trade_data[temp_key] = {
            "entry_price": entry_price,
            "sl_price":    sl_price,
            "tp_price":    tp_price,
            "risk":        risk,
            "side":        side,
            "entry_time":  None,
        }
        logger.info(
            "[PPRFreqAI_1h_TB] %s %s: entry=%.5f sl=%.5f tp=%.5f risk=%.5f",
            pair, side, entry_price, sl_price, tp_price, risk,
        )
        return True

    # ─────────────────────────────────────────────────────────────────────────
    # ТАЙМАУТ ОРДЕРА (4h)
    # ─────────────────────────────────────────────────────────────────────────

    def check_entry_timeout(
        self,
        pair: str,
        trade: "Trade",
        order: Any,
        current_time: datetime,
        entry_tag: Optional[str] = None,
        **kwargs,
    ) -> bool:
        return (current_time - trade.open_date_utc).total_seconds() > 4 * 3600

    # ─────────────────────────────────────────────────────────────────────────
    # ПЕРЕНОС ДАННЫХ ПОСЛЕ ИСПОЛНЕНИЯ ОРДЕРА
    # ─────────────────────────────────────────────────────────────────────────

    def order_filled(
        self,
        pair: str,
        trade: "Trade",
        order: Any,
        current_time: datetime,
        **kwargs,
    ) -> None:
        side = "long" if not trade.is_short else "short"
        for key, data in list(self.trade_data.items()):
            if isinstance(key, str) and key.startswith(f"{pair}_{side}_"):
                data["entry_time"] = trade.open_date_utc
                self.trade_data[trade.id] = data
                del self.trade_data[key]
                break

    # ─────────────────────────────────────────────────────────────────────────
    # СТРУКТУРНЫЙ СТОПЛОСС
    # ─────────────────────────────────────────────────────────────────────────

    def custom_stoploss(
        self,
        pair: str,
        trade: "Trade",
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        after_fill: bool,
        **kwargs,
    ) -> Optional[float]:
        """return None = применяем stoploss = -0.10 из конфига."""
        info = self.trade_data.get(trade.id)
        if info is None:
            return None

        return stoploss_from_absolute(
            info["sl_price"],
            current_rate=current_rate,
            is_short=trade.is_short,
            leverage=trade.leverage,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # ВЫХОД: TP + ХАРД-ЭКЗИТ ПО ВРЕМЕНИ
    # ─────────────────────────────────────────────────────────────────────────

    def custom_exit(
        self,
        pair: str,
        trade: "Trade",
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> Optional[str]:
        duration_h = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        if duration_h >= float(self.max_trade_hours.value):
            logger.info(
                "[PPRFreqAI_1h_TB] %s: time_exit после %.1fh (max=%dh)",
                pair, duration_h, self.max_trade_hours.value,
            )
            return "time_exit"

        info = self.trade_data.get(trade.id)
        if info is None:
            return None

        if info.get("entry_time"):
            if 0 < (current_time - info["entry_time"]).total_seconds() < 3600:
                return None

        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None

        last = df.iloc[-1]
        if not trade.is_short:
            if float(last["high"]) >= info["tp_price"]:
                return "tp_long"
        else:
            if float(last["low"]) <= info["tp_price"]:
                return "tp_short"

        return None

    # ─────────────────────────────────────────────────────────────────────────
    # ОЧИСТКА УСТАРЕВШИХ КЛЮЧЕЙ
    # ─────────────────────────────────────────────────────────────────────────

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        """Удаляем temp_key старше 86400 сек (24h)."""
        stale = [
            key for key in list(self.trade_data.keys())
            if isinstance(key, str)
            and current_time.timestamp() - float(key.rsplit("_", 1)[-1]) > 86400
        ]
        for key in stale:
            self.trade_data.pop(key, None)
