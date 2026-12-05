"""
PPRFreqAI_1h_ATR_FL — Feature Lab версия стратегии PPR на основе v9_filt.
==========================================================================

Архитектура v9_filt (2025-01 → 2026-05: PF 1.835, Calmar 137, DD 6.7%):
  Паттерн PPR + FreqAI ML-фильтр + структурный SL + TP=rr_ratio×risk
  XGBoostRegressorMultiTarget, sample_weight×5 на PPR-барах
  2 таргета: &-tp_long / &-tp_short (TP=2×ATR, SL=1×ATR, N=12h, binary)

Изменения в _FL версии (Feature Lab F02 REWORK3, T12, 2026-05-20):
  feature_engineering_expand_basic → 12 Feature Lab фич вместо 5 эмпирических:
    Volatility : realized_vol_60, realized_vol_10, gk_vol_30, bb_width_50
    Trend      : ema_spread_50_200
    Regime     : ret_kurt_50, ret_skew_50, trend_strength_100, hurst_50, vol_regime
    Momentum   : cci_28
    Returns    : logret_lag_8
  feature_engineering_standard → только PPR-структурные фичи (8 шт.)
  Таргет и конфиг идентичны v9_filt.

Бенчмарк для сравнения: v9_filt (identifier: ppr_1h_atr_v9_filt_lev10)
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


def _hurst_rs(x: np.ndarray) -> float:
    """Hurst через R/S. <0.5 mean-reverting, >0.5 trending."""
    if len(x) < 20:
        return np.nan
    s = np.std(x)
    if s == 0:
        return np.nan
    z = np.cumsum(x - x.mean())
    r = z.max() - z.min()
    return float(np.log(r / s) / np.log(len(x))) if s > 0 else np.nan


class PPRFreqAI_1h_ATR_FL(IStrategy):
    """PPR + FreqAI: Feature Lab v9_filt подверсия."""

    timeframe = "1h"
    process_only_new_candles = True
    startup_candle_count: int = 210  # +10 vs v9 из-за hurst_50 + trend_strength_100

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

    SL_OFFSET: float = 0.001

    rr_ratio            = DecimalParameter(1.5, 3.0, default=2.0, decimals=1, space="sell")
    min_win_prob_long   = DecimalParameter(0.50, 0.85, default=0.60, decimals=2, space="buy")
    min_win_prob_short  = DecimalParameter(0.50, 0.85, default=0.60, decimals=2, space="buy")
    max_trade_hours     = IntParameter(4, 36, default=28, step=4, space="sell")

    plot_config = {
        "main_plot": {},
        "subplots": {
            "PPR": {
                "ppr_long_mark":  {"color": "green", "type": "bar"},
                "ppr_short_mark": {"color": "red",   "type": "bar"},
            },
            "ML": {
                "&-tp_long":  {"color": "#1e88e5"},
                "&-tp_short": {"color": "#e53935"},
            },
        },
    }

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        self.trade_data: Dict[Any, Dict[str, Any]] = {}

    # ─────────────────────────────────────────────────────────────────────────
    # ИНФОРМАЦИОННЫЕ ПАРЫ
    # ─────────────────────────────────────────────────────────────────────────

    def informative_pairs(self) -> list:
        return []

    # ─────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING — expand_basic
    # 12 Feature Lab фич (F02 REWORK3, MODEL_LAB, top_perm=0.016, max_vif=8.77)
    # Вычисляются для main pair + каждой из include_corr_pairlist (BTC/ETH/SOL)
    # ─────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        12 Feature Lab фич — volatility, trend, regime, momentum, returns.
        Каждая фича получает пара-суффикс → cross-asset контекст BTC/ETH/SOL.

        ВАЖНО: сигнатура metadata: dict обязательна.
        """
        if dataframe.empty:
            return dataframe

        c   = dataframe["close"]
        h   = dataframe["high"]
        l   = dataframe["low"]
        o   = dataframe["open"]
        ret = c.pct_change()
        eps = 1e-9

        # ── 1. VOLATILITY ─────────────────────────────────────────────────────

        # Реализованная волатильность: rolling std log-returns
        dataframe["%-realized_vol_60"] = ret.rolling(60, min_periods=20).std().fillna(0.0)
        dataframe["%-realized_vol_10"] = ret.rolling(10, min_periods=5).std().fillna(0.0)

        # Garman-Klass estimator: диапазон + close/open компонент
        log_hl_sq = 0.5 * np.log((h / (l + eps)).clip(1e-9)) ** 2
        log_co_sq = (2 * np.log(2) - 1) * np.log((c / (o + eps)).clip(1e-9)) ** 2
        gk        = (log_hl_sq - log_co_sq).clip(lower=0.0)
        dataframe["%-gk_vol_30"] = np.sqrt(gk.rolling(30, min_periods=10).mean()).fillna(0.0)

        # Bollinger Band width, period 50
        bb50 = ta.BBANDS(dataframe, timeperiod=50, nbdevup=2.0, nbdevdn=2.0)
        if bb50 is not None:
            dataframe["%-bb_width_50"] = (
                (bb50["upperband"] - bb50["lowerband"]) / (c + eps)
            ).clip(0.0, 0.5).fillna(0.0)
        else:
            dataframe["%-bb_width_50"] = 0.0

        # ── 2. TREND ──────────────────────────────────────────────────────────

        # EMA spread 50-200: (EMA50 - EMA200) / close — долгосрочный тренд
        ema50  = ta.EMA(dataframe, timeperiod=50)
        ema200 = ta.EMA(dataframe, timeperiod=200)
        dataframe["%-ema_spread_50_200"] = (
            (ema50 - ema200) / (c + eps)
        ).clip(-0.3, 0.3).fillna(0.0)

        # ── 3. REGIME ─────────────────────────────────────────────────────────

        # Return kurtosis и skewness — жирные хвосты и асимметрия
        dataframe["%-ret_kurt_50"] = ret.rolling(50, min_periods=20).kurt().fillna(0.0).clip(-10.0, 10.0)
        dataframe["%-ret_skew_50"] = ret.rolling(50, min_periods=20).skew().fillna(0.0).clip(-5.0, 5.0)

        # Trend strength: slope EMA100 нормированный
        ema100 = ta.EMA(dataframe, timeperiod=100)
        ema100_prev = ema100.shift(50)
        dataframe["%-trend_strength_100"] = (
            (ema100 - ema100_prev) / (ema100_prev + eps)
        ).clip(-0.1, 0.1).fillna(0.0)

        # Hurst exponent (R/S на 50 барах): <0.5 mean-reverting, >0.5 trending
        dataframe["%-hurst_50"] = (
            ret.rolling(50, min_periods=20).apply(_hurst_rs, raw=True)
        ).fillna(0.5)

        # Vol regime: short vol / long vol
        short_vol = ret.rolling(10, min_periods=5).std()
        long_vol  = ret.rolling(100, min_periods=30).std().replace(0.0, np.nan)
        dataframe["%-vol_regime"] = (short_vol / long_vol).clip(0.0, 5.0).fillna(1.0)

        # ── 4. MOMENTUM ───────────────────────────────────────────────────────

        # CCI 28: Commodity Channel Index
        dataframe["%-cci_28"] = (ta.CCI(dataframe, timeperiod=28) / 200.0).clip(-2.0, 2.0).fillna(0.0)

        # ── 5. RETURNS ────────────────────────────────────────────────────────

        # Log-return лаговый 8h
        dataframe["%-logret_lag_8"] = np.log(c / (c.shift(8) + eps)).clip(-0.2, 0.2).fillna(0.0)

        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING — standard (PPR-структурные фичи, только main pair)
    # ─────────────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        PPR-структурные фичи — критичны для механизма sample_weight×5.
        Только main pair, не cross-asset.
        """
        if dataframe.empty:
            return dataframe

        c   = dataframe["close"]
        h   = dataframe["high"]
        l   = dataframe["low"]
        o   = dataframe["open"]
        eps = 1e-9

        prev_close = c.shift(1)
        prev_open  = o.shift(1)
        prev_high  = h.shift(1)
        prev_low   = l.shift(1)
        prev2_high = h.shift(2)
        prev2_low  = l.shift(2)

        # PPR маркеры — обязательны для sample_weight механизма (патч XGBoost)
        ppr_long_mask  = (
            (prev_close < prev_open) & (prev_low < prev2_low)
            & (c > o) & (c > prev_high) & (l >= prev_low)
        )
        ppr_short_mask = (
            (prev_close > prev_open) & (prev_high > prev2_high)
            & (c < o) & (c < prev_low) & (h <= prev_high)
        )
        dataframe["%-ppr_long_mark"]  = ppr_long_mask.astype(float)
        dataframe["%-ppr_short_mark"] = ppr_short_mask.astype(float)

        # Сила пробоя reversal на C2
        c1_range = (prev_high - prev_low + eps)
        dataframe["%-ppr_reversal_close_long"]  = (
            (c - prev_high) / c1_range
        ).clip(-2.0, 2.0).fillna(0.0)
        dataframe["%-ppr_reversal_close_short"] = (
            (prev_low - c) / c1_range
        ).clip(-2.0, 2.0).fillna(0.0)

        # Свечная асимметрия C2: +1 bullish rejection, -1 bearish rejection
        candle_range = h - l + eps
        body_top     = np.maximum(c, o)
        body_bottom  = np.minimum(c, o)
        upper_wick   = (h - body_top).clip(lower=0.0)
        lower_wick   = (body_bottom - l).clip(lower=0.0)
        total_wicks  = upper_wick + lower_wick + eps
        dataframe["%-wick_asymmetry"] = ((lower_wick - upper_wick) / total_wicks).clip(-1.0, 1.0)

        # Тело свечи (0 = doji, 1 = marubozu)
        body = abs(c - o)
        dataframe["%-body_ratio"] = (body / candle_range).clip(0.0, 1.0)

        # Время суток — MI=0.068 в Feature Lab (топ по MI, хотя и не в финале perm)
        hour = dataframe["date"].dt.hour.astype(float)
        dataframe["%-hour_sin"] = np.sin(hour * 2.0 * np.pi / 24.0)
        dataframe["%-hour_cos"] = np.cos(hour * 2.0 * np.pi / 24.0)

        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # ТАРГЕТ — v9_filt стиль: 2 бинарных таргета
    # TP=2×ATR, SL=1×ATR, N=12h (идентично v9_filt gate_level=2)
    # ─────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        TP/SL First-Hit binary:
          &-tp_long  = 1.0 если high[t+1..t+12] >= close+2×ATR14 раньше low <= close-1×ATR14
          &-tp_short = 1.0 если low[t+1..t+12]  <= close-2×ATR14 раньше high >= close+1×ATR14
        Аналогично T12 atr_hit_21, N=12, TP_K=2.0, SL_K=1.0.
        """
        N     = 12
        TP_K  = 2.0
        SL_K  = 1.0

        close = dataframe["close"].values
        high  = dataframe["high"].values
        low   = dataframe["low"].values
        atr   = ta.ATR(dataframe, timeperiod=14).values

        n = len(close)
        lb_long  = np.full(n, 0.0, dtype=np.float32)
        lb_short = np.full(n, 0.0, dtype=np.float32)

        for i in range(n - N):
            a = atr[i]
            if np.isnan(a) or a <= 0:
                continue
            entry = close[i]
            fh = high[i + 1: i + 1 + N]
            fl = low [i + 1: i + 1 + N]

            # LONG
            tp_idx = np.where(fh >= entry + TP_K * a)[0]
            sl_idx = np.where(fl <= entry - SL_K * a)[0]
            if len(tp_idx):
                lb_long[i] = 1.0 if (not len(sl_idx) or tp_idx[0] < sl_idx[0]) else 0.0

            # SHORT
            tp_idx = np.where(fl <= entry - TP_K * a)[0]
            sl_idx = np.where(fh >= entry + SL_K * a)[0]
            if len(tp_idx):
                lb_short[i] = 1.0 if (not len(sl_idx) or tp_idx[0] < sl_idx[0]) else 0.0

        dataframe["&-tp_long"]  = lb_long
        dataframe["&-tp_short"] = lb_short
        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # ПЛЕЧО
    # ─────────────────────────────────────────────────────────────────────────

    def leverage(self, pair: str, current_time, current_rate: float,
                 proposed_leverage: float, max_leverage: float,
                 entry_tag, side: str, **kwargs) -> float:
        try:
            lev = float(self.config.get("freqai", {}).get("trade_leverage", 1.0))
        except Exception:
            lev = 1.0
        return min(lev, max_leverage)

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

        if self.config.get("freqai", {}).get("enabled", False):
            dataframe = self.freqai.start(dataframe, metadata, self)
        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ
    # ─────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        has_ml = (
            "&-tp_long" in dataframe.columns
            and "&-tp_short" in dataframe.columns
            and "do_predict" in dataframe.columns
        )
        if has_ml:
            thr_l = float(self.min_win_prob_long.value)
            thr_s = float(self.min_win_prob_short.value)
            dataframe.loc[
                dataframe["ppr_long"]
                & (dataframe["&-tp_long"]  > thr_l)
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"]
                & (dataframe["&-tp_short"] > thr_s)
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"]  = 0
        dataframe["exit_short"] = 0
        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # ЦЕНА ВХОДА
    # ─────────────────────────────────────────────────────────────────────────

    def custom_entry_price(self, pair: str, trade: Optional["Trade"],
                           current_time: datetime, proposed_rate: float,
                           entry_tag: Optional[str], side: str, **kwargs) -> float:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        return float(df.iloc[-1]["close"]) if not df.empty else proposed_rate

    def confirm_trade_entry(self, pair: str, order_type: str, amount: float,
                            rate: float, time_in_force: str, current_time: datetime,
                            entry_tag: Optional[str], side: str, **kwargs) -> bool:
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
            "entry_price": entry_price, "sl_price": sl_price,
            "tp_price": tp_price, "risk": risk, "side": side, "entry_time": None,
        }
        return True

    # ─────────────────────────────────────────────────────────────────────────
    # ТАЙМАУТ, ORDER_FILLED, SL, EXIT
    # ─────────────────────────────────────────────────────────────────────────

    def check_entry_timeout(self, pair: str, trade: "Trade", order: Any,
                            current_time: datetime, entry_tag: Optional[str] = None,
                            **kwargs) -> bool:
        return (current_time - trade.open_date_utc).total_seconds() > 4 * 3600

    def order_filled(self, pair: str, trade: "Trade", order: Any,
                     current_time: datetime, **kwargs) -> None:
        side = "long" if not trade.is_short else "short"
        for key, data in list(self.trade_data.items()):
            if isinstance(key, str) and key.startswith(f"{pair}_{side}_"):
                data["entry_time"] = trade.open_date_utc
                self.trade_data[trade.id] = data
                del self.trade_data[key]
                break

    def custom_stoploss(self, pair: str, trade: "Trade", current_time: datetime,
                        current_rate: float, current_profit: float,
                        after_fill: bool, **kwargs) -> Optional[float]:
        info = self.trade_data.get(trade.id)
        if info is None:
            return None
        return stoploss_from_absolute(
            info["sl_price"], current_rate=current_rate,
            is_short=trade.is_short, leverage=trade.leverage,
        )

    def custom_exit(self, pair: str, trade: "Trade", current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs) -> Optional[str]:
        duration_h = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        if duration_h >= float(self.max_trade_hours.value):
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

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        stale = [
            key for key in list(self.trade_data.keys())
            if isinstance(key, str)
            and current_time.timestamp() - float(key.rsplit("_", 1)[-1]) > 86400
        ]
        for key in stale:
            self.trade_data.pop(key, None)
