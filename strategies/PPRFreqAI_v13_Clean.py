"""
PPRFreqAI_v13_Clean — Model-first архитектура с FL-validated feature set
=========================================================================

Концепция: максимальное качество модели, без PPR-bias в обучении.
Паттерны (PPR/PinBar/OutsideBar) добавляются позднее как entry points
поверх безубыточной модели.

Изменения от F05/F05_NoLA:
1. Feature set = 11 FL_noms-validated (MODEL_LAB вердикт, все perm > 0):
   4h_adx, ret_kurt_50, adx_14, dow_sin, 1d_vs_1h_atr_ratio,
   bb_width_50, vol_regime, hurst_50, dist_to_low_240,
   is_us, logret_lag_8
   + 5 cross-asset (rsi/atr/roc/ema_dist/ema_slope для BTC/ETH/SOL)
2. ВСЕ MTF фичи (4h, 1d) через resample + shift(1) — НЕТ lookahead
3. Таргет: TP=2×ATR / SL=1×ATR / N=12 (binary first-hit)
4. PPR sample_weight = 1.0 (равномерное обучение)
5. ML-only вход: любая свеча где &-tp > threshold
6. ATR SL/TP через order_filled (фикс Ошибки #26)

Identifier: f05_v13_clean
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

import logging

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import (
    DecimalParameter,
    IntParameter,
    IStrategy,
    stoploss_from_absolute,
)

logger = logging.getLogger(__name__)


def _hurst_rs(x: np.ndarray) -> float:
    """Hurst exponent через R/S statistic. <0.5 — mean-reverting, >0.5 — trending."""
    x = np.asarray(x, dtype=float)
    if len(x) < 20:
        return 0.5
    s = np.std(x)
    if s == 0:
        return 0.5
    mean = x.mean()
    z = np.cumsum(x - mean)
    r = z.max() - z.min()
    if r <= 0 or s <= 0:
        return 0.5
    return float(np.log(r / s) / np.log(len(x)))


class PPRFreqAI_v13_Clean(IStrategy):
    """Чистая ML-стратегия с FL-validated feature set."""

    timeframe = "1h"
    can_short = True
    process_only_new_candles = True
    use_exit_signal = True
    exit_profit_only = False
    startup_candle_count = 300  # max EMA period 200 + buffer

    stoploss = -0.10  # safety net (custom_stoploss применяет ATR)
    use_custom_stoploss = True
    trailing_stop = False

    order_types = {
        "entry": "limit",
        "exit": "market",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }

    ATR_SL_K: float = 1.0
    ATR_TP_K: float = 2.0
    EPS: float = 1e-9

    # Параметры
    min_win_prob_long  = DecimalParameter(0.40, 0.80, default=0.55, decimals=2, space="buy")
    min_win_prob_short = DecimalParameter(0.40, 0.80, default=0.55, decimals=2, space="buy")
    max_trade_hours    = IntParameter(8, 72, default=24, space="sell")

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.trade_data: dict = {}
        self.freqai_info = config.get("freqai", {})

    # ── LEVERAGE ──────────────────────────────────────────────────────────────

    def leverage(self, pair: str, current_time, current_rate: float,
                 proposed_leverage: float, max_leverage: float,
                 entry_tag, side: str, **kwargs) -> float:
        try:
            lev = float(self.config.get("freqai", {}).get("trade_leverage", 1.0))
        except Exception:
            lev = 1.0
        return min(lev, max_leverage)

    # ── FEATURE ENGINEERING: 5 cross-asset фичей (для BTC/ETH/SOL + main pair) ─

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        if dataframe.empty:
            return dataframe

        c = dataframe["close"]; eps = self.EPS
        ema20 = ta.EMA(dataframe, timeperiod=20)
        ema50 = ta.EMA(dataframe, timeperiod=50)

        dataframe["%-rsi_14"]      = (ta.RSI(dataframe, timeperiod=14) / 100.0)
        dataframe["%-atr_pct_14"]  = (ta.ATR(dataframe, timeperiod=14) / (c + eps)).clip(0.0, 0.1)
        dataframe["%-roc_12"]      = c.pct_change(12).clip(-0.3, 0.3).fillna(0.0)
        dataframe["%-ema20_dist"]  = ((c - ema20) / (c + eps)).clip(-0.15, 0.15)
        dataframe["%-ema50_slope"] = ((ema50 - ema50.shift(20)) / (ema50 + eps)).clip(-0.05, 0.05)

        return dataframe

    # ── FEATURE ENGINEERING: 11 FL_noms-validated main features ──────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """11 фич из FL_noms (MODEL_LAB) + atr14 для order_filled."""
        if dataframe.empty:
            return dataframe

        c = dataframe["close"]; h = dataframe["high"]; l = dataframe["low"]
        eps = self.EPS

        # ── 1. trend__adx_14 ────────────────────────────────────────────────
        dataframe["%-adx_14"] = (ta.ADX(dataframe, timeperiod=14) / 100.0).fillna(0.0)

        # ── 2. volatility__bb_width_50 ──────────────────────────────────────
        bb50 = ta.BBANDS(dataframe, timeperiod=50, nbdevup=2.0, nbdevdn=2.0)
        dataframe["%-bb_width_50"] = (
            (bb50["upperband"] - bb50["lowerband"]) / (bb50["middleband"] + eps)
        ).clip(0.0, 0.5)

        # ── 3-5. regime: ret_kurt_50, vol_regime, hurst_50 ──────────────────
        log_ret = np.log((c / c.shift(1)).replace(0, np.nan)).fillna(0.0)

        dataframe["%-ret_kurt_50"] = (
            log_ret.rolling(50, min_periods=20).kurt().fillna(0.0).clip(-10.0, 30.0)
        )

        short_vol = log_ret.rolling(10, min_periods=5).std()
        long_vol  = log_ret.rolling(100, min_periods=30).std()
        dataframe["%-vol_regime"] = (
            (short_vol / (long_vol + eps)).fillna(1.0).clip(0.0, 10.0)
        )

        dataframe["%-hurst_50"] = (
            log_ret.rolling(50, min_periods=20).apply(_hurst_rs, raw=True)
            .fillna(0.5).clip(0.0, 1.0)
        )

        # ── 6. returns__logret_lag_8 ────────────────────────────────────────
        dataframe["%-logret_lag_8"] = log_ret.shift(8).fillna(0.0).clip(-0.2, 0.2)

        # ── 7. swing_position__dist_to_low_240 ──────────────────────────────
        atr14 = ta.ATR(dataframe, timeperiod=14)
        rolling_low_240 = l.rolling(240, min_periods=60).min()
        dataframe["%-dist_to_low_240"] = (
            ((c - rolling_low_240) / (atr14 + eps)).fillna(0.0).clip(0.0, 60.0)
        )

        # ── 8-9. time: dow_sin, is_us ───────────────────────────────────────
        dow  = dataframe["date"].dt.dayofweek.astype(float)
        hour = dataframe["date"].dt.hour.astype(float)
        dataframe["%-dow_sin"] = np.sin(dow * 2.0 * np.pi / 7.0)
        dataframe["%-is_us"]   = ((hour >= 13) & (hour < 22)).astype(float)

        # ── 10-11. multi_timeframe: 4h_adx, 1d_vs_1h_atr_ratio ──────────────
        # 4h resample + shift(1) — НЕТ lookahead
        h4 = (
            dataframe[["date", "open", "high", "low", "close", "volume"]]
            .set_index("date").resample("4h")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna().shift(1).reset_index()
        )
        dataframe["%-4h_adx"] = 0.0
        if not h4.empty:
            h4_adx = ta.ADX(h4, timeperiod=14) / 100.0
            h4["adx_tmp"] = h4_adx.fillna(0.0)
            merged = pd.merge_asof(
                dataframe.sort_values("date"),
                h4[["date", "adx_tmp"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            dataframe["%-4h_adx"] = merged["adx_tmp"].fillna(0.0).clip(0.0, 1.0).values

        # 1d ATR с shift(1) для соотношения 1d/1h ATR
        d = (
            dataframe[["date", "open", "high", "low", "close", "volume"]]
            .set_index("date").resample("D")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna().shift(1).reset_index()
        )
        dataframe["%-1d_vs_1h_atr_ratio"] = 1.0
        if not d.empty:
            atr_1d = ta.ATR(d, timeperiod=14) / (d["close"] + eps)
            d["atr_1d_pct"] = atr_1d.fillna(0.0)
            merged_d = pd.merge_asof(
                dataframe.sort_values("date"),
                d[["date", "atr_1d_pct"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            atr_1h_pct = (atr14 / (c + eps)).fillna(0.0)
            ratio = merged_d["atr_1d_pct"].fillna(0.0).values / (atr_1h_pct.values + eps)
            dataframe["%-1d_vs_1h_atr_ratio"] = np.clip(ratio, 0.5, 20.0)

        # ── ATR14 для order_filled (не фича модели — обычная колонка) ──────
        dataframe["atr14"] = atr14

        return dataframe

    # ── FREQAI TARGET: TP=2×ATR / SL=1×ATR / N=12 binary first-hit ───────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        N = int(self.freqai_info.get("target_params", {}).get("N", 12))

        close = dataframe["close"].values
        high  = dataframe["high"].values
        low   = dataframe["low"].values
        atr   = ta.ATR(dataframe, timeperiod=14).values

        n_rows = len(close)
        lb_long  = np.full(n_rows, np.nan, dtype=np.float32)
        lb_short = np.full(n_rows, np.nan, dtype=np.float32)

        for i in range(n_rows - N):
            a = atr[i]
            if np.isnan(a) or a <= 0:
                continue
            entry = close[i]
            fh = high[i + 1:i + 1 + N]
            fl = low[i + 1:i + 1 + N]

            tp_l = np.where(fh >= entry + self.ATR_TP_K * a)[0]
            sl_l = np.where(fl <= entry - self.ATR_SL_K * a)[0]
            if len(tp_l) and len(sl_l):
                lb_long[i] = 1.0 if tp_l[0] < sl_l[0] else 0.0
            elif len(tp_l):
                lb_long[i] = 1.0
            else:
                lb_long[i] = 0.0

            tp_s = np.where(fl <= entry - self.ATR_TP_K * a)[0]
            sl_s = np.where(fh >= entry + self.ATR_SL_K * a)[0]
            if len(tp_s) and len(sl_s):
                lb_short[i] = 1.0 if tp_s[0] < sl_s[0] else 0.0
            elif len(tp_s):
                lb_short[i] = 1.0
            else:
                lb_short[i] = 0.0

        dataframe["&-tp_long"]  = lb_long
        dataframe["&-tp_short"] = lb_short
        return dataframe

    # ── populate_indicators: получает фичи + предсказания от FreqAI ──────────

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe
        dataframe = self.freqai.start(dataframe, metadata, self)
        return dataframe

    # ── ML-only вход (без паттерна) ──────────────────────────────────────────

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        thr_long  = float(self.min_win_prob_long.value)
        thr_short = float(self.min_win_prob_short.value)

        has_ml = (
            "&-tp_long" in dataframe.columns
            and "&-tp_short" in dataframe.columns
            and "do_predict" in dataframe.columns
        )
        if has_ml:
            dataframe.loc[
                (dataframe["&-tp_long"] > thr_long)
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                (dataframe["&-tp_short"] > thr_short)
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe  # выход через custom_stoploss + custom_exit

    # ── confirm_trade_entry: проверка ATR > 0 ─────────────────────────────────

    def confirm_trade_entry(
        self, pair: str, order_type: str, amount: float, rate: float,
        time_in_force: str, current_time, entry_tag: Optional[str] = None,
        side: str = "long", **kwargs,
    ) -> bool:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return False
        atr = float(df.iloc[-1].get("atr14", 0.0))
        return not (pd.isna(atr) or atr <= 0)

    # ── order_filled: ATR SL/TP от реальной цены входа ────────────────────────

    def order_filled(
        self, pair: str, trade: Any, order: Any, current_time: Any, **kwargs,
    ) -> None:
        side = "long" if not trade.is_short else "short"

        # Чистим висячие temp_keys
        for key in list(self.trade_data.keys()):
            if isinstance(key, str) and key.startswith(f"{pair}_{side}_"):
                del self.trade_data[key]

        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return
        atr = float(df.iloc[-1].get("atr14", 0.0))
        if pd.isna(atr) or atr <= 0:
            return

        entry_price = float(trade.open_rate)

        if side == "long":
            sl_price = entry_price - self.ATR_SL_K * atr
            tp_price = entry_price + self.ATR_TP_K * atr
        else:
            sl_price = entry_price + self.ATR_SL_K * atr
            tp_price = entry_price - self.ATR_TP_K * atr

        self.trade_data[trade.id] = {
            "entry_price": entry_price,
            "sl_price":    sl_price,
            "tp_price":    tp_price,
            "risk":        abs(entry_price - sl_price),
            "side":        side,
            "entry_time":  trade.open_date_utc,
        }

    # ── check_entry_timeout: 4h для лимитных ордеров ─────────────────────────

    def check_entry_timeout(
        self, pair: str, trade: Trade, order: Any, current_time: datetime,
        entry_tag: Optional[str] = None, **kwargs,
    ) -> bool:
        return (current_time - trade.open_date_utc).total_seconds() > 4 * 3600

    # ── custom_stoploss: ATR SL ───────────────────────────────────────────────

    def custom_stoploss(
        self, pair: str, trade: Trade, current_time: datetime,
        current_rate: float, current_profit: float, after_fill: bool = False,
        **kwargs,
    ) -> Optional[float]:
        info = self.trade_data.get(trade.id)
        if info is None:
            return None
        return stoploss_from_absolute(
            info["sl_price"],
            current_rate=current_rate,
            is_short=trade.is_short,
            leverage=trade.leverage,
        )

    # ── custom_exit: ATR TP + time exit ───────────────────────────────────────

    def custom_exit(
        self, pair: str, trade: Trade, current_time: datetime,
        current_rate: float, current_profit: float, **kwargs,
    ) -> Optional[str]:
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
