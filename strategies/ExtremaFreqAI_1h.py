"""
ExtremaFreqAI_1h — Local Extrema Regression + FreqAI, 16 фич из F03
====================================================================

Таргет: extrema_smoothed (T05 из Target Lab, MODEL_LAB 13/36 пар + 31/31 в F03).

  Логика таргета (target_lab/targets/extrema_smoothed.py):
    1. argrelextrema находит локальные минимумы/максимумы по low/high
       в окне ±ORDER баров.
    2. Метки: local_min → -1, local_max → +1, остальные → 0.
    3. Gaussian smoothing (σ = ORDER/4) размазывает сигнал плавно вокруг.
    4. Нормализация на [-1, +1].

  Семантика:
    target < -0.5 → "близко к локальному минимуму" → ЛОНГ
    target > +0.5 → "близко к локальному максимуму" → ШОРТ
    |target| < 0.5 → нейтрально

  В стратегии используется ОДИН signed regress-target [-1, +1]:
    &-extrema = extrema_smoothed.compute(...)
  Distribution симметрична — модель учит единую функцию для лонг/шорт без bias.
  (Раньше были два clip-target &-extrema_long/short, но max predict_short<0.3 из-за
   distribution skew → шорты никогда не входили. Signed target снимает проблему.)

Вход:
  enter_long  = (&-extrema_pred < -extrema_threshold) & do_predict
  enter_short = (&-extrema_pred > +extrema_threshold) & do_predict
  Ордер: MARKET @ open следующей свечи.

Стоп: за экстремумом сигнальной свечи
  LONG:  SL = low(signal_candle)  × (1 - SL_OFFSET)
  SHORT: SL = high(signal_candle) × (1 + SL_OFFSET)

TP: entry ± 2 × ATR(14, signal_candle)
Time exit: max_trade_hours (default 28h, как в PPRFreqAI_1h_ATR)

Фичи (16, отобраны в Feature Lab F03 на 31 паре):
  cum_ret_5, roc_10, dmn_14, macd_hist, streak, mfi_28, dist_to_low_8,
  willr_28, logret_lag_3, logret_lag_5, mfi_14, dist_to_low_16,
  hours_to_friday_8utc, logret_lag_2, cum_ret_50, dist_to_high_24

Параметры таргета: order=12, time_stop=24h (компромисс по T05).
Маска: always_on — нет паттерна, модель торгует на всех барах.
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


class ExtremaFreqAI_1h(IStrategy):
    """Local extrema regressor + FreqAI XGBoost, 1h таймфрейм, 31 пара."""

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

    # MARKET вход по open следующей свечи, market стоп.
    order_types = {
        "entry": "market",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }
    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    # ─────────────────────────────────────────────────────────────────────────
    # ПАРАМЕТРЫ СТРАТЕГИИ
    # ─────────────────────────────────────────────────────────────────────────

    # Смещение стопа за экстремумом сигнальной свечи
    SL_OFFSET: float = 0.001

    # Множитель TP на ATR
    tp_atr_mult = DecimalParameter(1.5, 3.0, default=2.0, decimals=1, space="sell")

    # Единый симметричный порог для signed target [-1, +1]:
    #   predict < -threshold → ЛОНГ (модель видит локальный минимум)
    #   predict > +threshold → ШОРТ (модель видит локальный максимум)
    extrema_threshold = DecimalParameter(0.10, 0.70, default=0.30, decimals=2, space="buy")

    # Время удержания (по умолчанию 28h как в PPRFreqAI_1h_ATR)
    max_trade_hours = IntParameter(
        low=4, high=36, default=28, step=4, space="sell", optimize=True, load=True
    )

    plot_config = {
        "main_plot": {},
        "subplots": {
            "Extrema_pred": {
                "&-extrema": {"color": "#1e88e5"},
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
    # FEATURE ENGINEERING
    # ─────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        """Отключено: все фичи фиксированы в feature_engineering_standard."""
        return dataframe

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Отключено: все 16 фич из F03 фиксированы и вычисляются в standard.
        Сигнатура metadata: dict обязательна — без неё FreqAI молча игнорирует метод.
        """
        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING — standard (16 фич из F03 selected_features.yaml)
    # ─────────────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        16 фич отобраны Feature Lab F03 (батч 31 пары, freq_pct 32–100%):

          returns (5):       cum_ret_5, cum_ret_50, logret_lag_2/3/5
          momentum (2):      roc_10, willr_28
          trend (2):         dmn_14, macd_hist
          volume (2):        mfi_14, mfi_28
          microstructure (1): streak
          swing_position (3): dist_to_low_8, dist_to_low_16, dist_to_high_24
          time (1):          hours_to_friday_8utc

        Все нормализованы и clipped — стабильные ранги для XGBoost.
        """
        if dataframe.empty:
            return dataframe

        c   = dataframe["close"]
        h   = dataframe["high"]
        l   = dataframe["low"]
        o   = dataframe["open"]
        v   = dataframe["volume"]
        eps = 1e-9

        # ── RETURNS ──────────────────────────────────────────────────────────
        ret    = c.pct_change()
        logret = np.log(c / c.shift(1))

        dataframe["%-cum_ret_5"]   = c.pct_change(5).clip(-0.3, 0.3).fillna(0.0)
        dataframe["%-cum_ret_50"]  = c.pct_change(50).clip(-0.5, 0.5).fillna(0.0)
        dataframe["%-logret_lag_2"] = logret.shift(2).clip(-0.1, 0.1).fillna(0.0)
        dataframe["%-logret_lag_3"] = logret.shift(3).clip(-0.1, 0.1).fillna(0.0)
        dataframe["%-logret_lag_5"] = logret.shift(5).clip(-0.1, 0.1).fillna(0.0)

        # ── MOMENTUM ─────────────────────────────────────────────────────────
        dataframe["%-roc_10"]    = ta.ROC(dataframe, timeperiod=10).clip(-30.0, 30.0).fillna(0.0)
        dataframe["%-willr_28"]  = (
            ta.WILLR(dataframe, timeperiod=28) / 100.0
        ).clip(-1.0, 0.0).fillna(-0.5)

        # ── TREND ────────────────────────────────────────────────────────────
        # DMI- (компонент ADX): сила нисходящего давления
        dataframe["%-dmn_14"] = (
            ta.MINUS_DI(dataframe, timeperiod=14) / 100.0
        ).clip(0.0, 1.0).fillna(0.0)

        # MACD гистограмма (нормирована на цену)
        macd_df = ta.MACD(dataframe, fastperiod=12, slowperiod=26, signalperiod=9)
        dataframe["%-macd_hist"] = (
            macd_df["macdhist"] / (c + eps)
        ).clip(-0.05, 0.05).fillna(0.0)

        # ── VOLUME ───────────────────────────────────────────────────────────
        dataframe["%-mfi_14"] = (
            ta.MFI(dataframe, timeperiod=14) / 100.0
        ).clip(0.0, 1.0).fillna(0.5)
        dataframe["%-mfi_28"] = (
            ta.MFI(dataframe, timeperiod=28) / 100.0
        ).clip(0.0, 1.0).fillna(0.5)

        # ── MICROSTRUCTURE ───────────────────────────────────────────────────
        # Streak: накопленная серия однонаправленных свечей
        sign = np.sign(c - c.shift(1)).fillna(0)
        streak = sign.groupby((sign != sign.shift()).cumsum()).cumsum()
        dataframe["%-streak"] = streak.clip(-15.0, 15.0)

        # ── SWING POSITION (ATR-нормированные дистанции до rolling экстремумов)
        atr14 = (h - l).rolling(14, min_periods=5).mean() + eps

        # dist_to_low_8: расстояние до минимума за 8 баров, нормированное на ATR
        past_low_8 = l.rolling(9, min_periods=4).min()
        dataframe["%-dist_to_low_8"] = ((c - past_low_8) / atr14).clip(0.0, 30.0).fillna(0.0)

        # dist_to_low_16: то же на 16 баров
        past_low_16 = l.rolling(17, min_periods=6).min()
        dataframe["%-dist_to_low_16"] = ((c - past_low_16) / atr14).clip(0.0, 30.0).fillna(0.0)

        # dist_to_high_24: расстояние до максимума за 24 бара
        past_high_24 = h.rolling(25, min_periods=10).max()
        dataframe["%-dist_to_high_24"] = ((past_high_24 - c) / atr14).clip(0.0, 30.0).fillna(0.0)

        # ── TIME ─────────────────────────────────────────────────────────────
        # Часов до пятницы 8 UTC — недельный цикл криптовалют
        dt = dataframe["date"]
        # Пятница = weekday 4. Часов от начала текущей пятницы 8:00:
        #   target_hour = 4*24 + 8 = 104 (108-я ячейка недели от понедельника 00:00)
        weekday = dt.dt.weekday.astype(float)
        hour = dt.dt.hour.astype(float)
        hours_in_week = weekday * 24.0 + hour
        # 104 = пятница 8 UTC от понедельника 00 UTC
        diff = (104.0 - hours_in_week) % 168.0  # 0..168
        dataframe["%-hours_to_friday_8utc"] = (diff / 168.0).clip(0.0, 1.0)

        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # ТАРГЕТ: EXTREMA SMOOTHED (regression [-1, +1])
    # ─────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Extrema smoothed (T05 из Target Lab):
          1. argrelextrema по low (мин) / high (макс) в окне ±ORDER
          2. min → -1, max → +1, иначе 0
          3. gaussian_filter1d (σ = ORDER/4) — плавный сигнал вокруг экстремума
          4. Нормализация: pos и neg независимо на [-1, +1]

        Параметры через freqai.target_params:
          order: int    (default 12) — полуокно поиска экстремума
          (time_stop_h не используется в стратегии — учитывается max_trade_hours)

        ОДИН signed target [-1, +1]:
          &-extrema = -1 у локального минимума, +1 у локального максимума, 0 нейтр.
        """
        from scipy.signal import argrelextrema
        from scipy.ndimage import gaussian_filter1d

        _fp = self.freqai_info.get("target_params", {}) if hasattr(self, "freqai_info") else {}
        order = int(_fp.get("order", 12))

        lows  = dataframe["low"].values
        highs = dataframe["high"].values
        n     = len(dataframe)

        labels = np.zeros(n, dtype=float)
        min_idx = argrelextrema(lows,  np.less_equal,    order=order)[0]
        max_idx = argrelextrema(highs, np.greater_equal, order=order)[0]
        labels[min_idx] = -1.0
        labels[max_idx] = +1.0

        sigma = max(1.0, order / 4.0)
        labels_smooth = gaussian_filter1d(labels, sigma=sigma)

        # Независимая нормировка положительной и отрицательной частей до ±1
        pos = np.where(labels_smooth > 0, labels_smooth, 0.0)
        neg = np.where(labels_smooth < 0, labels_smooth, 0.0)
        max_pos = pos.max() if pos.size else 0.0
        min_neg = abs(neg.min()) if neg.size else 0.0
        if max_pos > 0:
            pos = pos / max_pos
        if min_neg > 0:
            neg = neg / min_neg
        extrema = pos + neg

        # Первые `order` баров невалидны для argrelextrema
        extrema[:order] = 0.0

        # ОДИН signed target [-1, +1] — симметричная distribution для лонг/шорт
        dataframe["&-extrema"] = extrema.astype(np.float32)

        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # LEVERAGE
    # ─────────────────────────────────────────────────────────────────────────

    def leverage(self, pair: str, current_time, current_rate: float,
                 proposed_leverage: float, max_leverage: float,
                 entry_tag, side: str, **kwargs) -> float:
        """Плечо читается из config.freqai.trade_leverage (default 1.0)."""
        try:
            lev = float(self.config.get("freqai", {}).get("trade_leverage", 1.0))
        except Exception:
            lev = 1.0
        return min(lev, max_leverage)

    # ─────────────────────────────────────────────────────────────────────────
    # ИНДИКАТОРЫ + FreqAI start
    # ─────────────────────────────────────────────────────────────────────────

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe

        # ATR14 для расчёта TP в confirm_trade_entry
        dataframe["atr14"] = ta.ATR(dataframe, timeperiod=14)

        if self.config.get("freqai", {}).get("enabled", False):
            dataframe = self.freqai.start(dataframe, metadata, self)
        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА / ВЫХОДА
    # ─────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Вход (signed target [-1, +1]):
          enter_long  = (&-extrema < -extrema_threshold) & do_predict
          enter_short = (&-extrema > +extrema_threshold) & do_predict
        """
        has_ml = (
            "&-extrema" in dataframe.columns
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            thr = float(self.extrema_threshold.value)

            dataframe.loc[
                (dataframe["&-extrema"] < -thr)
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1

            dataframe.loc[
                (dataframe["&-extrema"] > +thr)
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"]  = 0
        dataframe["exit_short"] = 0
        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # ВХОД: MARKET @ open следующей свечи
    # SL = за экстремумом сигнальной свечи
    # TP = entry ± tp_atr_mult × ATR14(signal)
    # ─────────────────────────────────────────────────────────────────────────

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

        # Сигнальная свеча = последняя закрытая (df.iloc[-1] на момент сигнала).
        # Вход будет на open следующей свечи (market order Freqtrade исполнит на open).
        sig = df.iloc[-1]
        entry_price = float(rate)
        atr_sig     = float(sig.get("atr14", 0.0))

        if not np.isfinite(atr_sig) or atr_sig <= 0:
            logger.warning(
                "[ExtremaFreqAI_1h] %s %s: невалидный ATR на сигнальной свече → отмена входа",
                pair, side,
            )
            return False

        # SL за экстремумом сигнальной свечи, но не ближе чем SL_OFFSET от entry
        # (защита от gap-сценариев: если open следующей свечи ушёл за экстремум).
        if side == "long":
            sl_struct = float(sig["low"])  * (1.0 - self.SL_OFFSET)
            sl_floor  = entry_price * (1.0 - self.SL_OFFSET)
            sl_price  = min(sl_struct, sl_floor)              # выбираем нижнюю границу
            tp_price  = entry_price + self.tp_atr_mult.value * atr_sig
            risk      = entry_price - sl_price
        else:
            sl_struct = float(sig["high"]) * (1.0 + self.SL_OFFSET)
            sl_floor  = entry_price * (1.0 + self.SL_OFFSET)
            sl_price  = max(sl_struct, sl_floor)              # выбираем верхнюю границу
            tp_price  = entry_price - self.tp_atr_mult.value * atr_sig
            risk      = sl_price - entry_price

        if risk <= 0:
            logger.warning(
                "[ExtremaFreqAI_1h] %s %s: risk<=0 (entry=%.5f sl=%.5f) → отмена",
                pair, side, entry_price, sl_price,
            )
            return False

        temp_key = f"{pair}_{side}_{current_time.timestamp()}"
        self.trade_data[temp_key] = {
            "entry_price": entry_price,
            "sl_price":    sl_price,
            "tp_price":    tp_price,
            "risk":        risk,
            "atr_signal":  atr_sig,
            "side":        side,
            "entry_time":  None,
        }
        logger.info(
            "[ExtremaFreqAI_1h] %s %s: entry=%.5f sl=%.5f tp=%.5f atr=%.5f risk=%.5f",
            pair, side, entry_price, sl_price, tp_price, atr_sig, risk,
        )
        return True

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
    # СТРУКТУРНЫЙ СТОПЛОСС (за экстремумом сигнальной свечи)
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
        """return None = применяем stoploss = -0.10 из конфига (fallback)."""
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
    # ВЫХОД: TP (high/low >= tp_price) + хард-экзит по времени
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
                "[ExtremaFreqAI_1h] %s: time_exit после %.1fh (max=%dh)",
                pair, duration_h, self.max_trade_hours.value,
            )
            return "time_exit"

        info = self.trade_data.get(trade.id)
        if info is None:
            return None

        # Защита от мгновенного выхода в первый час после входа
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
        """Удаляем temp_key старше 86400 сек (24h) — защита от зомби-ключей."""
        stale = [
            key for key in list(self.trade_data.keys())
            if isinstance(key, str)
            and current_time.timestamp() - float(key.rsplit("_", 1)[-1]) > 86400
        ]
        for key in stale:
            self.trade_data.pop(key, None)
