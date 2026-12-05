"""
PPRFreqAI_4h_v1 — PPR 4h + XGBoost Phase 1
============================================
Итерация 1 исследования PPR 4h с ML фильтром.

Таймфрейм: 4h (основной), FreqAI include_timeframes: ["4h", "1d"]
Модель: XGBoostRegressorMultiTarget (через конфиг)
Таргет: один &-ret_6h = rolling_mean(6) / close − 1 (горизонт 6 × 4h = 24h)
Идентификатор: ppr_4h_v1 (менять при смене фичей/таргетов/данных)

Архитектура фичей (~79 фичей):
  expand_all   (5 инд × 2 периода × 2 TF × 2 shift = 40):
    ADX, MFI, bb_width, bb_pos, ATR_pct
  expand_basic (8 фич × 2 TF × 2 shift = 32):
    volume_pct, body_ratio, upper/lower wick (базовая структура свечи)
    ppr_rev_vs_push_range — сила reversal vs push
    ppr_close_vs_push_mid — закрытие reversal в диапазоне push
    ppr_reversal_vol — объём разворотной свечи
    ppr_pre_push_trend — моментум перед push
  standard     (7 фич, без умножения):
    day_of_week, hour_of_day, is_weekend
    dist_vwap, regime, funding_cum_3d, btc_rel_ret_4h

Изменения vs PPRFreqAI_v5_M_T4_L2 (1h):
  - timeframe = "4h"
  - include_timeframes = ["4h", "1d"] (не 1h!)
  - set_freqai_targets: один таргет &-ret_6h вместо 5 таргетов
  - populate_entry_trend: фильтр по одному таргету
  - max_trade_hours = 336 (14 дней, без оптимизации в Phase 1)
  - check_entry_timeout = 16h (4 × 4h свечи)
  - feature_engineering_standard: только 4h base фичи без merge_asof старших ТФ
    (FreqAI авто расширяет expand_all/basic на ["4h","1d"] без lookahead)
  - startup_candle_count = 250 (EMA200 на 4h нужна для regime)

SL/TP логика: унаследована от PPRFreqAI_v5_M:
  - Вход: close(C2) 4h свечи
  - SL: prev_low(−0.1%) / prev_high(+0.1%)
  - TP: entry ± risk × rr_ratio

Критерии успеха Phase 1:
  - validation-rmse: U-форма или плато (не растёт с раунда 0, TensorBoard)
  - shuffle gap: real_rmse ≤ 0.80 × shuffle_rmse
  - ML улучшает Calmar PPRFreqAI_4h_Base на ≥30%
  - PPR-блок FI: суммарная важность ≥ 10% по всем таргетам

Конфиг: config_ppr_4h_v1.json
"""

from __future__ import annotations

import logging
from typing import Any, Optional
from datetime import datetime

import numpy as np
import pandas as pd
from pandas import DataFrame

import talib.abstract as ta

from freqtrade.strategy import DecimalParameter, IntParameter

from PPRFreqAI_v5_M_T4_L2 import PPRFreqAI_v5_M_T4_L2

logger = logging.getLogger(__name__)


class PPRFreqAI_4h_v1(PPRFreqAI_v5_M_T4_L2):
    """PPR 4h + XGBoost Phase 1 — верификация что ML находит сигнал на 4h TF."""

    timeframe = "4h"
    # EMA200 = 200 × 4h = 800h = 33 дня. Ichimoku(52) = 52 × 4h = 208h. Берём 250 для запаса.
    startup_candle_count: int = 250

    # Time exit: 24–336h (1–14 дней). В Phase 1 не оптимизируем — максимальный страховочный.
    max_trade_hours = IntParameter(
        low=24, high=336, default=336, step=24,
        space="sell", optimize=False, load=True,
    )

    # Порог для ML фильтра: входить если &-ret_6h > min_return (или < -min_return для short)
    min_return = DecimalParameter(
        0.001, 0.010, default=0.003, decimals=4, space="buy", optimize=False, load=True,
    )

    # ──────────────────────────────────────────────────────────────────────────
    # EXPAND ALL: только высокоинформативные периодические индикаторы
    # FreqAI умножит на [12, 24] × ["4h", "1d"] × [base, shift-1] = 40 фичей
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        5 индикаторов × 2 периода × 2 TF × 2 shift = 40 фичей.
        Не включаем RSI (дублирует bb_pos), dist_ema (слабый FI по C13 XGB).
        """
        if dataframe.empty:
            return dataframe

        dataframe[f"%-adx-{period}"]     = ta.ADX(dataframe, timeperiod=period)
        dataframe[f"%-mfi-{period}"]     = ta.MFI(dataframe, timeperiod=period)

        # Bollinger Bands по typical price (hlc3), std=2.2
        typical = (dataframe["high"] + dataframe["low"] + dataframe["close"]) / 3.0
        bb_mid   = typical.rolling(period).mean()
        bb_std   = typical.rolling(period).std(ddof=0)
        bb_upper = bb_mid + 2.2 * bb_std
        bb_lower = bb_mid - 2.2 * bb_std

        dataframe[f"%-bb_width-{period}"] = (
            (bb_upper - bb_lower) / (bb_mid + 1e-9)
        )
        dataframe[f"%-bb_pos-{period}"] = (
            (dataframe["close"] - bb_lower) / (bb_upper - bb_lower + 1e-9)
        ).clip(0.0, 1.0)

        dataframe[f"%-atr_pct-{period}"] = (
            ta.ATR(dataframe, timeperiod=period) / (dataframe["close"] + 1e-9)
        )

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # EXPAND BASIC: структура свечи + PPR-специфичные фичи
    # FreqAI умножит на ["4h", "1d"] × [base, shift-1] = 32 фичи
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        8 фичей × 2 TF × 2 shift = 32 фичи.

        Базовые (4 фичи):
          volume_pct, body_ratio, upper_wick_ratio, lower_wick_ratio

        PPR-специфичные (4 фичи) — описывают качество паттерна:
          ppr_rev_vs_push_range — reversal / push range (сила разворота)
          ppr_close_vs_push_mid — позиция закрытия reversal в диапазоне push
          ppr_reversal_vol      — объём reversal относительно SMA20
          ppr_pre_push_trend    — моментум цены перед push (C0→C1)
        """
        if dataframe.empty:
            return dataframe

        # ── Базовая структура свечи ────────────────────────────────────────────
        dataframe["%-volume_pct"] = (
            dataframe["volume"].pct_change()
        ).clip(-5.0, 5.0).fillna(0.0)

        rng  = dataframe["high"] - dataframe["low"] + 1e-9
        body = abs(dataframe["close"] - dataframe["open"])
        dataframe["%-body_ratio"] = (body / rng).clip(0.0, 1.0)

        dataframe["%-upper_wick_ratio"] = (
            (dataframe["high"] - dataframe[["close", "open"]].max(axis=1)) / rng
        ).clip(0.0, 1.0)

        dataframe["%-lower_wick_ratio"] = (
            (dataframe[["close", "open"]].min(axis=1) - dataframe["low"]) / rng
        ).clip(0.0, 1.0)

        # ── PPR-специфичные фичи ──────────────────────────────────────────────
        # C1 = shift(1) = push свеча; C0 = текущая = reversal свеча

        c1_high  = dataframe["high"].shift(1)
        c1_low   = dataframe["low"].shift(1)
        c1_close = dataframe["close"].shift(1)
        c2_close = dataframe["close"].shift(2)  # свеча перед push
        c1_rng   = c1_high - c1_low + 1e-9
        c0_rng   = dataframe["high"] - dataframe["low"] + 1e-9

        # Сила reversal относительно push: > 1 → reversal больше push (сильный сигнал)
        dataframe["%-ppr_rev_vs_push_range"] = (
            (c0_rng / c1_rng).clip(0.0, 5.0)
        )

        # Позиция закрытия reversal в диапазоне push:
        # 0.5 = закрылась на mid push, >0.5 = выше mid (бычий), <0 = ниже low push (очень бычий)
        c1_mid = (c1_high + c1_low) / 2.0
        dataframe["%-ppr_close_vs_push_mid"] = (
            (dataframe["close"] - c1_mid) / c1_rng
        ).clip(-2.0, 2.0)

        # Объём reversal vs SMA20: >1 = повышенный объём (подтверждение паттерна)
        vol_ma20 = dataframe["volume"].rolling(20, min_periods=5).mean() + 1e-9
        dataframe["%-ppr_reversal_vol"] = (
            dataframe["volume"] / vol_ma20
        ).clip(0.0, 10.0)

        # Моментум перед push: (C1_close − C2_close) / C2_close
        # > 0 = цена росла перед медвежьим push (перекупленность = реальный PPR)
        # < 0 = цена падала перед бычьим push (перепроданность = реальный PPR)
        dataframe["%-ppr_pre_push_trend"] = (
            (c1_close - c2_close) / (c2_close + 1e-9)
        ).clip(-0.2, 0.2).fillna(0.0)

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # FEATURE ENGINEERING STANDARD: 4h base TF фичи (без умножения на TF/shift)
    # Не использовать dp.get_pair_dataframe() для ["4h","1d"] — это делает FreqAI
    # ──────────────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        7 фичей для 4h базового TF, не расширяемых через FreqAI механизм.

        Блоки:
          1. Временны́е (3 фичи)
          2. VWAP (1 фича)
          3. Рыночный режим (1 фича)
          4. Funding rate (1 фича)
          5. BTC относительный доход (1 фича)
        """
        if dataframe.empty:
            return dataframe

        # ── 1. ВРЕМЕННЫ́Е ФИЧИ ─────────────────────────────────────────────────
        dataframe["%-day_of_week"] = dataframe["date"].dt.dayofweek / 6.0
        dataframe["%-hour_of_day"] = dataframe["date"].dt.hour / 23.0
        dataframe["%-is_weekend"]  = (
            dataframe["date"].dt.dayofweek.isin([5, 6]).astype(float)
        )

        # ── 2. VWAP (rolling 20 × 4h = 80h) ──────────────────────────────────
        typical_price = (
            dataframe["high"] + dataframe["low"] + dataframe["close"]
        ) / 3.0
        tp_vol = typical_price * dataframe["volume"]
        vwap_20 = tp_vol.rolling(20, min_periods=5).sum() / (
            dataframe["volume"].rolling(20, min_periods=5).sum() + 1e-9
        )
        dataframe["%-dist_vwap"] = (
            (dataframe["close"] - vwap_20) / (dataframe["close"] + 1e-9)
        ).clip(-0.2, 0.2)

        # ── 3. РЫНОЧНЫЙ РЕЖИМ ─────────────────────────────────────────────────
        # 0 = neutral (ADX≤25), 1 = bear (ADX>25 & close<EMA200),
        # 2 = bull (ADX>25 & close>EMA200), 3 = high vol (ATR_pct > P90)
        c = dataframe["close"]
        ema200   = ta.EMA(dataframe, timeperiod=200)
        adx14    = ta.ADX(dataframe, timeperiod=14)
        atr14    = ta.ATR(dataframe, timeperiod=14)
        atr_pct  = (atr14 / (c + 1e-9)).clip(0.0, 0.5)
        atr_p90  = atr_pct.rolling(200, min_periods=50).quantile(0.90)

        regime = pd.Series(0.0, index=dataframe.index)
        regime[(adx14 > 25) & (c > ema200)] = 2.0
        regime[(adx14 > 25) & (c < ema200)] = 1.0
        regime[atr_pct > atr_p90]           = 3.0
        dataframe["%-regime"] = regime

        # ── 4. FUNDING RATE ───────────────────────────────────────────────────
        # Накопленный за 3 дня: главный сигнал позиционирования рынка
        try:
            from freqtrade.enums import CandleType
            pair = metadata.get("pair", "")

            # Пробуем 1h funding_rate и merge_asof в 4h
            funding_df = self.dp.get_pair_dataframe(
                pair=pair, timeframe="1h",
                candle_type=CandleType.FUNDING_RATE,
            )
            if funding_df is not None and not funding_df.empty:
                fd = funding_df[["date", "open"]].copy()
                fd = fd.rename(columns={"open": "funding_rate"})
                fd["funding_rate"] = fd["funding_rate"].shift(1)  # no lookahead

                # Нормализация дат (убираем tzinfo для merge_asof)
                fd["date"] = pd.to_datetime(fd["date"])
                if fd["date"].dt.tz is not None:
                    fd["date"] = fd["date"].dt.tz_convert("UTC").dt.tz_localize(None)

                df_dates = pd.to_datetime(dataframe["date"])
                if df_dates.dt.tz is not None:
                    df_dates = df_dates.dt.tz_convert("UTC").dt.tz_localize(None)
                dataframe["_date_tmp"] = df_dates

                merged = pd.merge_asof(
                    dataframe.sort_values("_date_tmp"),
                    fd.sort_values("date").rename(columns={"date": "_date_tmp"}),
                    on="_date_tmp",
                    direction="backward",
                )
                merged = merged.sort_values("_date_tmp").reset_index(drop=True)
                dataframe = merged.drop(columns=["_date_tmp"])

                fr = dataframe["funding_rate"].fillna(0.0)
                # Накопленный за 3 дня: 9 × 8h-баров в сутки ≈ 72 1h-баров
                # Но мы мёрджим в 4h → используем rolling(9) из предположения ~9 funding-событий в 3 дня
                dataframe["%-funding_cum_3d"] = fr.rolling(9, min_periods=1).sum()
                dataframe = dataframe.drop(columns=["funding_rate"])
            else:
                dataframe["%-funding_cum_3d"] = 0.0

        except Exception as e:
            logger.warning("[4h_v1] Funding rate ошибка: %s", e)
            dataframe["%-funding_cum_3d"] = 0.0

        # ── 5. BTC ОТНОСИТЕЛЬНЫЙ ДОХОД (4h) ───────────────────────────────────
        # pct_change BTC за последнюю 4h свечу (shift(1) = без lookahead)
        # Для BTC пары = 0 (VarianceThreshold уберёт как константу)
        try:
            pair = metadata.get("pair", "")
            if pair != "BTC/USDT:USDT":
                btc_df = self.dp.get_pair_dataframe("BTC/USDT:USDT", "4h")
                if btc_df is not None and not btc_df.empty:
                    btc_df = btc_df[["date", "close"]].copy()
                    btc_df["btc_ret_4h"] = btc_df["close"].pct_change().shift(1)

                    btc_dates = pd.to_datetime(btc_df["date"])
                    if btc_dates.dt.tz is not None:
                        btc_dates = btc_dates.dt.tz_convert("UTC").dt.tz_localize(None)
                    btc_df["date"] = btc_dates

                    df_dates = pd.to_datetime(dataframe["date"])
                    if df_dates.dt.tz is not None:
                        df_dates = df_dates.dt.tz_convert("UTC").dt.tz_localize(None)
                    dataframe["_date_tmp"] = df_dates

                    merged = pd.merge_asof(
                        dataframe.sort_values("_date_tmp"),
                        btc_df[["date", "btc_ret_4h"]].rename(
                            columns={"date": "_date_tmp"}
                        ).sort_values("_date_tmp"),
                        on="_date_tmp",
                        direction="backward",
                    )
                    merged = merged.sort_values("_date_tmp").reset_index(drop=True)
                    dataframe = merged.drop(columns=["_date_tmp"])
                    dataframe["%-btc_rel_ret_4h"] = (
                        dataframe["btc_ret_4h"].fillna(0.0).clip(-0.3, 0.3)
                    )
                    dataframe = dataframe.drop(columns=["btc_ret_4h"])
                else:
                    dataframe["%-btc_rel_ret_4h"] = 0.0
            else:
                dataframe["%-btc_rel_ret_4h"] = 0.0
        except Exception as e:
            logger.warning("[4h_v1] btc_rel_ret ошибка: %s", e)
            dataframe["%-btc_rel_ret_4h"] = 0.0

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # ТАРГЕТЫ: один таргет для верификации
    # ──────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Phase 1: один таргет для верификации что ML вообще находит сигнал.

        &-ret_6h = rolling_mean(6) / close − 1
        Горизонт: 6 × 4h = 24h. label_period_candles = 6 в конфиге.

        Формула официального шаблона: стабильный тренд → высокое значение,
        разворот после движения → близко к нулю.
        """
        close = dataframe["close"]
        eps   = 1e-9

        dataframe["&-ret_6h"] = (
            close.shift(-6).rolling(6).mean() / (close + eps) - 1
        ).clip(-0.10, 0.10).fillna(0.0)

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # ИНДИКАТОРЫ + PPR ПАТТЕРН
    # ──────────────────────────────────────────────────────────────────────────

    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """PPR паттерн v5 (C0-агностичный) + freqai.start() ПОСЛЕДНИМ."""
        if dataframe.empty:
            return dataframe

        dataframe["prev_high"]   = dataframe["high"].shift(1)
        dataframe["prev_low"]    = dataframe["low"].shift(1)
        dataframe["prev_open"]   = dataframe["open"].shift(1)
        dataframe["prev_close"]  = dataframe["close"].shift(1)
        dataframe["prev2_high"]  = dataframe["high"].shift(2)
        dataframe["prev2_low"]   = dataframe["low"].shift(2)
        dataframe["prev2_open"]  = dataframe["open"].shift(2)
        dataframe["prev2_close"] = dataframe["close"].shift(2)

        # Бычий PPR v5 (C0-агностичный)
        dataframe["ppr_long"] = (
            (dataframe["prev_close"]  < dataframe["prev_open"])
            & (dataframe["prev_low"]   < dataframe["prev2_low"])
            & (dataframe["close"]      > dataframe["open"])
            & (dataframe["close"]      > dataframe["prev_high"])
            & (dataframe["low"]        >= dataframe["prev_low"])
        )

        # Медвежий PPR v5 (C0-агностичный)
        dataframe["ppr_short"] = (
            (dataframe["prev_close"]  > dataframe["prev_open"])
            & (dataframe["prev_high"] > dataframe["prev2_high"])
            & (dataframe["close"]     < dataframe["open"])
            & (dataframe["close"]     < dataframe["prev_low"])
            & (dataframe["high"]      <= dataframe["prev_high"])
        )

        dataframe["ppr_long_mark"]  = np.where(dataframe["ppr_long"],  1, 0)
        dataframe["ppr_short_mark"] = np.where(dataframe["ppr_short"], 1, 0)

        # FreqAI ПОСЛЕДНИМ
        dataframe = self.freqai.start(dataframe, metadata, self)

        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # СИГНАЛЫ ВХОДА
    # ──────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """PPR паттерн + ML фильтр по одному таргету &-ret_6h."""
        has_ml = (
            "&-ret_6h" in dataframe.columns
            and "do_predict" in dataframe.columns
        )
        thr = float(self.min_return.value)

        if has_ml:
            dataframe.loc[
                dataframe["ppr_long"]
                & (dataframe["&-ret_6h"] > thr)
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1
            dataframe.loc[
                dataframe["ppr_short"]
                & (dataframe["&-ret_6h"] < -thr)
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            # Без ML (fallback для отладки)
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe

    def populate_exit_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """Выход через custom_stoploss (SL) и custom_exit (TP + time)."""
        dataframe["exit_long"]  = 0
        dataframe["exit_short"] = 0
        return dataframe

    # ──────────────────────────────────────────────────────────────────────────
    # ТАЙМАУТ: 4 свечи × 4h = 16h
    # ──────────────────────────────────────────────────────────────────────────

    def check_entry_timeout(
        self,
        pair: str,
        trade: "Trade",
        order: Any,
        current_time: datetime,
        entry_tag: Optional[str] = None,
        **kwargs,
    ) -> bool:
        """Снимаем ордер через 4 свечи × 4h = 16h."""
        return (current_time - trade.open_date_utc).total_seconds() > 16 * 3600

    # ──────────────────────────────────────────────────────────────────────────
    # ВЫХОД: TP + TIME EXIT
    # ──────────────────────────────────────────────────────────────────────────

    def custom_exit(
        self,
        pair: str,
        trade: "Trade",
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> Optional[str]:
        """
        1. Time exit: сделка >= max_trade_hours → закрываем.
        2. TP: пропускаем проверку в первые 4h (одна 4h свеча) после входа.
        """
        duration_h = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        if duration_h >= float(self.max_trade_hours.value):
            logger.info(
                "[4h_v1] %s: time_exit after %.1fh (max=%dh)",
                pair, duration_h, self.max_trade_hours.value,
            )
            return "time_exit"

        info = self.trade_data.get(trade.id)
        if info is None:
            return None

        if info.get("entry_time"):
            if 0 < (current_time - info["entry_time"]).total_seconds() < 4 * 3600:
                return None

        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None

        c = df.iloc[-1]
        if not trade.is_short:
            if float(c["high"]) >= info["tp_price"]:
                return "tp_long"
        else:
            if float(c["low"]) <= info["tp_price"]:
                return "tp_short"

        return None

    def version(self) -> str:
        return "4h_v1_1.0"
