"""
PPRFreqAI_1h_ATR_F05 — PPR + FreqAI, Feature Lab F05 (31 пара, time group)
============================================================================

Наследует PPRFreqAI_1h_ATR (v11b).
Упрощён таргет: только TP=2×ATR / SL=1×ATR, N=12 → 2 таргета вместо 6.
Точное соответствие Feature Lab atr_hit_21 (TP_K=2.0, SL_K=1.0, horizon=12).

Новые фичи из Feature Lab batch F05 (31 пара, маска ppr_any):
  Тренд:        ema_spread_50_200 (12/31 пар), adx_28, dmn_28 (7/31)
  Momentum:     roc_20 (ранг 1 на BTC)
  Волатильность: realized_vol_60 (8/31)
  Режим:        autocorr_1_50 (9/31), ret_skew_50 (8/31)
  Время:        dom_sin (10/31), dow_sin (7/31),
                is_friday (9/31), is_sunday (7/31 — alt-coins)

Конфиг: config_ppr_1h_atr_f05_31p_bt.json
"""

from __future__ import annotations

import numpy as np
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_1h_ATR import PPRFreqAI_1h_ATR


class PPRFreqAI_1h_ATR_F05(PPRFreqAI_1h_ATR):
    """PPR 1h ATR — Feature Lab F05: time group + ema_spread + adx + regime."""

    # ─────────────────────────────────────────────────────────────────────────
    # ТАРГЕТ: простой TP=2×ATR / SL=1×ATR (соответствует FL atr_hit_21)
    # ─────────────────────────────────────────────────────────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """
        Простой бинарный таргет TP/SL first-hit:
          TP_long  = close + 2 × ATR14
          SL_long  = close − 1 × ATR14
          TP_short = close − 2 × ATR14
          SL_short = close + 1 × ATR14
          Горизонт N = 12 свечей (из target_params.N, default=12)

        Два таргета вместо шести — модель фокусируется на одном уровне RR 2:1.
        Полное соответствие Feature Lab: atr_hit_21(TP_K=2.0, SL_K=1.0, horizon=12).
        """
        N = int(self.freqai_info.get("target_params", {}).get("N", 12))

        close = dataframe["close"].values
        high  = dataframe["high"].values
        low   = dataframe["low"].values
        atr   = ta.ATR(dataframe, timeperiod=14).values

        n_rows  = len(close)
        lb_long  = np.full(n_rows, np.nan, dtype=np.float32)
        lb_short = np.full(n_rows, np.nan, dtype=np.float32)

        for i in range(n_rows - N):
            a = atr[i]
            if np.isnan(a) or a <= 0:
                continue

            entry = close[i]
            fh = high[i + 1:i + 1 + N]
            fl = low[i + 1:i + 1 + N]

            # LONG: TP = +2×ATR, SL = −1×ATR
            tp_l_idx = np.where(fh >= entry + 2.0 * a)[0]
            sl_l_idx = np.where(fl <= entry - 1.0 * a)[0]
            if len(tp_l_idx) and len(sl_l_idx):
                lb_long[i] = 1.0 if tp_l_idx[0] < sl_l_idx[0] else 0.0
            elif len(tp_l_idx):
                lb_long[i] = 1.0
            else:
                lb_long[i] = 0.0

            # SHORT: TP = −2×ATR, SL = +1×ATR
            tp_s_idx = np.where(fl <= entry - 2.0 * a)[0]
            sl_s_idx = np.where(fh >= entry + 1.0 * a)[0]
            if len(tp_s_idx) and len(sl_s_idx):
                lb_short[i] = 1.0 if tp_s_idx[0] < sl_s_idx[0] else 0.0
            elif len(tp_s_idx):
                lb_short[i] = 1.0
            else:
                lb_short[i] = 0.0

        dataframe["&-tp_long"]  = lb_long
        dataframe["&-tp_short"] = lb_short
        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # ВХОД: использует &-tp_long / &-tp_short (без суффикса _N)
    # ─────────────────────────────────────────────────────────────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        thr_long  = float(self.min_win_prob_long.value)
        thr_short = float(self.min_win_prob_short.value)

        has_ml = (
            "&-tp_long" in dataframe.columns
            and "&-tp_short" in dataframe.columns
            and "do_predict" in dataframe.columns
        )

        if has_ml:
            dataframe.loc[
                dataframe["ppr_long"]
                & (dataframe["&-tp_long"] > thr_long)
                & (dataframe["do_predict"] == 1),
                "enter_long",
            ] = 1

            dataframe.loc[
                dataframe["ppr_short"]
                & (dataframe["&-tp_short"] > thr_short)
                & (dataframe["do_predict"] == 1),
                "enter_short",
            ] = 1
        else:
            dataframe.loc[dataframe["ppr_long"],  "enter_long"]  = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1

        return dataframe

    # ─────────────────────────────────────────────────────────────────────────
    # ФИЧИ F05
    # ─────────────────────────────────────────────────────────────────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """F05 — добавляем фичи поверх базового набора (вызываем super())."""
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)

        if dataframe.empty:
            return dataframe

        c   = dataframe["close"]
        eps = 1e-9

        # ── F05-1: ТРЕНД — EMA spread 50/200 (12/31 пар) ────────────────────
        ema50  = ta.EMA(dataframe, timeperiod=50)
        ema200 = ta.EMA(dataframe, timeperiod=200)
        dataframe["%-ema_spread_50_200"] = (
            (ema50 - ema200) / (c + eps)
        ).clip(-0.2, 0.2)

        # ── F05-2: ТРЕНД — ADX 28 + DMN 28 (7/31 пар) ───────────────────────
        dataframe["%-adx_28"] = (ta.ADX(dataframe, timeperiod=28) / 100.0).fillna(0.0)
        dataframe["%-dmn_28"] = (ta.MINUS_DI(dataframe, timeperiod=28) / 100.0).fillna(0.0)

        # ── F05-3: MOMENTUM — ROC 20 (ранг 1 на BTC в F05) ──────────────────
        dataframe["%-roc_20"] = c.pct_change(20).clip(-0.5, 0.5).fillna(0.0)

        # ── F05-4: ВОЛАТИЛЬНОСТЬ — реализованная vol за 60 баров (8/31) ─────
        log_ret = np.log((c / c.shift(1)).replace(0, np.nan)).fillna(0.0)
        dataframe["%-realized_vol_60"] = (
            log_ret.rolling(60, min_periods=20).std()
            .fillna(0.0).clip(0.0, 0.1)
        )

        # ── F05-5: РЕЖИМ — автокорреляция лаг-1 за 50 баров (9/31) ─────────
        dataframe["%-autocorr_1_50"] = (
            log_ret.rolling(50, min_periods=20)
            .apply(lambda x: x.autocorr(lag=1) if len(x) > 10 else 0.0, raw=False)
            .fillna(0.0).clip(-1.0, 1.0)
        )

        # ── F05-6: РЕЖИМ — скос распределения возвратов за 50 баров (8/31) ──
        dataframe["%-ret_skew_50"] = (
            log_ret.rolling(50, min_periods=20).skew()
            .fillna(0.0).clip(-3.0, 3.0)
        )

        # ── F05-7: ВРЕМЯ — день месяца + день недели (10/31, 7/31) ──────────
        dom = dataframe["date"].dt.day.astype(float)
        dow = dataframe["date"].dt.dayofweek.astype(float)

        dataframe["%-dom_sin"]   = np.sin(dom * 2.0 * np.pi / 31.0)
        dataframe["%-dow_sin"]   = np.sin(dow * 2.0 * np.pi / 7.0)
        dataframe["%-is_friday"] = (dow == 4.0).astype(float)
        dataframe["%-is_sunday"] = (dow == 6.0).astype(float)

        return dataframe
