"""
PPRFreqAI_1h_ATR_v15 — НАСЛЕДНИК v9 (одиночный таргет) + Lookahead-fix + G3/G5/G7v2
======================================================================================

⚠️ АРХИТЕКТУРА: v15 наследует от v9:
   PPRFreqAI_1h_ATR_v15 → PPRFreqAI_1h_ATR (v9, 807 строк)

Таргет v9 — одиночный TP/SL First-Hit:
  &-tp_long   — P(TP первым за N свечей) для лонга
  &-tp_short  — P(TP первым за N свечей) для шорта
  N = freqai.target_params.N (12 в v13_baseline, 24 в winner)

Отличие от v14 (v11b, 3 таргета): v15 использует более простую архитектуру v9,
которую использует bot14/bot15 в production.

Изменения vs PPRFreqAI_1h_ATR (базовая v9):

1. ФИКС LOOKAHEAD (Ошибка #21):
   - %-4h_trend:    resample("4h") + shift(1) вместо dp.get_pair_dataframe
   - %-1d_atr_pct:  resample("D") + shift(1)
   - %-market_phase: resample("D") + shift(1)

2. ГРУППЫ ФИЧ через freqai.feature_groups:
   baseline  — 47 фич v9 (G3 Levels включены)
   levels    — G3: dist_week_high/low, bb_squeeze, keltner_position, round_number_dist
   day_levels — G5: prior_day_close/high/low dist, dist_day_high/low
   vol_regime_v2 — G7v2: vol_of_vol_20, vol_ratio_24_168, return_skew_50

3. ГОРИЗОНТ N из freqai.target_params.N (24 в winner, 36 в эксперименте).

Матрица v15 — 7 ранов (те же что v14, но с v9 одиночным таргетом).
"""

from __future__ import annotations

import os
from typing import Any, Dict, Set

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_1h_ATR import PPRFreqAI_1h_ATR   # v9, 807 строк

SPOT_DATA_DIR = "/freqtrade/user_data/data/binance_spot"


class PPRFreqAI_1h_ATR_v15(PPRFreqAI_1h_ATR):
    """v15: v9 одиночный таргет + lookahead-fix + G3/G5/G7v2."""

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        groups = self.config.get("freqai", {}).get("feature_groups", ["baseline", "levels"])
        self.feature_groups: Set[str] = set(groups)

    # ── informative_pairs: spot только через прямое чтение feather ───────────

    def informative_pairs(self) -> list:
        # 4h через resample — dp не используем (Ошибка #20)
        return [(p, "4h") for p in self.dp.current_whitelist()]

    @staticmethod
    def _load_spot_df(pair: str) -> pd.DataFrame:
        """Прямое чтение spot 1h OHLCV из feather. XMR делистнут → empty df."""
        spot_pair = pair.replace(":USDT", "").replace("/", "_")
        path = os.path.join(SPOT_DATA_DIR, f"{spot_pair}-1h.feather")
        if not os.path.exists(path):
            return pd.DataFrame()
        try:
            return pd.read_feather(path)
        except Exception:
            return pd.DataFrame()

    # ── feature_engineering_standard: lookahead-fix + новые группы ───────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        # 1. Базовые фичи v9 (47 фич)
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)

        if dataframe.empty:
            return dataframe

        eps = 1e-9
        c = dataframe["close"]
        h = dataframe["high"]
        l = dataframe["low"]
        atr14 = ta.ATR(dataframe, timeperiod=14)

        # ── ФИКС #1: %-4h_trend без lookahead ────────────────────────────────
        h4 = (
            dataframe[["date", "open", "high", "low", "close", "volume"]]
            .set_index("date").resample("4h")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna().shift(1).reset_index()
        )
        dataframe["%-4h_trend"] = 0.0
        if not h4.empty:
            h4_e20 = ta.EMA(h4, timeperiod=20)
            h4_e50 = ta.EMA(h4, timeperiod=50)
            h4["_tmp"] = np.where(
                h4["close"] > h4_e20,
                np.where(h4["close"] > h4_e50, 1.0, 0.5),
                0.0,
            )
            merged = pd.merge_asof(
                dataframe.sort_values("date"),
                h4[["date", "_tmp"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            dataframe["%-4h_trend"] = merged["_tmp"].fillna(0.0).values

        # ── ФИКС #2: %-1d_atr_pct без lookahead ──────────────────────────────
        d = (
            dataframe[["date", "open", "high", "low", "close", "volume"]]
            .set_index("date").resample("D")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna().shift(1).reset_index()
        )
        dataframe["%-1d_atr_pct"] = 0.0
        if not d.empty:
            d["_tmp"] = (ta.ATR(d, timeperiod=14) / (d["close"] + eps)).clip(0.0, 0.15)
            merged = pd.merge_asof(
                dataframe.sort_values("date"),
                d[["date", "_tmp"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            dataframe["%-1d_atr_pct"] = merged["_tmp"].fillna(0.0).values

        # ── ФИКС #3: %-market_phase без lookahead ────────────────────────────
        d_phase = (
            dataframe[["date", "close"]]
            .set_index("date").resample("D")
            .agg({"close": "last"}).dropna().shift(1).reset_index()
        )
        dataframe["%-market_phase"] = 0.0
        if len(d_phase) > 5:
            d_phase["ema200"] = d_phase["close"].ewm(span=200, min_periods=10).mean()
            d_phase["_tmp"] = np.where(
                d_phase["close"] > d_phase["ema200"], 1.0,
                np.where(d_phase["close"] < d_phase["ema200"], -1.0, 0.0)
            )
            merged = pd.merge_asof(
                dataframe.sort_values("date"),
                d_phase[["date", "_tmp"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            dataframe["%-market_phase"] = merged["_tmp"].fillna(0.0).values

        # ── G3: Levels (5 фич, только если "levels" в feature_groups) ────────
        if "levels" in self.feature_groups:
            w_high = h.rolling(168, min_periods=60).max()
            w_low  = l.rolling(168, min_periods=60).min()
            dataframe["%-dist_week_high"] = (
                (w_high - c) / (c + eps)
            ).clip(0.0, 0.5).fillna(0.0)
            dataframe["%-dist_week_low"] = (
                (c - w_low) / (c + eps)
            ).clip(0.0, 0.5).fillna(0.0)
            sma20 = c.rolling(20).mean()
            std20 = c.rolling(20).std()
            bb_up = sma20 + 2 * std20
            bb_dn = sma20 - 2 * std20
            bw = (bb_up - bb_dn) / (sma20 + eps)
            dataframe["%-bb_squeeze"] = (
                bw / (bw.rolling(120, min_periods=30).mean() + eps)
            ).clip(0.0, 3.0).fillna(1.0)
            atr20 = ta.ATR(dataframe, timeperiod=20)
            kc_mid = ta.EMA(dataframe, timeperiod=20)
            kc_up = kc_mid + 2.0 * atr20
            kc_dn = kc_mid - 2.0 * atr20
            dataframe["%-keltner_position"] = (
                (c - kc_dn) / (kc_up - kc_dn + eps)
            ).clip(0.0, 1.0).fillna(0.5)
            scale = 10 ** np.floor(np.log10(c.abs().replace(0.0, eps)))
            nearest = (c / scale).round() * scale
            dataframe["%-round_number_dist"] = (
                (c - nearest) / (atr14 + eps)
            ).clip(-3.0, 3.0).fillna(0.0)

        # ── G5: Day Levels (5 фич) ────────────────────────────────────────────
        if "day_levels" in self.feature_groups:
            dataframe["%-G5_dist_day_high"] = (
                (h.rolling(24, min_periods=12).max() - c) / (c + eps)
            ).clip(0.0, 0.2).fillna(0.0)
            dataframe["%-G5_dist_day_low"] = (
                (c - l.rolling(24, min_periods=12).min()) / (c + eps)
            ).clip(0.0, 0.2).fillna(0.0)

            d_lv = (
                dataframe[["date", "open", "high", "low", "close", "volume"]]
                .set_index("date").resample("D")
                .agg({"open": "first", "high": "max", "low": "min",
                      "close": "last", "volume": "sum"})
                .dropna().shift(1).reset_index()
            )
            for col in ["%-G5_prior_day_close_dist", "%-G5_prior_day_high_dist",
                        "%-G5_prior_day_low_dist"]:
                dataframe[col] = 0.0
            if not d_lv.empty:
                d_lv["date"] = d_lv["date"].astype(dataframe["date"].dtype)
                merged = pd.merge_asof(
                    dataframe.sort_values("date"),
                    d_lv[["date", "close", "high", "low"]]
                      .rename(columns={"close": "_c", "high": "_h", "low": "_l"})
                      .sort_values("date"),
                    on="date", direction="backward",
                ).sort_values("date").reset_index(drop=True)
                dataframe["%-G5_prior_day_close_dist"] = (
                    (c - merged["_c"]) / (atr14 + eps)
                ).clip(-15.0, 15.0).fillna(0.0)
                dataframe["%-G5_prior_day_high_dist"] = (
                    (merged["_h"] - c) / (atr14 + eps)
                ).clip(-15.0, 15.0).fillna(0.0)
                dataframe["%-G5_prior_day_low_dist"] = (
                    (c - merged["_l"]) / (atr14 + eps)
                ).clip(-15.0, 15.0).fillna(0.0)

        # ── G7v2: Higher-Order Volatility (3 фичи) ────────────────────────────
        if "vol_regime_v2" in self.feature_groups:
            atr_pct = atr14 / (c + eps)
            dataframe["%-G7v2_vol_of_vol_20"] = (
                atr_pct.rolling(20).std() / (atr_pct.rolling(20).mean() + eps)
            ).clip(0.0, 3.0).fillna(0.5)
            ret = c.pct_change()
            dataframe["%-G7v2_vol_ratio_24_168"] = (
                ret.rolling(24).std() / (ret.rolling(168, min_periods=60).std() + eps)
            ).clip(0.0, 5.0).fillna(1.0)
            dataframe["%-G7v2_return_skew_50"] = (
                ret.rolling(50, min_periods=20).skew()
            ).clip(-3.0, 3.0).fillna(0.0)

        # ── G2: Spot-перп (4 фичи) ────────────────────────────────────────────
        if "spot" in self.feature_groups:
            pair = metadata.get("pair", "")
            for col in ["%-spot_perp_basis", "%-spot_vol_zscore_20",
                        "%-spot_perp_vol_ratio", "%-spot_vwap_dist"]:
                dataframe[col] = 0.0
            spot_df = self._load_spot_df(pair)
            if not spot_df.empty and "close" in spot_df.columns:
                spot_df = spot_df.copy()
                spot_df["date"] = spot_df["date"].astype(dataframe["date"].dtype)
                merged = pd.merge_asof(
                    dataframe.sort_values("date"),
                    spot_df[["date", "close", "volume"]]
                      .rename(columns={"close": "_s_c", "volume": "_s_v"})
                      .sort_values("date"),
                    on="date", direction="backward",
                ).sort_values("date").reset_index(drop=True)
                s_c = merged["_s_c"]
                s_v = merged["_s_v"]
                dataframe["%-spot_perp_basis"] = (
                    (c - s_c) / (s_c + eps)
                ).clip(-0.05, 0.05).fillna(0.0)
                dataframe["%-spot_vol_zscore_20"] = (
                    (s_v - s_v.rolling(20, min_periods=5).mean())
                    / (s_v.rolling(20, min_periods=5).std() + eps)
                ).clip(-5.0, 5.0).fillna(0.0)
                dataframe["%-spot_perp_vol_ratio"] = (
                    dataframe["volume"] / (s_v + eps)
                ).clip(0.0, 10.0).fillna(0.0)
                vwap_s = (
                    (s_c * s_v).rolling(20, min_periods=5).sum()
                    / (s_v.rolling(20, min_periods=5).sum() + eps)
                )
                dataframe["%-spot_vwap_dist"] = (
                    (c - vwap_s) / (vwap_s + eps)
                ).clip(-0.15, 0.15).fillna(0.0)

        return dataframe

    # ── set_freqai_targets: v9 одиночный таргет (унаследован из базы) ─────────
    # PPRFreqAI_1h_ATR.set_freqai_targets производит &-tp_long / &-tp_short
    # Горизонт N читается из freqai.target_params.N в конфиге
