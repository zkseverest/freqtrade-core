"""
PPRFreqAI_1h_ATR_v13 — НАСЛЕДНИК v11b (3 таргета) + Lookahead-fix + группы фич
================================================================================

⚠️ АРХИТЕКТУРА: v13 наследует:
   PPRFreqAI_1h_ATR_v13 → PPRFreqAI_1h_ATR (v11b, 849 строк)

Таргет v11b — ATR Multi-Scale (3 уровня):
  &-tp_long_1/2/3, &-tp_short_1/2/3
  Gate: &-tp_long_2 > min_win_prob (target_level=2)

Для одиночного таргета v9 (&-tp_long / &-tp_short) используй v15.

PPRFreqAI_1h_ATR_v13 — Lookahead-fix + матрица групп признаков
==============================================================

Базируется на PPRFreqAI_1h_ATR (PPR-фильтр + custom_stoploss + sample_weight ×5).

Изменения относительно v9/v11b:

1. ФИКС LOOKAHEAD (Ошибка #21):
   - %-4h_trend:    resample("4h") из 1h df + shift(1) — был dp.get_pair_dataframe
   - %-1d_atr_pct:  resample("D") + shift(1)
   - %-market_phase: resample("D") + shift(1)

2. ГРУППЫ ФИЧ ЧЕРЕЗ КОНФИГ:
   freqai.feature_groups: ["baseline", "macd", "spot", "levels"]
   Каждая группа подключает свой набор фич:
     baseline (G0): 47 фич v11b (по умолчанию)
     macd     (G1): %-macd_hist, %-macd_hist_slope, %-macd_signal_cross
     spot     (G2): %-spot_perp_basis, %-spot_vol_zscore_20,
                    %-spot_perp_vol_ratio, %-spot_vwap_dist
     levels   (G3): %-dist_week_high, %-dist_week_low, %-bb_squeeze,
                    %-keltner_position, %-round_number_dist

3. ГОРИЗОНТ ТАРГЕТА: N из freqai.target_params.N (12 или 24).

Identifier формата: v13_g<N>_n<HORIZON> (см. config_v13_*_bt.json).
"""

from __future__ import annotations

import os
from typing import Any, Dict, Set

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_1h_ATR import PPRFreqAI_1h_ATR

# Spot OHLCV директория (mount в docker-compose VPS-2)
# Файлы хранятся как <BASE>_USDT-1h.feather прямо в этой директории.
SPOT_DATA_DIR = "/freqtrade/user_data/data/binance_spot"


class PPRFreqAI_1h_ATR_v13(PPRFreqAI_1h_ATR):
    """v13: lookahead-fix + опциональные группы фич MACD/Spot/Levels."""

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        groups = self.config.get("freqai", {}).get("feature_groups", ["baseline"])
        self.feature_groups: Set[str] = set(groups)

    # ── informative_pairs: spot читаем напрямую из feather, dp не используем ──

    def informative_pairs(self) -> list:
        # Только 4h на futures для базовой стратегии.
        # Spot OHLCV грузится прямым чтением feather в feature_engineering_standard
        # (FreqAI DataProvider не поддерживает гибрид futures+spot в одном run).
        return [(pair, "4h") for pair in self.dp.current_whitelist()]

    @staticmethod
    def _load_spot_df(pair: str) -> pd.DataFrame:
        """Прямое чтение spot 1h OHLCV из feather файла.

        Файл: /freqtrade/user_data/data/binance_spot/spot/<BASE>_USDT-1h.feather
        Формат имени Freqtrade для spot пары `BASE/USDT`: `BASE_USDT-1h.feather`.
        Возвращает пустой df при отсутствии файла (XMR делистнут на Binance Spot).
        """
        spot_pair = pair.replace(":USDT", "").replace("/", "_")
        path = os.path.join(SPOT_DATA_DIR, f"{spot_pair}-1h.feather")
        if not os.path.exists(path):
            return pd.DataFrame()
        try:
            df = pd.read_feather(path)
        except Exception:
            return pd.DataFrame()
        return df

    # ── feature_engineering_standard: lookahead-fix + новые группы ───────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        # 1. Вызвать базовый набор (47 фич v11b)
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)

        if dataframe.empty:
            return dataframe

        eps = 1e-9
        c = dataframe["close"]
        h = dataframe["high"]
        l = dataframe["low"]

        # ── ФИКС #1: %-4h_trend без lookahead (resample + shift(1)) ─────────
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
            h4["%-4h_trend_tmp"] = np.where(
                h4["close"] > h4_e20,
                np.where(h4["close"] > h4_e50, 1.0, 0.5),
                0.0,
            )
            merged = pd.merge_asof(
                dataframe.sort_values("date"),
                h4[["date", "%-4h_trend_tmp"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            dataframe["%-4h_trend"] = merged["%-4h_trend_tmp"].fillna(0.0).values

        # ── ФИКС #2: %-1d_atr_pct без lookahead (resample + shift(1)) ───────
        d = (
            dataframe[["date", "open", "high", "low", "close", "volume"]]
            .set_index("date").resample("D")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna().shift(1).reset_index()
        )
        dataframe["%-1d_atr_pct"] = 0.0
        if not d.empty:
            d["%-1d_atr_pct_tmp"] = (
                ta.ATR(d, timeperiod=14) / (d["close"] + eps)
            ).clip(0.0, 0.15)
            merged = pd.merge_asof(
                dataframe.sort_values("date"),
                d[["date", "%-1d_atr_pct_tmp"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            dataframe["%-1d_atr_pct"] = merged["%-1d_atr_pct_tmp"].fillna(0.0).values

        # ── ФИКС #3: %-market_phase без lookahead ────────────────────────────
        d_phase = (
            dataframe[["date", "close"]]
            .set_index("date").resample("D")
            .agg({"close": "last"}).dropna().shift(1).reset_index()
        )
        dataframe["%-market_phase"] = 0.0
        if len(d_phase) > 5:
            d_phase["ema200_1d"] = d_phase["close"].ewm(span=200, min_periods=10).mean()
            d_phase["%-market_phase_tmp"] = np.where(
                d_phase["close"] > d_phase["ema200_1d"], 1.0,
                np.where(d_phase["close"] < d_phase["ema200_1d"], -1.0, 0.0)
            )
            merged = pd.merge_asof(
                dataframe.sort_values("date"),
                d_phase[["date", "%-market_phase_tmp"]].sort_values("date"),
                on="date", direction="backward",
            ).sort_values("date").reset_index(drop=True)
            dataframe["%-market_phase"] = merged["%-market_phase_tmp"].fillna(0.0).values

        atr14 = ta.ATR(dataframe, timeperiod=14)

        # ── G1: MACD группа (3 фичи) ─────────────────────────────────────────
        if "macd" in self.feature_groups:
            macd_dict = ta.MACD(dataframe, fastperiod=12, slowperiod=26, signalperiod=9)
            macd  = macd_dict["macd"]
            sig   = macd_dict["macdsignal"]
            hist  = macd_dict["macdhist"]
            dataframe["%-macd_hist"] = (
                hist / (atr14 + eps)
            ).clip(-3.0, 3.0).fillna(0.0)
            dataframe["%-macd_hist_slope"] = (
                (hist - hist.shift(3)) / (atr14 + eps)
            ).clip(-3.0, 3.0).fillna(0.0)
            dataframe["%-macd_signal_cross"] = np.sign(macd - sig).fillna(0.0)

        # ── G2: Spot-перп группа (4 фичи) ────────────────────────────────────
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

                # basis = (perp_close − spot_close) / spot_close
                dataframe["%-spot_perp_basis"] = (
                    (c - s_c) / (s_c + eps)
                ).clip(-0.05, 0.05).fillna(0.0)

                # spot volume z-score за 20 баров
                s_v_mean = s_v.rolling(20, min_periods=5).mean()
                s_v_std  = s_v.rolling(20, min_periods=5).std()
                dataframe["%-spot_vol_zscore_20"] = (
                    (s_v - s_v_mean) / (s_v_std + eps)
                ).clip(-5.0, 5.0).fillna(0.0)

                # perp_vol / spot_vol
                dataframe["%-spot_perp_vol_ratio"] = (
                    dataframe["volume"] / (s_v + eps)
                ).clip(0.0, 10.0).fillna(0.0)

                # расстояние perp close до spot VWAP(20)
                vwap_s = (
                    (s_c * s_v).rolling(20, min_periods=5).sum()
                    / (s_v.rolling(20, min_periods=5).sum() + eps)
                )
                dataframe["%-spot_vwap_dist"] = (
                    (c - vwap_s) / (vwap_s + eps)
                ).clip(-0.15, 0.15).fillna(0.0)

        # ── G3: Levels / range группа (5 фич) ────────────────────────────────
        if "levels" in self.feature_groups:
            # Недельные high/low — нормирование на цену (% от close)
            w_high = h.rolling(168, min_periods=60).max()
            w_low  = l.rolling(168, min_periods=60).min()
            dataframe["%-dist_week_high"] = (
                (w_high - c) / (c + eps)
            ).clip(0.0, 0.5).fillna(0.0)
            dataframe["%-dist_week_low"]  = (
                (c - w_low) / (c + eps)
            ).clip(0.0, 0.5).fillna(0.0)

            # BB squeeze: текущая ширина BB / средняя за 120 баров
            bb = ta.BBANDS(dataframe, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
            bw = (bb["upperband"] - bb["lowerband"]) / (bb["middleband"] + eps)
            bw_ma = bw.rolling(120, min_periods=30).mean()
            dataframe["%-bb_squeeze"] = (
                bw / (bw_ma + eps)
            ).clip(0.0, 3.0).fillna(1.0)

            # Keltner Channel position (close в канале EMA20 ± 2*ATR20)
            atr20  = ta.ATR(dataframe, timeperiod=20)
            kc_mid = ta.EMA(dataframe, timeperiod=20)
            kc_up  = kc_mid + 2.0 * atr20
            kc_dn  = kc_mid - 2.0 * atr20
            dataframe["%-keltner_position"] = (
                (c - kc_dn) / (kc_up - kc_dn + eps)
            ).clip(0.0, 1.0).fillna(0.5)

            # Round number distance: расстояние до ближайшей "круглой" цены
            #  scale = 10^floor(log10(price))  (≈ порядок величины цены)
            #  nearest = round(price/scale) * scale
            price_abs = c.abs().replace(0.0, eps)
            scale = 10 ** np.floor(np.log10(price_abs))
            nearest = (c / scale).round() * scale
            dataframe["%-round_number_dist"] = (
                (c - nearest) / (atr14 + eps)
            ).clip(-3.0, 3.0).fillna(0.0)

        return dataframe

    # ── set_freqai_targets: N из freqai.target_params (наследуем родителя) ───
    # set_freqai_targets уже читает self.freqai_info.get("target_params", {})
    # в родителе — горизонт меняется через конфиг без правки кода.
