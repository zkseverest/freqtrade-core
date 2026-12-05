"""
PPRFreqAI_v18_spot — v17 (ppr_re, h=24) + спот-перп признаки группы volume.

Наследует PPRFreqAI_v15_ppr_re (PATTERN=ppr, FSET=re).
Добавляет в feature_engineering_standard спот-признаки:
  - vol_spot z-score (предиктор волатильности)
  - perp/spot ratio z-score (детектор манипуляции)
  - spot OBV divergence
  - VWAP спота: perp vs spot VWAP (premium/discount), spot basis

Спот-данные читаются из feather напрямую (надёжно для бэктеста).
merge_asof(direction="backward") — спот-бар t доступен на закрытии t, без lookahead.
Для LIVE нужен informative_pairs (отдельная доработка).

Источник признаков: analytics/feature_lab/features/volume.py (_build_spot_features + VWAP).
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_v15_ppr_re import PPRFreqAI_v15_ppr_re

EPS = 1e-9
SPOT_DATA_DIR = "/freqtrade/user_data/data/binance"


class PPRFreqAI_v18_spot(PPRFreqAI_v15_ppr_re):
    """v17 RE h=24 + спот-перп volume признаки."""

    def feature_engineering_standard(self, dataframe, metadata, **kwargs):
        # Базовые RE фичи + ATR + ppr marks
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)
        if dataframe.empty:
            return dataframe

        # ── Подмешиваем спот-данные ──────────────────────────────────────────
        spot_pair = metadata["pair"].split(":")[0].replace("/", "_")  # DOGE/USDT:USDT → DOGE_USDT
        spot_file = os.path.join(SPOT_DATA_DIR, f"{spot_pair}-1h.feather")
        if not os.path.exists(spot_file):
            # Спот недоступен — заполняем нулями (фичи будут константами)
            for c in self._spot_feature_names():
                dataframe[c] = 0.0
            return dataframe

        spot = pd.read_feather(spot_file)
        spot = spot.rename(columns={
            "volume": "vol_spot", "high": "high_spot",
            "low": "low_spot", "close": "close_spot",
        })[["date", "vol_spot", "high_spot", "low_spot", "close_spot"]]

        dataframe = pd.merge_asof(
            dataframe.sort_values("date"),
            spot.sort_values("date"),
            on="date", direction="backward",
        ).sort_values("date").reset_index(drop=True)

        dataframe = self._add_spot_features(dataframe)
        return dataframe

    @staticmethod
    def _spot_feature_names() -> list[str]:
        # Оставлены только VWAP-фичи: в v18 (полный набор) именно они дали
        # наибольший FI, а сырой спот-объём (z-score/ratio/obv) был слабым
        # балластом, разбавлявшим profit. Чистая спот-структурная гипотеза.
        names = []
        for p in (24, 48):
            names.append(f"%-perp_vs_spot_vwap_{p}")
        names.append("%-spot_close_vs_vwap_24")
        return names

    def _add_spot_features(self, df: DataFrame) -> DataFrame:
        spot = df["vol_spot"].fillna(0)

        # VWAP спота — единственный валидированный блок (см. FI v18)
        if {"high_spot", "low_spot", "close_spot"}.issubset(df.columns):
            tp_spot = (df["high_spot"] + df["low_spot"] + df["close_spot"]) / 3
            for p in (24, 48):
                pv = (tp_spot * spot).rolling(p).sum()
                vv = spot.rolling(p).sum()
                vwap = pv / (vv + EPS)
                df[f"%-perp_vs_spot_vwap_{p}"] = ((df["close"] - vwap) / (vwap + EPS)).fillna(0).clip(-0.5, 0.5)
            pv24 = (tp_spot * spot).rolling(24).sum()
            vv24 = spot.rolling(24).sum()
            vwap24 = pv24 / (vv24 + EPS)
            df["%-spot_close_vs_vwap_24"] = ((df["close_spot"] - vwap24) / (vwap24 + EPS)).fillna(0).clip(-0.5, 0.5)
        else:
            for c in ("%-perp_vs_spot_vwap_24", "%-perp_vs_spot_vwap_48", "%-spot_close_vs_vwap_24"):
                df[c] = 0.0

        # Убираем служебные спот-колонки (не фичи)
        df.drop(columns=[c for c in ("vol_spot","high_spot","low_spot","close_spot") if c in df.columns],
                inplace=True, errors="ignore")
        return df
