#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OrderflowEvent — хвост 2: VOL-таргеты на событийных барах (гейт/сайзинг, НЕ направление).
Таргеты (все от t+1, skip-1):
  rv12    — std ретёрнов следующих 12 volbar;
  sumabs12— Σ|ret| следующих 12 volbar (реализованный путь);
  dur12   — log суммарной КЛОК-длительности следующих 12 volbar (короче = активнее; таргет,
            существующий ТОЛЬКО в событийном времени — прогноз прихода активности);
  vr12    — vol-ratio: sumabs12 / Σ|ret| прошлых 48 (изменение волы против базы — сложный таргет).
Фичи: токсичность/интенсивность (D3) + структура потока + длительность бара + |накопленный поток|.
Сравнение: те же фичи, но на календарном of5m (одинаковый ~клок-горизонт) — даёт ли событийное
время ПРИРОСТ в предсказании волы против календарного.

Запуск:  python3 analytics/target_lab/_fsrc_ofevent_voltarget.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OF_DIR = "user-data-ai/data/binance/orderflow"
PAIRS = ["ETHUSDT", "SOLUSDT"]
EPS = 1e-9
W_FUT = 12

FEATS = ["vpin_ma8", "ntr_z", "dur_z", "size_kurt_ma8", "large_frac_ma8",
         "gini_ma8", "absorb_log_z", "abs_cvd24", "block_ma8", "avgsz_z"]


def add_feats(df: pd.DataFrame) -> pd.DataFrame:
    """Фичи волы (только прошлое). Одинаково для volbar и of5m."""
    df["vpin_ma8"] = df["vpin_bucket"].rolling(8).mean()
    df["ntr_z"] = (df["n_trades"] - df["n_trades"].rolling(100).mean()) / (df["n_trades"].rolling(100).std() + EPS)
    dur = df["date"].diff().dt.total_seconds()
    df["dur_z"] = -((np.log1p(dur) - np.log1p(dur).rolling(100).mean()) / (np.log1p(dur).rolling(100).std() + EPS))
    df["size_kurt_ma8"] = df["size_kurtosis"].rolling(8).mean()
    df["large_frac_ma8"] = df["large_frac"].rolling(8).mean()
    df["gini_ma8"] = df["trade_size_gini"].rolling(8).mean()
    alog = np.log1p(df["absorption"])
    df["absorb_log_z"] = (alog - alog.rolling(100).mean()) / (alog.rolling(100).std() + EPS)
    df["abs_cvd24"] = (df["delta"].rolling(24).sum() / (df["total_vol"].rolling(24).sum() + EPS)).abs()
    df["block_ma8"] = df["block_cluster"].rolling(8).mean()
    df["avgsz_z"] = (df["avg_trade_size"] - df["avg_trade_size"].rolling(100).mean()) / (df["avg_trade_size"].rolling(100).std() + EPS)
    return df


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    ret1 = df["close"].pct_change()
    rev = ret1[::-1]
    # окно [t+1 .. t+12]
    df["rv12"] = rev.rolling(W_FUT).std()[::-1].shift(-W_FUT)
    df["sumabs12"] = rev.abs().rolling(W_FUT).sum()[::-1].shift(-W_FUT)
    dur = df["date"].diff().dt.total_seconds()
    df["dur12"] = np.log1p(dur[::-1].rolling(W_FUT).sum()[::-1].shift(-W_FUT))
    df["vr12"] = df["sumabs12"] / (ret1.abs().rolling(48).sum() + EPS)
    df["oos"] = (df["date"] >= "2026-01-01") & (df["date"] < "2026-07-01")
    df["is25"] = df["date"].dt.year == 2025
    return df


def sp(a, b, m):
    if m.sum() < 300:
        return np.nan
    return a[m].rank().corr(b[m].rank())


for kind in ["volbar", "of5m"]:
    data = {}
    for p in PAIRS:
        d = pd.read_feather(f"{OF_DIR}/{p}-um-{kind}.feather").sort_values("date").reset_index(drop=True)
        data[p] = add_targets(add_feats(d))
    segs = [("ETHUSDT", "is25"), ("ETHUSDT", "oos"), ("SOLUSDT", "is25"), ("SOLUSDT", "oos")]
    for tgt in ["rv12", "sumabs12", "dur12", "vr12"]:
        print(f"=== {kind} → {tgt} ===")
        print(f"{'фича':<15}{'ETH_IS':>9}{'ETH_OOS':>9}{'SOL_IS':>9}{'SOL_OOS':>9}")
        rows = []
        for f in FEATS:
            cells = [sp(data[p][f], data[p][tgt], data[p][seg] & data[p][f].notna() & data[p][tgt].notna())
                     for p, seg in segs]
            rows.append((np.nanmean(np.abs(cells)), f, cells))
        for _, f, cells in sorted(rows, reverse=True):
            print(f"{f:<15}" + "".join(f"{c:>9.3f}" for c in cells))
        print()
