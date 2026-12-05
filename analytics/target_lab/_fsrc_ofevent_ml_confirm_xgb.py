#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OrderflowEvent — ML-подтверждение на XGBoost с ПРОВЕРЕННЫМИ настройками проекта
(model_training_parameters из configs/_best/config_DTA_BEST_inv_compression_s080_xm05_bt.json,
модель паспорта ветки = XGBoostRegressor*). Без ранней остановки — как в проде FreqAI
(фиксированные 400 деревьев). Варианты и метрики идентичны _fsrc_ofevent_ml_confirm.py
(LightGBM) — сходимость двух движков = сильное подтверждение.

Запуск:  python3 analytics/target_lab/_fsrc_ofevent_ml_confirm_xgb.py
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

OF_DIR = "user-data-ai/data/binance/orderflow"
PAIRS = ["ETHUSDT", "SOLUSDT"]
EPS = 1e-9
# Проверенные настройки DT-A (config_DTA_BEST_inv_compression_s080_xm05_bt.json)
PARAMS = dict(n_estimators=400, learning_rate=0.02, max_depth=6, min_child_weight=100,
              subsample=0.7, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=2.0,
              tree_method="hist", eval_metric="rmse", verbosity=0, n_jobs=6, seed=42)


def lag_matrix(df: pd.DataFrame, feats: list[str], nlags: int) -> pd.DataFrame:
    cols = {}
    for f in feats:
        v = df[f].astype("float32")
        for L in range(nlags):
            cols[f"{f}_l{L}"] = v.shift(L)
    return pd.DataFrame(cols, index=df.index)


def run_variant(tag: str, X: pd.DataFrame, y: pd.Series, dates: pd.Series) -> None:
    m = y.notna() & X.notna().all(axis=1)
    X, y, dates = X[m], y[m].astype("float32"), dates[m]
    tr = (dates <= "2025-12-31").to_numpy()
    te = ((dates >= "2026-01-01") & (dates < "2026-07-01")).to_numpy()
    idx_tr, idx_te = np.where(tr)[0], np.where(te)[0]
    if len(idx_te) < 500 or len(idx_tr) < 5000:
        print(f"{tag}: мало данных"); return
    model = XGBRegressor(**PARAMS)
    model.fit(X.iloc[idx_tr], y.iloc[idx_tr])
    def ic(idx):
        p = model.predict(X.iloc[idx])
        return pd.Series(p).rank().corr(pd.Series(y.iloc[idx].to_numpy()).rank()), p
    ic_tr, _ = ic(idx_tr)
    ic_te, p_te = ic(idx_te)
    yte = y.iloc[idx_te].to_numpy()
    ap = np.abs(p_te)
    top = ap >= np.quantile(ap, 0.8)
    da = float((np.sign(p_te[top]) == np.sign(yte[top])).mean())
    q = pd.qcut(pd.Series(p_te), 5, labels=False, duplicates="drop")
    spread = (yte[q == q.max()].mean() - yte[q == 0].mean()) * 1e4
    print(f"{tag:<38} train_IC={ic_tr:+.3f}  OOS_IC={ic_te:+.3f}  DA20={da:.3f}  Q5-Q1={spread:+7.1f}бп  "
          f"(n_tr={len(idx_tr)//1000}k n_te={len(idx_te)//1000}k)")


VB_FEATS = ["ofi", "large_ofi", "aggr_size_asym", "poc_delta", "vpin_bucket",
            "run_len_signed", "trade_size_gini", "large_frac"]
F5_FEATS = ["ofi", "large_ofi", "aggr_size_asym", "poc_delta", "vpin_bucket",
            "run_len_signed", "large_frac", "size_kurtosis", "block_cluster", "trade_size_gini"]

for p in PAIRS:
    print(f"========== {p} (XGBoost, настройки DT-A) ==========")
    vb = pd.read_feather(f"{OF_DIR}/{p}-um-volbar.feather").sort_values("date").reset_index(drop=True)
    vb["absorb_asym"] = (np.log1p(vb["absorb_buy"]) - np.log1p(vb["absorb_sell"])).astype("float32")
    X = lag_matrix(vb, VB_FEATS + ["absorb_asym"], 12)
    c1 = vb["close"].shift(-1)
    y6 = (vb["close"].shift(-7) / c1 - 1.0)
    y24 = (vb["close"].shift(-25) / c1 - 1.0)
    run_variant(f"M1 {p} volbar 9x12лаг -> ret6(соб.)", X, y6, vb["date"])
    run_variant(f"M2 {p} volbar 9x12лаг -> ret24(~3ч)", X, y24, vb["date"])
    del X, vb, y6, y24; gc.collect()

    f5 = pd.read_feather(f"{OF_DIR}/{p}-um-of5m.feather").sort_values("date").reset_index(drop=True)
    X = lag_matrix(f5, F5_FEATS, 12)
    c1 = f5["close"].shift(-1)
    y1h = (f5["close"].shift(-13) / c1 - 1.0)
    r1 = f5["close"].pct_change()
    rv12 = r1[::-1].rolling(12).std()[::-1].shift(-12)
    run_variant(f"M3 {p} of5m 10x12лаг -> ret1ч", X, y1h, f5["date"])
    run_variant(f"M5a {p} of5m 10x12лаг -> rv12 [VOL-КОНТРОЛЬ]", X, rv12, f5["date"])

    f5["h"] = f5["date"].dt.floor("1h")
    def agg(g):
        d = g["delta"].to_numpy(); v = g["total_vol"].to_numpy(); n = len(d)
        if n < 8:
            return pd.Series(dtype=float)
        half = n // 2; V = v.sum() + EPS
        sgn = np.sign(d)
        return pd.Series({
            "accel": (d[half:].sum() - d[:half].sum()) / V,
            "consist": abs(d.sum()) / (np.abs(d).sum() + EPS),
            "flips": float((sgn[:-1] != sgn[1:]).sum()) / (n - 1),
            "large_cvd": g["large_delta"].sum() / V,
            "asym": g["aggr_size_asym"].mean(),
            "poc_last": g["poc_delta"].iloc[-1],
            "cvd": d.sum() / V,
            "vpin": abs(d.sum()) / V,
            "kurt": g["size_kurtosis"].mean(),
        })
    hr = f5.groupby("h").apply(agg, include_groups=False).reset_index()
    hr = hr.merge(f5.groupby("h")["close"].last().rename("close").reset_index(), on="h")
    vb = pd.read_feather(f"{OF_DIR}/{p}-um-volbar.feather").sort_values("date").reset_index(drop=True)
    vb["v_cvd24"] = vb["delta"].rolling(24).sum() / (vb["total_vol"].rolling(24).sum() + EPS)
    hr["hc"] = hr["h"] + pd.Timedelta(hours=1)
    hr = pd.merge_asof(hr.sort_values("hc"),
                       vb[["date", "v_cvd24", "large_ofi"]].rename(
                           columns={"date": "hc", "large_ofi": "v_lofi"}),
                       on="hc", direction="backward")
    hr = hr.merge(vb.assign(h=vb["date"].dt.floor("1h")).groupby("h").size()
                  .rename("n_vb").reset_index(), on="h", how="left")
    del vb, f5; gc.collect()
    hr = hr.sort_values("h").reset_index(drop=True)
    HF = ["accel", "consist", "flips", "large_cvd", "asym", "poc_last", "cvd", "vpin", "kurt",
          "v_cvd24", "v_lofi", "n_vb"]
    Xh = lag_matrix(hr, HF, 24)
    y4 = hr["close"].shift(-4) / hr["close"] - 1.0
    y24h = hr["close"].shift(-24) / hr["close"] - 1.0
    run_variant(f"M4a {p} 1h-сетка 12x24лаг -> ret4ч", Xh, y4, hr["h"])
    run_variant(f"M4b {p} 1h-сетка 12x24лаг -> ret24ч", Xh, y24h, hr["h"])
    run_variant(f"M5b {p} 1h-сетка 12x24лаг -> |ret4ч| [VOL-КОНТРОЛЬ]", Xh, y4.abs(), hr["h"])
    del Xh, hr; gc.collect()
    print()
