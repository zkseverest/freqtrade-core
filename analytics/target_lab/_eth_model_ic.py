"""
ETH-solo MODEL IC скрин primary-кандидатов: XGBoost TimeSeriesSplit (gap=H против overlap-leak)
→ OOS Spearman IC vs shuffle-пол. Реальный отбор direction-таргетов (naive слеп — Фаза 1а).
Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._eth_model_ic [tf]
"""
from __future__ import annotations
import importlib, inspect, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor
from target_lab.core.data import load_feather
from feature_lab.core.pipeline import build_all_groups
from target_lab._eth_solo_screen import DEF

USERDATA = "/home/dev/trade/user-data-ai"
PAIR = "ETH/USDT:USDT"
TR = "20250101-20260101"
H = 24
GROUPS = ["momentum", "trend", "volatility", "volume", "returns", "regime",
          "microstructure", "macd_extended", "swing_position", "strategy_metrics",
          "impulse", "time_features", "sequence_patterns"]
# primary direction-кандидаты + atr_ratio как T2-репер (верхняя планка предсказуемости)
CAND = ["forward_sharpe", "forward_sortino", "forward_efficiency",
        "price_trajectory:slope", "price_trajectory:mono", "price_trajectory:h24",
        "signed_abs_return", "log_return", "ema_distance", "multi_trajectory",
        "atr_hit_21", "ppr_native_structural", "atr_ratio"]


def get_target(name: str, df: pd.DataFrame) -> pd.Series:
    if name.startswith("price_trajectory:"):
        mode = name.split(":")[1]
        m = importlib.import_module("target_lab.targets.price_trajectory")
        return m.compute(df, mode=mode, horizon=H)
    m = importlib.import_module(f"target_lab.targets.{name}")
    params = {}
    for nm, p in inspect.signature(m.compute).parameters.items():
        if nm in ("df", "kwargs", "args") or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if nm == "horizon":
            params[nm] = H
        elif nm in DEF:
            params[nm] = DEF[nm]
        elif p.default is inspect._empty:
            params[nm] = DEF.get(nm)
    return m.compute(df, **params)


def model_ic(X: pd.DataFrame, y: pd.Series, n_splits=5, gap=H, shuffle=False, seed=42) -> float:
    idx = X.index.intersection(y.dropna().index)
    Xx = X.loc[idx].dropna(axis=1, how="all")
    yv = y.loc[idx].values.astype(float).copy()
    if shuffle:
        np.random.default_rng(seed).shuffle(yv)
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    ics = []
    for tr, te in tscv.split(Xx):
        mdl = XGBRegressor(n_estimators=200, max_depth=4, subsample=0.8,
                           colsample_bytree=0.8, learning_rate=0.05,
                           random_state=seed, n_jobs=4, verbosity=0)
        mdl.fit(Xx.iloc[tr], yv[tr])
        pred = mdl.predict(Xx.iloc[te])
        ic = spearmanr(pred, yv[te]).correlation
        if ic == ic:
            ics.append(ic)
    return float(np.median(ics)) if ics else float("nan")


def main() -> None:
    tf = sys.argv[1] if len(sys.argv) > 1 else "1h"
    df = load_feather(USERDATA, "binance", PAIR, tf, "futures", TR)
    raw, _ = build_all_groups(df, GROUPS)
    X = raw.replace([np.inf, -np.inf], np.nan)
    print(f"\n### ETH {tf}  {TR}  rows={len(df)}  features={X.shape[1]}  (MODEL IC = median OOS Spearman, TSCV5 gap={H})")
    print(f"{'target':<26}{'MODEL_IC':>10}{'shuffle_p95':>13}{'edge':>8}  verdict")
    out = []
    for name in CAND:
        try:
            y = get_target(name, df)
            real = model_ic(X, y)
            sh = [model_ic(X, y, shuffle=True, seed=s) for s in (11, 22, 33)]
            shp95 = float(np.percentile(sh, 95))
            edge = real - shp95
            verd = "✅ SIGNAL" if (real > 0 and edge > 0.02) else ("· weak" if real > shp95 else "✗ noise")
            out.append((name, real, shp95, edge, verd))
            print(f"{name:<26}{real:>10.4f}{shp95:>13.4f}{edge:>8.3f}  {verd}")
        except Exception as ex:
            print(f"{name:<26}{'ERR':>10}  {type(ex).__name__}: {str(ex)[:50]}")
    print("\n--- ранжирование по MODEL IC (edge над shuffle) ---")
    for name, real, shp, edge, verd in sorted(out, key=lambda r: -r[1]):
        print(f"  {name:<26}IC={real:>7.4f}  edge={edge:>7.3f}  {verd}")


if __name__ == "__main__":
    main()
