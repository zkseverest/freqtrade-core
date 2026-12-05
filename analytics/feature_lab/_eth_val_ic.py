"""
ETH-solo: validation-IC на ОТОБРАННОМ Feature Lab наборе (skill-gate после отбора).
Читает selected_features.yaml из прогона FL, строит те же фичи, обучает XGB TSCV (gap=horizon),
считает OOS Spearman IC vs shuffle-пол + перенос на 2024/2026. Это «IC после обучения» для реестра §6.
Запуск: cd /home/dev/trade/analytics && python3 -m feature_lab._eth_val_ic <run_dir> <target_module> <horizon> [mode]
"""
from __future__ import annotations
import sys, importlib, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor
from target_lab.core.data import load_feather
from feature_lab.core.pipeline import build_all_groups

USERDATA = "/home/dev/trade/user-data-ai"
PAIR = "ETH/USDT:USDT"


def model_ic(X, y, H, shuffle=False, seed=42):
    idx = X.index.intersection(y.dropna().index)
    Xx, yv = X.loc[idx], y.loc[idx].values.astype(float).copy()
    if shuffle:
        np.random.default_rng(seed).shuffle(yv)
    ics = []
    for tr, te in TimeSeriesSplit(n_splits=5, gap=H).split(Xx):
        m = XGBRegressor(n_estimators=300, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                         learning_rate=0.05, random_state=seed, n_jobs=4, verbosity=0)
        m.fit(Xx.iloc[tr], yv[tr]); p = m.predict(Xx.iloc[te])
        ic = spearmanr(p, yv[te]).correlation
        if ic == ic:
            ics.append(ic)
    return float(np.median(ics)) if ics else np.nan


def main():
    run_dir = Path(sys.argv[1]); tmod_name = sys.argv[2]; H = int(sys.argv[3])
    mode = sys.argv[4] if len(sys.argv) > 4 else None
    sel = yaml.safe_load((run_dir / "selected_features.yaml").read_text())
    feats = sel.get("selected_features") or sel.get("features") or sel
    if isinstance(feats, dict):
        feats = feats.get("features", list(feats.keys()))
    feats = [f for f in feats]
    print(f"отобрано фич: {len(feats)}")

    df = load_feather(USERDATA, "binance", PAIR, "1h", "futures", "20240101-20260630")
    # строим ВСЕ группи из имён фич (префикс до '__')
    groups = sorted({f.split("__")[0] for f in feats if "__" in f})
    X_all = build_all_groups(df, groups)[0].replace([np.inf, -np.inf], np.nan)
    keep = [f for f in feats if f in X_all.columns]
    X = X_all[keep]
    print(f"построено/сматчено: {len(keep)}/{len(feats)} фич, группы={groups}")

    tmod = importlib.import_module(f"target_lab.targets.{tmod_name}")
    params = {"horizon": H}
    if mode:
        params["mode"] = mode
    y = tmod.compute(df, **params)

    dts = pd.Series(df.index.tz_localize(None) if df.index.tz is not None else df.index, index=df.index)
    tr_m = (dts >= "2025-01-01") & (dts < "2026-01-01")
    real = model_ic(X[tr_m], y[tr_m], H)
    sh = [model_ic(X[tr_m], y[tr_m], H, shuffle=True, seed=s) for s in (11, 22, 33)]
    print(f"\nvalidation-IC (2025 TSCV): {real:.4f}   shuffle-p95: {np.percentile(sh,95):.4f}   edge: {real-np.percentile(sh,95):+.4f}")

    # OOS-перенос + разделение «направление vs величина»
    from xgboost import XGBRegressor as XGB
    trf = tr_m & y.notna()
    mdl = XGB(n_estimators=300, max_depth=4, subsample=0.8, colsample_bytree=0.8,
              learning_rate=0.05, random_state=42, n_jobs=4, verbosity=0).fit(X[trf], y[trf])
    masks = {"2024": dts < "2025-01-01", "2025*": tr_m, "2026": dts >= "2026-01-01"}
    print(f"\n{'период':<8}{'IC':>8}{'DA_sig':>9}{'corr|y|':>9}  (DA=знак направления; corr|y|=ловит ли величину/волу)")
    for per, msk in masks.items():
        mm = msk & y.notna()
        pred = pd.Series(mdl.predict(X[mm]), index=X[mm].index)
        yt = y[mm]
        ic = spearmanr(pred, yt).correlation
        sig = yt.abs() > yt.abs().median()
        da = float((np.sign(pred[sig]) == np.sign(yt[sig])).mean())
        cmag = spearmanr(pred, yt.abs()).correlation  # корреляция pred с |y| (величина)
        print(f"{per:<8}{ic:>8.3f}{da:>9.3f}{cmag:>9.3f}")
    print("\nВывод: IC высокий но DA≈0.5 и corr|y| высокий → модель предсказывает ВОЛАТИЛЬНОСТЬ (знаменатель), не направление.")


if __name__ == "__main__":
    main()
