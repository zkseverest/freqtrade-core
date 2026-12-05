"""
ETH-solo: horizon-свип ppr_native_structural — устойчивость находки к горизонту + оптимум.
Фичи строятся ОДИН раз (не зависят от H таргета). Для каждого H: обучить на 2025 → OOS-2026 + OOS-2024.
Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._eth_ppr_horizon
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from xgboost import XGBRegressor
from target_lab.core.data import load_feather
from feature_lab.core.pipeline import build_all_groups
from target_lab.targets import ppr_native_structural as pns
from target_lab._eth_model_ic import GROUPS, USERDATA, PAIR

HORIZONS = [8, 12, 16, 24, 36, 48]


def da_edge(pred, yt):
    sig = yt.abs() > 0
    if sig.sum() == 0:
        return np.nan, np.nan, 0
    da = float((np.sign(pred[sig]) == np.sign(yt[sig])).mean())
    maj = float(yt[sig].map(np.sign).value_counts(normalize=True).max())
    return da, maj, int(sig.sum())


def inside_da_edge(pred, yt, refz):
    """DA и edge ТОЛЬКО на барах inside C1 (ref∈(-0.5,0.5)) — без геометрического артефакта пробоя."""
    ins = (refz > -0.5) & (refz < 0.5)
    sig = (yt.abs() > 0) & ins
    if sig.sum() < 30:
        return np.nan, np.nan
    da = float((np.sign(pred[sig]) == np.sign(yt[sig])).mean())
    maj = float(yt[sig].map(np.sign).value_counts(normalize=True).max())
    return da, da - maj


def main():
    df = load_feather(USERDATA, "binance", PAIR, "1h", "futures", "20240101-20260630")
    X = build_all_groups(df, GROUPS)[0].replace([np.inf, -np.inf], np.nan)
    ref = pns.reference_feature(df, horizon=24)  # C1-позиция не зависит от H
    dts = pd.Series(df.index.tz_localize(None) if df.index.tz is not None else df.index, index=df.index)
    tr_m = (dts >= pd.Timestamp("2025-01-01")) & (dts < pd.Timestamp("2026-01-01"))
    p24_m = dts < pd.Timestamp("2025-01-01")
    f26_m = dts >= pd.Timestamp("2026-01-01")

    print(f"\n### ppr_native_structural horizon-свип (фичи={X.shape[1]}, train=2025, OOS 2024+2026)")
    print("  RAW = все бары (загрязнено геометрией пробоя);  IN = ТОЛЬКО inside C1 (честный momentum-эдж)")
    print(f"{'H':>4}{'%±1':>7}{'IC26_raw':>10}{'DAraw26':>9}{'IN_DA24':>9}{'IN_edge24':>11}{'IN_DA26':>9}{'IN_edge26':>11}")
    for H in HORIZONS:
        y = pns.compute(df, horizon=H)
        yv = y.notna()
        tr = tr_m & yv
        m = XGBRegressor(n_estimators=300, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                         learning_rate=0.05, random_state=42, n_jobs=4, verbosity=0)
        m.fit(X[tr], y[tr])
        frac = float((y[tr].abs() > 0).mean())
        out = {}
        for tag, msk in (("24", p24_m), ("26", f26_m)):
            mm = msk & yv
            pred = pd.Series(m.predict(X[mm]), index=X[mm].index)
            yt = y[mm]
            ic = spearmanr(pred, yt).correlation
            da_raw, maj_raw, _ = da_edge(pred, yt)
            in_da, in_edge = inside_da_edge(pred, yt, ref[mm])
            out[tag] = (ic, da_raw, in_da, in_edge)
        print(f"{H:>4}{frac:>7.2f}{out['26'][0]:>10.3f}{out['26'][1]:>9.3f}"
              f"{out['24'][2]:>9.3f}{out['24'][3]:>+11.3f}{out['26'][2]:>9.3f}{out['26'][3]:>+11.3f}")
    print("\nЧитать: IN_edge на обоих OOS — честный direction-эдж по горизонтам. Оптимум H = где IN_edge макс и стабилен 24↔26.")


if __name__ == "__main__":
    main()
