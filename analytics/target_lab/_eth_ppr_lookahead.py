"""
ETH-solo: anti-lookahead аудит ppr_native_structural (DA 0.78 на 1h > порог СТОП агента 05).
1) feature importance топ-15 (нет ли доминирующей подозрительной фичи / top1>3×top2);
2) honest baseline: только заведомо past-only фичи (returns-группа) → DA на OOS-2026;
3) голый reference (C1-позиция, past-only) → IC/DA на OOS — сколько сигнала в чистой структуре.
Если DA держится на honest/ref → сигнал реален (структурный momentum). Если рушится → lookahead в др. фичах.
Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._eth_ppr_lookahead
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

H = 24


def split_masks(idx):
    dts = pd.Series(idx.tz_localize(None) if idx.tz is not None else idx, index=idx)
    return ((dts >= pd.Timestamp("2025-01-01")) & (dts < pd.Timestamp("2026-01-01")),
            dts >= pd.Timestamp("2026-01-01"))


def da_edge(pred, yt):
    sig = yt.abs() > 0
    da = float((np.sign(pred[sig]) == np.sign(yt[sig])).mean())
    maj = float(yt[sig].map(np.sign).value_counts(normalize=True).max())
    return da, maj


def fit_eval(Xtr, ytr, Xte, yte):
    m = XGBRegressor(n_estimators=300, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                     learning_rate=0.05, random_state=42, n_jobs=4, verbosity=0)
    m.fit(Xtr, ytr)
    pred = pd.Series(m.predict(Xte), index=Xte.index)
    ic = spearmanr(pred, yte).correlation
    da, maj = da_edge(pred, yte)
    return m, ic, da, maj


def main():
    df = load_feather(USERDATA, "binance", PAIR, "1h", "futures", "20240101-20260630")
    y = pns.compute(df, horizon=H)
    tr_m, te_m = split_masks(df.index)
    yv = y.notna()

    # --- полный набор ---
    Xf = build_all_groups(df, GROUPS)[0].replace([np.inf, -np.inf], np.nan)
    tr = tr_m & yv; te = te_m & yv
    m, ic, da, maj = fit_eval(Xf[tr], y[tr], Xf[te], y[te])
    print(f"\n### FULL ({Xf.shape[1]} фич)  OOS-2026:  IC={ic:.3f}  DA={da:.3f}  maj={maj:.3f}  edge={da-maj:+.3f}")
    imp = pd.Series(m.feature_importances_, index=Xf.columns).sort_values(ascending=False)
    print("  топ-15 importance:")
    for nm, v in imp.head(15).items():
        print(f"    {nm:<40}{v:.4f}")
    print(f"  top1/top2 ratio = {imp.iloc[0]/imp.iloc[1]:.2f}  (>3 = подозрение)")

    # --- honest baseline: только returns (lags/cumret/zscore — past-only) ---
    Xr = build_all_groups(df, ["returns"])[0].replace([np.inf, -np.inf], np.nan)
    _, icr, dar, majr = fit_eval(Xr[tr], y[tr], Xr[te], y[te])
    print(f"\n### HONEST baseline returns-only ({Xr.shape[1]} фич)  OOS-2026:  IC={icr:.3f}  DA={dar:.3f}  edge={dar-majr:+.3f}")

    # --- голый reference (C1-позиция, past-only, без модели) ---
    ref = pns.reference_feature(df, horizon=H)
    icref = spearmanr(ref[te], y[te]).correlation
    daref, majref = da_edge(ref[te], y[te])
    print(f"### GOLD reference C1-позиция (без модели)  OOS-2026:  IC={icref:.3f}  DA={daref:.3f}  edge={daref-majref:+.3f}")
    print("\nЧитать: если honest/ref дают DA близко к FULL → сигнал = структурный momentum (РЕАЛЕН, past-only).")
    print("Если FULL ≫ honest и в топ-importance подозрительная фича → проверить её на lookahead.")


if __name__ == "__main__":
    main()
