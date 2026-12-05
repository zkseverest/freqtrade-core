"""
ETH-solo: честная OOS-проверка direction-таргетов на заданном ТФ.
train=2025 → тест на OOS-2024 и OOS-2026; IC + directional accuracy (на |y|>median) + majority-baseline.
Ловит переоценку median-по-фолдам (как было с 1h forward_sharpe).
Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._eth_dir_oos [tf] [target...]
"""
from __future__ import annotations
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from xgboost import XGBRegressor
from target_lab.core.data import load_feather
from feature_lab.core.pipeline import build_all_groups
from target_lab._eth_model_ic import get_target, GROUPS, USERDATA, PAIR


def da_maj(pred, yt):
    sig = yt.abs() > yt.abs().median()
    if sig.sum() < 20:
        return np.nan, np.nan
    da = float((np.sign(pred[sig]) == np.sign(yt[sig])).mean())
    maj = float(yt[sig].map(np.sign).value_counts(normalize=True).max())
    return da, maj


def main():
    tf = sys.argv[1] if len(sys.argv) > 1 else "4h"
    cands = sys.argv[2:] or ["forward_sortino", "forward_sharpe", "log_return",
                             "atr_hit_21", "ppr_native_structural", "atr_ratio"]
    df = load_feather(USERDATA, "binance", PAIR, tf, "futures", "20240101-20260630")
    X = build_all_groups(df, GROUPS)[0].replace([np.inf, -np.inf], np.nan)
    dts = pd.Series(df.index.tz_localize(None) if df.index.tz is not None else df.index, index=df.index)
    tr_m = (dts >= pd.Timestamp("2025-01-01")) & (dts < pd.Timestamp("2026-01-01"))
    masks = {"2024": dts < pd.Timestamp("2025-01-01"),
             "2025*": tr_m,
             "2026": dts >= pd.Timestamp("2026-01-01")}

    print(f"\n### ETH {tf}  direction OOS-перенос (train=2025 → тест)  фичи={X.shape[1]}, rows={len(df)}")
    print(f"{'target':<22}{'период':<7}{'IC':>8}{'DA':>8}{'maj':>8}{'edge':>8}")
    for name in cands:
        try:
            y = get_target(name, df)
            tr = tr_m & y.notna()
            m = XGBRegressor(n_estimators=300, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                             learning_rate=0.05, random_state=42, n_jobs=4, verbosity=0)
            m.fit(X[tr], y[tr])
            for per, msk in masks.items():
                mm = msk & y.notna()
                pred = pd.Series(m.predict(X[mm]), index=X[mm].index)
                yt = y[mm]
                ic = spearmanr(pred, yt).correlation
                da, maj = da_maj(pred, yt)
                edge = (da - maj) if (da == da) else np.nan
                star = " *in-sample" if per == "2025*" else ""
                print(f"{name:<22}{per:<7}{ic:>8.3f}{da:>8.3f}{maj:>8.3f}{edge:>+8.3f}{star}")
            print()
        except Exception as ex:
            print(f"{name:<22}  ERR {type(ex).__name__}: {str(ex)[:50]}\n")
    print("Читать: реальный direction-primary = IC>0 И edge>0.05 на ОБОИХ OOS (2024 и 2026), не только in-sample.")


if __name__ == "__main__":
    main()
