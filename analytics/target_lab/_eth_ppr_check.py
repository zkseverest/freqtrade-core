"""
ETH-solo: проверка ppr_native_structural как primary — дисбаланс классов + перенос на OOS.
Один непрерывный df 2024-2026 → фичи раз → обучить на 2025 → тест на 2024 (prior) и 2026 (fwd).
DA сравнивается с majority-baseline: если DA≈majority → нет эджа (просто «угадай мажоритарный класс»).
Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._eth_ppr_check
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


def da_majority(pred, yt):
    """DA на ±1 барах + majority-baseline (доля мажоритарного класса)."""
    sig = yt.abs() > 0
    if sig.sum() == 0:
        return np.nan, np.nan, 0
    da = float((np.sign(pred[sig]) == np.sign(yt[sig])).mean())
    maj = float(yt[sig].map(np.sign).value_counts(normalize=True).max())
    return da, maj, int(sig.sum())


def main():
    df = load_feather(USERDATA, "binance", PAIR, "1h", "futures", "20240101-20260630")
    raw, _ = build_all_groups(df, GROUPS)
    X = raw.replace([np.inf, -np.inf], np.nan)
    y = pns.compute(df, horizon=H)
    idx = df.index
    dts = pd.Series(idx.tz_localize(None) if idx.tz is not None else idx, index=idx)

    masks = {
        "2024_prior": dts < pd.Timestamp("2025-01-01"),
        "2025_train": (dts >= pd.Timestamp("2025-01-01")) & (dts < pd.Timestamp("2026-01-01")),
        "2026_fwd":   dts >= pd.Timestamp("2026-01-01"),
    }
    tr = masks["2025_train"] & y.notna()
    Xtr, ytr = X[tr], y[tr]

    print("\n### ppr_native_structural — баланс классов на 2025 (train):")
    vc = ytr.value_counts().sort_index()
    print("  ", dict(vc), f" → доля +1: {(ytr==1).mean():.3f}, доля -1: {(ytr==-1).mean():.3f}, доля 0: {(ytr==0).mean():.3f}")

    m = XGBRegressor(n_estimators=300, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                     learning_rate=0.05, random_state=42, n_jobs=4, verbosity=0)
    m.fit(Xtr, ytr)

    print(f"\n### обучено на 2025 → тест на периодах  (H={H})")
    print(f"{'период':<14}{'IC':>9}{'DA_sig':>9}{'majority':>10}{'edge':>8}{'n_sig':>8}")
    for name, msk in masks.items():
        mm = msk & y.notna()
        pred = pd.Series(m.predict(X[mm]), index=X[mm].index)
        yt = y[mm]
        ic = spearmanr(pred, yt).correlation
        da, maj, nsig = da_majority(pred, yt)
        edge = da - maj if (da == da and maj == maj) else np.nan
        tag = "  ← in-sample" if name == "2025_train" else ""
        print(f"{name:<14}{ic:>9.3f}{da:>9.3f}{maj:>10.3f}{edge:>8.3f}{nsig:>8}{tag}")
    print("\nЧитать: edge = DA − majority. edge>0.05 устойчиво на 2024 И 2026 = реальный direction-эдж;")
    print("edge≈0 или IC рушится на OOS = curve-fit к бычьему 2025 / предсказание мажоритарного класса.")


if __name__ == "__main__":
    main()
