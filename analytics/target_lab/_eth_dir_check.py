"""
ETH-solo: проверка «IC = торговый эдж или тривиальная персистентность режима?».
Для топ-кандидатов: OOS directional accuracy ЗНАКА + тривиальность (знак == sign(close-EMA50)).
Высокий IC при triv≈1 / IC_trivpos высокий = режим персистентен, НЕ direction-эдж (бесполезно для входа).
Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._eth_dir_check
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor
from target_lab.core.data import load_feather
from feature_lab.core.pipeline import build_all_groups
from target_lab._eth_model_ic import get_target, GROUPS, H, USERDATA, PAIR, TR

CAND = ["signed_abs_return", "ema_distance", "ppr_native_structural",
        "log_return", "forward_sharpe", "forward_sortino", "atr_ratio"]


def oos_pred(X, y):
    idx = X.index.intersection(y.dropna().index)
    Xx, yy = X.loc[idx], y.loc[idx]
    P = pd.Series(index=idx, dtype=float)
    for tr, te in TimeSeriesSplit(n_splits=5, gap=H).split(Xx):
        m = XGBRegressor(n_estimators=200, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                         learning_rate=0.05, random_state=42, n_jobs=4, verbosity=0)
        m.fit(Xx.iloc[tr], yy.iloc[tr])
        P.iloc[te] = m.predict(Xx.iloc[te])
    P = P.dropna()
    return P, yy.loc[P.index]


def main():
    df = load_feather(USERDATA, "binance", PAIR, "1h", "futures", TR)
    raw, _ = build_all_groups(df, GROUPS)
    X = raw.replace([np.inf, -np.inf], np.nan)
    ema50 = df["close"].ewm(span=50, adjust=False).mean()
    pos = pd.Series(np.sign((df["close"] - ema50).values), index=df.index)  # режим: над/под EMA50

    print(f"\n### ETH 1h directional check (OOS TSCV5)  rows={len(df)}")
    print(f"{'target':<22}{'IC':>8}{'DA_sig':>8}{'triv_sign':>11}{'IC_trivpos':>12}  интерпретация")
    for name in CAND:
        try:
            y = get_target(name, df)
            pred, yt = oos_pred(X, y)
            ic = spearmanr(pred, yt).correlation
            sig = yt.abs() > yt.abs().median()
            da = float((np.sign(pred[sig]) == np.sign(yt[sig])).mean())
            pp = pos.reindex(yt.index)
            triv = float((np.sign(yt) == pp).mean())           # знак таргета = тек. положение к EMA?
            ic_triv = spearmanr(pp.fillna(0), yt).correlation   # IC тривиального предиктора (режим)
            if triv > 0.85 or (ic_triv == ic_triv and abs(ic_triv) > 0.5 * abs(ic)):
                note = "⚠ персистентность режима (не direction-эдж)"
            elif da > 0.52 and ic > 0:
                note = "✅ реальный direction (слабый)"
            else:
                note = "· неопределённо"
            print(f"{name:<22}{ic:>8.3f}{da:>8.3f}{triv:>11.3f}{ic_triv:>12.3f}  {note}")
        except Exception as ex:
            print(f"{name:<22}  ERR {type(ex).__name__}: {str(ex)[:45]}")


if __name__ == "__main__":
    main()
