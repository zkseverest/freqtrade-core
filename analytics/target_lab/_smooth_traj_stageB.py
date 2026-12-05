"""СТАДИЯ B — per-group DA для лучших вариантов сглаж. мульти-траектории.
Проверка «не топит ли монолит группу-носитель знака» (урок T28). Гейт: группа с
DA_conf > base+0.04 на ОБОИХ периодах = реальный лид. Иначе direction-набор закрыт по DA.
Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._smooth_traj_stageB
"""
from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from xgboost import XGBRegressor
from feature_lab.core.pipeline import build_all_groups
from target_lab.core.data import load_feather
from target_lab._smooth_traj_triage import labels, HSETS, GROUPS, P1, P2

USER = "/home/dev/trade/user-data-ai"; PAIR = "ETH/USDT:USDT"; TR = "20240101-20260630"
VARIANTS = ["T1_strong", "T5_mono"]      # лучшие по IS-DA
HSET = "short"                            # где IS-сигнал был сильнее всего
# полный список групп (21 рабочая на 1h ETH-solo)
ALLG = GROUPS + ["regime", "divergence", "swing_position", "speed", "sequence_patterns",
                 "ichimoku", "strategy_metrics", "volume", "hmm"]


def fit_da(X, y, fsign, tr, te, hz):
    ok = y.notna()
    tri = X.index[((X.index >= tr[0]) & (X.index < tr[1])) & ok]
    if len(tri) > hz: tri = tri[:-hz]
    te_m = (X.index >= te[0]) & (X.index < te[1])
    tei = X.index[te_m & ok & fsign.notna()]
    if len(tri) < 300 or len(tei) < 100: return None
    m = XGBRegressor(n_estimators=200, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                     learning_rate=0.05, tree_method="hist", random_state=42, n_jobs=4, verbosity=0)
    m.fit(X.loc[tri], y.loc[tri]); pred = m.predict(X.loc[tei])
    sf = fsign.loc[tei].values; sp = np.sign(pred)
    thr = np.quantile(np.abs(pred), 2/3); cf = np.abs(pred) >= thr
    da_c = float((sp[cf] == sf[cf]).mean()) if cf.sum() > 30 else float("nan")
    return da_c


def main():
    df = load_feather(USER, "binance", PAIR, "1h", "futures", TR)
    Xg = {}
    for g in ALLG:
        try:
            raw, _ = build_all_groups(df, [g])
            if raw.shape[1]: Xg[g] = raw.replace([np.inf, -np.inf], np.nan)
        except Exception:
            pass
    pts, clips = HSETS[HSET]; hz = pts[-1]
    fsign = np.sign(df["close"].shift(-hz) / df["close"] - 1.0)
    L = labels(df, pts, clips)
    b1 = max((lambda u: (u, 1 - u))(float((fsign[(df.index >= P1[1][0]) & (df.index < P1[1][1])].dropna() > 0).mean())))
    b2 = max((lambda u: (u, 1 - u))(float((fsign[(df.index >= P2[1][0]) & (df.index < P2[1][1])].dropna() > 0).mean())))
    print(f"### СТАДИЯ B per-group DA_conf | {HSET}{pts} Hmax={hz}h | base25={b1:.3f} base26={b2:.3f} | гейт +0.04")
    for var in VARIANTS:
        y = L[var]
        print(f"\n── вариант {var} ──  (★ = DA_conf>base+0.04 на ОБОИХ)")
        print(f"{'группа':18s}{'DA25':>8s}{'DA26':>8s}   оба?")
        hits = []
        for g, X in Xg.items():
            d1 = fit_da(X, y, fsign, P1[0], P1[1], hz)
            d2 = fit_da(X, y, fsign, P2[0], P2[1], hz)
            if d1 is None or d2 is None: continue
            both = (d1 >= b1 + 0.04) and (d2 >= b2 + 0.04)
            if both: hits.append(g)
            print(f"{g:18s}{d1:>8.3f}{d2:>8.3f}   {'★' if both else ''}")
        print(f"  → групп с двусторонним DA-эджем: {len(hits)} {hits if hits else ''}")


if __name__ == "__main__":
    main()
