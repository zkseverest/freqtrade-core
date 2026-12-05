"""WHOLE-фичсет БЕЗ hmm (hmm = C1 global-fit lookahead-leak, screening-only) — честная версия WHOLE."""
from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from feature_lab.core.pipeline import build_all_groups
from target_lab.core.data import load_feather
from target_lab._cls_screen import (make_labels, _fit_predict, metrics_cls3, metric_bin,
                                    GROUPS, P1, P2, USER, PAIR, TR, MARGIN)
df = load_feather(USER, "binance", PAIR, "1h", "futures", TR)
L = make_labels(df); ppr = L.pop("_ppr_mask")
groups = [g for g in GROUPS if g != "hmm"]
raw, _ = build_all_groups(df, groups); X = raw.replace([np.inf, -np.inf], np.nan)
H_of = {"cls3_h12_k10": 12, "cls3_h24_k15": 24, "lwin_h12": 12, "swin_h12": 12, "mwin_h12": 12}
print(f"### WHOLE без hmm: {len(groups)} групп, {X.shape[1]} фич")
for name, y in L.items():
    H = H_of[name]; is3 = name.startswith("cls3")
    fl = []
    for s in (11, 22, 33):
        r = _fit_predict(X, y, P2[0], P2[1], H, shuffle_seed=s)
        if r is None: continue
        a = metrics_cls3(*r, y)[0] if is3 else metric_bin(*r, y)
        if a == a: fl.append(a)
    floor = float(np.percentile(fl, 95)) if fl else 0.5
    r1 = _fit_predict(X, y, *P1, H); r2 = _fit_predict(X, y, *P2, H)
    if is3:
        a1, f1 = metrics_cls3(*r1, y); a2, f2 = metrics_cls3(*r2, y)
        print(f"{name:14s} AUC_ud {a1:.3f}/{a2:.3f}  AUC_flat {f1:.3f}/{f2:.3f}  пол {floor:.3f}  {'★' if a1>0.5+MARGIN and a2>0.5+MARGIN else ''}")
    elif name == "mwin_h12":
        a1 = metric_bin(*r1, y); a2 = metric_bin(*r2, y); m1 = metric_bin(*r1, y, ppr); m2 = metric_bin(*r2, y, ppr)
        print(f"{name:14s} AUC {a1:.3f}/{a2:.3f}  PPR-бары {m1:.3f}/{m2:.3f}  пол {floor:.3f}  {'★' if a1>0.5+MARGIN and a2>0.5+MARGIN else ''}")
    else:
        a1 = metric_bin(*r1, y); a2 = metric_bin(*r2, y)
        print(f"{name:14s} AUC {a1:.3f}/{a2:.3f}  пол {floor:.3f}  {'★' if a1>0.5+MARGIN and a2>0.5+MARGIN else ''}")
