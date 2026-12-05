"""Честный walk-forward AUC из FreqAI backtesting_predictions (CLS V2).
Склеивает feather-предсказания identifier'а с разметкой (make_labels из _cls_screen — паритет с движком),
считает: single → AUC_ud (up vs down на барах up/down) + AUC_flat; meta → AUC(mwin) all + PPR-бары;
dual → AUC(lwin), AUC(swin). Только do_predict==1.
Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._cls_wf_auc <models_dir> <identifier> [...]"""
from __future__ import annotations
import glob, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from target_lab.core.data import load_feather
from target_lab._cls_screen import make_labels, USER, PAIR, TR

def auc(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); m = np.isfinite(y) & np.isfinite(p)
    if m.sum() < 60 or len(np.unique(y[m])) < 2: return float("nan")
    return float(roc_auc_score(y[m].astype(int), p[m]))

def main():
    mdir, idents = sys.argv[1], sys.argv[2:]
    df = load_feather(USER, "binance", PAIR, "1h", "futures", TR)
    L = make_labels(df); ppr = L.pop("_ppr_mask")
    for ident in idents:
        files = sorted(glob.glob(f"{mdir}/{ident}/backtesting_predictions/*.feather"))
        if not files: print(f"{ident}: нет feather"); continue
        P = pd.concat([pd.read_feather(f) for f in files]).drop_duplicates("date").set_index("date").sort_index()
        P.index = pd.to_datetime(P.index, utc=True)
        P = P[P.get("do_predict", 1) == 1]
        idx = P.index.intersection(df.index)
        P = P.loc[idx]
        out = [f"{ident:24s} окон={len(files):2d} баров={len(P):5d}"]
        if "up" in P.columns:                       # single
            y = L["cls3_h12_k10"].loc[idx]; ud = y.isin([-1.0, 1.0])
            s = (P["up"] / (P["up"] + P["down"] + 1e-12))[ud]
            out.append(f"AUC_ud={auc((y[ud] == 1.0), s):.3f}  AUC_flat={auc((y == 0.0), P['flat']):.3f}")
        if "mwin" in P.columns:                     # meta
            y = L["mwin_h12"].loc[idx]; pm = ppr.loc[idx].astype(bool)
            out.append(f"AUC_mwin={auc(y, P['mwin']):.3f}  PPR-бары({int(pm.sum())})={auc(y[pm], P['mwin'][pm]):.3f}")
        if "lwin" in P.columns:                     # dual
            out.append(f"AUC_lwin={auc(L['lwin_h12'].loc[idx], P['lwin']):.3f}  AUC_swin={auc(L['swin_h12'].loc[idx], P['swin']):.3f}")
        print("  ".join(out))

if __name__ == "__main__":
    main()
