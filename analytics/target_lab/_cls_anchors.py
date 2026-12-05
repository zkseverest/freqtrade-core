"""Тавтология-батарея для CLS-таргетов: AUC тривиальных past-only якорей (без ML).
Если якорь ≈ ML-AUC → ANCHOR (vol/геометрия), ML не добавляет. Для cls3 — AUC_ud на барах up/down."""
from __future__ import annotations
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from target_lab.core.data import load_feather
from target_lab._cls_screen import make_labels, P1, P2, USER, PAIR, TR

df = load_feather(USER, "binance", PAIR, "1h", "futures", TR)
L = make_labels(df); ppr = L.pop("_ppr_mask")
h, l, c = df["high"], df["low"], df["close"]
tr_ = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
atr = tr_.ewm(alpha=1/14, adjust=False).mean()
A = {
    "atr_pct": atr / c,
    "vol_pct_200": ((h - l) / c).rolling(14).mean().rolling(200, min_periods=100).rank(pct=True),
    "past_ret_12": (c / c.shift(12) - 1) / (atr / c),
    "c1_pos": (c - l.shift(1)) / (h.shift(1) - l.shift(1)).replace(0, np.nan) - 0.5,
    "ema20_slope": c.ewm(span=20, adjust=False).mean().diff(),
    "rv_ratio_24_200": c.pct_change().rolling(24).std() / c.pct_change().rolling(200).std(),
}
def auc_signed(a, yb):
    m = a.notna() & yb.notna()
    if m.sum() < 100 or yb[m].nunique() < 2: return float("nan")
    v = roc_auc_score(yb[m].astype(int), a[m]); return max(v, 1 - v)  # знак якоря не важен
print("### ТАВТОЛОГИЯ-БАТАРЕЯ CLS (AUC якоря, ориентация по модулю; test 2025 | 2026H1)")
for name, y in L.items():
    for per, (_, te) in (("25", P1), ("26", P2)):
        m = (df.index >= te[0]) & (df.index < te[1])
        if name.startswith("cls3"):
            sel = m & y.isin([-1.0, 1.0]); yb = (y[sel] == 1.0).astype(float)
        else:
            sel = m; yb = y[sel]
        row = {k: auc_signed(v[sel], yb) for k, v in A.items()}
        best = max(row, key=lambda k: row[k] if row[k] == row[k] else 0)
        print(f"{name:14s} {per}: " + "  ".join(f"{k}={v:.3f}" for k, v in row.items()) + f"   ← max {best}")
    if name == "mwin_h12":
        for per, (_, te) in (("25", P1), ("26", P2)):
            m = (df.index >= te[0]) & (df.index < te[1]) & ppr.astype(bool)
            row = {k: auc_signed(v[m], y[m]) for k, v in A.items()}
            print(f"{name:14s} {per} PPR-бары: " + "  ".join(f"{k}={v:.3f}" for k, v in row.items()))
