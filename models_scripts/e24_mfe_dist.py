"""Распределение метки MFE (без потолка) и предсказанного &-mfe (что уходит в Ур.2)."""
import glob, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, "/freqtrade/user_data/models")
from eth_long_s1_regime_select import DATA, ichimoku_gate_long
from eth_clong_tree import atr_wilder

df = pd.read_feather(DATA); df.index = pd.DatetimeIndex(df["date"])
gate = ichimoku_gate_long(df).fillna(False)
sel = (df.index >= "2024-01-01") & (df.index < "2026-01-01")
atr = atr_wilder(df).to_numpy(float)
close = df["close"].to_numpy(float); high = df["high"].to_numpy(float)
n = len(df); K = 24; SL = 1.5
lab = np.full(n, np.nan)
for t in range(n - K):
    a = atr[t]
    if np.isfinite(a) and a > 0 and gate.iloc[t]:
        lab[t] = max(0.0, high[t+1:t+K+1].max() - close[t]) / (SL * a)
m = np.isfinite(lab) & sel
v = lab[m]
print(f"=== МЕТКА &-mfe (от 0, БЕЗ потолка), long-гейт 2024+2025, n={len(v)} ===")
qs = [0,10,25,50,75,90,95,99,100]
print("перцентили R:", {f"p{q}": round(float(np.percentile(v,q)),2) for q in qs})
print(f"среднее {v.mean():.2f}  макс {v.max():.2f}")
for L in (2.5, 3.0, 3.5, 5.0):
    print(f"  доля MFE > {L}R: {(v>L).mean()*100:.1f}%")
# рычаг хвоста на квадратичную ошибку регрессора (голова минимизирует Σ(y-ŷ)²; y² ~ вклад дисперсии)
tot = (v**2).sum()
for L in (3.0, 3.5):
    print(f"  вклад баров >{L}R в Σ(label²): {(v[v>L]**2).sum()/tot*100:.1f}%  (их доля по числу {(v>L).mean()*100:.1f}%)")

# что реально предсказано и уходит в Ур.2 (g2 inference)
frames=[]
for tag in ("2024","solo","oos26"):
    for f in sorted(glob.glob(f"/freqtrade/user_data/models/ichi_e24_g2_{tag}/backtesting_predictions/*.feather")):
        frames.append(pd.read_feather(f))
if frames:
    p = pd.concat(frames, ignore_index=True)
    col = "&-mfe" if "&-mfe" in p.columns else [c for c in p.columns if "mfe" in c.lower()]
    print(f"\n=== ПРЕДСКАЗАННЫЙ &-mfe (вход в Ур.2), g2, все окна, n={len(p)} ===")
    print("колонки mfe:", [c for c in p.columns if "mfe" in c.lower()])
    s = p["&-mfe"].dropna()
    print("перцентили R:", {f"p{q}": round(float(np.percentile(s,q)),2) for q in qs})
    print(f"среднее {s.mean():.2f}  мин {s.min():.2f}  макс {s.max():.2f}")
else:
    print("предсказаний g2 не найдено")
