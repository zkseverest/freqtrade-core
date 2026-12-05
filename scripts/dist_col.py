import glob, sys, numpy as np, pandas as pd
model, col = sys.argv[1], sys.argv[2]
fs = sorted(glob.glob(f"/mnt/models/{model}/backtesting_predictions/*.feather"))
vals = []
for f in fs:
    df = pd.read_feather(f)
    if col in df.columns: vals.append(df[col].values)
v = np.concatenate(vals); v = v[~np.isnan(v)]
print(f"{model} [{col}]  n={len(v)} mean={v.mean():.3f} std={v.std():.3f} min={v.min():.3f} max={v.max():.3f}")
print("percentiles:", {f"p{p}": round(float(np.percentile(v,p)),3) for p in [50,60,70,80,90,95]})
for thr in [0.3,0.5,0.6,0.7,0.8,0.9,1.0,1.2]:
    print(f"  >+{thr}: {100*np.mean(v>thr):.1f}%   <-{thr}: {100*np.mean(v<-thr):.1f}%")
