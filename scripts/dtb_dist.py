import glob, numpy as np, pandas as pd
fs = sorted(glob.glob("/mnt/models/dtb1_real/backtesting_predictions/*.feather"))
col = "&-dt_extrema"
vals = []
for f in fs:
    df = pd.read_feather(f)
    if col in df.columns:
        vals.append(df[col].values)
v = np.concatenate(vals)
v = v[~np.isnan(v)]
print(f"n={len(v)}  mean={v.mean():.3f}  std={v.std():.3f}  min={v.min():.3f}  max={v.max():.3f}")
print("percentiles:", {f"p{p}": round(float(np.percentile(v,p)),3) for p in [1,5,10,25,50,75,90,95,99]})
av = np.abs(v)
print("ABS percentiles:", {f"p{p}": round(float(np.percentile(av,p)),3) for p in [50,60,70,80,90,95]})
for thr in [0.1,0.2,0.3,0.4,0.5]:
    print(f"  |t2|>{thr}: {100*np.mean(av>thr):.1f}%   t2>+{thr}: {100*np.mean(v>thr):.1f}%   t2<-{thr}: {100*np.mean(v<-thr):.1f}%")
