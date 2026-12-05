import glob, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
for c in ["g2abin","g0bin"]:
    fr=[]
    for tag in ("2024","solo","oos26"):
        for f in sorted(glob.glob(f"/freqtrade/user_data/models/ichi_e24_{c}_{tag}/backtesting_predictions/*.feather")):
            fr.append(pd.read_feather(f))
    p=pd.concat(fr,ignore_index=True); s=p["&-trend_slope"].dropna()
    print(f"{c}: pred meta p5={np.percentile(s,5):.2f} p50={s.median():.2f} p95={np.percentile(s,95):.2f} min={s.min():.2f} max={s.max():.2f}")
