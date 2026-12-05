import glob, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
for cell,cap in [("g2",None),("g2a",3.0),("g2b",3.5)]:
    fr=[]
    for tag in ("2024","solo","oos26"):
        for f in sorted(glob.glob(f"/freqtrade/user_data/models/ichi_e24_{cell}_{tag}/backtesting_predictions/*.feather")):
            fr.append(pd.read_feather(f))
    p=pd.concat(fr,ignore_index=True); s=p["&-mfe"].dropna()
    print(f"{cell} (cap {cap}): n={len(s)} p50={s.median():.2f} p95={np.percentile(s,95):.2f} p99={np.percentile(s,99):.2f} max={s.max():.2f}")
