import glob, os, sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
base="/mnt/models"
def load(model,col):
    out={}
    for f in sorted(glob.glob(f"{base}/{model}/backtesting_predictions/*.feather")):
        df=pd.read_feather(f)
        if col in df.columns: out[os.path.basename(f)]=df[col].values
    return out
def corr(m1,c1,m2,c2):
    A=load(m1,c1); B=load(m2,c2); common=sorted(set(A)&set(B))
    av,bv=[],[]
    for k in common:
        a,b=A[k],B[k]; n=min(len(a),len(b)); a,b=a[:n],b[:n]
        m=~(np.isnan(a)|np.isnan(b)); av.append(a[m]); bv.append(b[m])
    a=np.concatenate(av); b=np.concatenate(bv)
    s,_=spearmanr(a,b); return s,len(a)
pairs=[
 ("extrema↔atr_ratio","dtb1_real","&-dt_extrema","dta1_real","&-dt_atr_ratio"),
 ("extrema↔bb_width","dtb1_real","&-dt_extrema","dtd1_real","&-dt_bb_width"),
 ("atr_ratio↔bb_width","dta1_real","&-dt_atr_ratio","dtd1_real","&-dt_bb_width"),
]
print("Spearman corr предсказаний (|corr|→1 = дубль, →0 = ортогональны):")
for name,m1,c1,m2,c2 in pairs:
    try:
        s,n=corr(m1,c1,m2,c2); print(f"  {name:24s} = {s:+.3f}  (n={n})")
    except Exception as e:
        print(f"  {name:24s} ОШИБКА {e}")
