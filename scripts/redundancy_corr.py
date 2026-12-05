import glob, os, numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
A_model, A_col = "dtd1_real", "&-dt_bb_width"
B_model, B_col = "dta1_real", "&-dt_atr_ratio"
base="/mnt/models"
def load(model,col):
    out={}
    for f in sorted(glob.glob(f"{base}/{model}/backtesting_predictions/*.feather")):
        key=os.path.basename(f).replace(f"{model}","")
        df=pd.read_feather(f)
        if col in df.columns: out[os.path.basename(f)]=df[col].values
    return out
A=load(A_model,A_col); B=load(B_model,B_col)
common=sorted(set(A)&set(B))
print(f"общих prediction-файлов: {len(common)} (A={len(A)} B={len(B)})")
av,bv=[],[]
for k in common:
    a,b=A[k],B[k]
    n=min(len(a),len(b)); a,b=a[:n],b[:n]
    m=~(np.isnan(a)|np.isnan(b)); av.append(a[m]); bv.append(b[m])
a=np.concatenate(av); b=np.concatenate(bv)
sp,_=spearmanr(a,b); pe,_=pearsonr(a,b)
print(f"n={len(a)}")
print(f"Spearman corr(bb_width_pred, atr_ratio_pred) = {sp:.3f}")
print(f"Pearson  corr = {pe:.3f}")
# по парам
print("по парам (Spearman):")
for pair in ["xmr","aave","xrp","eth","sui"]:
    ai=[A[k] for k in common if f"_{pair}_" in k]; bi=[B[k] for k in common if f"_{pair}_" in k]
    if not ai: continue
    aa=np.concatenate([x[:min(len(x),len(y))] for x,y in zip(ai,bi)])
    bb=np.concatenate([y[:min(len(x),len(y))] for x,y in zip(ai,bi)])
    m=~(np.isnan(aa)|np.isnan(bb)); s,_=spearmanr(aa[m],bb[m])
    print(f"  {pair}: {s:.3f}  (n={m.sum()})")
