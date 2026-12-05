import json, zipfile, sys
import pandas as pd, numpy as np
def load(p):
    z=zipfile.ZipFile(p); n=z.namelist()
    r=[x for x in n if x.endswith(".json") and "config" not in x and "market_change" not in x]
    d=json.loads(z.read(r[0])); k=list(d["strategy"].keys())[0]
    t=pd.DataFrame(d["strategy"][k]["trades"])
    t["open_date"]=pd.to_datetime(t["open_date"],utc=True); t["close_date"]=pd.to_datetime(t["close_date"],utc=True)
    return t
a=load(sys.argv[1]); b=load(sys.argv[2])
for nm,t in (("БАЗА",a),("TPX",b)):
    dur=(t["close_date"]-t["open_date"]).dt.total_seconds()/3600
    print(f"{nm}: n={len(t)}  причины={t['exit_reason'].value_counts().to_dict()}")
    print(f"      длительность ч: медиана {dur.median():.1f}, средн {dur.mean():.1f}, макс {dur.max():.1f}")
    print(f"      суммарные часы в позиции: {dur.sum():.0f}")
sa=set(a["open_date"]); sb=set(b["open_date"])
print(f"\nобщих входов: {len(sa&sb)}; только в базе: {len(sa-sb)}; только в TPX: {len(sb-sa)}")
com=sorted(sa&sb)
ja=a.set_index("open_date").loc[com]; jb=b.set_index("open_date").loc[com]
dd=(jb["profit_ratio"]-ja["profit_ratio"])
print(f"на ОБЩИХ входах: Δprofit_ratio сумма {dd.sum():+.4f}, медиана {dd.median():+.5f}, "
      f"улучшилось {int((dd>1e-9).sum())}, ухудшилось {int((dd<-1e-9).sum())}, без изм. {int((dd.abs()<=1e-9).sum())}")
print(f"PF на общих: база {ja.loc[ja.profit_abs>0,'profit_abs'].sum()/-ja.loc[ja.profit_abs<0,'profit_abs'].sum():.2f}, "
      f"TPX {jb.loc[jb.profit_abs>0,'profit_abs'].sum()/-jb.loc[jb.profit_abs<0,'profit_abs'].sum():.2f}")
