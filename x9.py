import json, zipfile, sys, os, glob
BR="/root/freqtrade-ai/backtest_results/xfc/"

def load(zp):
    p=BR+zp+".zip"
    if not os.path.exists(p): return None
    z=zipfile.ZipFile(p)
    mn=[n for n in z.namelist() if n.endswith(".json") and not n.endswith("_config.json")][0]
    d=json.loads(z.read(mn))
    st=d["strategy"]
    k=list(st.keys())[0]
    s=st[k]
    tr=s["trades"]
    prof=[t["profit_abs"] for t in tr]
    gw=sum(x for x in prof if x>0); gl=-sum(x for x in prof if x<0)
    return dict(zip=zp, n=len(tr), pnl=round(sum(prof),2), gw=round(gw,2), gl=round(gl,2),
                pf=round(gw/gl,3) if gl>0 else None,
                wr=round(100*sum(1 for x in prof if x>0)/len(tr),1) if tr else None,
                dd=round(s.get("max_drawdown_account",0)*100,2),
                durs=[t["trade_duration"] for t in tr],
                profs=[round(x,2) for x in prof])
out={}
for zp in sys.argv[1:]:
    r=load(zp)
    out[zp]=r
print(json.dumps(out))
