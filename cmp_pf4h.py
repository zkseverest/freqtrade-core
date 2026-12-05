"""Регрессия портфельного 4h-бота: сделки pf (3 пары) против одиночных ref25/ref28/ref29 посделочно."""
import glob, json, os, zipfile
D="/root/freqtrade-ai/backtest_results"
runs={}
for z in sorted(glob.glob(f"{D}/backtest-result-2026-10-14_15-*.zip")+glob.glob(f"{D}/backtest-result-2026-10-15_0*.zip")):
    with zipfile.ZipFile(z) as zf:
        ident=None; trades=[]
        for n in zf.namelist():
            if n.endswith("_config.json"): ident=(json.loads(zf.read(n)).get("freqai") or {}).get("identifier")
        for n in zf.namelist():
            if n.endswith(".json") and not n.endswith("_config.json") and "market_change" not in n and not n.endswith(".meta.json"):
                d=json.loads(zf.read(n))
                if isinstance(d,dict) and "strategy" in d:
                    for s in d["strategy"].values(): trades=s["trades"]
    if ident and ident.startswith("pf4h_"): runs[ident]=(os.path.basename(z),trades)
KEY=("pair","open_date","close_date","is_short","open_rate","close_rate","amount","profit_abs","exit_reason","enter_tag")
def norm(t): return tuple(t.get(k) for k in KEY)
import sys
pf=runs[sys.argv[1] if len(sys.argv)>1 else "pf4h_pf"][1]
pairs_in=set(t["pair"] for t in pf)
print("zip:", {k:v[0] for k,v in runs.items()})
tot_ok=True
for ref,pair in (("pf4h_ref25","ETH/USDT:USDT"),("pf4h_ref28","XLM/USDT:USDT"),("pf4h_ref29","XRP/USDT:USDT")):
    if pair not in pairs_in: continue
    a=[norm(t) for t in runs[ref][1]]; b=[norm(t) for t in pf if t["pair"]==pair]
    same=a==b; tot_ok&=same
    pa=round(sum(t["profit_abs"] for t in runs[ref][1]),4); pb=round(sum(t["profit_abs"] for t in pf if t["pair"]==pair),4)
    print(f"{pair}: эталон {len(a)} сделок {pa} · портфель {len(b)} сделок {pb} · совпадение посделочно: {same}")
    if not same:
        for i,(x,y) in enumerate(zip(a,b)):
            if x!=y: print("  первое расхождение #",i, x, "\n                    ", y); break
print("ИТОГ:", "бит-в-бит" if tot_ok else "РАСХОЖДЕНИЕ", "· портфель всего", len(pf), "сделок", round(sum(t["profit_abs"] for t in pf),2))
