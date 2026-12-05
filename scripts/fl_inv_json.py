import importlib, glob, os, json, pandas as pd
df = pd.read_feather("/freqtrade/user_data/data/binance/futures/XMR_USDT_USDT-1h-futures.feather")
if "date" in df.columns: df = df.set_index("date")
inv = {}
for f in sorted(glob.glob("/freqtrade/user_data/strategies/fl_*.py")):
    name = os.path.basename(f)[:-3]
    try:
        m = importlib.import_module(name)
        if hasattr(m,"GROUP") and hasattr(m,"build"):
            inv[m.GROUP] = [f"{m.GROUP}__{c}" for c in m.build(df.copy()).columns]
    except Exception as e: pass
json.dump(inv, open("/scripts/fl_inventory.json","w"), indent=0)
print("groups:", len(inv), "total cols:", sum(len(v) for v in inv.values()))
