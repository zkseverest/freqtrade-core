import importlib, glob, os, pandas as pd
df = pd.read_feather("/freqtrade/user_data/data/binance/futures/XMR_USDT_USDT-1h-futures.feather")
if "date" in df.columns: df = df.set_index("date")
inv = {}
for f in sorted(glob.glob("/freqtrade/user_data/strategies/fl_*.py")):
    name = os.path.basename(f)[:-3]
    try:
        m = importlib.import_module(name)
        if hasattr(m,"GROUP") and hasattr(m,"build"):
            cols = list(m.build(df.copy()).columns)
            inv[m.GROUP] = cols
    except Exception as e:
        print(f"FAIL {name}: {e}")
for g in sorted(inv):
    print(f"{g} ({len(inv[g])}): " + " ".join(f"{g}__{c}" for c in inv[g]))
