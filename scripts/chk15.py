import pandas as pd
lim = {"5m": 300, "15m": 900}
for tf in ["5m", "15m"]:
    d = pd.read_feather(f"/data/binance/futures/ETH_USDT_USDT-{tf}-futures.feather")
    gaps = int((d.date.diff().dt.total_seconds() > lim[tf]).sum())
    print(tf, "строк", len(d), "|", d.date.min(), "->", d.date.max(), "| разрывов", gaps)
