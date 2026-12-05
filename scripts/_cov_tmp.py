import pandas as pd,os
os.chdir("/freqtrade/user_data/data/binance/futures")
pairs="XMR AAVE XRP ETH SUI DOT BCH SOL ATOM OP 1000SHIB ADA AVAX DASH XLM BNB IOTA LTC ZEC BTC EGLD 1INCH".split()
for p in pairs:
    row=[p]
    for k in ["1h-futures","2h-futures","4h-futures","1h-funding_rate","1h-mark"]:
        f=f"{p}_USDT_USDT-{k}.feather"
        if os.path.exists(f):
            d=pd.read_feather(f); row.append(f"{k}:{str(d.date.min())[:10]}..{str(d.date.max())[5:13]}")
        else: row.append(f"{k}:-")
    print(" | ".join(row))
d=pd.read_feather("ETH_USDT_USDT-1h-funding_rate.feather");print(d.tail(3));print(d.date.diff().value_counts().head())
