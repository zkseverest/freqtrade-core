import pandas as pd, numpy as np
# минимальный харнесс: вызвать _build_funding без полной инициализации стратегии
from PPRFreqAI_TC_money import PPRFreqAI_TC_money
df = pd.read_feather("/freqtrade/user_data/data/binance/futures/XMR_USDT_USDT-1h-futures.feather")
inst = PPRFreqAI_TC_money.__new__(PPRFreqAI_TC_money)  # без __init__
out = inst._build_funding(df.copy(), "XMR/USDT:USDT")
print("колонок:", len(out.columns), "| строк:", len(out))
for c in out.columns:
    v = out[c]
    print(f"  funding__{c}: nonzero={int((v!=0).sum())}/{len(v)} mean={v.mean():.4f} std={v.std():.4f} min={v.min():.3f} max={v.max():.3f}")
