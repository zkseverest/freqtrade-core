"""Диагностика: какой список %-колонок стратегия эмитит СЕЙЧАС против metadata модели."""
import json, glob, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/freqtrade/user_data/strategies")
import importlib

cfg = json.load(open("/freqtrade/user_data/configs/ichimoku_hyp/ichi_clong_c1_2024.json"))
groups = cfg["freqai"]["fl_groups"]; keep = set(cfg["freqai"]["feature_keep"])

df = pd.read_feather("/freqtrade/user_data/data/binance/futures/ETH_USDT_USDT-1h-futures.feather")
df.index = pd.DatetimeIndex(df["date"])
src = df[["date","open","high","low","close","volume"]].copy()
src.index = pd.DatetimeIndex(src["date"])

cols = []
for g in groups:
    m = importlib.import_module({"time":"fl_time_features"}.get(g, f"fl_{g}"))
    feats = m.build(src.copy())
    for c in feats.columns:
        cols.append(f"%-{g}__{c}")
cur = [c for c in cols if c[2:] in keep] + ["%-ichimoku_long_mark"]

d = sorted(glob.glob("/freqtrade/user_data/models/ichi_clong_c1_2024/sub-train-ETH_*"))[0]
md = json.load(open(glob.glob(d+"/*_metadata.json")[0]))["training_features_list"]
print("сейчас n=%d  metadata n=%d  совпадают как списки: %s" % (len(cur), len(md), cur == md))
print("только сейчас:", [c for c in cur if c not in md])
print("только в metadata:", [c for c in md if c not in cur])
if len(cur) == len(md) and cur != md:
    for i,(a,b) in enumerate(zip(cur, md)):
        if a != b:
            print("первое расхождение порядка на позиции", i, a, "!=", b); break
