"""
Ранжирование фич по XGBoost gain, усреднённое по walk-forward окнам одного identifier.
Отбор фич БЕЗ OOS-подглядывания (модели обучены на IS-периоде прогона).

Запуск (в контейнере freqai):
  docker run --rm -v /root/freqtrade-ai/models:/mnt/models -v /root/freqtrade-ai/scripts:/scripts \
    --entrypoint python3 freqtrade-ai-freqtrade-freqai:latest /scripts/extract_fi_rank.py /mnt/models/<ident> [TOPN]
"""
import joblib, glob, os, sys, re
from collections import defaultdict
import numpy as np

MODELS = sys.argv[1]
TOPN = int(sys.argv[2]) if len(sys.argv) > 2 else 40

jobs = sorted(glob.glob(MODELS + "/sub-train-*/*_model.joblib"))
if not jobs:
    sys.exit(f"нет *_model.joblib в {MODELS}")

# по каждому окну — нормированный gain на фичу, затем медиана по окнам
per_window = []
for j in jobs:
    try:
        booster = joblib.load(j).get_booster()
        tdf = booster.trees_to_dataframe()
    except Exception as e:
        print("skip", os.path.basename(j), repr(e)); continue
    g = defaultdict(float)
    for feat, gain in zip(tdf["Feature"], tdf["Gain"]):
        if feat != "Leaf":
            g[feat] += float(gain)
    tot = sum(g.values()) or 1.0
    per_window.append({k: v / tot for k, v in g.items()})

feats = set().union(*[set(w) for w in per_window])
med = {f: float(np.median([w.get(f, 0.0) for w in per_window])) for f in feats}
ranked = sorted(med.items(), key=lambda x: -x[1])

print(f"# FI-ранг {os.path.basename(MODELS)} | окон={len(per_window)} | фич={len(feats)}")
for i, (f, v) in enumerate(ranked[:TOPN], 1):
    # чистое имя для feature_keep: срезаем %-префикс и хвост _gen/пары/таймфрейма если есть
    clean = f.lstrip("%-").lstrip("&-")
    print(f"{i:>2}. {v:.4f}  {clean}")
