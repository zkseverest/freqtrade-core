"""
Per-pair Top-10 FI (все пары) + сигнатура POS vs NEG. POS/NEG — из json.
Запуск в контейнере:
  docker exec -i freqtrade-freqai python3 - <ident> <posneg.json> < scripts/extract_perpair_fi_generic.py
"""
import joblib, numpy as np, json, glob, os, sys, re
from collections import defaultdict

ident = sys.argv[1]
pn = json.load(open(sys.argv[2]))
POS, NEG = set(pn["pos"]), set(pn["neg"])
TOPN = 10
MODELS = f"/freqtrade/user_data/models/{ident}"


def pair_of(path):
    m = re.search(r"sub-train-([A-Z0-9]+)_\d+", path)
    return m.group(1) if m else "?"


jobs = sorted(glob.glob(MODELS + "/*/*_model.joblib"))
print(f"# Per-pair Top-{TOPN} FI: {ident} | joblib={len(jobs)}\n")
if not jobs:
    sys.exit("нет joblib")

by_pair = defaultdict(list)
for j in jobs:
    by_pair[pair_of(j)].append(j)
for p in by_pair:
    js = sorted(by_pair[p]); by_pair[p] = js[:: max(1, len(js) // 3)][:3]

labels = None
pair_top = {}
presence_pos = defaultdict(int)
presence_neg = defaultdict(int)
for p, jlist in sorted(by_pair.items()):
    gains = defaultdict(float)
    for j in jlist:
        sub = os.path.dirname(j)
        if labels is None:
            md = glob.glob(sub + "/*metadata.json")
            labels = json.load(open(md[0]))["label_list"] if md else ["&-fwd_sharpe"]
        try:
            tdf = joblib.load(j).get_booster().trees_to_dataframe()
        except Exception as e:
            print("skip", j, repr(e)); continue
        for _, row in tdf.iterrows():
            if row["Feature"] != "Leaf":
                gains[row["Feature"]] += float(row["Gain"])
    tot = sum(gains.values()) or 1.0
    top = sorted(gains.items(), key=lambda x: -x[1])[:TOPN]
    pair_top[p] = [(f, 100 * g / tot) for f, g in top]
    for f, _ in top:
        if p in POS: presence_pos[f] += 1
        elif p in NEG: presence_neg[f] += 1

for p in sorted(pair_top):
    grp = "✅" if p in POS else ("❌" if p in NEG else "?")
    feats = ", ".join(f"{f.replace('%-','')}({g:.0f})" for f, g in pair_top[p])
    print(f"{grp} {p:<6}: {feats}")

npos = len([p for p in pair_top if p in POS])
nneg = len([p for p in pair_top if p in NEG])
print(f"\n# Сигнатура (присутствие в топ-{TOPN}): прибыльных={npos}, убыточных={nneg}\n")
print("| Фича | POS N (%) | NEG N (%) | Δ(POS−NEG) |")
print("|------|:--:|:--:|:--:|")
allf = set(presence_pos) | set(presence_neg)
rows = []
for f in allf:
    pp = presence_pos[f] / npos if npos else 0
    pn_ = presence_neg[f] / nneg if nneg else 0
    rows.append((f, presence_pos[f], pp, presence_neg[f], pn_, pp - pn_))
rows.sort(key=lambda x: -abs(x[5]))
for f, cp, pp, cn, pnv, d in rows[:22]:
    tag = " 🟢POS" if d >= 0.3 else (" 🔴NEG" if d <= -0.3 else "")
    print(f"| `{f.replace('%-','')}` | {cp} ({pp*100:.0f}%) | {cn} ({pnv*100:.0f}%) | {d*100:+.0f}пп{tag} |")
