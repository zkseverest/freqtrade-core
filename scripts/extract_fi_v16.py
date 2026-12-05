"""
Per-target FI агрегатор для v16 (методология агента 06: per-pair → between-pairs).

Нативный multi-output XGBoost (one_output_per_tree): дерево i относится к таргету
labels[i % n_targets]. Суммируем gain по фиче внутри каждого таргета.

Уровень 1 (per-pair): для каждой пары суммируем gain по всем её train-окнам,
                      нормируем, берём топ-15 на каждый таргет.
Уровень 2 (between-pairs): для каждого таргета — в скольких пар фича в топ-15.

Запуск: docker exec -i freqtrade-freqai python3 < scripts/extract_fi_v16.py <identifier>
"""
import joblib, numpy as np, json, glob, os, sys, re
from collections import defaultdict

ident = sys.argv[1] if len(sys.argv) > 1 else "v16_dual_g3_sm_31p"
MODELS = f"/freqtrade/user_data/models/{ident}"
jobs = sorted(glob.glob(MODELS + "/*/*_model.joblib"))
print(f"# Per-target FI: {ident} — joblib={len(jobs)}\n")
if not jobs:
    sys.exit(0)

# pair из имени sub-train-<PAIR>_<ts>
def pair_of(path):
    m = re.search(r"sub-train-([A-Z0-9]+)_\d+", path)
    return m.group(1) if m else "?"

# Группируем joblib по паре; берём до 3 окон на пару (скорость vs стабильность)
by_pair = defaultdict(list)
for j in jobs:
    by_pair[pair_of(j)].append(j)
for p in by_pair:
    by_pair[p] = sorted(by_pair[p])[::max(1, len(by_pair[p]) // 3)][:3]

labels = None
# per-pair: {pair: {label: {feat: gain}}}
pair_fi = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))

for p, jlist in by_pair.items():
    for j in jlist:
        sub = os.path.dirname(j)
        if labels is None:
            md = glob.glob(sub + "/*metadata.json")
            labels = json.load(open(md[0]))["label_list"] if md else []
        nt = len(labels)
        try:
            tdf = joblib.load(j).get_booster().trees_to_dataframe()
        except Exception as e:
            print("skip", j, repr(e)); continue
        for _, row in tdf.iterrows():
            if row["Feature"] == "Leaf":
                continue
            lab = labels[int(row["Tree"]) % nt]
            pair_fi[p][lab][row["Feature"]] += float(row["Gain"])

pairs = sorted(pair_fi.keys())
print(f"Пар обработано: {len(pairs)} | таргеты: {labels}\n")

# Уровень 2: between-pairs presence в топ-15 на каждый таргет
for lab in labels:
    presence = defaultdict(int)
    rank_acc = defaultdict(list)
    for p in pairs:
        g = pair_fi[p][lab]
        tot = sum(g.values()) or 1.0
        top = sorted(g.items(), key=lambda x: -x[1])[:15]
        for rank, (f, v) in enumerate(top, 1):
            presence[f] += 1
            rank_acc[f].append(rank)
    rows = sorted(presence.items(), key=lambda x: -x[1])[:20]
    print(f"## {lab} — between-pairs (в топ-15 у N из {len(pairs)} пар)\n")
    print("| Фича | N пар | avg rank |")
    print("|------|------:|---------:|")
    for f, n in rows:
        ar = np.mean(rank_acc[f])
        tag = " 🟢" if n >= 0.7 * len(pairs) else ""
        print(f"| `{f}` | {n}/{len(pairs)}{tag} | {ar:.1f} |")
    print()
