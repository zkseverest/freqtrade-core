"""
Per-pair Top-10 FI для v18_deriv (все 30 пар) + сигнатура прибыльные vs убыточные.
Запуск в контейнере: docker exec -i freqtrade-freqai python3 - v18_deriv_fi < scripts/extract_perpair_fi_v18.py
"""
import joblib, numpy as np, json, glob, os, sys, re
from collections import defaultdict

ident = sys.argv[1] if len(sys.argv) > 1 else "v18_deriv_fi"
MODELS = f"/freqtrade/user_data/models/{ident}"

# Группы P&L из per-pair таблицы v18_deriv (21 прибыльных / 9 убыточных)
POS = {"XMR","ADA","DOGE","AAVE","SUSHI","BAND","SUI","XRP","LINK","BNB","AVAX",
       "ETH","IOTA","DOT","NEAR","HBAR","QTUM","EGLD","ATOM","BCH","LTC"}
NEG = {"TON","BTC","SOL","ARPA","1INCH","TAO","OP","ZEC","FIL"}
TOPN = 10


def pair_of(path):
    m = re.search(r"sub-train-([A-Z0-9]+)_\d+", path)
    return m.group(1) if m else "?"


jobs = sorted(glob.glob(MODELS + "/*/*_model.joblib"))
print(f"# Per-pair Top-{TOPN} FI: {ident} | joblib={len(jobs)}\n")
if not jobs:
    sys.exit("нет joblib — модель ещё не сохранена?")

by_pair = defaultdict(list)
for j in jobs:
    by_pair[pair_of(j)].append(j)
# до 3 окон на пару (скорость vs стабильность)
for p in by_pair:
    js = sorted(by_pair[p])
    by_pair[p] = js[:: max(1, len(js) // 3)][:3]

labels = None
pair_top = {}                     # pair -> [(feat, gain%)]
presence_pos = defaultdict(int)   # feat -> в скольких POS-пар в топ-10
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

# ── Per-pair top-10 ──
for p in sorted(pair_top):
    grp = "✅" if p in POS else ("❌" if p in NEG else "?")
    feats = ", ".join(f"{f.replace('%-','')}({g:.0f})" for f, g in pair_top[p])
    print(f"{grp} {p:<6}: {feats}")

# ── Сигнатура: присутствие фичи в топ-10 у прибыльных vs убыточных ──
npos, nneg = len([p for p in pair_top if p in POS]), len([p for p in pair_top if p in NEG])
print(f"\n# Сигнатура (присутствие в топ-{TOPN}): прибыльных={npos}, убыточных={nneg}\n")
print("| Фича | POS N (%) | NEG N (%) | Δ(POS−NEG) |")
print("|------|:--:|:--:|:--:|")
allf = set(presence_pos) | set(presence_neg)
rows = []
for f in allf:
    pp = presence_pos[f] / npos if npos else 0
    pn = presence_neg[f] / nneg if nneg else 0
    rows.append((f, presence_pos[f], pp, presence_neg[f], pn, pp - pn))
rows.sort(key=lambda x: -abs(x[5]))   # сначала самые дискриминирующие
for f, cp, pp, cn, pn, d in rows[:20]:
    tag = " 🟢POS" if d >= 0.3 else (" 🔴NEG" if d <= -0.3 else "")
    print(f"| `{f.replace('%-','')}` | {cp} ({pp*100:.0f}%) | {cn} ({pn*100:.0f}%) | {d*100:+.0f}пп{tag} |")
