"""
v17: сравнение метрик по парам × train_period + сравнение FI с базой v16_ppr_re_h24.
"""
import json, zipfile
from pathlib import Path
from collections import defaultdict
import pandas as pd

BT_DIR = Path("/root/freqtrade-ai/backtest_results")
OUT_DIR = Path("/root/freqtrade-ai/sessions/v17_compare")
OUT_DIR.mkdir(exist_ok=True)

TARGET_TAGS = ["v17_re_h24_t30","v17_re_h24_t60","v17_re_h24_t90","v17_re_h24_t180","v17_re_h24_t365"]
BASE_TAG = "v16_ppr_re_h24"

# ── 1. Per-pair metrics
def load_per_pair(zip_path):
    with zipfile.ZipFile(zip_path) as zf:
        json_main = [n for n in zf.namelist() if n.endswith(".json") and "config" not in n and "meta" not in n]
        if not json_main: return None, None
        with zf.open(json_main[0]) as f:
            d = json.load(f)
        cfg_f = [n for n in zf.namelist() if n.endswith("_config.json")]
        if cfg_f:
            with zf.open(cfg_f[0]) as f:
                cfg = json.load(f)
            ident = cfg.get("freqai",{}).get("identifier")
        else:
            ident = None
    if "strategy" not in d or not d["strategy"]: return None, None
    s = list(d["strategy"].keys())[0]
    return ident, d["strategy"][s].get("results_per_pair", [])

# Собираем для всех TARGET_TAGS + BASE_TAG
tag_to_rpp = {}
for zp in sorted(BT_DIR.glob("backtest-result-*.zip")):
    try:
        ident, rpp = load_per_pair(zp)
        if not ident: continue
        if ident in TARGET_TAGS + [BASE_TAG]:
            tag_to_rpp[ident] = rpp  # последний по сортировке (по времени)
    except Exception:
        pass

print(f"Найдено: {sorted(tag_to_rpp.keys())}")

# ── 2. Per-pair таблица по v17 (5 train periods)
rows = []
for tag in TARGET_TAGS:
    rpp = tag_to_rpp.get(tag, [])
    for p in rpp:
        if p["key"] == "TOTAL": continue
        rows.append({
            "tag": tag,
            "train_days": int(tag.split("_t")[1]),
            "pair": p["key"],
            "profit_pct": p.get("profit_total_pct", 0),
            "pf": p.get("profit_factor", 0) or 0,
            "trades": p.get("trades", 0),
            "wr": (p.get("winrate", 0) or 0) * 100,
        })
df = pd.DataFrame(rows)
df.to_csv(OUT_DIR / "v17_per_pair.csv", index=False)

# Pivot: pair × train_days = profit
pivot = df.pivot_table(index="pair", columns="train_days", values="profit_pct", aggfunc="first")
pivot.to_csv(OUT_DIR / "v17_pair_x_trainperiod_profit.csv")
print()
print("=== Per-pair profit % по train_period ===")
print(pivot.round(2).to_string())
print()

# Pivot для PF
pf_pivot = df.pivot_table(index="pair", columns="train_days", values="pf", aggfunc="first")
print("=== Per-pair PF ===")
print(pf_pivot.round(2).to_string())

# ── 3. Какой train_period лучший для каждой пары
pivot_filled = pivot.fillna(-999)
best_train = pivot_filled.idxmax(axis=1).rename("best_train_days")
best_profit = pivot_filled.max(axis=1).rename("best_profit")
worst_train = pivot_filled.idxmin(axis=1).rename("worst_train_days")
worst_profit = pivot_filled.min(axis=1).rename("worst_profit")
summary_per_pair = pd.concat([best_train, best_profit, worst_train, worst_profit], axis=1)
print()
print("=== Лучший/худший train_period для каждой пары ===")
print(summary_per_pair.to_string())

# ── 4. Сравнение FI v17_t60 vs base v16_ppr_re_h24
print()
print("=== FI сравнение v17_t60 vs v16_ppr_re_h24 (база) ===")
import subprocess
# v17 FI уже посчитан. Загружаем CSV
v17_csv = pd.read_csv("/root/freqtrade-ai/sessions/v17_fi_analysis.csv", index_col=0)
v16_csv = pd.read_csv("/root/freqtrade-ai/sessions/v16_fi_analysis.csv", index_col=0)

# Базовая колонка: v16_ppr_re_h24
base_fi = v16_csv["v16_ppr_re_h24"].sort_values(ascending=False)
v17_t60_fi = v17_csv["v17_re_h24_t60"].sort_values(ascending=False)

# Топ-15 базы
base_top15 = base_fi.head(15)
v17_t60_top15 = v17_t60_fi.head(15)

print("BASE v16_ppr_re_h24 top-15 vs v17_t60 top-15:")
print(f"{'Feature':45s} {'BASE FI':>10s} {'BASE rank':>10s} {'v17_t60 FI':>10s} {'v17_t60 rank':>12s} {'change':>10s}")
for f in base_top15.index:
    bf = base_fi[f] if f in base_fi.index else 0
    br = list(base_fi.index).index(f) + 1
    vf = v17_t60_fi.get(f, 0)
    vr = list(v17_t60_fi.index).index(f) + 1 if f in v17_t60_fi.index else "—"
    change = ""
    if isinstance(vr, int):
        diff = br - vr
        change = f"{'↑' if diff>0 else '↓' if diff<0 else '='}{abs(diff)}"
    print(f"  {f:43s} {bf:>10.4f} {br:>10d} {vf:>10.4f} {str(vr):>12s} {change:>10s}")

print()
# Также для каждого v17 — топ-5 фич и насколько отличается
print("=== Топ-5 FI на каждом train_period ===")
for tag in TARGET_TAGS:
    if tag in v17_csv.columns:
        top5 = v17_csv[tag].sort_values(ascending=False).head(5)
        print(f"\n{tag} (train={tag.split('_t')[1]}d):")
        for f, v in top5.items():
            print(f"  {f:40s} {v:.4f}")
