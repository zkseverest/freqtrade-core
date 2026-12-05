"""
PinBarFreqAI: Feature Importance + Мультиколлинеарность
=======================================================
Сравнение FI профилей v0_1 vs v0_2 по парам BTC/ETH/DOGE.
Анализ мультиколлинеарности новых признаков (группы D/E/F/G).
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

OUT_DIR = Path("/home/dev/trade/analytics")
FI_FILE = Path("/home/dev/trade/user-data-ai/fi_results.json")

with open(FI_FILE) as f:
    raw = json.load(f)

# ── Подготовка данных ─────────────────────────────────────────────────────────
# Новые фичи v0_2 (группы D/E/F/G)
NEW_FEATURES = {
    "%-noise_ratio", "%-pb_risk_vs_atr", "%-sl_zone_touches",
    "%-close_position_10", "%-roc_3h", "%-prev_was_bearish", "%-prev_was_bullish",
    "%-tail_penetration", "%-pb_vol_vs_prev", "%-close_vs_hl2",
    "%-st_aligned", "%-dist_st_atr",
}

# Группы фич для раскраски
FEATURE_GROUPS = {
    "TA expand (1h/4h)": lambda f: any(x in f for x in ["_1h", "_4h"]) and "%-" in f,
    "Candle structure": lambda f: any(x in f for x in ["body", "wick", "hlc3", "pct_gen"]),
    "PPR/Pin": lambda f: any(x in f for x in ["ppr_", "pb_", "ctx_", "is_bull", "is_bear"]),
    "Context (VWAP/Ichi/ST)": lambda f: any(x in f for x in ["vwap", "ichi", "kc_", "supertrend", "frac"]),
    "HTF (4h/1d)": lambda f: any(x in f for x in ["%-4h_", "%-1d_"]),
    "Time": lambda f: any(x in f for x in ["day_of_week", "hour_of_day", "is_weekend"]),
    "NEW D/E/F/G": lambda f: f in NEW_FEATURES,
}

def get_group(feat):
    # Проверяем NEW первым
    if feat in NEW_FEATURES:
        return "NEW D/E/F/G"
    for group, fn in FEATURE_GROUPS.items():
        if group != "NEW D/E/F/G" and fn(feat):
            return group
    return "Other"

GROUP_COLORS = {
    "TA expand (1h/4h)": "#4e79a7",
    "Candle structure": "#f28e2b",
    "PPR/Pin": "#e15759",
    "Context (VWAP/Ichi/ST)": "#76b7b2",
    "HTF (4h/1d)": "#59a14f",
    "Time": "#edc948",
    "NEW D/E/F/G": "#ff1744",
    "Other": "#bab0ac",
}

pairs = ["BTC", "ETH", "DOGE"]
versions = ["pinbar_v0_1_fi", "pinbar_v0_2_fi"]

# ── Рисуем ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(28, 22))
fig.suptitle("PinBarFreqAI: Feature Importance — v0_1 vs v0_2 по парам", fontsize=16, fontweight="bold")

gs = gridspec.GridSpec(3, 2, hspace=0.35, wspace=0.45, left=0.18, right=0.95, top=0.93, bottom=0.05)

TOP_N = 25

for col_idx, version in enumerate(versions):
    v_label = "v0_1 (166 фич)" if "v0_1" in version else "v0_2 (176 фич, +D/E/F/G)"

    for row_idx, pair in enumerate(pairs):
        ax = fig.add_subplot(gs[row_idx, col_idx])

        fi_data = raw.get(version, {}).get(pair, [])
        if not fi_data:
            ax.text(0.5, 0.5, "Нет данных", ha="center", va="center")
            continue

        # Top N по абсолютному значению
        sorted_fi = sorted(fi_data, key=lambda x: abs(x[1]), reverse=True)[:TOP_N]
        sorted_fi.reverse()  # для горизонтального barh

        feats = [x[0] for x in sorted_fi]
        vals = [x[1] for x in sorted_fi]

        # Укорачиваем названия
        short_names = []
        for f in feats:
            name = f.replace("%-", "").replace("BTC/USDTUSDT", "btc").replace("ETH/USDTUSDT", "eth").replace("DOGE/USDTUSDT", "doge")
            if len(name) > 35:
                name = name[:33] + ".."
            short_names.append(name)

        colors = [GROUP_COLORS.get(get_group(f), "#bab0ac") for f in feats]

        bars = ax.barh(range(len(vals)), vals, color=colors, edgecolor="white", linewidth=0.3)

        # Выделяем новые фичи жирной рамкой
        for i, f in enumerate(feats):
            if f in NEW_FEATURES:
                bars[i].set_edgecolor("#ff1744")
                bars[i].set_linewidth(2)

        ax.set_yticks(range(len(short_names)))
        ax.set_yticklabels(short_names, fontsize=7)
        ax.set_title(f"{pair} — {v_label}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Avg Feature Importance (split)", fontsize=8)
        ax.axvline(x=0, color="gray", linewidth=0.5)

# Легенда групп
legend_elements = [plt.Rectangle((0, 0), 1, 1, facecolor=c, label=g)
                   for g, c in GROUP_COLORS.items()]
fig.legend(handles=legend_elements, loc="lower center", ncol=4, fontsize=9,
           bbox_to_anchor=(0.5, -0.01))

out_path = OUT_DIR / "pinbar_fi_comparison.png"
fig.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved: {out_path}")

# ── Таблица: новые фичи D/E/F/G и их FI ранги ───────────────────────────────
print("\n" + "="*80)
print("НОВЫЕ ФИЧИ (D/E/F/G) — позиция в рейтинге FI по парам")
print("="*80)
print(f"{'Feature':<30} | {'BTC v0_2':>10} | {'ETH v0_2':>10} | {'DOGE v0_2':>10} | {'Avg FI':>8}")
print("-"*80)

for nf in sorted(NEW_FEATURES):
    vals = []
    for pair in pairs:
        fi_data = raw.get("pinbar_v0_2_fi", {}).get(pair, [])
        sorted_by_abs = sorted(fi_data, key=lambda x: abs(x[1]), reverse=True)
        rank = next((i+1 for i, (f, v) in enumerate(sorted_by_abs) if f == nf), None)
        fi_val = next((v for f, v in fi_data if f == nf), 0)
        vals.append((rank, fi_val))

    avg_fi = np.mean([v[1] for v in vals if v[1] != 0])
    btc_r = f"#{vals[0][0]} ({vals[0][1]:.0f})" if vals[0][0] else "N/A"
    eth_r = f"#{vals[1][0]} ({vals[1][1]:.0f})" if vals[1][0] else "N/A"
    doge_r = f"#{vals[2][0]} ({vals[2][1]:.0f})" if vals[2][0] else "N/A"
    print(f"{nf:<30} | {btc_r:>10} | {eth_r:>10} | {doge_r:>10} | {avg_fi:>8.1f}")

# ── Корреляция профилей между парами ──────────────────────────────────────────
print("\n" + "="*80)
print("КОРРЕЛЯЦИЯ FI ПРОФИЛЕЙ МЕЖДУ ПАРАМИ")
print("="*80)

for version in versions:
    v_label = "v0_1" if "v0_1" in version else "v0_2"
    fi_vectors = {}
    all_feats = set()

    for pair in pairs:
        fi_data = raw.get(version, {}).get(pair, [])
        fi_dict = {f: v for f, v in fi_data}
        fi_vectors[pair] = fi_dict
        all_feats.update(fi_dict.keys())

    # Унифицируем — общий набор фич
    all_feats = sorted(all_feats)
    vectors = {}
    for pair in pairs:
        vectors[pair] = np.array([fi_vectors[pair].get(f, 0) for f in all_feats])

    print(f"\n{v_label}:")
    for i, p1 in enumerate(pairs):
        for p2 in pairs[i+1:]:
            corr = np.corrcoef(vectors[p1], vectors[p2])[0, 1]
            print(f"  {p1} <-> {p2}: r = {corr:.3f}")

# ── Мультиколлинеарность: высокие корреляции новых фич с существующими ────────
print("\n" + "="*80)
print("МУЛЬТИКОЛЛИНЕАРНОСТЬ: новые фичи (D/E/F/G) vs существующие")
print("="*80)
print("(На основе FI-профиля: если 2 фичи имеют похожий FI-паттерн по парам,")
print(" значит модель использует их взаимозаменяемо → потенциальная коллинеарность)")
print()

# Вычисляем FI-вектор каждой фичи (значения по BTC/ETH/DOGE)
v02_data = raw.get("pinbar_v0_2_fi", {})
feat_fi_vectors = {}
all_feats_v02 = set()
for pair in pairs:
    for f, v in v02_data.get(pair, []):
        all_feats_v02.add(f)

for f in all_feats_v02:
    vec = []
    for pair in pairs:
        fi_dict = {ff: vv for ff, vv in v02_data.get(pair, [])}
        vec.append(fi_dict.get(f, 0))
    feat_fi_vectors[f] = np.array(vec)

# Для каждой новой фичи находим наиболее коррелирующую старую
print(f"{'Новая фича':<30} | {'Ближайшая старая':<40} | {'Cos sim':>8}")
print("-"*85)

for nf in sorted(NEW_FEATURES):
    if nf not in feat_fi_vectors:
        continue
    nf_vec = feat_fi_vectors[nf]
    nf_norm = np.linalg.norm(nf_vec)
    if nf_norm < 1e-9:
        continue

    best_sim = -1
    best_feat = ""
    for of, of_vec in feat_fi_vectors.items():
        if of in NEW_FEATURES or of == nf:
            continue
        of_norm = np.linalg.norm(of_vec)
        if of_norm < 1e-9:
            continue
        sim = np.dot(nf_vec, of_vec) / (nf_norm * of_norm)
        if sim > best_sim:
            best_sim = sim
            best_feat = of

    print(f"{nf:<30} | {best_feat:<40} | {best_sim:>8.3f}")

print("\nВысокий cos_sim (>0.95) = фичи взаимозаменяемы → мультиколлинеарность")
print("Низкий cos_sim (<0.80) = фича несёт уникальную информацию")
