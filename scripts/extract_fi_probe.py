"""Проба структуры joblib v16 для per-target FI. Запуск внутри docker freqtrade-freqai."""
import joblib, numpy as np, json, glob, os, sys

MODELS = "/freqtrade/user_data/models/v16_dual_g3_sm_31p"
jobs = sorted(glob.glob(MODELS + "/*/*_model.joblib"))
print("joblib найдено:", len(jobs))
if not jobs:
    sys.exit(0)

j = jobs[0]
sub = os.path.dirname(j)
m = joblib.load(j)
print("type:", type(m).__name__)

fi = getattr(m, "feature_importances_", None)
print("feature_importances_ shape:", None if fi is None else np.asarray(fi).shape)

# Имена фич + таргеты из metadata
md = glob.glob(sub + "/*metadata.json")
meta = json.load(open(md[0])) if md else {}
fl = meta.get("training_features_list", [])
labels = meta.get("label_list", [])
print("n_features:", len(fl), "| labels:", labels)

# Попытка per-target через booster (native multi-output)
try:
    b = m.get_booster()
    tdf = b.trees_to_dataframe()
    print("trees:", tdf["Tree"].nunique(), "| n_targets:", len(labels))
    # В one_output_per_tree деревья чередуются по таргетам: tree % n_targets == target_idx
    nt = len(labels)
    gains = {lab: {} for lab in labels}
    for _, row in tdf.iterrows():
        if row["Feature"] == "Leaf":
            continue
        ti = int(row["Tree"]) % nt
        lab = labels[ti]
        gains[lab][row["Feature"]] = gains[lab].get(row["Feature"], 0.0) + float(row["Gain"])
    for lab in labels:
        tot = sum(gains[lab].values()) or 1.0
        top = sorted(gains[lab].items(), key=lambda x: -x[1])[:8]
        print(f"\n=== TOP-8 gain для {lab} ===")
        for n, v in top:
            print(f"  {v/tot:.4f}  {n}")
except Exception as e:
    print("booster per-target err:", repr(e))
