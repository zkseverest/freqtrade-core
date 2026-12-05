"""
Lookahead correlation check (Ошибка #21 метод).
Загружает feather-файлы предсказаний, считает corr(feature, target).
Если |corr| > 0.20 для фичи → подозрение на lookahead.
"""
import os, sys, glob
import pandas as pd
import numpy as np

MODEL_DIR = "/freqtrade/user_data/models/ppr_1h_f05_31p/backtesting_predictions"
TARGETS   = ["&-tp_long", "&-tp_short"]

files = glob.glob(os.path.join(MODEL_DIR, "*.feather"))
print(f"Feather files: {len(files)}")

# Загружаем все файлы, объединяем
dfs = []
for f in files:
    try:
        df = pd.read_feather(f)
        dfs.append(df)
    except Exception as e:
        print(f"Skip {f}: {e}")

if not dfs:
    print("No files loaded!")
    sys.exit(1)

data = pd.concat(dfs, ignore_index=True)
print(f"Total rows: {len(data)}")
print(f"Columns: {len(data.columns)}")

# Фичи (с префиксом %-) и таргеты (&-)
feat_cols   = [c for c in data.columns if c.startswith("%-")]
target_cols = [c for c in data.columns if c in TARGETS]
print(f"Features: {len(feat_cols)}, Targets: {target_cols}")

# Корреляция каждой фичи с каждым таргетом
results = []
for feat in feat_cols:
    for tgt in target_cols:
        if feat not in data.columns or tgt not in data.columns:
            continue
        sub = data[[feat, tgt]].dropna()
        if len(sub) < 100:
            continue
        corr = sub[feat].corr(sub[tgt])
        if not np.isnan(corr):
            results.append({"feature": feat, "target": tgt,
                            "corr": corr, "abs_corr": abs(corr)})

res_df = pd.DataFrame(results).sort_values("abs_corr", ascending=False)

print("\n" + "="*70)
print("TOP-30 корреляций feature→target (|corr|)")
print("="*70)
print(f"{'Feature':<45} {'Target':<15} {'Corr':>8}")
print("-"*70)
for _, row in res_df.head(30).iterrows():
    flag = " ⚠️ LOOKAHEAD?" if row["abs_corr"] > 0.20 else ""
    print(f"{row['feature']:<45} {row['target']:<15} {row['corr']:>8.4f}{flag}")

print("\n" + "="*70)
print("Фичи с |corr| > 0.15 (подозрительные):")
print("="*70)
suspect = res_df[res_df["abs_corr"] > 0.15]
if suspect.empty:
    print("Нет подозрительных фичей ✅")
else:
    for _, row in suspect.iterrows():
        print(f"  {row['feature']:<45} {row['target']:<15} {row['corr']:>8.4f}")

print("\n" + "="*70)
print("Конкретная проверка %-4h_trend и %-1d_atr_pct:")
print("="*70)
for feat in ["%-4h_trend", "%-1d_atr_pct"]:
    for tgt in target_cols:
        row = res_df[(res_df["feature"] == feat) & (res_df["target"] == tgt)]
        if not row.empty:
            c = row.iloc[0]["corr"]
            print(f"  corr({feat}, {tgt}) = {c:.4f}")
        else:
            print(f"  {feat} vs {tgt}: not found")
