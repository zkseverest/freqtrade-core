"""
c10_feature_analysis.py — Feature Importance + Correlation Matrix для C10
==========================================================================
Запускать ПОСЛЕ завершения backtesting (или train) для ppr_t4_l2_c10_bt1.

Что делает:
  1. Собирает feature_importance из train-папок.
  2. Строит суммарную FI в разрезе каждого таргета (&-ret_12h/16h/20h).
  3. Собирает обучающие данные из pickle-файлов FreqAI.
  4. Строит корреляционную матрицу признаков (Pearson).
  5. Находит пары с |corr| > 0.85 — кандидаты на удаление.
  6. Выгружает результаты в PNG (heatmap) и CSV (пары + FI).

Запуск:
  python3 analytics/c10_feature_analysis.py
"""

import os
import re
import glob
import json
import pickle
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ── НАСТРОЙКИ ─────────────────────────────────────────────────────────────────
MODEL_DIR = "/home/dev/trade/user-data-ai/models/ppr_t4_l2_c10_bt1"
OUT_DIR   = "/home/dev/trade/analytics"
TARGETS   = ["&-ret_12h", "&-ret_16h", "&-ret_20h"]
# Порог мультиколинеарности
CORR_THRESHOLD = 0.85
# Новые блоки фич для сводной таблицы
NEW_FEATURE_PREFIXES = [
    "%-dist_near_close",
    "%-garman_klass_vol",
    "%-volume_zscore",
    "%-btc_rel_ret",
]

os.makedirs(OUT_DIR, exist_ok=True)

print(f"Ищем модели в: {MODEL_DIR}")
if not os.path.isdir(MODEL_DIR):
    print(f"ОШИБКА: папка не найдена. Убедитесь что обучение завершилось.")
    exit(1)

# ── 1. FEATURE IMPORTANCE ──────────────────────────────────────────────────────
print("\n=== 1. Feature Importance ===")

# Ищем JSON/pkl модели внутри sub-train папок
fi_records = []
model_dirs = sorted(glob.glob(os.path.join(MODEL_DIR, "sub-train-*")))
print(f"Найдено train-окон: {len(model_dirs)}")

for mdir in model_dirs:
    # FreqAI сохраняет модели как pkl: LightGBMRegressorMultiTarget_btc_...pkl
    for pkl_file in glob.glob(os.path.join(mdir, "*.pkl")):
        try:
            with open(pkl_file, "rb") as f:
                model_data = pickle.load(f)

            # Пробуем разные структуры FreqAI pickle
            pair = os.path.basename(mdir).split("_")[-1]

            # Структура: dict с ключами по таргетам
            if isinstance(model_data, dict):
                for target in TARGETS:
                    if target in model_data:
                        estimator = model_data[target]
                        if hasattr(estimator, "feature_importances_"):
                            fi = estimator.feature_importances_
                            fn = estimator.feature_name_ if hasattr(
                                estimator, "feature_name_"
                            ) else [f"f{i}" for i in range(len(fi))]
                            for fname, fval in zip(fn, fi):
                                fi_records.append({
                                    "pair": pair,
                                    "target": target,
                                    "feature": fname,
                                    "importance": float(fval),
                                    "source": os.path.basename(mdir),
                                })
        except Exception as e:
            print(f"  WARN: не удалось загрузить {pkl_file}: {e}")

if not fi_records:
    print("FI из pkl не найдены. Ищем CSV/JSON файлы feature_importance...")
    for fi_file in glob.glob(os.path.join(MODEL_DIR, "**", "feature_importance*.csv"),
                             recursive=True):
        try:
            df_fi = pd.read_csv(fi_file)
            print(f"  Найден CSV: {fi_file} ({len(df_fi)} строк)")
        except Exception as e:
            print(f"  WARN: {fi_file}: {e}")

if fi_records:
    df_fi = pd.DataFrame(fi_records)
    # Нормируем до %
    total = df_fi.groupby(["pair", "target"])["importance"].transform("sum") + 1e-12
    df_fi["importance_pct"] = df_fi["importance"] / total * 100

    # Суммарная важность по всем парам для каждого таргета
    fi_agg = (
        df_fi.groupby(["target", "feature"])["importance_pct"]
        .mean()
        .reset_index()
        .sort_values(["target", "importance_pct"], ascending=[True, False])
    )

    print("\nТоп-20 по каждому таргету:")
    for tgt in TARGETS:
        sub = fi_agg[fi_agg["target"] == tgt].head(20)
        print(f"\n  {tgt}:")
        print(sub.to_string(index=False))

    fi_agg.to_csv(os.path.join(OUT_DIR, "c10_feature_importance.csv"), index=False)
    print(f"\nСохранено: {OUT_DIR}/c10_feature_importance.csv")

    # Сводка по новым фичам C10
    print("\n=== Новые фичи C10 — суммарная важность ===")
    print(f"{'Блок фичей':<35} {'ret_12h':>8} {'ret_16h':>8} {'ret_20h':>8}")
    print("-" * 65)
    for prefix in NEW_FEATURE_PREFIXES:
        mask = fi_agg["feature"].str.startswith(prefix)
        row = []
        for tgt in TARGETS:
            val = fi_agg[(fi_agg["target"] == tgt) & mask]["importance_pct"].sum()
            row.append(f"{val:>8.2f}")
        print(f"{prefix:<35} {'  '.join(row)}")
else:
    print("  FI данные не найдены. Запустите после завершения обучения.")

# ── 2. КОРРЕЛЯЦИОННАЯ МАТРИЦА ─────────────────────────────────────────────────
print("\n=== 2. Correlation Matrix ===")

# Ищем train data (pickle или feather)
train_frames = []
for data_file in glob.glob(os.path.join(MODEL_DIR, "**", "train_features*.pkl"),
                           recursive=True):
    try:
        with open(data_file, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, pd.DataFrame):
            feature_cols = [c for c in data.columns if c.startswith("%-")]
            train_frames.append(data[feature_cols])
            print(f"  Загружен: {os.path.basename(data_file)} "
                  f"({len(data)} строк, {len(feature_cols)} фич)")
    except Exception as e:
        print(f"  WARN: {data_file}: {e}")

if not train_frames:
    # Попробуем найти по другому паттерну
    for data_file in glob.glob(os.path.join(MODEL_DIR, "**", "*.pkl"), recursive=True):
        try:
            with open(data_file, "rb") as f:
                data = pickle.load(f)
            if isinstance(data, pd.DataFrame) and any(
                c.startswith("%-") for c in data.columns
            ):
                feature_cols = [c for c in data.columns if c.startswith("%-")]
                if len(feature_cols) > 10:
                    train_frames.append(data[feature_cols])
                    print(f"  Загружен: {os.path.basename(data_file)}")
        except Exception:
            pass

if train_frames:
    all_features = pd.concat(train_frames, ignore_index=True)
    print(f"\nВсего строк для анализа: {len(all_features)}, фич: {all_features.shape[1]}")

    # Считаем корреляцию
    corr = all_features.corr(method="pearson")

    # Находим пары с высокой корреляцией
    high_corr_pairs = []
    cols = corr.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c = corr.iloc[i, j]
            if abs(c) >= CORR_THRESHOLD:
                high_corr_pairs.append({
                    "feature_a": cols[i],
                    "feature_b": cols[j],
                    "pearson_corr": round(c, 4),
                })

    df_hc = pd.DataFrame(high_corr_pairs).sort_values(
        "pearson_corr", ascending=False, key=abs
    )
    print(f"\nПар с |corr| >= {CORR_THRESHOLD}: {len(df_hc)}")
    if len(df_hc) > 0:
        print(df_hc.to_string(index=False))
        df_hc.to_csv(
            os.path.join(OUT_DIR, "c10_high_corr_pairs.csv"), index=False
        )
        print(f"\nСохранено: {OUT_DIR}/c10_high_corr_pairs.csv")

    # Heatmap (только топ-40 фич по суммарной FI или первые 40 если FI нет)
    if fi_records:
        top_features = (
            fi_agg.groupby("feature")["importance_pct"].mean()
            .sort_values(ascending=False)
            .head(40).index.tolist()
        )
    else:
        top_features = corr.columns[:40].tolist()

    top_features = [f for f in top_features if f in corr.columns]
    corr_top = corr.loc[top_features, top_features]

    fig, ax = plt.subplots(figsize=(18, 15))
    sns.heatmap(
        corr_top,
        ax=ax,
        cmap="RdBu_r",
        center=0,
        vmin=-1, vmax=1,
        annot=False,
        linewidths=0.3,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title(
        f"C10 Feature Correlation (Pearson) — топ-{len(top_features)} фич",
        fontsize=13
    )
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(fontsize=7)
    plt.tight_layout()
    out_png = os.path.join(OUT_DIR, "c10_correlation_heatmap.png")
    plt.savefig(out_png, dpi=120)
    print(f"\nHeatmap сохранён: {out_png}")
else:
    print("Train data не найдены. Запустите после завершения обучения.")

print("\n=== Готово ===")
