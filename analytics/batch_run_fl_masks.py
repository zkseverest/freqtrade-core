"""
Батч Feature Lab — три маски × N пар.
Для каждой маски и пары запускает pipeline и собирает permutation importance.
Агрегирует: частоту (в скольких парах фича значима) и медианный perm.

Запуск:
    cd /home/dev/trade/analytics
    python3 batch_run_fl_masks.py
"""
import importlib
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from target_lab.core.data import load_feather
from feature_lab.core.pipeline import build_all_groups, run_selection
from signals import resolve_mask

warnings.filterwarnings("ignore")

# ─── Конфигурация ────────────────────────────────────────────────────────────

PAIRS = [
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "BNB/USDT:USDT",
    "DOGE/USDT:USDT",
    "AAVE/USDT:USDT",
    "ADA/USDT:USDT",
    "IOTA/USDT:USDT",
    "ZEC/USDT:USDT",
    "FIL/USDT:USDT",
    "TON/USDT:USDT",
    "QTUM/USDT:USDT",
    "1INCH/USDT:USDT",
    "EGLD/USDT:USDT",
    "BAND/USDT:USDT",
    "ATOM/USDT:USDT",
    "BCH/USDT:USDT",
    "TAO/USDT:USDT",
    "OP/USDT:USDT",
]

MASKS = ["ppr_any", "pinbar_any", "ppr_pinbar_any"]

TARGET_MODULE = "atr_hit_21"
TARGET_PARAMS = {"horizon": 12, "TP_K": 2.0, "SL_K": 1.0, "atr_period": 14}

USERDATA_DIR = "/home/dev/trade/user-data-ai"
EXCHANGE = "binance"
TIMEFRAME = "1h"
CANDLE_TYPE = "futures"
TIMERANGE = "20250101-20260101"

GROUPS = ["trend", "momentum", "regime", "returns", "volatility"]

SEL_CFG = {
    "max_nan_ratio": 0.3,
    "corr_threshold": 0.95,
    "mi_top_n": 30,
    "perm_repeats": 3,      # 3 для скорости на батче
    "perm_splits": 2,
    "perm_min_samples": 250,
    "final_top_n": 15,
    "compute_vif": False,   # VIF пропускаем в батче для скорости
    "vif_filter": False,
}

# ─── Запуск ──────────────────────────────────────────────────────────────────

def run_pair(pair: str, mask_name: str) -> dict:
    """Возвращает dict {feature: perm_score} или {} если данных недостаточно."""
    try:
        df = load_feather(USERDATA_DIR, EXCHANGE, pair, TIMEFRAME, CANDLE_TYPE, TIMERANGE)
    except Exception as e:
        print(f"  ⚠️  {pair}: нет данных ({e})")
        return {}

    tmod = importlib.import_module(f"target_lab.targets.{TARGET_MODULE}")
    y = tmod.compute(df, **TARGET_PARAMS)

    raw, reduced = build_all_groups(df, GROUPS)
    X = raw  # use_reduced=False

    if X.empty:
        return {}

    # Применяем маску
    mask = resolve_mask(mask_name, df)
    common_idx = X.index.intersection(y.dropna().index).intersection(mask.index[mask])
    n_bars = len(common_idx)

    if n_bars < SEL_CFG["perm_min_samples"]:
        print(f"  ⚠️  {pair} [{mask_name}]: мало баров {n_bars} < {SEL_CFG['perm_min_samples']}, пропуск")
        return {}

    X_m = X.loc[common_idx]
    y_m = y.loc[common_idx]

    stages = run_selection(X_m, y_m, SEL_CFG)
    perm = stages.get("perm_scores", {})
    final = stages.get("final_features", [])
    n_final = len(final)

    top = max(perm.values()) if perm else 0.0
    print(f"  ✅ {pair} [{mask_name}]: {n_bars} баров → final={n_final}, top_perm={top:.5f}")
    return perm


def aggregate(results: list[dict], pairs: list[str]) -> pd.DataFrame:
    """
    results: список dict {feature: perm} по парам (len = len(pairs)).
    Возвращает DataFrame: строки=фичи, колонки=пары + frequency + median_perm + mean_perm.
    """
    df = pd.DataFrame(results, index=pairs).T  # features × pairs
    df = df.fillna(0.0)
    df["frequency"] = (df[pairs] > 0).sum(axis=1)
    df["median_perm"] = df[pairs].median(axis=1)
    df["mean_perm"] = df[pairs].mean(axis=1)
    return df.sort_values(["frequency", "median_perm"], ascending=False)


def main():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(f"runs/feature_lab/batch_{stamp}_masks_18p")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Батч Feature Lab: {len(PAIRS)} пар × {len(MASKS)} масок")
    print(f"Результаты: {out_dir}")
    print(f"{'='*60}\n")

    summary_all = {}

    for mask_name in MASKS:
        print(f"\n{'─'*50}")
        print(f"Маска: {mask_name}")
        print(f"{'─'*50}")

        pair_results = []
        valid_pairs = []

        for pair in PAIRS:
            perm = run_pair(pair, mask_name)
            if perm:
                pair_results.append(perm)
                valid_pairs.append(pair)
            else:
                pair_results.append({})

        # Агрегация по всем парам (включая пустые — дают 0)
        agg = aggregate(pair_results, PAIRS)

        # Сохраняем CSV
        csv_path = out_dir / f"{mask_name}_features.csv"
        agg.to_csv(csv_path)

        # Топ-15 по частоте
        top15 = agg[agg["frequency"] > 0].head(15)
        summary_all[mask_name] = top15[["frequency", "median_perm", "mean_perm"]].copy()

        print(f"\nТоп фичи для маски '{mask_name}' (из {len(valid_pairs)} пар с данными):")
        print(f"{'Фича':<40} {'Freq':>6} {'MedianPerm':>12} {'MeanPerm':>12}")
        print("-" * 72)
        for feat, row in top15.iterrows():
            bar = "█" * int(row["frequency"])
            print(f"{feat:<40} {int(row['frequency']):>5}p  {row['median_perm']:>12.5f}  {row['mean_perm']:>12.5f}  {bar}")

    # Итоговый кросс-масковый отчёт
    print(f"\n\n{'='*60}")
    print("КРОСС-МАСКОВЫЙ АНАЛИЗ — фичи стабильные во всех трёх масках")
    print(f"{'='*60}")

    # Фичи с freq >= 8 хотя бы в одной маске
    union_feats = set()
    for mask_name, df_m in summary_all.items():
        top_feats = df_m[df_m["frequency"] >= 8].index.tolist()
        union_feats.update(top_feats)

    if union_feats:
        rows = []
        for feat in sorted(union_feats):
            row = {"feature": feat}
            for mask_name, df_m in summary_all.items():
                if feat in df_m.index:
                    row[f"{mask_name}_freq"] = int(df_m.loc[feat, "frequency"])
                    row[f"{mask_name}_perm"] = df_m.loc[feat, "median_perm"]
                else:
                    row[f"{mask_name}_freq"] = 0
                    row[f"{mask_name}_perm"] = 0.0
            rows.append(row)

        cross_df = pd.DataFrame(rows).set_index("feature")
        cross_df["total_freq"] = (
            cross_df.get("ppr_any_freq", 0)
            + cross_df.get("pinbar_any_freq", 0)
            + cross_df.get("ppr_pinbar_any_freq", 0)
        )
        cross_df = cross_df.sort_values("total_freq", ascending=False)
        cross_path = out_dir / "cross_mask_summary.csv"
        cross_df.to_csv(cross_path)

        print(f"\n{'Фича':<40} {'PPR':>8} {'PinBar':>8} {'Combo':>8} {'Total':>8}")
        print("-" * 76)
        for feat, row in cross_df.iterrows():
            print(
                f"{feat:<40} "
                f"{int(row.get('ppr_any_freq',0)):>8} "
                f"{int(row.get('pinbar_any_freq',0)):>8} "
                f"{int(row.get('ppr_pinbar_any_freq',0)):>8} "
                f"{int(row.get('total_freq',0)):>8}"
            )
        print(f"\nСохранено: {cross_path}")
    else:
        print("Нет фич с freq >= 8 хотя бы в одной маске")

    print(f"\nВсе результаты в: {out_dir}")


if __name__ == "__main__":
    main()
