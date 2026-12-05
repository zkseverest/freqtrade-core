"""
Батч Feature Lab — 13 новых пар × 3 маски.
Результаты объединяются с батчем 18 пар для кластеризации всех 31.
"""
import importlib
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd

from target_lab.core.data import load_feather
from feature_lab.core.pipeline import build_all_groups, run_selection
from signals import resolve_mask

warnings.filterwarnings("ignore")

NEW_PAIRS = [
    "XRP/USDT:USDT",
    "DOT/USDT:USDT",
    "SOL/USDT:USDT",
    "1000SHIB/USDT:USDT",
    "NEAR/USDT:USDT",
    "SUI/USDT:USDT",
    "SUSHI/USDT:USDT",
    "HBAR/USDT:USDT",
    "AVAX/USDT:USDT",
    "XMR/USDT:USDT",
    "LINK/USDT:USDT",
    "ARPA/USDT:USDT",
    "LTC/USDT:USDT",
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
    "perm_repeats": 3,
    "perm_splits": 2,
    "perm_min_samples": 250,
    "final_top_n": 15,
    "compute_vif": False,
    "vif_filter": False,
}

# Папка первого батча (18 пар)
PREV_BATCH = Path("runs/feature_lab/batch_20260520_160000_masks_18p")


def run_pair(pair: str, mask_name: str) -> dict:
    try:
        df = load_feather(USERDATA_DIR, EXCHANGE, pair, TIMEFRAME, CANDLE_TYPE, TIMERANGE)
    except Exception as e:
        print(f"  ⚠️  {pair}: нет данных ({e})")
        return {}

    tmod = importlib.import_module(f"target_lab.targets.{TARGET_MODULE}")
    y = tmod.compute(df, **TARGET_PARAMS)
    _, reduced = build_all_groups(df, GROUPS)
    # use_reduced=False как в первом батче
    raw_mod = importlib.import_module(f"target_lab.targets.{TARGET_MODULE}")
    from feature_lab.core.pipeline import build_all_groups as bag
    raw, _ = bag(df, GROUPS)
    X = raw

    if X.empty:
        return {}

    mask = resolve_mask(mask_name, df)
    common_idx = X.index.intersection(y.dropna().index).intersection(mask.index[mask])
    n_bars = len(common_idx)

    if n_bars < SEL_CFG["perm_min_samples"]:
        print(f"  ⚠️  {pair} [{mask_name}]: мало баров {n_bars}, пропуск")
        return {}

    stages = run_selection(X.loc[common_idx], y.loc[common_idx], SEL_CFG)
    perm = stages.get("perm_scores", {})
    final = stages.get("final_features", [])
    top = max(perm.values()) if perm else 0.0
    print(f"  ✅ {pair} [{mask_name}]: {n_bars} баров → final={len(final)}, top_perm={top:.5f}")
    return perm


def main():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(f"runs/feature_lab/batch_{stamp}_masks_13p")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Батч Feature Lab: {len(NEW_PAIRS)} новых пар × {len(MASKS)} масок")
    print(f"{'='*60}\n")

    for mask_name in MASKS:
        print(f"\n{'─'*50}")
        print(f"Маска: {mask_name}")
        print(f"{'─'*50}")

        pair_results = []
        for pair in NEW_PAIRS:
            perm = run_pair(pair, mask_name)
            pair_results.append(perm if perm else {})

        # Собираем в DataFrame новых 13 пар
        df_new = pd.DataFrame(pair_results, index=NEW_PAIRS).T.fillna(0.0)

        # Загружаем предыдущий батч (18 пар)
        prev_csv = PREV_BATCH / f"{mask_name}_features.csv"
        if prev_csv.exists():
            df_prev = pd.read_csv(prev_csv, index_col=0)
            # Оставляем только колонки-пары (без frequency/median/mean)
            prev_pair_cols = [c for c in df_prev.columns if c not in ["frequency", "median_perm", "mean_perm"]]
            df_prev_pairs = df_prev[prev_pair_cols]
        else:
            print(f"  ⚠️  Предыдущий батч не найден: {prev_csv}")
            df_prev_pairs = pd.DataFrame()

        # Объединяем все 31 пары
        if not df_prev_pairs.empty:
            df_all = df_prev_pairs.join(df_new, how="outer").fillna(0.0)
        else:
            df_all = df_new

        all_pairs = list(df_all.columns)

        # Пересчитываем агрегаты по всем 31 парам
        df_all["frequency"] = (df_all[all_pairs] > 0).sum(axis=1)
        df_all["median_perm"] = df_all[all_pairs].median(axis=1)
        df_all["mean_perm"] = df_all[all_pairs].mean(axis=1)
        df_all = df_all.sort_values(["frequency", "median_perm"], ascending=False)

        # Сохраняем полный 31p CSV
        csv_path = out_dir / f"{mask_name}_features_31p.csv"
        df_all.to_csv(csv_path)
        print(f"  Сохранено: {csv_path} ({len(all_pairs)} пар, {len(df_all)} фич)")

    print(f"\n✅ Готово. Данные для кластеризации в: {out_dir}")
    print(f"   Запусти: python3 cluster_pairs.py --batch {out_dir}")


if __name__ == "__main__":
    main()
