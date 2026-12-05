"""
Батч Feature Lab F05 — H5: PPR × 31 пара с time_features группой.
Цель: проверить проявляется ли is_sunday / dow_sin на малоликвидных альтах.

Запуск:
    cd /home/dev/trade/analytics
    python3 batch_run_fl_h5.py
"""
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd

from target_lab.core.data import load_feather
from feature_lab.core.pipeline import build_all_groups, run_selection
from signals import resolve_mask

warnings.filterwarnings("ignore")

# ─── Конфигурация ────────────────────────────────────────────────────────────

ALL_PAIRS = [
    # 18 основных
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
    # 13 новых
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

TARGET_MODULE = "atr_hit_21"
TARGET_PARAMS = {"horizon": 12, "TP_K": 2.0, "SL_K": 1.0, "atr_period": 14}

USERDATA_DIR = "/home/dev/trade/user-data-ai"
EXCHANGE = "binance"
TIMEFRAME = "1h"
CANDLE_TYPE = "futures"
TIMERANGE = "20250101-20260101"

# F05: добавлена time_features группа
GROUPS = ["trend", "momentum", "regime", "returns", "volatility", "time_features"]

SEL_CFG = {
    "max_nan_ratio": 0.3,
    "corr_threshold": 0.95,
    "mi_top_n": 30,
    "perm_repeats": 5,
    "perm_splits": 3,
    "perm_min_samples": 300,
    "final_top_n": 15,
    "compute_vif": False,
    "vif_filter": False,
}

OUT_DIR = Path("runs/feature_lab") / f"batch_F05_{datetime.now().strftime('%Y%m%d_%H%M%S')}_ppr_31p"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Фичи времени которые отслеживаем отдельно
TIME_FEATURES_OF_INTEREST = [
    "time__is_sunday",
    "time__is_weekend",
    "time__dow_sin",
    "time__dow_cos",
    "time__is_friday",
    "time__is_monday",
    "time__is_europe",
    "time__is_us",
    "time__is_asia",
]

# ─── Главный цикл ─────────────────────────────────────────────────────────────

records = []
time_records = []  # детальная таблица по time-фичам

for pair in ALL_PAIRS:
    ticker = pair.split("/")[0]
    print(f"\n[{ticker}] загружаем данные...", flush=True)

    try:
        df = load_feather(
            userdata_dir=USERDATA_DIR,
            exchange=EXCHANGE,
            pair=pair,
            timeframe=TIMEFRAME,
            candle_type=CANDLE_TYPE,
            timerange=TIMERANGE,
        )
    except Exception as e:
        print(f"  SKIP (load error): {e}")
        continue

    if df.empty:
        print("  SKIP (empty df)")
        continue

    # Таргет
    try:
        import importlib
        tmod = importlib.import_module(f"target_lab.targets.{TARGET_MODULE}")
        target = tmod.compute(df, **TARGET_PARAMS)
    except Exception as e:
        print(f"  SKIP (target error): {e}")
        continue

    # Маска ppr_any
    try:
        mask = resolve_mask("ppr_any", df)
    except Exception as e:
        print(f"  SKIP (mask error): {e}")
        continue

    n_signal = int(mask.sum())
    n_total = len(df)
    print(f"  PPR баров: {n_signal}/{n_total} ({100*n_signal/n_total:.1f}%)", flush=True)

    # Строим фичи
    try:
        raw, reduced = build_all_groups(df, GROUPS)
    except Exception as e:
        print(f"  SKIP (features error): {e}")
        continue

    X = raw.copy()

    # Применяем маску (только ppr_any бары)
    common_idx = X.index.intersection(target.dropna().index).intersection(mask.index[mask])
    if len(common_idx) < SEL_CFG["perm_min_samples"]:
        print(f"  SKIP: только {len(common_idx)} баров после маски (мин {SEL_CFG['perm_min_samples']})")
        continue

    X = X.loc[common_idx]
    y = target.loc[common_idx]

    print(f"  Обучение селектора на {len(X)} барах...", flush=True)

    try:
        stages = run_selection(X, y, SEL_CFG)
    except Exception as e:
        print(f"  SKIP (selection error): {e}")
        continue

    perm = stages.get("perm_scores", {})
    final = stages.get("final_features", [])
    mi = stages.get("mi_scores", {})

    # Основная запись (все финальные фичи)
    for feat in final:
        records.append({
            "pair": ticker,
            "feature": feat,
            "perm": perm.get(feat, 0.0),
            "mi": mi.get(feat, 0.0),
        })

    # Детальная запись по time-фичам (независимо от того попали в final или нет)
    for tf in TIME_FEATURES_OF_INTEREST:
        time_records.append({
            "pair": ticker,
            "feature": tf,
            "mi": mi.get(tf, None),
            "perm": perm.get(tf, None),
            "in_final": tf in final,
            "n_signal": n_signal,
            "pct_signal": round(100 * n_signal / n_total, 1),
        })

    print(f"  Финальных фич: {len(final)}", flush=True)

# ─── Агрегация ────────────────────────────────────────────────────────────────

print("\n\n=== АГРЕГАЦИЯ ===")

if not records:
    print("Нет результатов!")
else:
    df_all = pd.DataFrame(records)
    df_all.to_csv(OUT_DIR / "perm_all_pairs.csv", index=False)

    # Частота и медианный perm по всем парам
    agg = (
        df_all[df_all["perm"] > 0]
        .groupby("feature")["perm"]
        .agg(freq="count", median_perm="median")
        .sort_values("freq", ascending=False)
    )
    agg["freq_pct"] = (agg["freq"] / len(ALL_PAIRS) * 100).round(1)
    agg.to_csv(OUT_DIR / "features_aggregated.csv")

    print(f"\nТоп-20 фич по частоте (из {len(ALL_PAIRS)} пар):")
    print(agg.head(20).to_string())

# Детальная таблица time-фич
if time_records:
    df_time = pd.DataFrame(time_records)
    df_time.to_csv(OUT_DIR / "time_features_detail.csv", index=False)

    print("\n\n=== TIME FEATURES — детально по парам ===")

    # Сводная: для каждой time-фичи — в скольких парах MI > 0 и в скольких попала в final
    time_agg = df_time.groupby("feature").agg(
        pairs_with_mi=("mi", lambda x: (x > 0).sum()),
        pairs_in_final=("in_final", "sum"),
        median_mi=("mi", "median"),
        median_perm=("perm", lambda x: x[x > 0].median() if (x > 0).any() else 0),
    ).sort_values("pairs_in_final", ascending=False)

    print(time_agg.to_string())

    # Специально: is_sunday по парам
    sun = df_time[df_time["feature"] == "time__is_sunday"][["pair", "mi", "perm", "in_final", "n_signal"]].copy()
    print("\n=== is_sunday по парам ===")
    print(sun.sort_values("mi", ascending=False).to_string(index=False))

print(f"\nРезультаты: {OUT_DIR}")
