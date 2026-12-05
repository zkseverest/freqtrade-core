"""
Batch runner: запускает Target Lab по всем парам из списка.
Результаты — в runs/target_lab/batch_<timestamp>/ + сводная таблица summary.csv
"""
import sys
import time
import importlib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

# Добавляем корень analytics в путь
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from target_lab.core.data import load_feather
from target_lab.core.tests import basic_stats, predictability, information_coefficient, stability_by_quarter
from target_lab.core.oracle import oracle_regression
from target_lab.core.tradability import fixed_horizon_capture
from target_lab.core.report import write_metrics, plot_distribution, plot_equity, render_report
from target_lab.cli import verdict_from_metrics

# ─── Конфигурация ────────────────────────────────────────────────────────────

USERDATA_DIR = "/home/dev/trade/user-data-ai"
EXCHANGE     = "binance"
TIMEFRAME    = "1h"
CANDLE_TYPE  = "futures"
TIMERANGE    = "20250101-20260101"   # полный 2025 год
FEE          = 0.0005
PERIODS_PER_YEAR = 24 * 365         # 1h

PAIRS = [
    "1000SHIB/USDT:USDT", "1INCH/USDT:USDT", "AAVE/USDT:USDT",
    "ADA/USDT:USDT",      "ARPA/USDT:USDT",  "ATOM/USDT:USDT",
    "AVAX/USDT:USDT",     "BAND/USDT:USDT",  "BCH/USDT:USDT",
    "BNB/USDT:USDT",      "BTC/USDT:USDT",   "DASH/USDT:USDT",
    "DOGE/USDT:USDT",     "DOT/USDT:USDT",   "EGLD/USDT:USDT",
    "ENJ/USDT:USDT",      "ETH/USDT:USDT",   "FIL/USDT:USDT",
    "HBAR/USDT:USDT",     "IOTA/USDT:USDT",  "LINK/USDT:USDT",
    "LTC/USDT:USDT",      "NEAR/USDT:USDT",  "OP/USDT:USDT",
    "POL/USDT:USDT",      "QTUM/USDT:USDT",  "SOL/USDT:USDT",
    "SUI/USDT:USDT",      "SUSHI/USDT:USDT", "TAO/USDT:USDT",
    "TON/USDT:USDT",      "TRX/USDT:USDT",   "XLM/USDT:USDT",
    "XMR/USDT:USDT",      "XRP/USDT:USDT",   "ZEC/USDT:USDT",
]

VARIANTS = [
    {"name": "ema100_8h_a30",  "target_params": {"ema_period": 100, "horizon": 8,  "alpha": 0.3}},
    {"name": "ema100_8h_a50",  "target_params": {"ema_period": 100, "horizon": 8,  "alpha": 0.5}},
    {"name": "ema100_8h_a70",  "target_params": {"ema_period": 100, "horizon": 8,  "alpha": 0.7}},
    {"name": "ema100_16h_a30", "target_params": {"ema_period": 100, "horizon": 16, "alpha": 0.3}},
    {"name": "ema100_16h_a50", "target_params": {"ema_period": 100, "horizon": 16, "alpha": 0.5}},
    {"name": "ema100_16h_a70", "target_params": {"ema_period": 100, "horizon": 16, "alpha": 0.7}},
]

TARGET_MODULE = "ema_combined_atr_slope"

# ─── Запуск ──────────────────────────────────────────────────────────────────

def run_variant(df, mod, variant, run_dir_base, pair_tag):
    vname  = variant["name"]
    tparam = variant["target_params"]

    target  = mod.compute(df, **tparam)
    feature = mod.reference_feature(df, **tparam)

    # Для tradability нужен таргет в единицах price-return (0..1), а не ATR
    tradability_target = (
        mod.compute_for_tradability(df, **tparam)
        if hasattr(mod, "compute_for_tradability")
        else target
    )

    oracle = oracle_regression(
        df, target,
        horizon=tparam.get("horizon", 8),
        fee=FEE,
        periods_per_year=PERIODS_PER_YEAR,
    )

    metrics = {
        "stats":        basic_stats(target),
        "predictability": predictability(target),
        "ic":           information_coefficient(feature, target),
        "oracle":       {k: v for k, v in oracle.items() if k != "pnl"},
        "stability":    stability_by_quarter(oracle["pnl"], PERIODS_PER_YEAR),
        "tradability":  fixed_horizon_capture(df, tradability_target, tparam.get("horizon", 8)),
    }

    verdict = verdict_from_metrics(metrics)

    run_dir = run_dir_base / vname
    run_dir.mkdir(parents=True, exist_ok=True)

    write_metrics(run_dir, metrics)
    plot_distribution(target, run_dir)
    plot_equity(oracle["pnl"], run_dir)

    cfg_meta = {
        "name":      f"{pair_tag}_{vname}",
        "pair":      pair_tag,
        "timeframe": TIMEFRAME,
        "timerange": TIMERANGE,
    }
    render_report(run_dir, cfg_meta, metrics, verdict)

    return metrics, verdict


def main():
    stamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_dir = ROOT / "runs" / "target_lab" / f"batch_{stamp}_{TARGET_MODULE}_1h"
    batch_dir.mkdir(parents=True, exist_ok=True)

    mod = importlib.import_module(f"target_lab.targets.{TARGET_MODULE}")

    rows = []
    t0_global = time.time()

    for i, pair in enumerate(PAIRS, 1):
        pair_tag = pair.replace("/USDT:USDT", "").replace("/", "")
        pair_dir = batch_dir / pair_tag
        pair_dir.mkdir(exist_ok=True)

        t0 = time.time()
        try:
            df = load_feather(USERDATA_DIR, EXCHANGE, pair, TIMEFRAME, CANDLE_TYPE, TIMERANGE)
        except FileNotFoundError:
            print(f"[{i:02d}/{len(PAIRS)}] {pair_tag:<12} — файл не найден, пропуск")
            continue

        for variant in VARIANTS:
            vname = variant["name"]
            try:
                metrics, verdict = run_variant(df, mod, variant, pair_dir, pair_tag)
                decision = verdict["decision"]
            except Exception as e:
                decision = f"ERROR: {e}"
                metrics  = {}

            rows.append({
                "pair":        pair_tag,
                "variant":     vname,
                "decision":    decision,
                "oracle_sharpe": metrics.get("oracle", {}).get("sharpe", np.nan),
                "winrate":       metrics.get("oracle", {}).get("winrate", np.nan),
                "ic":            metrics.get("ic", np.nan),
                "stability_std": metrics.get("stability", {}).get("std_sharpe", np.nan),
                "tradability":   metrics.get("tradability", {}).get("median_capture", np.nan),
            })

        elapsed = time.time() - t0
        print(f"[{i:02d}/{len(PAIRS)}] {pair_tag:<12} ✅  {elapsed:.1f}s")

    # Сводная таблица
    summary = pd.DataFrame(rows)
    summary_path = batch_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)

    total = time.time() - t0_global
    print(f"\n{'─'*60}")
    print(f"Готово: {len(PAIRS)} пар × {len(VARIANTS)} вариантов за {total:.0f}с")
    print(f"Результаты: {batch_dir}")
    print(f"Сводная таблица: {summary_path}")

    # Топ по IC × Tradability (лучший сигнал + захват)
    passed = summary[summary["decision"] == "MODEL_LAB"]
    rework = summary[summary["decision"] == "REWORK"].copy()

    print(f"\n=== MODEL_LAB ({len(passed)}) ===")
    if not passed.empty:
        print(passed[["pair","variant","ic","stability_std","tradability"]].to_string(index=False))
    else:
        print("  нет")

    print(f"\n=== Топ-10 REWORK по IC×Tradability ===")
    rework["score"] = rework["ic"].abs() * rework["tradability"]
    top = rework.nlargest(10, "score")[["pair","variant","ic","stability_std","tradability","score"]]
    print(top.to_string(index=False))


if __name__ == "__main__":
    main()
