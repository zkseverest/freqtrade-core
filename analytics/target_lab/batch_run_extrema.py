"""
Batch runner для extrema_smoothed — детектор локальных экстремумов.

Oracle: торгует разворот от экстремума; TP = 2 × ATR(14); time_stop = переменный.
Tradability → tp_hit_rate (% сигналов достигших TP в пределах time_stop).

Пороги MODEL_LAB (переопределены для extrema):
  IC > 0.30       (Spearman; для extrema IC ожидается 0.5–0.8)
  Stability σ < 1.0
  WR > 0.50
  TP hit rate > 0.40

Сетка вариантов (6 вариантов × 36 пар = 216 тестов):
  order=8  + time_stop=24h  — агрессивный интрадей
  order=8  + time_stop=36h  — агрессивный + длинный таймаут
  order=12 + time_stop=24h  — суточный экстремум
  order=12 + time_stop=36h  — суточный экстремум + длинный таймаут  (ОСНОВНОЙ)
  order=16 + time_stop=36h  — крупный свинг
  order=16 + time_stop=48h  — крупный свинг + длинный таймаут
"""
import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from target_lab.core.data import load_feather
from target_lab.core.tests import basic_stats, predictability, information_coefficient, stability_by_quarter
from target_lab.core.oracle_extrema import oracle_extrema_atr
from target_lab.core.report import write_metrics, plot_distribution, plot_equity, render_report
from target_lab.targets.extrema_smoothed import compute as extrema_compute, reference_feature as extrema_feature

# ─── Конфигурация ────────────────────────────────────────────────────────────

USERDATA_DIR = "/home/dev/trade/user-data-ai"
EXCHANGE     = "binance"
TIMEFRAME    = "1h"
CANDLE_TYPE  = "futures"
TIMERANGE    = "20250101-20260101"
FEE          = 0.0005
PERIODS_PER_YEAR = 24 * 365

ATR_MULT  = 2.0    # TP = entry ± ATR_MULT × ATR14
THRESHOLD = 0.5    # |target| > THRESHOLD → сигнал (близко к центру экстремума)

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
    {"name": "order8_ts24",  "target_params": {"order": 8,  "time_stop_h": 24}},
    {"name": "order8_ts36",  "target_params": {"order": 8,  "time_stop_h": 36}},
    {"name": "order12_ts24", "target_params": {"order": 12, "time_stop_h": 24}},
    {"name": "order12_ts36", "target_params": {"order": 12, "time_stop_h": 36}},
    {"name": "order16_ts36", "target_params": {"order": 16, "time_stop_h": 36}},
    {"name": "order16_ts48", "target_params": {"order": 16, "time_stop_h": 48}},
]

TARGET_MODULE = "extrema_smoothed"

# ─── Порог MODEL_LAB (специфичен для extrema) ────────────────────────────────

IC_THRESHOLD         = 0.30   # Spearman IC (extrema хорошо самокоррелированы)
STABILITY_THRESHOLD  = 1.0    # σ Sharpe по кварталам
WINRATE_THRESHOLD    = 0.50   # WR сделок
TP_HIT_THRESHOLD     = 0.40   # % сигналов достигших TP

def extrema_verdict(metrics: dict) -> dict:
    ic      = abs(metrics.get("ic", np.nan))
    sigma   = metrics.get("stability", {}).get("std_sharpe", np.nan)
    wr      = metrics.get("oracle", {}).get("winrate", np.nan)
    tp_rate = metrics.get("oracle", {}).get("tp_hit_rate", np.nan)
    sharpe  = metrics.get("oracle", {}).get("sharpe", np.nan)

    def ok(v, thr, higher=True):
        if np.isnan(v):
            return False
        return v > thr if higher else v < thr

    ic_ok    = ok(ic,      IC_THRESHOLD)
    sigma_ok = ok(sigma,   STABILITY_THRESHOLD, higher=False)
    wr_ok    = ok(wr,      WINRATE_THRESHOLD)
    tp_ok    = ok(tp_rate, TP_HIT_THRESHOLD)

    if ic_ok and sigma_ok and (wr_ok or tp_ok):
        decision = "MODEL_LAB"
    elif sum([ic_ok, sigma_ok, wr_ok, tp_ok]) >= 2:
        decision = "REWORK"
    else:
        decision = "ARCHIVE"

    return {"decision": decision}


# ─── Запуск одного варианта ───────────────────────────────────────────────────

def run_variant(df: pd.DataFrame, variant: dict, run_dir_base: Path, pair_tag: str):
    vname  = variant["name"]
    tparam = variant["target_params"]

    target  = extrema_compute(df, **tparam)
    feature = extrema_feature(df, **tparam)

    oracle = oracle_extrema_atr(
        df, target,
        atr_mult=ATR_MULT,
        time_stop_h=tparam["time_stop_h"],
        threshold=THRESHOLD,
        fee=FEE,
        periods_per_year=PERIODS_PER_YEAR,
    )

    # conditional IC на хвостах |target| > THRESHOLD (более честная оценка)
    mask = target.abs() > THRESHOLD
    ic_full = information_coefficient(feature, target)
    ic_cond = (
        information_coefficient(feature[mask], target[mask])
        if mask.sum() >= 10 else np.nan
    )

    metrics = {
        "stats":        basic_stats(target),
        "predictability": predictability(target),
        "ic":           ic_full,
        "ic_conditional": float(ic_cond),
        "oracle": {k: v for k, v in oracle.items() if k != "pnl"},
        "stability":    stability_by_quarter(oracle["pnl"], PERIODS_PER_YEAR),
    }

    verdict = extrema_verdict(metrics)

    run_dir = run_dir_base / vname
    run_dir.mkdir(parents=True, exist_ok=True)

    write_metrics(run_dir, metrics)
    plot_distribution(target, run_dir)
    plot_equity(oracle["pnl"], run_dir)

    cfg_meta = {
        "name": f"{pair_tag}_{vname}",
        "pair": pair_tag,
        "timeframe": TIMEFRAME,
        "timerange": TIMERANGE,
    }
    render_report(run_dir, cfg_meta, metrics, verdict)

    return metrics, verdict


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    stamp     = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_dir = ROOT / "runs" / "target_lab" / f"batch_{stamp}_{TARGET_MODULE}_1h"
    batch_dir.mkdir(parents=True, exist_ok=True)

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
                metrics, verdict = run_variant(df, variant, pair_dir, pair_tag)
                decision = verdict["decision"]
            except Exception as e:
                decision = f"ERROR: {e}"
                metrics  = {}

            rows.append({
                "pair":          pair_tag,
                "variant":       vname,
                "decision":      decision,
                "oracle_sharpe": metrics.get("oracle", {}).get("sharpe", np.nan),
                "winrate":       metrics.get("oracle", {}).get("winrate", np.nan),
                "tp_hit_rate":   metrics.get("oracle", {}).get("tp_hit_rate", np.nan),
                "n_trades":      metrics.get("oracle", {}).get("n_trades", 0),
                "ic":            metrics.get("ic", np.nan),
                "ic_cond":       metrics.get("ic_conditional", np.nan),
                "stability_std": metrics.get("stability", {}).get("std_sharpe", np.nan),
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

    # Итоги
    passed = summary[summary["decision"] == "MODEL_LAB"]
    rework = summary[summary["decision"] == "REWORK"].copy()

    print(f"\n=== MODEL_LAB ({len(passed)}) ===")
    if not passed.empty:
        print(passed[["pair", "variant", "ic", "tp_hit_rate", "stability_std", "n_trades"]].to_string(index=False))
    else:
        print("  нет")

    print(f"\n=== Медианы по вариантам ===")
    grp = summary.groupby("variant")[["oracle_sharpe", "winrate", "tp_hit_rate", "ic", "stability_std"]].median()
    print(grp.to_string())

    print(f"\n=== Топ-10 REWORK по TP hit rate × IC ===")
    rework["score"] = rework["tp_hit_rate"].abs() * rework["ic"].abs()
    top = rework.nlargest(10, "score")[["pair", "variant", "ic", "tp_hit_rate", "stability_std", "n_trades", "score"]]
    print(top.to_string(index=False))


if __name__ == "__main__":
    main()
