"""
Batch Feature Lab для PPR-стратегии: 36 пар × {Stage 1, Stage 2 long, Stage 2 short}.

Для каждой пары:
  - Stage 1: no mask, расширенный пул (baseline)
  - Stage 2A: mask=ppr_long
  - Stage 2B: mask=ppr_short

Сохраняет результаты в runs/feature_lab/multipair_<timestamp>/<pair>/.
В конце вызывает feature_stability_multipair.py для агрегатного анализа.

Запуск:
    cd /root/analytics && /root/analytics_venv/bin/python batch_run_fl_multipair_ppr.py
"""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
import time
import yaml
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

# Все пары которые есть в данных
DEFAULT_PAIRS = [
    "1000SHIB_USDT_USDT", "1INCH_USDT_USDT", "AAVE_USDT_USDT", "ADA_USDT_USDT",
    "ARPA_USDT_USDT", "ATOM_USDT_USDT", "AVAX_USDT_USDT", "BAND_USDT_USDT",
    "BCH_USDT_USDT", "BNB_USDT_USDT", "BTC_USDT_USDT", "DASH_USDT_USDT",
    "DOGE_USDT_USDT", "DOT_USDT_USDT", "EGLD_USDT_USDT", "ENJ_USDT_USDT",
    "ETH_USDT_USDT", "FIL_USDT_USDT", "HBAR_USDT_USDT", "IOTA_USDT_USDT",
    "LINK_USDT_USDT", "LTC_USDT_USDT", "NEAR_USDT_USDT", "OP_USDT_USDT",
    "POL_USDT_USDT", "QTUM_USDT_USDT", "SOL_USDT_USDT", "SUI_USDT_USDT",
    "SUSHI_USDT_USDT", "TAO_USDT_USDT", "TON_USDT_USDT", "TRX_USDT_USDT",
    "XLM_USDT_USDT", "XMR_USDT_USDT", "XRP_USDT_USDT", "ZEC_USDT_USDT",
]

# Базовые группы (все 15)
GROUPS = [
    "momentum", "trend", "volatility", "volume", "time_features",
    "microstructure", "regime", "returns", "multi_timeframe",
    "swing_position", "ichimoku", "macd_extended", "sequence_patterns",
    "inter_pair_indices",
]

# Базовая конфигурация (overlay для всех прогонов)
BASE = {
    "userdata_dir": "/root/freqtrade-ai",
    "exchange": "binance",
    "timeframe": "1h",
    "candle_type": "futures",
    "timerange": "20250101-20260101",
    "target": {
        "module": "atr_hit_21",
        "params": {"horizon": 12, "TP_K": 2.0, "SL_K": 1.0, "atr_period": 14},
    },
    "groups": GROUPS,
    "use_reduced": True,
    "selection": {
        "max_nan_ratio": 0.3,
        "corr_threshold": 0.95,
        "mi_top_n": 100,
        "perm_repeats": 5,
        "perm_splits": 3,
        "perm_min_samples": 200,
        "final_top_n": 30,
        "vif_filter": True,
        "vif_threshold": 10.0,
        "vif_min_features": 6,
        "compute_vif": True,
    },
}


def pair_to_freqtrade(pair_filename: str) -> str:
    """ADA_USDT_USDT → ADA/USDT:USDT"""
    parts = pair_filename.split("_")
    base = parts[0]
    quote = parts[1]
    settle = parts[2]
    return f"{base}/{quote}:{settle}"


def build_cfg(pair_ft: str, name: str, mask: str | None) -> dict:
    """Создаёт конфиг dict для одного прогона."""
    cfg = json.loads(json.dumps(BASE))  # deep copy
    cfg["name"] = name
    cfg["pair"] = pair_ft
    if mask:
        cfg["mask"] = mask
    return cfg


def run_single(args: tuple) -> tuple[str, str, bool, str, float]:
    """
    Запускает один прогон FL через CLI с временным конфигом.
    args = (label, cfg, tmp_dir, n_threads_per_worker)
    Возвращает (label, name, success, run_dir_or_error, elapsed_seconds).
    """
    label, cfg, tmp_dir_str, n_threads = args
    tmp_dir = Path(tmp_dir_str)
    cfg_path = tmp_dir / f"{cfg['name']}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, default_flow_style=False))

    # Ограничиваем потоки на воркер только при n_threads > 0 (multi-worker setup)
    env = os.environ.copy()
    if n_threads > 0:
        env["OMP_NUM_THREADS"] = str(n_threads)
        env["MKL_NUM_THREADS"] = str(n_threads)
        env["OPENBLAS_NUM_THREADS"] = str(n_threads)
        env["NUMEXPR_NUM_THREADS"] = str(n_threads)
        # Selection.py читает эту переменную и передаёт в sklearn/xgboost n_jobs
        env["FL_N_JOBS"] = str(n_threads)

    cmd = [
        "/root/analytics_venv/bin/python", "-m", "feature_lab.cli", "run",
        "--config", str(cfg_path),
    ]
    t0 = time.time()
    result = subprocess.run(
        cmd, cwd="/root/analytics", capture_output=True, text=True, env=env,
    )
    elapsed = time.time() - t0

    if result.returncode != 0:
        return label, cfg["name"], False, result.stderr[-500:], elapsed

    run_dir = ""
    for line in result.stdout.splitlines():
        if "Done:" in line:
            run_dir = line.split("Done:")[1].strip().replace("/report.md", "")
            break
    return label, cfg["name"], True, run_dir, elapsed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="*", default=DEFAULT_PAIRS,
                    help="Список пар в формате FILE (BTC_USDT_USDT). По умолчанию все 36.")
    ap.add_argument("--skip-stage1", action="store_true",
                    help="Пропустить Stage 1 (no_mask) — только PPR long/short")
    ap.add_argument("--workers", type=int, default=1,
                    help="Параллельных воркеров. Default=1: каждый прогон использует все 24 ядра внутри. "
                         "При >1 joblib ломается в loky resource_tracker, не использовать.")
    ap.add_argument("--threads-per-worker", type=int, default=0,
                    help="Ограничение потоков на 1 воркер (0=без ограничений, использовать все)")
    ap.add_argument("--no-reduced", action="store_true",
                    help="Использовать raw фичи (226) вместо reduced PCA+agg (91). "
                         "Раскрывает что внутри PCA-компонентов. Прогон ~50-60% длиннее.")
    ap.add_argument("--tag", default="",
                    help="Доп. суффикс к имени батча (например 'raw' или 'iter2')")
    args = ap.parse_args()

    if args.no_reduced:
        BASE["use_reduced"] = False
        # Снижаем final_top_n чтобы permutation на 226 фичах не тормозил
        BASE["selection"]["mi_top_n"] = 60
        BASE["selection"]["final_top_n"] = 25

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"_{args.tag}" if args.tag else ""
    batch_dir = Path(f"/root/analytics/runs/feature_lab/multipair_{timestamp}{tag}")
    batch_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = batch_dir / "_tmp_configs"
    tmp_dir.mkdir(exist_ok=True)

    log_file = batch_dir / "batch.log"

    def log(msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with log_file.open("a") as f:
            f.write(line + "\n")

    log(f"Batch FL multipair PPR: {len(args.pairs)} пар, "
        f"{args.workers} воркеров × {args.threads_per_worker} потоков = "
        f"{args.workers * args.threads_per_worker} target threads")
    log(f"Выход: {batch_dir}")

    # Готовим все задачи (label, cfg, tmp_dir_str, n_threads)
    tasks: list[tuple] = []
    for pair_file in args.pairs:
        pair_ft = pair_to_freqtrade(pair_file)
        pair_short = pair_file.split("_")[0]
        if not args.skip_stage1:
            tasks.append((
                f"{pair_short}/stage1",
                build_cfg(pair_ft, f"mp_{timestamp}_{pair_short}_stage1", mask=None),
                str(tmp_dir), args.threads_per_worker,
            ))
        tasks.append((
            f"{pair_short}/ppr_long",
            build_cfg(pair_ft, f"mp_{timestamp}_{pair_short}_ppr_long", mask="ppr_long"),
            str(tmp_dir), args.threads_per_worker,
        ))
        tasks.append((
            f"{pair_short}/ppr_short",
            build_cfg(pair_ft, f"mp_{timestamp}_{pair_short}_ppr_short", mask="ppr_short"),
            str(tmp_dir), args.threads_per_worker,
        ))

    log(f"Всего задач: {len(tasks)}")

    # Структура для агрегатора: pair → {stage1: path, ppr_long: path, ppr_short: path}
    index: dict = {"timestamp": timestamp, "pairs": {p.split("_")[0]: {} for p in args.pairs}}
    total_runs = 0
    failed_runs = 0
    t_batch = time.time()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_single, task): task[0] for task in tasks}
        for fut in as_completed(futures):
            label, name, ok, info, t = fut.result()
            total_runs += 1
            pair_short, stage_key = label.split("/")
            if ok:
                log(f"  ✅ [{total_runs:3d}/{len(tasks)}] {label:30s} {t:5.1f}s")
                index["pairs"][pair_short][stage_key] = info
            else:
                log(f"  ❌ [{total_runs:3d}/{len(tasks)}] {label:30s} {t:5.1f}s FAIL: {info[:200]}")
                failed_runs += 1
            # Прогресс по времени
            elapsed = time.time() - t_batch
            done_ratio = total_runs / len(tasks)
            if done_ratio > 0:
                eta = elapsed / done_ratio - elapsed
                if total_runs % 10 == 0:
                    log(f"  ⏱  Прогресс: {total_runs}/{len(tasks)}, "
                        f"{elapsed/60:.1f} мин elapsed, ~{eta/60:.1f} мин осталось")

    # Сохраняем индекс
    (batch_dir / "index.json").write_text(json.dumps(index, indent=2))

    total_elapsed = time.time() - t_batch
    log(f"=== ЗАВЕРШЕНО ===")
    log(f"Всего прогонов: {total_runs}, упало: {failed_runs}")
    log(f"Время: {total_elapsed/60:.1f} мин")
    log(f"Index: {batch_dir / 'index.json'}")

    # Чистим tmp configs
    for f in tmp_dir.glob("*.yaml"):
        f.unlink()
    tmp_dir.rmdir()

    # Автозапуск агрегатора
    log("=== Запуск feature_stability_multipair.py ===")
    agg = subprocess.run(
        ["/root/analytics_venv/bin/python", "feature_stability_multipair.py",
         "--index", str(batch_dir / "index.json"),
         "--out", str(batch_dir / "stability_report.md")],
        cwd="/root/analytics", capture_output=True, text=True,
    )
    log(agg.stdout)
    if agg.returncode != 0:
        log(f"Aggregator FAILED: {agg.stderr[-500:]}")


if __name__ == "__main__":
    main()
