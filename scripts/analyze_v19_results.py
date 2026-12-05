"""
Анализатор результатов матрицы v19.

Парсит JSON-результаты бэктеста → таблица + per-фаза выводы + топ-8 финалистов.

Запуск (локально после rsync с VPS-2):
    cd /home/dev/trade/user-data-ai
    python3 scripts/analyze_v19_results.py

    # или конкретная папка с результатами:
    python3 scripts/analyze_v19_results.py --results-dir backtest_results/

    # только сводная таблица:
    python3 scripts/analyze_v19_results.py --summary-only
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any

# ─────────────────────────────────────────────────────────────────────────────
PHASES = {
    0: "Базлайн",
    1: "Learning Dynamics (lr × n × ES)",
    2: "Tree Complexity",
    3: "Stochastic Regularization",
    4: "Penalty Regularization",
    5: "Outlier Detection + PCA",
    6: "Noise + Weight Factor",
    7: "Data Structure",
    8: "Feature Engineering Input",
}

# Порядок ранов по фазам (для правильной сортировки таблицы)
RUN_PHASES: dict[str, int] = {
    "baseline": 0,
    "lr001": 1, "lr001_es50": 1, "lr001_es100": 1, "lr003_es100": 1,
    "n600": 1, "n200": 1, "lr001_t05": 1,
    "depth2": 2, "depth4": 2, "depth6": 2, "mcw50": 2, "mcw200": 2,
    "gamma05": 2, "lossguide": 2,
    "ss05": 3, "ss09": 3, "cst05": 3, "csl07": 3,
    "l1_01": 4, "l1_20": 4, "l2_05": 4, "l2_10": 4, "hiReg": 4,
    "di_off": 5, "di05": 5, "di25": 5, "di40": 5,
    "svm": 5, "dbscan": 5, "pca": 5,
    "noise0": 6, "noise03": 6, "wf07": 6, "wf10": 6,
    "tr60": 7, "tr90": 7, "tr180": 7, "ts05": 7, "ts25": 7,
    "shift1": 8, "ipc15": 8,
}

# Человекочитаемое описание изменения для каждого рана
RUN_LABELS: dict[str, str] = {
    "baseline":    "anchor (без изменений)",
    "lr001":       "lr → 0.01, n → 800",
    "lr001_es50":  "lr=0.01, n=800, ES → 50",
    "lr001_es100": "lr=0.01, n=800, ES → 100",
    "lr003_es100": "lr → 0.003, n → 2000, ES=100",
    "n600":        "n_estimators → 600",
    "n200":        "n_estimators → 200",
    "lr001_t05":   "REUSE lr001, min_sharpe → 0.5",
    "depth2":      "max_depth → 2",
    "depth4":      "max_depth → 4",
    "depth6":      "max_depth → 6 (overfit-check)",
    "mcw50":       "min_child_weight → 50",
    "mcw200":      "min_child_weight → 200",
    "gamma05":     "gamma → 0.5",
    "lossguide":   "grow_policy=lossguide, max_leaves=8",
    "ss05":        "subsample → 0.5",
    "ss09":        "subsample → 0.9",
    "cst05":       "colsample_bytree → 0.5",
    "csl07":       "colsample_bylevel → 0.7",
    "l1_01":       "reg_alpha → 0.1",
    "l1_20":       "reg_alpha → 2.0",
    "l2_05":       "reg_lambda → 0.5",
    "l2_10":       "reg_lambda → 10.0",
    "hiReg":       "alpha=2.0 + lambda=10.0",
    "di_off":      "DI_threshold → 0 (выкл)",
    "di05":        "DI_threshold → 0.5",
    "di25":        "DI_threshold → 2.5",
    "di40":        "DI_threshold → 4.0",
    "svm":         "use_SVM → true",
    "dbscan":      "use_DBSCAN → true",
    "pca":         "principal_component_analysis → true",
    "noise0":      "noise_std → 0 (выкл)",
    "noise03":     "noise_std → 0.03",
    "wf07":        "weight_factor → 0.7",
    "wf10":        "weight_factor → 1.0",
    "tr60":        "train_period_days → 60",
    "tr90":        "train_period_days → 90",
    "tr180":       "train_period_days → 180",
    "ts05":        "data_split.test_size → 0.05",
    "ts25":        "data_split.test_size → 0.25",
    "shift1":      "include_shifted_candles → 1",
    "ipc15":       "indicator_periods_candles → [1,5]",
}

# ─────────────────────────────────────────────────────────────────────────────

def find_result_files(results_dir: Path) -> dict[str, Path]:
    """Находим JSON-результаты для v19_* ранов."""
    found: dict[str, Path] = {}
    for jf in sorted(results_dir.glob("*.json")):
        try:
            data = json.loads(jf.read_text())
        except Exception:
            continue

        # Freqtrade сохраняет результаты как list[BacktestResultSchema]
        # или как dict с ключом "strategy_name"
        bot_name = _extract_bot_name(data)
        if bot_name and bot_name.startswith("v19_"):
            run_id = bot_name.replace("v19_", "")
            if run_id not in found:
                found[run_id] = jf

    return found


def _extract_bot_name(data: Any) -> str | None:
    """Достаём bot_name из структуры бэктест-JSON."""
    if isinstance(data, dict):
        # Формат freqtrade: {"strategy_name": {"bot_name": ...}, ...}
        for strategy_key, val in data.items():
            if isinstance(val, dict) and "bot_name" in val:
                return val["bot_name"]
        # Прямой bot_name
        if "bot_name" in data:
            return data["bot_name"]
    return None


def extract_metrics(jf: Path) -> dict[str, float] | None:
    """Извлекаем метрики из JSON-результата бэктеста."""
    try:
        raw = json.loads(jf.read_text())
    except Exception as e:
        print(f"  [WARN] Не удалось прочитать {jf.name}: {e}")
        return None

    # Ищем dict с results (может быть вложен)
    results = _unwrap_results(raw)
    if results is None:
        return None

    def _get(key: str, default: float = float("nan")) -> float:
        v = results.get(key, default)
        return float(v) if v is not None else default

    profit = _get("profit_total_pct") or _get("profit_total") * 100
    max_dd  = abs(_get("max_drawdown_abs") or _get("max_drawdown") * 100)
    calmar  = profit / max_dd if max_dd > 0 else float("nan")
    sharpe  = _get("sharpe")
    pf      = _get("profit_factor")
    trades  = _get("total_trades")
    wr      = _get("wins", 0) / trades * 100 if trades > 0 else float("nan")

    return {
        "profit_pct": profit,
        "dd_pct":     max_dd,
        "calmar":     calmar,
        "sharpe":     sharpe,
        "pf":         pf,
        "trades":     int(trades) if not (trades != trades) else 0,
        "wr_pct":     wr,
    }


def _unwrap_results(data: Any) -> dict | None:
    """Вытаскиваем плоский dict с метриками из вложенного JSON."""
    if isinstance(data, dict):
        # Формат: {strategy: {results_per_pair: ..., profit_total_pct: ...}}
        for val in data.values():
            if isinstance(val, dict) and "profit_total_pct" in val:
                return val
        if "profit_total_pct" in data:
            return data
    return None


# ─────────────────────────────────────────────────────────────────────────────

def fmt(v: float, decimals: int = 2, suffix: str = "") -> str:
    if v != v:  # NaN
        return "—"
    return f"{v:+.{decimals}f}{suffix}"


def verdict(delta: float) -> str:
    if delta != delta:
        return "?"
    if delta > 3:
        return "✅ WIN"
    elif delta > 1:
        return "↑ good"
    elif delta > -1:
        return "→ flat"
    elif delta > -3:
        return "↓ weak"
    return "❌ LOSS"


def print_summary_table(rows: list[dict], baseline_calmar: float) -> None:
    hdr = (
        f"{'id':<20} {'Фаза':<2} {'Параметр':<36} "
        f"{'P%':>7} {'DD%':>6} {'Calmar':>7} {'Sharpe':>7} "
        f"{'PF':>5} {'Tr':>4} {'WR%':>5} {'ΔCal':>6}  Вердикт"
    )
    print(hdr)
    print("─" * len(hdr))

    cur_phase = -1
    for r in rows:
        if r["phase"] != cur_phase:
            cur_phase = r["phase"]
            print(f"\n  ── Фаза {cur_phase}: {PHASES.get(cur_phase, '')} ──")

        m = r["metrics"]
        if m is None:
            print(f"  {'v19_' + r['run_id']:<20} {r['phase']:<2}  [FAILED / нет данных]")
            continue

        delta = m["calmar"] - baseline_calmar
        label = RUN_LABELS.get(r["run_id"], r["run_id"])
        tag = verdict(delta)

        print(
            f"  {'v19_' + r['run_id']:<20} {r['phase']:<2}  {label:<36} "
            f"{fmt(m['profit_pct']):>7} {fmt(m['dd_pct']):>6} "
            f"{fmt(m['calmar']):>7} {fmt(m['sharpe']):>7} "
            f"{fmt(m['pf']):>5} {m['trades']:>4} {fmt(m['wr_pct']):>5} "
            f"{fmt(delta):>6}  {tag}"
        )


def print_phase_summary(rows: list[dict], baseline_calmar: float) -> None:
    print("\n" + "═" * 70)
    print("  PER-PHASE ВЫВОДЫ")
    print("═" * 70)

    for phase_id, phase_name in PHASES.items():
        phase_rows = [r for r in rows if r["phase"] == phase_id and r["metrics"]]
        if not phase_rows:
            continue

        best = max(phase_rows, key=lambda r: r["metrics"]["calmar"])
        worst = min(phase_rows, key=lambda r: r["metrics"]["calmar"])

        best_delta = best["metrics"]["calmar"] - baseline_calmar
        worst_delta = worst["metrics"]["calmar"] - baseline_calmar

        print(f"\n  Фаза {phase_id}: {phase_name}")
        print(
            f"    Лучший:  v19_{best['run_id']:<16} "
            f"Calmar {fmt(best['metrics']['calmar'])} (Δ={fmt(best_delta)})"
        )
        print(
            f"    Худший:  v19_{worst['run_id']:<16} "
            f"Calmar {fmt(worst['metrics']['calmar'])} (Δ={fmt(worst_delta)})"
        )
        # Быстрый вывод
        if best_delta > 2:
            print(f"    → РЕКОМЕНДУЕТСЯ: {RUN_LABELS.get(best['run_id'], best['run_id'])}")
        elif worst_delta < -3:
            print(f"    → ИЗБЕГАТЬ: {RUN_LABELS.get(worst['run_id'], worst['run_id'])}")
        else:
            print(f"    → НЕЙТРАЛЬНО: Δ в диапазоне ±2")


def print_top_finalists(rows: list[dict], baseline_calmar: float, top_n: int = 8) -> None:
    has_metrics = [r for r in rows if r["metrics"] and r["run_id"] != "baseline"]
    top = sorted(has_metrics, key=lambda r: r["metrics"]["calmar"], reverse=True)[:top_n]

    print(f"\n{'═' * 70}")
    print(f"  ТОП-{top_n} ФИНАЛИСТОВ (кандидаты для 11 пар / 16 мес)")
    print("═" * 70)
    print(f"{'#':<3} {'id':<22} {'Параметр':<36} {'Calmar':>7} {'Δ':>6}")
    print("─" * 70)
    for i, r in enumerate(top, 1):
        delta = r["metrics"]["calmar"] - baseline_calmar
        print(
            f"  {i}. {'v19_' + r['run_id']:<22} "
            f"{RUN_LABELS.get(r['run_id'], r['run_id']):<36} "
            f"{fmt(r['metrics']['calmar']):>7} {fmt(delta):>6}"
        )

    print(f"\n  Для запуска финалистов на VPS-2:")
    ids = " ".join(r["run_id"] for r in top)
    print(f"    FINALISTS=({ids})")
    print(f"    for id in ${{FINALISTS[@]}}; do run_finalist $id; done")


def main() -> None:
    parser = argparse.ArgumentParser(description="Анализ результатов матрицы v19")
    parser.add_argument(
        "--results-dir", "-d",
        type=Path,
        default=Path("/home/dev/trade/user-data-ai/backtest_results"),
        help="Папка с JSON-результатами бэктестов",
    )
    parser.add_argument(
        "--summary-only", "-s",
        action="store_true",
        help="Только сводная таблица, без per-phase и финалистов",
    )
    parser.add_argument(
        "--top", "-n",
        type=int,
        default=8,
        help="Количество финалистов (default: 8)",
    )
    args = parser.parse_args()

    if not args.results_dir.exists():
        print(f"[ERROR] Папка {args.results_dir} не найдена.")
        print("  Сначала rsync результаты с VPS-2:")
        print("  rsync -avz root@212.8.229.89:/root/freqtrade-ai/backtest_results/ \\")
        print("      user-data-ai/backtest_results/")
        sys.exit(1)

    print(f"Поиск v19_* результатов в: {args.results_dir}")
    result_files = find_result_files(args.results_dir)
    print(f"Найдено: {len(result_files)} файлов\n")

    if not result_files:
        print("[WARN] Нет данных. Убедитесь что бэктесты запущены с --export trades")
        sys.exit(0)

    # Собираем все строки в порядке фаз
    rows: list[dict] = []
    for run_id, phase in sorted(RUN_PHASES.items(), key=lambda x: (x[1], x[0])):
        jf = result_files.get(run_id)
        metrics = extract_metrics(jf) if jf else None
        if not jf:
            print(f"  [MISS] v19_{run_id:<20} — нет файла результатов")
        rows.append({"run_id": run_id, "phase": phase, "metrics": metrics})

    # Базлайн для ΔCalmar
    baseline_row = next((r for r in rows if r["run_id"] == "baseline"), None)
    if baseline_row and baseline_row["metrics"]:
        baseline_calmar = baseline_row["metrics"]["calmar"]
        print(f"Базлайн v19_baseline: Calmar = {baseline_calmar:.2f}")
    else:
        baseline_calmar = 0.0
        print("[WARN] Базлайн отсутствует — Δ_Calmar считается от 0")

    print()
    print("═" * 100)
    print("  СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ МАТРИЦЫ v19")
    print("═" * 100)
    print_summary_table(rows, baseline_calmar)

    if not args.summary_only:
        print_phase_summary(rows, baseline_calmar)
        print_top_finalists(rows, baseline_calmar, top_n=args.top)

    print(f"\n{'═' * 70}")
    n_done = sum(1 for r in rows if r["metrics"])
    n_total = len(RUN_PHASES)
    print(f"  Итого: {n_done}/{n_total} ранов с данными")
    if n_done < n_total:
        print(f"  Пропущено: {n_total - n_done} — ещё выполняются или упали (см. runs/v19/*.log)")


if __name__ == "__main__":
    main()
