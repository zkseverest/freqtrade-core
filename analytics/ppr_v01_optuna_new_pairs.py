"""
Optuna оптимизация PPRStrategy_v01 для новых пар
=================================================
Параметры:
  - rr_ratio          : 1.5 – 4.0, шаг 0.5
  - fractal_order     : 3 – 7, шаг 1
  - fractal_zone_width: 0.2 – 1.5, шаг 0.1
  - sma_period_x2     : 0 – 15, шаг 1 (× 2 = реальный период SMA)

Режим: максимальный Total profit % при минимуме сделок и просадке.

Запуск:
  python3 -u analytics/ppr_v01_optuna_new_pairs.py          # бесконечно (Ctrl+C)
  python3 -u analytics/ppr_v01_optuna_new_pairs.py --best   # показать лучший результат

База данных: analytics/ppr_v01_optuna_new_pairs.db
Дашборд:     http://127.0.0.1:8096/optuna/
"""

import argparse
import re
import resource
import subprocess
from pathlib import Path

import optuna
from optuna.samplers import TPESampler

# ── Ограничение памяти: 4 ГБ ───────────────────────────────────────────────────
_4GB = 4 * 1024 ** 3
try:
    resource.setrlimit(resource.RLIMIT_AS, (_4GB, _4GB))
except Exception:
    pass

# ── Пути ───────────────────────────────────────────────────────────────────────
ROOT         = Path("/home/dev/trade")
USER_DATA    = ROOT / "user_data"
STRATEGY_SRC = USER_DATA / "strategies/PPRStrategy_v01.py"
TMP_STRATEGY = USER_DATA / "strategies/_ppr_v01_trial_tmp.py"
TRIAL_CLASS  = "PPRv01Trial"

TIMERANGE = "20250101-20260101"

# НОВЫЕ ПАРЫ
PAIRS = [
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "BNB/USDT:USDT",
    "XRP/USDT:USDT",
    "DOGE/USDT:USDT",
    "DOT/USDT:USDT",
    "POL/USDT:USDT",
    "AAVE/USDT:USDT",
    "SOL/USDT:USDT",
    "ADA/USDT:USDT",
]

# Минимум сделок — иначе trial пропускается
MIN_TRADES    = 50
# Максимальная просадка — мягкий лимит
MAX_DRAWDOWN  = 20.0

DB_PATH    = ROOT / "analytics/ppr_v01_optuna.db"
STUDY_NAME = "ppr_v01_new_pairs"


# ── Objective ─────────────────────────────────────────────────────────────────

def objective(trial: optuna.Trial) -> float:
    rr_ratio           = trial.suggest_float("rr_ratio",           1.5, 4.0, step=0.5)
    fractal_order      = trial.suggest_int  ("fractal_order",      3, 7)
    fractal_zone_width = trial.suggest_float("fractal_zone_width", 0.2, 1.5, step=0.1)
    sma_period_x2      = trial.suggest_int  ("sma_period_x2",      0, 15)

    # ── Патчим исходник: вставляем новые default-значения ─────────────────
    src = STRATEGY_SRC.read_text()

    src = re.sub(
        r'rr_ratio\s*=\s*DecimalParameter\([^)]+\)',
        f'rr_ratio = DecimalParameter(1.5, 4.0, default={rr_ratio:.1f}, decimals=1, space="sell")',
        src,
    )
    src = re.sub(
        r'fractal_order\s*=\s*IntParameter\([^)]+\)',
        f'fractal_order = IntParameter(3, 7, default={fractal_order}, space="buy")',
        src,
    )
    src = re.sub(
        r'fractal_zone_width\s*=\s*DecimalParameter\([^)]+\)',
        f'fractal_zone_width = DecimalParameter(0.2, 1.5, default={fractal_zone_width:.1f}, decimals=1, space="buy")',
        src,
    )
    src = re.sub(
        r'sma_period_x2\s*=\s*IntParameter\([^)]+\)',
        f'sma_period_x2 = IntParameter(0, 15, default={sma_period_x2}, space="buy")',
        src,
    )

    src = src.replace("class PPRStrategy_v01(", f"class {TRIAL_CLASS}(")
    TMP_STRATEGY.write_text(src)

    # ── Запускаем бэктест ─────────────────────────────────────────────────
    cmd = [
        "docker", "run", "--rm",
        "--cpus=4",
        "-v", f"{USER_DATA}:/freqtrade/user_data",
        "trade-freqtrade:latest",
        "backtesting",
        "--config",   "/freqtrade/user_data/config_ppr_v1.json",
        "--strategy", TRIAL_CLASS,
        "--timerange", TIMERANGE,
        "--pairs",    *PAIRS,
        "--export",   "none",
    ]

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            timeout=600, cwd=str(ROOT),
        )
    except subprocess.TimeoutExpired:
        print(f"  Trial #{trial.number} TIMEOUT")
        return -999.0

    output = result.stdout + result.stderr

    # ── Парсим метрики ────────────────────────────────────────────────────
    profit_factor = _parse_metric(output, "Profit factor",          default=0.0)
    winrate       = _parse_metric(output, "Win%",                   default=0.0)
    num_trades    = _parse_metric(output, "Total/Daily Avg Trades", default=0.0)
    total_profit  = _parse_metric(output, "Total profit %",         default=-999.0)
    drawdown      = _parse_drawdown_pct(output)

    tag = (
        f"rr={rr_ratio:.1f} fo={fractal_order}"
        f" fzw={fractal_zone_width:.1f} sma={sma_period_x2*2}"
    )

    if num_trades < MIN_TRADES:
        print(f"  Trial #{trial.number:4d} | {tag} → trades={num_trades:.0f} (мало, skip)")
        return -999.0

    if drawdown > MAX_DRAWDOWN:
        print(
            f"  Trial #{trial.number:4d} | {tag}"
            f" → DD={drawdown:.1f}%>{MAX_DRAWDOWN}% skip"
            f" trades={num_trades:.0f} profit={total_profit:.2f}%"
        )
        return -999.0

    score = total_profit  # максимизируем Total profit %
    print(
        f"  Trial #{trial.number:4d} | {tag}"
        f" → PF={profit_factor:.2f} WR={winrate:.1f}%"
        f" DD={drawdown:.1f}% trades={num_trades:.0f}"
        f" profit={total_profit:.2f}%"
    )
    return score


# ── Парсеры метрик ─────────────────────────────────────────────────────────────

def _parse_metric(text: str, label: str, default: float = 0.0) -> float:
    for line in text.splitlines():
        if label.lower() in line.lower():
            numbers = re.findall(r"[-+]?\d*\.?\d+", line)
            if numbers:
                try:
                    return float(numbers[0])
                except ValueError:
                    pass
    return default


def _parse_drawdown_pct(text: str) -> float:
    for line in text.splitlines():
        if "absolute drawdown" in line.lower():
            m = re.search(r'\((\d+\.?\d*)\s*%\)', line)
            if m:
                return float(m.group(1))
    return 99.0


# ── Callbacks ──────────────────────────────────────────────────────────────────

def _log_best(study: optuna.Study, trial: optuna.Trial) -> None:
    if study.best_trial.number == trial.number:
        print(f"\n★ Новый рекорд! Trial #{trial.number}: profit={study.best_value:.2f}%")
        for k, v in study.best_params.items():
            print(f"    {k}: {v}")
        print()


def show_best(study: optuna.Study) -> None:
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value > -999]
    print("\n" + "=" * 70)
    print(f"ЛУЧШИЙ РЕЗУЛЬТАТ (из {len(completed)} валидных trials)")
    print(f"  Total profit %: {study.best_value:.2f}%")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")
    print("=" * 70)


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Optuna оптимизация PPRStrategy_v01 (новые пары)")
    parser.add_argument("--best", action="store_true", help="Показать лучший результат и выйти")
    args = parser.parse_args()

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{DB_PATH}"

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=storage,
        direction="maximize",
        sampler=TPESampler(seed=42),
        load_if_exists=True,
    )

    if args.best:
        if study.trials:
            show_best(study)
        else:
            print("Нет завершённых trials.")
        return

    already = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    print(f"Study:    {STUDY_NAME}")
    print(f"DB:       {DB_PATH}")
    print(f"Период:   {TIMERANGE}")
    print(f"Пары:     {len(PAIRS)} инструментов: {', '.join([p.split('/')[0] for p in PAIRS])}")
    print(f"Цель:     максимальный Total profit %, DD<{MAX_DRAWDOWN}%, trades>={MIN_TRADES}")
    print(f"Trials:   {already} уже выполнено (Ctrl+C для остановки)")
    print("-" * 70)

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    try:
        study.optimize(
            objective,
            n_trials=None,
            n_jobs=1,
            show_progress_bar=False,
            callbacks=[_log_best],
        )
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.")

    if study.trials:
        show_best(study)


if __name__ == "__main__":
    main()
