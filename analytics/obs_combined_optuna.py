"""
Optuna оптимизация параметров OBS_v3C_Combined
===============================================
Параметры:
  - rr_ratio              : 1.5 – 2.5, шаг 0.1
  - fractal_order         : 3 – 7, шаг 1
  - min_body_ratio        : 0.5 – 0.8, шаг 0.1
  - min_body_percent_value: 0.5 – 1.5, шаг 0.1

Режимы (--objective):
  score   — метрика: PF × (WR/100), без жёстких ограничений  [по умолчанию]
  profit  — метрика: Total profit %, при PF>1.8 и DD<8%

Период:  20250101 – текущий момент
Память:  ulimit 4 ГБ на весь процесс
Ядра:    --cpus=4 в docker run

Запуск:
  python3 -u analytics/obs_combined_optuna.py                    # score-режим
  python3 -u analytics/obs_combined_optuna.py --objective profit  # profit-режим

  # Показать лучший результат:
  python3 -u analytics/obs_combined_optuna.py [--objective profit] --best

База данных:
  analytics/obs_combined_optuna.db        — score-режим
  analytics/obs_combined_optuna_profit.db — profit-режим
"""

import argparse
import re
import resource
import subprocess
from datetime import date
from pathlib import Path

import optuna
from optuna.samplers import TPESampler

# ── Ограничение памяти: 4 ГБ на весь процесс ──────────────────────────────────
_4GB = 4 * 1024 ** 3
try:
    resource.setrlimit(resource.RLIMIT_AS, (_4GB, _4GB))
except Exception:
    pass  # некоторые системы не поддерживают RLIMIT_AS

# ── Пути ──────────────────────────────────────────────────────────────────────
ROOT         = Path("/home/dev/trade")
USER_DATA    = ROOT / "user_data"
STRATEGY_SRC = USER_DATA / "strategies/OBS_v3C_Combined.py"
TMP_STRATEGY = USER_DATA / "strategies/_obs_combined_trial_tmp.py"
TRIAL_CLASS  = "OBSCombinedTrial"

# Период: 01.01.2025 → сегодня
TIMERANGE = f"20250101-{date.today().strftime('%Y%m%d')}"

PAIRS = [
    "BTC/USDT:USDT", "ETH/USDT:USDT", "BNB/USDT:USDT", "XRP/USDT:USDT",
    "DOGE/USDT:USDT", "DOT/USDT:USDT", "POL/USDT:USDT", "AAVE/USDT:USDT",
    "SOL/USDT:USDT", "ADA/USDT:USDT",
]

# Минимум сделок — меньше этого значения trial отклоняется
MIN_TRADES = 15

# ── Ограничения для режима profit ──────────────────────────────────────────────
MIN_PROFIT_FACTOR = 1.8   # минимальный profit factor
MAX_DRAWDOWN_PCT  = 8.0   # максимальная просадка в %

# ── Настройки режимов оптимизации ─────────────────────────────────────────────
OBJECTIVE_CONFIG = {
    "score": {
        "study_name": "obs_combined_v3c",
        "db_path":    ROOT / "analytics/obs_combined_optuna.db",
        "label":      "PF × (WR/100)",
    },
    "profit": {
        "study_name": "obs_combined_v3c_profit",
        "db_path":    ROOT / "analytics/obs_combined_optuna_profit.db",
        "label":      f"Total profit % при PF>{MIN_PROFIT_FACTOR}, DD<{MAX_DRAWDOWN_PCT}%",
    },
}


# ── Objective ─────────────────────────────────────────────────────────────────

def make_objective(mode: str):
    """Возвращает функцию objective для указанного режима."""

    def objective(trial: optuna.Trial) -> float:
        rr_ratio               = trial.suggest_float("rr_ratio",               1.5, 2.5, step=0.1)
        fractal_order          = trial.suggest_int  ("fractal_order",          3, 7)
        min_body_ratio         = trial.suggest_float("min_body_ratio",         0.5, 0.8, step=0.1)
        min_body_percent_value = trial.suggest_float("min_body_percent_value", 0.5, 1.5, step=0.1)

        # ── Патчим исходник стратегии ──────────────────────────────────────
        src = STRATEGY_SRC.read_text()

        src = re.sub(
            r'rr_ratio\s*=\s*DecimalParameter\([^)]+\)',
            f'rr_ratio = DecimalParameter(1.5, 2.5, default={rr_ratio:.1f}, decimals=1, space="opt")',
            src,
        )
        src = re.sub(
            r'fractal_order\s*=\s*IntParameter\([^)]+\)',
            f'fractal_order = IntParameter(3, 7, default={fractal_order}, space="opt")',
            src,
        )
        src = re.sub(
            r'min_body_ratio\s*=\s*DecimalParameter\([^)]+\)',
            f'min_body_ratio = DecimalParameter(0.5, 0.8, default={min_body_ratio:.1f}, decimals=1, space="opt")',
            src,
        )
        src = re.sub(
            r'min_body_percent_value\s*=\s*DecimalParameter\([^)]+\)',
            f'min_body_percent_value = DecimalParameter(0.5, 1.5, default={min_body_percent_value:.1f}, decimals=1, space="opt")',
            src,
        )

        # Меняем имя класса чтобы не конфликтовал с оригиналом
        src = src.replace("class OBS_v3C_Combined(", f"class {TRIAL_CLASS}(")
        TMP_STRATEGY.write_text(src)

        # ── Запускаем бэктест ──────────────────────────────────────────────
        cmd = [
            "docker", "run", "--rm",
            "--cpus=4",
            "-v", f"{USER_DATA}:/freqtrade/user_data",
            "my-freqtrade:latest",
            "backtesting",
            "--config",   "/freqtrade/user_data/config_obs_v3c.json",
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
            return 0.0

        output = result.stdout + result.stderr

        # ── Парсим метрики ─────────────────────────────────────────────────
        profit_factor = _parse_metric(output, "Profit factor",           default=0.0)
        winrate       = _parse_metric(output, "Win%",                    default=0.0)
        num_trades    = _parse_metric(output, "Total/Daily Avg Trades",  default=0.0)
        total_profit  = _parse_metric(output, "Total profit %",          default=-999.0)
        drawdown      = _parse_drawdown_pct(output)  # % из "Absolute drawdown │ X USDT (Y%)"

        tag = (
            f"rr={rr_ratio:.1f} fo={fractal_order}"
            f" mbr={min_body_ratio:.1f} mbp={min_body_percent_value:.1f}"
        )

        # Штраф при малом числе сделок (общий для обоих режимов)
        if num_trades < MIN_TRADES:
            print(f"  Trial #{trial.number:4d} | {tag} → trades={num_trades:.0f} (мало, skip)")
            return 0.0

        if mode == "profit":
            # ── Жёсткие ограничения для profit-режима ─────────────────────
            reasons = []
            if profit_factor < MIN_PROFIT_FACTOR:
                reasons.append(f"PF={profit_factor:.2f}<{MIN_PROFIT_FACTOR}")
            if drawdown > MAX_DRAWDOWN_PCT:
                reasons.append(f"DD={drawdown:.1f}%>{MAX_DRAWDOWN_PCT}%")

            if reasons:
                print(
                    f"  Trial #{trial.number:4d} | {tag}"
                    f" → skip ({', '.join(reasons)})"
                    f" trades={num_trades:.0f} profit={total_profit:.2f}%"
                )
                return 0.0

            score = total_profit
            print(
                f"  Trial #{trial.number:4d} | {tag}"
                f" → PF={profit_factor:.2f} WR={winrate:.1f}%"
                f" DD={drawdown:.1f}% trades={num_trades:.0f}"
                f" profit={total_profit:.2f}%  ✓"
            )

        else:
            # ── score-режим: PF × WR ──────────────────────────────────────
            score = profit_factor * (winrate / 100.0) if winrate > 0 else profit_factor
            print(
                f"  Trial #{trial.number:4d} | {tag}"
                f" → PF={profit_factor:.3f} WR={winrate:.1f}%"
                f" DD={drawdown:.1f}% trades={num_trades:.0f}"
                f" profit={total_profit:.2f}% score={score:.4f}"
            )

        return score

    return objective


# ── Парсеры метрик ─────────────────────────────────────────────────────────────

def _parse_metric(text: str, label: str, default: float = 0.0) -> float:
    """Ищет строку с label в выводе freqtrade и возвращает первое число."""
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
    """Парсит % просадки из строки 'Absolute drawdown │ X.XX USDT (Y.YY%)'."""
    for line in text.splitlines():
        if "absolute drawdown" in line.lower():
            m = re.search(r'\((\d+\.?\d*)\s*%\)', line)
            if m:
                return float(m.group(1))
    return 99.0  # если не нашли — считаем просадку огромной


# ── Callbacks ──────────────────────────────────────────────────────────────────

def _log_best(study: optuna.Study, trial: optuna.Trial) -> None:
    if study.best_trial.number == trial.number:
        print(f"\n★ Новый рекорд! Trial #{trial.number}: score={study.best_value:.4f}")
        for k, v in study.best_params.items():
            print(f"    {k}: {v}")
        print()


def show_best(study: optuna.Study) -> None:
    print("\n" + "=" * 70)
    print(f"ЛУЧШИЙ РЕЗУЛЬТАТ  (из {len(study.trials)} trials)")
    print(f"  Score: {study.best_value:.4f}")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")
    print("=" * 70)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--objective", choices=["score", "profit"], default="score",
        help="score: PF×WR/100 (по умолч.) | profit: Total profit % при PF>1.8, DD<8%%",
    )
    parser.add_argument("--best",   action="store_true", help="Показать лучший результат и выйти")
    args = parser.parse_args()

    cfg     = OBJECTIVE_CONFIG[args.objective]
    db_path = cfg["db_path"]
    db_path.parent.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{db_path}"

    study = optuna.create_study(
        study_name=cfg["study_name"],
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
    print(f"Study:     {cfg['study_name']}")
    print(f"DB:        {db_path}")
    print(f"Objective: {cfg['label']}")
    print(f"Период:    {TIMERANGE}")
    print(f"Пары:      {len(PAIRS)} инструментов")
    print(f"Trials:    {already} уже выполнено, запускаем без ограничений (Ctrl+C для остановки)")
    print("-" * 70)

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    try:
        study.optimize(
            make_objective(args.objective),
            n_trials=None,           # бесконечно — остановить через Ctrl+C
            n_jobs=1,                # 1 job: Docker не любит параллельный subprocess
            show_progress_bar=False,
            callbacks=[_log_best],
        )
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.")

    if study.trials:
        show_best(study)


if __name__ == "__main__":
    main()
