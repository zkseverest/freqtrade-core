"""
Optuna оптимизация InsideBarStrategy v1.2.7 (InsideBarStrategy_v1_2_C)
=======================================================================
Что оптимизируем (5 параметров):
  - mother_bar_atr_ratio  : значимость материнского бара (0.5–2.0, step=0.1)
  - atr_period            : период ATR (6–42)
  - allow_weekend_trading : торговать в выходные (true/false)
  - fractal_order         : порядок fractal-окна для уровней (3–42)
  - supertrend_multiplier : множитель ATR для Supertrend (1.0–4.0, step=0.25)

Метрика: Total profit % при условии PF >= 1.0 и trades >= 30
         0.0 если условия не выполнены (hard constraint)

Цель: найти параметры при которых больше пар становятся прибыльными
      и PF стабильно держится выше 1.0 на всех 31 парах.

Запуск:
  python3 -u analytics/ibs_v127_optuna.py
  # или через tmux:
  tmux new -s ibs_optuna
  python3 -u analytics/ibs_v127_optuna.py
  # Ctrl+B, D — отсоединиться

База данных (общая):
  analytics/orb_optuna.db  — study: ibs_v127_profit

Дашборд:
  http://77.73.232.19:8095/  — автозапускается этим скриптом
"""

import json
import re
import subprocess
import time
from pathlib import Path

import optuna
from optuna.samplers import TPESampler

# Подавляем лишние логи Optuna в консоль
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Пути ────────────────────────────────────────────────────────────────────
ROOT           = Path("/home/dev/trade")
USER_DATA      = ROOT / "user_data"
CONFIG_BASE    = USER_DATA / "config.json"
DB_PATH        = ROOT / "analytics" / "orb_optuna.db"
STRATEGY_SRC   = USER_DATA / "strategies" / "InsideBarStrategy_v1_2_C.py"
TRIAL_STRATEGY = USER_DATA / "strategies" / "_ibs_v127_trial_tmp.py"
TRIAL_CFG      = USER_DATA / "_ibs_v127_trial_cfg.json"
TRIAL_CLASS    = "IBSv127TrialStrategy"
STUDY_NAME     = "ibs_v127_profit"

# ── Пары: все 31 ─────────────────────────────────────────────────────────────
PAIRS = [
    "TAO/USDT:USDT",     "ZEC/USDT:USDT",      "NEAR/USDT:USDT",
    "ATOM/USDT:USDT",    "SUI/USDT:USDT",       "XMR/USDT:USDT",
    "FIL/USDT:USDT",     "ETH/USDT:USDT",       "IOTA/USDT:USDT",
    "LTC/USDT:USDT",     "BAND/USDT:USDT",      "HBAR/USDT:USDT",
    "DOT/USDT:USDT",     "BCH/USDT:USDT",       "SUSHI/USDT:USDT",
    "DOGE/USDT:USDT",    "AVAX/USDT:USDT",      "BTC/USDT:USDT",
    "1INCH/USDT:USDT",   "QTUM/USDT:USDT",      "BNB/USDT:USDT",
    "TON/USDT:USDT",     "XRP/USDT:USDT",       "ARPA/USDT:USDT",
    "OP/USDT:USDT",      "1000SHIB/USDT:USDT",  "EGLD/USDT:USDT",
    "LINK/USDT:USDT",    "AAVE/USDT:USDT",      "ADA/USDT:USDT",
    "SOL/USDT:USDT",
]

# ── Параметры теста ──────────────────────────────────────────────────────────
TIMERANGE        = "20250101-20260101"
MAX_OPEN_TRADES  = 30
STAKE_AMOUNT     = 1000
DRY_RUN_WALLET   = 30000
MIN_TRADES       = 30          # штраф если сделок меньше
MIN_PROFIT_FACTOR = 1.0        # hard constraint — ниже = score 0.0


# ── Патч стратегии ───────────────────────────────────────────────────────────

def patch_strategy(
    mother_bar_atr_ratio:  float,
    atr_period:            int,
    allow_weekend_trading: str,
    fractal_order:         int,
    supertrend_multiplier: float,
) -> None:
    """
    Патчит default= значения в исходнике InsideBarStrategy_v1_2_C.py
    и сохраняет во временный файл _ibs_v127_trial_tmp.py.
    Остальные параметры остаются со своими default из исходника.
    """
    src = STRATEGY_SRC.read_text()

    patches = [
        # mother_bar_atr_ratio: DecimalParameter(0.5, 2.0, default=X.X, ...)
        (
            r"(mother_bar_atr_ratio\s*=\s*DecimalParameter\([^)]*?default=)[\d.]+",
            rf"\g<1>{mother_bar_atr_ratio:.1f}",
        ),
        # atr_period: IntParameter(10, 20, default=XX, ...)
        (
            r"(atr_period\s*=\s*IntParameter\([^)]*?default=)\d+",
            rf"\g<1>{atr_period}",
        ),
        # fractal_order: IntParameter(3, 10, default=X, ...)
        (
            r"(fractal_order\s*=\s*IntParameter\([^)]*?default=)\d+",
            rf"\g<1>{fractal_order}",
        ),
        # allow_weekend_trading: CategoricalParameter([...], default="false", ...)
        (
            r'(allow_weekend_trading\s*=\s*CategoricalParameter\([^)]*?,\s*default=)"[^"]*"',
            rf'\g<1>"{allow_weekend_trading}"',
        ),
        # supertrend_multiplier: DecimalParameter(1.0, 4.0, default=X.XX, ...)
        (
            r"(supertrend_multiplier\s*=\s*DecimalParameter\([^)]*?default=)[\d.]+",
            rf"\g<1>{supertrend_multiplier:.2f}",
        ),
    ]

    patched = src
    for pattern, replacement in patches:
        patched = re.sub(pattern, replacement, patched)

    # Переименовываем класс чтобы не конфликтовал с оригиналом при параллельных запусках
    patched = patched.replace(
        "class InsideBarStrategy_v1_2_C(",
        f"class {TRIAL_CLASS}(",
    )

    TRIAL_STRATEGY.write_text(patched)


def build_config() -> None:
    """Создаёт временный конфиг с нужными парами, балансом и stoploss."""
    with open(CONFIG_BASE) as f:
        cfg = json.load(f)

    cfg["exchange"]["pair_whitelist"] = PAIRS
    cfg["max_open_trades"]            = MAX_OPEN_TRADES
    cfg["stake_amount"]               = STAKE_AMOUNT
    cfg["dry_run_wallet"]             = DRY_RUN_WALLET
    # Гарантируем что custom_stoploss включён
    cfg["stoploss"]             = -0.10
    cfg["use_custom_stoploss"]  = True

    TRIAL_CFG.write_text(json.dumps(cfg, indent=2))


# ── Парсинг метрик ────────────────────────────────────────────────────────────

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


# ── Objective ─────────────────────────────────────────────────────────────────

def run_backtest(trial: optuna.Trial) -> float:
    """
    Один trial Optuna:
      1. Предлагаем 5 параметров
      2. Патчим стратегию + конфиг
      3. Запускаем backtest через Docker
      4. Парсим метрики
      5. Возвращаем score:
         - 0.0 если PF < 1.0 или trades < 30
         - total_profit_pct иначе (максимизируем)
    """
    # 1. Параметры trial
    mother_bar_atr_ratio  = trial.suggest_float(
        "mother_bar_atr_ratio", 0.5, 2.0, step=0.1)
    atr_period            = trial.suggest_int(
        "atr_period", 6, 42)
    allow_weekend_trading = trial.suggest_categorical(
        "allow_weekend_trading", ["true", "false"])
    fractal_order         = trial.suggest_int(
        "fractal_order", 3, 42)
    supertrend_multiplier = trial.suggest_float(
        "supertrend_multiplier", 1.0, 4.0, step=0.25)

    # 2. Патч
    patch_strategy(
        mother_bar_atr_ratio,
        atr_period,
        allow_weekend_trading,
        fractal_order,
        supertrend_multiplier,
    )
    build_config()

    # 3. Бэктест
    try:
        result = subprocess.run(
            [
                "docker", "compose",
                "-f", str(ROOT / "docker-compose.yml"),
                "run", "--rm", "freqtrade",
                "backtesting",
                "--config",   "/freqtrade/user_data/_ibs_v127_trial_cfg.json",
                "--strategy", TRIAL_CLASS,
                "--timerange", TIMERANGE,
                "--export",   "none",
            ],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
            timeout=400,
        )
    except subprocess.TimeoutExpired:
        print(f"  Trial #{trial.number:04d} | TIMEOUT — пропускаем")
        return 0.0

    output = result.stdout + result.stderr

    # 4. Метрики
    profit_factor = _parse_metric(output, "Profit factor",          default=0.0)
    total_profit  = _parse_metric(output, "Total profit %",         default=-999.0)
    num_trades    = _parse_metric(output, "Total/Daily Avg Trades", default=0.0)
    sortino       = _parse_metric(output, "Sortino",                default=0.0)
    max_drawdown  = _parse_metric(output, "Max Drawdown",           default=100.0)

    # 5. Score: hard constraints
    if num_trades < MIN_TRADES:
        score = 0.0
        reason = f"мало сделок ({num_trades:.0f}<{MIN_TRADES})"
    elif profit_factor < MIN_PROFIT_FACTOR:
        score = 0.0
        reason = f"PF={profit_factor:.2f}<{MIN_PROFIT_FACTOR}"
    else:
        score  = total_profit
        reason = "OK"

    # Логируем каждый trial
    marker = "★" if (score > 0 and _is_new_best(trial, score)) else " "
    print(
        f"{marker} #{trial.number:04d} | "
        f"mbr={mother_bar_atr_ratio:.1f} atr={atr_period:2d} frac={fractal_order:2d} "
        f"mult={supertrend_multiplier:.2f} wknd={allow_weekend_trading[0]} "
        f"→ PF={profit_factor:.2f} P={total_profit:+.2f}% "
        f"Sort={sortino:.2f} DD={max_drawdown:.1f}% "
        f"n={num_trades:.0f} | {reason} score={score:.2f}"
    )

    return score


_best_score: float = -1e9


def _is_new_best(trial: optuna.Trial, score: float) -> bool:
    """Проверяет новый ли это рекорд (для маркировки в логе)."""
    global _best_score
    if score > _best_score:
        _best_score = score
        return True
    return False


def _log_best(study: optuna.Study, trial: optuna.Trial) -> None:
    """Колбэк — подробный лог при новом рекорде."""
    try:
        if study.best_trial.number == trial.number and study.best_value > 0:
            p = study.best_params
            print(
                f"\n{'='*70}\n"
                f"★  НОВЫЙ РЕКОРД  Trial #{trial.number} | score={study.best_value:.2f}%\n"
                f"   mother_bar_atr_ratio  = {p.get('mother_bar_atr_ratio')}\n"
                f"   atr_period            = {p.get('atr_period')}\n"
                f"   fractal_order         = {p.get('fractal_order')}\n"
                f"   supertrend_multiplier = {p.get('supertrend_multiplier')}\n"
                f"   allow_weekend_trading = {p.get('allow_weekend_trading')}\n"
                f"{'='*70}\n"
            )
    except ValueError:
        pass  # нет завершённых trials ещё


# ── Dashboard ─────────────────────────────────────────────────────────────────

def ensure_dashboard() -> None:
    """Запускает optuna-dashboard если ещё не запущен."""
    import shutil

    check = subprocess.run(["ss", "-tlnp"], capture_output=True, text=True)
    if "8095" in check.stdout:
        print("  Дашборд уже запущен → http://77.73.232.19:8095/")
        return

    dashboard_bin = (
        shutil.which("optuna-dashboard")
        or "/home/dev/.local/bin/optuna-dashboard"
    )
    log_file = ROOT / "analytics" / "optuna_dashboard.log"

    with open(log_file, "a") as lf:
        subprocess.Popen(
            [dashboard_bin, f"sqlite:///{DB_PATH}", "--host", "0.0.0.0", "--port", "8095"],
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    time.sleep(2)
    print(f"  Дашборд запущен → http://77.73.232.19:8095/")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("  InsideBarStrategy v1.2.7 — Optuna оптимизация")
    print("=" * 70)

    ensure_dashboard()

    storage = f"sqlite:///{DB_PATH}"
    sampler = TPESampler(seed=42, n_startup_trials=25)  # 25 случайных, потом TPE

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=storage,
        direction="maximize",
        sampler=sampler,
        load_if_exists=True,  # продолжаем прерванный прогон
    )

    already_done = len(study.trials)
    print(f"\n  Study:      {STUDY_NAME}")
    print(f"  DB:         {DB_PATH}")
    print(f"  Пары:       {len(PAIRS)} (все 31)")
    print(f"  Период:     {TIMERANGE}")
    print(f"  Метрика:    Total profit % (если PF >= {MIN_PROFIT_FACTOR} и trades >= {MIN_TRADES})")
    print(f"  Параметры:  mother_bar_atr_ratio, atr_period, fractal_order, supertrend_multiplier, allow_weekend_trading")
    print(f"  Готово:     {already_done} trials  (минимум 250 рекомендуется)")
    print(f"  Стоп:       Ctrl+C в любой момент — прогресс сохранён в SQLite\n")
    print("-" * 70)
    print("  # trial | mbr  atr frac mult wknd → PF   Profit   Sort  DD  n | score")
    print("-" * 70)

    try:
        study.optimize(
            run_backtest,
            n_trials=None,     # без лимита — пользователь останавливает Ctrl+C
            n_jobs=1,          # Docker не любит параллельный запуск
            show_progress_bar=False,
            callbacks=[_log_best],
            gc_after_trial=True,
        )
    except KeyboardInterrupt:
        print("\n\nОстановлено пользователем.")

    # Итоговый отчёт
    completed = [t for t in study.trials if t.state.name == "COMPLETE" and t.value > 0]
    print(f"\n{'='*70}")
    print(f"ЗАВЕРШЕНО: {len(study.trials)} trials, прибыльных: {len(completed)}")

    if completed:
        best = study.best_trial
        print(f"\nЛУЧШИЙ РЕЗУЛЬТАТ: Trial #{best.number}  score={study.best_value:.2f}%")
        print("ПАРАМЕТРЫ:")
        for k, v in best.params.items():
            print(f"  {k:30s} = {v}")
        print(f"\nСмотри дашборд: http://77.73.232.19:8095/")
    else:
        print("Прибыльных trials не найдено. Попробуй больше итераций.")


if __name__ == "__main__":
    main()
