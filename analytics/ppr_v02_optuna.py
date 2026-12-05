"""
Optuna оптимизация PPRStrategy_v02_1h  (TEST_MODE=3: SMA + Фрактал)
=====================================================================
Параметры поиска:
  rr_ratio      : 1.5 – 4.0, шаг 0.5    (6 значений)
  fractal_order : 3  – 24,   шаг 1       (22 значения)
  sma_period    : 24 – 200,  шаг 4       (45 значений)

Целевая функция : максимальный Total profit %
Ограничения     : trades >= MIN_TRADES, drawdown < MAX_DRAWDOWN
Фиксировано     : fractal_zone = 1.0 × ATR, TEST_MODE = 3

Запуск:
  python3 -u analytics/ppr_v02_optuna.py              # бесконечно (Ctrl+C)
  python3 -u analytics/ppr_v02_optuna.py --best       # показать лучший
  python3 -u analytics/ppr_v02_optuna.py --trials 200 # ограничить кол-во

Dashboard:
  http://77.73.232.19:8095/dashboard/  (общий, уже запущен)

База данных: analytics/ppr_v01_optuna.db  (общая с v01)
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
STRATEGY_SRC = USER_DATA / "strategies/PPRStrategy_v02_1h.py"
TMP_STRATEGY = USER_DATA / "strategies/_ppr_v02_trial_tmp.py"
TRIAL_CLASS  = "PPRv02Trial"

TIMERANGE = "20250101-20260101"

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

MIN_TRADES   = 30       # меньше — пропускаем (комбо-фильтры сокращают сделки)
MAX_DRAWDOWN = 15.0     # % максимальной просадки

DB_PATH    = ROOT / "analytics/ppr_v01_optuna.db"   # тот же DB — виден в дашборде :8095
STUDY_NAME = "ppr_v02_1h_sma_fractal"


# ── Objective ──────────────────────────────────────────────────────────────────

def objective(trial: optuna.Trial) -> float:
    rr_ratio      = trial.suggest_float("rr_ratio",      1.5, 4.0, step=0.5)
    fractal_order = trial.suggest_int  ("fractal_order", 3, 24)
    sma_period    = trial.suggest_int  ("sma_period",    24, 200, step=4)

    # warmup: достаточно для SMA(200) и fractal window(49)
    warmup = max(sma_period, fractal_order * 2 + 1) + 50

    # ── Патчим исходник стратегии ─────────────────────────────────────────────
    src = STRATEGY_SRC.read_text()

    # 1. Принудительно TEST_MODE = 3
    src = re.sub(
        r'TEST_MODE: int = \d+',
        'TEST_MODE: int = 3',
        src,
    )

    # 2. rr_ratio default
    src = re.sub(
        r'rr_ratio\s*=\s*DecimalParameter\([^)]+\)',
        f'rr_ratio = DecimalParameter(1.5, 4.0, default={rr_ratio:.1f}, decimals=1, space="sell")',
        src,
    )

    # 3. SMA период (заменяем все вхождения ta.SMA с timeperiod=N)
    src = re.sub(
        r'ta\.SMA\(dataframe\["close"\],\s*timeperiod=\d+\)',
        f'ta.SMA(dataframe["close"], timeperiod={sma_period})',
        src,
    )

    # 4. Fractal order (window = N * 2 + 1 в обоих блоках MODE 2 и MODE 3)
    src = re.sub(
        r'window = \d+ \* 2 \+ 1[^\n]*',
        f'window = {fractal_order} * 2 + 1',
        src,
    )

    # 5. startup_candle_count под максимальный индикатор
    src = re.sub(
        r'startup_candle_count = \d+',
        f'startup_candle_count = {warmup}',
        src,
    )

    # 6. Переименовываем класс
    src = src.replace("class PPRStrategy_v02_1h(", f"class {TRIAL_CLASS}(")
    TMP_STRATEGY.write_text(src)

    # ── Запускаем бэктест ─────────────────────────────────────────────────────
    cmd = [
        "docker", "compose", "run", "--rm", "-T",
        "freqtrade",
        "backtesting",
        "--config",    "/freqtrade/user_data/config.json",
        "--strategy",  TRIAL_CLASS,
        "--timerange", TIMERANGE,
        "--pairs",     *PAIRS,
        "--export",    "none",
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

    # ── Парсим метрики ────────────────────────────────────────────────────────
    profit_factor = _parse_metric(output, "Profit factor",          default=0.0)
    winrate       = _parse_metric(output, "Win%",                   default=0.0)
    num_trades    = _parse_metric(output, "Total/Daily Avg Trades", default=0.0)
    total_profit  = _parse_metric(output, "Total profit %",         default=-999.0)
    sharpe        = _parse_metric(output, "Sharpe",                 default=-99.0)
    calmar        = _parse_metric(output, "Calmar",                 default=-99.0)
    drawdown      = _parse_drawdown_pct(output)
    long_profit   = _parse_long_short(output, "long")
    short_profit  = _parse_long_short(output, "short")

    tag = f"rr={rr_ratio:.1f} fo={fractal_order:2d} sma={sma_period:3d}"

    # Сохраняем в дашборд для анализа
    trial.set_user_attr("profit_factor",  round(profit_factor, 3))
    trial.set_user_attr("winrate_pct",    round(winrate, 1))
    trial.set_user_attr("num_trades",     int(num_trades))
    trial.set_user_attr("drawdown_pct",   round(drawdown, 2))
    trial.set_user_attr("sharpe",         round(sharpe, 3))
    trial.set_user_attr("calmar",         round(calmar, 3))
    trial.set_user_attr("long_profit",    round(long_profit, 2))
    trial.set_user_attr("short_profit",   round(short_profit, 2))

    if num_trades < MIN_TRADES:
        print(
            f"  Trial #{trial.number:4d} | {tag}"
            f" → trades={num_trades:.0f} (< {MIN_TRADES}, skip)"
        )
        return -999.0

    if drawdown > MAX_DRAWDOWN:
        print(
            f"  Trial #{trial.number:4d} | {tag}"
            f" → DD={drawdown:.1f}% (> {MAX_DRAWDOWN}%, skip)"
            f"  profit={total_profit:.2f}%"
        )
        return -999.0

    print(
        f"  Trial #{trial.number:4d} | {tag}"
        f" → profit={total_profit:+.2f}%  PF={profit_factor:.2f}"
        f"  WR={winrate:.1f}%  DD={drawdown:.1f}%"
        f"  trades={num_trades:.0f}  L={long_profit:+.2f}%  S={short_profit:+.2f}%"
    )
    return float(total_profit)


# ── Парсеры ────────────────────────────────────────────────────────────────────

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


def _parse_long_short(text: str, side: str) -> float:
    """Парсит 'Long / Short profit %' → конкретную сторону."""
    for line in text.splitlines():
        if "long / short profit %" in line.lower():
            # Формат: │ Long / Short profit %  │ -12.63% / 6.39% │
            m = re.findall(r"[-+]?\d+\.?\d*%", line)
            if len(m) >= 2:
                try:
                    long_val  = float(m[0].replace("%", ""))
                    short_val = float(m[1].replace("%", ""))
                    return long_val if side == "long" else short_val
                except ValueError:
                    pass
    return 0.0


# ── Callbacks ──────────────────────────────────────────────────────────────────

def _log_best(study: optuna.Study, trial: optuna.Trial) -> None:
    if study.best_trial.number == trial.number:
        p = study.best_params
        print(
            f"\n★ Новый рекорд! Trial #{trial.number}"
            f": profit={study.best_value:.2f}%"
            f"  rr={p['rr_ratio']:.1f}"
            f"  fo={p['fractal_order']}"
            f"  sma={p['sma_period']}\n"
        )


def show_best(study: optuna.Study) -> None:
    valid = [
        t for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None and t.value > -999
    ]
    if not valid:
        print("Нет валидных trials.")
        return
    best = max(valid, key=lambda t: t.value)
    print("\n" + "=" * 70)
    print(f"ЛУЧШИЙ РЕЗУЛЬТАТ  (из {len(valid)} валидных / {len(study.trials)} всего)")
    print(f"  Trial #{best.number}  →  Total profit: {best.value:.2f}%")
    print(f"  rr_ratio      = {best.params['rr_ratio']:.1f}")
    print(f"  fractal_order = {best.params['fractal_order']}")
    print(f"  sma_period    = {best.params['sma_period']}")
    print(f"  WR:           {best.user_attrs.get('winrate_pct', '?')}%")
    print(f"  PF:           {best.user_attrs.get('profit_factor', '?')}")
    print(f"  Drawdown:     {best.user_attrs.get('drawdown_pct', '?')}%")
    print(f"  Trades:       {best.user_attrs.get('num_trades', '?')}")
    print(f"  Long profit:  {best.user_attrs.get('long_profit', '?')}%")
    print(f"  Short profit: {best.user_attrs.get('short_profit', '?')}%")
    print("=" * 70)


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Optuna оптимизация PPRStrategy_v02_1h")
    parser.add_argument("--best",   action="store_true", help="Показать лучший результат и выйти")
    parser.add_argument("--trials", type=int, default=None, help="Кол-во trials (None = бесконечно)")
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
        show_best(study)
        return

    already = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    print(f"Study:      {STUDY_NAME}")
    print(f"DB:         {DB_PATH}")
    print(f"Период:     {TIMERANGE}")
    print(f"Пары:       {len(PAIRS)} инструментов")
    print(f"Параметры:  rr [1.5-4.0 step 0.5]  fo [3-24]  sma [24-200 step 4]")
    print(f"Цель:       max Total profit %   DD<{MAX_DRAWDOWN}%  trades>={MIN_TRADES}")
    print(f"Trials:     {already} уже выполнено  (Ctrl+C для остановки)")
    print(f"Dashboard:  http://77.73.232.19:8095/dashboard/")
    print("-" * 70)

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    try:
        study.optimize(
            objective,
            n_trials=args.trials,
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
