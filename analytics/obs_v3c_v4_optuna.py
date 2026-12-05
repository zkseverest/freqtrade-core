"""
Optuna оптимизация OBS_v3C_v4 (Outside Bar Strategy)
=====================================================
Упрощённая версия после анализа важности параметров v3:
  - Удалены SMA и volume фильтры (вес 0.00–0.01)
  - rr_ratio зафиксирован = 2.0 (не оптимизируется)

Параметры оптимизации (7 штук):
  fractal_order                  — порядок окна уровней (3–42)
  fractal_zone_width             — ширина ATR-зоны (0.2–1.5, step=0.1)
  min_body_ratio                 — тело/диапазон свечи (0.1–0.9, step=0.1)
  enable_close_position_filter   — ATR-фильтр позиции закрытия (True/False)
  close_position_atr_period      — период ATR фильтра (5–42)
  close_min_atr_mult             — мин. дистанция close (0.0–1.5, step=0.1)
  close_max_atr_mult             — макс. дистанция close (0.5–3.0, step=0.1)

Метрика: Total profit % при PF >= 1.5 и trades >= 50

Запуск:
  tmux new -s obs4_optuna
  python3 -u analytics/obs_v3c_v4_optuna.py
  # Ctrl+B, D — отсоединиться

Дашборд: http://77.73.232.19:8095/  →  study: obs_v3c_v4_profit
"""

import json
import re
import subprocess
import time
from pathlib import Path

import optuna
from optuna.samplers import TPESampler

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Пути ─────────────────────────────────────────────────────────────────────
ROOT           = Path("/home/dev/trade")
USER_DATA      = ROOT / "user_data"
DB_PATH        = ROOT / "analytics" / "orb_optuna.db"
STRATEGY_SRC   = USER_DATA / "strategies" / "OBS_v3C_v4.py"
TRIAL_STRATEGY = USER_DATA / "strategies" / "_obs_v3c_v4_trial_tmp.py"
TRIAL_CFG      = USER_DATA / "_obs_v3c_v4_trial_cfg.json"
CONFIG_BASE    = USER_DATA / "config_obs_v3c_v2_bt_all.json"
TRIAL_CLASS    = "OBSv3C_v4Trial"
STUDY_NAME     = "obs_v3c_v4_profit"

PAIRS = [
    "BAND/USDT:USDT",   "1INCH/USDT:USDT",  "XLM/USDT:USDT",
    "AVAX/USDT:USDT",   "HBAR/USDT:USDT",   "ATOM/USDT:USDT",
    "EGLD/USDT:USDT",   "NEAR/USDT:USDT",   "BCH/USDT:USDT",
    "POL/USDT:USDT",    "BTC/USDT:USDT",    "ETH/USDT:USDT",
    "BNB/USDT:USDT",    "XRP/USDT:USDT",    "DOGE/USDT:USDT",
    "DOT/USDT:USDT",    "AAVE/USDT:USDT",   "SOL/USDT:USDT",
    "ADA/USDT:USDT",
]

TIMERANGE         = "20250101-20260101"
MAX_OPEN_TRADES   = len(PAIRS)            # 19
STAKE_AMOUNT      = 100
DRY_RUN_WALLET    = MAX_OPEN_TRADES * STAKE_AMOUNT  # 1900
MIN_TRADES        = 50
MIN_PROFIT_FACTOR = 1.5


# ── Патч стратегии ─────────────────────────────────────────────────────────────

def patch_strategy(params: dict) -> None:
    src = STRATEGY_SRC.read_text()
    patched = src

    # DecimalParameter
    for name, fmt in [
        ("fractal_zone_width",  f"{params['fractal_zone_width']:.1f}"),
        ("min_body_ratio",      f"{params['min_body_ratio']:.1f}"),
        ("close_min_atr_mult",  f"{params['close_min_atr_mult']:.1f}"),
        ("close_max_atr_mult",  f"{params['close_max_atr_mult']:.1f}"),
    ]:
        patched = re.sub(
            rf"({re.escape(name)}\s*=\s*DecimalParameter\([^)]*?default=)[\d.]+",
            rf"\g<1>{fmt}", patched
        )

    # IntParameter
    for name, val in [
        ("fractal_order",            str(params['fractal_order'])),
        ("close_position_atr_period",str(params['close_position_atr_period'])),
    ]:
        patched = re.sub(
            rf"({re.escape(name)}\s*=\s*IntParameter\([^)]*?default=)\d+",
            rf"\g<1>{val}", patched
        )

    # BooleanParameter
    bool_str = "True" if params['enable_close_position_filter'] else "False"
    patched = re.sub(
        r"(enable_close_position_filter\s*=\s*BooleanParameter\(default=)(True|False)",
        rf"\g<1>{bool_str}", patched
    )

    patched = patched.replace("class OBS_v3C_v4(", f"class {TRIAL_CLASS}(")
    TRIAL_STRATEGY.write_text(patched)


def build_config() -> None:
    with open(CONFIG_BASE) as f:
        cfg = json.load(f)
    cfg["exchange"]["pair_whitelist"] = PAIRS
    cfg["max_open_trades"]            = MAX_OPEN_TRADES
    cfg["stake_amount"]               = STAKE_AMOUNT
    cfg["dry_run_wallet"]             = DRY_RUN_WALLET
    cfg["stoploss"]                   = -0.10
    cfg["use_custom_stoploss"]        = True
    TRIAL_CFG.write_text(json.dumps(cfg, indent=2))


# ── Парсинг ───────────────────────────────────────────────────────────────────

def _parse(text: str, label: str, default: float = 0.0) -> float:
    for line in text.splitlines():
        if label.lower() in line.lower():
            nums = re.findall(r"[-+]?\d*\.?\d+", line)
            if nums:
                try:
                    return float(nums[0])
                except ValueError:
                    pass
    return default


# ── Objective ─────────────────────────────────────────────────────────────────

def run_backtest(trial: optuna.Trial) -> float:
    params = {
        "fractal_order":               trial.suggest_int("fractal_order", 3, 42),
        "fractal_zone_width":          trial.suggest_float("fractal_zone_width", 0.2, 1.5, step=0.1),
        "min_body_ratio":              trial.suggest_float("min_body_ratio", 0.1, 0.9, step=0.1),
        "enable_close_position_filter":trial.suggest_categorical("enable_close_position_filter", [True, False]),
        "close_position_atr_period":   trial.suggest_int("close_position_atr_period", 5, 42),
        "close_min_atr_mult":          trial.suggest_float("close_min_atr_mult", 0.0, 1.5, step=0.1),
        "close_max_atr_mult":          trial.suggest_float("close_max_atr_mult", 0.5, 3.0, step=0.1),
    }

    # max >= min иначе бессмысленный фильтр
    if params["close_max_atr_mult"] <= params["close_min_atr_mult"]:
        return 0.0

    patch_strategy(params)
    build_config()

    try:
        result = subprocess.run(
            [
                "docker", "compose",
                "-f", str(ROOT / "docker-compose.yml"),
                "run", "--rm", "freqtrade",
                "backtesting",
                "--config",   "/freqtrade/user_data/_obs_v3c_v4_trial_cfg.json",
                "--strategy", TRIAL_CLASS,
                "--timerange", TIMERANGE,
                "--export",   "none",
            ],
            capture_output=True, text=True,
            cwd=str(ROOT), timeout=400,
        )
    except subprocess.TimeoutExpired:
        print(f"  #{trial.number:04d} | TIMEOUT")
        return 0.0

    output = result.stdout + result.stderr

    profit_factor = _parse(output, "Profit factor",          0.0)
    total_profit  = _parse(output, "Total profit %",         -999.0)
    num_trades    = _parse(output, "Total/Daily Avg Trades", 0.0)
    sortino       = _parse(output, "Sortino",                0.0)
    max_drawdown  = _parse(output, "Max Drawdown account",   100.0)

    if num_trades < MIN_TRADES:
        score, reason = 0.0, f"мало сделок ({num_trades:.0f}<{MIN_TRADES})"
    elif profit_factor < MIN_PROFIT_FACTOR:
        score, reason = 0.0, f"PF={profit_factor:.2f}<{MIN_PROFIT_FACTOR}"
    else:
        score, reason = total_profit, "OK"

    trial.set_user_attr("profit_factor", round(profit_factor, 3))
    trial.set_user_attr("num_trades",    int(num_trades))
    trial.set_user_attr("sortino",       round(sortino, 2))
    trial.set_user_attr("max_drawdown",  round(max_drawdown, 2))

    marker = "★" if (score > 0 and _is_new_best(trial, score)) else " "
    print(
        f"{marker} #{trial.number:04d} | "
        f"fo={params['fractal_order']:2d} zw={params['fractal_zone_width']:.1f} "
        f"mbr={params['min_body_ratio']:.1f} "
        f"cpf={'Y' if params['enable_close_position_filter'] else 'N'} "
        f"cpa={params['close_position_atr_period']:2d} "
        f"cmn={params['close_min_atr_mult']:.1f} cmx={params['close_max_atr_mult']:.1f} "
        f"→ PF={profit_factor:.2f} P={total_profit:+.2f}% "
        f"Sort={sortino:.1f} DD={max_drawdown:.1f}% n={num_trades:.0f} | {reason}"
    )
    return score


_best_score: float = -1e9


def _is_new_best(trial: optuna.Trial, score: float) -> bool:
    global _best_score
    if score > _best_score:
        _best_score = score
        return True
    return False


def _log_best(study: optuna.Study, trial: optuna.Trial) -> None:
    try:
        if study.best_trial.number == trial.number and study.best_value > 0:
            p = study.best_params
            print(
                f"\n{'='*65}\n"
                f"★  НОВЫЙ РЕКОРД  Trial #{trial.number} | profit={study.best_value:.2f}%\n"
                f"   fractal_order                = {p.get('fractal_order')}\n"
                f"   fractal_zone_width           = {p.get('fractal_zone_width')}\n"
                f"   min_body_ratio               = {p.get('min_body_ratio')}\n"
                f"   enable_close_position_filter = {p.get('enable_close_position_filter')}\n"
                f"   close_position_atr_period    = {p.get('close_position_atr_period')}\n"
                f"   close_min_atr_mult           = {p.get('close_min_atr_mult')}\n"
                f"   close_max_atr_mult           = {p.get('close_max_atr_mult')}\n"
                f"{'='*65}\n"
            )
    except ValueError:
        pass


# ── Dashboard ──────────────────────────────────────────────────────────────────

def ensure_dashboard() -> None:
    import shutil
    check = subprocess.run(["ss", "-tlnp"], capture_output=True, text=True)
    if "8095" in check.stdout:
        print("  Дашборд уже запущен → http://77.73.232.19:8095/")
        return
    dashboard_bin = shutil.which("optuna-dashboard") or "/home/dev/.local/bin/optuna-dashboard"
    log_file = ROOT / "analytics" / "optuna_dashboard.log"
    with open(log_file, "a") as lf:
        subprocess.Popen(
            [dashboard_bin, f"sqlite:///{DB_PATH}", "--host", "0.0.0.0", "--port", "8095"],
            stdout=lf, stderr=subprocess.STDOUT,
        )
    time.sleep(2)
    print("  Дашборд запущен → http://77.73.232.19:8095/")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print("  OBS_v3C_v4 — Optuna оптимизация (7 параметров)")
    print("=" * 65)

    ensure_dashboard()

    sampler = TPESampler(seed=42, n_startup_trials=20)  # 20 случайных, потом TPE
    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=f"sqlite:///{DB_PATH}",
        direction="maximize",
        sampler=sampler,
        load_if_exists=True,
    )

    already = len(study.trials)
    print(f"\n  Study:    {STUDY_NAME}")
    print(f"  Пары:     {len(PAIRS)}  |  Период: {TIMERANGE}")
    print(f"  Метрика:  Total profit % | PF >= {MIN_PROFIT_FACTOR}, trades >= {MIN_TRADES}")
    print(f"  Params:   fractal_order, fractal_zone_width, min_body_ratio,")
    print(f"            enable_close_position_filter, close_position_atr_period,")
    print(f"            close_min_atr_mult, close_max_atr_mult")
    print(f"  RR_RATIO: 2.0 (фиксирован)")
    print(f"  Готово:   {already} trials  (рекомендуется ≥ 200)")
    print(f"  Стоп:     Ctrl+C\n")
    print("-" * 65)

    try:
        study.optimize(
            run_backtest,
            n_trials=None,
            n_jobs=1,
            show_progress_bar=False,
            callbacks=[_log_best],
            gc_after_trial=True,
        )
    except KeyboardInterrupt:
        print("\n\nОстановлено пользователем.")

    completed = [t for t in study.trials if t.state.name == "COMPLETE" and t.value and t.value > 0]
    print(f"\n{'='*65}")
    print(f"Итого: {len(study.trials)} trials, прибыльных: {len(completed)}")

    if completed:
        best = study.best_trial
        print(f"\nЛУЧШИЙ: Trial #{best.number}  profit={study.best_value:.2f}%")
        print(f"  PF={best.user_attrs.get('profit_factor')}  "
              f"trades={best.user_attrs.get('num_trades')}  "
              f"sortino={best.user_attrs.get('sortino')}  "
              f"DD={best.user_attrs.get('max_drawdown')}%")
        print("\nПАРАМЕТРЫ:")
        for k, v in best.params.items():
            print(f"  {k:35s} = {v}")
        print(f"\nДашборд: http://77.73.232.19:8095/  (study: {STUDY_NAME})")
        print(f"Out-of-sample: запусти бэктест на 20260101-20260401")
    else:
        print("Прибыльных trials нет. Попробуй ≥ 200 итераций.")


if __name__ == "__main__":
    main()
