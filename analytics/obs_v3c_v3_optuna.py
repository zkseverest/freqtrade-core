"""
Optuna оптимизация OBS_v3C_v3 (Outside Bar Strategy)
=====================================================
Параметры оптимизации (14 штук):

  ПРОСТРАНСТВО "opt":
    rr_ratio                — reward/risk соотношение (1.5–2.5, step=0.1)
    fractal_order           — порядок окна уровней (3–42)
    min_body_ratio          — минимум тела / диапазон свечи (0.5–0.8, step=0.1)
    min_body_atr_mult       — минимум тела в единицах ATR (0.1–1.0, step=0.1)

  ПРОСТРАНСТВО "buy":
    fractal_zone_width      — ширина ATR-зоны уровня (0.2–1.5, step=0.1)
    sma_period              — период SMA-фильтра (6–24)
    enable_sma_filter       — включить SMA-фильтр (True/False)

  ПРОСТРАНСТВО "volume":
    enable_volume_spike_filter    — фильтр объёмного всплеска (True/False)
    volume_spike_threshold        — порог объёмного всплеска (0.8–3.0, step=0.1)
    enable_volume_compare_filter  — сравнивать с предыдущим объёмом (True/False)

  ПРОСТРАНСТВО "buy1":
    enable_close_position_filter  — ATR-фильтр позиции закрытия (True/False)
    close_position_atr_period     — период ATR для фильтра (5–42)
    close_min_atr_mult            — мин. дистанция close от low/high в ATR (0.0–1.5, step=0.1)
    close_max_atr_mult            — макс. дистанция close от low/high в ATR (0.5–3.0, step=0.1)

Метрика: Total profit % при условиях:
  - profit_factor >= 1.5  (hard constraint)
  - trades >= 50          (hard constraint)

Пары: 19 (те же что в config_obs_v3c_v2_bt_all.json)
Период IN-SAMPLE:  20250101-20260101
Study: obs_v3c_v3_profit

Запуск:
  python3 -u analytics/obs_v3c_v3_optuna.py

  # В tmux (рекомендуется):
  tmux new -s obs_optuna
  python3 -u analytics/obs_v3c_v3_optuna.py
  # Ctrl+B, D — отсоединиться
  # tmux attach -t obs_optuna — вернуться

Дашборд: http://77.73.232.19:8095/
"""

import json
import re
import subprocess
import time
from pathlib import Path

import optuna
from optuna.samplers import TPESampler

# Подавляем лишние логи Optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Пути ─────────────────────────────────────────────────────────────────────
ROOT           = Path("/home/dev/trade")
USER_DATA      = ROOT / "user_data"
DB_PATH        = ROOT / "analytics" / "orb_optuna.db"
STRATEGY_SRC   = USER_DATA / "strategies" / "OBS_v3C_v3.py"
TRIAL_STRATEGY = USER_DATA / "strategies" / "_obs_v3c_v3_trial_tmp.py"
TRIAL_CFG      = USER_DATA / "_obs_v3c_v3_trial_cfg.json"
CONFIG_BASE    = USER_DATA / "config_obs_v3c_v2_bt_all.json"
TRIAL_CLASS    = "OBSv3C_v3Trial"
STUDY_NAME     = "obs_v3c_v3_profit"

# ── Пары (19 штук) ────────────────────────────────────────────────────────────
PAIRS = [
    "BAND/USDT:USDT",   "1INCH/USDT:USDT",  "XLM/USDT:USDT",
    "AVAX/USDT:USDT",   "HBAR/USDT:USDT",   "ATOM/USDT:USDT",
    "EGLD/USDT:USDT",   "NEAR/USDT:USDT",   "BCH/USDT:USDT",
    "POL/USDT:USDT",    "BTC/USDT:USDT",    "ETH/USDT:USDT",
    "BNB/USDT:USDT",    "XRP/USDT:USDT",    "DOGE/USDT:USDT",
    "DOT/USDT:USDT",    "AAVE/USDT:USDT",   "SOL/USDT:USDT",
    "ADA/USDT:USDT",
]

# ── Параметры теста ───────────────────────────────────────────────────────────
TIMERANGE          = "20250101-20260101"   # in-sample (3 месяца — out-of-sample)
MAX_OPEN_TRADES    = len(PAIRS)            # 19
STAKE_AMOUNT       = 100
DRY_RUN_WALLET     = MAX_OPEN_TRADES * STAKE_AMOUNT  # 1900
MIN_TRADES         = 50                   # меньше — штраф 0.0
MIN_PROFIT_FACTOR  = 1.5                  # hard constraint


# ── Патч стратегии ────────────────────────────────────────────────────────────

def patch_strategy(params: dict) -> None:
    """
    Патчит default= значения в OBS_v3C_v3.py и сохраняет
    во временный файл _obs_v3c_v3_trial_tmp.py.
    Использует regex-замену чтобы не зависеть от форматирования исходника.
    """
    src = STRATEGY_SRC.read_text()
    patched = src

    # DecimalParameter — формат float
    decimal_params = [
        ("rr_ratio",              f"{params['rr_ratio']:.1f}"),
        ("fractal_zone_width",    f"{params['fractal_zone_width']:.2f}"),
        ("min_body_ratio",        f"{params['min_body_ratio']:.1f}"),
        ("volume_spike_threshold",f"{params['volume_spike_threshold']:.2f}"),
        ("close_min_atr_mult",    f"{params['close_min_atr_mult']:.1f}"),
        ("close_max_atr_mult",    f"{params['close_max_atr_mult']:.1f}"),
        ("min_body_atr_mult",     f"{params['min_body_atr_mult']:.1f}"),
    ]
    for name, value in decimal_params:
        pattern     = rf"({re.escape(name)}\s*=\s*DecimalParameter\([^)]*?default=)[\d.]+"
        replacement = rf"\g<1>{value}"
        patched = re.sub(pattern, replacement, patched)

    # IntParameter — формат int
    int_params = [
        ("fractal_order",            str(params['fractal_order'])),
        ("sma_period",               str(params['sma_period'])),
        ("close_position_atr_period",str(params['close_position_atr_period'])),
    ]
    for name, value in int_params:
        pattern     = rf"({re.escape(name)}\s*=\s*IntParameter\([^)]*?default=)\d+"
        replacement = rf"\g<1>{value}"
        patched = re.sub(pattern, replacement, patched)

    # BooleanParameter — заменяем default=True/False
    bool_params = [
        ("enable_sma_filter",           params['enable_sma_filter']),
        ("enable_volume_spike_filter",  params['enable_volume_spike_filter']),
        ("enable_volume_compare_filter",params['enable_volume_compare_filter']),
        ("enable_close_position_filter",params['enable_close_position_filter']),
    ]
    for name, value in bool_params:
        bool_str    = "True" if value else "False"
        pattern     = rf"({re.escape(name)}\s*=\s*BooleanParameter\(default=)(True|False)"
        replacement = rf"\g<1>{bool_str}"
        patched = re.sub(pattern, replacement, patched)

    # Переименовываем класс чтобы избежать конфликтов
    patched = patched.replace("class OBS_v3C_v3(", f"class {TRIAL_CLASS}(")

    TRIAL_STRATEGY.write_text(patched)


def build_config() -> None:
    """Создаёт временный конфиг для trial-бэктеста."""
    with open(CONFIG_BASE) as f:
        cfg = json.load(f)

    cfg["exchange"]["pair_whitelist"] = PAIRS
    cfg["max_open_trades"]            = MAX_OPEN_TRADES
    cfg["stake_amount"]               = STAKE_AMOUNT
    cfg["dry_run_wallet"]             = DRY_RUN_WALLET
    cfg["stoploss"]                   = -0.10
    cfg["use_custom_stoploss"]        = True

    TRIAL_CFG.write_text(json.dumps(cfg, indent=2))


# ── Парсинг метрик ─────────────────────────────────────────────────────────────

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


# ── Objective ──────────────────────────────────────────────────────────────────

def run_backtest(trial: optuna.Trial) -> float:
    """
    Один trial Optuna:
      1. Предлагаем 14 параметров
      2. Патчим стратегию + пишем конфиг
      3. Запускаем backtest через Docker
      4. Парсим метрики
      5. Score = total_profit_pct если PF >= 1.5 и trades >= 50, иначе 0.0
    """
    # ── 1. Параметры trial ─────────────────────────────────────────────────
    params = {
        # Пространство "opt"
        "rr_ratio":         trial.suggest_float("rr_ratio", 1.5, 2.5, step=0.1),
        "fractal_order":    trial.suggest_int("fractal_order", 3, 42),
        "min_body_ratio":   trial.suggest_float("min_body_ratio", 0.5, 0.8, step=0.1),
        "min_body_atr_mult":trial.suggest_float("min_body_atr_mult", 0.1, 1.0, step=0.1),
        # Пространство "buy"
        "fractal_zone_width": trial.suggest_float("fractal_zone_width", 0.2, 1.5, step=0.1),
        "sma_period":         trial.suggest_int("sma_period", 6, 24),
        "enable_sma_filter":  trial.suggest_categorical("enable_sma_filter", [True, False]),
        # Пространство "volume"
        "enable_volume_spike_filter":   trial.suggest_categorical("enable_volume_spike_filter", [True, False]),
        "volume_spike_threshold":       trial.suggest_float("volume_spike_threshold", 0.8, 3.0, step=0.1),
        "enable_volume_compare_filter": trial.suggest_categorical("enable_volume_compare_filter", [True, False]),
        # Пространство "buy1"
        "enable_close_position_filter": trial.suggest_categorical("enable_close_position_filter", [True, False]),
        "close_position_atr_period":    trial.suggest_int("close_position_atr_period", 5, 42),
        "close_min_atr_mult":           trial.suggest_float("close_min_atr_mult", 0.0, 1.5, step=0.1),
        "close_max_atr_mult":           trial.suggest_float("close_max_atr_mult", 0.5, 3.0, step=0.1),
    }

    # Constraint: max >= min (иначе пустой фильтр — штраф без запуска бэктеста)
    if params["close_max_atr_mult"] <= params["close_min_atr_mult"]:
        return 0.0

    # ── 2. Патч + конфиг ──────────────────────────────────────────────────
    patch_strategy(params)
    build_config()

    # ── 3. Бэктест ────────────────────────────────────────────────────────
    try:
        result = subprocess.run(
            [
                "docker", "compose",
                "-f", str(ROOT / "docker-compose.yml"),
                "run", "--rm", "freqtrade",
                "backtesting",
                "--config",   f"/freqtrade/user_data/_obs_v3c_v3_trial_cfg.json",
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

    # ── 4. Метрики ────────────────────────────────────────────────────────
    profit_factor = _parse_metric(output, "Profit factor",          default=0.0)
    total_profit  = _parse_metric(output, "Total profit %",         default=-999.0)
    num_trades    = _parse_metric(output, "Total/Daily Avg Trades", default=0.0)
    sortino       = _parse_metric(output, "Sortino",                default=0.0)
    max_drawdown  = _parse_metric(output, "Max Drawdown account",   default=100.0)

    # ── 5. Score ──────────────────────────────────────────────────────────
    if num_trades < MIN_TRADES:
        score  = 0.0
        reason = f"мало сделок ({num_trades:.0f}<{MIN_TRADES})"
    elif profit_factor < MIN_PROFIT_FACTOR:
        score  = 0.0
        reason = f"PF={profit_factor:.2f} < {MIN_PROFIT_FACTOR}"
    else:
        score  = total_profit
        reason = "OK"

    # Сохраняем вспомогательные метрики в атрибутах trial (видны в дашборде)
    trial.set_user_attr("profit_factor", round(profit_factor, 3))
    trial.set_user_attr("num_trades",    int(num_trades))
    trial.set_user_attr("sortino",       round(sortino, 2))
    trial.set_user_attr("max_drawdown",  round(max_drawdown, 2))

    marker = "★" if (score > 0 and _is_new_best(trial, score)) else " "
    print(
        f"{marker} #{trial.number:04d} | "
        f"rr={params['rr_ratio']:.1f} fo={params['fractal_order']:2d} "
        f"zw={params['fractal_zone_width']:.1f} mbr={params['min_body_ratio']:.1f} "
        f"mba={params['min_body_atr_mult']:.1f} "
        f"vsf={'Y' if params['enable_volume_spike_filter'] else 'N'} "
        f"vt={params['volume_spike_threshold']:.1f} "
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
    """Колбэк — подробный лог при новом рекорде."""
    try:
        if study.best_trial.number == trial.number and study.best_value > 0:
            p = study.best_params
            print(
                f"\n{'='*70}\n"
                f"★  НОВЫЙ РЕКОРД  Trial #{trial.number} | profit={study.best_value:.2f}%\n"
                f"   rr_ratio                  = {p.get('rr_ratio')}\n"
                f"   fractal_order             = {p.get('fractal_order')}\n"
                f"   fractal_zone_width        = {p.get('fractal_zone_width')}\n"
                f"   min_body_ratio            = {p.get('min_body_ratio')}\n"
                f"   min_body_atr_mult         = {p.get('min_body_atr_mult')}\n"
                f"   enable_sma_filter         = {p.get('enable_sma_filter')}\n"
                f"   sma_period                = {p.get('sma_period')}\n"
                f"   enable_volume_spike_filter= {p.get('enable_volume_spike_filter')}\n"
                f"   volume_spike_threshold    = {p.get('volume_spike_threshold')}\n"
                f"   enable_volume_compare_filter={p.get('enable_volume_compare_filter')}\n"
                f"   enable_close_position_filter={p.get('enable_close_position_filter')}\n"
                f"   close_position_atr_period = {p.get('close_position_atr_period')}\n"
                f"   close_min_atr_mult        = {p.get('close_min_atr_mult')}\n"
                f"   close_max_atr_mult        = {p.get('close_max_atr_mult')}\n"
                f"{'='*70}\n"
            )
    except ValueError:
        pass


# ── Dashboard ──────────────────────────────────────────────────────────────────

def ensure_dashboard() -> None:
    """Запускает optuna-dashboard если ещё не запущен на порту 8095."""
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


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("  OBS_v3C_v3 — Optuna оптимизация (14 параметров)")
    print("=" * 70)

    ensure_dashboard()

    storage = f"sqlite:///{DB_PATH}"
    # TPE: 30 случайных trials для разведки, потом умный поиск
    sampler = TPESampler(seed=42, n_startup_trials=30)

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=storage,
        direction="maximize",
        sampler=sampler,
        load_if_exists=True,  # продолжаем прерванный прогон
    )

    already_done = len(study.trials)
    print(f"\n  Study:       {STUDY_NAME}")
    print(f"  DB:          {DB_PATH}")
    print(f"  Пары:        {len(PAIRS)}")
    print(f"  Период:      {TIMERANGE}  (out-of-sample: 20260101-20260401)")
    print(f"  Метрика:     Total profit % | hard: PF >= {MIN_PROFIT_FACTOR}, trades >= {MIN_TRADES}")
    print(f"  Параметры:   14 (rr_ratio, fractal_order, fractal_zone_width, min_body_ratio,")
    print(f"               min_body_atr_mult, enable_sma_filter, sma_period,")
    print(f"               enable_volume_spike_filter, volume_spike_threshold,")
    print(f"               enable_volume_compare_filter, enable_close_position_filter,")
    print(f"               close_position_atr_period, close_min_atr_mult, close_max_atr_mult)")
    print(f"  Готово:      {already_done} trials  (рекомендуется ≥ 300)")
    print(f"  Стоп:        Ctrl+C — прогресс сохранён в SQLite\n")
    print("-" * 70)

    try:
        study.optimize(
            run_backtest,
            n_trials=None,       # без лимита — останавливаем Ctrl+C
            n_jobs=1,            # Docker не любит параллельные запуски
            show_progress_bar=False,
            callbacks=[_log_best],
            gc_after_trial=True,
        )
    except KeyboardInterrupt:
        print("\n\nОстановлено пользователем.")

    # ── Итоговый отчёт ────────────────────────────────────────────────────
    completed = [t for t in study.trials if t.state.name == "COMPLETE" and t.value and t.value > 0]
    print(f"\n{'='*70}")
    print(f"ЗАВЕРШЕНО: {len(study.trials)} trials, прибыльных (score>0): {len(completed)}")

    if completed:
        best = study.best_trial
        print(f"\nЛУЧШИЙ: Trial #{best.number}  profit={study.best_value:.2f}%")
        print(f"  PF={best.user_attrs.get('profit_factor', '?')}  "
              f"trades={best.user_attrs.get('num_trades', '?')}  "
              f"sortino={best.user_attrs.get('sortino', '?')}  "
              f"DD={best.user_attrs.get('max_drawdown', '?')}%")
        print("\nПАРАМЕТРЫ:")
        for k, v in best.params.items():
            print(f"  {k:35s} = {v}")
        print(f"\nДашборд: http://77.73.232.19:8095/")
        print(f"Следующий шаг: out-of-sample бэктест 20260101-20260401")
    else:
        print("Прибыльных trials нет. Попробуй ≥ 300 итераций.")


if __name__ == "__main__":
    main()
