"""
Optuna оптимизация параметров ORBStrategy на LTC/USDT:USDT (1m)
================================================================
Что оптимизируем:
  - RANGE_MINUTES   : размер Opening Range (3–10 минут)
  - REWARD          : соотношение TP к диапазону (1.0–4.0)
  - ENTRY_OFFSET    : отступ от границы диапазона (0–0.5%)
  - RANGE_MIN       : минимальный размер диапазона в % (0.1–1.0)
  - session_end_h   : час принудительного выхода ET (14–16)

Запуск:
  python analytics/orb_optuna.py

База данных:
  analytics/orb_optuna.db  — хранит все trials
"""

import json
import subprocess
import sys
import tempfile
import re
from pathlib import Path

import optuna
from optuna.samplers import TPESampler

# ── Пути ────────────────────────────────────────────────────────────────────
ROOT         = Path("/home/dev/trade")
USER_DATA    = ROOT / "user_data"
CONFIG_BASE  = USER_DATA / "config.json"
DB_PATH      = ROOT / "analytics" / "orb_optuna.db"
STUDY_NAME   = "orb_ltc_1m"

# ── Параметры теста ──────────────────────────────────────────────────────────
PAIR      = "LTC/USDT:USDT"
TIMERANGE = "20260111-20260309"   # данные Binance: только 60 дней 1m


def build_trial_config(trial: optuna.Trial) -> dict:
    """Строим конфиг freqtrade с параметрами из trial."""
    with open(CONFIG_BASE) as f:
        cfg = json.load(f)

    cfg["exchange"]["pair_whitelist"] = [PAIR]
    cfg["max_open_trades"]            = 1
    cfg["stake_amount"]               = 1000
    cfg["dry_run_wallet"]             = 10000

    return cfg


def run_backtest(trial: optuna.Trial) -> float:
    """
    Запускает freqtrade backtest с параметрами trial через Docker
    и возвращает profit_factor как целевую метрику.

    Параметры передаются через переменные стратегии (--strategy-path + overrides).
    """
    reward        = trial.suggest_float("REWARD",       1.0, 4.0, step=0.25)
    range_minutes = trial.suggest_int  ("RANGE_MINUTES", 3, 10)
    entry_offset  = trial.suggest_float("ENTRY_OFFSET",  0.0, 0.005, step=0.001)
    range_min     = trial.suggest_float("RANGE_MIN",     0.1, 1.5, step=0.1)
    session_end_h = trial.suggest_int  ("SESSION_END_H", 13, 16)

    # Временный конфиг для этого trial
    cfg = build_trial_config(trial)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", dir="/tmp", delete=False, prefix="orb_trial_"
    ) as f:
        json.dump(cfg, f)
        tmp_config = f.name

    # Временная стратегия с подставленными параметрами
    strategy_src = (ROOT / "user_data/strategies/ORBStrategy.py").read_text()

    # Патчим параметры в исходнике (простой text replace)
    patches = {
        r"RANGE_MINUTES: int\s*=\s*[\d.]+":  f"RANGE_MINUTES: int      = {range_minutes}",
        r"REWARD: float\s*=\s*[\d.]+":       f"REWARD: float       = {reward}",
        r"ENTRY_OFFSET: float\s*=\s*[\d.]+": f"ENTRY_OFFSET: float = {entry_offset}",
        r"RANGE_MIN: float\s*=\s*[\d.]+":    f"RANGE_MIN: float = {range_min}",
        r"SESSION_END_H: int\s*=\s*\d+":     f"SESSION_END_H: int  = {session_end_h}",
    }

    patched = strategy_src
    for pattern, replacement in patches.items():
        patched = re.sub(pattern, replacement, patched)

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", dir="/tmp", delete=False, prefix="ORBTrial_"
    ) as f:
        f.write(patched)
        tmp_strategy = f.name

    strategy_name = Path(tmp_strategy).stem  # имя без .py

    cmd = [
        "docker", "compose",
        "-f", str(ROOT / "docker-compose.yml"),
        "run", "--rm", "freqtrade",
        "backtesting",
        "--config",   f"/freqtrade/user_data/{Path(tmp_config).name}",
        "--strategy", strategy_name,
        "--strategy-path", "/tmp",
        "--timerange", TIMERANGE,
        "--pairs",    PAIR,
        "--export",   "none",
        "--logfile",  "/dev/null",
    ]

    # Docker монтирует /tmp хоста внутрь? Нет — используем user_data как staging
    # Проще: запускаем backtest напрямую через freqtrade Python API
    return _run_backtest_direct(
        reward, range_minutes, entry_offset, range_min, session_end_h
    )


def _run_backtest_direct(
    reward: float,
    range_minutes: int,
    entry_offset: float,
    range_min: float,
    session_end_h: int,
) -> float:
    """
    Прямой бэктест через freqtrade CLI с параметрами через --strategy-path.
    Возвращает profit_factor (целевую метрику).
    """
    import os
    import json as _json

    # 1. Патчим стратегию во временный файл внутри user_data/strategies/
    strategy_src = (ROOT / "user_data/strategies/ORBStrategy.py").read_text()

    patches = {
        r"RANGE_MINUTES: int\s*=\s*[\d.]+":  f"RANGE_MINUTES: int      = {range_minutes}",
        r"REWARD: float\s*=\s*[\d.]+":       f"REWARD: float       = {reward}",
        r"ENTRY_OFFSET: float\s*=\s*[\d.]+": f"ENTRY_OFFSET: float = {entry_offset}",
        r"RANGE_MIN: float\s*=\s*[\d.]+":    f"RANGE_MIN: float = {range_min}",
        r"SESSION_END_H: int\s*=\s*\d+":     f"SESSION_END_H: int  = {session_end_h}",
    }

    patched = strategy_src
    for pattern, replacement in patches.items():
        patched = re.sub(pattern, replacement, patched)

    # Меняем имя класса чтобы не конфликтовал с оригиналом
    trial_class = "ORBTrialStrategy"
    patched = patched.replace("class ORBStrategy(", f"class {trial_class}(")

    trial_strategy_path = ROOT / "user_data/strategies/_orb_trial_tmp.py"
    trial_strategy_path.write_text(patched)

    # 2. Временный конфиг
    with open(CONFIG_BASE) as f:
        cfg = _json.load(f)
    cfg["exchange"]["pair_whitelist"] = [PAIR]
    cfg["max_open_trades"]            = 1
    cfg["stake_amount"]               = 1000
    cfg["dry_run_wallet"]             = 10000

    tmp_cfg_path = ROOT / "user_data/_orb_trial_cfg.json"
    tmp_cfg_path.write_text(_json.dumps(cfg, indent=2))

    # 3. Запуск через docker compose
    result = subprocess.run(
        [
            "docker", "compose",
            "-f", str(ROOT / "docker-compose.yml"),
            "run", "--rm", "freqtrade",
            "backtesting",
            "--config",   "/freqtrade/user_data/_orb_trial_cfg.json",
            "--strategy", trial_class,
            "--timerange", TIMERANGE,
            "--export",   "none",
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        timeout=300,
    )

    output = result.stdout + result.stderr

    # 4. Парсим метрики из вывода
    profit_factor = _parse_metric(output, "Profit factor", default=0.0)
    winrate       = _parse_metric(output, "Win  %",        default=0.0)
    total_profit  = _parse_metric(output, "Total profit %", default=-999.0)
    num_trades    = _parse_metric(output, "Total/Daily Avg Trades", default=0.0)

    # Штраф за мало сделок (< 10 нет смысла)
    if num_trades < 10:
        return 0.0

    # Целевая метрика: profit_factor × (winrate / 100)
    # Акцент на качество + частоту
    score = profit_factor * (winrate / 100.0) if winrate > 0 else profit_factor

    print(
        f"  Trial | R={reward:.2f} RM={range_minutes} EO={entry_offset:.3f} "
        f"MIN={range_min:.1f} SE={session_end_h} "
        f"→ PF={profit_factor:.3f} WR={winrate:.1f}% trades={num_trades:.0f} "
        f"score={score:.4f}"
    )

    return score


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


def main() -> None:
    # Создаём папку analytics если нет
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    storage = f"sqlite:///{DB_PATH}"

    sampler = TPESampler(seed=42)

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=storage,
        direction="maximize",
        sampler=sampler,
        load_if_exists=True,   # продолжаем если уже есть
    )

    print(f"Study: {STUDY_NAME}")
    print(f"DB:    {DB_PATH}")
    print(f"Пара:  {PAIR}  |  Период: {TIMERANGE}")
    print(f"Уже выполнено trials: {len(study.trials)}")
    print("-" * 70)

    study.optimize(
        run_backtest,
        n_trials=50,          # 50 итераций — можно увеличить
        n_jobs=1,             # 1 job = последовательно (Docker не любит параллель)
        show_progress_bar=True,
        callbacks=[_log_best],
    )

    print("\n" + "=" * 70)
    print("ЛУЧШИЕ ПАРАМЕТРЫ:")
    print(f"  Score: {study.best_value:.4f}")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")


def _log_best(study: optuna.Study, trial: optuna.Trial) -> None:
    """Логируем каждый новый рекорд."""
    if study.best_trial.number == trial.number:
        print(f"\n★ Новый рекорд! Trial #{trial.number}: {study.best_value:.4f}")


if __name__ == "__main__":
    main()
