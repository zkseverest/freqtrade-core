"""
Серия бэктестов InsideBarStrategy v1.2.6 (Optuna best params)
для анализа рентабельности капитала.

Фиксировано:
  - Стратегия:   IBSv126TrialStrategy  (mbr=0.7, atr=12, frac=8)
  - 14 пар:      PF >= 1.5
  - stake_amount = 100 USDT (депозит на 1 позицию, leverage x10 → 1000 USDT позиция)
  - starting_balance = max_open_trades × 100  (ровно столько капитала сколько нужно)

Перебираем max_open_trades: 3, 4, 5, 6, 7, 8, 10, 12, 14
"""

import json
import re
import subprocess
from pathlib import Path

ROOT       = Path("/home/dev/trade")
USER_DATA  = ROOT / "user_data"
CFG_BASE   = USER_DATA / "_ibs_capital_series_cfg.json"
CFG_TMP    = USER_DATA / "_ibs_capital_tmp_cfg.json"
STRATEGY   = "IBSv126TrialStrategy"
TIMERANGE  = "20250101-20260101"

MAX_OPEN_TRADES_LIST = [3, 4, 5, 6, 7, 8, 10, 12, 14]


def build_cfg(max_open_trades: int) -> None:
    with open(CFG_BASE) as f:
        cfg = json.load(f)
    cfg["max_open_trades"] = max_open_trades
    cfg["dry_run_wallet"]  = max_open_trades * 100  # капитал = ровно под все слоты
    with open(CFG_TMP, "w") as f:
        json.dump(cfg, f, indent=2)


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


def run_backtest(max_open_trades: int) -> dict:
    build_cfg(max_open_trades)
    capital = max_open_trades * 100

    result = subprocess.run(
        [
            "docker", "compose", "-f", str(ROOT / "docker-compose.yml"),
            "run", "--rm", "freqtrade", "backtesting",
            "--config",   "/freqtrade/user_data/_ibs_capital_tmp_cfg.json",
            "--strategy", STRATEGY,
            "--timerange", TIMERANGE,
            "--export",   "none",
        ],
        capture_output=True, text=True, cwd=str(ROOT), timeout=300,
    )
    out = result.stdout + result.stderr

    profit_pct  = _parse(out, "Total profit %")
    profit_usdt = _parse(out, "Absolute profit")
    trades      = _parse(out, "Total/Daily Avg Trades")
    calmar      = _parse(out, "Calmar")
    sortino     = _parse(out, "Sortino")
    sharpe      = _parse(out, "Sharpe")
    maxdd_pct   = _parse(out, "Max Drawdown", default=0.0)

    # Trades per month
    trades_pm = trades / 12.0

    return {
        "max_open": max_open_trades,
        "capital":  capital,
        "profit_pct":  profit_pct,
        "profit_usdt": profit_usdt,
        "trades":      int(trades),
        "trades_pm":   trades_pm,
        "calmar":      calmar,
        "sortino":     sortino,
        "sharpe":      sharpe,
        "maxdd_pct":   maxdd_pct,
    }


def main():
    print("\n" + "=" * 80)
    print("  InsideBarStrategy v1.2.6 — Анализ рентабельности капитала")
    print("  14 пар PF>=1.5 | stake=100 USDT | leverage x10")
    print("=" * 80)
    print(f"\nЗапускаем {len(MAX_OPEN_TRADES_LIST)} бэктестов...\n")

    results = []
    for i, mot in enumerate(MAX_OPEN_TRADES_LIST, 1):
        print(f"  [{i}/{len(MAX_OPEN_TRADES_LIST)}] max_open_trades={mot:2d}  "
              f"капитал={mot*100} USDT  ...", end="", flush=True)
        try:
            r = run_backtest(mot)
            results.append(r)
            print(f"  Profit={r['profit_pct']:+.1f}%  Calmar={r['calmar']:.1f}  "
                  f"DD={r['maxdd_pct']:.1f}%  n={r['trades']}")
        except subprocess.TimeoutExpired:
            print("  TIMEOUT")
        except Exception as e:
            print(f"  ОШИБКА: {e}")

    # Итоговая таблица
    print("\n" + "=" * 95)
    print(f"{'MOT':>4} | {'Капитал':>8} | {'Profit%':>8} | {'Profit USDT':>11} | "
          f"{'Calmar':>7} | {'Sortino':>8} | {'MaxDD%':>7} | {'n/мес':>6} | {'n total':>8}")
    print("-" * 95)

    best_calmar = max(results, key=lambda x: x["calmar"]) if results else None
    best_profit = max(results, key=lambda x: x["profit_pct"]) if results else None

    for r in results:
        calmar_mark = " ★C" if r == best_calmar else "   "
        profit_mark = " ★P" if r == best_profit else "   "
        print(
            f"{r['max_open']:>4} | {r['capital']:>7}$ | {r['profit_pct']:>7.2f}% | "
            f"{r['profit_usdt']:>+10.0f}  | "
            f"{r['calmar']:>7.2f} | {r['sortino']:>8.2f} | {r['maxdd_pct']:>6.1f}% | "
            f"{r['trades_pm']:>5.1f} | {r['trades']:>7}{calmar_mark}{profit_mark}"
        )

    print("=" * 95)
    if best_calmar:
        print(f"\n★C Лучший Calmar:   max_open={best_calmar['max_open']}  "
              f"капитал={best_calmar['capital']} USDT  "
              f"profit={best_calmar['profit_pct']:.1f}%")
    if best_profit:
        print(f"★P Лучший Profit%:  max_open={best_profit['max_open']}  "
              f"капитал={best_profit['capital']} USDT  "
              f"profit={best_profit['profit_pct']:.1f}%")

    # Сохранить результаты в JSON для MD
    out_path = ROOT / "analytics" / "ibs_capital_series_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nРезультаты сохранены: {out_path}")


if __name__ == "__main__":
    main()
