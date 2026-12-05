"""
Генератор конфигов паритет-проверки F3 (журнал MACross_StackVsPair_SL_Research.md §3.6).

Задача: стенд `_macross_stack_stand.py` обязан воспроизводить FreqAI по порядку величины.
Для двух первых пар списка §3.1 (XLM, XRP) собираются конфиги ОБЩЕГО КАРКАСА §3.2 —
крест EMA 10/50, SL 1.5 / TP 3.0 ATR14, H = 24, издержки 0.12 %, окно 365 д, ретрейн 7 д,
одна стоп-голова (`weights` 14) с гейтом `slveto` при `pred_quantile 0.8`, профиль v0.
⚠️ Пар-специфичные кресты волны mp2 здесь НЕ используются (§6): каркас общий для всех пар.

Гейт §3.6: N сделок ±25 %, знак PnL, WR ±7 п.п. против ветви P стенда (q80, сид 42).

Запуск:  python3 analytics/runs/_gen_stkpar.py
Выход:   user-data-ai/configs/pairs/stkpar/stkpar_<pair>_q80.json + run_queue_stkpar.tsv
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT: Path = Path("/home/dev/trade/user-data-ai")
BASE_CFG: Path = ROOT / "configs" / "macross2" / "p8_cw_c_l10_q30.json"
OUT_DIR: Path = ROOT / "configs" / "pairs" / "stkpar"
QUEUE: Path = Path("/home/dev/trade/analytics/runs/run_queue_stkpar.tsv")

PAIRS: list[str] = ["XLM", "XRP"]        # первые две пары §3.1 с полной историей
QUANTILE: int = 80                        # §3.6: `pred_quantile` 0.8
MODEL: str = "XGBoostMultiMACross"


def main() -> None:
    """Собирает конфиги паритета и очередь для `orchestrator_pairs.sh`."""
    base: dict = json.loads(BASE_CFG.read_text())
    sl_cols: list[str] = base["freqai"]["macross_head_cols"]["&-sl"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for pair in PAIRS:
        name = f"stkpar_{pair.lower()}_q{QUANTILE}"
        cfg: dict = copy.deepcopy(base)
        cfg["bot_name"] = f"MACross-StackPar-{name}"
        cfg["exchange"]["pair_whitelist"] = [f"{pair}/USDT:USDT"]
        # каркас §3.2 — общий для всех пар ветки
        cfg["macross"] = {
            "kind": "ema", "short": 10, "long": 50,
            "sl_mult": 1.5, "tp_mult": 3.0, "max_bars": 24, "cost_frac": 0.0012,
            "pred_window": 50, "pred_min_events": 15,
            "gate": "slveto", "pred_quantile": QUANTILE / 100,
        }
        cfg["freqai"]["identifier"] = name
        cfg["freqai"]["train_period_days"] = 365
        cfg["freqai"]["backtest_period_days"] = 7
        cfg["freqai"]["macross_heads"] = ["sl"]
        cfg["freqai"]["macross_head_cols"] = {"&-sl": sl_cols}
        cfg["freqai"]["data_split_parameters"] = {"test_size": 0.15, "shuffle": False}
        (OUT_DIR / f"{name}.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
        lines.append(f"stkpar\t{name}\t-\t{MODEL}")
    QUEUE.write_text("\n".join(lines) + "\n")
    print(f"конфигов: {len(lines)} → {OUT_DIR}\nочередь: {QUEUE} ({len(lines) * 4} прогонов)")


if __name__ == "__main__":
    main()
