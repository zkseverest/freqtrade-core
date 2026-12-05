"""
Генератор per-группового ablation-набора конфигов для IchimokuFreqAI_4h_ETH.

По методологии ETH_Solo_Research.md: ПЕРЕД сборкой комбо-фичсета — прогнать КАЖДУЮ FL-группу
ПООДИНОЧКЕ на IS 2025 и OOS 2026 (train(2024)→test 2025 / train(2025)→test 2026), извлечь
val-IC (T1 &-trend_slope = "validation-ic", T2 &-vol_ratio = "validation-ic-t1") через
scripts/ic_battery_score.py и сравнить IS vs OOS (гейт: держит IC на обоих, знак не флипает).
Комбинировать группы в фичсет — только ПОСЛЕ этого скрина (не раньше).

Запуск: cd /home/dev/trade && python3 analytics/gen_ichimoku_ablation.py
"""
import json
import copy
from pathlib import Path

BASE = json.load(open("user-data-ai/configs/ichimoku/config_ichimoku_4h_eth_is.json"))
OUTDIR = Path("user-data-ai/configs/ichimoku_ablation")
OUTDIR.mkdir(exist_ok=True)

# 20 групп с prod fl_-модулем для ETH (без orderflow/orderflow_intrabar — нет feather-данных
# для ETH; без f0 — служебный инкумбент-бейзлайн, не входит в FL-реестр стратегии).
GROUPS = [
    "divergence", "ichimoku", "impulse", "levels", "macd_extended",
    "microstructure", "momentum", "multi_timeframe", "prediction_proxy", "regime",
    "returns", "sequence_patterns", "smart_money", "speed", "strategy_metrics",
    "swing_position", "time", "trend", "volatility", "volume",
]

# (label, timerange) — IS: train(2024)→test 2025; OOS: train(2025)→test 2026 (forward-only)
RUNS = [
    ("solo", "20250101-20260101"),
    ("oos26", "20260101-20260701"),
]


def make(group: str, timerange: str, ident: str) -> dict:
    c = copy.deepcopy(BASE)
    c["timerange"] = timerange
    c["bot_name"] = ident
    fa = c["freqai"]
    fa["identifier"] = ident
    fa["fl_groups"] = [group]
    fa["feature_keep"] = []  # все фичи группы, без обрезки (это и есть ablation)
    return c


def main() -> None:
    written = []
    for label, timerange in RUNS:
        for g in GROUPS:
            ident = f"ichimoku_A_{label}_{g}"
            cfg = make(g, timerange, ident)
            p = OUTDIR / f"{ident}.json"
            json.dump(cfg, open(p, "w"), indent=2, ensure_ascii=False)
            written.append(p.name)
    print(f"Сгенерировано {len(written)} конфигов в {OUTDIR} "
          f"({len(GROUPS)} групп × {len(RUNS)} периода)")


if __name__ == "__main__":
    main()
