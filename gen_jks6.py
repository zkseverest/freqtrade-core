"""Генерация матрицы конфигов jks6 (ТЗ 2026-09-04, журнал §7.8)."""
import json
import os

SRC = "/root/freqtrade-ai/configs/jks/ETH_15m.json"
DST = "/root/freqtrade-ai/configs/jks6"
os.makedirs(DST, exist_ok=True)

BASE = {"target_mode": "nearest_alive", "tp_rule": "frac_or_free", "tp_frac": 0.5,
        "trailing_pct": 0.0, "risk_min_pct": 1.5, "risk_max_pct": 5.0}
S15 = {"max_stop_pct": 1.5, "stop_mode": "level"}

VARIANTS = {
    "v0": {"max_stop_pct": 5.0, "stop_mode": "level"},
    "s15": dict(S15),
    "a10": {"stop_mode": "atr", "stop_atr_mult": 1.0, "max_stop_pct": 5.0},
    "a15": {"stop_mode": "atr", "stop_atr_mult": 1.5, "max_stop_pct": 5.0},
    "a20": {"stop_mode": "atr", "stop_atr_mult": 2.0, "max_stop_pct": 5.0},
    "a25": {"stop_mode": "atr", "stop_atr_mult": 2.5, "max_stop_pct": 5.0},
    "a30": {"stop_mode": "atr", "stop_atr_mult": 3.0, "max_stop_pct": 5.0},
    "s15_m15": {**S15, "trend_filter": "m15"},
    "s15_htf": {**S15, "trend_filter": "htf"},
    "s15_htf2": {**S15, "trend_filter": "htf2"},
    "s15_m15htf": {**S15, "trend_filter": "m15+htf"},
    "s15_atr": {**S15, "atr_max_rank": 0.67},
    "s15_all": {**S15, "trend_filter": "m15+htf", "atr_max_rank": 0.67},
    "s15_r15": {**S15, "exit_mode": "runner", "runner_trail_atr": 1.5},
    "s15_r25": {**S15, "exit_mode": "runner", "runner_trail_atr": 2.5},
    "s15_r40": {**S15, "exit_mode": "runner", "runner_trail_atr": 4.0},
    "s15_all_r25": {**S15, "trend_filter": "m15+htf", "atr_max_rank": 0.67,
                    "exit_mode": "runner", "runner_trail_atr": 2.5},
}

src = json.load(open(SRC))
n = 0
for thr in (1.0, 2.5):
    for name, extra in VARIANTS.items():
        c = json.loads(json.dumps(src))
        c["jks"] = {**BASE, "min_potential_pct": thr, **extra}
        json.dump(c, open(f"{DST}/{name}_thr{thr}.json", "w"), indent=1)
        n += 1
print("конфигов:", n)
