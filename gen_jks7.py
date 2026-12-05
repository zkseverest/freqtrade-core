"""Генерация матрицы jks7 (ТЗ 2026-09-04 №2: ATR-варианты, стоп 1.8, runner без opp, свип порога)."""
import json
import os

SRC = "/root/freqtrade-ai/configs/jks/ETH_15m.json"
DST = "/root/freqtrade-ai/configs/jks7"
os.makedirs(DST, exist_ok=True)

BASE = {"target_mode": "nearest_alive", "tp_rule": "frac_or_free", "tp_frac": 0.5,
        "trailing_pct": 0.0, "risk_min_pct": 1.5, "risk_max_pct": 5.0}
S15 = {"max_stop_pct": 1.5, "stop_mode": "level"}
S18 = {"max_stop_pct": 1.8, "stop_mode": "level"}
HTF = {"trend_filter": "htf"}

runs = {}
# 1. ATR-варианты на s15
for name, extra in {
    "atr50": {"atr_max_rank": 0.5},
    "atr80": {"atr_max_rank": 0.8},
    "atrband": {"atr_min_rank": 0.25, "atr_max_rank": 0.75},
    "atrlow33": {"atr_min_rank": 0.33},
}.items():
    for thr in (1.0, 2.5):
        runs[f"s15_{name}_thr{thr}"] = {**S15, **extra, "min_potential_pct": thr}
# 2. стоп 1.8
for thr in (1.0, 2.5):
    runs[f"s18_thr{thr}"] = {**S18, "min_potential_pct": thr}
    runs[f"s18_htf_thr{thr}"] = {**S18, **HTF, "min_potential_pct": thr}
# 3. runner без «2 свечи против»
for k, tag in ((1.5, "r15"), (2.5, "r25"), (4.0, "r40")):
    for thr in (1.0, 2.5):
        runs[f"s15_{tag}o0_thr{thr}"] = {**S15, "exit_mode": "runner", "runner_trail_atr": k,
                                         "runner_opp_candles": 0, "min_potential_pct": thr}
for thr in (1.0, 2.5):
    runs[f"s15_htf_r25o0_thr{thr}"] = {**S15, **HTF, "exit_mode": "runner",
                                        "runner_trail_atr": 2.5, "runner_opp_candles": 0,
                                        "min_potential_pct": thr}
# 4. свип порога потенциала (1.0 и 2.5 уже есть в jks6)
for thr in (1.5, 2.0, 3.0, 3.5, 4.0):
    runs[f"s15_thr{thr}"] = {**S15, "min_potential_pct": thr}
    runs[f"s15_htf_thr{thr}"] = {**S15, **HTF, "min_potential_pct": thr}

src = json.load(open(SRC))
for name, extra in runs.items():
    c = json.loads(json.dumps(src))
    c["jks"] = {**BASE, **extra}
    json.dump(c, open(f"{DST}/{name}.json", "w"), indent=1)
print("конфигов:", len(runs))
