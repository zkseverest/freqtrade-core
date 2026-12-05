"""Генерация матриц jks8fix и jks8 (ТЗ №3, 2026-09-11).

jks8fix — контрольные перегоны прежних конфигураций (jks6/jks7) после фикса стопа
          (order_filled: протухший temp-ключ) — проверка, что дефект §9 ушёл.
jks8    — вход БЕЗ обратного уровня (require_stop_level=false):
          (а) фикс. стоп 1.0…5.0 шаг 0.5 × порог {1.0, 2.5};
          (б) то же + фильтр htf на пороге 2.5;
          (в) стоп k×ATR14, k ∈ {0.5…3.0}, кап 5% × порог {1.0, 2.5}.
"""
import json
import os
import shutil

SRC = "/root/freqtrade-ai/configs/jks/ETH_15m.json"
ROOT = "/root/freqtrade-ai/configs"

# ── jks8fix: копии прежних конфигов как есть ──
FIX = {
    "jks6": ["s15_thr1.0", "s15_m15_thr2.5", "s15_htf_thr2.5", "s15_all_thr1.0",
             "s15_m15htf_thr1.0", "s15_m15htf_thr2.5"],
    "jks7": ["s15_r40o0_thr1.0"],
}
dst = f"{ROOT}/jks8fix"
os.makedirs(dst, exist_ok=True)
n_fix = 0
for batch, names in FIX.items():
    for name in names:
        shutil.copy(f"{ROOT}/{batch}/{name}.json", f"{dst}/{name}.json")
        n_fix += 1
print("jks8fix конфигов:", n_fix)

# ── jks8: новый режим входа ──
BASE = {"target_mode": "nearest_alive", "tp_rule": "frac_or_free", "tp_frac": 0.5,
        "trailing_pct": 0.0, "require_stop_level": False,
        "risk_min_pct": 1.5, "risk_max_pct": 5.0}
runs = {}
stops = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
for s in stops:
    for thr in (1.0, 2.5):
        runs[f"f{s}_thr{thr}"] = {"stop_mode": "fixed", "max_stop_pct": s,
                                  "min_potential_pct": thr}
    runs[f"f{s}_htf_thr2.5"] = {"stop_mode": "fixed", "max_stop_pct": s,
                                "min_potential_pct": 2.5, "trend_filter": "htf"}
for k in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
    for thr in (1.0, 2.5):
        runs[f"a{k}_thr{thr}"] = {"stop_mode": "atr", "stop_atr_mult": k,
                                  "max_stop_pct": 5.0, "min_potential_pct": thr}

dst = f"{ROOT}/jks8"
os.makedirs(dst, exist_ok=True)
src = json.load(open(SRC))
for name, extra in runs.items():
    c = json.loads(json.dumps(src))
    c["jks"] = {**BASE, **extra}
    json.dump(c, open(f"{dst}/{name}.json", "w"), indent=1)
print("jks8 конфигов:", len(runs))
