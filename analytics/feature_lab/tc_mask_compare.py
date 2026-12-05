"""
TC ema_slope — сравнение feature-наборов между масками (PPR vs IB vs OB).

Проверка гипотезы fwd_sharpe §17.2: отбор фич зависит от маски (IB/OB торгуют ДРУГИЕ
бары → могут выбирать иные предикторы того же таргета). Если наборы сильно расходятся —
PPR-набор для IB/OB = гандикап, нужен mask-специфичный feature_keep. Если совпадают —
гандикап-гипотеза ослаблена (набор mask-инвариантен).

Для каждого таргета (emaslope, atrratio) и маски берём предикторы ≥THR/5 пар, сравниваем:
- размеры наборов и групповой состав;
- пересечение (shared / Jaccard) PPR↔IB, PPR↔OB, IB↔OB;
- mask-инвариантное ядро (во всех трёх) и mask-специфичные фичи.

Запуск (из analytics/): PYTHONPATH=. ../.venv/bin/python -m feature_lab.tc_mask_compare
"""
from __future__ import annotations

import json

from feature_lab.tc_phase0_between_pairs_fi import between_pairs

THR = 2
MASKS = {"ppr": "", "ib": "_ib", "ob": "_ob"}  # tag-суффикс в имени прогона


def feats(tkey: str, tag: str, thr: int = THR) -> dict[str, tuple[int, float]]:
    _c, rows = between_pairs(f"{tkey}{tag}")
    return {f: (n, w) for (n, w, f, _ps) in rows if n >= thr}


def grp(fs) -> dict[str, int]:
    g: dict[str, int] = {}
    for f in fs:
        k = f.split("__", 1)[0]
        g[k] = g.get(k, 0) + 1
    return dict(sorted(g.items(), key=lambda kv: -kv[1]))


def jac(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else 0.0


def main() -> None:
    report: dict = {}
    for tkey in ["emaslope", "atrratio"]:
        sets = {m: feats(tkey, tag) for m, tag in MASKS.items()}
        S = {m: set(sets[m]) for m in MASKS}
        print(f"\n{'='*70}\n### ТАРГЕТ {tkey} — наборы ≥{THR}/5 по маскам\n{'='*70}")
        for m in MASKS:
            print(f"  {m:4s}: n={len(S[m]):2d}  группы {grp(S[m])}")
        print("  --- пересечение наборов ---")
        for a, b in [("ppr", "ib"), ("ppr", "ob"), ("ib", "ob")]:
            shared = S[a] & S[b]
            print(f"  {a}∩{b}: shared={len(shared):2d}  Jaccard={jac(S[a],S[b]):.2f}")
        inv = S["ppr"] & S["ib"] & S["ob"]
        print(f"  mask-инвариантное ядро (в ВСЕХ трёх): {len(inv)}")
        for f in sorted(inv):
            print(f"      = {f}")
        for m in MASKS:
            only = S[m] - (set().union(*[S[x] for x in MASKS if x != m]))
            print(f"  ТОЛЬКО {m} (mask-специфичные, n={len(only)}): " +
                  ", ".join(sorted(only)) if only else f"  ТОЛЬКО {m}: —")
        report[tkey] = {
            "sizes": {m: len(S[m]) for m in MASKS},
            "groups": {m: grp(S[m]) for m in MASKS},
            "jaccard": {f"{a}_{b}": round(jac(S[a], S[b]), 3)
                        for a, b in [("ppr", "ib"), ("ppr", "ob"), ("ib", "ob")]},
            "invariant_core": sorted(inv),
            "sets": {m: sorted(S[m]) for m in MASKS},
        }
    dst = "../user-data-ai/runs/tc_emaslope/mask_compare.json"
    json.dump(report, open(dst, "w"), ensure_ascii=False, indent=2)
    print(f"\nСохранено: {dst}")


if __name__ == "__main__":
    main()
