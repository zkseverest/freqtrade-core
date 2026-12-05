"""
TC Фаза 0 — сведение per-pair FI в матрицу «между парами» (методология агента 06:
per-pair → between-pairs, БЕЗ «средней температуры»).

Читает 35 прогонов скрининга (runs/feature_lab/*_tc_<target>_<pair>/stages.json),
по каждому таргету строит стабильное ядро признаков: присутствие у N/5 пар +
медианный permutation-вес + в каких парах. Источник для раздела «Фаза 0» журнала
PPRFreqAI_1h_ATR_TC.md и для плана Phase 2 (замыкание Фазы 0 на обучение).

Запуск: python -m feature_lab.tc_phase0_between_pairs_fi   (из каталога analytics/)
        либо: python analytics/feature_lab/tc_phase0_between_pairs_fi.py
"""
from __future__ import annotations

import glob
import json
import statistics as st
from collections import defaultdict

PAIRS: list[str] = ["xmr", "aave", "xrp", "eth", "sui"]
TARGETS: list[str] = ["fwdsharpe", "emaslope", "signedabs", "trajslope", "trajmono",
                      "regimepers", "signflip", "excursion", "atrratio", "trajshort"]
RUNROOT: str = "/home/dev/trade/analytics/runs/feature_lab"


def _load(tkey: str, pair: str) -> dict | None:
    """Загрузить stages.json последнего прогона для пары/таргета (или None)."""
    fp = sorted(glob.glob(f"{RUNROOT}/*tc_{tkey}_{pair}/stages.json"))
    return json.load(open(fp[-1])) if fp else None


def _perm_weight(ps: dict, feat: str) -> float:
    """Извлечь permutation-вес фичи (поддержка float и {'mean': ...})."""
    w = ps.get(feat, 0.0)
    if isinstance(w, (int, float)):
        return float(w)
    if isinstance(w, dict):
        return float(w.get("mean", 0.0))
    return 0.0


def between_pairs(tkey: str) -> tuple[list[int], list[tuple[int, float, str, str]]]:
    """Вернуть (counts_per_pair, rows) — итоговое число фич по парам и
    отсортированные строки (presence, медианный вес, фича, инициалы пар)."""
    feat: dict[str, dict[str, list]] = defaultdict(lambda: {"pairs": [], "w": []})
    counts: list[int] = []
    for p in PAIRS:
        d = _load(tkey, p)
        if not d:
            continue
        fin = d.get("final_features") or []
        counts.append(len(fin))
        ps = d.get("perm_scores") or {}
        for f in fin:
            feat[f]["pairs"].append(p)
            feat[f]["w"].append(_perm_weight(ps, f))
    rows = [(len(v["pairs"]), st.median(v["w"]), f, "".join(s[0] for s in v["pairs"]))
            for f, v in feat.items()]
    rows.sort(key=lambda r: (-r[0], -r[1]))
    return counts, rows


def main() -> None:
    for tkey in TARGETS:
        counts, rows = between_pairs(tkey)
        core = [r for r in rows if r[0] >= 3]               # ядро = присутствие ≥3/5 пар
        union = [r for r in rows]                            # union = все фичи ≥1 пары
        cnt = "/".join(str(c) for c in counts)
        print(f"\n###### {tkey}  (фич per-pair: {cnt}; union={len(union)}; ядро≥3/5={len(core)}) ######")
        for n, wmed, f, ps in core:
            print(f"    {n}/5  w_med={wmed:+.4f}  {f}  [{ps}]")


if __name__ == "__main__":
    main()
