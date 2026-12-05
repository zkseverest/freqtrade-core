"""
TC ema_slope (S1+D3) — сборка feature_keep из свежего FL-скрининга Фазы 1.

Логика (калька fwd_sharpe §7.3): модель XGBoostRegressorMultiTarget обучает T1+T2 на
ОБЩЕМ наборе → feature_keep = объединение устойчивых (≥порог присутствия) предикторов
обоих таргетов конфигурации, dedup.

- S1 (одиночный ema_slope):  keep = emaslope ≥THR
- D3 (ema_slope × atr_ratio): keep = dedup( emaslope ≥THR ∪ atrratio ≥THR )

THR=2 (≥2/5 пар), т.к. ядро ≥3/5 у направленных таргетов вырождено (fwd_sharpe §7.3).

Запуск (из analytics/): PYTHONPATH=. ../.venv/bin/python -m feature_lab.tc_d3_build_keep
"""
from __future__ import annotations

import json

from feature_lab.tc_phase0_between_pairs_fi import between_pairs

THR = 2  # присутствие ≥2/5 пар


def keep_for(tkey: str, thr: int = THR) -> list[tuple[int, float, str]]:
    """Список (presence, w_med, feature) для фич с присутствием ≥thr, по убыванию."""
    _counts, rows = between_pairs(tkey)
    return [(n, w, f) for (n, w, f, _ps) in rows if n >= thr]


def main() -> None:
    ema = keep_for("emaslope")
    atr = keep_for("atrratio")

    ema_feats = [f for (_n, _w, f) in ema]
    atr_feats = [f for (_n, _w, f) in atr]
    d3 = list(dict.fromkeys(ema_feats + atr_feats))  # dedup, порядок сохранён

    def _grp(feats: list[str]) -> dict[str, int]:
        g: dict[str, int] = {}
        for f in feats:
            k = f.split("__", 1)[0]
            g[k] = g.get(k, 0) + 1
        return dict(sorted(g.items(), key=lambda kv: -kv[1]))

    print("\n###### emaslope ≥2/5 (S1) ######  n=%d" % len(ema_feats))
    for n, w, f in ema:
        print(f"    {n}/5  w_med={w:+.4f}  {f}")
    print("\n###### atrratio ≥2/5 (T2 для D3) ######  n=%d" % len(atr_feats))
    for n, w, f in atr:
        print(f"    {n}/5  w_med={w:+.4f}  {f}")

    print("\n###### НАБОРЫ ######")
    print(f"S1 keep  (emaslope):           {len(ema_feats)} фич, группы {_grp(ema_feats)}")
    print(f"D3 keep  (emaslope ∪ atrratio): {len(d3)} фич, группы {_grp(d3)}")

    out = {
        "S1": ema_feats,
        "D3": d3,
        "_meta": {
            "thr_presence": THR,
            "emaslope_n": len(ema_feats),
            "atrratio_n": len(atr_feats),
            "d3_n": len(d3),
            "emaslope_groups": _grp(ema_feats),
            "d3_groups": _grp(d3),
        },
    }
    dst = "../user-data-ai/runs/tc_emaslope/feature_keep.json"
    json.dump(out, open(dst, "w"), ensure_ascii=False, indent=2)
    print(f"\nСохранено: {dst}")


if __name__ == "__main__":
    main()
