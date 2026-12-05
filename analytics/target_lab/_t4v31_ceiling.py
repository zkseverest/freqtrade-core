"""
Потолок IC на train для F3 / F3′ (бриф MACross2h Tier4 v3.1 §13): максимум ρ Спирмена (прогноз, метка) на крестах обучающих лет,
достижимый при идеальном упорядочивании, — ρ(ранг метки без связок, метка). У бинарной tp24 и у меток со связками (rp24) он < 1,
поэтому «IC на train» сравнивается с потолком, а не с 1.0. Запуск — как `_t4v31_op_engine.py` (`--config t4v31_op_engine.yaml`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "/home/dev/trade")

import target_lab._t4v3_op_feat as f  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text())
    P = f.prepare(cfg)
    res: dict = {}
    for label in P["labels"]:
        yv = P["labels"][label][0].to_numpy(float)
        rec = {}
        for trn, _ in f.F3_SPLITS:
            sel = np.zeros(len(yv), dtype=bool)
            for yr in trn:
                sel |= f.year_sel(P, yr, label)
            y = yv[sel]
            rec["+".join(map(str, trn))] = {"n": int(sel.sum()), "ceiling": round(float(spearmanr(rankdata(y, method="ordinal"), y).correlation), 3),
                                           "n_unique": int(len(np.unique(y))), "share_mode": round(float(np.max(np.unique(y, return_counts=True)[1]) / len(y)), 3)}
        res[label] = rec
        print(label, rec, flush=True)
    Path(cfg["out_dir"], "ceiling.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
