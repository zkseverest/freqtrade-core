"""Распределение P(tp) из backtesting_predictions классификаторного прогона.

Нужен для калибровки порогов `cls_tp_min` под ЗАДАННОЕ число сделок: урок валидации Э4 —
сравнивать ветки можно только при выровненной ёмкости, иначе «улучшение» оказывается
расширением числа сделок, а не лучшим отбором. Абсолютный порог для этого непригоден:
scale_pos_weight двигает всё распределение вероятностей вверх.

Usage (внутри контейнера freqtrade):
    python3 sol_cls_prob_dist.py <identifier> [<identifier> ...]
"""
from __future__ import annotations

import glob
import sys

import numpy as np
import pandas as pd

ROOT = "/freqtrade/user_data/models"


def dist(identifier: str) -> None:
    files = sorted(glob.glob(f"{ROOT}/{identifier}/backtesting_predictions/*.feather"))
    if not files:
        print(f"{identifier}: дампов нет")
        return
    parts = [pd.read_feather(f) for f in files]
    df = pd.concat(parts, ignore_index=True)
    if "tp" not in df.columns:
        print(f"{identifier}: колонки P(tp) нет; есть {list(df.columns)[:12]}")
        return
    p = df["tp"].to_numpy(dtype=float)
    p = p[np.isfinite(p)]
    dp = df["do_predict"].to_numpy() if "do_predict" in df.columns else np.ones(len(df))
    print(f"\n=== {identifier} === n={len(p)} do_predict==1: {int((dp == 1).sum())}")
    print(f"mean={p.mean():.3f} std={p.std():.3f} min={p.min():.3f} max={p.max():.3f}")
    qs = [50, 60, 70, 75, 80, 85, 90, 95]
    print("квантиль → порог P(tp) (доля баров выше порога = 100−квантиль):")
    for q in qs:
        print(f"  q{q:>2} = {np.percentile(p, q):.3f}   (выше: {100 - q:>2}% баров)")
    print("порог → доля баров выше:")
    for t in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70):
        print(f"  {t:.2f} → {100.0 * (p > t).mean():5.1f}%")


if __name__ == "__main__":
    for ident in sys.argv[1:]:
        dist(ident)
