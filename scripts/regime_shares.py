#!/usr/bin/env python3
"""Доли флагов детектора EmV по годам и порогам — контроль применимости гейта.

Ориентир программы EmV_pool: гейт платил при доле флагов 13–32 % в году;
< 5 % — гейтить нечего, > 40 % — режет прибыль.

Использование: python3 regime_shares.py <csv...> [--p 0.5,0.6,0.7]
CSV — выход `emv_update.py` (колонки date, regime_bad_prob).
"""
from __future__ import annotations

import argparse
import csv
import glob
from collections import defaultdict


def one(path: str, ps: list[float]) -> None:
    """Печатает таблицу «год × порог» для одного CSV."""
    cnt: dict[int, int] = defaultdict(int)
    hit: dict[tuple[int, float], int] = defaultdict(int)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            yr = int(row["date"][:4])
            try:
                p = float(row["regime_bad_prob"])
            except (TypeError, ValueError):
                continue
            cnt[yr] += 1
            for t in ps:
                if p > t:
                    hit[(yr, t)] += 1
    name = path.split("/")[-1].replace(".csv", "")
    years = sorted(y for y in cnt if 2021 <= y <= 2026)
    print(f"\n{name}")
    print("  порог | " + " | ".join(f"{y}" for y in years))
    for t in ps:
        cells = []
        for y in years:
            share = 100.0 * hit[(y, t)] / cnt[y] if cnt[y] else 0.0
            cells.append(f"{share:5.1f}%")
        print(f"   p>{t:.2f} | " + " | ".join(cells))
    print("  баров  | " + " | ".join(f"{cnt[y]:5d} " for y in years))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--p", default="0.5,0.6,0.7")
    a = ap.parse_args()
    ps = [float(x) for x in a.p.split(",")]
    paths: list[str] = []
    for c in a.csvs:
        paths.extend(sorted(glob.glob(c)) or [c])
    for p in paths:
        one(p, ps)


if __name__ == "__main__":
    main()
