"""Э8 в разрезе экспериментов: на каждый Э_ своя таблица.

В таблице: лучший результат БЕЗ MAE (из исходного эксперимента), baseline bl3107,
полный свип С MAE (3 меты × 4 значения вето), периоды где посчитаны.

Usage: python3 d8_by_exp.py
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

RES = Path("/root/freqtrade-ai/backtest_results")
P = [("2024", "20240101-20250101"), ("2025", "20250101-20260101"),
     ("H1-26", "20260101-20260701")]
BASE = {"2024": "+1.27/1.83/27", "2025": "+1.50/1.83/38", "H1-26": "+0.50/1.19/65"}
MAE = [("выкл", "ctl"), ("1.39", "m139"), ("1.13", "m112"), ("1.03", "m103")]

EXP = [
    ("Э5 — classifier + scale_pos_weight (fx29, binary)", "f29", ["672", "714", "753"],
     {"2024": "+1.77/1.55/63", "2025": "+2.50/1.98/61", "H1-26": "+0.11/1.03/87"},
     "Э5 spw2.5@0.714, сид 42 (медиана 3 сидов: +0.91/1.24 · +1.92/1.71 · +0.11/1.03)"),
    ("Э6 — money-метка (win = R>0)", "mny", ["647", "692", "736"],
     {"2024": "+1.03/1.34/46", "2025": "+0.80/1.50/33", "H1-26": "+0.17/1.10/46"},
     "Э6 spw1.5@0.736, сид 42"),
    ("Э7a — топ-10 признаков, без лагов", "t10l0", ["672", "714", "753"],
     {"2024": "+0.74/1.13/85", "2025": "+0.51/1.13/72", "H1-26": "+0.26/1.07/88"},
     "Э7 топ-10 l0, сид 42"),
    ("Э7b — топ-10 × 2 лага", "t10l2", ["672", "714", "753"],
     {"2024": "+1.87/1.37/84", "2025": "+0.53/1.12/78", "H1-26": "-0.15/0.96/96"},
     "Э7 топ-10 l2, сид 42"),
    ("Э7c — топ-10 × 4 лага", "t10l4", ["672", "714", "753"],
     {"2024": "-0.04/0.99/76", "2025": "-0.22/0.95/79", "H1-26": "-0.20/0.95/92"},
     "Э7 топ-10 l4, сид 42"),
    ("Э7d — fx29 × 2 лага", "f29l2", ["672", "714", "753"],
     {"2024": "+0.79/1.22/66", "2025": "+0.72/1.24/57", "H1-26": "+0.23/1.06/90"},
     "Э7 fx29 l2, сид 42"),
]


def get(cfg: str, tr: str) -> str:
    for pref in ("D8B", "D8A", "D8G"):
        z = RES / f"{pref}_{cfg}_{tr}.zip"
        if not z.exists():
            continue
        try:
            with zipfile.ZipFile(z) as f:
                n = [x for x in f.namelist() if x.endswith(".json")
                     and "config" not in x and "market_change" not in x][0]
                s = json.loads(f.read(n))["strategy"]
                s = s[list(s.keys())[0]]
            return (f"{s.get('profit_total', 0.0) * 100:+.2f}/"
                    f"{s.get('profit_factor', float('nan')):.2f}/"
                    f"{s.get('total_trades', 0)}")
        except Exception:
            return "err"
    return "—"


def main() -> None:
    for title, tag, thrs, best_nomae, best_label in EXP:
        print(f"\n{'#' * 96}\n## {title}\n")
        print(f"{'вариант':<34}" + "".join(f"{p:>17}" for p, _ in P))
        print("-" * 96)
        print(f"{'BASELINE bl3107':<34}" + "".join(f"{BASE[p]:>17}" for p, _ in P))
        print(f"{'ЛУЧШИЙ БЕЗ MAE':<34}" + "".join(f"{best_nomae.get(p, '—'):>17}" for p, _ in P))
        print(f"{'  (' + best_label + ')':<34}")
        print("-" * 96)
        print(f"{'--- СВИП С MAE (dual) ---':<34}")
        for t in thrs:
            for mlabel, mtag in MAE:
                cfg = f"sol_d8_{tag}_t{t}_{mtag}"
                row = [get(cfg, tr) for _, tr in P]
                if all(r == "—" for r in row):
                    continue
                name = f"мета 0.{t} × MAE {mlabel}"
                print(f"{name:<34}" + "".join(f"{r:>17}" for r in row))
            print(f"{'':<34}" + "-" * 51)


if __name__ == "__main__":
    main()
