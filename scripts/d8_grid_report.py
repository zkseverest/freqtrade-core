"""Сводка 2D-свипа Э8: матрица «мета-порог × MAE-вето» по каждому фичсету.

Ключевая величина — ПРИРОСТ относительно собственного контроля (MAE выкл) в той же ячейке
(фичсет × мета-порог). Сравнение с Э5/Э6/Э7 невалидно: в dual создаются 4 метки, их NaN-хвосты
режут обучающую выборку иначе, чем у соло-классификатора (проверено контролями — на fx29
расхождение 4%, на топ-10 в 5.7 раза).

Usage: python3 d8_grid_report.py [timerange]
"""
from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

TR = sys.argv[1] if len(sys.argv) > 1 else "20250101-20260101"
RES = Path("/root/freqtrade-ai/backtest_results")
TAGS = ["f29", "mny", "t10l0", "t10l2", "t10l4", "f29l2"]
TITLES = {
    "f29": "fx29 (29 признаков, binary)",
    "mny": "fx29 money-метка (binary→win/loss)",
    "t10l0": "топ-10, без лагов",
    "t10l2": "топ-10 × 2 лага",
    "t10l4": "топ-10 × 4 лага",
    "f29l2": "fx29 × 2 лага",
}
MAE_ORDER = ["ctl", "m139", "m112", "m103"]
MAE_TITLE = {"ctl": "выкл", "m139": "1.39", "m112": "1.13", "m103": "1.03"}


def metrics(z: Path) -> tuple[float, float, int] | None:
    if not z.exists():
        return None
    try:
        with zipfile.ZipFile(z) as f:
            name = [n for n in f.namelist() if n.endswith(".json")
                    and "config" not in n and "market_change" not in n][0]
            d = json.loads(f.read(name))
        s = d["strategy"][list(d["strategy"].keys())[0]]
        return (s.get("profit_total", 0.0) * 100,
                s.get("profit_factor", float("nan")),
                s.get("total_trades", 0))
    except Exception:
        return None


def main() -> None:
    for tag in TAGS:
        pat = re.compile(rf"^D8G_sol_d8_{tag}_t(\d+)_(ctl|m\d+)_{TR}\.zip$")
        found: dict[tuple[str, str], tuple[float, float, int]] = {}
        thrs: set[str] = set()
        for z in RES.glob(f"D8G_sol_d8_{tag}_*_{TR}.zip"):
            m = pat.match(z.name)
            if not m:
                continue
            r = metrics(z)
            if r:
                found[(m.group(1), m.group(2))] = r
                thrs.add(m.group(1))
        if not found:
            continue
        print(f"\n{'=' * 92}\n{TITLES[tag]}   [{TR}]")
        print(f"{'мета':>7} | " + " | ".join(f"{'MAE ' + MAE_TITLE[k]:^22}" for k in MAE_ORDER))
        print(f"{'':>7} | " + " | ".join(f"{'profit / PF / N':^22}" for _ in MAE_ORDER))
        print("-" * 92)
        for t in sorted(thrs):
            thr = f"0.{t}"
            row, base = [], found.get((t, "ctl"))
            for k in MAE_ORDER:
                r = found.get((t, k))
                if r is None:
                    row.append(f"{'—':^22}")
                    continue
                p, pf, n = r
                cell = f"{p:+.2f} / {pf:.2f} / {n:>3}"
                if k != "ctl" and base:
                    cell += f" ({p - base[0]:+.2f})"
                row.append(f"{cell:^22}")
            print(f"{thr:>7} | " + " | ".join(row))

        # лучшая ячейка фичсета и лучший прирост от вето
        best = max(found.items(), key=lambda kv: kv[1][0])
        print(f"  лучшая ячейка: мета 0.{best[0][0]} × MAE {MAE_TITLE[best[0][1]]} → "
              f"{best[1][0]:+.2f} / {best[1][1]:.2f} / {best[1][2]}")
        gains = [(k, v[0] - found[(k[0], 'ctl')][0])
                 for k, v in found.items() if k[1] != "ctl" and (k[0], "ctl") in found]
        if gains:
            g = max(gains, key=lambda x: x[1])
            print(f"  макс. прирост ОТ ВЕТО: {g[1]:+.2f} п.п. "
                  f"(мета 0.{g[0][0]} × MAE {MAE_TITLE[g[0][1]]}); "
                  f"положительных приростов {sum(1 for _, x in gains if x > 0)}/{len(gains)}")


if __name__ == "__main__":
    main()
