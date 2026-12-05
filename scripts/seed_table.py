#!/usr/bin/env python3
"""
Сводка по сидам для подтверждения (протокол 2026-08-26: сид 42 → топ-3 → сиды 44/46), когда прогоны разных сидов
лежат в разных батчах (например `xf2c_<узел>_s42` и `xf2d_<узел>_s44/46`) и `gate_pf_by_year.py` их не объединяет.

Группа = метка и список префиксов `<батч>_<узел>_s<сид>`; для каждого года берутся zip `<префикс>_<год>.zip`.
Печатает по группе: PF по сидам в каждом году, медиану и минимум, средний PnL, медиану N, средний maxDD (abs и % от депозита),
Σ IS по сидам (mean ± σ, σ по n−1) и гейт «медиана PF ≥ порога в каждом году IS».

Пример:
  python3 seed_table.py --dir backtest_results/xfc --deposit 1000 \
      --group "S_l1_q25=xf2c_S_l1_q25_s42,xf2d_S_l1_q25_s44,xf2d_S_l1_q25_s46" \
      --group "EmV=xvg10_EmV_s42,xvg12_EmV_s44,xvg12_EmV_s46"
"""
from __future__ import annotations

import argparse
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_pf_by_year import read_stats  # noqa: E402

SEED_RE = re.compile(r"_s(\d+)$")


def main() -> int:
    """Точка входа."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--group", action="append", required=True, help="метка=префикс1,префикс2,...")
    ap.add_argument("--years", nargs="+", default=["2022", "2023", "2024", "2025", "2026"])
    ap.add_argument("--is-years", nargs="+", default=["2023", "2024", "2025"])
    ap.add_argument("--pf", type=float, default=1.5)
    ap.add_argument("--deposit", type=float, default=1000.0)
    args = ap.parse_args()
    root = Path(args.dir)

    for g in args.group:
        label, prefixes = g.split("=", 1)
        prefixes = [p.strip() for p in prefixes.split(",") if p.strip()]
        seeds = [SEED_RE.search(p).group(1) if SEED_RE.search(p) else "?" for p in prefixes]
        print(f"\n== {label} · сиды {seeds} ==")
        print(f"{'год':<6} " + " ".join(f"{'s' + s:>7}" for s in seeds)
              + f" {'медPF':>6} {'minPF':>6} {'срPnL':>8} {'медN':>5} {'срDD':>6} {'DD%':>5}")
        sum_is: dict[str, float] = {s: 0.0 for s in seeds}
        ok = True
        for y in args.years:
            vals = []
            for s, p in zip(seeds, prefixes):
                z = root / f"{p}_{y}.zip"
                vals.append((s, read_stats(z)) if z.exists() else (s, None))
            have = [v for _, v in vals if v]
            if not have:
                print(f"{y:<6} —")
                continue
            pfs = [v["pf"] for v in have]
            med, mn = st.median(pfs), min(pfs)
            pnl = st.mean(v["pnl"] for v in have)
            n = st.median(v["n"] for v in have)
            dd = st.mean(v["dd"] for v in have)
            tag = "" if y in args.is_years else "·"
            mark = "✔" if med >= args.pf else "✘"
            print(f"{y + tag:<6} " + " ".join(f"{(v['pf'] if v else float('nan')):>7.2f}" for _, v in vals)
                  + f" {med:>5.2f}{mark} {mn:>6.2f} {pnl:>+8.1f} {n:>5.0f} {dd:>6.1f} {100 * dd / args.deposit:>5.2f}"
                  + "   PnL/N/DD по сидам: " + " | ".join(
                      f"{v['pnl']:+.0f}/{v['n']}/{v['dd']:.0f}" if v else "—" for _, v in vals))
            if y in args.is_years:
                if med < args.pf or len(have) < len(seeds):
                    ok = False
                for s, v in vals:
                    if v:
                        sum_is[s] += v["pnl"]
        sums = [sum_is[s] for s in seeds]
        sd = st.stdev(sums) if len(sums) > 1 else 0.0
        print(f"ΣIS по сидам: " + " / ".join(f"s{s} {sum_is[s]:+.1f}" for s in seeds)
              + f" → mean {st.mean(sums):.1f} ± {sd:.1f} · гейт (медиана PF ≥ {args.pf} в IS): {'ДА' if ok else 'нет'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
