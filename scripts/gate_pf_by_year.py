#!/usr/bin/env python3
"""
Гейт фабрики «PF ≥ порога в КАЖДОМ году IS» + автоотбор топ-K (решение пользователя 2026-08-26).

Вход: каталог с zip-результатами freqtrade, имена вида `<батч>_<узел>_s<сид>_<год>.zip` (оркестратор
фабрики). Узел = имя без сида и года. Режимы:
  --mode single  — скрин на одном сиде (по умолчанию 42): PF узла в каждом году IS ≥ порога;
  --mode median  — подтверждение: медиана PF по сидам в каждом году IS ≥ порога (мин по сидам — информация).
Ранжирование: сначала прошедшие гейт, внутри — по Σ PnL IS (затем по min PF IS). Годы вне IS печатаются
как информация. Выход: таблица и (с --json) машинный список; --top K печатает отобранные узлы.

Пример: python3 gate_pf_by_year.py --dir backtest_results/xfc --pattern 'xvg10_' --is-years 2023 2024 2025 --top 3
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

NAME_RE = re.compile(r"^(?P<node>.+?)_s(?P<seed>\d+)_(?P<year>\d{4})(?P<suffix>_j[pm])?$")


def read_stats(zip_path: Path) -> dict:
    """Сводка стратегии из zip freqtrade (PF, PnL, N, DD)."""
    with zipfile.ZipFile(zip_path) as zf:
        stem = [Path(n).stem for n in zf.namelist()
                if n.endswith(".json") and not n.endswith("_config.json")][0]
        stats = json.loads(zf.read(f"{stem}.json"))
    s = next(iter(stats["strategy"].values()))
    pf = s.get("profit_factor")
    if pf is None:
        wins = sum(t["profit_abs"] for t in s["trades"] if t["profit_abs"] > 0)
        loss = -sum(t["profit_abs"] for t in s["trades"] if t["profit_abs"] < 0)
        pf = wins / loss if loss > 0 else float("inf")
    return {"pf": float(pf), "pnl": float(s.get("profit_total_abs", 0.0)), "n": int(s.get("total_trades", 0)),
            "dd": float(s.get("max_drawdown_abs", 0.0))}


def collect(dirn: Path, pattern: str) -> dict[str, dict[str, dict[str, dict]]]:
    """node → year → seed → метрики."""
    out: dict[str, dict[str, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    for z in sorted(dirn.glob("*.zip")):
        if pattern and not re.search(pattern, z.stem):
            continue
        m = NAME_RE.match(z.stem)
        if not m or m.group("suffix"):
            continue
        out[m.group("node")][m.group("year")][m.group("seed")] = read_stats(z)
    return out


def evaluate(nodes: dict, is_years: list[str], thr: float, mode: str, seed: str) -> list[dict]:
    """Оценка узлов по гейту; возвращает строки, отсортированные по проходу и Σ PnL IS."""
    rows = []
    for node, years in nodes.items():
        per_year = {}
        ok = True
        complete = True
        for y in sorted(years):
            seeds = years[y]
            if mode == "single":
                if seed not in seeds:
                    if y in is_years:
                        complete = False
                    continue
                v = seeds[seed]
                pf, pnl, n, pfmin = v["pf"], v["pnl"], v["n"], v["pf"]
            else:
                pfs = [s["pf"] for s in seeds.values()]
                pf = st.median(pfs)
                pfmin = min(pfs)
                pnl = st.mean(s["pnl"] for s in seeds.values())
                n = st.median(s["n"] for s in seeds.values())
            per_year[y] = {"pf": pf, "pf_min": pfmin, "pnl": pnl, "n": n, "k": len(seeds)}
            if y in is_years and pf < thr:
                ok = False
        for y in is_years:
            if y not in per_year:
                complete = False
        pnl_is = sum(per_year[y]["pnl"] for y in is_years if y in per_year)
        pf_is_min = min((per_year[y]["pf"] for y in is_years if y in per_year), default=float("nan"))
        rows.append({"node": node, "pass": bool(ok and complete), "complete": complete, "pnl_is": pnl_is,
                     "pf_is_min": pf_is_min, "years": per_year})
    rows.sort(key=lambda r: (not r["pass"], -r["pnl_is"], -r["pf_is_min"]))
    return rows


def main() -> int:
    """Точка входа."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--pattern", default="", help="regex по имени zip (например '^xvg10_')")
    ap.add_argument("--is-years", nargs="+", default=["2023", "2024", "2025"])
    ap.add_argument("--pf", type=float, default=1.5)
    ap.add_argument("--mode", choices=["single", "median"], default="single")
    ap.add_argument("--seed", default="42")
    ap.add_argument("--top", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    nodes = collect(Path(args.dir), args.pattern)
    rows = evaluate(nodes, args.is_years, args.pf, args.mode, args.seed)
    if args.json:
        print(json.dumps({"is_years": args.is_years, "pf": args.pf, "mode": args.mode, "rows": rows}, ensure_ascii=False, indent=1))
        return 0
    all_years = sorted({y for r in rows for y in r["years"]})
    hdr = f"{'узел':<28} {'гейт':<5} {'ΣPnL IS':>8} {'minPF IS':>8} " + " ".join(f"{y:>13}" for y in all_years)
    print(f"гейт: PF ≥ {args.pf} в каждом году IS {args.is_years}; режим {args.mode}" + (f" сид {args.seed}" if args.mode == 'single' else " (медиана по сидам)"))
    print(hdr)
    for r in rows:
        cells = []
        for y in all_years:
            v = r["years"].get(y)
            if not v:
                cells.append(f"{'—':>13}")
                continue
            mark = "✔" if v["pf"] >= args.pf else "✘"
            tag = "" if y in args.is_years else "·"
            cells.append(f"{v['pf']:.2f}{mark}{tag}/{v['pnl']:+.0f}".rjust(13))
        print(f"{r['node']:<28} {'ДА' if r['pass'] else ('нет' if r['complete'] else 'непол'):<5} {r['pnl_is']:>8.1f} {r['pf_is_min']:>8.2f} " + " ".join(cells))
    if args.top:
        top = [r["node"] for r in rows if r["pass"]][: args.top]
        print(f"\nтоп-{args.top} прошедших гейт: {top if top else 'НЕТ прошедших'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
