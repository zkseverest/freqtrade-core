#!/usr/bin/env python3
"""Карта zip-результатов бэктеста → identifier FreqAI / сид / период.

Логи оркестраторов не содержат имени zip, а имя zip — только время запуска.
Единственная надёжная связь «конфиг → результат» — `freqai.identifier` внутри
`*_config.json` в самом архиве плюс `backtest_start/end` из основного JSON.

Использование:
    python3 map_results.py <zip-глоб...> [--filter ПОДСТРОКА] [--tsv]

Вывод (TSV): identifier \t seed \t start \t end \t strategy \t zip
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import zipfile
import zlib
from datetime import datetime, timezone


def _ts(v: object) -> str:
    """Метка времени freqtrade (секунды/мс/ISO) → 'YYYY-MM-DD'."""
    try:
        f = float(v)  # type: ignore[arg-type]
        if f > 1e11:
            f /= 1000.0
        return datetime.fromtimestamp(f, tz=timezone.utc).strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        return str(v)[:10]


def map_one(path: str) -> list[dict]:
    """Одна строка на стратегию внутри архива; ошибки — в поле error."""
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            cfg_name = next((n for n in names if n.endswith("_config.json")), None)
            main_name = next((n for n in names if n.endswith(".json")
                              and "config" not in n and "meta" not in n), None)
            cfg = json.loads(z.read(cfg_name)) if cfg_name else {}
            data = json.loads(z.read(main_name)) if main_name else {}
    except (OSError, zipfile.BadZipFile, json.JSONDecodeError, zlib.error, KeyError, EOFError) as e:
        return [{"zip": path, "error": f"{type(e).__name__}: {e}"}]
    fa = cfg.get("freqai", {}) or {}
    ident = fa.get("identifier", "") if fa.get("enabled", False) else "(no-freqai)"
    seed = (fa.get("model_training_parameters", {}) or {}).get("seed", "")
    rows = []
    for strat, s in (data.get("strategy", {}) or {}).items():
        rows.append({"identifier": ident, "seed": seed,
                     "start": _ts(s.get("backtest_start_ts", s.get("backtest_start"))),
                     "end": _ts(s.get("backtest_end_ts", s.get("backtest_end"))),
                     "strategy": strat, "zip": path})
    if not rows:
        rows.append({"identifier": ident, "seed": seed, "start": "", "end": "",
                     "strategy": "", "zip": path})
    return rows


def main() -> None:
    """Точка входа CLI."""
    ap = argparse.ArgumentParser(description="zip бэктеста → identifier/сид/период")
    ap.add_argument("zips", nargs="+", help="пути/глобы к backtest-result-*.zip")
    ap.add_argument("--filter", default="", help="оставить только identifier с подстрокой")
    ap.add_argument("--tsv", action="store_true", help="TSV без заголовка (по умолчанию с заголовком)")
    args = ap.parse_args()

    paths: list[str] = []
    for pattern in args.zips:
        matched = sorted(glob.glob(pattern))
        paths.extend(matched if matched else [pattern])

    if not args.tsv:
        print("identifier\tseed\tstart\tend\tstrategy\tzip")
    for p in paths:
        for r in map_one(p):
            if "error" in r:
                print(f"ERROR\t\t\t\t{r['error']}\t{p}", file=sys.stderr)
                continue
            if args.filter and args.filter not in r["identifier"]:
                continue
            print(f"{r['identifier']}\t{r['seed']}\t{r['start']}\t{r['end']}\t{r['strategy']}\t{r['zip']}")


if __name__ == "__main__":
    main()
