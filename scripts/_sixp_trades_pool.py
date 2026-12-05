#!/usr/bin/env python3
"""Пул сделок референсных конструкций ночи №3 → `trades.jsonl` для детектора EmV.

Формат строки повторяет `xlm_regime_map/trades.jsonl` (его читает `scripts/factory/emv_update.py`):
`{"kind": ..., "seed": 42, "open_date": ..., "close_date": ..., "profit_abs": ...}`.
Источник — zip бэктестов эталонной конструкции узла, годы 2022–2026 подряд.

Скрипт работает и локально, и на VPS-2 (только стандартная библиотека) — каталог zip
и каталог выхода задаются аргументами, поэтому сборку пула можно делать там же,
где лежат результаты, без перекачки zip.

Запуск (локально, узлы ночи №3):
    python3 analytics/runs/_sixp_trades_pool.py
Запуск (VPS-2, узлы сессии-доделки):
    python3 analytics/runs/_sixp_trades_pool.py --dir backtest_results/xfc \
        --out user-data-ai/analysis/sixp_regime \
        --ref ada=sp3_ada_s15t30h12_q75tc30,avax=sp2_avax_s15t30h36_tc30
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

MIRROR = Path("/home/dev/trade/user-data-ai/backtest_results/emv_gate/sixp")
OUT = Path("/home/dev/trade/user-data-ai/analysis/sixp_regime")
YEARS = (2022, 2023, 2024, 2025, 2026)

# лучшая конструкция пары (журнал §5.3, §9.5) → префикс имён zip без года
REF: dict[str, str] = {
    "ada": "sp3_ada_s15t30h12_q75tc30",
    "avax": "sp2_avax_s15t30h36_tc30",
    "dash": "sp2_dash_s20t40h36_ctrl",
    "band": "sp2_band_s10t20h24_q75",
    "atom": "sp2_atom_s10t30h36_ctrl",
}


def trades(z: Path) -> list[dict]:
    """Сделки одного прогона из zip бэктеста."""
    with zipfile.ZipFile(z) as zf:
        js = [x for x in zf.namelist()
              if x.endswith(".json") and "_config" not in x and "meta" not in x
              and "market_change" not in x]
        s = list(json.loads(zf.read(js[0]))["strategy"].values())[0]
    return s["trades"]


def build(src: Path, out: Path, ref: dict[str, str], kind: str) -> None:
    """Собирает `<ключ>_trades.jsonl` по каждому узлу из zip годовых прогонов."""
    out.mkdir(parents=True, exist_ok=True)
    for key, pref in ref.items():
        rows: list[str] = []
        seen: set[tuple[str, str]] = set()
        for yr in YEARS:
            z = src / f"{pref}_{yr}.zip"
            if not z.exists():
                print(f"  ПРОПУСК: нет {z.name}")
                continue
            for t in trades(z):
                pair_key = (t["open_date"], t["close_date"])
                if pair_key in seen:
                    continue
                seen.add(pair_key)
                rows.append(json.dumps({"kind": kind, "seed": 42,
                                        "open_date": t["open_date"],
                                        "close_date": t["close_date"],
                                        "profit_abs": float(t["profit_abs"])}))
        p = out / f"{key}_trades.jsonl"
        p.write_text("\n".join(rows) + "\n")
        print(f"{key}: {len(rows)} сделок → {p}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(MIRROR), help="каталог с zip годовых прогонов")
    ap.add_argument("--out", default=str(OUT), help="каталог для jsonl")
    ap.add_argument("--ref", default="", help="переопределение: ключ=префикс через запятую")
    ap.add_argument("--kind", default="sixp_ref")
    a = ap.parse_args()
    ref = dict(REF)
    if a.ref:
        ref = dict(x.split("=", 1) for x in a.ref.split(","))
    build(Path(a.dir), Path(a.out), ref, a.kind)


if __name__ == "__main__":
    main()
