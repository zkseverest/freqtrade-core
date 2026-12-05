#!/usr/bin/env python3
"""
Дамп сделок из zip-результатов freqtrade в `trades.jsonl` (формат пула EmV: kind / seed / даты / PnL).

Нужен детектору EmV (`emv_update.py`): метки «в провале» строятся по сделкам эталонной лайт-конструкции
пары. Имена zip — оркестратора фабрики: `<батч>_<узел>_s<сид>_<год>.zip`.

Запуск: python3 scripts/factory/dump_trades.py --dir <каталог zip> --pattern '^emvp_avax520ref_s42_' \
            --kind lite_ref --out user-data-ai/analysis/emv/AVAX/trades.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

NAME_RE = re.compile(r"^(?P<node>.+?)_s(?P<seed>\d+)_(?P<year>\d{4})(?P<suffix>_j[pm]|_reg\d*)?$")


def main() -> int:
    """Точка входа."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--pattern", required=True, help="regex по имени zip (без расширения)")
    ap.add_argument("--kind", default="lite_ref")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows: list[dict] = []
    files = 0
    for z in sorted(Path(args.dir).glob("*.zip")):
        if not re.search(args.pattern, z.stem):
            continue
        m = NAME_RE.match(z.stem)
        if not m or m.group("suffix"):
            continue
        with zipfile.ZipFile(z) as zf:
            stem = [Path(n).stem for n in zf.namelist() if n.endswith(".json") and not n.endswith("_config.json")][0]
            s = next(iter(json.loads(zf.read(f"{stem}.json"))["strategy"].values()))
        files += 1
        for t in s["trades"]:
            rows.append({"kind": args.kind, "cfg": m.group("node"), "seed": int(m.group("seed")), "ident": z.stem,
                         "bt_start": s.get("backtest_start"), "bt_end": s.get("backtest_end"),
                         "open_date": t["open_date"], "close_date": t["close_date"],
                         "profit_abs": t["profit_abs"], "profit_ratio": t.get("profit_ratio"),
                         "is_short": t.get("is_short"), "exit_reason": t.get("exit_reason")})
    if not rows:
        print("ОШИБКА: сделок не найдено (проверь --dir/--pattern)")
        return 2
    rows.sort(key=lambda r: (r["seed"], r["open_date"]))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    seeds = sorted({r["seed"] for r in rows})
    print(f"{args.out}: файлов {files}, сделок {len(rows)}, сиды {seeds}, "
          f"{min(r['open_date'] for r in rows)[:10]} → {max(r['close_date'] for r in rows)[:10]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
