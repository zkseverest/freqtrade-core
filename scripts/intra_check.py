#!/usr/bin/env python3
"""Счётчик срабатываний интракоридора в zip-результатах бэктеста.

Считает по журналу сделок: сколько сделок имели добор (`nr_of_successful_entries` > 1)
и сколько — частичный выход (`nr_of_successful_exits` > 1), а также средний объём
позиции. Нужен для смоука этапа D1 (порт интры в `MACrossBaseline_4h`).

Использование: python3 intra_check.py <zip...>
"""
from __future__ import annotations

import glob
import json
import sys
import zipfile


def one(path: str) -> None:
    """Печатает строку сводки по одному zip."""
    with zipfile.ZipFile(path) as zf:
        names = [x for x in zf.namelist()
                 if x.endswith(".json") and "_config" not in x and "market_change" not in x]
        data = json.loads(zf.read(names[0]))
        st = list(data["strategy"].values())[0]
    tr = st["trades"]
    # теги ордеров: добор помечен `intra_add`, частичный выход — `intra_target`
    adds = sum(1 for t in tr for o in t.get("orders", [])
               if (o.get("ft_order_tag") or o.get("order_tag")) == "intra_add")
    parts = sum(1 for t in tr for o in t.get("orders", [])
                if (o.get("ft_order_tag") or o.get("order_tag")) == "intra_target")
    stakes = [t.get("max_stake_amount") or t.get("stake_amount") or 0 for t in tr]
    avg = sum(stakes) / len(stakes) if stakes else 0.0
    name = path.split("/")[-1].replace(".zip", "")
    print(f"{name:32s} N {len(tr):4d}  доборов {adds:4d}  частичных выходов {parts:4d}  "
          f"средняя ставка {avg:7.1f}  PnL {st['profit_total_abs']:+9.2f}")


def main() -> None:
    paths: list[str] = []
    for a in sys.argv[1:]:
        paths.extend(sorted(glob.glob(a)) or [a])
    for p in paths:
        one(p)


if __name__ == "__main__":
    main()
