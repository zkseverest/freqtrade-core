"""Сводка раздельных веток: long-only + short-only против двусторонней стратегии.

Главный критерий замысла (формулировка пользователя): совокупная прибыль И профит-фактор
раздельных веток в режиме «онли» должны превзойти двустороннюю стратегию, где обе стороны
учатся на общих признаках и имеют общий порог.

Как считается честно:
  • PF от экспозиции НЕ зависит → совокупный PF = Σ выигрышей обеих книг / Σ проигрышей;
  • суммарная ПРИБЫЛЬ зависит: две книги по `max_open_trades=1` занимают ДВА слота против
    одного у двусторонней. Поэтому прибыль приводится и как есть, и делённой на 2 —
    «на слот», чтобы сравнение с двусторонней было при равной экспозиции;
  • дополнительно считается фактическая одновременная занятость (сколько времени обе книги
    держат позицию одновременно) — если пересечение мало, деление на 2 занижает раздельные
    ветки, и честнее сравнивать по PF.

Запуск: python3 combine_sides.py <long.zip> <short.zip> [<двусторонняя.zip>]
"""
from __future__ import annotations

import json
import sys
import zipfile

import pandas as pd


def load(path: str) -> tuple:
    zf = zipfile.ZipFile(path)
    res = [n for n in zf.namelist()
           if n.endswith(".json") and "config" not in n and "market_change" not in n]
    d = json.loads(zf.read(res[0]))
    key = list(d["strategy"].keys())[0]
    s = d["strategy"][key]
    tr = pd.DataFrame(s["trades"])
    if len(tr):
        tr["open_date"] = pd.to_datetime(tr["open_date"], utc=True)
        tr["close_date"] = pd.to_datetime(tr["close_date"], utc=True)
    cfgn = [n for n in zf.namelist() if "config" in n]
    bot = json.loads(zf.read(cfgn[0])).get("bot_name", "?") if cfgn else "?"
    return bot, s, tr


def pf(tr: pd.DataFrame) -> float:
    w = tr.loc[tr["profit_abs"] > 0, "profit_abs"].sum()
    l = -tr.loc[tr["profit_abs"] < 0, "profit_abs"].sum()
    return float(w / l) if l > 0 else float("inf")


def busy_hours(tr: pd.DataFrame) -> pd.Series:
    """Часы, в которые книга держит позицию (для оценки пересечения экспозиции)."""
    out = set()
    for _, r in tr.iterrows():
        out |= set(pd.date_range(r["open_date"].floor("h"), r["close_date"].ceil("h"), freq="h"))
    return out


def main() -> None:
    lb, ls, lt = load(sys.argv[1])
    sb, ss, st = load(sys.argv[2])
    print(f"long : {lb}  n={len(lt)}  профит {ls['profit_total'] * 100:+.2f}%  PF {pf(lt):.2f}")
    print(f"short: {sb}  n={len(st)}  профит {ss['profit_total'] * 100:+.2f}%  PF {pf(st):.2f}")

    both = pd.concat([lt, st], ignore_index=True)
    combined_pf = pf(both)
    prof = (ls["profit_total"] + ss["profit_total"]) * 100

    lh, sh = busy_hours(lt), busy_hours(st)
    overlap = len(lh & sh)
    union = len(lh | sh)
    print(f"\nСОВОКУПНО: сделок {len(both)}, прибыль {prof:+.2f}% "
          f"(на слот при делении на 2: {prof / 2:+.2f}%), PF {combined_pf:.2f}")
    print(f"занятость: long {len(lh)} ч, short {len(sh)} ч, одновременно {overlap} ч "
          f"({overlap / max(union, 1) * 100:.1f}% объединения) — при малом пересечении "
          f"деление на 2 ЗАНИЖАЕТ раздельные ветки")

    if len(sys.argv) > 3:
        bb, bs, bt = load(sys.argv[3])
        print(f"\nДВУСТОРОННЯЯ: {bb}  n={len(bt)}  профит {bs['profit_total'] * 100:+.2f}%  "
              f"PF {pf(bt):.2f}")
        if "is_short" in bt.columns:
            for side, m in (("long", ~bt["is_short"]), ("short", bt["is_short"])):
                p = bt[m]
                if len(p):
                    print(f"  {side}: n={len(p)} PF {pf(p):.2f} "
                          f"сумма profit_abs {p['profit_abs'].sum():+.2f}")
        print(f"\nКРИТЕРИЙ ЗАМЫСЛА: PF раздельных {combined_pf:.2f} "
              f"{'>' if combined_pf > pf(bt) else '≤'} PF двусторонней {pf(bt):.2f}")


if __name__ == "__main__":
    main()
