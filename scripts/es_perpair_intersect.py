"""Per-pair P&L по ES-порогам + пересечение прибыльных пар. Запуск на VPS-2 venv."""
import sys

def perpair(log):
    out = {}
    seen_header = False
    for line in open(log, encoding="utf-8", errors="ignore"):
        if "Tot Profit USDT" in line and not seen_header:
            seen_header = True
            continue
        if seen_header and "USDT:USDT" in line:
            parts = [p.strip() for p in line.split("│") if p.strip() != ""]
            if len(parts) >= 4:
                pair = parts[0].replace("/USDT:USDT", "")
                try:
                    out[pair] = float(parts[3])
                except ValueError:
                    pass
        if seen_header and "TOTAL" in line:
            break
    return out

thrs = ["thr04", "thr05", "thr06"]
runs = {t: perpair("runs/v16/es_w5k_%s.log" % t) for t in thrs}
allpairs = sorted(set().union(*[set(r) for r in runs.values()]))

print("Pair      thr0.4    thr0.5    thr0.6   all3+")
prof_all = []
for p in allpairs:
    cells = []
    pos = True
    for t in thrs:
        v = runs[t].get(p)
        cells.append("  -" if v is None else "%+.0f" % v)
        if v is None or v <= 0:
            pos = False
    if pos:
        prof_all.append(p)
    print("%-8s %8s %8s %8s   %s" % (p, cells[0], cells[1], cells[2], "OK" if pos else ""))

print()
print("ПАРЫ ПРИБЫЛЬНЫЕ ВО ВСЕХ 3 ES-ПРОГОНАХ (%d):" % len(prof_all))
print(", ".join(prof_all) if prof_all else "нет")
# суммы по порогам
for t in thrs:
    print("  %s: сумма %+.0f USDT, прибыльных пар %d/%d" % (
        t, sum(runs[t].values()), sum(1 for v in runs[t].values() if v > 0), len(runs[t])))
