"""
Per-pair P&L для финалистов v17 (A_t06, D_nospw): профит / сделки / PF на пару.
Находит зипы по сигнатуре (n_trades, profit_total_abs). Помечает убыточные пары.
Запуск: /root/analytics_venv/bin/python scripts/perpair_v17.py
"""
import zipfile, json, glob, os
import pandas as pd

DIR = "/root/freqtrade-ai/backtest_results"

# сигнатуры финалистов: (n_trades, profit_total_abs)
TARGETS = {
    "A_t06 (N24, ms0.6)": (548, 1564.465),
    "D_nospw (spw off)":  (708, 1557.456),
}

def load_strat(zpath):
    with zipfile.ZipFile(zpath) as zf:
        tf = [n for n in zf.namelist() if n.endswith(".json") and ".meta" not in n and "config" not in n]
        if not tf:
            return None
        data = json.loads(zf.read(tf[0]))
        st = data.get("strategy", {})
        if not st:
            return None
        return st[list(st.keys())[0]]

found = {}
for z in sorted(glob.glob(DIR + "/*.zip"), key=os.path.getmtime, reverse=True):
    try:
        s = load_strat(z)
    except Exception:
        continue
    if not s:
        continue
    tr = pd.DataFrame(s.get("trades", []))
    prof = s.get("profit_total_abs", 0.0)
    n = len(tr)
    for name, (tn, tp) in TARGETS.items():
        if name not in found and n == tn and abs(prof - tp) < 1.0:
            found[name] = (z, tr)

def perpair(tr):
    rows = []
    for pair, s in tr.groupby("pair"):
        pa = s["profit_abs"]
        prof = pa.sum()
        n = len(pa)
        wins = pa[pa > 0].sum()
        loss = pa[pa < 0].sum()
        pf = (wins / abs(loss)) if loss < 0 else float("inf")
        rows.append({"pair": pair.replace("/USDT:USDT", ""), "profit": prof, "trades": n, "pf": pf})
    return sorted(rows, key=lambda r: r["profit"])  # убыточные сверху

for name in TARGETS:
    print("=" * 60)
    if name not in found:
        print(name, "— ЗИП НЕ НАЙДЕН")
        continue
    z, tr = found[name]
    rows = perpair(tr)
    neg = [r for r in rows if r["profit"] < 0]
    pos = [r for r in rows if r["profit"] >= 0]
    print(f"{name}  | zip={os.path.basename(z)} | пар={len(rows)} | убыточных={len(neg)}")
    print(f"{'pair':<8}{'profit':>10}{'trades':>8}{'PF':>8}  flag")
    for r in rows:
        pf = "inf" if r["pf"] == float("inf") else f"{r['pf']:.2f}"
        flag = "  ❌ DROP" if r["profit"] < 0 else ""
        print(f"{r['pair']:<8}{r['profit']:>10.1f}{r['trades']:>8}{pf:>8}{flag}")
    # сводка очищенного портфеля (убрать убыточные)
    tot_all = sum(r["profit"] for r in rows)
    tot_clean = sum(r["profit"] for r in pos)
    print(f"  ИТОГО все {len(rows)} пар: {tot_all:+.1f} | очищено ({len(pos)} пар): {tot_clean:+.1f} "
          f"(+{tot_clean-tot_all:.1f} от удаления {len(neg)} убыточных)")
    print(f"  УБЫТОЧНЫЕ ({len(neg)}): {', '.join(r['pair'] for r in neg)}")
    print()
