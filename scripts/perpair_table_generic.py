"""
Per-pair таблица по сигнатуре зипа. Формат для сравнения версий.
Запуск: python perpair_table_generic.py <n_trades> <profit_abs> [wallet]
"""
import zipfile, json, glob, os, sys
import pandas as pd

DIR = "/root/freqtrade-ai/backtest_results"
SIG_TRADES = int(sys.argv[1])
SIG_PROFIT = float(sys.argv[2])
WALLET = float(sys.argv[3]) if len(sys.argv) > 3 else 5000.0


def load(z):
    with zipfile.ZipFile(z) as zf:
        tf = [n for n in zf.namelist() if n.endswith(".json") and ".meta" not in n and "config" not in n]
        if not tf:
            return None
        d = json.loads(zf.read(tf[0]))
        st = d.get("strategy", {})
        return st[list(st.keys())[0]] if st else None


tr = None
for z in sorted(glob.glob(DIR + "/*.zip"), key=os.path.getmtime, reverse=True):
    try:
        s = load(z)
    except Exception:
        continue
    if not s:
        continue
    t = pd.DataFrame(s.get("trades", []))
    if len(t) == SIG_TRADES and abs(s.get("profit_total_abs", 0) - SIG_PROFIT) < 1.5:
        tr = t
        print("# zip:", os.path.basename(z))
        break
if tr is None:
    raise SystemExit("зип не найден по сигнатуре")

rows = []
for pair, s in tr.groupby("pair"):
    pa = s["profit_abs"]; pr = s["profit_ratio"]
    w = pa[pa > 0].sum(); l = pa[pa < 0].sum()
    rows.append({"Pair": pair, "Trades": len(pa), "AvgProfitPct": pr.mean() * 100,
                 "TotUSDT": pa.sum(), "TotPct": pa.sum() / WALLET * 100,
                 "Wins": int((pa > 0).sum()), "Draws": int((pa == 0).sum()), "Losses": int((pa < 0).sum()),
                 "Exp": pa.mean(), "PF": (w / abs(l)) if l < 0 else float("inf")})
rows.sort(key=lambda r: -r["TotUSDT"])

print("| Pair | Trades | Avg Profit % | Tot Profit USDT | Tot Profit % | Wins | Draws | Losses | Expectancy | Profit Factor |")
print("|------|------:|------:|------:|------:|--:|--:|--:|------:|------:|")
for r in rows:
    pf = "inf" if r["PF"] == float("inf") else f"{r['PF']:.2f}"
    print("| %s | %d | %.2f%% | %.3f | %.2f%% | %d | %d | %d | %.2f | %s |" % (
        r["Pair"], r["Trades"], r["AvgProfitPct"], r["TotUSDT"], r["TotPct"],
        r["Wins"], r["Draws"], r["Losses"], r["Exp"], pf))

pos = [r["Pair"].replace("/USDT:USDT", "") for r in rows if r["TotUSDT"] > 0]
neg = [r["Pair"].replace("/USDT:USDT", "") for r in rows if r["TotUSDT"] <= 0]
print(f"\n# POS ({len(pos)}): {', '.join(pos)}")
print(f"# NEG ({len(neg)}): {', '.join(neg)}")
