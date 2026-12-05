"""
Per-pair таблица v18_deriv в формате для сравнения версий:
Pair | Trades | Avg Profit % | Tot Profit USDT | Tot Profit % | Wins | Draws | Losses | Expectancy | Profit Factor
Expectancy = mean(profit_abs) USDT/сделку (как во freqtrade). Tot Profit % = profit_abs/5000.
Запуск: /root/analytics_venv/bin/python scripts/perpair_table_v18deriv.py
"""
import zipfile, json, glob, os
import pandas as pd

DIR = "/root/freqtrade-ai/backtest_results"
WALLET = 5000.0
SIG_TRADES, SIG_PROFIT = 537, 1751.901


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
    if len(t) == SIG_TRADES and abs(s.get("profit_total_abs", 0) - SIG_PROFIT) < 1:
        tr = t
        print("# zip:", os.path.basename(z))
        break
if tr is None:
    raise SystemExit("v18_deriv зип не найден по сигнатуре")

rows = []
for pair, s in tr.groupby("pair"):
    pa = s["profit_abs"]
    pr = s["profit_ratio"]
    n = len(pa)
    wins = int((pa > 0).sum()); draws = int((pa == 0).sum()); losses = int((pa < 0).sum())
    w = pa[pa > 0].sum(); l = pa[pa < 0].sum()
    pf = (w / abs(l)) if l < 0 else float("inf")
    rows.append({
        "Pair": pair, "Trades": n,
        "AvgProfitPct": pr.mean() * 100,
        "TotProfitUSDT": pa.sum(),
        "TotProfitPct": pa.sum() / WALLET * 100,
        "Wins": wins, "Draws": draws, "Losses": losses,
        "Expectancy": pa.mean(),                 # USDT/сделку
        "PF": pf,
    })
rows.sort(key=lambda r: -r["TotProfitUSDT"])

print("| Pair | Trades | Avg Profit % | Tot Profit USDT | Tot Profit % | Wins | Draws | Losses | Expectancy | Profit Factor |")
print("|------|------:|------:|------:|------:|--:|--:|--:|------:|------:|")
for r in rows:
    pf = "inf" if r["PF"] == float("inf") else f"{r['PF']:.2f}"
    print("| %s | %d | %.2f%% | %.3f | %.2f%% | %d | %d | %d | %.2f | %s |" % (
        r["Pair"], r["Trades"], r["AvgProfitPct"], r["TotProfitUSDT"], r["TotProfitPct"],
        r["Wins"], r["Draws"], r["Losses"], r["Expectancy"], pf))

# списки для FI-анализа
pos = [r["Pair"].replace("/USDT:USDT", "") for r in rows if r["TotProfitUSDT"] > 0]
neg = [r["Pair"].replace("/USDT:USDT", "") for r in rows if r["TotProfitUSDT"] <= 0]
print(f"\n# ПРИБЫЛЬНЫЕ ({len(pos)}): {', '.join(pos)}")
print(f"# УБЫТОЧНЫЕ ({len(neg)}): {', '.join(neg)}")
