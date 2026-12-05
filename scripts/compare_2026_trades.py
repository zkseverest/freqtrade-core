"""
Сравнение сделок в окне 2026-01..2026-05 между:
  A) 4-мес ран single_g3_30p (+652, wallet=1000, БЕЗ seed)   — из S3-эпохи матрицы
  B) 17-мес ран single_g3 @ wallet=5000 (seed=42)            — sg3_seed_w5k
Вопрос: совпадают ли сделки (pair + open_date) в общем окне?
Запуск: /root/analytics_venv/bin/python scripts/compare_2026_trades.py
"""
import zipfile, json, glob, os
import pandas as pd

DIR = "/root/freqtrade-ai/backtest_results"

def load_trades(zpath):
    with zipfile.ZipFile(zpath) as zf:
        tf = [n for n in zf.namelist() if n.endswith(".json") and "meta" not in n and "config" not in n]
        if not tf:
            return None, None
        data = json.loads(zf.read(tf[0]))
        strat = list(data.get("strategy", {}).keys())
        if not strat:
            return None, None
        s = data["strategy"][strat[0]]
        tr = pd.DataFrame(s.get("trades", []))
        return tr, s.get("profit_total_abs", 0)

# Находим A (237 трейдов, +651.7) и B (~-2164)
zips = sorted(glob.glob(DIR + "/*.zip"), key=os.path.getmtime, reverse=True)
A = B = None
for z in zips:
    try:
        tr, prof = load_trades(z)
    except Exception:
        continue
    if tr is None or tr.empty:
        continue
    if A is None and len(tr) == 237 and abs(prof - 651.7) < 5:
        A = (z, tr, prof)
    if B is None and abs(prof + 2164) < 30 and len(tr) > 900:
        B = (z, tr, prof)

print("A (4-мес +652):", os.path.basename(A[0]) if A else "НЕ НАЙДЕН", "| trades", len(A[1]) if A else "-")
print("B (17-мес w5k):", os.path.basename(B[0]) if B else "НЕ НАЙДЕН", "| trades", len(B[1]) if B else "-")
if not A or not B:
    raise SystemExit("Не нашёл оба зипа — уточнить вручную")

def win2026(tr):
    tr = tr.copy()
    tr["open"] = pd.to_datetime(tr["open_date"], utc=True)
    m = (tr["open"] >= "2026-01-01") & (tr["open"] < "2026-05-01")
    return tr[m]

a = win2026(A[1]); b = win2026(B[1])
print("\n=== Окно 2026-01-01 .. 2026-05-01 ===")
print("A сделок в окне:", len(a), "| B сделок в окне:", len(b))

# ключ сделки: (pair, open_date до часа)
def keys(tr):
    return set(zip(tr["pair"], tr["open"].dt.floor("h")))
ka, kb = keys(a), keys(b)
inter = ka & kb
print("Совпадающих (pair+час входа):", len(inter), "из A=%d / B=%d" % (len(ka), len(kb)))
print("Доля совпадений: %.1f%% от A, %.1f%% от B" % (100*len(inter)/max(1,len(ka)), 100*len(inter)/max(1,len(kb))))

# Сколько пар вообще общих в окне
pa = set(a["pair"]); pb = set(b["pair"])
print("\nПар торговалось в окне: A=%d, B=%d, общих=%d" % (len(pa), len(pb), len(pa & pb)))

# P&L окна
print("\nP&L окна 2026 Q1: A=%+.0f USDT, B=%+.0f USDT" % (a["profit_abs"].sum(), b["profit_abs"].sum()))
