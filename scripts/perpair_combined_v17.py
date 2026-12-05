"""Сводная per-pair таблица A_t06 vs D_nospw (markdown). Запуск: analytics_venv python."""
import zipfile, json, glob, os
import pandas as pd

DIR = "/root/freqtrade-ai/backtest_results"
TARGETS = {"A": (548, 1564.465), "D": (708, 1557.456)}


def load(z):
    with zipfile.ZipFile(z) as zf:
        tf = [n for n in zf.namelist() if n.endswith(".json") and ".meta" not in n and "config" not in n]
        if not tf:
            return None
        d = json.loads(zf.read(tf[0]))
        st = d.get("strategy", {})
        return st[list(st.keys())[0]] if st else None


found = {}
for z in sorted(glob.glob(DIR + "/*.zip"), key=os.path.getmtime, reverse=True):
    try:
        s = load(z)
    except Exception:
        continue
    if not s:
        continue
    tr = pd.DataFrame(s.get("trades", []))
    prof = s.get("profit_total_abs", 0)
    n = len(tr)
    for k, (tn, tp) in TARGETS.items():
        if k not in found and n == tn and abs(prof - tp) < 1:
            found[k] = tr


def pp(tr):
    out = {}
    for pair, s in tr.groupby("pair"):
        pa = s["profit_abs"]
        w = pa[pa > 0].sum()
        l = pa[pa < 0].sum()
        out[pair.replace("/USDT:USDT", "")] = {
            "p": pa.sum(), "n": len(pa), "pf": (w / abs(l)) if l < 0 else 99.9
        }
    return out


A = pp(found["A"])
D = pp(found["D"])
allp = sorted(set(A) | set(D), key=lambda x: -(A.get(x, {}).get("p", 0) + D.get(x, {}).get("p", 0)))

print("| Пара | A:profit | A:n | A:PF | D:profit | D:n | D:PF | статус |")
print("|------|------:|--:|--:|------:|--:|--:|------|")
for p in allp:
    a = A.get(p)
    d = D.get(p)
    an = ("%+.0f" % a["p"]) if a else "—"
    dn = ("%+.0f" % d["p"]) if d else "—"
    apf = ("%.2f" % a["pf"]) if a else "—"
    dpf = ("%.2f" % d["pf"]) if d else "—"
    at = a["n"] if a else "—"
    dt = d["n"] if d else "—"
    aneg = bool(a and a["p"] < 0)
    dneg = bool(d and d["p"] < 0)
    st = "❌❌ оба−" if (aneg and dneg) else ("❌A−" if aneg else ("❌D−" if dneg else "✅"))
    print("| %s | %s | %s | %s | %s | %s | %s | %s |" % (p, an, at, apf, dn, dt, dpf, st))
