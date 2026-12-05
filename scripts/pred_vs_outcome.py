"""
Связь величины предсказания (conviction) с исходом сделки — ДО внедрения сайзинга.
Стыкует трейды (pair, open_date) с &-fwd_sharpe на баре входа из feather-предсказаний.
conviction = |pred| (для long pred>0, short pred<0). Бьём по квинтилям + фикс-бинам.

Запуск: /root/analytics_venv/bin/python scripts/pred_vs_outcome.py <identifier> <n_trades> <profit_abs>
Пример:  ... v18_deriv 537 1751.901
"""
import zipfile, json, glob, os, re, sys
import numpy as np
import pandas as pd

IDENT = sys.argv[1]
SIG_TRADES = int(sys.argv[2])
SIG_PROFIT = float(sys.argv[3])
PRED_DIR = f"/root/freqtrade-ai/models/{IDENT}/backtesting_predictions"
BT_DIR = "/root/freqtrade-ai/backtest_results"


# ── 1. предсказания: все feather → [pair, date, pred, do_predict, DI] ──
def pair_from(fn):
    m = re.search(r"cb_([a-z0-9]+)_\d+_prediction", os.path.basename(fn))
    return m.group(1).upper() if m else None


frames = []
for f in glob.glob(PRED_DIR + "/*.feather"):
    p = pair_from(f)
    if not p:
        continue
    d = pd.read_feather(f)[["date", "&-fwd_sharpe", "do_predict", "DI_values"]].copy()
    d["pair"] = p
    frames.append(d)
preds = pd.concat(frames, ignore_index=True)
preds["date"] = pd.to_datetime(preds["date"], utc=True).dt.floor("h")
preds = preds.drop_duplicates(["pair", "date"], keep="last")
print(f"# predictions: {len(preds)} баров, пар {preds['pair'].nunique()}")


# ── 2. трейды из зипа по сигнатуре ──
def load_trades(z):
    with zipfile.ZipFile(z) as zf:
        tf = [n for n in zf.namelist() if n.endswith(".json") and ".meta" not in n and "config" not in n]
        if not tf:
            return None
        s = json.loads(zf.read(tf[0]))["strategy"]
        return pd.DataFrame(s[list(s.keys())[0]].get("trades", []))


tr = None
for z in sorted(glob.glob(BT_DIR + "/*.zip"), key=os.path.getmtime, reverse=True):
    try:
        t = load_trades(z)
    except Exception:
        continue
    if t is not None and len(t) == SIG_TRADES and abs(t["profit_abs"].sum() - SIG_PROFIT) < 2:
        tr = t
        print("# zip:", os.path.basename(z))
        break
if tr is None:
    raise SystemExit("зип не найден")

tr["pkey"] = tr["pair"].str.replace("/USDT:USDT", "", regex=False)
tr["date"] = pd.to_datetime(tr["open_date"], utc=True).dt.floor("h")

# ── 3. merge трейд ↔ предсказание на баре входа ──
m = tr.merge(preds, left_on=["pkey", "date"], right_on=["pair", "date"], how="left")
matched = m["&-fwd_sharpe"].notna().sum()
print(f"# трейдов: {len(m)}, состыковано с предсказанием: {matched} ({100*matched/len(m):.0f}%)\n")
m = m[m["&-fwd_sharpe"].notna()].copy()

# conviction = |pred| с учётом направления
m["is_short"] = m["is_short"].fillna(False).astype(bool)
m["conv"] = np.where(m["is_short"], -m["&-fwd_sharpe"], m["&-fwd_sharpe"])
m["win"] = (m["profit_abs"] > 0)
m["is_stop"] = m["exit_reason"].astype(str).str.contains("stop", case=False, na=False)


def stats(df):
    return pd.Series({
        "n": len(df),
        "WR%": 100 * df["win"].mean(),
        "avg_prof%": 100 * df["profit_ratio"].mean(),
        "sum_USDT": df["profit_abs"].sum(),
        "stop%": 100 * df["is_stop"].mean(),
        "avg_loss": df.loc[~df["win"], "profit_abs"].mean(),
        "avg_win": df.loc[df["win"], "profit_abs"].mean(),
    })


# ── 4. квинтили conviction ──
m["q"] = pd.qcut(m["conv"], 5, labels=["Q1(низ)", "Q2", "Q3", "Q4", "Q5(выс)"], duplicates="drop")
print("=== Квинтили conviction = |предсказанный Шарп| ===")
g = m.groupby("q", observed=True).apply(stats, include_groups=False)
print(g.to_string(float_format=lambda x: f"{x:.2f}"))
# границы квинтилей
print("\nграницы conv по квинтилям:", [round(x, 3) for x in m["conv"].quantile([0, .2, .4, .6, .8, 1]).tolist()])

# ── 5. фикс-бины ──
bins = [0.55, 0.7, 0.85, 1.0, 1.25, 1.6, 99]
labels = ["0.6-0.7", "0.7-0.85", "0.85-1.0", "1.0-1.25", "1.25-1.6", "1.6+"]
m["b"] = pd.cut(m["conv"], bins=bins, labels=labels)
print("\n=== Фикс-бины conviction ===")
print(m.groupby("b", observed=True).apply(stats, include_groups=False).to_string(float_format=lambda x: f"{x:.2f}"))

# ── 6. корреляции (одно число) ──
sp_prof = m["conv"].corr(m["profit_ratio"], method="spearman")
sp_win = m["conv"].corr(m["win"].astype(float), method="spearman")
print(f"\nSpearman conv↔profit_ratio: {sp_prof:+.3f} | conv↔win: {sp_win:+.3f}")
print(f"Spearman DI↔profit_ratio: {m['DI_values'].corr(m['profit_ratio'], method='spearman'):+.3f} (DI — мера 'вне распределения')")
