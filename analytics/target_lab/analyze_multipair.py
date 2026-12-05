"""
Мультипарный честный анализ Forward Sharpe / Sortino (h12, h24).

Методология (агент 06): per-pair → between-pairs, БЕЗ «средней температуры».
Сначала метрики по каждой паре, потом матрица согласованности знака/силы.

НЕ использует тавтологический оракул. Меряет:
  - IC (signed): past-моментум → будущий risk-adj возврат. Знак = momentum(+)/reversal(-).
  - corr(Sortino, Sharpe): проверка что Sortino не дубль Sharpe (на всех парах).
  - corr(h12, h24): дублируют ли горизонты (нужен ли AND).
  - AND-edge: честная направленная точность фильтра «бычий на обоих гориз.».

Векторизованные compute эквивалентны target_lab.targets.forward_{sharpe,sortino}
(loop-версиям), но в ~100× быстрее — нужно для 36 пар.

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab.analyze_multipair
"""
import glob
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from target_lab.core.data import load_feather

USERDATA = "/home/dev/trade/user-data-ai"
TF = "1h"
TIMERANGE = "20240101-20260101"
HORIZONS = [12, 24]
DATA_DIR = f"{USERDATA}/data/binance/futures"


# ---------- векторизованные таргеты/фичи (эквив. target-модулям) ----------
def fwd_sharpe(close: pd.Series, h: int) -> pd.Series:
    ret = close.pct_change()
    m = ret.rolling(h).mean().shift(-h)
    s = ret.rolling(h).std(ddof=1).shift(-h).replace(0, np.nan)
    return m / s * np.sqrt(h)


def fwd_sortino(close: pd.Series, h: int) -> pd.Series:
    ret = close.pct_change()
    m = ret.rolling(h).mean().shift(-h)
    neg2 = np.minimum(ret, 0.0) ** 2
    dd = np.sqrt(neg2.rolling(h).mean().shift(-h)).replace(0, np.nan)
    return (m / dd * np.sqrt(h)).clip(-10, 10)


def past_sharpe(close: pd.Series, h: int) -> pd.Series:
    ret = close.pct_change()
    return ret.rolling(h).mean() / ret.rolling(h).std(ddof=1).replace(0, np.nan) * np.sqrt(h)


def past_sortino(close: pd.Series, h: int) -> pd.Series:
    ret = close.pct_change()
    neg2 = np.minimum(ret, 0.0) ** 2
    dd = np.sqrt(neg2.rolling(h).mean()).replace(0, np.nan)
    return ret.rolling(h).mean() / dd * np.sqrt(h)


def _ic(feature: pd.Series, target: pd.Series) -> float:
    d = pd.concat([feature, target], axis=1).dropna()
    if len(d) < 100:
        return float("nan")
    return float(spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0])


def analyze_pair(close: pd.Series) -> dict:
    r = {"n": int(close.notna().sum())}
    sh = {h: fwd_sharpe(close, h) for h in HORIZONS}
    so = {h: fwd_sortino(close, h) for h in HORIZONS}
    for h in HORIZONS:
        r[f"ic_sh{h}"] = _ic(past_sharpe(close, h), sh[h])
        r[f"ic_so{h}"] = _ic(past_sortino(close, h), so[h])
    # redundancy
    r["corr_so_sh24"] = float(pd.concat([sh[24], so[24]], axis=1).corr("spearman").iloc[0, 1])
    r["corr_h12_h24"] = float(pd.concat([sh[12], sh[24]], axis=1).corr("spearman").iloc[0, 1])
    # honest AND-filter edge (h24 direction)
    ps12, ps24 = past_sharpe(close, 12), past_sharpe(close, 24)
    th12, th24 = 0.5 * ps12.std(), 0.5 * ps24.std()
    fnet24 = close.pct_change(24).shift(-24)
    base = (fnet24 > 0).mean()
    both = ((ps12 > th12) & (ps24 > th24)).reindex(close.index).fillna(False)
    r["and_n%"] = float(100 * both.sum() / len(both))
    r["and_edge"] = float((fnet24[both] > 0).mean() - base) if both.sum() > 50 else float("nan")
    return r


def main() -> None:
    files = sorted(glob.glob(f"{DATA_DIR}/*-1h-futures.feather"))
    rows = {}
    for f in files:
        pair = os.path.basename(f).replace("-1h-futures.feather", "").replace("_USDT_USDT", "")
        try:
            df = load_feather(USERDATA, "binance",
                              os.path.basename(f).split("-")[0].replace("_", "/", 1).replace("_", ":", 1),
                              TF, "futures", TIMERANGE)
        except Exception:
            df = pd.read_feather(f)
            df["date"] = pd.to_datetime(df["date"], utc=True)
            df = df.set_index("date").sort_index()
            s, e = TIMERANGE.split("-")
            df = df.loc[s:e]
        rows[pair] = analyze_pair(df["close"])

    res = pd.DataFrame(rows).T
    res = res.sort_values("ic_sh12")  # самые сильные разворотные сверху

    # ---------- per-pair ----------
    print("=" * 84)
    print("PER-PAIR  (отсортировано по ic_sh12; знак − = reversal, + = momentum)")
    print("=" * 84)
    show = res[["n", "ic_sh12", "ic_sh24", "ic_so12", "corr_so_sh24", "corr_h12_h24", "and_edge"]]
    print(show.round(4).to_string())

    # ---------- between-pairs ----------
    print("\n" + "=" * 84)
    print("BETWEEN-PAIRS  (согласованность, не средняя температура)")
    print("=" * 84)
    n = len(res)
    for col, label in [("ic_sh12", "IC sharpe h12"), ("ic_sh24", "IC sharpe h24")]:
        v = res[col].dropna()
        neg = (v < -0.04).sum()
        pos = (v > 0.04).sum()
        print(f"{label:<16} median={v.median():+.4f}  |  "
              f"|IC|>0.04: reversal(−)={neg}/{n}  momentum(+)={pos}/{n}  "
              f"диапазон=[{v.min():+.3f},{v.max():+.3f}]")
    print(f"\ncorr(Sortino,Sharpe) h24:  median={res['corr_so_sh24'].median():.3f}  "
          f"min={res['corr_so_sh24'].min():.3f}  → {'дубль на ВСЕХ парах' if res['corr_so_sh24'].min()>0.9 else 'есть пары где Sortino отличается'}")
    print(f"corr(h12,h24) sharpe:      median={res['corr_h12_h24'].median():.3f}  "
          f"min={res['corr_h12_h24'].min():.3f}  max={res['corr_h12_h24'].max():.3f}")
    ae = res["and_edge"].dropna()
    print(f"AND-edge:                  median={ae.median():+.4f}  "
          f"положительных={int((ae>0).sum())}/{len(ae)}  "
          f"диапазон=[{ae.min():+.3f},{ae.max():+.3f}]")

    # ---------- аномалии ----------
    print("\nАНОМАЛИИ:")
    mom = res[res["ic_sh12"] > 0.04]
    if len(mom):
        print(f"  momentum-пары (ic_sh12>+0.04): {list(mom.index)}")
    strong_rev = res[res["ic_sh12"] < -0.06]
    if len(strong_rev):
        print(f"  сильный reversal (ic_sh12<−0.06): {list(strong_rev.index)}")
    pos_edge = res[res["and_edge"] > 0.02]
    if len(pos_edge):
        print(f"  положительный AND-edge>0.02: {list(pos_edge.index)}")
    if not len(mom) and not len(pos_edge):
        print("  momentum-формулировка и AND-фильтр не работают НИ НА ОДНОЙ паре")

    out = "runs/target_lab/multipair_sharpe_sortino_summary.csv"
    res.round(5).to_csv(out)
    print(f"\nCSV: {out}")


if __name__ == "__main__":
    main()
