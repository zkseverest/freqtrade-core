"""
Пофичевый скан линии MACross — ПО ГОДАМ, по протоколу агента 06.

⛔ «Средняя температура по больнице» запрещена: одно число IC по всей истории маскирует
признаки, работающие в один год и ломающиеся в другой. Здесь двухуровневый подход,
адаптированный к одной паре (роль «пар» играют ГОДЫ):

  Уровень 1 — внутри года: IC каждого признака на барах креста этого года + число событий.
  Уровень 2 — между годами: матрица присутствия «в скольких из N лет признак попал в топ-15»
              и устойчивость знака. Устойчивый признак = топ-15 в ≥70% лет И знак не флипает.

Плацебо-нуль (обязателен, агент 06 п.3): циркулярный сдвиг признака сохраняет его
автокорреляцию, но рвёт выравнивание с меткой. p95 |IC| по сдвигам = порог, который реальный
признак обязан бить. Без этого порога |IC| на 40–60 событиях читать нельзя.

Запуск:
  cd /home/dev/trade/analytics
  python3 -m target_lab._macross_featscan --target ma_cross_outcome
  python3 -m target_lab._macross_featscan --target ma_cross_outcome --top 25 --placebo 300
"""
from __future__ import annotations

import argparse
import os
import importlib
import inspect
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "/home/dev/trade")

from feature_lab.core.pipeline import build_all_groups  # noqa: E402
from analytics.signals.ma_cross_any import compute as cross_mask  # noqa: E402

DATA = os.environ.get(
    "MACROSS_DATA",
    "/home/dev/trade/user-data-ai/data/binance/futures/ETH_USDT_USDT-4h-futures.feather")
GROUPS = ["ma_geometry", "ma_geometry_ext", "ma_cross_context"]
YEARS = [2022, 2023, 2024, 2025, 2026]
TOP_N = 15                    # размер топа для матрицы присутствия (агент 06)
STABLE_SHARE = 0.70           # ≥70% лет — устойчивый признак


def _ic(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10 or np.nanstd(x[ok]) == 0:
        return np.nan
    return float(spearmanr(x[ok], y[ok]).correlation)


def _placebo_p95(col: pd.Series, y: pd.Series, pos: np.ndarray,
                 n_rep: int, rng: np.random.Generator) -> float:
    """
    p95 |IC| при циркулярном сдвиге признака.

    Сдвиг сохраняет автокорреляцию ряда и его распределение, но разрушает связь с меткой —
    это корректный нуль для временного ряда (перемешивание такой нуль завышает).
    """
    v = col.to_numpy(float)
    n = len(v)
    yv = y.to_numpy(float)
    out = np.empty(n_rep)
    for i in range(n_rep):
        sh = rng.integers(50, n - 50)
        out[i] = abs(_ic(np.roll(v, sh)[pos], yv))
    return float(np.nanpercentile(out, 95))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="ma_cross_outcome")
    ap.add_argument("--params", default='{"horizon":24}')
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--top", type=int, default=TOP_N)
    ap.add_argument("--placebo", type=int, default=200)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    df = pd.read_feather(DATA).set_index("date")
    df = df[~df.index.duplicated(keep="first")].sort_index()
    mask = cross_mask(df).fillna(False)

    mod = importlib.import_module(f"target_lab.targets.{args.target}")
    kw = {k: v for k, v in json.loads(args.params).items()
          if k in inspect.signature(mod.compute).parameters}
    y = mod.compute(df, **kw)

    X, _ = build_all_groups(df, args.groups.split(","))
    feats = list(X.columns)

    rng = np.random.default_rng(20260811)
    rows: list[dict] = []
    year_events: dict[int, int] = {}
    year_pos: dict[int, np.ndarray] = {}
    year_y: dict[int, pd.Series] = {}

    for yr in YEARS:
        sel = mask.to_numpy() & (df.index.year == yr) & y.notna().to_numpy()
        pos = np.flatnonzero(sel)
        year_events[yr] = len(pos)
        year_pos[yr] = pos
        year_y[yr] = y.iloc[pos]

    print(f"Событий (кресты EMA10/50) по годам: " +
          ", ".join(f"{yr}: {year_events[yr]}" for yr in YEARS))
    print(f"Признаков: {len(feats)} | плацебо-повторов: {args.placebo}\n")

    # плацебо-порог считаем по году с медианным числом событий — он общий для чтения таблицы
    ref_yr = sorted(YEARS, key=lambda k: year_events[k])[len(YEARS) // 2]
    pl_ref = _placebo_p95(X[feats[0]], year_y[ref_yr], year_pos[ref_yr], args.placebo, rng)

    for f in feats:
        col = X[f]
        rec: dict = {"feature": f}
        ics, pls = [], []
        for yr in YEARS:
            pos, yy = year_pos[yr], year_y[yr]
            ic = _ic(col.to_numpy(float)[pos], yy.to_numpy(float))
            pl = _placebo_p95(col, yy, pos, args.placebo, rng)
            rec[f"ic_{yr}"] = ic
            rec[f"pl_{yr}"] = pl
            ics.append(ic); pls.append(pl)
        arr = np.array(ics, dtype=float)
        ok = np.isfinite(arr)
        rec["median_abs_ic"] = float(np.nanmedian(np.abs(arr)))
        rec["n_beat_placebo"] = int(sum(1 for a, b in zip(ics, pls)
                                        if np.isfinite(a) and abs(a) > b))
        pos_years = int(np.nansum(arr[ok] > 0)); neg_years = int(np.nansum(arr[ok] < 0))
        rec["sign_consistency"] = max(pos_years, neg_years)
        rec["n_years"] = int(ok.sum())
        rec["sign"] = "+" if pos_years >= neg_years else "−"
        rows.append(rec)

    res = pd.DataFrame(rows)

    # матрица присутствия: в скольких годах признак вошёл в топ-N по |IC| этого года
    presence = pd.Series(0, index=res["feature"])
    for yr in YEARS:
        s = res.set_index("feature")[f"ic_{yr}"].abs().dropna()
        for f in s.nlargest(args.top).index:
            presence[f] += 1
    res["top15_years"] = res["feature"].map(presence)
    res["stable"] = ((res["top15_years"] >= np.ceil(STABLE_SHARE * len(YEARS))) &
                     (res["sign_consistency"] >= 4) & (res["n_beat_placebo"] >= 3))

    res = res.sort_values(["stable", "top15_years", "median_abs_ic"], ascending=False)
    if args.out:
        res.to_csv(args.out, index=False)
        print(f"сохранено: {args.out}\n")

    print(f"Плацебо-порог |IC| (год {ref_yr}, {year_events[ref_yr]} событий): ~{pl_ref:.3f}")
    print(f"Признаков, прошедших все три условия (топ-{args.top} в ≥4/5 лет, знак ≥4/5, "
          f"бьёт плацебо ≥3/5): {int(res['stable'].sum())} из {len(res)}\n")

    show = res.head(30)
    hdr = (f"{'признак':44s}|" + "".join(f"{yr:>8d}|" for yr in YEARS) +
           f"{'мед|IC|':>8s}|{'знак':>5s}|{'>плац':>6s}|{'топ15':>6s}")
    print(hdr); print("-" * len(hdr))
    for _, r in show.iterrows():
        line = f"{r['feature'][:44]:44s}|"
        for yr in YEARS:
            v = r[f"ic_{yr}"]
            beat = np.isfinite(v) and abs(v) > r[f"pl_{yr}"]
            line += f"{('*' if beat else ' ')}{v:+7.3f}|" if np.isfinite(v) else f"{'—':>8s}|"
        line += (f"{r['median_abs_ic']:8.3f}|{r['sign']:>5s}|"
                 f"{r['n_beat_placebo']:>4d}/5|{r['top15_years']:>4d}/5")
        print(line + ("  ✅" if r["stable"] else ""))
    print("\n* — |IC| этого года бьёт плацебо-порог этого года")


if __name__ == "__main__":
    main()
