"""AUC и калибровка мета-классификатора P(tp) по фактическим сделкам бэктеста.

Методология классификации §5: качество модели меряется AUC/logloss/калибровкой, а не
только деньгами — это отделяет вопрос «есть ли сигнал» от вопроса «как его монетизировать
порогом». Здесь AUC считается на баре ВХОДА: различает ли модель исход среди тех сетапов,
куда стратегия действительно вошла.

Usage (внутри контейнера freqtrade):
    python3 sol_cls_auc.py <zip-с-трейдами> <identifier-модели>
"""
from __future__ import annotations

import glob
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = "/freqtrade/user_data/models"


def load_trades(zip_path: str) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as z:
        name = [n for n in z.namelist()
                if n.endswith(".json") and "config" not in n and "market_change" not in n][0]
        import json
        d = json.loads(z.read(name))
    k = list(d["strategy"].keys())[0]
    tr = pd.DataFrame(d["strategy"][k]["trades"])
    tr["open_date"] = pd.to_datetime(tr["open_date"], utc=True)
    return tr


def main() -> None:
    zip_path, ident = sys.argv[1], sys.argv[2]
    tr = load_trades(zip_path)
    files = sorted(glob.glob(f"{ROOT}/{ident}/backtesting_predictions/*.feather"))
    pred = pd.concat([pd.read_feather(f) for f in files], ignore_index=True)
    pred["date"] = pd.to_datetime(pred["date"], utc=True)

    m = tr.merge(pred[["date", "tp"]], left_on="open_date", right_on="date", how="left")
    print(f"сделок={len(tr)}, сматчено с P(tp)={int(m['tp'].notna().sum())}")
    print("exit_reason:", m["exit_reason"].value_counts().to_dict())

    m = m[m["tp"].notna()].copy()
    # успех сделки = положительный результат (TP-барьер достигнут раньше стопа/таймаута)
    y = (m["profit_ratio"] > 0).astype(int).to_numpy()
    p = m["tp"].to_numpy(dtype=float)
    if y.sum() in (0, len(y)):
        print("один класс среди сделок — AUC не определён")
        return

    # AUC через ранги (Mann-Whitney), без sklearn
    order = np.argsort(p)
    ranks = np.empty(len(p), dtype=float)
    ranks[order] = np.arange(1, len(p) + 1)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    auc = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    print(f"\nAUC(вход) = {auc:.3f}   (0.5 = пол шума)  win={n_pos} loss={n_neg} "
          f"WR={100.0 * n_pos / len(y):.1f}%")
    print(f"средняя P(tp): у выигравших {p[y == 1].mean():.3f}, "
          f"у проигравших {p[y == 0].mean():.3f}, разрыв {p[y == 1].mean() - p[y == 0].mean():+.3f}")

    # Калибровка: сравнение предсказанной вероятности с фактической долей побед по децилям
    print("\nкалибровка (квинтили по P(tp)):")
    qs = pd.qcut(p, 5, duplicates="drop", labels=False)
    for q in sorted(set(qs)):
        sel = qs == q
        print(f"  Q{q + 1}: n={sel.sum():>4}  P(tp)~{p[sel].mean():.3f}  "
              f"факт WR={100.0 * y[sel].mean():5.1f}%  "
              f"ср.profit={100.0 * m['profit_ratio'].to_numpy()[sel].mean():+.3f}%")


if __name__ == "__main__":
    main()
