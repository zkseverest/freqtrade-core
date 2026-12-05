#!/usr/bin/env python3
"""
Форма годового результата бэктеста: не только Σ PnL / PF, а «как шла кривая».

Для каждого zip-результата freqtrade печатает: N, PnL, PF, max DD (abs, от кумулятивной кривой
по сделкам), самый длинный период под водой (дни), доля положительных месяцев, худший скользящий
3-месячный PnL, доля PnL от топ-5 сделок, помесячный PnL. Нужен для критерия отсева вариантов,
у которых плюс сделан одним-двумя отрезками, а остальное время — провал.

Использование: python3 yearly_shape.py <zip…> [--json]
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd


def load_trades(zip_path: Path) -> tuple[str, pd.DataFrame, dict]:
    """Стратегия, сделки и сводка из zip-результата."""
    with zipfile.ZipFile(zip_path) as zf:
        stem = [Path(n).stem for n in zf.namelist()
                if n.endswith(".json") and not n.endswith("_config.json")][0]
        stats = json.loads(zf.read(f"{stem}.json"))
    strat, s = next(iter(stats["strategy"].items()))
    tr = pd.DataFrame(s["trades"])
    if not tr.empty:
        tr["close_date"] = pd.to_datetime(tr["close_date"], utc=True)
        tr["open_date"] = pd.to_datetime(tr["open_date"], utc=True)
        tr = tr.sort_values("close_date")
    return strat, tr, s


def shape(tr: pd.DataFrame, s: dict) -> dict:
    """Метрики формы кривой по сделкам."""
    if tr.empty:
        return {"N": 0}
    p = tr["profit_abs"].astype(float)
    cum = p.cumsum()
    peak = cum.cummax()
    dd = peak - cum
    # длиннейший период под водой (по датам закрытия сделок)
    under = (dd > 0).astype(int)
    longest_days = 0.0
    start = None
    for i, (d, u) in enumerate(zip(tr["close_date"], under)):
        if u and start is None:
            start = d
        if (not u) and start is not None:
            longest_days = max(longest_days, (d - start).total_seconds() / 86400)
            start = None
    if start is not None:
        longest_days = max(longest_days, (tr["close_date"].iloc[-1] - start).total_seconds() / 86400)
    monthly = p.groupby(tr["close_date"].dt.to_period("M")).sum()
    roll3 = monthly.rolling(3).sum().dropna()
    top5 = p.nlargest(5).sum()
    gross_win = p[p > 0].sum()
    gross_loss = -p[p < 0].sum()
    return {
        "N": int(len(p)),
        "PnL": round(float(p.sum()), 1),
        "PF": round(float(gross_win / gross_loss), 3) if gross_loss > 0 else float("inf"),
        "maxDD_abs": round(float(dd.max()), 1),
        "maxDD_pct_stats": round(float(s.get("max_drawdown_account", 0) * 100), 2),
        "underwater_days_max": round(longest_days, 0),
        "months": int(len(monthly)),
        "pos_months_share": round(float((monthly > 0).mean()), 2),
        "worst_roll3m": round(float(roll3.min()), 1) if len(roll3) else None,
        "top5_share": round(float(top5 / p.sum()), 2) if p.sum() > 0 else None,
        "monthly": {str(k): round(float(v), 1) for k, v in monthly.items()},
    }


def main() -> int:
    """Точка входа."""
    ap = argparse.ArgumentParser()
    ap.add_argument("zips", nargs="+")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    rows = []
    for z in args.zips:
        strat, tr, s = load_trades(Path(z))
        r = {"run": Path(z).stem, "strategy": strat, **shape(tr, s)}
        rows.append(r)
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
        return 0
    print(f"{'run':<30} {'N':>4} {'PnL':>8} {'PF':>6} {'maxDD':>7} {'DD%':>6} {'underw.d':>8} {'mon+':>5} {'roll3min':>8} {'top5':>5}  помесячно")
    for r in rows:
        if r.get("N", 0) == 0:
            print(f"{r['run']:<30} {'0':>4}")
            continue
        mon = " ".join(f"{k[2:]}:{v:+.0f}" for k, v in r["monthly"].items())
        print(f"{r['run']:<30} {r['N']:>4} {r['PnL']:>8.1f} {r['PF']:>6.3f} {r['maxDD_abs']:>7.1f} {r['maxDD_pct_stats']:>6.2f} "
              f"{r['underwater_days_max']:>8.0f} {r['pos_months_share']:>5.2f} {str(r['worst_roll3m']):>8} {str(r['top5_share']):>5}  {mon}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
