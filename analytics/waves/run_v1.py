"""
V1: частота сетапов W3 и PF/WR голого правила (без ML) по парам × ТФ × вариантам ZigZag × триггерам × периодам.

Запуск: cd /home/dev/trade && python3 -m analytics.waves.run_v1 [--pairs BTC ETH ...] [--out analytics/waves/runs/v1]
Выход: events.parquet (все сетапы с исходами), summary_by_config.csv, summary_by_pair.csv, summary.md
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analytics.waves.data import period_of, prepare
from analytics.waves.setup import wave3_events
from analytics.waves.zigzag import zigzag_atr

PAIRS_DEFAULT = ["BTC", "ETH", "SOL", "XRP", "BNB", "ADA", "DOGE", "AVAX", "LINK", "ZEC"]
TFS = ["1h", "4h", "1d"]
THRS = [1.5, 2.5, 4.0]
SOURCES = ["hl", "close"]
PERIODS = ["2024", "2025", "H1-2026"]


def md(df: pd.DataFrame) -> str:
    """Markdown-таблица без зависимости от tabulate (индекс выводится колонками)."""
    d = df.reset_index()
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in d.iterrows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append("" if np.isnan(v) else (f"{v:.2f}" if abs(v) < 1000 else f"{v:.0f}"))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pf(x: pd.Series) -> float:
    """Profit factor по ряду pnl (доли)."""
    g = x[x > 0].sum()
    b = -x[x < 0].sum()
    return float(g / b) if b > 0 else (np.inf if g > 0 else np.nan)


def agg(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Сводка по ключам: n, WR и PF для TP1 и TP2, средний pnl (%)."""
    rows = []
    for key, g in df.groupby(keys, dropna=False):
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        row["n"] = len(g)
        for name in ("tp1", "tp2"):
            x = g[f"{name}_pnl"].dropna()
            row[f"n_{name}"] = len(x)
            row[f"wr_{name}"] = round(float((x > 0).mean()), 3) if len(x) else np.nan
            row[f"pf_{name}"] = round(pf(x), 2) if len(x) else np.nan
            row[f"avg_{name}_pct"] = round(float(x.mean() * 100), 3) if len(x) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """Точка входа V1."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="*", default=PAIRS_DEFAULT)
    ap.add_argument("--out", default="analytics/waves/runs/v1")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    all_ev: list[pd.DataFrame] = []
    t0 = time.time()
    for pair in args.pairs:
        for tf in TFS:
            try:
                df = prepare(pair, tf)
            except FileNotFoundError:
                print(f"[skip] {pair} {tf}: нет данных", file=sys.stderr)
                continue
            for src in SOURCES:
                for thr in THRS:
                    piv = zigzag_atr(df, thr, src)
                    ev = wave3_events(df, piv, tf)
                    if ev.empty:
                        continue
                    ev["pair"], ev["tf"], ev["thr"], ev["src"] = pair, tf, thr, src
                    ev["n_pivots"] = len(piv)
                    ev["period"] = pd.to_datetime(ev["entry_date"], utc=True).map(period_of)
                    all_ev.append(ev)
            print(f"{pair} {tf}: готово ({time.time() - t0:.0f}s)", file=sys.stderr)

    ev = pd.concat(all_ev, ignore_index=True)
    ev = ev[ev["period"].notna()].copy()
    ev["side"] = np.where(ev["dir"] == 1, "long", "short")
    ev.to_parquet(out / "events.parquet", index=False)

    by_cfg = agg(ev, ["tf", "src", "thr", "trigger", "period"])
    by_pair = agg(ev, ["pair", "tf", "trigger", "period"])
    by_side = agg(ev, ["tf", "trigger", "side", "period"])
    by_cfg.to_csv(out / "summary_by_config.csv", index=False)
    by_pair.to_csv(out / "summary_by_pair.csv", index=False)
    by_side.to_csv(out / "summary_by_side.csv", index=False)

    # Частота сетапов в год на пару (по zz — один сетап = одна строка zz)
    zz = ev[ev.trigger == "zz"]
    freq = zz.groupby(["tf", "src", "thr", "period"]).size().rename("n_setups").reset_index()
    freq["per_pair_year"] = freq.apply(
        lambda r: r.n_setups / len(args.pairs) / (0.5 if r.period == "H1-2026" else 1.0), axis=1).round(1)
    freq.to_csv(out / "setup_frequency.csv", index=False)

    with open(out / "summary.md", "w") as f:
        f.write(f"# V1 — сетап W3, голое правило. Пары: {', '.join(args.pairs)}\n\n")
        f.write("## Частота сетапов (zz) на пару в год\n\n")
        f.write(freq.pivot_table(index=["tf", "src", "thr"], columns="period", values="per_pair_year").pipe(md) + "\n\n")
        for trig in ("zz", "brk", "cdl"):
            f.write(f"## Триггер {trig}: PF TP1 / PF TP2 по конфигу и периоду (все пары вместе)\n\n")
            sub = by_cfg[by_cfg.trigger == trig]
            for metric in ("pf_tp1", "pf_tp2", "wr_tp1", "n"):
                f.write(f"### {metric}\n\n")
                f.write(sub.pivot_table(index=["tf", "src", "thr"], columns="period", values=metric).pipe(md) + "\n\n")
        f.write("## По парам (триггер zz, TP1)\n\n")
        sub = by_pair[by_pair.trigger == "zz"]
        f.write(sub.pivot_table(index=["pair", "tf"], columns="period", values="pf_tp1").pipe(md) + "\n\n")
        f.write("## Лонг / шорт (TP1)\n\n")
        f.write(by_side.pivot_table(index=["tf", "trigger", "side"], columns="period", values="pf_tp1").pipe(md) + "\n\n")
    print(f"события: {len(ev)}; сводки → {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
