"""
Фаза 0 — ПОЛНОЕ дерево исходов (безусловное, сумма = 100% сетапов).

В отличие от discriminator.py (условное распределение ТОЛЬКО среди коснувшихся стопа),
здесь каждый сетап попадает ровно в одну взаимоисключающую корзину на горизонте 12h.

Логика first-hit исходного сетапа (структурный SL=1R, TP=TP_K×R):
  WIN         — TP достигнут РАНЬШЕ касания уровня SL (ушёл к профиту, не вернувшись к стопу);
  SL_FIRST    — уровень SL коснулись раньше TP → далее подраздел по развороту:
      · RECLAIM (H3)      — после касания цена вернулась к входу (level+1R) раньше продолжения;
      · CONTINUATION (H2) — после касания цена ушла за уровень на ≥1R раньше реклейма;
      · CHOP             — ни то ни другое в пределах 12h;
  TIMEOUT     — за 12h не достигнут ни TP, ни уровень SL (болтанка в коридоре).

Запуск: python3 analytics/inversion_lab/full_tree.py --tp 2.0 --queue q1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analytics"))
sys.path.insert(0, str(ROOT / "analytics/inversion_lab"))

from discriminator import load_ohlcv, build_setups, QUEUES   # noqa: E402

J_REVERSAL = 12   # окно классификации разворота после касания стопа (фиксировано, независимо от горизонта гонки)


def full_outcome(df: pd.DataFrame, s: pd.Series, TP_K: float, horizon: int) -> str:
    """Взаимоисключающий исход сетапа: гонка TP vs SL в пределах `horizon` баров."""
    i = int(s["i"])
    high, low = df["high"].to_numpy(), df["low"].to_numpy()
    n = len(df)
    entry, sl_level, R, direction = s["entry"], s["sl_level"], s["R"], s["direction"]

    if direction == "long":
        tp = entry + TP_K * R
    else:
        tp = entry - TP_K * R

    # 1) first-hit TP vs уровень SL в пределах горизонта
    t_touch = None
    for t in range(i + 1, min(i + 1 + horizon, n)):
        if direction == "long":
            hit_sl = low[t] <= sl_level
            hit_tp = high[t] >= tp
        else:
            hit_sl = high[t] >= sl_level
            hit_tp = low[t] <= tp
        if hit_sl:                     # SL при неоднозначности бара (консервативно) → проверяем раньше TP
            t_touch = t
            break
        if hit_tp:
            return "WIN"
    if t_touch is None:
        return "TIMEOUT"

    # 2) подраздел разворота после касания уровня
    if direction == "long":
        cont_barrier = sl_level - R
        reclaim_barrier = entry
    else:
        cont_barrier = sl_level + R
        reclaim_barrier = entry
    for t in range(t_touch, min(t_touch + J_REVERSAL + 1, n)):
        if direction == "long":
            hit_cont = low[t] <= cont_barrier
            hit_reclaim = high[t] >= reclaim_barrier
        else:
            hit_cont = high[t] >= cont_barrier
            hit_reclaim = low[t] <= reclaim_barrier
        if hit_cont and hit_reclaim:
            return "SL_CHOP"
        if hit_cont:
            return "SL_CONTINUATION"
        if hit_reclaim:
            return "SL_RECLAIM"
    return "SL_CHOP"


BUCKETS = ["WIN", "SL_RECLAIM", "SL_CONTINUATION", "SL_CHOP", "TIMEOUT"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="ppr")
    ap.add_argument("--tp", type=float, default=2.0)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--queue", default="q1")
    args = ap.parse_args()

    pairs = QUEUES[args.queue]
    results = []
    for pair in pairs:
        df = load_ohlcv(pair)
        setups = build_setups(df, args.pattern)
        oc = setups.apply(lambda s: full_outcome(df, s, args.tp, args.horizon), axis=1)
        vc = oc.value_counts()
        n = len(oc)
        row = {"pair": pair, "n": int(n)}
        for b in BUCKETS:
            row[b] = int(vc.get(b, 0))
        results.append(row)

    out = ROOT / "scratchpad/inversion" / f"full_tree_{args.pattern}_{args.queue}_tp{args.tp}_h{args.horizon}.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    def pct(row, b):
        return row[b] / row["n"] * 100

    print(f"\n=== ПОЛНОЕ ДЕРЕВО ИСХОДОВ  PPR / {args.queue.upper()}  "
          f"(гориз.={args.horizon}h, TP={args.tp}R, SL=структурный 1R) ===\n")
    hdr = f"{'pair':6s} {'n':>5s} {'WIN':>6s} | {'SL→RECLAIM':>10s} {'SL→CONT':>8s} {'SL→CHOP':>8s} | {'TIMEOUT':>7s}"
    print(hdr); print("-" * len(hdr))
    agg = {b: 0 for b in BUCKETS}; N = 0
    for r in results:
        N += r["n"]
        for b in BUCKETS:
            agg[b] += r[b]
        print(f"{r['pair']:6s} {r['n']:5d} {pct(r,'WIN'):5.1f}% | "
              f"{pct(r,'SL_RECLAIM'):9.1f}% {pct(r,'SL_CONTINUATION'):7.1f}% {pct(r,'SL_CHOP'):7.1f}% | "
              f"{pct(r,'TIMEOUT'):6.1f}%")
    print("-" * len(hdr))
    print(f"{'Q1 агр':6s} {N:5d} {agg['WIN']/N*100:5.1f}% | "
          f"{agg['SL_RECLAIM']/N*100:9.1f}% {agg['SL_CONTINUATION']/N*100:7.1f}% {agg['SL_CHOP']/N*100:7.1f}% | "
          f"{agg['TIMEOUT']/N*100:6.1f}%")

    # свод: доля SL_FIRST и из неё реклейм
    sl_first = agg['SL_RECLAIM'] + agg['SL_CONTINUATION'] + agg['SL_CHOP']
    print(f"\nSL коснулись первым: {sl_first/N*100:.1f}% всех сетапов "
          f"(из них реклейм {agg['SL_RECLAIM']/sl_first*100:.1f}%, "
          f"cont {agg['SL_CONTINUATION']/sl_first*100:.1f}%, chop {agg['SL_CHOP']/sl_first*100:.1f}%)")
    print(f"«Свип-и-реклейм» (SL_RECLAIM) = {agg['SL_RECLAIM']/N*100:.1f}% ВСЕХ сетапов — адресный рынок H3")
    print(f"\nJSON: {out}")


if __name__ == "__main__":
    main()
