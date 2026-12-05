"""
Ф2б — Бэктест H1 (полная инверсия / fade пробоя), без ML. Проверка на OOS.

Мотивация: дискриминатор показал у OBS (breakout-паттерн) плюсовой in-sample EV зеркала при
низких издержках (широкий структурный стоп, costR≈0.06). H3 (реклейм) провалился на всех
паттернах — но H1 для OBS не проверялся честным бэктестом. Здесь: fade сетапа.

Логика (fade OBS long → SHORT; зеркально):
  сигнал на t0, E=close, L=структурный SL (для OBS long — low OB-бара, ниже E), R=E−L.
  Fade = вход ПРОТИВ сигнала на open[t0+1]:
    short: TP_f = L (старый SL, профит ≈R), SL_f = E + TP_K×R (старый TP, убыток TP_K×R).
  Ценз: дистанция TP_f ≥ 0.5%. Издержки 0.12% RT. Горизонт 12h. OOS: 2025 vs H1-2026.
  Свип TP_K ∈ {1,1.5,2,3} (RR зеркала = 1:TP_K — «риск TP_K ради 1»).

Запуск: python3 analytics/inversion_lab/fade_h1.py --pattern obs --queue q1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analytics"))
sys.path.insert(0, str(ROOT / "analytics/inversion_lab"))

from discriminator import load_ohlcv, build_setups, QUEUES   # noqa: E402

COST_RT = 0.0012
FLOOR_TP = 0.005
TRADE_HORIZON = 12
OOS_SPLIT = pd.Timestamp("2026-01-01", tz="UTC")


def simulate_fade(o, h, l, c, dates, s, TP_K):
    """Fade сетапа: вход против сигнала на след. open, TP=старый SL, SL=старый TP (mirror)."""
    i0 = int(s["i"])
    E, L, R, direction = s["entry"], s["sl_level"], s["R"], s["direction"]
    n = len(c)
    t_entry = i0 + 1
    if t_entry >= n:
        return None
    entry = o[t_entry]
    fade_long = direction == "short"     # fade шорта = лонг, fade лонга = шорт

    if fade_long:                         # исходный short: L выше E; fade long, TP=L (вверх)
        TP = L
        S = entry - TP_K * R
    else:                                 # исходный long: L ниже E; fade short, TP=L (вниз)
        TP = L
        S = entry + TP_K * R

    tp_dist = (TP - entry) / entry if fade_long else (entry - TP) / entry
    sl_dist = (entry - S) / entry if fade_long else (S - entry) / entry
    if tp_dist <= 0 or sl_dist <= 0:
        return None
    if tp_dist < FLOOR_TP:
        return {"status": "censored"}

    end = min(t_entry + TRADE_HORIZON, n - 1)
    pnl, status = None, "timeout"
    for t in range(t_entry, end + 1):
        if fade_long:
            hit_sl = l[t] <= S
            hit_tp = h[t] >= TP
        else:
            hit_sl = h[t] >= S
            hit_tp = l[t] <= TP
        if hit_sl:
            status, pnl = "loss", -sl_dist - COST_RT
            break
        if hit_tp:
            status, pnl = "win", tp_dist - COST_RT
            break
    if pnl is None:
        exit_c = c[end]
        raw = (exit_c - entry) / entry if fade_long else (entry - exit_c) / entry
        pnl = raw - COST_RT
    return {"status": status, "pnl": float(pnl), "date": dates[t_entry],
            "rr": float(tp_dist / sl_dist), "pair": s.get("pair", "")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="obs")
    ap.add_argument("--queue", default="q1")
    args = ap.parse_args()

    pair_data = {}
    for pair in QUEUES[args.queue]:
        df = load_ohlcv(pair)
        setups = build_setups(df, args.pattern)
        arrs = (df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(),
                df["close"].to_numpy(), df["date"].to_numpy())
        pair_data[pair] = (arrs, setups)

    print(f"=== H1 FADE  {args.pattern.upper()} / {args.queue.upper()}  "
          f"(ценз TP≥{FLOOR_TP:.1%}, издержки {COST_RT:.2%}) ===\n")
    print(f"{'TP_K':>4} | {'N':>4} {'WR%':>5} {'avgRR':>5} {'EV%':>6} {'total%':>7} | "
          f"{'IS EV%':>6} {'IS tot':>7} | {'OOS EV%':>7} {'OOS tot':>7}")
    print("-" * 78)
    for TP_K in (1.0, 1.5, 2.0, 3.0):
        trades = []
        for pair, (arrs, setups) in pair_data.items():
            o, h, l, c, dates = arrs
            for _, s in setups.iterrows():
                s = dict(s); s["pair"] = pair
                r = simulate_fade(o, h, l, c, dates, pd.Series(s), TP_K)
                if r is None or r["status"] == "censored":
                    continue
                trades.append(r)
        if not trades:
            continue
        d = pd.DataFrame(trades); d["date"] = pd.to_datetime(d["date"], utc=True)
        wr = (d["status"] == "win").mean() * 100
        ev = d["pnl"].mean() * 100
        tot = d["pnl"].sum() * 100
        iss = d[d["date"] < OOS_SPLIT]; oos = d[d["date"] >= OOS_SPLIT]
        print(f"{TP_K:>4} | {len(d):>4} {wr:>5.1f} {d['rr'].mean():>5.2f} {ev:>+6.2f} {tot:>+7.1f} | "
              f"{iss['pnl'].mean()*100:>+6.2f} {iss['pnl'].sum()*100:>+7.1f} | "
              f"{oos['pnl'].mean()*100:>+7.2f} {oos['pnl'].sum()*100:>+7.1f}")


if __name__ == "__main__":
    main()
