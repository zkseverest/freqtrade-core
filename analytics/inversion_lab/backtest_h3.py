"""
Ф1 — Бэктест H3 (реклейм после свипа), без ML, PPR / Q1.

Логика (long; short зеркально), см. журнал §Ф1:
  PPR long на t0: E=close(C2), L=low(C1), R_orig=E−L.
  1) СВИП: первый бар t в (t0, t0+W] с low<L. Нет свипа → сделки нет.
  2) РЕКЛЕЙМ: от свипа до Rc баров — первый бар с close>L (трек sweep_ext=min low). Нет → сделки нет.
  3) ВХОД: open следующего бара после реклейма (реалистично).
  4) СТОП: S=sweep_ext−β·ATR.  R_h3=entry−S.
  5) ТЕЙК: TP-A=E (цель реклейма) либо TP-B=entry+m·R_h3.
  6) ЦЕНЗ: дистанция TP ≥ 0.5% цены без плеча, иначе трейд отбракован.
  7) ТАЙМ-ЭКЗИТ: 12h от входа.
Издержки 0.12% round-trip. PnL в % без плеча. OOS: 2025 vs H1-2026. Бакеты глубины свипа.

Запуск: python3 analytics/inversion_lab/backtest_h3.py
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

COST_RT = 0.0012          # round-trip издержки, доля
FLOOR_TP = 0.005          # ⛔ ценз: минимальная дистанция TP, доля цены (0.5% без плеча)
TRADE_HORIZON = 12        # баров на сделку от входа
OOS_SPLIT = pd.Timestamp("2026-01-01", tz="UTC")


def simulate_h3(o, h, l, c, dates, s, W, Rc, beta, tp_mode):
    """Одна попытка H3 по сетапу s. Возвращает dict исхода или None (нет сделки/ценз)."""
    i0 = int(s["i"])
    E, L, R_orig, atr, direction = s["entry"], s["sl_level"], s["R"], s["atr"], s["direction"]
    n = len(c)
    long = direction == "long"

    # 1) свип: первый прокол уровня
    t_pierce = None
    for t in range(i0 + 1, min(i0 + 1 + W, n)):
        if (long and l[t] < L) or (not long and h[t] > L):
            t_pierce = t
            break
    if t_pierce is None:
        return None  # no_sweep

    # 2) реклейм: close обратно за уровень, трек экстремума свипа
    sweep_ext = l[t_pierce] if long else h[t_pierce]
    t_reclaim = None
    for t in range(t_pierce, min(t_pierce + 1 + Rc, n)):
        sweep_ext = min(sweep_ext, l[t]) if long else max(sweep_ext, h[t])
        if (long and c[t] > L) or (not long and c[t] < L):
            t_reclaim = t
            break
    if t_reclaim is None:
        return None  # no_reclaim (continuation/chop)

    # 3) вход на open следующего бара
    t_entry = t_reclaim + 1
    if t_entry >= n:
        return None
    entry = o[t_entry]

    # 4) стоп под свип-экстремумом
    S = sweep_ext - beta * atr if long else sweep_ext + beta * atr
    R_h3 = (entry - S) if long else (S - entry)
    if R_h3 <= 0:
        return None

    # 5) тейк
    if tp_mode == "E":
        TP = E
    else:  # "m<float>"
        m = float(tp_mode[1:])
        TP = entry + m * R_h3 if long else entry - m * R_h3
    tp_dist = (TP - entry) / entry if long else (entry - TP) / entry
    if tp_dist <= 0:
        return None

    # 6) ценз 0.5%
    if tp_dist < FLOOR_TP:
        return {"status": "censored"}

    sl_dist = (entry - S) / entry if long else (S - entry) / entry

    # 7) симуляция first-hit от входа
    end = min(t_entry + TRADE_HORIZON, n - 1)
    outcome, pnl = "timeout", None
    for t in range(t_entry, end + 1):
        if long:
            hit_sl = l[t] <= S
            hit_tp = h[t] >= TP
        else:
            hit_sl = h[t] >= S
            hit_tp = l[t] <= TP
        if hit_sl:                       # неоднозначность бара → консервативно SL
            outcome, pnl = "loss", -sl_dist - COST_RT
            break
        if hit_tp:
            outcome, pnl = "win", tp_dist - COST_RT
            break
    if pnl is None:                      # таймаут — выход по close
        exit_c = c[end]
        raw = (exit_c - entry) / entry if long else (entry - exit_c) / entry
        pnl = raw - COST_RT

    return {
        "status": outcome, "pnl": float(pnl),
        "date": dates[t_entry], "direction": direction,
        "sweep_depth": float((L - sweep_ext) / R_orig) if long else float((sweep_ext - L) / R_orig),
        "rr": float(tp_dist / sl_dist), "tp_dist": float(tp_dist), "sl_dist": float(sl_dist),
    }


def run_config(pair_data, W, Rc, beta, tp_mode):
    """Прогон одной конфигурации по всем парам. Возвращает список сделок (dict)."""
    trades = []
    for pair, (arrs, setups) in pair_data.items():
        o, h, l, c, dates = arrs
        for _, s in setups.iterrows():
            r = simulate_h3(o, h, l, c, dates, s, W, Rc, beta, tp_mode)
            if r is None or r["status"] == "censored":
                continue
            r["pair"] = pair
            trades.append(r)
    return trades


def agg(trades):
    if not trades:
        return {"n": 0}
    df = pd.DataFrame(trades)
    wins = (df["status"] == "win").sum()
    losses = (df["status"] == "loss").sum()
    resolved = wins + losses
    return {
        "n": len(df),
        "wr": round(wins / len(df), 3),
        "wr_resolved": round(wins / resolved, 3) if resolved else None,
        "ev_pct": round(float(df["pnl"].mean()) * 100, 3),
        "total_pct": round(float(df["pnl"].sum()) * 100, 1),
        "avg_rr": round(float(df["rr"].mean()), 2),
        "win": int(wins), "loss": int(losses), "timeout": int((df["status"] == "timeout").sum()),
    }


def driftless_be(avg_rr):
    """Геометрический breakeven-WR для среднего RR: 1/(1+RR)."""
    return 1.0 / (1.0 + avg_rr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default="q1")
    ap.add_argument("--pattern", default="ppr")
    args = ap.parse_args()
    pairs = QUEUES[args.queue]
    _q = args.queue
    pair_data = {}
    for pair in pairs:
        df = load_ohlcv(pair)
        setups = build_setups(df, args.pattern)
        arrs = (df["open"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(),
                df["close"].to_numpy(), df["date"].to_numpy())
        pair_data[pair] = (arrs, setups)

    # ---- Сетка ----
    grid = []
    for W in (6, 8, 12):
        for Rc in (2, 3):
            for tp_mode in ("E", "m1.5", "m2", "m3"):
                grid.append((W, Rc, 0.25, tp_mode))

    print(f"=== H3 БЭКТЕСТ  PPR / {_q.upper()}  (ценз TP≥{FLOOR_TP:.1%}, издержки {COST_RT:.2%}, гориз {TRADE_HORIZON}h) ===\n")
    print(f"Сетка (все {_q.upper()}, in-sample весь период):")
    hdr = f"{'W':>2} {'Rc':>2} {'TP':>4} | {'N':>5} {'WR%':>5} {'WRres%':>6} {'avgRR':>5} {'geoBE%':>6} {'EV%':>6} {'total%':>7} {'edge':>5}"
    print(hdr); print("-" * len(hdr))
    results = []
    for (W, Rc, beta, tp_mode) in grid:
        trades = run_config(pair_data, W, Rc, beta, tp_mode)
        a = agg(trades)
        if a["n"] == 0:
            continue
        be = driftless_be(a["avg_rr"]) * 100
        wr_res = (a["wr_resolved"] or 0) * 100
        edge = "+" if wr_res > be else "-"       # усл.WR выше геом. порога?
        print(f"{W:>2} {Rc:>2} {tp_mode:>4} | {a['n']:>5} {a['wr']*100:>5.1f} {wr_res:>6.1f} "
              f"{a['avg_rr']:>5.2f} {be:>6.1f} {a['ev_pct']:>+6.2f} {a['total_pct']:>+7.1f} {edge:>5}")
        results.append({"cfg": (W, Rc, beta, tp_mode), "agg": a, "trades": trades})

    # ---- Выбор дефолта для детального разреза: макс total_pct с EV>0 ----
    pos = [r for r in results if r["agg"]["ev_pct"] > 0]
    if not pos:
        print("\n⚠️ Нет конфигураций с положительным EV — H3 (базовый, без ML) не проходит на %s in-sample." % _q.upper())
        best = max(results, key=lambda r: r["agg"]["ev_pct"])
    else:
        best = max(pos, key=lambda r: r["agg"]["total_pct"])
    W, Rc, beta, tp_mode = best["cfg"]
    trades = best["trades"]
    print(f"\n--- Детальный разрез лучшего конфига: W={W} Rc={Rc} β={beta} TP={tp_mode} ---")

    dft = pd.DataFrame(trades)
    dft["date"] = pd.to_datetime(dft["date"], utc=True)

    # per-pair
    print(f"\n{'pair':6s} {'N':>4} {'WR%':>5} {'EV%':>6} {'total%':>7}")
    for pair, g in dft.groupby("pair"):
        w = (g["status"] == "win").mean()
        print(f"{pair:6s} {len(g):>4} {w*100:>5.1f} {g['pnl'].mean()*100:>+6.2f} {g['pnl'].sum()*100:>+7.1f}")

    # OOS split
    print(f"\n{'период':10s} {'N':>4} {'WR%':>5} {'EV%':>6} {'total%':>7}")
    for label, mask in [("2025(IS)", dft["date"] < OOS_SPLIT), ("2026H1(OOS)", dft["date"] >= OOS_SPLIT)]:
        g = dft[mask]
        if len(g):
            w = (g["status"] == "win").mean()
            print(f"{label:10s} {len(g):>4} {w*100:>5.1f} {g['pnl'].mean()*100:>+6.2f} {g['pnl'].sum()*100:>+7.1f}")

    # бакеты глубины свипа
    print(f"\n--- Бакеты глубины свипа d=(L−sweep)/R_orig ---")
    dft["d_bucket"] = pd.cut(dft["sweep_depth"], [-1, 0.25, 0.5, 1.0, 100],
                             labels=["<0.25", "0.25-0.5", "0.5-1.0", ">1.0"])
    print(f"{'bucket':10s} {'N':>4} {'WR%':>5} {'avgRR':>5} {'EV%':>6}")
    for b, g in dft.groupby("d_bucket", observed=True):
        if len(g):
            w = (g["status"] == "win").mean()
            print(f"{str(b):10s} {len(g):>4} {w*100:>5.1f} {g['rr'].mean():>5.2f} {g['pnl'].mean()*100:>+6.2f}")

    out = ROOT / ("scratchpad/inversion/backtest_h3_%s_%s.json" % (args.pattern, _q))
    out.write_text(json.dumps({"grid": [{"cfg": r["cfg"], "agg": r["agg"]} for r in results]},
                              indent=2, ensure_ascii=False))
    print(f"\nJSON сетки: {out}")


if __name__ == "__main__":
    main()
