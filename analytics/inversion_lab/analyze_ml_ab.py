"""
§Ф4 — A/B «ценность ML-гейта» v18_fi. Оффлайн-анализ по выгруженным предсказаниям.

Вход: preds_v18fi/<pair>.feather (date, ppr_long, ppr_short, &-fwd_sharpe, do_predict) с VPS-2.
Локально: OHLCV 1h + структурный SL паттерна PPR (patterns.ppr). Выход сделки одинаковый для
ВСЕХ вариантов гейта: структурный SL + TP=2R + тайм-экзит 12h, издержки 0.12%. Изолирует
маржинальную ценность ML-гейта на ОДНИХ И ТЕХ ЖЕ сетапах паттерна.

Популяции (порог min_sharpe=0.6, как у ботов):
  NOGATE  — все ppr-бары с do_predict=1 (без ML-фильтра);
  ML-HIGH — что боты торгуют: long fwd_sharpe>+0.6 / short fwd_sharpe<−0.6;
  ML-LOW  — что боты ПРОПУСКАЮТ: long fwd_sharpe≤+0.6 / short fwd_sharpe≥−0.6.

Вывод-ключ: EV(HIGH) vs EV(NOGATE). Если HIGH хуже — ML-гейт вредит (отбирает хуже случайного).
Если ML-LOW лучше HIGH — модель анти-предиктивна (кандидат «обучать на убыток» / инверсия гейта).

Запуск: python3 analytics/inversion_lab/analyze_ml_ab.py --preds scratchpad/ml_ab/preds_v18fi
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

from discriminator import load_ohlcv, build_setups   # noqa: E402

THR = 0.6
COST_RT = 0.0012
TP_K = 2.0
HORIZON = 12
OOS_SPLIT = pd.Timestamp("2026-01-01", tz="UTC")


def sim_pnl(o, h, l, c, s):
    """PnL% сетапа: структурный SL, TP=TP_K×R, тайм-экзит HORIZON, издержки 0.12%."""
    i = int(s["i"]); n = len(c)
    entry, sl, R, long = s["entry"], s["sl_level"], s["R"], s["direction"] == "long"
    tp = entry + TP_K * R if long else entry - TP_K * R
    sl_dist = (entry - sl) / entry if long else (sl - entry) / entry
    tp_dist = (tp - entry) / entry if long else (entry - tp) / entry
    end = min(i + HORIZON, n - 1)
    for t in range(i + 1, end + 1):
        hit_sl = (l[t] <= sl) if long else (h[t] >= sl)
        hit_tp = (h[t] >= tp) if long else (l[t] <= tp)
        if hit_sl:
            return -sl_dist - COST_RT, "loss"
        if hit_tp:
            return tp_dist - COST_RT, "win"
    exit_c = c[end]
    raw = (exit_c - entry) / entry if long else (entry - exit_c) / entry
    return raw - COST_RT, "timeout"


def agg(df):
    if df.empty:
        return dict(n=0, wr=np.nan, ev=np.nan, tot=np.nan)
    return dict(n=len(df), wr=(df.outcome == "win").mean() * 100,
                ev=df.pnl.mean() * 100, tot=df.pnl.sum() * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="scratchpad/ml_ab/preds_v18fi")
    args = ap.parse_args()
    pred_dir = ROOT / args.preds

    rows = []
    for f in sorted(pred_dir.glob("*.feather")):
        pair = f.stem.replace("_USDT_USDT", "")
        preds = pd.read_feather(f)
        preds["date"] = pd.to_datetime(preds["date"], utc=True)
        try:
            df = load_ohlcv(pair)
        except FileNotFoundError:
            print(f"нет локальных OHLCV для {pair}, пропуск"); continue
        setups = build_setups(df, "ppr")
        if setups.empty:
            continue
        setups["date"] = df["date"].to_numpy()[setups["i"].to_numpy()]
        setups["date"] = pd.to_datetime(setups["date"], utc=True)
        m = setups.merge(preds[["date", "&-fwd_sharpe", "do_predict"]], on="date", how="inner")
        o, h, l, c = (df[x].to_numpy() for x in ["open", "high", "low", "close"])
        res = m.apply(lambda s: sim_pnl(o, h, l, c, s), axis=1, result_type="expand")
        m["pnl"], m["outcome"] = res[0], res[1]
        m["pair"] = pair
        rows.append(m)

    if not rows:
        print("НЕТ данных предсказаний — прогон ещё не завершён?"); return
    A = pd.concat(rows, ignore_index=True)
    A = A[A["do_predict"] == 1].copy()
    sh = A["&-fwd_sharpe"]; long = A["direction"] == "long"

    # маски популяций
    high = (long & (sh > THR)) | (~long & (sh < -THR))
    low = ~high
    pops = {"NOGATE (без ML)": A, "ML-HIGH (боты)": A[high], "ML-LOW (пропуск ботов)": A[low]}

    def block(sub, title):
        print(f"\n===== {title} =====")
        print(f"{'популяция':24s} {'N':>5} {'WR%':>5} {'EV%':>7} {'total%':>8}")
        for name, d in pops.items():
            d2 = d if sub is None else d[sub(d)]
            a = agg(d2)
            print(f"{name:24s} {a['n']:>5} {a['wr']:>5.1f} {a['ev']:>+7.3f} {a['tot']:>+8.1f}")

    print(f"#### A/B ЦЕННОСТЬ ML-ГЕЙТА (v18_fi, порог {THR}, TP={TP_K}R, издержки {COST_RT:.2%}) ####")
    block(None, "ВЕСЬ ПЕРИОД")
    block(lambda d: d["date"] < OOS_SPLIT, "2025 (IS)")
    block(lambda d: d["date"] >= OOS_SPLIT, "2026 H1 (OOS)")

    # свод-вердикт
    ev_ng = agg(A)["ev"]; ev_hi = agg(A[high])["ev"]; ev_lo = agg(A[low])["ev"]
    print("\n---- ВЕРДИКТ ----")
    print(f"EV: NOGATE {ev_ng:+.3f}% | ML-HIGH {ev_hi:+.3f}% | ML-LOW {ev_lo:+.3f}%")
    if ev_hi < ev_ng:
        print("→ ML-гейт ВРЕДИТ: отобранные моделью сетапы хуже, чем все подряд.")
        if ev_lo > ev_hi:
            print("→ модель АНТИ-предиктивна: пропущенные ею сетапы лучше отобранных → 'обучать на убыток'/инверсия гейта осмысленна.")
    else:
        print("→ ML-гейт помогает (EV HIGH ≥ NOGATE): гипотеза 'ML виноват' на этом движке НЕ подтверждается.")

    # по парам (Q1-подмножество особенно)
    print(f"\n---- По парам: EV% NOGATE / HIGH / LOW (весь период) ----")
    for pair, g in A.groupby("pair"):
        gl = g["direction"] == "long"; gsh = g["&-fwd_sharpe"]
        gh = (gl & (gsh > THR)) | (~gl & (gsh < -THR))
        print(f"{pair:6s}  NG {agg(g)['ev']:+.3f}  HI {agg(g[gh])['ev']:+.3f}  LO {agg(g[~gh])['ev']:+.3f}  (N {len(g)})")


if __name__ == "__main__":
    main()
