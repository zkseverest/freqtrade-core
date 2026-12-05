"""
§Ф6 (реюз bot20) — оффлайн-сравнение инверсионных связок на предсказаниях bot20.

Вход: preds bot20 (date, ppr_long/short, &-fwd_sharpe, do_predict) с VPS-2.
Паттерны PPR/OBS + SL/уровни — локально (patterns.py). Выход — ТОЧНАЯ реплика движка bot20:
  entry = open[i+1] (process_only_new_candles);
  SL: long = prev_low[i]×(1−0.001), short = prev_high[i]×(1+0.001);
  TP = entry ± risk×rr_ratio;  НЕТ тайм-экзита (minimal_roi 100) → держим до SL/TP (кап MAXBARS);
  издержки COST round-trip; плечо не в PnL% (умножает; сообщаем без плеча).

Связки входа (порог thr=min_sharpe 0.6, как у бота):
  A (invert_gate) — fade: pat_long & fwd≤thr → SHORT; pat_short & fwd≥−thr → LONG.
  C (model_vs_pattern) — идём за уверенным на противоположном паттерне:
                         pat_short & fwd>+thr → LONG; pat_long & fwd<−thr → SHORT.
  raw — fade всех (нижний бенчмарк).
  orig — исходный бот (валидация харнесса): pat_long & fwd>thr → LONG; pat_short & fwd<−thr → SHORT.

Запуск: python3 analytics/inversion_lab/analyze_inv_reuse.py --preds scratchpad/ml_ab/preds_v18fi20 --rr 1.0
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

from discriminator import load_ohlcv   # noqa: E402
from patterns import ppr, obs           # noqa: E402

THR = 0.6
COST = 0.0012
SL_OFFSET = 0.001
MAXBARS = 240            # кап удержания (нет тайм-экзита)
OOS_SPLIT = pd.Timestamp("2026-01-01", tz="UTC")


def sim_trade(o, h, l, c, i, direction, rr, stop_mode="mirror", atr=None, k=1.0):
    """entry=open[i+1], без тайм-экзита. stop_mode задаёт SL/TP:
       mirror   — FADE-геометрия (совпадает со стратегией v18_fi_INV): TP=«бывший стоп» прямого PPR
                  (long→prev_high×(1+off), short→prev_low×(1−off)); reward=|entry−TP|;
                  SL=reward/rr по другую сторону (rr=1 → симметрия, RR 1:1);
       bot      — SL=prev_low/high×(1±off) (родной стоп bot20, под направление ПАТТЕРНА);
       fade_bar — SL за экстремумом СИГНАЛЬНОГО бара; TP=risk×rr;
       atr      — SL=entry∓k×ATR[i]; TP=risk×rr."""
    n = len(c)
    te = i + 1
    if te >= n or i < 1:
        return None
    entry = o[te]
    long = direction == "long"
    if stop_mode == "mirror":
        if long:
            tp = h[i - 1] * (1.0 + SL_OFFSET); reward = tp - entry
            sl = entry - reward / rr
        else:
            tp = l[i - 1] * (1.0 - SL_OFFSET); reward = entry - tp
            sl = entry + reward / rr
        if reward <= 0 or (reward / rr) <= 0:
            return None
    else:
        if stop_mode == "bot":
            sl = l[i - 1] * (1.0 - SL_OFFSET) if long else h[i - 1] * (1.0 + SL_OFFSET)
        elif stop_mode == "fade_bar":
            sl = l[i] * (1.0 - SL_OFFSET) if long else h[i] * (1.0 + SL_OFFSET)
        elif stop_mode == "atr":
            a = atr[i] if atr is not None else np.nan
            if not np.isfinite(a) or a <= 0:
                return None
            sl = entry - k * a if long else entry + k * a
        else:
            return None
        risk = entry - sl if long else sl - entry
        if risk <= 0:
            return None
        tp = entry + risk * rr if long else entry - risk * rr
    sl_dist = (entry - sl) / entry if long else (sl - entry) / entry
    tp_dist = (tp - entry) / entry if long else (entry - tp) / entry
    end = min(te + MAXBARS, n - 1)
    for t in range(te, end + 1):
        if long:
            if l[t] <= sl:
                return (-sl_dist - COST, "loss")
            if h[t] >= tp:
                return (tp_dist - COST, "win")
        else:
            if h[t] >= sl:
                return (-sl_dist - COST, "loss")
            if l[t] <= tp:
                return (tp_dist - COST, "win")
    raw = (c[end] - entry) / entry if long else (entry - c[end]) / entry
    return (raw - COST, "timeout")


def variant_trades(long_idx, short_idx, fwd, variant):
    """Список (i, direction) по связке."""
    tr = []
    if variant == "A":
        tr += [(i, "short") for i in long_idx if fwd[i] <= THR]
        tr += [(i, "long") for i in short_idx if fwd[i] >= -THR]
    elif variant == "C":
        tr += [(i, "long") for i in short_idx if fwd[i] > THR]
        tr += [(i, "short") for i in long_idx if fwd[i] < -THR]
    elif variant == "raw":
        tr += [(i, "short") for i in long_idx]
        tr += [(i, "long") for i in short_idx]
    elif variant == "orig":
        tr += [(i, "long") for i in long_idx if fwd[i] > THR]
        tr += [(i, "short") for i in short_idx if fwd[i] < -THR]
    return tr


def agg(pnls, outs, dates):
    if not pnls:
        return dict(n=0)
    pnls = np.array(pnls); dates = pd.to_datetime(pd.Series(dates), utc=True)
    wins = np.array([o == "win" for o in outs])
    gains = pnls[pnls > 0].sum(); losses = -pnls[pnls < 0].sum()
    return dict(n=len(pnls), wr=wins.mean() * 100, ev=pnls.mean() * 100,
                tot=pnls.sum() * 100, pf=(gains / losses if losses > 0 else np.inf))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="scratchpad/ml_ab/preds_v18fi20")
    ap.add_argument("--rr", type=float, default=1.0)
    ap.add_argument("--stop", default="mirror", choices=["mirror", "bot", "fade_bar", "atr"])
    ap.add_argument("--k", type=float, default=1.0, help="ATR-множитель для stop=atr")
    ap.add_argument("--validate", action="store_true", help="orig+ppr+rr2 для сверки с бэктестом bot20")
    args = ap.parse_args()
    pred_dir = ROOT / args.preds

    PATTERNS = {"PPR": ppr, "OBS": obs}
    VARIANTS = ["A", "C", "raw"]
    rows = {(pat, v): {"pnl": [], "out": [], "date": []} for pat in PATTERNS for v in VARIANTS}
    val = {"pnl": [], "out": [], "date": []}

    for f in sorted(pred_dir.glob("*.feather")):
        pair = f.stem.replace("_USDT_USDT", "")
        preds = pd.read_feather(f)
        preds["date"] = pd.to_datetime(preds["date"], utc=True)
        try:
            df = load_ohlcv(pair)
        except FileNotFoundError:
            continue
        df["date"] = pd.to_datetime(df["date"], utc=True)
        pm = df.merge(preds[["date", "&-fwd_sharpe", "do_predict"]], on="date", how="left")
        o, h, l, c = (pm[x].to_numpy() for x in ["open", "high", "low", "close"])
        atr = pm["atr"].to_numpy()
        fwd = pm["&-fwd_sharpe"].to_numpy()
        dop = (pm["do_predict"] == 1).to_numpy()
        dates_all = pm["date"].to_numpy()

        for pat_name, pat_fn in PATTERNS.items():
            p = pat_fn(df)
            long_m = p["long"] & dop & np.isfinite(fwd)
            short_m = p["short"] & dop & np.isfinite(fwd)
            long_idx = np.where(long_m)[0]; short_idx = np.where(short_m)[0]
            for v in VARIANTS:
                for i, d in variant_trades(long_idx, short_idx, fwd, v):
                    r = sim_trade(o, h, l, c, i, d, args.rr, args.stop, atr, args.k)
                    if r is None:
                        continue
                    rows[(pat_name, v)]["pnl"].append(r[0])
                    rows[(pat_name, v)]["out"].append(r[1])
                    rows[(pat_name, v)]["date"].append(dates_all[i])
            if args.validate and pat_name == "PPR":
                for i, d in variant_trades(long_idx, short_idx, fwd, "orig"):
                    r = sim_trade(o, h, l, c, i, d, 2.0, "bot")   # bot20 RR=2
                    if r:
                        val["pnl"].append(r[0]); val["out"].append(r[1]); val["date"].append(dates_all[i])

    def block(period_mask, label):
        print(f"\n===== {label} =====")
        print(f"{'связка':12s} {'N':>5} {'WR%':>5} {'EV%':>7} {'PF':>5} {'total%':>8}")
        for pat in PATTERNS:
            for v in VARIANTS:
                d = rows[(pat, v)]
                dts = pd.to_datetime(pd.Series(d["date"]), utc=True) if d["date"] else pd.Series([], dtype="datetime64[ns, UTC]")
                if period_mask is None:
                    sel = slice(None)
                    a = agg(d["pnl"], d["out"], d["date"])
                else:
                    m = period_mask(dts).to_numpy()
                    pn = list(np.array(d["pnl"])[m]); ou = list(np.array(d["out"])[m]); dt = list(np.array(d["date"])[m])
                    a = agg(pn, ou, dt)
                if a["n"] == 0:
                    continue
                pf = a["pf"]; pf_s = f"{pf:.2f}" if np.isfinite(pf) else "inf"
                print(f"{pat+'-'+v:12s} {a['n']:>5} {a['wr']:>5.1f} {a['ev']:>+7.3f} {pf_s:>5} {a['tot']:>+8.1f}")

    print(f"#### РЕЮЗ bot20 — инверсия (RR={args.rr}, стоп={args.stop}{('/k'+str(args.k)) if args.stop=='atr' else ''}, "
          f"порог {THR}, издержки {COST:.2%}, без тайм-экзита) ####")
    block(None, "ВЕСЬ ПЕРИОД 2025-2026")
    block(lambda dt: dt < OOS_SPLIT, "IS 2025")
    block(lambda dt: dt >= OOS_SPLIT, "OOS 2026")

    if args.validate and val["pnl"]:
        a = agg(val["pnl"], val["out"], val["date"])
        print(f"\n---- ВАЛИДАЦИЯ (orig PPR, RR=2, как боевой bot20): N{a['n']} WR{a['wr']:.1f}% "
              f"EV{a['ev']:+.3f}% PF{a['pf']:.2f} total{a['tot']:+.1f}% ----")
        print("   (ожидание: знак/масштаб близки к бэктесту bot20 −593 из родителя §10)")


if __name__ == "__main__":
    main()
