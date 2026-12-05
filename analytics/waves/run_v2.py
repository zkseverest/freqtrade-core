"""
V2: калибровка WaveZones — вероятность разворота у консенсус-зоны в зависимости от числа голосов,
против плацебо (зоны той же ширины на случайном расстоянии из эмпирического распределения).

Оценка зоны (support; resistance зеркально):
  touch   — в течение H1 баров после появления low ≤ hi (цена вошла в зону), при этом не пробила lo − m в том же баре
  success — после касания в течение H2 баров high ≥ hi + BOUNCE×ATR раньше, чем low < lo − m
  fail    — пробой раньше отскока (или в одном баре с касанием)
  undecided — ни того ни другого за H2

Запуск: python3 -m analytics.waves.run_v2 [--pairs ...] [--sets V5 V7 V10] [--out analytics/waves/runs/v2]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analytics.waves.data import period_of, prepare
from analytics.waves.run_v1 import PAIRS_DEFAULT, md
from analytics.waves.zones import VARIANT_SETS, Level, cluster_levels, variant_events

BW_ATR = 1.5      # полоса кластеризации, ×ATR 1h
MARGIN_ATR = 0.5  # допуск пробоя за край зоны
BOUNCE_ATR = 1.0  # отскок от края зоны = успех
H1, H2 = 168, 48  # окна ожидания касания и исхода (1h баров)
DEDUP_BARS = 24
MAX_DIST_ATR = 12.0
N_PLACEBO = 2


def evaluate(side: int, lo: float, hi: float, t: int, h: np.ndarray, l: np.ndarray, a: np.ndarray) -> tuple[str, int]:
    """Исход зоны: ('none'|'success'|'fail'|'undecided', бар касания или -1)."""
    n = len(h)
    m = MARGIN_ATR * a[t]
    bounce = BOUNCE_ATR * a[t]
    touch = -1
    for tau in range(t + 1, min(n, t + 1 + H1)):
        if side == 1:
            if l[tau] <= hi:
                if l[tau] < lo - m:
                    return "fail", tau
                touch = tau
                break
        else:
            if h[tau] >= lo:
                if h[tau] > hi + m:
                    return "fail", tau
                touch = tau
                break
    if touch < 0:
        return "none", -1
    for tau in range(touch, min(n, touch + 1 + H2)):
        if side == 1:
            broke = l[tau] < lo - m
            bounced = h[tau] >= hi + bounce
        else:
            broke = h[tau] > hi + m
            bounced = l[tau] <= lo - bounce
        if broke:
            return "fail", touch
        if bounced and tau > touch:
            return "success", touch
        if bounced and tau == touch and not broke:
            # касание и отскок в одном баре — не считаем (неизвестен порядок)
            continue
    return "undecided", touch


TOUCH_F_ATR = 0.25  # допуск касания центра зоны (фиксированная геометрия)
BREAK_F_ATR = 1.0   # пробой центра на 1 ATR = провал


def evaluate_fixed(side: int, mid: float, t: int, h: np.ndarray, l: np.ndarray, a: np.ndarray, bounce_atr: float = BOUNCE_ATR) -> str:
    """
    Оценка с фиксированной геометрией от ЦЕНТРА зоны (ширина зоны не влияет):
    касание — цена в пределах mid ± TOUCH_F×ATR; успех — отскок на BOUNCE×ATR от центра раньше пробоя центра на BREAK_F×ATR.
    """
    n = len(h)
    tol = TOUCH_F_ATR * a[t]
    brk = BREAK_F_ATR * a[t]
    bounce = bounce_atr * a[t]
    touch = -1
    for tau in range(t + 1, min(n, t + 1 + H1)):
        if side == 1:
            if l[tau] <= mid + tol:
                if l[tau] < mid - brk:
                    return "fail"
                touch = tau
                break
        else:
            if h[tau] >= mid - tol:
                if h[tau] > mid + brk:
                    return "fail"
                touch = tau
                break
    if touch < 0:
        return "none"
    for tau in range(touch + 1, min(n, touch + 1 + H2)):
        if side == 1:
            broke, bounced = l[tau] < mid - brk, h[tau] >= mid + bounce
        else:
            broke, bounced = h[tau] > mid + brk, l[tau] <= mid - bounce
        if broke:
            return "fail"
        if bounced:
            return "success"
    return "undecided"


def run_pair(pair: str, set_name: str, rng: np.random.Generator) -> pd.DataFrame:
    """Все зоны одной пары для одного набора вариантов + плацебо."""
    variants = VARIANT_SETS[set_name]
    df1 = prepare(pair, "1h")
    cache = {"1h": df1}
    events = variant_events(pair, variants, df1, cache)
    c = df1["close"].to_numpy(float)
    h = df1["high"].to_numpy(float)
    l = df1["low"].to_numpy(float)
    a = df1["atr"].to_numpy(float)
    dates = df1["date"]
    active: dict[int, list[Level]] = {}
    recent: dict[tuple[int, int], int] = {}
    rows: list[dict] = []
    i = 0
    while i < len(events):
        t = events[i][0]
        while i < len(events) and events[i][0] == t:
            active[events[i][1]] = events[i][2]
            i += 1
        if not np.isfinite(a[t]) or a[t] <= 0:
            continue
        px = c[t]
        bw = BW_ATR * a[t]
        for side in (1, -1):
            pool = []
            for lv in active.values():
                for x in lv:
                    if x.side != side:
                        continue
                    valid = (px > x.inval) if x.direction == 1 else (px < x.inval)
                    ahead = (x.price < px) if side == 1 else (x.price > px)
                    if valid and ahead:
                        pool.append(x)
            for z in cluster_levels(pool, bw):
                dist = (px - z["hi"]) / a[t] if side == 1 else (z["lo"] - px) / a[t]
                if dist > MAX_DIST_ATR:
                    continue
                key = (side, int(round((z["lo"] + z["hi"]) / 2 / bw)))
                if key in recent and t - recent[key] < DEDUP_BARS:
                    continue
                recent[key] = t
                dom = max(z["states"], key=z["states"].get)
                rows.append(dict(pair=pair, set=set_name, t=t, date=dates.iloc[t], period=period_of(dates.iloc[t]),
                                 side=side, lo=z["lo"], hi=z["hi"], width_atr=(z["hi"] - z["lo"]) / a[t],
                                 votes=z["votes"], n_levels=z["n_levels"], wsum=z["wsum"], dom_state=dom,
                                 dist_atr=dist, kind="real"))
    zones = pd.DataFrame(rows)
    if zones.empty:
        return zones
    # Плацебо: та же ширина и время; расстояние — случайное из эмпирического распределения,
    # стратифицированного по (сторона, голоса), чтобы близость зон с большим числом голосов не смешивалась с эффектом
    plac = []
    for (side, votes), sub in zones.groupby(["side", "votes"]):
        dists = sub["dist_atr"].to_numpy()
        for _ in range(N_PLACEBO):
            d_rand = rng.choice(dists, size=len(sub), replace=True)
            for (_, r), d in zip(sub.iterrows(), d_rand):
                t = int(r.t)
                w = r.hi - r.lo
                if side == 1:
                    hi = c[t] - d * a[t]
                    lo = hi - w
                else:
                    lo = c[t] + d * a[t]
                    hi = lo + w
                plac.append(dict(r, lo=lo, hi=hi, dist_atr=d, kind="placebo"))
    allz = pd.concat([zones, pd.DataFrame(plac)], ignore_index=True)
    res = [evaluate(int(r.side), r.lo, r.hi, int(r.t), h, l, a) for r in allz.itertuples()]
    allz["outcome_w"] = [x[0] for x in res]
    allz["touch_t"] = [x[1] for x in res]
    allz["outcome"] = [evaluate_fixed(int(r.side), (r.lo + r.hi) / 2, int(r.t), h, l, a) for r in allz.itertuples()]
    allz["outcome_b2"] = [evaluate_fixed(int(r.side), (r.lo + r.hi) / 2, int(r.t), h, l, a, 2.0) for r in allz.itertuples()]
    return allz


def summarize(z: pd.DataFrame, keys: list[str], col: str = "outcome") -> pd.DataFrame:
    """Сводка: n, доля касаний, успех среди решённых (real vs placebo), лифт. col — outcome (фикс.) или outcome_w (по ширине)."""
    rows = []
    for key, g in z.groupby(keys):
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        for kind in ("real", "placebo"):
            s = g[g.kind == kind]
            dec = s[s[col].isin(["success", "fail"])]
            row[f"n_{kind}"] = len(s)
            row[f"touch_{kind}"] = round(float((s[col] != "none").mean()), 3) if len(s) else np.nan
            row[f"succ_{kind}"] = round(float((dec[col] == "success").mean()), 3) if len(dec) else np.nan
            row[f"ndec_{kind}"] = len(dec)
        row["lift"] = round(row["succ_real"] - row["succ_placebo"], 3) if np.isfinite(row.get("succ_real", np.nan)) and np.isfinite(row.get("succ_placebo", np.nan)) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def cumulative_votes(z: pd.DataFrame) -> pd.DataFrame:
    """Успех при votes ≥ k (кумулятивно) — прямой ответ на «3/5 хватает?»."""
    rows = []
    for (set_name, period), g in z.groupby(["set", "period"]):
        for k in range(1, int(g.votes.max()) + 1):
            s = g[g.votes >= k]
            for kind in ("real", "placebo"):
                pass
            real = s[(s.kind == "real") & s.outcome.isin(["success", "fail"])]
            plac = s[(s.kind == "placebo") & s.outcome.isin(["success", "fail"])]
            rows.append(dict(set=set_name, period=period, k=k, n_real=int((s.kind == "real").sum()),
                             ndec_real=len(real), succ_real=round(float((real.outcome == "success").mean()), 3) if len(real) else np.nan,
                             succ_placebo=round(float((plac.outcome == "success").mean()), 3) if len(plac) else np.nan))
    d = pd.DataFrame(rows)
    d["lift"] = (d.succ_real - d.succ_placebo).round(3)
    return d


def main() -> None:
    """Точка входа V2."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="*", default=PAIRS_DEFAULT)
    ap.add_argument("--sets", nargs="*", default=["V5", "V7", "V10"])
    ap.add_argument("--out", default="analytics/waves/runs/v2")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    parts = []
    t0 = time.time()
    for pair in args.pairs:
        for s in args.sets:
            try:
                z = run_pair(pair, s, rng)
            except FileNotFoundError:
                print(f"[skip] {pair}", file=sys.stderr)
                continue
            parts.append(z)
            print(f"{pair} {s}: зон {int((z.kind == 'real').sum()) if len(z) else 0} ({time.time() - t0:.0f}s)", file=sys.stderr)
    z = pd.concat(parts, ignore_index=True)
    z = z[z.period.notna()].copy()
    z.to_parquet(out / "zones.parquet", index=False)

    by_votes = summarize(z, ["set", "votes"])
    by_votes_w = summarize(z, ["set", "votes"], col="outcome_w")
    by_votes_b2 = summarize(z, ["set", "votes"], col="outcome_b2")
    by_votes_b2_period = summarize(z, ["set", "period", "votes"], col="outcome_b2")
    by_votes_period = summarize(z, ["set", "period", "votes"])
    by_side = summarize(z, ["set", "side", "votes"])
    by_state = summarize(z[z.set == "V10"], ["dom_state", "votes"])
    by_pair = summarize(z[z.set == "V10"], ["pair", "votes"])
    cum = cumulative_votes(z)
    for name, d in (("by_votes", by_votes), ("by_votes_w", by_votes_w), ("by_votes_b2", by_votes_b2), ("by_votes_b2_period", by_votes_b2_period), ("by_votes_period", by_votes_period), ("by_side", by_side),
                    ("by_state", by_state), ("by_pair", by_pair), ("cumulative", cum)):
        d.to_csv(out / f"{name}.csv", index=False)
    with open(out / "summary.md", "w") as f:
        f.write(f"# V2 — калибровка зон. Пары: {', '.join(args.pairs)}. bw={BW_ATR} ATR, margin={MARGIN_ATR}, bounce={BOUNCE_ATR}, H1={H1}, H2={H2}\n\n")
        f.write("## Успех по точному числу голосов (все периоды) — ФИКСИРОВАННАЯ геометрия от центра зоны\n\n" + md(by_votes.set_index(["set", "votes"])) + "\n\n")
        f.write("## То же, оценка по краям зоны (зависит от ширины — справочно)\n\n" + md(by_votes_w.set_index(["set", "votes"])) + "\n\n")
        f.write("## Асимметричный критерий: отскок 2 ATR раньше пробоя 1 ATR (фикс. геометрия)\n\n" + md(by_votes_b2.set_index(["set", "votes"])) + "\n\n")
        f.write("## Асимметричный критерий по периодам\n\n" + md(by_votes_b2_period.set_index(["set", "period", "votes"])) + "\n\n")
        f.write("## Кумулятивно votes ≥ k, по периодам (real vs placebo)\n\n" + md(cum.set_index(["set", "period", "k"])) + "\n\n")
        f.write("## По периодам и голосам\n\n" + md(by_votes_period.set_index(["set", "period", "votes"])) + "\n\n")
        f.write("## По стороне (support=+1 / resistance=−1)\n\n" + md(by_side.set_index(["set", "side", "votes"])) + "\n\n")
        f.write("## По доминирующему состоянию (V10)\n\n" + md(by_state.set_index(["dom_state", "votes"])) + "\n\n")
        f.write("## По парам (V10)\n\n" + md(by_pair.set_index(["pair", "votes"])) + "\n\n")
    print(f"зон real: {int((z.kind == 'real').sum())}; сводки → {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
