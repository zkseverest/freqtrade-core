"""
V3-confirm: подтверждается ли предсказанная разметка на исторических данных.

Часть A — одиночная разметка (один вариант ZigZag): на каждом подтверждении пивота j берём состояния
(w2/w3/w4/w5) и их прогноз «текущая волна закончится в зоне [min(proj), max(proj)]». Факт — СЛЕДУЮЩИЙ
подтверждённый пивот j+1 того же варианта (реальный конец текущей волны). Метрики:
  survive — разметка не сломана следующим пивотом (w2: выше P0; w3: W3 выше H1; w4: выше H1 (правило 3); w5: новый экстремум выше H3)
  hit     — реальный конец волны попал в прогнозную зону ± 0.25 ATR(ТФ)
  ratio   — фактическое отношение (r2 = W2/W1, e3 = W3/W1, r4 = W4/W3, e5 = W5/W1) — распределение и «избыток» у Фибо-уровней
Часть B — консенсус-зоны (zones.parquet из V2): факт = первый подтверждённый опорный пивот 1h (2.0×ATR, hl)
нужного типа после t; hit — пивот внутри зоны ± 0.25 ATR(1h); по числу голосов, real vs placebo.

Запуск: python3 -m analytics.waves.run_v3_confirm [--pairs ...] [--out analytics/waves/runs/v3]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analytics.waves.counts import states_from_pivots
from analytics.waves.data import period_of, prepare
from analytics.waves.run_v1 import PAIRS_DEFAULT, md
from analytics.waves.zigzag import zigzag_atr

VARIANTS_A = [(2.5, "hl"), (4.0, "hl"), (2.5, "close")]
TOL_ATR = 0.25
FIBO = {"w2": [0.382, 0.5, 0.618, 0.786], "w4": [0.236, 0.382, 0.5], "w3": [1.0, 1.618, 2.618], "w5": [0.618, 1.0]}
RATIO_RANGE = {"w2": (0.15, 1.0), "w4": (0.1, 1.0), "w3": (0.3, 4.0), "w5": (0.2, 3.0)}


def part_a(pairs: list[str]) -> pd.DataFrame:
    """Одиночные разметки: события состояний с фактом следующего пивота."""
    rows: list[dict] = []
    for pair in pairs:
        for tf in ("1h", "4h", "1d"):
            df = prepare(pair, tf)
            atr = df["atr"].to_numpy(float)
            dates = df["date"]
            for thr, src in VARIANTS_A:
                piv = zigzag_atr(df, thr, src)
                pr, kd, ci, ix = piv["price"].to_list(), piv["kind"].to_list(), piv["conf_idx"].to_list(), piv["idx"].to_list()
                for j in range(1, len(piv) - 1):
                    a = atr[ci[j]]
                    if not np.isfinite(a) or a <= 0:
                        continue
                    nxt = pr[j + 1]
                    for s in states_from_pivots(pr[max(0, j - 4): j + 1], kd[max(0, j - 4): j + 1]):
                        d = s.direction
                        A = s.anchors
                        if s.name == "w2":
                            surv = (nxt - A["P0"]) * d > 0
                            len1 = (A["P1"] - A["P0"]) * d
                            ratio = (A["P1"] - nxt) * d / len1
                        elif s.name == "w3":
                            surv = (nxt - A["P1"]) * d > 0
                            len1 = (A["P1"] - A["P0"]) * d
                            ratio = (nxt - A["P2"]) * d / len1
                        elif s.name == "w4":
                            surv = (nxt - A["P1"]) * d > 0
                            len3 = (A["P3"] - A["P2"]) * d
                            ratio = (A["P3"] - nxt) * d / len3
                        else:
                            surv = (nxt - A["P3"]) * d > 0
                            len1 = (A["P1"] - A["P0"]) * d
                            ratio = (nxt - A["P4"]) * d / len1
                        lo, hi = min(s.proj), max(s.proj)
                        hit = (lo - TOL_ATR * a) <= nxt <= (hi + TOL_ATR * a)
                        near = min(abs(nxt - p) for p in s.proj) / a
                        rows.append(dict(pair=pair, tf=tf, thr=thr, src=src, j=j, t=ci[j], date=dates.iloc[ci[j]],
                                         period=period_of(dates.iloc[ci[j]]), state=s.name, dir=d, score=s.score,
                                         zone_lo=lo, zone_hi=hi, zone_w_atr=(hi - lo) / a, nxt=nxt, nxt_idx=ix[j + 1],
                                         nxt_conf=ci[j + 1], survive=bool(surv), hit=bool(hit), near_atr=near, ratio=ratio))
        print(f"A: {pair} готово", file=sys.stderr)
    return pd.DataFrame(rows)


def fibo_excess(x: np.ndarray, levels: list[float], rng: tuple[float, float], halfw: float = 0.03, bw: float = 0.12) -> pd.DataFrame:
    """Доля наблюдений в ±halfw от уровня против сглаженного ожидания (ядро ширины bw) — «избыток у Фибо»."""
    x = x[(x >= rng[0]) & (x <= rng[1])]
    n = len(x)
    rows = []
    for lv in levels:
        obs = float(((x >= lv - halfw) & (x <= lv + halfw)).mean()) if n else np.nan
        # ожидание: доля в широком окне ±bw, приведённая к ширине ±halfw
        wide = float(((x >= lv - bw) & (x <= lv + bw)).mean()) if n else np.nan
        exp = wide * halfw / bw
        rows.append(dict(level=lv, n=n, share_obs=round(obs, 4), share_smooth=round(exp, 4),
                         excess=round(obs - exp, 4), ratio_obs_exp=round(obs / exp, 3) if exp else np.nan))
    return pd.DataFrame(rows)


def part_b(pairs: list[str], zones_path: Path) -> pd.DataFrame:
    """Консенсус-зоны: попал ли следующий опорный пивот 1h в зону."""
    z = pd.read_parquet(zones_path)
    out = []
    for pair in pairs:
        df = prepare(pair, "1h")
        a = df["atr"].to_numpy(float)
        ref = zigzag_atr(df, 2.0, "hl")
        lows = ref[ref.kind == -1][["idx", "price", "conf_idx"]].to_numpy()
        highs = ref[ref.kind == 1][["idx", "price", "conf_idx"]].to_numpy()
        zp = z[z.pair == pair]
        for r in zp.itertuples():
            t = int(r.t)
            arr = lows if r.side == 1 else highs
            k = int(np.searchsorted(arr[:, 0], t + 1))
            if k >= len(arr) or arr[k, 0] - t > 168:
                res, dist = "none", np.nan
            else:
                p = arr[k, 1]
                tol = TOL_ATR * a[t]
                res = "hit" if (r.lo - tol) <= p <= (r.hi + tol) else "miss"
                dist = (abs(p - (r.lo + r.hi) / 2)) / a[t]
            out.append(dict(pair=pair, set=r.set, votes=int(r.votes), dom_state=r.dom_state, side=int(r.side), period=r.period,
                            kind=r.kind, res=res, dist_atr=dist, width_atr=r.width_atr))
        print(f"B: {pair} готово", file=sys.stderr)
    return pd.DataFrame(out)


def summ_b(b: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Сводка части B: доля «пивот в зоне» среди зон, до которых дошёл пивот, real vs placebo."""
    rows = []
    for key, g in b.groupby(keys):
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        for kind in ("real", "placebo"):
            s = g[(g.kind == kind) & (g.res != "none")]
            row[f"n_{kind}"] = len(s)
            row[f"hit_{kind}"] = round(float((s.res == "hit").mean()), 3) if len(s) else np.nan
        row["lift"] = round(row["hit_real"] - row["hit_placebo"], 3) if np.isfinite(row["hit_real"]) and np.isfinite(row["hit_placebo"]) else np.nan
        row["width_med"] = round(float(g[g.kind == "real"].width_atr.median()), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """Точка входа V3-confirm."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="*", default=PAIRS_DEFAULT)
    ap.add_argument("--out", default="analytics/waves/runs/v3")
    ap.add_argument("--zones", default="analytics/waves/runs/v2/zones.parquet")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    A = part_a(args.pairs)
    A = A[A.period.notna()].copy()
    A.to_parquet(out / "single_counts.parquet", index=False)
    print(f"A: {len(A)} событий ({time.time() - t0:.0f}s)", file=sys.stderr)

    def agg(keys: list[str]) -> pd.DataFrame:
        rows = []
        for key, g in A.groupby(keys):
            row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
            sv = g[g.survive]
            row.update(n=len(g), p_survive=round(g.survive.mean(), 3), p_hit=round(g.hit.mean(), 3),
                       p_hit_given_survive=round(sv.hit.mean(), 3) if len(sv) else np.nan,
                       zone_w_atr_med=round(g.zone_w_atr.median(), 2), near_atr_med=round(g.near_atr.median(), 2),
                       ratio_med=round(g.ratio.median(), 3))
            rows.append(row)
        return pd.DataFrame(rows)

    by_state_tf = agg(["state", "tf"])
    by_state_tf_period = agg(["state", "tf", "period"])
    by_state_variant = agg(["state", "tf", "thr", "src"])
    by_state_pair = agg(["state", "pair"])
    fib = []
    for st, lv in FIBO.items():
        for tf in ("1h", "4h", "1d"):
            x = A[(A.state == st) & (A.tf == tf)].ratio.to_numpy()
            f = fibo_excess(x, lv, RATIO_RANGE[st])
            f.insert(0, "tf", tf)
            f.insert(0, "state", st)
            fib.append(f)
    fib = pd.concat(fib, ignore_index=True)

    B = part_b(args.pairs, Path(args.zones))
    B.to_parquet(out / "zone_confirm.parquet", index=False)
    b_votes = summ_b(B, ["set", "votes"])
    b_votes_state = summ_b(B[B.dom_state.isin(["w2", "w4"])], ["set", "dom_state", "votes"])
    b_votes_period = summ_b(B[B.set == "V10"], ["period", "votes"])

    for name, d in (("a_by_state_tf", by_state_tf), ("a_by_state_tf_period", by_state_tf_period), ("a_by_state_variant", by_state_variant),
                    ("a_by_state_pair", by_state_pair), ("a_fibo_excess", fib), ("b_by_votes", b_votes),
                    ("b_by_votes_state", b_votes_state), ("b_by_votes_period", b_votes_period)):
        d.to_csv(out / f"{name}.csv", index=False)
    with open(out / "summary.md", "w") as f:
        f.write(f"# V3-confirm. Пары: {', '.join(args.pairs)}; tol = {TOL_ATR} ATR\n\n")
        f.write("## A. Одиночная разметка: выживание и попадание конца волны в прогнозную зону (по состоянию × ТФ)\n\n" + md(by_state_tf.set_index(["state", "tf"])) + "\n\n")
        f.write("## A. По периодам\n\n" + md(by_state_tf_period.set_index(["state", "tf", "period"])) + "\n\n")
        f.write("## A. По вариантам ZigZag\n\n" + md(by_state_variant.set_index(["state", "tf", "thr", "src"])) + "\n\n")
        f.write("## A. Избыток фактических отношений у Фибо-уровней (±0.03 против сглаженного ожидания)\n\n" + md(fib.set_index(["state", "tf", "level"])) + "\n\n")
        f.write("## B. Консенсус-зоны: следующий опорный пивот 1h попал в зону (real vs placebo), по голосам\n\n" + md(b_votes.set_index(["set", "votes"])) + "\n\n")
        f.write("## B. То же для зон конца коррекции (w2/w4)\n\n" + md(b_votes_state.set_index(["set", "dom_state", "votes"])) + "\n\n")
        f.write("## B. V10 по периодам\n\n" + md(b_votes_period.set_index(["period", "votes"])) + "\n\n")
    print(f"готово → {out} ({time.time() - t0:.0f}s)", file=sys.stderr)


if __name__ == "__main__":
    main()
