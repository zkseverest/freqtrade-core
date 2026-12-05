"""
Контроль №2 для части B (V3-confirm): плацебо-зона той же ширины на СЛУЧАЙНОМ уровне ВНУТРИ диапазона последних
168 баров 1h (для support — между минимумом диапазона и ценой; для resistance — между ценой и максимумом).
Отделяет эффект «уровень внутри недавнего хода» от эффекта «Фибо-консенсус».
Запуск: python3 -m analytics.waves.run_v3_placebo2
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analytics.waves.data import prepare
from analytics.waves.run_v1 import PAIRS_DEFAULT, md
from analytics.waves.run_v3_confirm import TOL_ATR
from analytics.waves.zigzag import zigzag_atr

LOOKBACK = 168


def main() -> None:
    """Считает попадание следующего опорного пивота в реальную зону и в плацебо-2, по голосам и состоянию."""
    z = pd.read_parquet("analytics/waves/runs/v2/zones.parquet")
    z = z[z.kind == "real"].reset_index(drop=True)
    rng = np.random.default_rng(7)
    rows = []
    for pair in PAIRS_DEFAULT:
        df = prepare(pair, "1h")
        c, h, l, a = (df[x].to_numpy(float) for x in ("close", "high", "low", "atr"))
        ref = zigzag_atr(df, 2.0, "hl")
        lows = ref[ref.kind == -1][["idx", "price"]].to_numpy()
        highs = ref[ref.kind == 1][["idx", "price"]].to_numpy()
        roll_min = pd.Series(l).rolling(LOOKBACK, min_periods=24).min().to_numpy()
        roll_max = pd.Series(h).rolling(LOOKBACK, min_periods=24).max().to_numpy()
        zp = z[z.pair == pair]
        for r in zp.itertuples():
            t = int(r.t)
            arr = lows if r.side == 1 else highs
            k = int(np.searchsorted(arr[:, 0], t + 1))
            if k >= len(arr) or arr[k, 0] - t > 168:
                continue
            p = arr[k, 1]
            tol = TOL_ATR * a[t]
            w = r.hi - r.lo
            real_hit = (r.lo - tol) <= p <= (r.hi + tol)
            in_range = (roll_min[t] <= r.lo) and (r.hi <= roll_max[t])
            # плацебо-2: центр равномерно внутри диапазона по нужной стороне
            if r.side == 1:
                lo_b, hi_b = roll_min[t], c[t] - 0.25 * a[t]
            else:
                lo_b, hi_b = c[t] + 0.25 * a[t], roll_max[t]
            if hi_b <= lo_b:
                continue
            hits_p = []
            for _ in range(2):
                mid = rng.uniform(lo_b, hi_b)
                hits_p.append((mid - w / 2 - tol) <= p <= (mid + w / 2 + tol))
            rows.append(dict(pair=pair, set=r.set, votes=int(r.votes), dom_state=r.dom_state, side=int(r.side), period=r.period,
                             in_range=bool(in_range), real_hit=bool(real_hit), plac2_hit=float(np.mean(hits_p)), width_atr=r.width_atr))
        print(f"{pair} готово", file=sys.stderr)
    d = pd.DataFrame(rows)
    out = Path("analytics/waves/runs/v3")
    d.to_parquet(out / "zone_confirm_placebo2.parquet", index=False)

    def summ(keys: list[str], sub: pd.DataFrame) -> pd.DataFrame:
        g = sub.groupby(keys).agg(n=("real_hit", "size"), hit_real=("real_hit", "mean"), hit_plac2=("plac2_hit", "mean"),
                                  share_in_range=("in_range", "mean"), width_med=("width_atr", "median")).reset_index()
        g["lift2"] = (g.hit_real - g.hit_plac2).round(3)
        return g.round(3)

    t1 = summ(["set", "votes"], d)
    t2 = summ(["set", "dom_state", "votes"], d[d.dom_state.isin(["w2", "w4"])])
    t3 = summ(["period", "votes"], d[(d.set == "V10") & d.dom_state.isin(["w2", "w4"])])
    t4 = summ(["set", "votes"], d[d.in_range])
    t1.to_csv(out / "b2_by_votes.csv", index=False)
    t2.to_csv(out / "b2_by_votes_state.csv", index=False)
    t3.to_csv(out / "b2_by_period_corr.csv", index=False)
    with open(out / "summary_placebo2.md", "w") as f:
        f.write("# Плацебо-2: случайный уровень той же ширины ВНУТРИ диапазона последних 168 ч\n\n")
        f.write("## По голосам (все состояния)\n\n" + md(t1.set_index(["set", "votes"])) + "\n\n")
        f.write("## Зоны конца коррекции (w2/w4)\n\n" + md(t2.set_index(["set", "dom_state", "votes"])) + "\n\n")
        f.write("## V10, w2/w4 по периодам\n\n" + md(t3.set_index(["period", "votes"])) + "\n\n")
        f.write("## Только реальные зоны, лежащие внутри диапазона (сравнение при равных условиях)\n\n" + md(t4.set_index(["set", "votes"])) + "\n\n")
    print(open(out / "summary_placebo2.md").read())


if __name__ == "__main__":
    main()
