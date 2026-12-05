"""
Ветка FeatureSources Ф4: локальный скрин tsmom_slow + event_calendar.

Часть A — per-feature direction-IC (H=6 и H=24, IS/OOS, пулинг 6 пар, флаг стабильности IS↔OOS).
Часть B — tsmom как ЦЕНОВОЙ эдж: money-тест momentum vs reversal (позиция по знаку cum_ret_W, держим H,
  косты 12бп, пулинг) — прямой тест «есть ли медленный momentum на крипто-перпах 1h».
Часть C — B6 opex-претест: меняется ли поведение (|fwd| вола и знак fwd) в opex-день/после macro vs обычные.

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._fsrc_f4_screen
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from target_lab.core.data import load_feather
from feature_lab.features.tsmom_slow import build as ts_build
from feature_lab.features.event_calendar import build as ev_build

U = "/home/dev/trade/user-data-ai"
PAIRS = ["ETH", "DOT", "BCH", "SOL", "SUI", "XRP"]
THR, COST = 0.03, 12.0
IS = ("2025-01-01", "2026-01-01")
OOS = ("2026-01-01", "2026-05-28")


def _load(base):
    df = load_feather(U, "binance", f"{base}/USDT:USDT", "1h", "futures", "20240101-20260630")
    F = pd.concat([ts_build(df).add_prefix("ts__"), ev_build(df).add_prefix("ev__")],
                  axis=1).replace([np.inf, -np.inf], np.nan)
    close = df["close"]
    F["_c"] = close.values
    idx = df.index
    F["_per"] = np.where((idx >= pd.Timestamp(IS[0], tz="UTC")) & (idx < pd.Timestamp(IS[1], tz="UTC")), "IS",
                         np.where((idx >= pd.Timestamp(OOS[0], tz="UTC")) & (idx < pd.Timestamp(OOS[1], tz="UTC")),
                                  "OOS", None))
    return F


def _ic(sub, c, H):
    fwd = np.log(sub["_c"].shift(-H) / sub["_c"])
    d = pd.concat([sub[c], fwd], axis=1).dropna()
    return float(d.iloc[:, 0].rank().corr(d.iloc[:, 1].rank())) if len(d) >= 100 else np.nan


def main():
    data = {b: _load(b) for b in PAIRS}
    P = pd.concat(data.values(), ignore_index=True)
    feats = [c for c in P.columns if not c.startswith("_")]

    # ── Часть A: per-feature direction-IC ────────────────────────────────────
    print(f"\n{'='*92}\nЧАСТЬ A — per-feature direction-IC (пулинг 6 пар, стабильно=знак IS==OOS, |IC|≥{THR})\n{'='*92}")
    print(f"{'feature':26} {'H6_IS':>7} {'H6_OOS':>7} {'H24_IS':>7} {'H24_OOS':>7}  стаб")
    stable = []
    for c in feats:
        sis, sos = P[P["_per"] == "IS"], P[P["_per"] == "OOS"]
        r = {H: (_ic(sis, c, H), _ic(sos, c, H)) for H in (6, 24)}
        st = any((not np.isnan(a) and not np.isnan(b) and np.sign(a) == np.sign(b)
                  and abs(a) >= THR and abs(b) >= THR) for a, b in r.values())
        if st:
            stable.append(c)
        print(f"{c:26} {r[6][0]:>+7.3f} {r[6][1]:>+7.3f} {r[24][0]:>+7.3f} {r[24][1]:>+7.3f}  {'✅' if st else ''}")
    print(f"\nстабильных: {len(stable)}/{len(feats)} → {', '.join(stable) if stable else 'нет'}")

    # ── Часть B: tsmom money-тест (momentum vs reversal) ─────────────────────
    print(f"\n{'='*92}\nЧАСТЬ B — tsmom money-тест (H=24, косты {COST:.0f}бп, пулинг). +sign=momentum, −sign=reversal\n{'='*92}")
    for feat in ["ts__cum_ret_168", "ts__cum_ret_336", "ts__cum_ret_720"]:
        for lbl, sgn in [("momentum(+)", +1), ("reversal(−)", -1)]:
            for per in ("IS", "OOS"):
                rets = []
                for b in PAIRS:
                    F = data[b]
                    m = (F["_per"] == per) & (F[feat].abs() >= 1.0)
                    fwd = (F["_c"].shift(-24) / F["_c"] - 1.0)
                    r = (sgn * np.sign(F[feat]) * fwd)[m].dropna() * 1e4
                    rets.append(r.values)
                rr = np.concatenate(rets)
                if len(rr):
                    net = rr.mean() - COST
                    print(f"  {feat:16} {lbl:12} {per:3}: N={len(rr):5d} WR={100*(rr>0).mean():4.1f}% "
                          f"gross={rr.mean():+6.1f} net@12={net:+6.1f}")
        print()

    # ── Часть C: B6 opex/macro — вола и направление ──────────────────────────
    print(f"\n{'='*92}\nЧАСТЬ C — B6: поведение в opex-день / post-macro vs обычные бары (fwd_6, пулинг OOS+IS)\n{'='*92}")
    allP = P.copy()
    fwd6 = allP.groupby(allP.index // 10**9)  # placeholder, пересчёт ниже per-pair
    rows = []
    for cond, col in [("opex-day", "ev__is_opex_day"), ("post_macro_4h", "ev__post_macro_4h"),
                      ("weekend", "ev__is_weekend")]:
        for per in ("IS", "OOS"):
            on_absr, off_absr, on_dir, off_dir, n_on = [], [], [], [], 0
            for b in PAIRS:
                F = data[b]
                m = F["_per"] == per
                fwd = np.log(F["_c"].shift(-6) / F["_c"])
                on = m & (F[col] == 1) & fwd.notna()
                off = m & (F[col] == 0) & fwd.notna()
                on_absr.append(fwd[on].abs().values); off_absr.append(fwd[off].abs().values)
                on_dir.append(fwd[on].values); n_on += int(on.sum())
            oa = np.concatenate(on_absr) * 1e4; fa = np.concatenate([x for x in off_absr]) * 1e4
            odir = np.concatenate(on_dir) * 1e4
            flag = "" if n_on >= 100 else " ⚠underpow"
            print(f"  {cond:14} {per:3}: n_on={n_on:5d} |fwd6|_on={oa.mean():5.1f}бп vs off={fa.mean():5.1f}бп "
                  f"| mean_dir_on={odir.mean():+5.1f}бп{flag}")


if __name__ == "__main__":
    main()
