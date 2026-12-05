#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OrderflowEvent Ф1 — скрин НАПРАВЛЕНИЯ событийных дисбалансов.
Per-feature Spearman IC(фича[t], fwd_ret[t+H]) на 5 наборах (of5m/of15m/of1h/volbar/dollarbar),
раздельно IS-2025 / OOS-2026H1, обе пары. Гейты первого слоя:
  - ПЕРЕНОС: знак IC согласован ETH↔SOL на IS и OOS;
  - VOL-КОНТРОЛЬ: |IC vs fwd_ret| (направление) против |IC vs |fwd_ret|| (магнитуда/вола) —
    если фича сильнее на магнитуде, это «скрытая вола», не direction.
Кандидат = |IC_dir| ≥ 0.03 на IS И OOS обеих пар, знак стабилен, |IC_dir| ≳ |IC_mag|.
ANCHOR/плацебо — второй слой, для выживших (отдельно).

Запуск:  python3 analytics/target_lab/_fsrc_ofevent_screen.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OF_DIR = "user-data-ai/data/binance/orderflow"
PAIRS = ["ETHUSDT", "SOLUSDT"]
KINDS = ["of5m", "of15m", "of1h", "volbar", "dollarbar"]
HS = [1, 2, 3, 4, 6]
IC_MIN = 0.03

# Направленные фичи-кандидаты (знаковые); absorb_asym/size_dir_slope считаем на лету
DIR = ["ofi", "ofi_count", "large_ofi", "large_delta", "aggr_size_asym",
       "poc_delta", "va_skew", "hilo_vol_imb", "kyle_lambda", "delta", "run_len_signed"]
DERIVED = ["absorb_asym", "size_dir_slope"]


def spearman(a: pd.Series, b: pd.Series) -> float:
    m = a.notna() & b.notna()
    if m.sum() < 200:
        return np.nan
    return a[m].rank().corr(b[m].rank())


def prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date").reset_index(drop=True)
    # производные направленные
    df["absorb_asym"] = np.log1p(df["absorb_buy"]) - np.log1p(df["absorb_sell"])
    # size_dir_slope: наклон avg_trade_size за 4 бара × знак дельты
    slope = df["avg_trade_size"] - df["avg_trade_size"].shift(4)
    df["size_dir_slope"] = slope * np.sign(df["delta"])
    # forward / |forward| returns
    for H in HS:
        fr = df["close"].shift(-H) / df["close"] - 1.0
        df[f"fwd{H}"] = fr
        df[f"afwd{H}"] = fr.abs()
    df["year"] = df["date"].dt.year
    df["oos"] = (df["date"] >= "2026-01-01") & (df["date"] < "2026-07-01")
    df["is25"] = df["year"] == 2025
    return df


def screen():
    feats = DIR + DERIVED
    for kind in KINDS:
        data = {}
        for p in PAIRS:
            data[p] = prep(pd.read_feather(f"{OF_DIR}/{p}-um-{kind}.feather"))
        print("=" * 92)
        n_is = {p: int(data[p]["is25"].sum()) for p in PAIRS}
        n_oos = {p: int(data[p]["oos"].sum()) for p in PAIRS}
        print(f"НАБОР {kind}  | IS баров ETH={n_is['ETHUSDT']} SOL={n_is['SOLUSDT']} | "
              f"OOS ETH={n_oos['ETHUSDT']} SOL={n_oos['SOLUSDT']}")
        print(f"{'фича':<16}{'H*':>3} {'ETH_IS':>8}{'ETH_OOS':>8} {'SOL_IS':>8}{'SOL_OOS':>8}  "
              f"{'перенос':>8} {'вола?':>6}")
        rows = []
        for f in feats:
            # выбрать H* = макс средний |IC_dir| по 4 срезам
            best = None
            for H in HS:
                vals = {}
                for p in PAIRS:
                    d = data[p]
                    vals[(p, "is")] = spearman(d.loc[d.is25, f], d.loc[d.is25, f"fwd{H}"])
                    vals[(p, "oos")] = spearman(d.loc[d.oos, f], d.loc[d.oos, f"fwd{H}"])
                score = np.nanmean([abs(v) for v in vals.values()])
                if best is None or score > best[0]:
                    # магнитудный IC (вола) на том же H, ETH IS
                    mag = np.nanmean([abs(spearman(data[p].loc[data[p].is25, f],
                                     data[p].loc[data[p].is25, f"afwd{H}"])) for p in PAIRS])
                    best = (score, H, vals, mag)
            _, H, vals, mag = best
            ei, eo = vals[("ETHUSDT", "is")], vals[("ETHUSDT", "oos")]
            si, so = vals[("SOLUSDT", "is")], vals[("SOLUSDT", "oos")]
            # перенос: знак совпал на всех 4 срезах И |IC|>=IC_MIN на IS обеих
            signs = [np.sign(x) for x in [ei, eo, si, so] if not np.isnan(x)]
            transfer = (len(signs) == 4 and len(set(signs)) == 1
                        and abs(ei) >= IC_MIN and abs(si) >= IC_MIN)
            dir_str = np.nanmean([abs(ei), abs(si)])
            is_vola = mag > dir_str  # магнитуда сильнее направления
            rows.append((dir_str, f, H, ei, eo, si, so, transfer, is_vola, mag))
        for dstr, f, H, ei, eo, si, so, tr, vola, mag in sorted(rows, reverse=True):
            flag = "✓ПЕРЕНОС" if tr else "·"
            vflag = f"{mag:.02f}" + ("!" if vola else "")
            print(f"{f:<16}{H:>3} {ei:>8.3f}{eo:>8.3f} {si:>8.3f}{so:>8.3f}  {flag:>8} {vflag:>6}")
        print()


if __name__ == "__main__":
    screen()
