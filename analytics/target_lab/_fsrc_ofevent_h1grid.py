#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OrderflowEvent — закрытие последней ячейки: МЕЛКИЕ фичи (12×5m + событийные) с глубиной ~1ч
на ЧАСОВОЙ сетке решений × ЧАСОВЫЕ горизонты (H=1,2,4,8,24 ч).
Прошлые скрины: каждый набор на своей сетке (горизонты кратны СВОЕМУ бару) — эта комбинация
(внутричасовая структура → часовой+ таргет) не проверялась.

Фичи на закрытии часа h (только бары внутри h — прошлое):
  из 12×5m: accel (поток 2-й половины − 1-й, на объём), consist (|Σd|/Σ|d|), flips,
            large_cvd_1h (Σlarge_delta/Σvol), asym_mean, poc_last (свежий poc_delta), cvd_1h;
  из volbar (merge_asof backward на закрытие часа): v_cvd24 (накопление ~3ч событийного времени),
            v_large_ofi_last, n_volbars_1h (активность, vol-контроль).
Таргеты: ret_H = close_{h+H}/close_h − 1 (часовая сетка); ANCHOR ⊥ past_ret_H; vol-контроль |ret_4|.

Запуск:  python3 analytics/target_lab/_fsrc_ofevent_h1grid.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OF_DIR = "user-data-ai/data/binance/orderflow"
PAIRS = ["ETHUSDT", "SOLUSDT"]
EPS = 1e-9
HS = [1, 2, 4, 8, 24]


def prep(p: str) -> pd.DataFrame:
    f5 = pd.read_feather(f"{OF_DIR}/{p}-um-of5m.feather").sort_values("date").reset_index(drop=True)
    f5["h"] = f5["date"].dt.floor("1h")

    def agg(g: pd.DataFrame) -> pd.Series:
        d = g["delta"].to_numpy(); v = g["total_vol"].to_numpy()
        n = len(d)
        if n < 8:
            return pd.Series(dtype=float)
        half = n // 2
        V = v.sum() + EPS
        absd = np.abs(d).sum() + EPS
        sgn = np.sign(d)
        return pd.Series({
            "accel": (d[half:].sum() - d[:half].sum()) / V,
            "consist": abs(d.sum()) / absd,
            "flips": float((sgn[:-1] != sgn[1:]).sum()) / (n - 1),
            "large_cvd_1h": g["large_delta"].sum() / V,
            "asym_mean": g["aggr_size_asym"].mean(),
            "poc_last": g["poc_delta"].iloc[-1],
            "cvd_1h": d.sum() / V,
            "vpin_1h": abs(d.sum()) / V,
        })

    hr = f5.groupby("h").apply(agg, include_groups=False).reset_index()

    # часовая цена: close последнего 5m бара часа
    px = f5.groupby("h")["close"].last().rename("close").reset_index()
    hr = hr.merge(px, on="h")

    # volbar-фичи на закрытие часа (последний ЗАКРЫТЫЙ событийный бар)
    vb = pd.read_feather(f"{OF_DIR}/{p}-um-volbar.feather").sort_values("date").reset_index(drop=True)
    vb["v_cvd24"] = vb["delta"].rolling(24).sum() / (vb["total_vol"].rolling(24).sum() + EPS)
    vb["v_large_ofi_last"] = vb["large_ofi"]
    hr["h_close_ts"] = hr["h"] + pd.Timedelta(hours=1)
    hr = pd.merge_asof(hr.sort_values("h_close_ts"),
                       vb[["date", "v_cvd24", "v_large_ofi_last"]].rename(columns={"date": "h_close_ts"}),
                       on="h_close_ts", direction="backward")
    nvb = vb.assign(h=vb["date"].dt.floor("1h")).groupby("h").size().rename("n_volbars_1h").reset_index()
    hr = hr.merge(nvb, on="h", how="left")

    hr = hr.sort_values("h").reset_index(drop=True)
    for H in HS:
        hr[f"ret{H}"] = hr["close"].shift(-H) / hr["close"] - 1.0
        hr[f"past{H}"] = hr["close"] / hr["close"].shift(H) - 1.0
    hr["aret4"] = hr["ret4"].abs()
    hr["oos"] = (hr["h"] >= "2026-01-01") & (hr["h"] < "2026-07-01")
    hr["is25"] = hr["h"].dt.year == 2025
    return hr


def sp(a, b, m):
    if m.sum() < 300:
        return np.nan
    return a[m].rank().corr(b[m].rank())


def partial(f, y, z, m):
    r_fy, r_fz, r_yz = sp(f, y, m), sp(f, z, m), sp(y, z, m)
    den = np.sqrt((1 - r_fz**2) * (1 - r_yz**2))
    return (r_fy - r_fz * r_yz) / den if den > 1e-9 else np.nan


data = {p: prep(p) for p in PAIRS}
segs = [("ETHUSDT", "is25"), ("ETHUSDT", "oos"), ("SOLUSDT", "is25"), ("SOLUSDT", "oos")]
DIRF = ["accel", "consist", "flips", "large_cvd_1h", "asym_mean", "poc_last", "cvd_1h",
        "v_cvd24", "v_large_ofi_last"]

for H in HS:
    print(f"=== 1h-сетка → ret_{H}h: raw → anchor(⊥past_{H}h) ===")
    print(f"{'фича':<18}{'ETH_IS':>15}{'ETH_OOS':>15}{'SOL_IS':>15}{'SOL_OOS':>15}  флаг")
    for f in DIRF:
        cells = []
        for p, seg in segs:
            d = data[p]
            m = d[seg] & d[f].notna() & d[f"ret{H}"].notna() & d[f"past{H}"].notna()
            cells.append((sp(d[f], d[f"ret{H}"], m), partial(d[f], d[f"ret{H}"], d[f"past{H}"], m)))
        ancs = [a for _, a in cells]
        signs = [np.sign(a) for a in ancs if not np.isnan(a)]
        ok = len(signs) == 4 and len(set(signs)) == 1 and min(abs(a) for a in ancs) >= 0.02
        print(f"{f:<18}" + "".join(f"  {r:+.3f}→{a:+.3f}"[:15].rjust(15) for r, a in cells)
              + ("   ✓ КАНДИДАТ" if ok else ""))
    print()

print("=== vol-контроль: IC vs |ret_4h| (n_volbars_1h/vpin_1h — заведомо вола) ===")
print(f"{'фича':<18}{'ETH_IS':>9}{'ETH_OOS':>9}{'SOL_IS':>9}{'SOL_OOS':>9}")
for f in DIRF + ["n_volbars_1h", "vpin_1h"]:
    cells = [sp(data[p][f], data[p]["aret4"], data[p][seg] & data[p][f].notna() & data[p]["aret4"].notna())
             for p, seg in segs]
    print(f"{f:<18}" + "".join(f"{c:>9.3f}" for c in cells))
