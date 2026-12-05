#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OrderflowEvent — хвост 3: Family D — POC/VA-профиль объёма из volbar («где сидит объём»).
Инкрементальный rolling-профиль: log-цена → бины 0.1%, каждый бар размазывает total_vol и
delta равномерно по бинам своего [low, high]; окно W=288 закрытых volbar (только прошлое).
Фичи (на закрытии бара t):
  d_poc      — log(close) − log(POC): выше/ниже самой торгуемой цены;
  va_pos     — позиция в Value Area (vol-квантили 15/85%), центрировано;
  poc_delta_share — Σdelta/Σvol в POC-бине: уровень построен ПОКУПКАМИ или ПРОДАЖАМИ (level_delta);
  above_share— доля объёма окна ВЫШЕ текущей цены (навес);
  poc_delta_share × sign(d_poc) — взаимодействие «подошли к уровню спроса/предложения».
Таргеты: skip-1 ret6/12/24; ANCHOR ⊥ past-ret окна (d_poc/va_pos ≈ анти-прошлый-ход по построению —
партиализация критична); vol-контроль |ret12|.

Запуск:  python3 analytics/target_lab/_fsrc_ofevent_familyd.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OF_DIR = "user-data-ai/data/binance/orderflow"
PAIRS = ["ETHUSDT", "SOLUSDT"]
W = 288
BIN = 0.001  # 0.1% лог-цены
EPS = 1e-9
rng = np.random.default_rng(21)


def build_profile_feats(df: pd.DataFrame) -> pd.DataFrame:
    """Инкрементальный роллинг-профиль → фичи Family D. Только прошлые W закрытых баров."""
    lo = np.log(df["low"].to_numpy(dtype="float64"))
    hi = np.log(df["high"].to_numpy(dtype="float64"))
    cl = np.log(df["close"].to_numpy(dtype="float64"))
    vol = df["total_vol"].to_numpy(dtype="float64")
    dlt = df["delta"].to_numpy(dtype="float64")
    n = len(df)
    b_lo = np.floor(lo / BIN).astype(np.int64)
    b_hi = np.floor(hi / BIN).astype(np.int64)
    off = int(b_lo.min()) - 2
    nb = int(b_hi.max()) - off + 4
    pv = np.zeros(nb)   # объём по бинам
    pdl = np.zeros(nb)  # дельта по бинам

    d_poc = np.full(n, np.nan)
    va_pos = np.full(n, np.nan)
    poc_ds = np.full(n, np.nan)
    above = np.full(n, np.nan)

    def spread(i: int, sign: float) -> None:
        a, b = b_lo[i] - off, b_hi[i] - off
        k = b - a + 1
        pv[a:b + 1] += sign * vol[i] / k
        pdl[a:b + 1] += sign * dlt[i] / k

    for t in range(n):
        if t >= W:
            # профиль прошлых W баров [t-W, t-1] уже накоплен → фичи для бара t-? —
            # используем на закрытии бара t-1... считаем фичи для ИНДЕКСА t-1 профилем [t-W-?..]
            pass
        spread(t, +1.0)
        if t >= W:
            spread(t - W, -1.0)
        if t >= W + 50:
            tot = pv.sum()
            if tot <= EPS:
                continue
            poc = int(pv.argmax())
            cs = np.cumsum(pv)
            val_b = int(np.searchsorted(cs, 0.15 * tot))
            vah_b = int(np.searchsorted(cs, 0.85 * tot))
            poc_log = (off + poc + 0.5) * BIN
            val_log = (off + val_b + 0.5) * BIN
            vah_log = (off + vah_b + 0.5) * BIN
            d_poc[t] = cl[t] - poc_log
            width = max(vah_log - val_log, BIN)
            va_pos[t] = (cl[t] - val_log) / width - 0.5
            poc_ds[t] = pdl[poc] / (pv[poc] + EPS)
            cb = int(np.floor(cl[t] / BIN)) - off
            cb = min(max(cb, 0), nb - 1)
            above[t] = 1.0 - cs[cb] / tot

    out = df.copy()
    out["d_poc"] = d_poc
    out["va_pos"] = np.clip(va_pos, -3, 3)
    out["poc_delta_share"] = poc_ds
    out["above_share"] = above
    out["poc_ds_x_side"] = poc_ds * np.sign(d_poc)
    return out


def prep(p: str) -> pd.DataFrame:
    df = pd.read_feather(f"{OF_DIR}/{p}-um-volbar.feather").sort_values("date").reset_index(drop=True)
    df = build_profile_feats(df)
    c1 = df["close"].shift(-1)
    for H in [6, 12, 24]:
        df[f"ret{H}"] = df["close"].shift(-1 - H) / c1 - 1.0
    df["aret12"] = df["ret12"].abs()
    df["past288"] = df["close"] / df["close"].shift(W) - 1.0
    df["past24"] = df["close"] / df["close"].shift(24) - 1.0
    df["oos"] = (df["date"] >= "2026-01-01") & (df["date"] < "2026-07-01")
    df["is25"] = df["date"].dt.year == 2025
    return df


def sp(a, b, m):
    if m.sum() < 300:
        return np.nan
    return a[m].rank().corr(b[m].rank())


def partial(f, y, z, m):
    r_fy, r_fz, r_yz = sp(f, y, m), sp(f, z, m), sp(y, z, m)
    den = np.sqrt((1 - r_fz**2) * (1 - r_yz**2))
    return (r_fy - r_fz * r_yz) / den if den > 1e-9 else np.nan


import time
t0 = time.time()
data = {p: prep(p) for p in PAIRS}
print(f"(профили построены за {time.time()-t0:.0f}s)")
segs = [("ETHUSDT", "is25"), ("ETHUSDT", "oos"), ("SOLUSDT", "is25"), ("SOLUSDT", "oos")]
FEATS = ["d_poc", "va_pos", "poc_delta_share", "above_share", "poc_ds_x_side"]

for H in [6, 12, 24]:
    print(f"=== Family D → skip-1 ret{H}: raw → anchor(⊥past288) ===")
    print(f"{'фича':<17}{'ETH_IS':>15}{'ETH_OOS':>15}{'SOL_IS':>15}{'SOL_OOS':>15}")
    for f in FEATS:
        cells = []
        for p, seg in segs:
            d = data[p]
            m = d[seg] & d[f].notna() & d[f"ret{H}"].notna() & d["past288"].notna()
            cells.append((sp(d[f], d[f"ret{H}"], m), partial(d[f], d[f"ret{H}"], d["past288"], m)))
        print(f"{f:<17}" + "".join(f"  {r:+.3f}→{a:+.3f}"[:15].rjust(15) for r, a in cells))
    print()

print("=== vol-контроль: IC vs |ret12| ===")
print(f"{'фича':<17}{'ETH_IS':>9}{'ETH_OOS':>9}{'SOL_IS':>9}{'SOL_OOS':>9}")
for f in FEATS:
    cells = [sp(data[p][f], data[p]["aret12"], data[p][seg] & data[p][f].notna() & data[p]["aret12"].notna())
             for p, seg in segs]
    print(f"{f:<17}" + "".join(f"{c:>9.3f}" for c in cells))
