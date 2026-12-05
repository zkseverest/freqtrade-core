#!/usr/bin/env python3
"""
Построение кросс-рыночных индексов (ветка FeatureSources, Ф3 cross_market, Variant C).

Реализует заглушку `feature_lab/features/inter_pair_indices.py`: внешний процесс агрегирует
OHLCV всех пар портфеля в ОДИН feather с 1h-сеткой; группа `cross_market` его читает и мержит.

Механизм (§4): information diffusion (BTC ведёт альты), breadth/корреляция = risk-on/off.
Строится из PERP-OHLCV (весь проект торгует :USDT-фьючерсы; на 1h perp≈spot по ретёрнам, а
спот-перп-дивергенция уже покрыта basis в Ф2). Пары с неполной историей маскируются, breadth =
доля от ДОСТУПНЫХ (§5 Ф3 п.1). Lookahead-safe: только закрытые бары (rolling/pct_change past-only),
merge на общую 1h-сетку.

Колонки feather:
  индексные (общие для всех пар): xm_btc_ret_{1,4,24}, xm_ethbtc_trend_24, xm_breadth_ema50,
    xm_breadth_ret24, xm_avg_corr_72, xm_disp_24, xm_basket_ret_{24,72,168};
  per-pair ранг (кросс-секция): xm_rank168__<SYMBOL> (нужен полный срез — потому в feather).
Относительные фичи (rel_strength/btc_beta) считает build() группы из df+basket/btc-колонок.

Запуск: cd /home/dev/trade && python3 analytics/scripts/build_market_indices.py [--no-s3]
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s3_external as s3x  # noqa: E402

BASE = s3x.BASE_DIR / "user-data-ai"
FUT = BASE / "data" / "binance" / "futures"
OUT = BASE / "data" / "binance" / "external" / "market_indices.feather"
S3_KEY = f"{s3x.EXTERNAL_PREFIX}/market/market_indices.feather"

# Корзина — 10 крупнейших ликвидных пар (решение пользователя). ⚠️ TRX данные обрываются
# 2026-03-24, XRP — 2026-05-16 → в хвосте OOS их нет (breadth = доля от ДОСТУПНЫХ через gate).
BASKET = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
          "ADAUSDT", "ZECUSDT", "AVAXUSDT", "DOGEUSDT", "TRXUSDT"]
# Coverage-gate: индекс определён только там, где доступно ≥ MIN_PAIRS пар корзины
# (авто-вычищает ранний 2024 до старта 2024-09-20 и хвост после обрывов).
MIN_PAIRS = 8


def _sym(stem: str) -> str:
    """ETH_USDT_USDT → ETHUSDT (паритет с enrich: pair.split(':')[0].replace('/',''))."""
    return stem.replace("_USDT_USDT", "") + "USDT"


def load_close_matrix() -> pd.DataFrame:
    """Матрица close всех перп-пар на общей 1h-сетке (колонки = SYMBOL)."""
    files = sorted(glob.glob(str(FUT / "*_USDT_USDT-1h-futures.feather")))
    cols: dict[str, pd.Series] = {}
    for f in files:
        stem = os.path.basename(f).replace("-1h-futures.feather", "")
        sym = _sym(stem)
        if sym not in BASKET:  # только 10-парная корзина
            continue
        d = pd.read_feather(f)
        d["date"] = pd.to_datetime(d["date"], utc=True)
        cols[sym] = d.set_index("date")["close"].sort_index()
    missing = [s for s in BASKET if s not in cols]
    if missing:
        print(f"⚠ нет feather для: {missing}")
    C = pd.DataFrame(cols).sort_index()
    return C[~C.index.duplicated(keep="last")]


def main() -> None:
    use_s3 = "--no-s3" not in sys.argv
    C = load_close_matrix()
    print(f"пар: {C.shape[1]}, баров: {C.shape[0]}, "
          f"грид: {C.index.min()} → {C.index.max()}")
    avail = C.notna()
    btc, eth = "BTCUSDT", "ETHUSDT"
    if btc not in C.columns or eth not in C.columns:
        raise RuntimeError(f"нет BTC/ETH в корзине: {list(C.columns)[:5]}…")

    ret1 = C.pct_change(1)
    ret24 = C.pct_change(24)
    ret72 = C.pct_change(72)
    ret168 = C.pct_change(168)
    ema50 = C.ewm(span=50, adjust=False).mean()
    above = (C > ema50) & avail

    out = pd.DataFrame(index=C.index)
    # ── BTC-контекст (для альтов; для BTC-пары обнулит enrich) ──
    out["xm_btc_ret_1"] = ret1[btc]
    out["xm_btc_ret_4"] = C[btc].pct_change(4)
    out["xm_btc_ret_24"] = ret24[btc]
    ethbtc = C[eth] / C[btc]
    out["xm_ethbtc_trend_24"] = ethbtc / ethbtc.shift(24) - 1.0
    # ── breadth / dispersion (доля от ДОСТУПНЫХ) ──
    out["xm_breadth_ema50"] = above.where(avail).mean(axis=1)
    out["xm_breadth_ret24"] = (ret24 > 0).where(avail).mean(axis=1)
    out["xm_disp_24"] = ret24.std(axis=1)
    # ── корзина равного веса (для rel_strength в build) ──
    out["xm_basket_ret_24"] = ret24.mean(axis=1)
    out["xm_basket_ret_72"] = ret72.mean(axis=1)
    out["xm_basket_ret_168"] = ret168.mean(axis=1)
    # короткие окна basket/btc (для импульсного rel_strength H=1..6, ветка коротких признаков)
    for w in (1, 2, 3, 6):
        out[f"xm_basket_ret_{w}"] = C.pct_change(w).mean(axis=1)
        out[f"xm_btc_ret_s{w}"] = C[btc].pct_change(w)
    # ── средняя корреляция к рынку 72h (прокси avg pairwise corr) ──
    mkt = ret1.mean(axis=1)
    corr = pd.DataFrame({s: ret1[s].rolling(72, min_periods=36).corr(mkt) for s in C.columns})
    out["xm_avg_corr_72"] = corr.mean(axis=1)
    # ── per-pair кросс-секционный ранг ret168 [0,1] ──
    rank168 = ret168.rank(axis=1, pct=True)
    for s in C.columns:
        out[f"xm_rank168__{s}"] = rank168[s]

    # ── coverage-gate: индексные (не per-pair) валидны только где ≥MIN_PAIRS доступно ──
    n_avail = avail.sum(axis=1)
    gate = n_avail >= MIN_PAIRS
    idx_cols_gate = [c for c in out.columns if c.startswith("xm_") and "__" not in c]
    out.loc[~gate, idx_cols_gate] = np.nan
    valid = out.index[gate]
    print(f"корзина после EXCLUDE: {C.shape[1]} пар | coverage-gate ≥{MIN_PAIRS}: "
          f"валидное окно {valid.min()} → {valid.max()} ({int(gate.sum())} баров)")

    out = out.reset_index().rename(columns={"index": "date", C.index.name or "index": "date"})
    if "date" not in out.columns:
        out.insert(0, "date", C.index)
    out["date"] = pd.to_datetime(out["date"], utc=True).astype("datetime64[ms, UTC]")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_feather(OUT)
    idx_cols = [c for c in out.columns if c.startswith("xm_") and "__" not in c]
    print(f"✓ {OUT}  ({OUT.stat().st_size/1e6:.2f} MB)")
    print(f"  индексных колонок: {len(idx_cols)}, per-pair rank колонок: "
          f"{sum('__' in c for c in out.columns)}")
    with pd.option_context("display.width", 160):
        print(out[idx_cols].describe().T[["mean", "min", "max"]].to_string())

    if use_s3:
        s3 = s3x.get_client()
        s3x.upload(s3, OUT, S3_KEY)


if __name__ == "__main__":
    main()
