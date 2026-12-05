"""
Построитель индексов и признаков группы `inter_pair_indices` (фабрика Grid_1h4h_P6, блок C1, бриф `agent/factory/briefs/Grid_1h4h_P6_2026-10.md` §2.3).
Формулы — `analytics/signals/grid_ix.py` (единая точка истины). Всё — на часовой сетке по ЗАКРЫТЫМ барам 1h; 2h / 4h — значение часа T + k − 1 (закрытие бара ТФ),
без shift(−N) (`grid_ix.tf_align`, применяется при подмешивании в Feature Lab).

Источники: уровни Crypto Index `runs/crypto_index/out/levels_1h.parquet` (MAJ_cap, TOP10_cap, ALT_ew; ядро `idx_core.py`), часовые свечи пар (BTC / ETH — OHLC для GK;
пул 36 пар Grid — high / low / close для структуры рынка), фандинг пула `panel_funding.parquet`.
Выход (каталог --out, по умолчанию user-data-ai/data/indices):
  idx_1h.feather        — date + ix_lvl_<src> (уровни) + признаки источников ix_<src>_* + структура рынка ix_breadth_* / ix_disp_24 / ix_corr_50 / ix_fund_*;
  idx_pairs_1h.feather  — date + «пара против MAJ» широкими колонками ix_<признак>__<SYM> (SYM — как в Binance, напр. ETHUSDT);
  idx_build.md          — размеры, заполненность по годам, время.
Запуск (ВПС2, контейнер): bash runs/grid_1h4h_p6/run_ix.sh analytics/feature_lab/build_indices.py
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/dev/trade")
from analytics.signals import grid_ix as gx  # noqa: E402

CI_OUT = os.environ.get("IDX_OUT", "/home/dev/trade/runs/crypto_index/out")
DATA_DIR = "/home/dev/trade/user-data-ai/data/binance/futures"
POOL36 = ("TRX LTC XRP ETH 1INCH EGLD DOGE ZEC AAVE NEAR XMR BNB ATOM BCH DOT XLM BTC ADA QTUM LINK IOTA POL DASH HBAR FIL 1000SHIB SOL ARPA TAO BAND "
          "SUSHI ENJ OP SUI AVAX UNI").split()
YEARS = [2021, 2022, 2023, 2024, 2025, 2026]


def read_ohlc(pair: str, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Часовые свечи пары на сетке grid (пропуски — NaN)."""
    d = pd.read_feather(f"{DATA_DIR}/{pair}_USDT_USDT-1h-futures.feather")
    d["date"] = pd.to_datetime(d["date"], utc=True)
    return d.set_index("date")[["open", "high", "low", "close"]].astype(float).reindex(grid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/dev/trade/user-data-ai/data/indices")
    ap.add_argument("--end", default="", help="обрезать данные по дате (тест заглядывания): значения до неё не должны меняться")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    lv = pd.read_parquet(f"{CI_OUT}/levels_1h.parquet").astype(float)
    lv.index = pd.DatetimeIndex(lv.index).tz_convert("UTC") if lv.index.tz is not None else pd.DatetimeIndex(lv.index).tz_localize("UTC")
    grid = pd.date_range(lv.index[0], lv.index[-1], freq="1h", tz="UTC")
    if a.end:
        grid = grid[grid < pd.Timestamp(a.end, tz="UTC")]
    lv = lv.reindex(grid)
    ohlc = {p: read_ohlc(p, grid) for p in POOL36}
    close = pd.DataFrame({p: ohlc[p]["close"] for p in POOL36})
    high = pd.DataFrame({p: ohlc[p]["high"] for p in POOL36})
    low = pd.DataFrame({p: ohlc[p]["low"] for p in POOL36})
    fund = None
    fp = f"{CI_OUT}/panel_funding.parquet"
    if os.path.exists(fp):
        fund = pd.read_parquet(fp).astype(float)
        fund.index = pd.DatetimeIndex(fund.index).tz_convert("UTC") if fund.index.tz is not None else pd.DatetimeIndex(fund.index).tz_localize("UTC")
        fund = fund[[c for c in fund.columns if c in POOL36]].reindex(grid)
    src = {"maj": (lv["MAJ_cap"], None), "btc": (close["BTC"], ohlc["BTC"]), "eth": (close["ETH"], ohlc["ETH"]),
           "top10": (lv["TOP10_cap"], None), "alt": (lv["ALT_ew"], None)}
    parts: List[pd.DataFrame] = [pd.DataFrame({f"ix_lvl_{k}": v[0] for k, v in src.items()}, index=grid)]
    for k, (lev, oh) in src.items():
        parts.append(gx.source_features(k, lev, oh))
    parts.append(gx.structure_features(close, high, low, fund))
    common = pd.concat(parts, axis=1).astype("float32")
    pv = gx.pair_vs_index(close, lv["MAJ_cap"])
    wide = pd.concat({f"ix_{k}__{p}USDT": v[p] for k, v in pv.items() for p in POOL36}, axis=1).astype("float32")
    common.index.name = "date"
    wide.index.name = "date"
    common.reset_index().to_feather(os.path.join(a.out, "idx_1h.feather"))
    wide.reset_index().to_feather(os.path.join(a.out, "idx_pairs_1h.feather"))
    yrs = common.index.year
    md = [f"# Индексы и признаки группы inter_pair_indices — построение {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC", "",
          f"Сетка 1h {grid[0]} — {grid[-1]} ({len(grid)} ч); общих колонок {common.shape[1]}, «пара против MAJ» {wide.shape[1]} ({len(pv)} признаков × {len(POOL36)} пар);"
          f" размер {os.path.getsize(os.path.join(a.out, 'idx_1h.feather')) / 1e6:.1f} + {os.path.getsize(os.path.join(a.out, 'idx_pairs_1h.feather')) / 1e6:.1f} МБ; {time.time() - t0:.0f} с.", "",
          "| колонка | " + " | ".join(str(y) for y in YEARS) + " |", "|---|" + "---:|" * len(YEARS)]
    for c in common.columns:
        md.append(f"| {c} | " + " | ".join(f"{100 * common[c][yrs == y].notna().mean():.0f} %" for y in YEARS) + " |")
    open(os.path.join(a.out, "idx_build.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md[:3]), flush=True)
    print(f"готово: {a.out} ({time.time() - t0:.0f} с)", flush=True)


if __name__ == "__main__":
    main()
