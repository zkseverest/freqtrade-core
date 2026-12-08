#!/usr/bin/env python3
from __future__ import annotations

import importlib
import json
import os
import sys
import time
import zipfile
from multiprocessing import Pool
from typing import Dict, List, Tuple

os.environ["FL_N_JOBS"] = "4"

import numpy as np
import pandas as pd

sys.path[:0] = ["/root/freqtrade-ai", "/root/freqtrade-ai/analytics"]

from feature_lab.core.pipeline import run_selection  # noqa: E402
from feature_lab.features import regime_ext  # noqa: E402
from target_lab.core.data import load_feather  # noqa: E402
from analytics.signals import mr_labels as ml  # noqa: E402

USERDATA = "/root/freqtrade-ai"
PAIRS_ALL = (
    "1000SHIB 1INCH AAVE ADA ARPA ATOM AVAX BAND BCH BNB BTC DASH DOGE DOT EGLD ENJ ETH FIL HBAR IOTA "
    "LINK LTC NEAR OP POL QTUM SOL SUI SUSHI TAO TRX UNI XLM XMR XRP ZEC"
).split()
AUDIT_PAIRS = ["BTC", "1000SHIB", "DOGE", "ZEC", "TRX", "ETH"]
MR_GROUPS = [
    "regime_ext",
    "volatility",
    "momentum",
    "trend",
    "changepoint",
    "time_features",
    "microstructure",
    "mr_geometry",
]
SEL_START, SEL_END = "2022-01-01", "2025-01-01"
DATA_CUTOFF = "2025-02-01"
OTHER_FRAC = 0.10
SEED_SAMPLE = 7
SCALE_RATIO = 20.0
SEL_CFG = {
    "max_nan_ratio": 0.3,
    "corr_threshold": 0.9,
    "mi_top_n": 60,
    "perm_repeats": 5,
    "perm_splits": 3,
    "perm_min_samples": 300,
    "final_top_n": 15,
    "vif_filter": True,
    "vif_threshold": 10.0,
    "vif_min_features": 4,
    "compute_vif": True,
}
OUT_PATH = "/root/freqtrade-ai/strategies_mr/MRRangePooled_features.json"


def build_raw_features(df: pd.DataFrame) -> pd.DataFrame:
    regime_ext.set_bpd(12)
    parts = []
    for name in MR_GROUPS:
        mod = importlib.import_module(f"feature_lab.features.{name}")
        raw = mod.build(df)
        if raw.empty:
            continue
        raw.columns = [f"{mod.GROUP}__{c}" for c in raw.columns]
        parts.append(raw)
    out = pd.concat(parts, axis=1)
    return out.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def audit_pair_worker(pair: str) -> Tuple[str, pd.Series]:
    df = load_feather(USERDATA, "binance", f"{pair}/USDT:USDT", "2h", "futures")
    df = df.loc[:DATA_CUTOFF]
    feats = build_raw_features(df)
    w = (feats.index >= pd.Timestamp(SEL_START, tz="UTC")) & (feats.index < pd.Timestamp(SEL_END, tz="UTC"))
    return pair, feats.loc[w].abs().mean()


def sample_pair_worker(args: Tuple[int, str, List[str]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    idx, pair, keep_cols = args
    df = load_feather(USERDATA, "binance", f"{pair}/USDT:USDT", "2h", "futures")
    df = df.loc[:DATA_CUTOFF]
    feats = build_raw_features(df)[keep_cols]
    w_base = (df.index >= pd.Timestamp(SEL_START, tz="UTC")) & (df.index < pd.Timestamp(SEL_END, tz="UTC"))

    rng = np.random.default_rng(SEED_SAMPLE + idx)
    u = rng.random(len(df))

    # 1) ext_12 под маской k2_388 + 10% прочих
    y_ext = ml.head_label(df, "ext_12", "2h")
    m_k2 = ml.setup_mask(df, "k2_388", "2h").to_numpy(dtype=bool)
    take_ext = w_base & y_ext.notna().to_numpy() & (m_k2 | (~m_k2 & (u < OTHER_FRAC)))
    df_ext = feats.loc[take_ext].copy()
    df_ext["y"] = y_ext.loc[take_ext].to_numpy(dtype=np.float32)
    df_ext["date"] = df.index[take_ext]
    df_ext["pair"] = pair

    # 2) mae_13 под маской head_mask(mae_13) (= m_any) + 10% прочих
    y_mae = ml.head_label(df, "mae_13", "2h")
    m_any = ml.head_mask(df, "mae_13", "2h").to_numpy(dtype=bool)
    take_mae = w_base & y_mae.notna().to_numpy() & (m_any | (~m_any & (u < OTHER_FRAC)))
    df_mae = feats.loc[take_mae].copy()
    df_mae["y"] = y_mae.loc[take_mae].to_numpy(dtype=np.float32)
    df_mae["date"] = df.index[take_mae]
    df_mae["pair"] = pair

    return df_ext, df_mae


def main() -> None:
    t0 = time.time()
    print("[1/4] Running scale_audit across 6 pairs...", flush=True)
    with Pool(4) as pool:
        aud_res = dict(pool.map(audit_pair_worker, AUDIT_PAIRS))
    m = pd.DataFrame(aud_res)
    ratio = m.max(axis=1) / m.replace(0, np.nan).min(axis=1)
    keep_cols = sorted(m.index[(ratio <= SCALE_RATIO) & ratio.notna()].tolist())
    drop_cols = sorted(m.index[~((ratio <= SCALE_RATIO) & ratio.notna())].tolist())
    print(f"Scale audit done in {time.time() - t0:.1f}s: keep={len(keep_cols)}, drop={drop_cols}", flush=True)

    t1 = time.time()
    print("[2/4] Sampling 36 pairs for ext_12 (P@k2_388) and mae_13 (P)...", flush=True)
    tasks = [(i, p, keep_cols) for i, p in enumerate(PAIRS_ALL)]
    with Pool(4) as pool:
        res = pool.map(sample_pair_worker, tasks)
    ext_parts = [r[0] for r in res]
    mae_parts = [r[1] for r in res]
    df_ext = pd.concat(ext_parts, ignore_index=True).sort_values(["date", "pair"], kind="stable").reset_index(drop=True)
    df_mae = pd.concat(mae_parts, ignore_index=True).sort_values(["date", "pair"], kind="stable").reset_index(drop=True)
    print(f"Sampling done in {time.time() - t1:.1f}s: ext_12 rows={len(df_ext)}, mae_13 rows={len(df_mae)}", flush=True)

    t2 = time.time()
    print("[3/4] Selecting features for ext_12 and mae_13...", flush=True)
    st_ext = run_selection(df_ext[keep_cols], df_ext["y"], dict(SEL_CFG))
    ext12_feats = list(st_ext.get("final_features", []))
    print(f"ext_12 selected ({len(ext12_feats)}):", ext12_feats, flush=True)

    st_mae = run_selection(df_mae[keep_cols], df_mae["y"], dict(SEL_CFG))
    mae13_feats = list(st_mae.get("final_features", []))
    print(f"mae_13 selected ({len(mae13_feats)}):", mae13_feats, flush=True)
    print(f"Selection done in {time.time() - t2:.1f}s", flush=True)

    print("[4/4] Merging with mrml_2h_P_s42.zip heads and saving...", flush=True)
    with zipfile.ZipFile("/root/freqtrade-ai/backtest_results/mr_in/mrml_2h_P_s42.zip") as z:
        cfg = json.loads([z.read(n) for n in z.namelist() if n.endswith("_config.json")][0])
    ref_cols = cfg["freqai"]["mr_head_cols"]
    out: Dict[str, List[str]] = {
        "ext_12": ext12_feats,
        "mae_13": mae13_feats,
    }
    for k, cols in ref_cols.items():
        head_name = k.removeprefix("&-")
        out[head_name] = [c.removeprefix("%-") for c in cols]

    dp_set = set()
    for head_name, cols in out.items():
        dp_set.update(cols)
    out["dp"] = sorted(dp_set)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Saved {OUT_PATH}: heads={list(out.keys())}, dp={len(out['dp'])} feats, total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
