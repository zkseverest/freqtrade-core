#!/usr/bin/env python3
from __future__ import annotations

import importlib
import json
import os
import sys
import time
from multiprocessing import Pool
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path[:0] = ["/root/freqtrade-ai", "/root/freqtrade-ai/analytics"]

from feature_lab.features import regime_ext  # noqa: E402
from target_lab.core.data import load_feather  # noqa: E402
from analytics.signals import mr_core as mc  # noqa: E402
from analytics.signals import mr_labels as ml  # noqa: E402
from analytics.signals import mr_pool  # noqa: E402

USERDATA = "/root/freqtrade-ai"
FEAT_JSON = "/root/freqtrade-ai/strategies_mr/MRRangePooled_features.json"
FEATURE_GROUPS = [
    "regime_ext",
    "volatility",
    "momentum",
    "trend",
    "changepoint",
    "time_features",
    "microstructure",
    "mr_geometry",
]
START_DATE = "2024-06-14"  # кратно 7 и 30 дням от 2021-01-01 (1260 дней)
END_TS = pd.Timestamp("2026-12-08 12:00:00", tz="UTC")
TRAIN_DAYS = 365
SUB = 0.25
SEED = 42
THREADS = 4


def build_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    regime_ext.set_bpd(12)
    parts = []
    for name in FEATURE_GROUPS:
        mod = importlib.import_module(f"feature_lab.features.{name}")
        raw = mod.build(ohlcv)
        if raw.empty:
            continue
        raw.columns = [f"{mod.GROUP}__{c}" for c in raw.columns]
        parts.append(raw)
    return pd.concat(parts, axis=1)


def pair_worker(args: Tuple[str, List[str], List[str], List[str]]) -> Dict:
    pair, dp_feats, k1_feats, k4_feats = args
    t0 = time.time()
    ohlcv = load_feather(USERDATA, "binance", f"{pair}/USDT:USDT", "2h", "futures")
    idx = ohlcv.index.as_unit("ns")
    ohlcv.index = idx
    T = idx.asi8.astype(np.int64)
    start_ns = pd.Timestamp(START_DATE, tz="UTC").as_unit("ns").value

    raw = build_features(ohlcv)
    d = raw[dp_feats].to_numpy(dtype=np.float32)
    DP = np.isfinite(d).all(axis=1) & (T >= start_ns)

    # K1: r_k1_1444 — голова исхода сделки (обучение строго на барах m1, без фиктивных нулей вне сетапа!)
    x1 = raw[k1_feats].to_numpy(dtype=np.float32)
    x1[~np.isfinite(x1)] = np.nan
    y1 = ml.head_label(ohlcv, "r_k1_1444", "2h").to_numpy(dtype=np.float32)
    m1 = ml.setup_mask(ohlcv, "k1_1444", "2h").to_numpy(dtype=bool)

    # K4: mae_13 — рыночная голова (маска веса m_any = head_mask("mae_13"), wmult=3.0, sub=0.25)
    x4 = raw[k4_feats].to_numpy(dtype=np.float32)
    x4[~np.isfinite(x4)] = np.nan
    y4 = ml.head_label(ohlcv, "mae_13", "2h").to_numpy(dtype=np.float32)
    m4 = ml.head_mask(ohlcv, "mae_13", "2h").to_numpy(dtype=bool)

    # Сигналы правил для портфельного файла событий (vol_rank_365 >= 0.8, long)
    df_reset = ohlcv.reset_index()
    ind = mc.build_indicators(df_reset, "2h")
    vr = mc.vol_rank_365(df_reset, ind, "2h").to_numpy(dtype=float) >= 0.8
    ev1, _, _ = mc.entry_masks(df_reset, ind, "K1", {"k": 2.0})
    ev4, _, _ = mc.entry_masks(df_reset, ind, "K4", {"n": 20})
    sig1 = ev1.to_numpy(dtype=bool) & vr
    sig4 = ev4.to_numpy(dtype=bool) & vr

    U = mr_pool.hash_uniform(f"{pair}/USDT:USDT", T, 0)
    print(f"Prepared {pair}: rows={len(T)}, dp={int(DP.sum())}, sig1={int(sig1.sum())}, sig4={int(sig4.sum())}, {time.time()-t0:.1f}s", flush=True)
    return {
        "pair": pair,
        "T": T,
        "dates": idx,
        "DP": DP,
        "U": U,
        "X1": x1, "Y1": y1, "M1": m1, "fin1": np.isfinite(x1).all(axis=1), "sig1": sig1,
        "X4": x4, "Y4": y4, "M4": m4, "fin4": np.isfinite(x4).all(axis=1), "sig4": sig4,
    }


def run_wf_and_save(
    blocks: List[Dict],
    head: str,
    x_key: str,
    y_key: str,
    m_key: str,
    fin_key: str,
    sig_key: str,
    purge_bars: int,
    cadence: int,
    is_outcome: bool,
    wmult: float,
    out_dir: str,
    pf_name: str,
) -> None:
    from xgboost import XGBRegressor

    t0 = time.time()
    os.makedirs(os.path.join(out_dir, "_pf"), exist_ok=True)
    starts = mr_pool.window_starts(START_DATE, END_TS, cadence)
    step_ns = cadence * mr_pool.DAY_NS
    purge_ns = purge_bars * 2 * 3600 * 10**9
    preds = {b["pair"]: np.full(len(b["T"]), np.nan, dtype=np.float64) for b in blocks}
    min_rows = 200 if is_outcome else mr_pool.MIN_TRAIN_ROWS

    trained_wins = 0
    for ts_win in starts:
        s_ns = int(ts_win.as_unit("ns").value)
        xs, ys, ws = [], [], []
        for b in blocks:
            if is_outcome:
                # Как в gl_pooled.py: голова исхода обучается СТРОГО на барах своей маски с весом 1.0
                tr = (
                    (b["T"] >= s_ns - TRAIN_DAYS * mr_pool.DAY_NS)
                    & (b["T"] < s_ns - purge_ns)
                    & np.isfinite(b[y_key])
                    & b[fin_key]
                    & b[m_key]
                )
                if tr.any():
                    xs.append(b[x_key][tr])
                    ys.append(b[y_key][tr])
                    ws.append(np.ones(int(tr.sum()), dtype=np.float32))
            else:
                tr, w = mr_pool.train_rows(
                    b["T"], b[y_key], b[fin_key], b[m_key], b["U"],
                    s_ns, TRAIN_DAYS, purge_ns, wmult, SUB,
                )
                if tr.any():
                    xs.append(b[x_key][tr])
                    ys.append(b[y_key][tr])
                    ws.append(w)
        n = sum(len(y) for y in ys)
        if n < min_rows:
            continue
        params = dict(mr_pool.TRAIN_PARAMS)
        params["n_jobs"] = THREADS
        params["random_state"] = SEED
        mdl = XGBRegressor(**params)
        mdl.fit(np.concatenate(xs), np.concatenate(ys), sample_weight=np.concatenate(ws))
        trained_wins += 1
        for b in blocks:
            rows = np.flatnonzero((b["T"] >= s_ns) & (b["T"] < s_ns + step_ns) & b[fin_key])
            if len(rows):
                preds[b["pair"]][rows] = mdl.predict(b[x_key][rows]).astype(np.float32).astype(np.float64)

    pf_ts, pf_vals = [], []
    col_pred = f"&-{head}"
    for b in blocks:
        p = b["pair"]
        pr = preds[p]
        dp = (b["DP"] & np.isfinite(pr)).astype(np.float64)
        df_out = pd.DataFrame({
            "date": b["dates"],
            "do_predict": dp,
            col_pred: pr,
        })
        df_out.to_feather(os.path.join(out_dir, f"{p}.feather"))
        mask = b[sig_key] & (dp == 1.0)
        if mask.any():
            pf_ts.append(b["T"][mask])
            pf_vals.append(pr[mask])

    ev_t = np.concatenate(pf_ts)
    ev_v = np.concatenate(pf_vals)
    order = np.argsort(ev_t, kind="stable")
    pf_df = pd.DataFrame({"t": ev_t[order].astype(np.int64), head: ev_v[order].astype(np.float64)})
    pf_path = os.path.join(out_dir, "_pf", f"{pf_name}.feather")
    pf_df.to_feather(pf_path)
    print(f"WF {head} (outcome={is_outcome}, cadence={cadence}d, wmult={wmult}): wins={trained_wins}/{len(starts)}, pf_events={len(pf_df)}, saved -> {out_dir} in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    cfg41 = json.load(open("/root/freqtrade-ai/audit1005/bot41/config_live.json"))
    pairs = sorted(p.split("/")[0] for p in cfg41["exchange"]["pair_whitelist"])
    assert len(pairs) == 35 and "SUSHI" not in pairs
    fj = json.load(open(FEAT_JSON))
    dp_feats = fj["dp"]
    k1_feats = fj["r_k1_1444"]
    k4_feats = fj["mae_13"]

    print(f"Building features for {len(pairs)} pairs (no SUSHI), dp={len(dp_feats)}...", flush=True)
    with Pool(4) as pool:
        blocks = pool.map(pair_worker, [(p, dp_feats, k1_feats, k4_feats) for p in pairs])

    run_wf_and_save(
        blocks,
        head="r_k1_1444",
        x_key="X1", y_key="Y1", m_key="M1", fin_key="fin1", sig_key="sig1",
        purge_bars=24, cadence=7, is_outcome=False, wmult=30.0,
        out_dir="/root/freqtrade-ai/pred_mr/k1_w30_s42",
        pf_name="K1",
    )
    run_wf_and_save(
        blocks,
        head="mae_13",
        x_key="X4", y_key="Y4", m_key="M4", fin_key="fin4", sig_key="sig4",
        purge_bars=13, cadence=30, is_outcome=False, wmult=3.0,
        out_dir="/root/freqtrade-ai/pred_mr/k4_mae13_w3h_s42",
        pf_name="K4",
    )


if __name__ == "__main__":
    main()
