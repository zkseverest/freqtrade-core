#!/usr/bin/env python3
import glob, json, zipfile, os, sys, statistics
from collections import Counter, defaultdict

BASE = "/root/freqtrade-ai/backtest_results/xfc"

def load(zp):
    with zipfile.ZipFile(zp) as z:
        n = [x for x in z.namelist() if x.endswith(".json") and "_config" not in x][0]
        return json.loads(z.read(n))

def metrics(zp):
    d = load(zp)
    st = d["strategy"]
    k = list(st.keys())[0]
    s = st[k]
    return {
        "pnl": s.get("profit_total_abs"),
        "pf": s.get("profit_factor"),
        "n": s.get("total_trades"),
        "wr": (s.get("wins",0)/s.get("total_trades")*100) if s.get("total_trades") else None,
        "dd": s.get("max_drawdown_account", s.get("max_drawdown")),
        "sharpe": s.get("sharpe"),
        "trades": [(t["pair"], t["open_date"], t["close_date"], t["profit_abs"], t.get("is_short"), t.get("exit_reason")) for t in s.get("trades", [])],
        "startup": s.get("backtest_run_start_ts"),
    }

cfgs = ["dm4_tc13_s42","dm4_tc20_s42","dm4_tc40_s42",
        "dm4_k035m15_s42","dm4_k035m20_s42","dm4_k050m15_s42","dm4_k050m20_s42","dm4_k075m15_s42","dm4_k075m20_s42",
        "dm4_ctrl2300_s42","dm4_wd_s42","dm4_wu_s42","dm4_wa_s42",
        "dm4_p60_s42","dm4_p65_s42","dm4_p70_s42",
        "dm3b_sc05q015_s44","dm3b_sc05q015_s46"]
years = [2022,2023,2024,2025,2026]

out = {}
for c in cfgs:
    out[c] = {}
    for y in years:
        zp = f"{BASE}/{c}_{y}.zip"
        if not os.path.exists(zp):
            out[c][y] = None
            continue
        out[c][y] = metrics(zp)
print(json.dumps(out))
