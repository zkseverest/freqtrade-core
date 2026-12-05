import zipfile, json, glob, datetime as dt
pats = ["mp5_xlm520_v_q80_tc1_20*.zip", "xvg1_L80_s42_20*.zip", "xvg2_A_d30Vp60_s42_20*.zip"]
for pat in pats:
    for p in sorted(glob.glob(pat)):
        z = zipfile.ZipFile(p)
        main = [n for n in z.namelist() if n.endswith(".json") and "meta" not in n and "config" not in n][0]
        s = list(json.loads(z.read(main))["strategy"].values())[0]
        ts = s.get("backtest_run_start_ts")
        run = dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S") if ts else "?"
        print(f'{p[:-4]} | {run} UTC | {s.get("backtest_start","?")[:10]} -> {s.get("backtest_end","?")[:10]} | {s.get("profit_total_abs",0):.1f}')
