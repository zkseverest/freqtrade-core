import json, zipfile, glob
want = {"ichimoku1h_rr25am70_2024":"база 2024","ichimoku1h_rr25am70_solo":"база 2025",
        "ichimoku1h_rr25am70_oos26":"база 2026H1","ichimoku1h_rr25am70tpx_2024":"TPX 2024",
        "ichimoku1h_rr25am70tpx_solo":"TPX 2025","ichimoku1h_rr25am70tpx_oos26":"TPX 2026H1"}
seen={}
for z in sorted(glob.glob("/freqtrade/user_data/backtest_results/*.zip")):
    try:
        zf=zipfile.ZipFile(z); n=zf.namelist()
        c=[x for x in n if "config" in x]
        bot=json.loads(zf.read(c[0])).get("bot_name","") if c else ""
        if bot not in want: continue
        r=[x for x in n if x.endswith(".json") and "config" not in x and "market_change" not in x]
        d=json.loads(zf.read(r[0])); k=list(d["strategy"].keys())[0]; s=d["strategy"][k]
        seen[bot]=(want[bot], s["total_trades"], s["profit_total"]*100, s.get("profit_factor",0),
                   s.get("max_drawdown_account",0)*100, s.get("sharpe",0), s.get("sortino",0),
                   s.get("calmar",0), s.get("expectancy_ratio",0))
    except Exception: pass
print(f"{'':12s} {'n':>4s} {'profit%':>8s} {'PF':>5s} {'maxDD%':>7s} {'Sharpe':>7s} {'Sortino':>8s} {'Calmar':>7s} {'exp_r':>6s}")
for key in ["ichimoku1h_rr25am70_2024","ichimoku1h_rr25am70tpx_2024",
            "ichimoku1h_rr25am70_solo","ichimoku1h_rr25am70tpx_solo",
            "ichimoku1h_rr25am70_oos26","ichimoku1h_rr25am70tpx_oos26"]:
    if key in seen:
        v=seen[key]
        print(f"{v[0]:12s} {v[1]:4d} {v[2]:8.2f} {v[3]:5.2f} {v[4]:7.2f} {v[5]:7.2f} {v[6]:8.2f} {v[7]:7.2f} {v[8]:6.2f}")
