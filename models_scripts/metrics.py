import json, zipfile, glob, sys
rows=[]
for z in sorted(glob.glob("/freqtrade/user_data/backtest_results/*.zip")):
    try:
        zf=zipfile.ZipFile(z); names=zf.namelist()
        c=[n for n in names if "config" in n]
        bot=json.loads(zf.read(c[0])).get("bot_name","?") if c else "?"
        if bot not in ("ichimoku1h_rr25am70_2024","ichimoku1h_rr25am70_solo","ichimoku1h_rr25am70_oos26",
                       "ichi_ctl_d1t+40m100_2024","ichi_ctl_d1t+40m100_solo","ichi_ctl_d1t+40m100_oos26"):
            continue
        r=[n for n in names if n.endswith(".json") and "config" not in n and "market_change" not in n]
        d=json.loads(zf.read(r[0])); k=list(d["strategy"].keys())[0]; s=d["strategy"][k]
        rows.append((bot, s["total_trades"], s["profit_total"]*100, s.get("profit_factor",0),
                     s.get("max_drawdown_account",s.get("max_drawdown",0))*100,
                     s.get("sharpe",0), s.get("sortino",0), s.get("calmar",0),
                     s.get("expectancy_ratio",0), s.get("winrate",0)*100,
                     s.get("trades_per_day",0), s.get("starting_balance",0), s.get("final_balance",0)))
    except Exception as e:
        pass
print(f"{'bot':32s} {'n':>4s} {'profit%':>8s} {'PF':>5s} {'maxDD%':>7s} {'Sharpe':>7s} {'Sortino':>8s} {'Calmar':>7s} {'exp_r':>6s} {'WR%':>5s} {'tr/day':>7s}")
for r in rows:
    print(f"{r[0]:32s} {r[1]:4d} {r[2]:8.2f} {r[3]:5.2f} {r[4]:7.2f} {r[5]:7.2f} {r[6]:8.2f} {r[7]:7.2f} {r[8]:6.2f} {r[9]:5.1f} {r[10]:7.3f}")
print("\nбаланс:", [(r[0], r[11], round(r[12],1)) for r in rows][:1])
