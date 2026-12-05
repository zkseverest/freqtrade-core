"""Выгрузка сделок XLM-прогонов (референс лайт q80×tc1 всех сидов + база trailc1) из zip freqtrade → JSONL."""
import zipfile, json, glob, os, re, sys
OUT = "/root/freqtrade-ai/runs/xlm_map_trades.jsonl"
paths = sorted(set(glob.glob("/root/freqtrade-ai/backtest_results/**/*.zip", recursive=True)))
n_out = 0; seen = set()
with open(OUT, "w") as fo:
    for p in paths:
        base = os.path.basename(p)
        try:
            z = zipfile.ZipFile(p)
            names = z.namelist()
            main = [n for n in names if n.endswith(".json") and "meta" not in n and "config" not in n]
            cfgn = [n for n in names if n.endswith("_config.json")]
            if not main: continue
            d = json.loads(z.read(main[0]))
            cfg = json.loads(z.read(cfgn[0])) if cfgn else {}
        except Exception as e:
            continue
        for strat, s in d.get("strategy", {}).items():
            trades = s.get("trades", [])
            if not trades or not any("XLM" in t.get("pair", "") for t in trades[:3]): continue
            ident = (cfg.get("freqai", {}) or {}).get("identifier", "")
            seed = (cfg.get("freqai", {}) or {}).get("model_training_parameters", {}).get("seed")
            name = base.replace(".zip", "")
            # классификация конфига
            if strat == "MACrossBaseline_4h":
                kind = "base"
            elif "/xfc/" in p and re.fullmatch(r"(mp5_xlm520_v_q80_tc1|mp6_v_q80_tc1_s4[3-6])_20\d\d", name):
                kind = "lite_ref"
            else:
                continue
            key = (kind, seed, s.get("backtest_start"), s.get("backtest_end"))
            if key in seen: continue
            seen.add(key)
            for t in trades:
                fo.write(json.dumps({"kind": kind, "cfg": name, "seed": seed, "ident": ident,
                    "bt_start": s.get("backtest_start"), "bt_end": s.get("backtest_end"),
                    "open_date": t.get("open_date"), "close_date": t.get("close_date"),
                    "profit_abs": t.get("profit_abs"), "profit_ratio": t.get("profit_ratio"),
                    "is_short": t.get("is_short"), "exit_reason": t.get("exit_reason"),
                    "trade_duration": t.get("trade_duration"), "open_rate": t.get("open_rate"),
                    "close_rate": t.get("close_rate"), "min_rate": t.get("min_rate"), "max_rate": t.get("max_rate")}) + "\n")
                n_out += 1
print("zip scanned:", len(paths), "| runs kept:", len(seen), "| trades:", n_out)
for k in sorted(seen, key=lambda x: (x[0], str(x[1]), str(x[2]))): print(k)
