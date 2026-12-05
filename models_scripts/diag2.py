import json, zipfile, os, sys
import pandas as pd, numpy as np
z = zipfile.ZipFile(os.environ["CELL_ZIP"])
res = [n for n in z.namelist() if n.endswith(".json") and "config" not in n and "market_change" not in n]
d = json.loads(z.read(res[0])); k = list(d["strategy"].keys())[0]
tr = pd.DataFrame(d["strategy"][k]["trades"])
print("колонки:", [c for c in tr.columns][:30])
sub = tr[tr["exit_reason"] == "tp_short"][["open_rate","close_rate","profit_ratio","profit_abs","trade_duration","leverage","is_short"]] if "is_short" in tr.columns else tr[tr["exit_reason"]=="tp_short"]
print(sub.head(14).to_string())
print("\nсредний profit_ratio по причинам:")
print(tr.groupby("exit_reason")["profit_ratio"].agg(["count","mean","sum"]).to_string())
