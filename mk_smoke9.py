"""Smoke-конфиг серии jks9: мультипарный прогон (2 пары) с кэшем уровней."""
import json

SRC = "/root/freqtrade-ai/configs/jks/ETH_15m.json"
c = json.load(open(SRC))
c["exchange"]["pair_whitelist"] = ["BTC/USDT:USDT", "ETH/USDT:USDT"]
c["max_open_trades"] = 2
c["dry_run_wallet"] = 100000
c["jks"] = {"target_mode": "nearest_alive", "tp_rule": "frac_or_free", "tp_frac": 0.5,
            "trailing_pct": 0.0, "require_stop_level": False, "stop_mode": "fixed",
            "max_stop_pct": 1.5, "min_potential_pct": 2.5,
            "levels_cache_dir": "/freqtrade/user_data/jks_cache"}
json.dump(c, open("/root/freqtrade-ai/configs/jks9_smoke.json", "w"), indent=1)
c["jks"]["levels_cache_dir"] = ""
json.dump(c, open("/root/freqtrade-ai/configs/jks9_smoke_nocache.json", "w"), indent=1)
print("smoke-конфиги готовы")
