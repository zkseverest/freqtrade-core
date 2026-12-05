"""Генератор конфигов CLS V2 (классификаторы: triple-barrier и родня) — базовый фичсет vs
переподобранные fl-группы. Комбо ЗАДАНЫ A-PRIORI по IS-рангу per-group скрина (_cls_screen.py,
без hmm — lookahead), НЕ по OOS (урок traj_short §14). Walk-forward train 180д / bt 14д.
Запуск: python3 analytics/gen_cls_v2.py
Выход: user-data-ai/configs/cls_v2/cls2_<mode>_<feat>_<is|oos>.json
"""
import copy, json
from pathlib import Path

SRC = {"single": "user-data-ai/config_cls_single_eth_bt.json",
       "meta":   "user-data-ai/config_cls_meta_eth_bt.json",
       "dual":   "user-data-ai/config_cls_dual_eth_bt.json"}
OUT = Path("user-data-ai/configs/cls_v2"); OUT.mkdir(parents=True, exist_ok=True)
IS_TR, OOS_TR = "20250101-20260101", "20260101-20260623"

# a-priori комбо: топ-5 групп по IS-AUC per-group скрина 2026-07-13 (hmm исключён — leak)
COMBO = {
    "single": ["strategy_metrics", "momentum", "returns", "volatility", "macd_extended"],   # cls3 AUC_ud25
    "meta":   ["time", "multi_timeframe", "macd_extended", "strategy_metrics", "momentum"],  # mwin AUC25
    "dual":   ["macd_extended", "swing_position", "strategy_metrics", "regime", "returns",           # lwin ∪ swin
               "time", "levels", "trend", "momentum"],
}

def make(mode: str, feat: str, label: str) -> tuple[str, dict]:
    c = copy.deepcopy(json.load(open(SRC[mode])))
    c["timerange"] = IS_TR if label == "is" else OOS_TR
    c["exchange"]["pair_whitelist"] = ["ETH/USDT:USDT"]
    fa = c["freqai"]
    ident = f"cls2_{mode}_{feat}_{label}"
    fa["identifier"] = ident
    fa["train_period_days"] = 180
    fa["backtest_period_days"] = 14
    fa["purge_old_models"] = 2
    fa["feature_parameters"]["include_corr_pairlist"] = []
    fa["feature_parameters"]["include_timeframes"] = ["1h"]
    if feat == "fl":
        fa["feature_mode"] = "fl_groups"
        fa["fl_groups"] = COMBO[mode]
    else:
        fa["feature_mode"] = "base"
    fa["model_training_parameters"]["n_jobs"] = 3
    return ident, c

def main() -> None:
    written = []
    for mode in ("single", "meta", "dual"):
        for feat in ("base", "fl"):
            for label in ("is", "oos"):
                ident, cfg = make(mode, feat, label)
                json.dump(cfg, open(OUT / f"{ident}.json", "w"), indent=2, ensure_ascii=False)
                written.append(ident)
    print(f"{len(written)} конфигов в {OUT}:"); print("\n".join(written))

if __name__ == "__main__":
    main()
