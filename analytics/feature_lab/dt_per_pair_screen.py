"""
Per-pair FL-скрининг для M_screened (DT-связка). Прогоняет конкурентный отбор всех
групп против обоих DT-таргетов (fwd_sharpe h24, abs_return h24) на КАЖДОЙ из 5 торговых
пар, затем агрегирует: фича включается в M_screened, если выжила на ≥3/5 пар.

Причина (валидация Fable): прежний скрининг был на BTC (только corr-пара, не торгуем),
576 PPR-баров, хвост perm<0.005 ≈ шум. Кросс-парная повторяемость — фильтр шума.

Запуск: cd /home/dev/trade/analytics && python3 -m feature_lab.dt_per_pair_screen
"""
from __future__ import annotations

import copy
import glob
import os
import tempfile
from collections import Counter

import yaml

from feature_lab.cli import run

PAIRS = ["XMR/USDT:USDT", "AAVE/USDT:USDT", "XRP/USDT:USDT", "ETH/USDT:USDT", "SUI/USDT:USDT"]
TARGETS = {
    "sharpe": {"module": "forward_sharpe", "params": {"horizon": 24}},
    "absret": {"module": "abs_return", "params": {"horizon": 24, "atr_period": 14}},
}
GROUPS = [
    "volatility", "volume", "trend", "momentum", "regime", "returns", "divergence",
    "macd_extended", "ichimoku", "microstructure", "smart_money", "speed",
    "sequence_patterns", "swing_position", "impulse", "prediction_proxy",
    "time_features", "multi_timeframe", "levels", "derivatives", "strategy_metrics",
    "inter_pair_indices",
]
BASE = {
    "userdata_dir": "/home/dev/trade/user-data-ai",
    "exchange": "binance", "timeframe": "1h", "candle_type": "futures",
    "timerange": "20250101-20260101", "mask": "ppr_any", "mask_diagnostic": "dual",
    "groups": GROUPS, "use_reduced": False,
    "selection": {"max_nan_ratio": 0.3, "corr_threshold": 0.90, "mi_top_n": 50,
                  "perm_repeats": 5, "perm_splits": 3, "final_top_n": 20,
                  "vif_filter": True, "vif_threshold": 10.0, "compute_vif": True},
}
RUNROOT = "runs/feature_lab"


def _final_features(run_name: str) -> list[str]:
    """Достаёт финальные фичи последнего рана по имени (из selected_features.yaml или report.md)."""
    dirs = sorted(glob.glob(f"{RUNROOT}/*_{run_name}"))
    if not dirs:
        return []
    d = dirs[-1]
    sf = os.path.join(d, "selected_features.yaml")
    if os.path.exists(sf):
        data = yaml.safe_load(open(sf)) or {}
        feats = data.get("features") or data.get("selected_features") or []
        if feats:
            return [str(f) for f in feats]
    # fallback: парс report.md
    rep = os.path.join(d, "report.md")
    feats = []
    if os.path.exists(rep):
        inblock = False
        for line in open(rep):
            if line.startswith("## Final features"):
                inblock = True; continue
            if inblock and line.startswith("## "):
                break
            if inblock and line.strip().startswith("| `"):
                feats.append(line.split("`")[1])
    return feats


def main() -> None:
    results: dict[str, dict[str, list[str]]] = {"sharpe": {}, "absret": {}}
    for tkey, tgt in TARGETS.items():
        for pair in PAIRS:
            cfg = copy.deepcopy(BASE)
            cfg["pair"] = pair
            cfg["target"] = tgt
            name = f"dt_pp_{tkey}_{pair.split('/')[0].lower()}"
            cfg["name"] = name
            with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tf:
                yaml.safe_dump(cfg, tf, allow_unicode=True, sort_keys=False)
                tmp = tf.name
            print(f"\n=== {name} ({pair}) ===")
            try:
                run(tmp)
            except Exception as e:
                print(f"  ОШИБКА {name}: {e}")
            finally:
                os.unlink(tmp)
            results[tkey][pair] = _final_features(name)

    # ── агрегация: фича выжила на ≥3/5 пар ──
    print("\n" + "=" * 72)
    for tkey in ("sharpe", "absret"):
        cnt = Counter()
        for pair, feats in results[tkey].items():
            for f in set(feats):
                cnt[f] += 1
        survivors = sorted([(f, c) for f, c in cnt.items() if c >= 3], key=lambda x: -x[1])
        print(f"\n### {tkey}: выжили на ≥3/5 пар ({len(survivors)} фич)")
        for f, c in survivors:
            print(f"  {c}/5  {f}")
    print("\n" + "=" * 72)


if __name__ == "__main__":
    main()
