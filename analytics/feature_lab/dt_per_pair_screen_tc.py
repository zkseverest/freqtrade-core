"""
TC Фаза 0 — per-pair FL-скрининг трендовых таргетов (методология DT-A).
Какие группы фич кросс-парно (≥3/5) предсказывают каждый трендовый таргет.

Запуск (весь спектр): PYTHONPATH=analytics python -m feature_lab.dt_per_pair_screen_tc
Один таргет/пара (смоук):                  ... dt_per_pair_screen_tc <target_key> <PAIR>
"""
from __future__ import annotations

import copy
import glob
import os
import sys
import tempfile
import warnings
from collections import Counter

warnings.filterwarnings("ignore")

import yaml

from feature_lab.cli import run

PAIRS = ["XMR/USDT:USDT", "AAVE/USDT:USDT", "XRP/USDT:USDT", "ETH/USDT:USDT", "SUI/USDT:USDT"]

# Спектр трендовых таргетов (ПЛАН TC v2). horizon=24 (1h).
TARGETS = {
    "fwdsharpe": {"module": "forward_sharpe", "params": {"horizon": 24}},
    "emaslope": {"module": "ema_slope_angle", "params": {"ema_period": 50, "horizon": 24}},
    "signedabs": {"module": "signed_abs_return", "params": {"horizon": 24}},
    "trajslope": {"module": "price_trajectory", "params": {"mode": "slope", "normalize": True}},
    "trajmono": {"module": "price_trajectory", "params": {"mode": "mono", "normalize": True}},
    "regimepers": {"module": "regime_persistence", "params": {"ema_fast": 50, "ema_slow": 200, "horizon": 24}},
    "signflip": {"module": "sign_flip_rate", "params": {"horizon": 24}},
    "excursion": {"module": "excursion_atr", "params": {"horizon": 24, "direction": "long"}},
    # T2 для D3 (ema_slope × atr_ratio) — реюз таргета DT-A, скрининг через TC-пайплайн (mask=ppr_any)
    "atrratio": {"module": "atr_ratio", "params": {"atr_period": 14, "horizon": 24}},
    # traj_short (короткий горизонт ≤24h под тайм-экзит) — гипотеза горизонт-выходного выравнивания
    "trajshort": {"module": "price_trajectory", "params": {"mode": "slope", "normalize": True, "points": [8, 16, 24]}},
}

GROUPS = [
    "volatility", "volume", "trend", "momentum", "regime", "returns", "divergence",
    "macd_extended", "ichimoku", "microstructure", "smart_money", "speed",
    "sequence_patterns", "swing_position", "impulse", "prediction_proxy",
    "time_features", "multi_timeframe", "levels", "strategy_metrics",
]
# Маска отбора фич — через env TC_MASK (default ppr_any). Для теста гипотезы fwd_sharpe §17.2
# (feature_keep зависит от маски: IB/OB торгуют другие бары → возможен иной набор предикторов).
MASK = os.environ.get("TC_MASK", "ppr_any")
# Короткий тег маски в имени прогона, чтобы IB/OB не пересекались с PPR (ppr_any → без тега, как было).
_MASK_TAG = {"ppr_any": "", "inside_bar_any": "_ib", "outside_bar_any": "_ob"}.get(MASK, f"_{MASK}")

BASE = {
    "userdata_dir": "/home/dev/trade/user-data-ai",
    "exchange": "binance", "timeframe": "1h", "candle_type": "futures",
    "timerange": "20250101-20260101", "mask": MASK, "mask_diagnostic": "dual",
    "groups": GROUPS, "use_reduced": False,
    "selection": {"max_nan_ratio": 0.3, "corr_threshold": 0.90, "mi_top_n": 50,
                  "perm_repeats": 5, "perm_splits": 3, "final_top_n": 20,
                  "vif_filter": True, "vif_threshold": 10.0, "compute_vif": True},
}
RUNROOT = "runs/feature_lab"


def _final_features(run_name: str) -> list[str]:
    dirs = sorted(glob.glob(f"{RUNROOT}/*_{run_name}"))
    if not dirs:
        return []
    sf = os.path.join(dirs[-1], "selected_features.yaml")
    if os.path.exists(sf):
        data = yaml.safe_load(open(sf)) or {}
        return [str(f) for f in (data.get("features") or data.get("selected_features") or [])]
    return []


def _group_of(feat: str) -> str:
    return feat.split("__")[0] if "__" in feat else "?"


def _run_one(tkey: str, pair: str) -> list[str]:
    cfg = copy.deepcopy(BASE)
    cfg["pair"] = pair
    cfg["target"] = TARGETS[tkey]
    name = f"tc_{tkey}{_MASK_TAG}_{pair.split('/')[0].lower()}"
    cfg["name"] = name
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tf:
        yaml.safe_dump(cfg, tf, allow_unicode=True, sort_keys=False)
        tmp = tf.name
    print(f"\n=== {name} ({pair}) ===", flush=True)
    try:
        run(tmp)
    except Exception as e:  # noqa: BLE001
        print(f"  ОШИБКА {name}: {e}", flush=True)
    return [_group_of(f) for f in _final_features(name)]


def main() -> None:
    if len(sys.argv) > 2:  # смоук: один таргет/пара
        _run_one(sys.argv[1], sys.argv[2])
        return
    summary: dict[str, Counter] = {}
    for tkey in TARGETS:
        gc: Counter = Counter()
        for pair in PAIRS:
            for g in set(_run_one(tkey, pair)):  # присутствие группы у пары (1 раз)
                gc[g] += 1
        summary[tkey] = gc
    print("\n\n########## TC Фаза 0 — присутствие групп (из 5 пар) ##########")
    for tkey, gc in summary.items():
        strong = sorted([(n, g) for g, n in gc.items() if n >= 3], reverse=True)
        print(f"\n{tkey}: кросс-парно ≥3/5 → " + ", ".join(f"{g}({n})" for n, g in strong))


if __name__ == "__main__":
    main()
