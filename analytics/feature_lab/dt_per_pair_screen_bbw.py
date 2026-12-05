"""
DT-D Phase 0 — per-pair FL-скрининг T2=bb_width_change (изменение ширины полос
Боллинджера за N баров: squeeze→expansion). Прогоняет конкурентный отбор всех групп
против таргета bb_width_change h24 на КАЖДОЙ из 5 торговых пар, затем агрегирует:
группа кросс-парно устойчива, если её фичи выжили на ≥3/5 пар.

T1 (направление, fwd_sharpe) уже отскринен в DT-C (см. PPRFreqAI_1h_ATR_DT.md), здесь —
ТОЛЬКО предсказуемость bb_width (T2): какие группы кросс-парно предсказывают расширение/
сжатие полос Боллинджера. Главный вопрос DT-D — РЕДУНДАНТНОСТЬ vs DT-A (atr_ratio):
если набор выживших групп идентичен DT-A Phase 0 (volatility 5/5, mtf 5/5, regime 2/5) —
это лишнее подтверждение, что bb_width ≈ atr_ratio механически (оба про режим vol).

Запуск: cd /home/dev/trade/analytics && python3 -m feature_lab.dt_per_pair_screen_bbw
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
    "bbw": {"module": "bb_width_change", "params": {"bb_period": 20, "bb_std": 2.0, "horizon": 24}},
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

# карта префикс-фичи → группа (для агрегации по группам, а не по точным именам —
# вывод DT-C: точные имена пар-специфичны, осмысленная гранулярность = группа)
GROUP_PREFIX = {
    "volatility": ("atr", "bb_", "bbwidth", "kc_", "natr", "true_range", "vol_", "rv_", "std_"),
}


def _final_features(run_name: str) -> list[str]:
    """Достаёт финальные фичи последнего рана по имени (selected_features.yaml или report.md)."""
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
    results: dict[str, list[str]] = {}
    for tkey, tgt in TARGETS.items():
        for pair in PAIRS:
            cfg = copy.deepcopy(BASE)
            cfg["pair"] = pair
            cfg["target"] = tgt
            name = f"dtd_pp_{tkey}_{pair.split('/')[0].lower()}"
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
            results[pair] = _final_features(name)

    # ── агрегация по точным фичам: выжили на ≥3/5 пар ──
    print("\n" + "=" * 72)
    cnt = Counter()
    for pair, feats in results.items():
        for f in set(feats):
            cnt[f] += 1
    survivors = sorted([(f, c) for f, c in cnt.items() if c >= 3], key=lambda x: -x[1])
    print(f"\n### bb_width: точные фичи на ≥3/5 пар ({len(survivors)})")
    for f, c in survivors:
        print(f"  {c}/5  {f}")

    # ── агрегация по ГРУППАМ: префикс имени фичи → группа FL ──
    print("\n### bb_width: присутствие ГРУПП по парам (топ-фич каждой группы)")
    per_pair_groups: dict[str, set[str]] = {}
    for pair, feats in results.items():
        groups_here = set()
        for f in feats:
            # имя фичи в FL начинается с группового префикса вида "<group>__..." или "%-<...>"
            # выводим группу из первого токена до "__" если есть
            base = f.split("__")[0].lstrip("%-").lstrip("%").strip("_")
            groups_here.add(base)
        per_pair_groups[pair] = groups_here
    gcnt = Counter()
    for pair, gs in per_pair_groups.items():
        for g in gs:
            gcnt[g] += 1
    for g, c in sorted(gcnt.items(), key=lambda x: -x[1]):
        flag = "  ✅" if c >= 3 else ("  ·" if c == 2 else "  ✗шум")
        print(f"  {c}/5  {g}{flag}")
    print("\n" + "=" * 72)
    print("Per-pair финальные фичи (для ручной групповой агрегации):")
    for pair, feats in results.items():
        print(f"\n--- {pair} ({len(feats)} фич) ---")
        for f in feats:
            print(f"    {f}")


if __name__ == "__main__":
    main()
