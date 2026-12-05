"""
Скрининг-кампания HMM-фич (группа `hmm`) — параметризованный батч.

⚠️ РЕЖИМ C1 (GLOBAL FIT, LEAK) — см. шапку feature_lab/features/hmm.py.
   perm = «есть ли сигнал», НЕ прод-готовность.

HMM-фичи строятся ОДИН раз на пару (target-agnostic), по таргетам гоняется только отбор.

Стадии (через аргументы):
  Round 1 Discovery:  --pairs r1   --targets nonvol --masks always_on,ppr_any
  Round 2 Multipair:  --pairs all  --targets r2sub  --features <survivors>
  Round 4 Masks:      --pairs r1   --masks ppr_long,ppr_short,ppr_ranging,ppr_trending

Выход (runs/feature_lab/hmm_<tag>_<stamp>/):
  <mask>_presence.csv  — feature × pair, value = в скольки таргетах фича в final (per pair)
  <mask>_medperm.csv   — feature × pair, value = медиана perm по таргетам где final
  report_<mask>.md     — сводка (between-pairs presence + per-pair топ) без «средней температуры»
  README.md            — конфиг прогона + leak-дисклеймер

Запуск:  cd analytics && FL_N_JOBS=1 python3 batch_run_fl_hmm.py --pairs r1 --targets nonvol --tag r1
"""
from __future__ import annotations

import argparse
import glob
import importlib
import os
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from target_lab.core.data import load_feather
from feature_lab.core.pipeline import build_all_groups, run_selection
from signals import resolve_mask

warnings.filterwarnings("ignore")
os.environ.setdefault("FL_N_JOBS", "1")

USERDATA_DIR = "/home/dev/trade/user-data-ai"
EXCHANGE = "binance"
TIMEFRAME = "1h"
CANDLE_TYPE = "futures"
TIMERANGE = "20250101-20260101"
GROUPS = ["hmm"]
HORIZON = 24

SEL_CFG = {
    "max_nan_ratio": 0.3, "corr_threshold": 0.95,
    "mi_top_n": 40, "perm_repeats": 2, "perm_splits": 2,
    "perm_min_samples": 250, "final_top_n": 30,
    "compute_vif": False, "vif_filter": False,
}

# ── Пресеты пар ──────────────────────────────────────────────────────────────
PAIRS_R1 = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT",
            "BAND/USDT:USDT", "ZEC/USDT:USDT"]


def _all_pairs() -> list[str]:
    """Все 1h-фьючерс пары из data-директории."""
    files = glob.glob(f"{USERDATA_DIR}/data/{EXCHANGE}/futures/*-1h-futures.feather")
    pairs = []
    for f in sorted(files):
        stem = Path(f).name.replace("-1h-futures.feather", "")
        # BTC_USDT_USDT → BTC/USDT:USDT
        base, q, settle = stem.split("_")
        pairs.append(f"{base}/{q}:{settle}")
    return pairs


# ── Таргеты по семействам (vol-семейство — циркулярно, см. Round 0) ──────────
TARGET_PARAMS: dict[str, dict] = {
    # regime
    "regime_persistence": {"horizon": HORIZON}, "sign_flip_rate": {"horizon": HORIZON},
    "extrema_smoothed": {"order": 10}, "multi_trajectory": {"horizon": HORIZON},
    # barrier
    "atr_hit_21": {"horizon": HORIZON, "TP_K": 2.0, "SL_K": 1.0, "atr_period": 14},
    "dual_barrier": {"horizon": HORIZON}, "dual_barrier_atr_norm": {"horizon": HORIZON},
    "triple_barrier": {"horizon": HORIZON}, "trailing_stop_2rr": {"horizon": HORIZON},
    "excursion_atr": {"horizon": HORIZON}, "time_to_tp": {"horizon": HORIZON},
    # risk_return
    "forward_sharpe": {"horizon": HORIZON}, "forward_sortino": {"horizon": HORIZON},
    "forward_efficiency": {"horizon": HORIZON}, "abs_return": {"horizon": HORIZON},
    "abs_return_clipped": {"horizon": HORIZON}, "abs_return_ema_ref": {"horizon": HORIZON},
    "log_return": {"horizon": HORIZON}, "signed_abs_return": {"horizon": HORIZON},
    # trend
    "ema_distance": {"ema_period": 50, "horizon": HORIZON},
    "ema_distance_atr": {"ema_period": 50, "horizon": HORIZON},
    "ema_slope_angle": {"ema_period": 50, "horizon": HORIZON},
    "ema_combined_atr_slope": {"ema_period": 50, "horizon": HORIZON},
    # ppr_native
    "ppr_native_adx": {"horizon": HORIZON}, "ppr_native_structural": {"horizon": HORIZON},
    # vol-семейство (для отдельной ветки vol-forecast; по умолчанию исключено)
    "atr_ratio": {"atr_period": 14, "horizon": HORIZON},
    "realized_vol_ratio": {"rv_period": 14, "horizon": HORIZON},
    "parkinson_natr": {"lookback": 14, "horizon": HORIZON},
    "bb_width_change": {"bb_period": 20, "bb_std": 2.0, "horizon": HORIZON},
    "bb_zscore": {"sma_period": 20, "horizon": HORIZON},
    "volume_regime_shift": {"vol_period": 48, "horizon": HORIZON},
}
VOL_FAMILY = ["atr_ratio", "realized_vol_ratio", "parkinson_natr",
              "bb_width_change", "bb_zscore", "volume_regime_shift"]
NONVOL = [t for t in TARGET_PARAMS if t not in VOL_FAMILY]
# Репрезентативный субсет для тяжёлого Round 2
R2SUB = ["regime_persistence", "atr_hit_21", "dual_barrier", "forward_sortino",
         "log_return", "ema_slope_angle", "ppr_native_structural", "time_to_tp"]

TARGET_PRESETS = {"nonvol": NONVOL, "all": list(TARGET_PARAMS), "vol": VOL_FAMILY,
                  "r2sub": R2SUB}


def _resolve_pairs(spec: str) -> list[str]:
    if spec == "r1":
        return PAIRS_R1
    if spec == "all":
        return _all_pairs()
    return [p.strip() for p in spec.split(",")]


def _resolve_targets(spec: str) -> list[str]:
    return TARGET_PRESETS.get(spec, [t.strip() for t in spec.split(",")])


def run_pair(pair: str, targets: list[str], masks: list[str],
             feat_subset: list[str] | None) -> dict:
    """
    Строит HMM-фичи пары и гоняет отбор по targets×masks.
    Возвращает {mask: {target: {'final':[...], 'perm':{...}}}, 'features':[...]}.
    """
    try:
        df = load_feather(USERDATA_DIR, EXCHANGE, pair, TIMEFRAME, CANDLE_TYPE, TIMERANGE)
    except Exception as e:
        print(f"  ⚠️  {pair}: нет данных ({e})")
        return {}
    raw, _ = build_all_groups(df, GROUPS)
    if raw.empty:
        return {}
    if feat_subset:
        keep = [c for c in raw.columns
                if c in feat_subset or c.replace("hmm__", "") in feat_subset]
        raw = raw[keep] if keep else raw
    feats = list(raw.columns)

    pair_res: dict = {"features": feats}
    for mask in masks:
        ms = resolve_mask(mask, df)
        midx = ms.index[ms]
        pair_res[mask] = {}
        for tname in targets:
            try:
                tmod = importlib.import_module(f"target_lab.targets.{tname}")
                y = tmod.compute(df, **TARGET_PARAMS[tname])
            except Exception as e:
                print(f"    ⚠️  {pair}/{tname}: таргет ошибка ({e})")
                continue
            common = raw.index.intersection(y.dropna().index).intersection(midx)
            if len(common) < SEL_CFG["perm_min_samples"]:
                continue
            stages = run_selection(raw.loc[common], y.loc[common], SEL_CFG)
            pair_res[mask][tname] = {
                "final": stages.get("final_features", []),
                "perm": stages.get("perm_scores", {}),
            }
        n_ok = len(pair_res[mask])
        print(f"  ✅ {pair} [{mask}]: {n_ok}/{len(targets)} таргетов отобрано")
    return pair_res


def _aggregate(results: dict[str, dict], pairs: list[str], targets: list[str],
               feats: list[str], mask: str, out_dir: Path) -> None:
    """presence (feature×pair = #таргетов в final) + medperm + report."""
    presence = pd.DataFrame(0, index=feats, columns=pairs, dtype=int)
    medperm = pd.DataFrame(np.nan, index=feats, columns=pairs)
    for pair in pairs:
        pr = results.get(pair, {}).get(mask, {})
        per_feat_perm: dict[str, list[float]] = {f: [] for f in feats}
        for tname, d in pr.items():
            for f in d["final"]:
                if f in presence.index:
                    presence.at[f, pair] += 1
            for f, v in d["perm"].items():
                if f in per_feat_perm and f in [x for x in d["final"]]:
                    per_feat_perm[f].append(v)
        for f, vals in per_feat_perm.items():
            if vals:
                medperm.at[f, pair] = float(np.median(vals))

    presence.to_csv(out_dir / f"{mask}_presence.csv")
    medperm.round(5).to_csv(out_dir / f"{mask}_medperm.csv")

    # Отчёт: between-pairs сводка (в скольки парах фича встречается + суммарная частота)
    n_targets = len(targets)
    summary = pd.DataFrame({
        "pairs_present": (presence > 0).sum(axis=1),                 # в скольки парах хоть раз в final
        "total_hits": presence.sum(axis=1),                          # суммарно (pair×target) попаданий
        "max_per_pair": presence.max(axis=1),
        "median_perm": medperm.median(axis=1).round(5),
    }).sort_values(["pairs_present", "total_hits"], ascending=False)

    md = [f"# HMM campaign — mask `{mask}`\n",
          "> ⚠️ **C1 global fit, LEAK.** perm = «есть ли сигнал», НЕ прод-готовность.\n",
          f"Пар: {len(pairs)} | таргетов: {n_targets} | фич: {len(feats)}\n",
          "## Between-pairs presence (per-pair, без усреднения по парам)\n",
          f"`pairs_present` — в скольки парах фича ≥1 раз в final (из {len(pairs)}). "
          f"`total_hits` — сумма по (pair×target) из {len(pairs)*n_targets}. "
          "`median_perm` — медиана perm по парам (где фича в final).\n",
          "| Feature | pairs_present | total_hits | max/pair | median_perm |",
          "|---|---|---|---|---|"]
    for f, r in summary.iterrows():
        mp = "—" if pd.isna(r["median_perm"]) else f"{r['median_perm']:.5f}"
        md.append(f"| `{f}` | {int(r['pairs_present'])}/{len(pairs)} | "
                  f"{int(r['total_hits'])} | {int(r['max_per_pair'])} | {mp} |")
    md.append("\n## Per-pair топ-3 фичи (по числу таргетов в final)\n")
    for pair in pairs:
        col = presence[pair].sort_values(ascending=False)
        top = [f"`{f}`({int(v)})" for f, v in col.head(3).items() if v > 0]
        md.append(f"- **{pair}**: {', '.join(top) if top else '—'}")
    (out_dir / f"report_{mask}.md").write_text("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="r1", help="r1 | all | CSV список")
    ap.add_argument("--targets", default="nonvol", help="nonvol | all | vol | r2sub | CSV")
    ap.add_argument("--masks", default="always_on,ppr_any")
    ap.add_argument("--features", default="", help="CSV субсет фич (Round 2), иначе все")
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    pairs = _resolve_pairs(args.pairs)
    targets = _resolve_targets(args.targets)
    masks = [m.strip() for m in args.masks.split(",")]
    feat_subset = [f.strip() for f in args.features.split(",") if f.strip()] or None

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(f"runs/feature_lab/hmm_{args.tag}_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*64}\nHMM campaign [{args.tag}] | C1 (global fit, LEAK)\n{'='*64}")
    print(f"Пары: {len(pairs)} | таргеты: {len(targets)} | маски: {masks}\n")

    results: dict[str, dict] = {}
    feats_ref: list[str] = []
    for pair in pairs:
        pr = run_pair(pair, targets, masks, feat_subset)
        if pr:
            results[pair] = pr
            feats_ref = pr["features"]

    ok_pairs = list(results.keys())
    for mask in masks:
        _aggregate(results, ok_pairs, targets, feats_ref, mask, out_dir)
        print(f"  Сохранено: {mask}_presence.csv, {mask}_medperm.csv, report_{mask}.md")

    readme = [
        f"# HMM campaign run [{args.tag}] {stamp}\n",
        f"- Pairs ({len(ok_pairs)}): {ok_pairs}",
        f"- Targets ({len(targets)}): {targets}",
        f"- Masks: {masks} | Horizon: {HORIZON} | Features: {len(feats_ref)}",
        f"- SEL_CFG: {SEL_CFG}",
        "",
        "⚠️ **C1 — global fit, lookahead LEAK.** Скрининг отвечает «есть ли сигнал», "
        "НЕ «готовы ли к live». Решение о выживших и causal C2 — отдельный шаг.",
    ]
    (out_dir / "README.md").write_text("\n".join(readme))
    print(f"\n✅ Готово: {out_dir}/")


if __name__ == "__main__":
    main()
