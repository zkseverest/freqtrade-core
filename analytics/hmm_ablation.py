"""
Round 3 — Абляция библиотек HMM: hmmlearn (hl) vs statsmodels (sm) vs both.

Отвечает числами на вопрос «оставлять обе библиотеки или одну»: добавляет ли вторая
библиотека OOS-прирост поверх первой. Корреляция (r≈0.63) говорит лишь «не дубликаты»,
а ценность решается приростом качества на отложенных данных.

Две проверки:
  1) Групповая: наборы {HL} / {SM} / {BOTH} → OOS R² (TimeSeriesSplit XGBoost) по таргетам.
  2) Matched-pair: vol-режим hl_vol2_1h_phigh vs sm_vol2_1h_phigh vs both — несут ли обе
     независимый сигнал (несмотря на r≈0.63).

⚠️ C1 (global fit, leak) — относительное сравнение наборов, не абсолютная прод-метрика.

Запуск:  cd analytics && FL_N_JOBS=1 python3 hmm_ablation.py
"""
from __future__ import annotations

import importlib
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit

from target_lab.core.data import load_feather
from feature_lab.features import hmm

warnings.filterwarnings("ignore")

USERDATA_DIR = "/home/dev/trade/user-data-ai"
TIMERANGE = "20250101-20260101"
PAIRS = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]
TARGETS = {
    "regime_persistence": {"horizon": 24},
    "atr_hit_21": {"horizon": 24, "TP_K": 2.0, "SL_K": 1.0, "atr_period": 14},
    "log_return": {"horizon": 24},
    "ppr_native_structural": {"horizon": 24},
}
MATCHED = [["hl_vol2_1h_phigh"], ["sm_vol2_1h_phigh"],
           ["hl_vol2_1h_phigh", "sm_vol2_1h_phigh"]]


def _md_table(df: pd.DataFrame) -> str:
    """Markdown-таблица без зависимости от tabulate."""
    cols = list(df.columns)
    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    rows = []
    for _, r in df.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, (int, float, np.floating)) else str(v)
                for v in r.tolist()]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([head, sep, *rows])


def _oos_r2(X: pd.DataFrame, y: pd.Series, n_splits: int = 4) -> float:
    """Средний OOS R² по TimeSeriesSplit (XGBoost)."""
    d = pd.concat([X, y.rename("__t__")], axis=1).dropna()
    if len(d) < 500 or X.shape[1] == 0:
        return float("nan")
    Xc, yc = d.drop(columns="__t__"), d["__t__"]
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    for tr, te in tscv.split(Xc):
        m = xgb.XGBRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.7, tree_method="hist",
            n_jobs=-1, random_state=42, verbosity=0,
        )
        m.fit(Xc.iloc[tr], yc.iloc[tr])
        scores.append(m.score(Xc.iloc[te], yc.iloc[te]))
    return float(np.mean(scores))


def main() -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(f"runs/feature_lab/hmm_ablation_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    group_rows, matched_rows = [], []
    for pair in PAIRS:
        df = load_feather(USERDATA_DIR, "binance", pair, "1h", "futures", TIMERANGE)
        feats = hmm.build(df)
        hl_cols = [c for c in feats.columns if c.startswith("hl_") or c.startswith("mtf_")]
        sm_cols = [c for c in feats.columns if c.startswith("sm_")]
        print(f"\n{pair}: hl={len(hl_cols)} sm={len(sm_cols)}")

        for tname, params in TARGETS.items():
            tmod = importlib.import_module(f"target_lab.targets.{tname}")
            y = tmod.compute(df, **params)
            r2_hl = _oos_r2(feats[hl_cols], y)
            r2_sm = _oos_r2(feats[sm_cols], y)
            r2_both = _oos_r2(feats[hl_cols + sm_cols], y)
            lift = r2_both - max(r2_hl, r2_sm)
            group_rows.append({
                "pair": pair, "target": tname,
                "R2_hl": r2_hl, "R2_sm": r2_sm, "R2_both": r2_both,
                "lift_both_vs_best": lift,
            })
            print(f"  {tname:24s} hl={r2_hl:+.4f} sm={r2_sm:+.4f} "
                  f"both={r2_both:+.4f} lift={lift:+.4f}")

            # matched-pair (vol-режим)
            row = {"pair": pair, "target": tname}
            for cols in MATCHED:
                key = "+".join(c.split("_")[0] for c in cols)  # hl / sm / hl+sm
                row[f"R2_{key}"] = _oos_r2(feats[cols], y)
            matched_rows.append(row)

    gdf = pd.DataFrame(group_rows)
    mdf = pd.DataFrame(matched_rows)
    gdf.round(4).to_csv(out_dir / "group_ablation.csv", index=False)
    mdf.round(4).to_csv(out_dir / "matched_pair_ablation.csv", index=False)

    md = ["# HMM library ablation (Round 3)\n",
          "> ⚠️ C1 (global fit, leak) — относительное сравнение наборов.\n",
          "## Групповая абляция: HL vs SM vs BOTH (OOS R²)\n",
          "`lift_both_vs_best` > 0 → вторая библиотека добавляет сигнал поверх лучшей.\n",
          _md_table(gdf.round(4)),
          "\n### Средний lift по всем (pair×target)\n",
          f"- mean lift_both_vs_best = **{gdf['lift_both_vs_best'].mean():+.4f}**",
          f"- mean R2_hl = {gdf['R2_hl'].mean():+.4f} | mean R2_sm = {gdf['R2_sm'].mean():+.4f} "
          f"| mean R2_both = {gdf['R2_both'].mean():+.4f}",
          "\n## Matched-pair: vol-режим hl vs sm vs both (OOS R²)\n",
          _md_table(mdf.round(4))]
    (out_dir / "report.md").write_text("\n".join(md))
    print(f"\n✅ Готово: {out_dir}/report.md")


if __name__ == "__main__":
    main()
