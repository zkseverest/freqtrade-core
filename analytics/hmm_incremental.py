"""
Round 5 — Инкрементальная абляция: добавляют ли HMM-фичи прирост ПОВЕРХ обычных фич.

Это правильный вопрос про HMM. Round 3 показал: HMM-фичи САМОСТОЯТЕЛЬНО дают
отрицательный OOS R² (регрессия режима не предсказывает 24h-таргет в одиночку).
Но HMM — КОНТЕКСТНЫЕ фичи: их роль — улучшить модель, у которой уже есть
price/momentum/structure, кондиционируя предсказание на режим.

Тест: OOS R² (TimeSeriesSplit XGBoost) для
  BASE         = обычные группы фич (momentum/trend/volatility/regime/returns/...)
  BASE + HMM   = то же + топ HMM-выжившие
lift = R2(BASE+HMM) − R2(BASE). lift > 0 устойчиво → HMM зарабатывают место.

⚠️ HMM-фичи всё ещё C1 (global fit, leak) → если даже С leak прироста нет, это сильный
   негативный сигнал. Если прирост есть — проверить на C2 (без leak).

Запуск:  cd analytics && python3 hmm_incremental.py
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
from feature_lab.core.pipeline import build_all_groups
from feature_lab.features import hmm

warnings.filterwarnings("ignore")

USERDATA_DIR = "/home/dev/trade/user-data-ai"
TIMERANGE = "20250101-20260101"
PAIRS = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "BAND/USDT:USDT"]
BASELINE_GROUPS = ["momentum", "trend", "volatility", "regime", "returns",
                   "microstructure", "divergence"]
TARGETS = {
    "regime_persistence": {"horizon": 24},
    "atr_hit_21": {"horizon": 24, "TP_K": 2.0, "SL_K": 1.0, "atr_period": 14},
    "ppr_native_structural": {"horizon": 24},
    "forward_sortino": {"horizon": 24},
    "time_to_tp": {"horizon": 24},
}
# Компактный робастный набор HMM-выживших (top по консенсусу Round 1, без дублей)
HMM_TOP = [
    "hmm__hl_rv3_1d_p2", "hmm__hl_rv3_1d_surprise", "hmm__hl_vol2_1d_surprise",
    "hmm__hl_rv3_4h_p0", "hmm__hl_rv3_4h_surprise", "hmm__sm_vol3_1h_phigh",
    "hmm__hl_trend3_1h_p2", "hmm__hl_trend2_1h_phigh", "hmm__hl_vol2_1h_dwell",
    "hmm__hl_vol2_1h_entropy", "hmm__hl_ret3_1h_entropy", "hmm__hl_rv2_1h_phigh",
]


def _oos_r2(X: pd.DataFrame, y: pd.Series, n_splits: int = 4) -> float:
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
            n_jobs=4, random_state=42, verbosity=0,
        )
        m.fit(Xc.iloc[tr], yc.iloc[tr])
        scores.append(m.score(Xc.iloc[te], yc.iloc[te]))
    return float(np.mean(scores))


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    rows = []
    for _, r in df.iterrows():
        vals = [f"{v:+.4f}" if isinstance(v, (int, float, np.floating)) else str(v)
                for v in r.tolist()]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([head, sep, *rows])


def main() -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(f"runs/feature_lab/hmm_incremental_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for pair in PAIRS:
        df = load_feather(USERDATA_DIR, "binance", pair, "1h", "futures", TIMERANGE)
        base_raw, _ = build_all_groups(df, BASELINE_GROUPS)
        hmm_raw = hmm.build(df)
        hmm_raw.columns = [f"hmm__{c}" for c in hmm_raw.columns]
        hmm_top = hmm_raw[[c for c in HMM_TOP if c in hmm_raw.columns]]
        both = pd.concat([base_raw, hmm_top], axis=1)
        print(f"\n{pair}: base={base_raw.shape[1]} +hmm={hmm_top.shape[1]}")

        for tname, params in TARGETS.items():
            tmod = importlib.import_module(f"target_lab.targets.{tname}")
            y = tmod.compute(df, **params)
            r2_base = _oos_r2(base_raw, y)
            r2_both = _oos_r2(both, y)
            lift = r2_both - r2_base
            rows.append({"pair": pair, "target": tname,
                         "R2_base": r2_base, "R2_base+hmm": r2_both, "lift": lift})
            print(f"  {tname:24s} base={r2_base:+.4f} +hmm={r2_both:+.4f} lift={lift:+.4f}")

    rdf = pd.DataFrame(rows)
    rdf.round(4).to_csv(out_dir / "incremental.csv", index=False)
    pos = (rdf["lift"] > 0).sum()
    md = ["# HMM incremental ablation (Round 5)\n",
          "> ⚠️ HMM-фичи C1 (leak). lift > 0 → HMM добавляют прирост поверх baseline.\n",
          f"Baseline groups: {BASELINE_GROUPS}\n",
          f"HMM top ({len(HMM_TOP)}): {[c.replace('hmm__','') for c in HMM_TOP]}\n",
          _md_table(rdf.round(4)),
          f"\n**lift>0 в {pos}/{len(rdf)} случаях** | mean lift = "
          f"**{rdf['lift'].mean():+.4f}** | median lift = {rdf['lift'].median():+.4f}",
          f"\nПо таргетам (mean lift):",
          *[f"- {t}: {rdf[rdf.target==t]['lift'].mean():+.4f}" for t in TARGETS]]
    (out_dir / "report.md").write_text("\n".join(md))
    print(f"\n✅ Готово: {out_dir}/report.md | lift>0 в {pos}/{len(rdf)}")


if __name__ == "__main__":
    main()
