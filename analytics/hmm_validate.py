"""
Валидация выводов кампании: leak-fix перепрогон + плацебо-нуль.

Отвечает на два вопроса аудита:
  P1 — был ли инкрементальный lift +0.02 артефактом intraday-утечки в 1d/4h фичах?
       → сравнить lift с legacy HMM (causal_tf=False) vs causal HMM (causal_tf=True).
  P2 — сколько «lift» даёт чистый шум при тех же фичах/пайплайне?
       → плацебо: циркулярный сдвиг causal-HMM блока (сохраняет авто/кросс-корреляцию,
         рвёт выравнивание с таргетом) ×N → нулевое распределение lift.

Метрика: OOS R² (TimeSeriesSplit XGBoost), lift = R²(base+HMM) − R²(base).
Вердикт: lift_causal должен (а) быть > нуля плацебо и (б) сохранить заметную долю
lift_legacy. Если lift_causal ≈ плацебо → сигнал был утечкой.

Запуск:  cd analytics && python3 hmm_validate.py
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
}
HMM_TOP = [
    "hl_rv3_1d_p2", "hl_rv3_1d_surprise", "hl_vol2_1d_surprise",
    "hl_rv3_4h_p0", "hl_rv3_4h_surprise", "sm_vol3_1h_phigh",
    "hl_trend3_1h_p2", "hl_trend2_1h_phigh", "hl_vol2_1h_dwell",
    "hl_vol2_1h_entropy", "hl_ret3_1h_entropy", "hl_rv2_1h_phigh",
]
N_PLACEBO = 6
HORIZON = 24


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


def _circular_shift(block: pd.DataFrame, offset: int) -> pd.DataFrame:
    """Циркулярный сдвиг значений блока (индекс сохраняется) — рвёт выравнивание с таргетом."""
    rolled = np.roll(block.to_numpy(), offset, axis=0)
    return pd.DataFrame(rolled, index=block.index, columns=block.columns)


def main() -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(f"runs/feature_lab/hmm_validate_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(42)

    rows = []
    for pair in PAIRS:
        df = load_feather(USERDATA_DIR, "binance", pair, "1h", "futures", TIMERANGE)
        base, _ = build_all_groups(df, BASELINE_GROUPS)
        h_legacy = hmm.build(df, causal_tf=False)[HMM_TOP]
        h_causal = hmm.build(df, causal_tf=True)[HMM_TOP]
        n = len(df)
        offsets = rng.randint(HORIZON * 3, n - HORIZON * 3, size=N_PLACEBO)
        print(f"\n{pair}: base={base.shape[1]} hmm_top={len(HMM_TOP)}")

        for tname, params in TARGETS.items():
            tmod = importlib.import_module(f"target_lab.targets.{tname}")
            y = tmod.compute(df, **params)
            r2_base = _oos_r2(base, y)
            r2_leg = _oos_r2(pd.concat([base, h_legacy], axis=1), y)
            r2_cau = _oos_r2(pd.concat([base, h_causal], axis=1), y)
            plac = [_oos_r2(pd.concat([base, _circular_shift(h_causal, o)], axis=1), y)
                    for o in offsets]
            plac_lift = [p - r2_base for p in plac]
            rows.append({
                "pair": pair, "target": tname, "R2_base": r2_base,
                "lift_legacy": r2_leg - r2_base,
                "lift_causal": r2_cau - r2_base,
                "placebo_mean": float(np.mean(plac_lift)),
                "placebo_p95": float(np.percentile(plac_lift, 95)),
            })
            print(f"  {tname:22s} base={r2_base:+.4f} | lift_legacy={r2_leg-r2_base:+.4f} "
                  f"lift_causal={r2_cau-r2_base:+.4f} | placebo μ={np.mean(plac_lift):+.4f} "
                  f"p95={np.percentile(plac_lift,95):+.4f}")

    rdf = pd.DataFrame(rows)
    rdf.round(4).to_csv(out_dir / "validate.csv", index=False)

    def _tab(df):
        cols = list(df.columns); head = "| " + " | ".join(cols) + " |"
        sep = "|" + "|".join(["---"] * len(cols)) + "|"
        body = ["| " + " | ".join(f"{v:+.4f}" if isinstance(v, (int, float, np.floating))
                else str(v) for v in r) + " |" for _, r in df.iterrows()]
        return "\n".join([head, sep, *body])

    leg, cau = rdf["lift_legacy"].mean(), rdf["lift_causal"].mean()
    pl = rdf["placebo_mean"].mean()
    beats = (rdf["lift_causal"] > rdf["placebo_p95"]).sum()
    md = ["# HMM validation: leak-fix + placebo (аудит P1/P2)\n",
          f"Baseline: {BASELINE_GROUPS} | HMM_TOP: {len(HMM_TOP)} | placebo×{N_PLACEBO}\n",
          _tab(rdf.round(4)),
          "\n## Сводка\n",
          f"- mean **lift_legacy = {leg:+.4f}** (с intraday-утечкой)",
          f"- mean **lift_causal = {cau:+.4f}** (утечка убрана, shift(1) на TF)",
          f"- mean **placebo = {pl:+.4f}** (нуль-распределение)",
          f"- lift_causal > placebo_p95 в **{beats}/{len(rdf)}** случаях",
          "",
          f"**Вердикт:** {'СИГНАЛ УСТОЯЛ' if cau > 2*abs(pl) and beats >= len(rdf)*0.6 else 'СИГНАЛ ПОД ВОПРОСОМ — был во многом утечкой' if cau < leg*0.5 else 'ЧАСТИЧНО'} "
          f"(causal сохранил {100*cau/leg:.0f}% от legacy-lift)" if leg != 0 else ""]
    (out_dir / "report.md").write_text("\n".join(md))
    print(f"\n✅ Готово: {out_dir}/report.md")
    print(f"   legacy={leg:+.4f} causal={cau:+.4f} placebo={pl:+.4f} | causal>p95: {beats}/{len(rdf)}")


if __name__ == "__main__":
    main()
