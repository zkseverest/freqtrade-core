"""P4-анализ: mean|SHAP-вклад| признаков мета-головы по окнам walk-forward.

pred_contribs (быстрый, в отличие от pred_interactions) → средний |вклад| каждого
признака в предсказание мета-головы. Одна методика для rimae и rimix → честное
сравнение весов признаков по годам.

Запуск: python3 p4_contribs.py <models_root> <identifier> <out.json> [rows_per_window]
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

META_IDX = 0  # &-trend_slope = мета-голова
RNG_SEED = 42


def main() -> None:
    root, ident, out_path = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    rows = int(sys.argv[4]) if len(sys.argv) > 4 else 150
    rng = np.random.default_rng(RNG_SEED)
    windows = sorted((root / ident).glob("sub-train-*"),
                     key=lambda p: int(p.name.rsplit("_", 1)[-1]))
    feats = None
    acc, n_acc = None, 0
    for w in windows:
        stem = w.name.replace("sub-train-ETH_", "cb_eth_")
        meta = json.loads((w / f"{stem}_metadata.json").read_text())
        f = meta["training_features_list"]
        if feats is None:
            feats = f
        model = joblib.load(w / f"{stem}_model.joblib")
        df = pd.read_pickle(w / f"{stem}_trained_df.pkl")[f]
        idx = rng.choice(len(df), size=min(rows, len(df)), replace=False)
        dm = xgb.DMatrix(df.iloc[idx], feature_names=f)
        boosters = getattr(model, "models", None) or [model]
        for m in boosters[:1]:  # сид 42 — консистентно с P1
            c = m.get_booster().predict(dm, pred_contribs=True)
            if c.ndim == 3:            # (n, n_out, F+1)
                c = c[:, META_IDX, :]
            elif c.ndim == 2 and c.shape[1] > len(f) + 1:  # (n, n_out*(F+1))
                c = c.reshape(c.shape[0], -1, len(f) + 1)[:, META_IDX, :]
            m_abs = np.abs(c[:, :len(f)]).mean(axis=0)
            acc = m_abs if acc is None else acc + m_abs
            n_acc += 1
    res = dict(zip(feats, (acc / n_acc).round(6).tolist()))
    out_path.write_text(json.dumps({"identifier": ident, "n_windows": len(windows),
                                    "contribs": res}))
    top = sorted(res.items(), key=lambda kv: -kv[1])[:12]
    print(f"{ident}: окон={len(windows)}")
    for k, v in top:
        print(f"  {v:.4f}  {k}")


if __name__ == "__main__":
    main()
