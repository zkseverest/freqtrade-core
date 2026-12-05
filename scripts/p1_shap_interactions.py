"""P1 (Interactions_Research §7): SHAP interaction values моделей rimae.

Для каждого identifier проходит по всем sub-train-окнам walk-forward, извлекает
бустеры сид-ансамбля, считает XGBoost pred_interactions (точный TreeSHAP, без
библиотеки shap) на подвыборке train-строк каждого окна и агрегирует среднюю
|силу взаимодействия| по парам признаков для МЕТА-головы (выход 0 = &-trend_slope).

Запуск внутри freqtrade-образа (нужен модуль XGBoostRegressorMultiTarget для
распикливания _SeedEnsemble):
  docker run --rm \
    -v /root/freqtrade-ai/models:/mnt/models \
    -v /root/freqtrade-ai/scripts:/scripts \
    -v /root/freqtrade-ai/freqai_models/XGBoostRegressorMultiTarget.py:/freqtrade/freqtrade/freqai/prediction_models/XGBoostRegressorMultiTarget.py:ro \
    --entrypoint python3 freqtrade-ai-freqtrade-freqai:latest \
    /scripts/p1_shap_interactions.py /mnt/models <identifier> /scripts/p1_out_<id>.json
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

ROWS_PER_WINDOW = 300   # подвыборка строк на окно (для ранжирования пар достаточно)
RNG_SEED = 42
META_OUTPUT_IDX = 0     # &-trend_slope = мета-голова (порядок label_list в metadata)

# «Маячковые» сырые колонки: если их масштаб сырой — пайплайн к trained_df не применялся
_RAW_BEACONS = {"%-regime__choppiness_28": 5.0, "%-trend__adx_28": 5.0}


def _load_windows(ident_dir: Path) -> list[Path]:
    """Отсортированные sub-train-директории identifier'а."""
    subs = sorted(ident_dir.glob("sub-train-*"), key=lambda p: int(p.name.rsplit("_", 1)[-1]))
    if not subs:
        raise SystemExit(f"нет sub-train-* в {ident_dir}")
    return subs


def _boosters(model_obj) -> list[xgb.Booster]:
    """Бустеры из _SeedEnsemble | одиночного XGBRegressor."""
    models = getattr(model_obj, "models", None) or [model_obj]
    return [m.get_booster() for m in models]


def _needs_pipeline(df: pd.DataFrame) -> bool:
    """True, если trained_df сырой (маячковые колонки в исходном масштабе)."""
    for col, thr in _RAW_BEACONS.items():
        if col in df.columns and df[col].abs().max() > thr:
            return True
    return False


def main() -> None:
    models_root, identifier, out_path = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    ident_dir = models_root / identifier
    windows = _load_windows(ident_dir)
    rng = np.random.default_rng(RNG_SEED)

    feat_names: list[str] | None = None
    acc: np.ndarray | None = None   # сумма |interaction| (F+1, F+1)
    n_acc = 0
    pipeline_applied = 0

    for w in windows:
        stem = w.name.replace("sub-train-ETH_", "cb_eth_")
        meta = json.loads((w / f"{stem}_metadata.json").read_text())
        feats = meta["training_features_list"]
        if feat_names is None:
            feat_names = feats
        elif feats != feat_names:
            raise SystemExit(f"{w.name}: список фич отличается от первого окна")

        model_obj = joblib.load(w / f"{stem}_model.joblib")
        df = pd.read_pickle(w / f"{stem}_trained_df.pkl")
        X = df[feats]

        if _needs_pipeline(X):
            pipe = joblib.load(w / f"{stem}_feature_pipeline.pkl")
            Xt, _, _ = pipe.transform(X.values)
            X = pd.DataFrame(Xt, columns=feats, index=X.index)
            pipeline_applied += 1

        idx = rng.choice(len(X), size=min(ROWS_PER_WINDOW, len(X)), replace=False)
        Xs = X.iloc[idx]
        dm = xgb.DMatrix(Xs, feature_names=feats)

        for b in _boosters(model_obj):
            inter = b.predict(dm, pred_interactions=True)
            # мульти-выход: (n, n_out, F+1, F+1); одиночный: (n, F+1, F+1)
            if inter.ndim == 4:
                inter = inter[:, META_OUTPUT_IDX, :, :]
            elif inter.ndim != 3:
                raise SystemExit(f"неожиданная форма pred_interactions: {inter.shape}")
            m = np.abs(inter).mean(axis=0)
            acc = m if acc is None else acc + m
            n_acc += 1

    mean_inter = acc / n_acc
    F = len(feat_names)
    # выкинуть bias-столбец/строку (последний индекс), оставить пары i<j
    core = mean_inter[:F, :F]
    pairs = [
        {"a": feat_names[i], "b": feat_names[j], "strength": float(core[i, j])}
        for i in range(F) for j in range(i + 1, F)
    ]
    pairs.sort(key=lambda p: -p["strength"])
    main_effects = {feat_names[i]: float(core[i, i]) for i in range(F)}

    out = {
        "identifier": identifier,
        "n_windows": len(windows),
        "n_accumulations": n_acc,
        "rows_per_window": ROWS_PER_WINDOW,
        "pipeline_applied_windows": pipeline_applied,
        "features": feat_names,
        "pairs": pairs,
        "main_effects": main_effects,
    }
    out_path.write_text(json.dumps(out))
    print(f"{identifier}: окон={len(windows)}, аккум={n_acc}, pipeline={pipeline_applied}")
    print("Топ-15 пар по |interaction| (мета-голова):")
    for p in pairs[:15]:
        print(f"  {p['strength']:.5f}  {p['a']} × {p['b']}")


if __name__ == "__main__":
    main()
