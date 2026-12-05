"""
Pipeline Feature Lab: build groups → reduce → filter → MI → permutation → VIF.
"""
import importlib
import pandas as pd

from .groups import reduce_group
from .selection import (
    drop_low_quality, drop_correlated, compute_vif, vif_filter,
    mutual_info, permutation_rank,
)


def build_all_groups(df: pd.DataFrame, group_modules: list[str]
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Строит фичи всех групп.
    Возвращает (raw_features_all, reduced_features_all).
    Префикс <group>__ добавляется к каждой колонке для трассировки происхождения.
    """
    raw_parts, reduced_parts = [], []
    for mod_name in group_modules:
        mod = importlib.import_module(f"feature_lab.features.{mod_name}")
        raw = mod.build(df)
        if raw.empty:
            continue
        raw.columns = [f"{mod.GROUP}__{c}" for c in raw.columns]
        raw_parts.append(raw)
        reduced = reduce_group(raw, group_name=mod.GROUP)
        reduced_parts.append(reduced)
    if not raw_parts:
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat(raw_parts, axis=1), pd.concat(reduced_parts, axis=1)


def run_selection(X: pd.DataFrame, y: pd.Series, cfg: dict) -> dict:
    """Полный отбор. Возвращает stages dict со всеми промежуточными метриками."""
    stages: dict = {"raw_count": X.shape[1]}

    # 1) Качество (NaN / variance)
    X = drop_low_quality(X, max_nan_ratio=cfg.get("max_nan_ratio", 0.3))
    stages["after_quality"] = list(X.columns)

    # 2) Корреляции
    X, dropped_corr = drop_correlated(X, threshold=cfg.get("corr_threshold", 0.95))
    stages["after_corr"] = list(X.columns)
    stages["dropped_corr"] = dropped_corr

    # 3) Mutual Information (нелинейная связь с таргетом)
    mi = mutual_info(X, y)
    stages["mi_scores"] = mi.to_dict()
    top_mi = mi.head(cfg.get("mi_top_n", 30)).index.tolist()
    X = X[top_mi] if top_mi else X
    stages["after_mi"] = top_mi

    # 4) Permutation importance на XGBoost
    perm = permutation_rank(
        X, y,
        n_repeats=cfg.get("perm_repeats", 5),
        n_splits=cfg.get("perm_splits", 3),
        min_samples=cfg.get("perm_min_samples", 300),
    )
    stages["perm_scores"] = perm.to_dict()
    final = perm[perm > 0].head(cfg.get("final_top_n", 15)).index.tolist()
    stages["final_features"] = final

    # 5) VIF: опциональный итеративный фильтр, затем финальный расчёт
    if cfg.get("vif_filter", False) and final:
        X_final, vif_dropped = vif_filter(
            X[final],
            threshold=cfg.get("vif_threshold", 10.0),
            min_features=cfg.get("vif_min_features", 4),
        )
        stages["vif_dropped"] = vif_dropped
        final = list(X_final.columns)
        stages["final_features"] = final

    if cfg.get("compute_vif", True) and final:
        vif = compute_vif(X[final])
        stages["vif"] = vif.to_dict()
    else:
        stages["vif"] = {}

    return stages