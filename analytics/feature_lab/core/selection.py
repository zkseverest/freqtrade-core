"""
Селектор фич: фильтр качества → корреляции → MI → permutation importance → VIF.
Модель — XGBoost (как просил пользователь).

Параллельность контролируется env var FL_N_JOBS (default -1 = все ядра).
При batch-параллели (несколько worker-процессов) поставить FL_N_JOBS=1 чтобы
избежать joblib oversubscription и loky resource_tracker leaks.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression
import xgboost as xgb

_N_JOBS = int(os.environ.get("FL_N_JOBS", "-1"))


def drop_low_quality(X: pd.DataFrame, max_nan_ratio: float = 0.3,
                     min_variance: float = 1e-8) -> pd.DataFrame:
    """Убирает фичи с большой долей NaN и почти-константные."""
    nan_ratio = X.isna().mean()
    keep = nan_ratio[nan_ratio < max_nan_ratio].index
    X = X[keep]
    variances = X.var()
    keep = variances[variances > min_variance].index
    return X[keep]


def drop_correlated(X: pd.DataFrame, threshold: float = 0.95) -> tuple[pd.DataFrame, list]:
    """
    Жадно удаляет фичи с попарной корреляцией выше threshold.
    Из каждой пары удаляется фича с меньшей дисперсией.
    """
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = []
    for col in upper.columns:
        if col in to_drop:
            continue
        high_corr = upper.index[upper[col] > threshold].tolist()
        for other in high_corr:
            if other in to_drop:
                continue
            # удаляем ту, у которой меньше дисперсия
            if X[col].var() < X[other].var():
                to_drop.append(col)
                break
            else:
                to_drop.append(other)
    to_drop = list(set(to_drop))
    return X.drop(columns=to_drop), to_drop


def compute_vif(X: pd.DataFrame, max_features: int = 50) -> pd.Series:
    """
    Variance Inflation Factor — мера мультиколлинеарности.
    Считается через R² от регрессии каждой фичи на остальные: VIF_i = 1 / (1 - R²_i).
    VIF > 10 — сильная мультиколлинеарность, > 5 — умеренная.
    """
    Xc = X.dropna()
    if Xc.empty or Xc.shape[1] > max_features:
        return pd.Series(dtype=float)
    vifs: dict[str, float] = {}
    cols = list(Xc.columns)
    for i, col in enumerate(cols):
        y_i = Xc.iloc[:, i].values
        X_rest = Xc.drop(columns=[col]).values
        if X_rest.shape[1] == 0:
            vifs[col] = np.nan
            continue
        try:
            reg = LinearRegression().fit(X_rest, y_i)
            r2 = reg.score(X_rest, y_i)
            vifs[col] = 1.0 / (1.0 - r2) if r2 < 0.9999 else np.inf
        except Exception:
            vifs[col] = np.nan
    return pd.Series(vifs).sort_values(ascending=False)


def vif_filter(X: pd.DataFrame, threshold: float = 10.0,
               min_features: int = 4) -> tuple[pd.DataFrame, list[str]]:
    """
    Итеративно удаляет фичу с наибольшим VIF пока max_vif >= threshold.
    Останавливается когда max_vif < threshold или осталось min_features.
    Возвращает (X_filtered, list_of_dropped).
    """
    dropped: list[str] = []
    cols = list(X.columns)
    while len(cols) > min_features:
        vifs = compute_vif(X[cols])
        if vifs.empty:
            break
        max_val = vifs.iloc[0]
        if max_val < threshold or max_val != max_val:
            break
        worst = vifs.index[0]
        cols.remove(worst)
        dropped.append(worst)
    return X[cols], dropped


def mutual_info(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Mutual Information между фичами и таргетом (нелинейная зависимость)."""
    df = pd.concat([X, y.rename("__target__")], axis=1).dropna()
    if len(df) < 200:
        return pd.Series(dtype=float)
    # sklearn >=1.5 поддерживает n_jobs для mutual_info_regression
    try:
        mi = mutual_info_regression(
            df.drop(columns="__target__"),
            df["__target__"],
            random_state=42,
            n_jobs=_N_JOBS,
        )
    except TypeError:
        mi = mutual_info_regression(
            df.drop(columns="__target__"),
            df["__target__"],
            random_state=42,
        )
    return pd.Series(mi, index=X.columns).sort_values(ascending=False)


def permutation_rank(X: pd.DataFrame, y: pd.Series, n_repeats: int = 5,
                     n_splits: int = 3, min_samples: int = 300) -> pd.Series:
    """
    Permutation importance на XGBoost с TimeSeriesSplit.
    Усредняется по фолдам — устойчиво к шуму одного train/test split.

    Параллельность: XGBoost.fit использует все ядра (n_jobs=-1).
    Перед permutation_importance переключаем модель на n_jobs=1 чтобы избежать
    oversubscription — permutation_importance(n_jobs=-1) параллелит по фичам,
    каждый worker зовёт model.predict в 1 поток. Итого 24 параллельных
    permutation × 1 поток predict = 24 потока вместо 24×24=576 при oversubscribe.
    """
    df = pd.concat([X, y.rename("__target__")], axis=1).dropna()
    if len(df) < min_samples:
        return pd.Series(dtype=float)
    Xc, yc = df.drop(columns="__target__"), df["__target__"]
    tscv = TimeSeriesSplit(n_splits=n_splits)
    importances = []
    for tr, te in tscv.split(Xc):
        model = xgb.XGBRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.7, tree_method="hist",
            n_jobs=_N_JOBS, random_state=42, verbosity=0,
        )
        model.fit(Xc.iloc[tr], yc.iloc[tr])
        # Защита от oversubscription на этапе permutation: predict в 1 поток,
        # permutation_importance параллелит по фичам через _N_JOBS.
        model.set_params(n_jobs=1)
        r = permutation_importance(
            model, Xc.iloc[te], yc.iloc[te],
            n_repeats=n_repeats, random_state=42, n_jobs=_N_JOBS,
        )
        importances.append(pd.Series(r.importances_mean, index=Xc.columns))
    return pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False)